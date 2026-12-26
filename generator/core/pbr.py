"""
pbr.py - Studio-grade illustrated-HD PBR material container, shading helpers,
tangent-space normal generation, MER/MERS channel packing, and multi-profile
Bedrock texture_set exporter (Ultra 1028 / Vibrant 256 / Performance 128).

Conventions verified against Mojang/bedrock-samples (1.21.120+ / Vibrant Visuals):
- Normal maps: DirectX (-Y green-down) tangent space, Scharr 3x3 periodic/clamped,
  unit-normalized, neutral flat = (128, 128, 255).
- MER (RGB):  R = Metalness, G = Emissive, B = Roughness.
- MERS (RGBA): R = Metalness, G = Emissive, B = Roughness, A = Subsurface.
  Per-pixel Metalness and Subsurface are mutually exclusive in Vibrant Visuals.
- `.texture_set.json`: format_version "1.21.30"; normal & heightmap mutually
  exclusive; MER & MERS mutually exclusive.
- Subpack layout (default):
  - Root pack: `1028x1028` Ultra master (zero duplication in `subpacks/ultra/`).
  - `subpacks/vibrant/`: `256x256` full PBR (albedo + unsharp, MER/MERS, re-normalized normal).
  - `subpacks/performance/`: `128x128` lightweight (albedo + MER/MERS or uniform JSON, no normal).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from . import noise as _noise

ColorLike = Union[Tuple[int, int, int], List[int], str]

# Lazy per-process thread pool for parallel PNG compression (Pillow releases GIL during zlib).
_IO_POOL: Optional[ThreadPoolExecutor] = None
_IO_POOL_PID: Optional[int] = None


def _get_io_pool() -> ThreadPoolExecutor:
    global _IO_POOL, _IO_POOL_PID
    pid = os.getpid()
    if _IO_POOL is None or _IO_POOL_PID != pid:
        _IO_POOL = ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2))
        _IO_POOL_PID = pid
    return _IO_POOL


# ---------- Color & Artistic Shading Helpers ----------

def parse_color(color: ColorLike) -> Tuple[float, float, float]:
    """Parse (R, G, B) in [0, 255] or '#RRGGBB' hex string into float tuple [0, 255]."""
    if isinstance(color, str):
        s = color.strip().lstrip("#")
        if len(s) != 6:
            raise ValueError(f"Expected 6-digit hex color, got {color!r}")
        return (float(int(s[0:2], 16)), float(int(s[2:4], 16)), float(int(s[4:6], 16)))
    return (float(color[0]), float(color[1]), float(color[2]))


def _to_u8_albedo(albedo: np.ndarray) -> np.ndarray:
    arr = np.asarray(albedo)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"albedo must have shape (H, W, 3|4), got {arr.shape}")
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    f = arr.astype(np.float32)
    if f.max() <= 1.001 and f.min() >= -0.001:
        f = f * 255.0
    return np.ascontiguousarray(np.clip(np.rint(f), 0, 255).astype(np.uint8))


def _to_f32_channel(val: Union[np.ndarray, float, int], shape: Tuple[int, int]) -> np.ndarray:
    if np.isscalar(val):
        return np.full(shape, float(np.clip(val, 0.0, 1.0)), dtype=np.float32)
    arr = np.asarray(val, dtype=np.float32)
    if arr.shape != shape:
        raise ValueError(f"Channel shape {arr.shape} does not match expected {shape}")
    return np.ascontiguousarray(np.clip(arr, 0.0, 1.0))


def color_ramp(
    field_arr: np.ndarray,
    stops: Sequence[Tuple[float, ColorLike]],
    smooth: bool = False,
) -> np.ndarray:
    """
    Map a scalar field in [0, 1] to an RGB uint8 texture via multi-stop palette interpolation.

    `stops`: sequence of `(position, (r, g, b) or '#RRGGBB')`, sorted by position in [0, 1].
    """
    if len(stops) < 2:
        raise ValueError("color_ramp requires at least 2 stops")
    ordered = sorted(((float(p), parse_color(c)) for p, c in stops), key=lambda x: x[0])
    positions = np.ascontiguousarray([p for p, _ in ordered], dtype=np.float32)
    colors = np.ascontiguousarray([c for _, c in ordered], dtype=np.float32)  # (K, 3)

    x = np.ascontiguousarray(field_arr, dtype=np.float32)
    h, w = x.shape

    if _noise._LIB is not None:
        out = np.empty((h, w, 3), dtype=np.uint8)
        _noise._LIB.fn_color_ramp(
            _noise._f32_ptr(x),
            _noise._u8_ptr(out),
            h * w,
            _noise._f32_ptr(positions),
            _noise._f32_ptr(colors),
            len(positions),
            1 if smooth else 0,
        )
        return out

    x = np.clip(x, 0.0, 1.0)
    idx = np.clip(np.searchsorted(positions, x, side="right") - 1, 0, len(positions) - 2)
    p0 = positions[idx]
    p1 = positions[idx + 1]
    t = np.clip((x - p0) / np.maximum(p1 - p0, 1e-6), 0.0, 1.0)
    if smooth:
        t = t * t * (3.0 - 2.0 * t)
    out = colors[idx] + t[..., None] * (colors[idx + 1] - colors[idx])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _fast_box_blur(h_arr: np.ndarray, radius: int, periodic: bool) -> np.ndarray:
    h, w = h_arr.shape
    if _noise._LIB is not None:
        dst = np.empty((h, w), dtype=np.float32)
        _noise._LIB.fn_box_blur_2d(
            _noise._f32_ptr(h_arr),
            _noise._f32_ptr(dst),
            w, h, int(radius), 1 if periodic else 0,
        )
        return dst
    return ndimage.uniform_filter(h_arr, size=radius * 2 + 1, mode="wrap" if periodic else "nearest")


def apply_cavity_ao(
    albedo: np.ndarray,
    height: np.ndarray,
    strength: float = 0.22,
    radius_px: Optional[int] = None,
    warm_shadow_shift: bool = True,
    periodic: bool = True,
) -> np.ndarray:
    """
    Apply physically tasteful, omnidirectional crevice/cavity ambient occlusion
    to albedo (NEVER bakes fake directional hard shadows).

    Enriches crevices with slightly deeper chromatic density rather than flat gray mud.
    Preserves alpha channel if input is RGBA.
    """
    u8 = _to_u8_albedo(albedo)
    h_arr = np.ascontiguousarray(height, dtype=np.float32)
    h, w = h_arr.shape

    r_med = radius_px if radius_px is not None else max(3, int(round(min(h, w) * 0.022)))
    r_fine = max(2, r_med // 3)

    blur_fine = _fast_box_blur(h_arr, r_fine, periodic)
    blur_med = _fast_box_blur(h_arr, r_med, periodic)

    if _noise._LIB is not None:
        out = np.empty_like(u8)
        _noise._LIB.fn_apply_cavity_edge(
            _noise._u8_ptr(u8),
            _noise._u8_ptr(out),
            _noise._f32_ptr(h_arr),
            _noise._f32_ptr(blur_fine),
            _noise._f32_ptr(blur_med),
            h * w,
            u8.shape[2],
            float(strength),
            0.0,
            1 if warm_shadow_shift else 0,
        )
        return out

    cav_fine = np.clip((blur_fine - h_arr) * 4.5, 0.0, 1.0)
    cav_med = np.clip((blur_med - h_arr) * 3.0, 0.0, 1.0)
    cavity = np.clip(0.55 * cav_fine + 0.45 * cav_med, 0.0, 1.0)
    rgb = u8[..., :3].astype(np.float32)
    if warm_shadow_shift:
        rgb[..., 0] *= 1.0 - strength * cavity * 1.06
        rgb[..., 1] *= 1.0 - strength * cavity * 1.00
        rgb[..., 2] *= 1.0 - strength * cavity * 0.90
    else:
        rgb *= (1.0 - strength * cavity)[..., None]
    out = u8.copy()
    out[..., :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return out


def apply_edge_highlight(
    albedo: np.ndarray,
    height: np.ndarray,
    strength: float = 0.14,
    radius_px: Optional[int] = None,
    periodic: bool = True,
) -> np.ndarray:
    """
    Apply subtle omnidirectional convex edge catchlight to albedo for crisp
    illustrated-HD stone, wood, brick, and metal definition.
    """
    u8 = _to_u8_albedo(albedo)
    h_arr = np.ascontiguousarray(height, dtype=np.float32)
    h, w = h_arr.shape

    r = radius_px if radius_px is not None else max(3, int(round(min(h, w) * 0.014)))
    blur = _fast_box_blur(h_arr, r, periodic)

    if _noise._LIB is not None:
        out = np.empty_like(u8)
        _noise._LIB.fn_apply_cavity_edge(
            _noise._u8_ptr(u8),
            _noise._u8_ptr(out),
            _noise._f32_ptr(h_arr),
            _noise._f32_ptr(blur),
            _noise._f32_ptr(None),
            h * w,
            u8.shape[2],
            0.0,
            float(strength),
            0,
        )
        return out

    convex = np.clip((h_arr - blur) * 4.0, 0.0, 1.0)
    rgb = u8[..., :3].astype(np.float32)
    lift = (strength * convex)[..., None]
    rgb = rgb + (255.0 - rgb) * (lift * 0.45) + rgb * (lift * 0.35)
    out = u8.copy()
    out[..., :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return out


def vibrant_harmonize(
    albedo: np.ndarray,
    saturation: float = 1.12,
    contrast: float = 1.05,
    brightness: float = 1.0,
    warmth: float = 0.0,
) -> np.ndarray:
    """
    Vibrant illustrated-HD palette harmonizer with highlight rolloff protection.

    - saturation > 1.0 lifts mid-tones vibrance cleanly without clipping neon colors.
    - contrast pivots gently around mid-gray (128).
    - warmth in [-0.2, +0.2] nudges red/blue balance softly.
    Preserves alpha channel untouched.
    """
    u8 = _to_u8_albedo(albedo)
    h, w, ch = u8.shape

    if _noise._LIB is not None:
        out = np.empty_like(u8)
        _noise._LIB.fn_vibrant_harmonize(
            _noise._u8_ptr(u8),
            _noise._u8_ptr(out),
            h * w,
            ch,
            float(saturation),
            float(contrast),
            float(brightness),
            float(warmth),
        )
        return out

    rgb = u8[..., :3].astype(np.float32) / 255.0
    luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])[..., None]
    cmax = np.max(rgb, axis=-1, keepdims=True)
    cmin = np.min(rgb, axis=-1, keepdims=True)
    sat_cur = (cmax - cmin) / np.maximum(cmax, 1e-4)
    eff_sat = 1.0 + (saturation - 1.0) * (1.0 - 0.45 * sat_cur)
    rgb = luma + (rgb - luma) * eff_sat
    rgb = ((rgb - 0.5) * contrast + 0.5) * brightness
    if warmth != 0.0:
        rgb[..., 0] *= (1.0 + warmth * 0.55)
        rgb[..., 2] *= (1.0 - warmth * 0.45)
    out = u8.copy()
    out[..., :3] = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    return out


def add_micro_detail(
    albedo: np.ndarray,
    height: Optional[np.ndarray] = None,
    speckle_amp: float = 0.032,
    brush_amp: float = 0.022,
    brush_direction: str = "horizontal",
    height_amp: float = 0.025,
    seed: int = 0,
    periodic: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Inject crisp high-frequency illustrated-HD painterly micro-brush & mineral speckle
    into albedo (and optionally heightmap) so textures feel tactile up close at 1028x1028.
    """
    del periodic  # Underlying noise is inherently periodic; works cleanly on non-periodic UV islands too
    u8 = _to_u8_albedo(albedo)
    h, w, ch = u8.shape

    speckle_p = max(16, min(h, w) // 8)
    speckle = _noise.value_fbm((h, w), period=speckle_p, octaves=2, persistence=0.5, seed=seed + 503)

    if brush_direction == "vertical":
        bp = (max(16, w // 12), max(6, h // 48))
    else:
        bp = (max(6, w // 48), max(16, h // 12))
    brush = _noise.fbm((h, w), period=bp, octaves=3, persistence=0.55, seed=seed + 1009)

    if _noise._LIB is not None:
        out_albedo = np.empty_like(u8)
        in_h = np.ascontiguousarray(height, dtype=np.float32) if height is not None else None
        out_h = np.empty((h, w), dtype=np.float32) if in_h is not None else None
        _noise._LIB.fn_apply_micro_detail(
            _noise._u8_ptr(u8),
            _noise._u8_ptr(out_albedo),
            _noise._f32_ptr(in_h),
            _noise._f32_ptr(out_h),
            _noise._f32_ptr(speckle),
            _noise._f32_ptr(brush),
            h * w,
            ch,
            float(speckle_amp),
            float(brush_amp),
            float(height_amp),
        )
        return out_albedo, out_h

    mod = (speckle - 0.5) * (2.0 * speckle_amp) + (brush - 0.5) * (2.0 * brush_amp)
    rgb = u8[..., :3].astype(np.float32) * (1.0 + mod[..., None])
    out_albedo = u8.copy()
    out_albedo[..., :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    out_height = None
    if height is not None:
        h_mod = (speckle - 0.5) * (1.4 * height_amp) + (brush - 0.5) * (1.2 * height_amp)
        out_height = np.clip(np.asarray(height, dtype=np.float32) + h_mod, 0.0, 1.0).astype(np.float32)
    return out_albedo, out_height


def height_blend(
    h_base: np.ndarray,
    h_top: np.ndarray,
    weight: Union[np.ndarray, float],
    contrast: float = 0.15,
) -> np.ndarray:
    """
    Height-aware material transition mask in [0, 1] (e.g., moss filling stone
    crevices first, snow settling on raised facets).
    """
    w_arr = np.asarray(weight, dtype=np.float32)
    hb = np.asarray(h_base, dtype=np.float32) * (1.0 - w_arr)
    ht = np.asarray(h_top, dtype=np.float32) * w_arr
    # Smoothly favor whichever layer sits physically higher at each pixel
    c = max(float(contrast), 1e-4)
    return _noise.smoothstep(-c, c, (ht - hb) + (w_arr - 0.5) * 0.5)


# ---------- Normal Map & MER/MERS Packing ----------

def height_to_normal(
    height: np.ndarray,
    strength: float = 3.0,
    periodic: bool = True,
    convention: str = "directx",
    scale_invariant: bool = True,
) -> np.ndarray:
    """
    Convert a float32 heightmap in [0, 1] to a uint8 RGB tangent-space normal map
    using a high-precision 3x3 Scharr gradient kernel (OpenMP C accelerated).

    - convention="directx" (default, verified for Bedrock RTX & Vibrant Visuals):
        R = +X right (-dH/dx), G = -Y down (-dH/dy), B = +Z out, flat = (128, 128, 255).
    - convention="opengl":
        R = +X right (-dH/dx), G = +Y up (+dH/dy), B = +Z out.
    - scale_invariant=True scales slope by min(H, W) / 64.0 (~4.7cm relief per 1m block
      at strength=3.0) so `strength` produces consistent, crisp physical surface relief
      across 128px, 256px, and 1028px textures.
    """
    h_arr = np.ascontiguousarray(np.asarray(height, dtype=np.float32))
    if h_arr.ndim != 2:
        raise ValueError(f"height must be 2D (H, W), got shape {h_arr.shape}")
    h, w = h_arr.shape

    conv = convention.lower()
    if conv == "directx":
        flip_y = 0
    elif conv == "opengl":
        flip_y = 1
    else:
        raise ValueError(f"convention must be 'directx' or 'opengl', got {convention!r}")

    eff_strength = float(strength) * (min(h, w) / 64.0 if scale_invariant else 1.0)

    if _noise._LIB is not None:
        out = np.empty((h, w, 3), dtype=np.uint8)
        _noise._LIB.fn_height_to_normal(
            _noise._f32_ptr(h_arr),
            _noise._u8_ptr(out),
            w, h,
            eff_strength,
            1 if periodic else 0,
            flip_y,
        )
        return out

    # Vectorized NumPy fallback matching Scharr 3x3
    pad_mode = "wrap" if periodic else "edge"
    p = np.pad(h_arr, 1, mode=pad_mode)
    dx = (
        3.0 * (p[:-2, 2:] - p[:-2, :-2])
        + 10.0 * (p[1:-1, 2:] - p[1:-1, :-2])
        + 3.0 * (p[2:, 2:] - p[2:, :-2])
    ) / 32.0
    dy = (
        3.0 * (p[2:, :-2] - p[:-2, :-2])
        + 10.0 * (p[2:, 1:-1] - p[:-2, 1:-1])
        + 3.0 * (p[2:, 2:] - p[:-2, 2:])
    ) / 32.0

    nx = -dx * eff_strength
    ny = (dy if flip_y else -dy) * eff_strength
    nz = np.ones_like(nx)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    out = np.empty((h, w, 3), dtype=np.uint8)
    out[..., 0] = np.clip(np.floor(nx * 127.5 + 128.0), 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(np.floor(ny * 127.5 + 128.0), 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(np.floor(nz * 127.5 + 128.0), 128, 255).astype(np.uint8)
    return out


def renormalize_normal(normal_rgb: np.ndarray) -> np.ndarray:
    """Re-normalize a uint8 RGB tangent-space normal map (essential after downscaling)."""
    arr = np.ascontiguousarray(np.asarray(normal_rgb, dtype=np.uint8))
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"normal_rgb must have shape (H, W, 3), got {arr.shape}")
    if arr.shape[2] > 3:
        arr = np.ascontiguousarray(arr[..., :3])
    h, w = arr.shape[:2]

    if _noise._LIB is not None:
        out = np.empty((h, w, 3), dtype=np.uint8)
        _noise._LIB.fn_renormalize_normal(_noise._u8_ptr(arr), _noise._u8_ptr(out), w, h)
        return out

    v = (arr.astype(np.float32) - 127.5) / 127.5
    v[..., 2] = np.maximum(v[..., 2], 0.05)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    v = np.where(length > 1e-6, v / np.maximum(length, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    out = np.clip(np.floor(v * 127.5 + 128.0), 0, 255).astype(np.uint8)
    out[..., 2] = np.maximum(out[..., 2], 128)
    return out


def blend_normals(base_normal: np.ndarray, detail_normal: np.ndarray, detail_weight: float = 0.5) -> np.ndarray:
    """Whiteout tangent-space normal blending for layering detail onto a base normal map."""
    n1 = (np.asarray(base_normal[..., :3], dtype=np.float32) - 127.5) / 127.5
    n2 = (np.asarray(detail_normal[..., :3], dtype=np.float32) - 127.5) / 127.5
    w = float(np.clip(detail_weight, 0.0, 1.0))
    nx = n1[..., 0] + n2[..., 0] * w
    ny = n1[..., 1] + n2[..., 1] * w
    nz = np.maximum(n1[..., 2] * np.maximum(n2[..., 2], 0.1), 0.05)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    out = np.empty_like(base_normal[..., :3], dtype=np.uint8)
    out[..., 0] = np.clip(np.floor(nx * inv_len * 127.5 + 128.0), 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(np.floor(ny * inv_len * 127.5 + 128.0), 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(np.floor(nz * inv_len * 127.5 + 128.0), 128, 255).astype(np.uint8)
    return out


def pack_mer(
    metallic: Union[np.ndarray, float],
    emissive: Union[np.ndarray, float],
    roughness: Union[np.ndarray, float],
    subsurface: Optional[Union[np.ndarray, float]] = None,
    shape: Optional[Tuple[int, int]] = None,
    enforce_mers_mutex: bool = True,
) -> np.ndarray:
    """
    Pack Bedrock PBR MER (RGB uint8) or MERS (RGBA uint8) texture.

    - R = Metallic  [0, 255]
    - G = Emissive  [0, 255]
    - B = Roughness [0, 255]
    - A = Subsurface [0, 255] (only when `subsurface is not None`)

    When `enforce_mers_mutex=True` (default), strictly resolves per-pixel
    metalness vs subsurface exclusivity per Bedrock 1.21.30 Vibrant Visuals spec
    (higher value wins; tie favors subsurface; loser zeroed).
    """
    if shape is None:
        for ch in (metallic, emissive, roughness, subsurface):
            if ch is not None and not np.isscalar(ch):
                shape = np.asarray(ch).shape[:2]
                break
        if shape is None:
            raise ValueError("shape must be provided when all MER/MERS inputs are scalars")

    m = _to_f32_channel(metallic, shape)
    e = _to_f32_channel(emissive, shape)
    r = _to_f32_channel(roughness, shape)
    s = _to_f32_channel(subsurface, shape) if subsurface is not None else None

    if _noise._LIB is not None:
        ch = 4 if s is not None else 3
        out = np.empty((shape[0], shape[1], ch), dtype=np.uint8)
        _noise._LIB.fn_pack_mer(
            _noise._f32_ptr(m),
            _noise._f32_ptr(e),
            _noise._f32_ptr(r),
            _noise._f32_ptr(s),
            _noise._u8_ptr(out),
            shape[0] * shape[1],
            1 if enforce_mers_mutex else 0,
        )
        return out

    if s is None:
        out = np.empty((shape[0], shape[1], 3), dtype=np.uint8)
        out[..., 0] = np.clip(np.rint(m * 255.0), 0, 255).astype(np.uint8)
        out[..., 1] = np.clip(np.rint(e * 255.0), 0, 255).astype(np.uint8)
        out[..., 2] = np.clip(np.rint(r * 255.0), 0, 255).astype(np.uint8)
        return out

    if enforce_mers_mutex:
        metal_wins = m > s
        sub_wins = (s >= m) & (s > 0.0)
        s = np.where(metal_wins, 0.0, s)
        m = np.where(sub_wins, 0.0, m)

    out = np.empty((shape[0], shape[1], 4), dtype=np.uint8)
    out[..., 0] = np.clip(np.rint(m * 255.0), 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(np.rint(e * 255.0), 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(np.rint(r * 255.0), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.rint(s * 255.0), 0, 255).astype(np.uint8)
    return out


# ---------- PBRMaterial Container ----------

@dataclass
class PBRMaterial:
    """
    Complete PBR material container for Minecraft Bedrock Vibrant Visuals & RTX.

    Attributes:
        albedo: (H, W, 3) or (H, W, 4) uint8 RGB/RGBA base color.
        height: Optional (H, W) float32 heightmap in [0, 1] used to synthesize normals.
        metallic: Scalar float or (H, W) float32 in [0, 1].
        emissive: Scalar float or (H, W) float32 in [0, 1].
        roughness: Scalar float or (H, W) float32 in [0, 1].
        subsurface: Optional scalar float or (H, W) float32 in [0, 1] (enables MERS).
        normal: Optional explicit (H, W, 3) uint8 tangent-space normal map.
        normal_strength: Default strength passed to height_to_normal when normal is None.
        periodic: Whether borders wrap toroidally (True for blocks, False for UV entities).
        is_flipbook: True for vertically stacked animation strips (enables frame-by-frame resize).
        frame_count: Number of vertical frames when is_flipbook=True (defaults to H // W).
    """

    albedo: np.ndarray
    height: Optional[np.ndarray] = None
    metallic: Union[np.ndarray, float] = 0.0
    emissive: Union[np.ndarray, float] = 0.0
    roughness: Union[np.ndarray, float] = 0.75
    subsurface: Optional[Union[np.ndarray, float]] = None
    normal: Optional[np.ndarray] = None
    normal_strength: float = 3.0
    periodic: bool = True
    is_flipbook: bool = False
    frame_count: Optional[int] = None

    def __post_init__(self) -> None:
        self.albedo = _to_u8_albedo(self.albedo)
        h, w = self.albedo.shape[:2]
        if self.height is not None:
            self.height = _to_f32_channel(self.height, (h, w))
        self.metallic = _to_f32_channel(self.metallic, (h, w))
        self.emissive = _to_f32_channel(self.emissive, (h, w))
        self.roughness = _to_f32_channel(self.roughness, (h, w))
        if self.subsurface is not None:
            self.subsurface = _to_f32_channel(self.subsurface, (h, w))
        if self.normal is not None:
            n = np.ascontiguousarray(np.asarray(self.normal, dtype=np.uint8))
            if n.shape != (h, w, 3):
                raise ValueError(f"normal shape {n.shape} must match albedo {(h, w, 3)}")
            self.normal = n
        if self.is_flipbook and self.frame_count is None:
            if h % w == 0 and h >= w:
                self.frame_count = h // w
            else:
                self.frame_count = 1

    @property
    def shape(self) -> Tuple[int, int]:
        return self.albedo.shape[:2]

    @property
    def has_subsurface(self) -> bool:
        return self.subsurface is not None

    @property
    def has_alpha(self) -> bool:
        return self.albedo.shape[2] == 4

    def resolve_normal(self, convention: str = "directx") -> Optional[np.ndarray]:
        """Return explicit normal map or compute it from heightmap."""
        if self.normal is not None:
            return self.normal
        if self.height is not None:
            return height_to_normal(
                self.height,
                strength=self.normal_strength,
                periodic=self.periodic,
                convention=convention,
            )
        return None

    def pack_mer(self, enforce_mers_mutex: bool = True) -> np.ndarray:
        """Pack material MER (RGB) or MERS (RGBA) uint8 image."""
        return pack_mer(
            self.metallic,
            self.emissive,
            self.roughness,
            subsurface=self.subsurface,
            shape=self.shape,
            enforce_mers_mutex=enforce_mers_mutex,
        )


def blend_materials(base: PBRMaterial, top: PBRMaterial, mask: np.ndarray) -> PBRMaterial:
    """Composite two PBRMaterials cleanly using a float32 mask in [0, 1]."""
    if base.shape != top.shape:
        raise ValueError(f"Material shapes do not match: {base.shape} vs {top.shape}")
    m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    m3 = m[..., None]

    # Match RGB vs RGBA channels cleanly
    if base.has_alpha or top.has_alpha:
        def _to_rgba(a: np.ndarray) -> np.ndarray:
            if a.shape[2] == 4:
                return a.astype(np.float32)
            out = np.empty((a.shape[0], a.shape[1], 4), dtype=np.float32)
            out[..., :3] = a
            out[..., 3] = 255.0
            return out
        alb = _to_rgba(base.albedo) * (1.0 - m3) + _to_rgba(top.albedo) * m3
    else:
        alb = base.albedo.astype(np.float32) * (1.0 - m3) + top.albedo.astype(np.float32) * m3
    alb_u8 = np.clip(np.rint(alb), 0, 255).astype(np.uint8)

    h = None
    if base.height is not None and top.height is not None:
        h = (base.height * (1.0 - m) + top.height * m).astype(np.float32)
    elif base.height is not None:
        h = base.height.copy()
    elif top.height is not None:
        h = top.height.copy()

    met = (base.metallic * (1.0 - m) + top.metallic * m).astype(np.float32)
    emi = (base.emissive * (1.0 - m) + top.emissive * m).astype(np.float32)
    rgh = (base.roughness * (1.0 - m) + top.roughness * m).astype(np.float32)

    sub = None
    if base.subsurface is not None or top.subsurface is not None:
        sb = base.subsurface if base.subsurface is not None else np.zeros(base.shape, dtype=np.float32)
        st = top.subsurface if top.subsurface is not None else np.zeros(base.shape, dtype=np.float32)
        sub = (sb * (1.0 - m) + st * m).astype(np.float32)

    norm = None
    if base.normal is not None and top.normal is not None:
        nb = (base.normal.astype(np.float32) - 127.5) / 127.5
        nt = (top.normal.astype(np.float32) - 127.5) / 127.5
        nbld = nb * (1.0 - m3) + nt * m3
        ln = np.maximum(np.linalg.norm(nbld, axis=-1, keepdims=True), 1e-6)
        nbld /= ln
        norm = np.clip(np.floor(nbld * 127.5 + 128.0), 0, 255).astype(np.uint8)
        norm[..., 2] = np.maximum(norm[..., 2], 128)

    return PBRMaterial(
        albedo=alb_u8,
        height=h,
        metallic=met,
        emissive=emi,
        roughness=rgh,
        subsurface=sub,
        normal=norm,
        normal_strength=0.5 * (base.normal_strength + top.normal_strength),
        periodic=base.periodic and top.periodic,
        is_flipbook=base.is_flipbook or top.is_flipbook,
        frame_count=base.frame_count or top.frame_count,
    )


# ---------- Export Configuration & Multi-Profile Subpack Writer ----------

@dataclass
class SubpackProfile:
    """Configuration for a derived lower-resolution Bedrock subpack profile."""

    name: str
    root_dir: Path
    target_size: int
    write_normal: bool = True
    unsharp_radius: float = 1.0
    unsharp_percent: int = 75
    unsharp_threshold: int = 3
    compact_uniform_mer: bool = False
    uniform_mer_std_threshold: float = 0.035
    compress_level: int = 6

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)


@dataclass
class ExportConfig:
    """
    Configurable pack & subpack export layout.

    Default layout (verified against Bedrock subpack override semantics):
      - Master Ultra (1028x1028) -> `pack_root` (so `subpacks/ultra/` needs no duplicate PNGs)
      - Vibrant Mobile (256x256) -> `pack_root / "subpacks/vibrant"` (full PBR + re-normalized normal)
      - Performance (128x128)    -> `pack_root / "subpacks/performance"` (albedo + MER/MERS, omits normal)
    """

    pack_root: Path
    master_root: Optional[Path] = None
    format_version: str = "1.21.30"
    compress_level: int = 6
    write_subpacks: bool = True
    normal_convention: str = "directx"
    subpacks: List[SubpackProfile] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.pack_root = Path(self.pack_root)
        if self.master_root is None:
            self.master_root = self.pack_root
        else:
            self.master_root = Path(self.master_root)
        if not self.subpacks and self.write_subpacks:
            self.subpacks = [
                SubpackProfile(
                    name="vibrant",
                    root_dir=self.pack_root / "subpacks" / "vibrant",
                    target_size=256,
                    write_normal=True,
                    unsharp_radius=1.0,
                    unsharp_percent=75,
                    unsharp_threshold=3,
                    compact_uniform_mer=False,
                    compress_level=self.compress_level,
                ),
                SubpackProfile(
                    name="performance",
                    root_dir=self.pack_root / "subpacks" / "performance",
                    target_size=128,
                    write_normal=False,
                    unsharp_radius=0.8,
                    unsharp_percent=50,
                    unsharp_threshold=3,
                    compact_uniform_mer=True,
                    uniform_mer_std_threshold=0.035,
                    compress_level=self.compress_level,
                ),
            ]

    @classmethod
    def default(cls, pack_root: Union[str, Path], compress_level: int = 6) -> "ExportConfig":
        return cls(pack_root=Path(pack_root), compress_level=compress_level, write_subpacks=True)


def _compute_scaled_dims(
    h: int, w: int, target_size: int, is_flipbook: bool = False, frame_count: Optional[int] = None
) -> Tuple[int, int, int]:
    """Return (new_h, new_w, n_frames) preserving aspect ratios and flipbook frame grids."""
    if is_flipbook:
        n_frames = frame_count if (frame_count and frame_count > 0) else max(1, h // max(1, w))
        frame_h = h // n_frames
        frame_w = w
        if max(frame_h, frame_w) <= target_size:
            return h, w, n_frames
        scale = target_size / float(max(frame_h, frame_w))
        nf_h = max(1, int(round(frame_h * scale)))
        nf_w = max(1, int(round(frame_w * scale)))
        return nf_h * n_frames, nf_w, n_frames

    if max(h, w) <= target_size:
        return h, w, 1
    scale = target_size / float(max(h, w))
    return max(1, int(round(h * scale))), max(1, int(round(w * scale))), 1


def _is_discrete_alpha_mask(alpha: np.ndarray) -> bool:
    """
    Detect discrete alpha masks that MUST use NEAREST resizing to preserve exact
    magic values: binary cutouts {0,255}, grass_side overlay {0,255}, dye masks
    (wolf alpha=1, sheep alpha=3, cat alpha=4), and emissive-alpha mobs (alpha=3).
    """
    uniq = np.unique(alpha)
    if len(uniq) <= 8:
        return True
    # Also treat as discrete if low magic alpha values (1..15) make up a meaningful region
    low_mask_frac = float(np.mean((alpha >= 1) & (alpha <= 15)))
    if low_mask_frac >= 0.01 and len(uniq) <= 32:
        return True
    return False


def _enforce_mers_mutex_u8(mers_u8: np.ndarray) -> np.ndarray:
    """Re-enforce Bedrock 1.21.30 per-pixel M vs S mutual exclusion on uint8 RGBA MERS."""
    out = mers_u8.copy()
    m = out[..., 0]
    s = out[..., 3]
    metal_wins = m > s
    sub_wins = (s >= m) & (s > 0)
    out[..., 3] = np.where(metal_wins, np.uint8(0), s)
    out[..., 0] = np.where(sub_wins, np.uint8(0), m)
    return out


def _resize_array(
    arr: np.ndarray,
    new_h: int,
    new_w: int,
    is_flipbook: bool = False,
    n_frames: int = 1,
    unsharp: Optional[Tuple[float, int, int]] = None,
    is_normal: bool = False,
    is_mer: bool = False,
    alpha_resize_mode: str = "auto",
) -> np.ndarray:
    """
    High-craft channel-independent downscaler (NEVER uses Pillow RGBA premultiplied
    resize, which wipes RGB when A=0 on MERS/grass_side and corrupts alpha=1..4 mobs).

    - RGB is always resized independently as mode="RGB" with LANCZOS (+ optional UnsharpMask).
    - For 4-channel MERS (`is_mer=True`), the 4th (Subsurface) channel is resized
      independently as mode="L" with LANCZOS and Bedrock M/S mutex is re-enforced.
    - For 4-channel Albedo RGBA, Alpha is resized independently as mode="L":
      using NEAREST for discrete masks (cutout / overlay / dye alpha=1..4 / emissive
      alpha=3) and LANCZOS for smooth continuous translucency (water / glass / fire).
    - For Normal maps (`is_normal=True`), vectors are re-normalized to unit length.
    """
    h, w = arr.shape[:2]
    if h == new_h and w == new_w:
        return arr

    def _resize_single(tile: np.ndarray, th: int, tw: int) -> np.ndarray:
        has_alpha = tile.ndim == 3 and tile.shape[2] == 4

        rgb_img = Image.fromarray(np.ascontiguousarray(tile[..., :3]), mode="RGB").resize(
            (tw, th), Image.Resampling.LANCZOS
        )
        if unsharp is not None and not is_normal and not is_mer:
            r_rad, pct, thresh = unsharp
            rgb_img = rgb_img.filter(
                ImageFilter.UnsharpMask(radius=r_rad, percent=pct, threshold=thresh)
            )
        rgb_res = np.asarray(rgb_img, dtype=np.uint8)

        if not has_alpha:
            if is_normal:
                rgb_res = renormalize_normal(rgb_res)
            return rgb_res

        # Resize 4th channel completely independently (zero RGB premultiplication!)
        ch4 = np.ascontiguousarray(tile[..., 3])
        if is_mer:
            a_filter = Image.Resampling.LANCZOS
        elif alpha_resize_mode == "nearest":
            a_filter = Image.Resampling.NEAREST
        elif alpha_resize_mode == "lanczos":
            a_filter = Image.Resampling.LANCZOS
        else:
            a_filter = (
                Image.Resampling.NEAREST
                if _is_discrete_alpha_mask(ch4)
                else Image.Resampling.LANCZOS
            )

        a_res = np.asarray(
            Image.fromarray(ch4, mode="L").resize((tw, th), a_filter),
            dtype=np.uint8,
        )
        out = np.empty((th, tw, 4), dtype=np.uint8)
        out[..., :3] = rgb_res
        out[..., 3] = a_res
        if is_mer:
            out = _enforce_mers_mutex_u8(out)
        return out

    if is_flipbook and n_frames > 1:
        src_fh = h // n_frames
        dst_fh = new_h // n_frames
        frames_out = [
            _resize_single(arr[i * src_fh : (i + 1) * src_fh], dst_fh, new_w)
            for i in range(n_frames)
        ]
        return np.concatenate(frames_out, axis=0)

    return _resize_single(arr, new_h, new_w)


def _save_png(arr: np.ndarray, path: Path, compress_level: int = 6) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "RGBA" if (arr.ndim == 3 and arr.shape[2] == 4) else "RGB"
    img = Image.fromarray(arr, mode=mode)
    img.save(path, format="PNG", compress_level=compress_level)
    return path


def _build_texture_set_json(
    base_name: str,
    format_version: str,
    mer_key: str,
    mer_value: Union[str, List[int]],
    normal_name: Optional[str],
) -> Dict[str, object]:
    """Build and validate a Bedrock 1.21.30+ `.texture_set.json` dictionary."""
    if mer_key not in ("metalness_emissive_roughness", "metalness_emissive_roughness_subsurface"):
        raise ValueError(f"Invalid MER key: {mer_key}")
    ts: Dict[str, object] = {
        "color": base_name,
        mer_key: mer_value,
    }
    if normal_name is not None:
        ts["normal"] = normal_name
    return {
        "format_version": format_version,
        "minecraft:texture_set": ts,
    }


def _maybe_uniform_mer(mer_u8: np.ndarray, std_threshold: float) -> Optional[List[int]]:
    """Return uniform [M, E, R] or [M, E, R, S] int list if all channels are near-uniform."""
    f = mer_u8.astype(np.float32) / 255.0
    if float(f.std(axis=(0, 1)).max()) <= std_threshold:
        means = np.clip(np.rint(mer_u8.mean(axis=(0, 1))), 0, 255).astype(int).tolist()
        return means
    return None


def write_texture_set(
    out_dir: Union[str, Path],
    base_name: str,
    material: PBRMaterial,
    format_version: str = "1.21.30",
    write_subpacks: bool = True,
    config: Optional[ExportConfig] = None,
    rel_subdir: Optional[Union[str, Path]] = None,
    write_normal: bool = True,
    compress_level: int = 6,
    parallel_io: bool = True,
) -> Dict[str, Dict[str, Path]]:
    """
    Write a complete Bedrock PBR texture set (albedo + MER/MERS + normal + `.texture_set.json`)
    at Ultra master resolution, plus optional high-craft subpacks (Vibrant 256, Performance 128).

    Args:
        out_dir: Target directory for the Ultra master files (e.g., `<pack>/textures/blocks`).
        base_name: Texture stem without extension (e.g., `"stone"`, `"diamond_ore"`).
        material: `PBRMaterial` instance.
        format_version: `.texture_set.json` format_version (default `"1.21.30"`).
        write_subpacks: If True, also writes derived subpacks (Vibrant 256 & Performance 128).
        config: Optional `ExportConfig` controlling pack_root, subpack roots, and profiles.
        rel_subdir: Optional relative path inside subpacks (inferred automatically from `out_dir`
            and `config.master_root` when omitted).
        write_normal: Whether to write a normal map on master/profiles that support normals.
        compress_level: PNG zlib compression level (default 6).
        parallel_io: Parallelize PNG writes across threads (Pillow releases GIL during zlib).

    Returns:
        Dict mapping profile name (`"ultra"`, `"vibrant"`, `"performance"`, ...) to written file paths.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fmt_ver = config.format_version if config is not None else format_version
    comp = config.compress_level if config is not None else compress_level
    conv = config.normal_convention if config is not None else "directx"

    albedo_u8 = material.albedo
    mer_u8 = material.pack_mer(enforce_mers_mutex=True)
    normal_u8 = material.resolve_normal(convention=conv) if write_normal else None

    is_mers = material.has_subsurface
    mer_suffix = "_mers" if is_mers else "_mer"
    mer_key = "metalness_emissive_roughness_subsurface" if is_mers else "metalness_emissive_roughness"
    mer_stem = f"{base_name}{mer_suffix}"
    normal_stem = f"{base_name}_normal" if normal_u8 is not None else None

    # Resolve subpack profiles
    profiles: List[SubpackProfile] = []
    if write_subpacks:
        if config is not None:
            profiles = list(config.subpacks)
        else:
            profiles = [
                SubpackProfile(
                    name="vibrant",
                    root_dir=out_path / "subpacks" / "vibrant",
                    target_size=256,
                    write_normal=True,
                    unsharp_radius=1.0,
                    unsharp_percent=75,
                    unsharp_threshold=3,
                    compact_uniform_mer=False,
                    compress_level=comp,
                ),
                SubpackProfile(
                    name="performance",
                    root_dir=out_path / "subpacks" / "performance",
                    target_size=128,
                    write_normal=False,
                    unsharp_radius=0.8,
                    unsharp_percent=50,
                    unsharp_threshold=3,
                    compact_uniform_mer=True,
                    uniform_mer_std_threshold=0.035,
                    compress_level=comp,
                ),
            ]

    # Determine relative directory for mirroring into subpacks
    if rel_subdir is not None:
        sub_rel = Path(rel_subdir)
    elif config is not None and config.master_root is not None:
        try:
            sub_rel = out_path.resolve().relative_to(config.master_root.resolve())
        except ValueError:
            sub_rel = Path(".")
    else:
        sub_rel = Path(".")

    # Collect PNG write jobs and JSON write specs
    png_jobs: List[Tuple[np.ndarray, Path, int]] = []
    json_jobs: List[Tuple[Dict[str, object], Path]] = []
    written: Dict[str, Dict[str, Path]] = {}

    # 1. Ultra Master
    ultra_files: Dict[str, Path] = {}
    alb_path = out_path / f"{base_name}.png"
    mer_path = out_path / f"{mer_stem}.png"
    png_jobs.append((albedo_u8, alb_path, comp))
    png_jobs.append((mer_u8, mer_path, comp))
    ultra_files["color"] = alb_path
    ultra_files["mer"] = mer_path

    if normal_u8 is not None and normal_stem is not None:
        nrm_path = out_path / f"{normal_stem}.png"
        png_jobs.append((normal_u8, nrm_path, comp))
        ultra_files["normal"] = nrm_path

    ts_path = out_path / f"{base_name}.texture_set.json"
    json_jobs.append((
        _build_texture_set_json(base_name, fmt_ver, mer_key, mer_stem, normal_stem),
        ts_path,
    ))
    ultra_files["texture_set"] = ts_path
    written["ultra"] = ultra_files

    # 2. Subpacks (Vibrant 256, Performance 128, or custom)
    h, w = albedo_u8.shape[:2]
    for prof in profiles:
        sp_dir = prof.root_dir / sub_rel
        sp_dir.mkdir(parents=True, exist_ok=True)
        sp_files: Dict[str, Path] = {}

        nh, nw, nf = _compute_scaled_dims(
            h, w, prof.target_size,
            is_flipbook=material.is_flipbook,
            frame_count=material.frame_count,
        )
        unsharp = (
            (prof.unsharp_radius, prof.unsharp_percent, prof.unsharp_threshold)
            if prof.unsharp_percent > 0
            else None
        )

        sp_alb = _resize_array(
            albedo_u8, nh, nw,
            is_flipbook=material.is_flipbook, n_frames=nf,
            unsharp=unsharp, is_normal=False,
        )
        sp_alb_path = sp_dir / f"{base_name}.png"
        png_jobs.append((sp_alb, sp_alb_path, prof.compress_level))
        sp_files["color"] = sp_alb_path

        # MER / MERS (either uniform JSON array in performance mode or downscaled PNG)
        uniform_vals = (
            _maybe_uniform_mer(mer_u8, prof.uniform_mer_std_threshold)
            if prof.compact_uniform_mer
            else None
        )
        if uniform_vals is not None:
            mer_json_val: Union[str, List[int]] = uniform_vals
        else:
            sp_mer = _resize_array(
                mer_u8, nh, nw,
                is_flipbook=material.is_flipbook, n_frames=nf,
                unsharp=None, is_normal=False, is_mer=True,
            )
            sp_mer_path = sp_dir / f"{mer_stem}.png"
            png_jobs.append((sp_mer, sp_mer_path, prof.compress_level))
            sp_files["mer"] = sp_mer_path
            mer_json_val = mer_stem

        sp_normal_stem: Optional[str] = None
        if prof.write_normal and normal_u8 is not None and normal_stem is not None:
            sp_nrm = _resize_array(
                normal_u8, nh, nw,
                is_flipbook=material.is_flipbook, n_frames=nf,
                unsharp=None, is_normal=True,
            )
            sp_nrm_path = sp_dir / f"{normal_stem}.png"
            png_jobs.append((sp_nrm, sp_nrm_path, prof.compress_level))
            sp_files["normal"] = sp_nrm_path
            sp_normal_stem = normal_stem

        sp_ts_path = sp_dir / f"{base_name}.texture_set.json"
        json_jobs.append((
            _build_texture_set_json(base_name, fmt_ver, mer_key, mer_json_val, sp_normal_stem),
            sp_ts_path,
        ))
        sp_files["texture_set"] = sp_ts_path
        written[prof.name] = sp_files

    # Execute PNG & JSON writes
    if parallel_io and len(png_jobs) > 1:
        pool = _get_io_pool()
        futs = [pool.submit(_save_png, arr, path, cl) for arr, path, cl in png_jobs]
        for payload, jpath in json_jobs:
            jpath.parent.mkdir(parents=True, exist_ok=True)
            jpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        for f in futs:
            f.result()
    else:
        for arr, path, cl in png_jobs:
            _save_png(arr, path, cl)
        for payload, jpath in json_jobs:
            jpath.parent.mkdir(parents=True, exist_ok=True)
            jpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return written
