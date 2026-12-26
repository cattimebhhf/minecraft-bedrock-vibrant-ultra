"""
common.py - Shared procedural synthesis primitives, vanilla reference guide
extractors, and cached base materials for `blocks_natural_ores`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

from generator.core import (
    PBRMaterial,
    add_micro_detail,
    anisotropic_grain,
    apply_cavity_ao,
    apply_edge_highlight,
    bleed_rgb_into_transparent,
    color_ramp,
    domain_warp_fbm,
    fbm,
    height_blend,
    height_to_normal,
    load_vanilla_ref,
    normalize01,
    remap,
    ridged_fbm,
    smoothstep,
    turbulence,
    value_fbm,
    vibrant_harmonize,
    voronoi,
)

PROJECT_ROOT = Path("/home/antigravity/vibrant_ultra_pack")
PACK_ROOT = PROJECT_ROOT / "pack"
INVENTORY_PATH = PROJECT_ROOT / "ref" / "vanilla_inventory.json"
VANILLA_BLOCKS_ROOT = PROJECT_ROOT / "ref" / "bedrock-samples" / "resource_pack" / "textures" / "blocks"

_BASE_CACHE: Dict[Tuple[str, int, int], PBRMaterial] = {}


def seed_for(name: str, salt: int = 0) -> int:
    """Deterministic uint32 seed derived from texture ID."""
    digest = hashlib.sha256(f"vibrant_ultra:{name}:{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def uv_grids(size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (u, v) float32 grids in [0, 1) of shape (size, size)."""
    coord = (np.arange(size, dtype=np.float32) + 0.5) / np.float32(size)
    u = np.broadcast_to(coord[None, :], (size, size))
    v = np.broadcast_to(coord[:, None], (size, size))
    return u, v


def periodic_gaussian(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Periodic 2D Gaussian blur (wrap mode)."""
    if sigma <= 0.0:
        return arr.astype(np.float32, copy=False)
    return ndimage.gaussian_filter(np.asarray(arr, dtype=np.float32), sigma=sigma, mode="wrap").astype(np.float32)


def lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Linear interpolation a * (1 - t) + b * t in float32."""
    return (a * (1.0 - t) + b * t).astype(np.float32)


def mix_rgb(rgb_a: np.ndarray, rgb_b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mix two uint8 (H, W, 3) RGB images with float32 mask in [0, 1]."""
    m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)[..., None]
    out = rgb_a.astype(np.float32) * (1.0 - m) + rgb_b.astype(np.float32) * m
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def tint_rgb(rgb: np.ndarray, gain_rgb: Tuple[float, float, float]) -> np.ndarray:
    """Multiply uint8 RGB image by per-channel gain tuple."""
    f = rgb.astype(np.float32)
    f[..., 0] *= float(gain_rgb[0])
    f[..., 1] *= float(gain_rgb[1])
    f[..., 2] *= float(gain_rgb[2])
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def to_neutral_grayscale(rgb_or_luma: np.ndarray, lo: float = 98.0, hi: float = 212.0) -> np.ndarray:
    """
    Convert scalar [0, 1] or RGB uint8 array into strictly neutral grayscale
    (R == G == B) calibrated for Minecraft Bedrock biome tinting.
    """
    arr = np.asarray(rgb_or_luma, dtype=np.float32)
    if arr.ndim == 3:
        luma = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]) / 255.0
    else:
        luma = np.clip(arr, 0.0, 1.0)
    g = np.clip(np.rint(lo + luma * (hi - lo)), 0, 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def bevel_frame(
    size: int,
    border_frac: float = 0.058,
    bevel_frac: float = 0.045,
    groove_depth: float = 0.32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create crisp seamless architectural tile bevel around block borders.
    Returns (height_delta, groove_mask, bevel_mask).
    """
    u, v = uv_grids(size)
    dx = np.minimum(u, 1.0 - u)
    dy = np.minimum(v, 1.0 - v)
    d = np.minimum(dx, dy)

    groove = 1.0 - smoothstep(border_frac * 0.18, border_frac * 0.45, d)
    ramp = smoothstep(border_frac * 0.35, border_frac + bevel_frac, d)
    bevel = np.clip((1.0 - groove) * (1.0 - smoothstep(border_frac + bevel_frac * 0.65, border_frac + bevel_frac * 1.15, d)), 0.0, 1.0)
    height_mod = -groove_depth * (1.0 - ramp)
    return height_mod.astype(np.float32), groove.astype(np.float32), bevel.astype(np.float32)


def make_overhang_mask(
    size: int,
    mean_depth: float = 0.22,
    wave_amp: float = 0.085,
    seed: int = 0,
    blade_jaggedness: float = 0.055,
    sharpness: float = 0.014,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a 100% horizontally periodic scalloped overhang mask from the top edge
    (for grass_side, dirt_podzol_side, mycelium_side, grass_side_snowed, etc.).

    Returns:
      - mask: float32 in [0, 1] (1 = overhanging top material, 0 = lower dirt)
      - shadow_under: float32 in [0, 1] soft contact shadow band directly under lip
    """
    u, v = uv_grids(size)
    # Periodic 1D profile along u (row 0 of periodic 2D fBm guarantees wrap!)
    n_coarse = fbm((16, size), period=(4, 5), octaves=4, persistence=0.55, seed=seed + 11)[0]
    n_med = fbm((16, size), period=(4, 14), octaves=3, persistence=0.55, seed=seed + 29)[0]
    n_fine = ridged_fbm((16, size), period=(4, 38), octaves=3, persistence=0.55, seed=seed + 53)[0]

    # Periodic scalloped wave matching Minecraft's iconic hanging turf tongues
    tongue = (
        mean_depth
        + (n_coarse - 0.5) * 2.0 * wave_amp
        + (n_med - 0.5) * 2.0 * (wave_amp * 0.55)
        + (n_fine - 0.35) * blade_jaggedness
    )
    tongue_2d = tongue[None, :]
    # Subtle micro-displacement along blades
    micro_v = (fbm(size, period=(32, 12), octaves=3, seed=seed + 71) - 0.5) * (blade_jaggedness * 0.42)
    dist = v - (tongue_2d + micro_v)

    mask = 1.0 - smoothstep(-sharpness, sharpness, dist)
    # Soft ambient shadow band directly below overhang lip
    shadow_under = (1.0 - mask) * np.exp(-np.clip(dist, 0.0, 1.0) / max(0.035, wave_amp * 0.55))
    shadow_under = np.where(dist > -sharpness, shadow_under, 0.0).astype(np.float32)
    return mask.astype(np.float32), np.clip(shadow_under, 0.0, 1.0).astype(np.float32)


def load_vanilla_rgba(rel_name: str) -> np.ndarray:
    """Load vanilla block PNG/TGA as RGBA uint8 array."""
    p = VANILLA_BLOCKS_ROOT / rel_name
    if not p.exists():
        raise FileNotFoundError(f"Vanilla reference missing: {p}")
    return np.asarray(Image.open(p).convert("RGBA"), dtype=np.uint8)


def upscale_channel(arr: np.ndarray, size: int, resample: Image.Resampling = Image.Resampling.BICUBIC) -> np.ndarray:
    """Resize a 2D float32 or uint8 array cleanly to (size, size)."""
    if arr.dtype == np.uint8:
        img = Image.fromarray(arr, mode="L")
        return np.asarray(img.resize((size, size), resample), dtype=np.uint8)
    img = Image.fromarray(arr.astype(np.float32), mode="F")
    return np.asarray(img.resize((size, size), resample), dtype=np.float32)


def vanilla_cutout_alpha(rel_name: str, size: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract exact UV-aligned cutout alpha mask (uint8 0/255) and normalized
    interior distance field [0, 1] from a vanilla block texture.
    """
    ref = load_vanilla_ref(VANILLA_BLOCKS_ROOT / rel_name)
    alpha_src = Image.fromarray(ref.rgba[..., 3], mode="L")
    a_up = np.asarray(alpha_src.resize((size, size), Image.Resampling.NEAREST), dtype=np.uint8)
    alpha_u8 = np.where(a_up >= 128, np.uint8(255), np.uint8(0))
    inside = alpha_u8 > 0
    if np.any(inside) and not np.all(inside):
        dist = ndimage.distance_transform_edt(inside).astype(np.float32)
        edge_dist = (dist / max(float(dist.max()), 1.0)).astype(np.float32)
    else:
        edge_dist = np.ones((size, size), dtype=np.float32)
    return alpha_u8, edge_dist


def vanilla_sculpt_guide(
    rel_name: str,
    size: int,
    sharpness: float = 0.20,
    blur_sigma: float = 9.0,
    periodic: bool = True,
    periodic_x: Optional[bool] = None,
    periodic_y: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Derive a smooth, seamless HD architectural relief & color zone guide from a 16x16
    vanilla texture (for chiseled/carved stone, reinforced deepslate, sculk, ancient debris).

    Uses wrap-padded bicubic resampling along periodic axes + wrap-mode Gaussian
    smoothing so carved silhouettes are crisp sculpted HD reliefs (zero blocky 16x16
    stair-stepping) AND wrap seamlessly across tile borders with zero edge jump.

    Returns:
      - relief: float32 [0, 1] crisp high-res sculpted height/groove guide
      - guide_rgb: uint8 (size, size, 3) alpha-bled smooth color guide
      - alpha_u8: uint8 (size, size) exact nearest-neighbor vanilla alpha
    """
    px = periodic if periodic_x is None else periodic_x
    py = periodic if periodic_y is None else periodic_y

    rgba = load_vanilla_rgba(rel_name)
    alpha_u8 = upscale_channel(rgba[..., 3], size, Image.Resampling.NEAREST)
    bled = bleed_rgb_into_transparent(rgba, alpha_threshold=0) if np.any(rgba[..., 3] == 0) else rgba
    src_rgb = bled[..., :3]
    sh, sw = src_rgb.shape[:2]

    # Pad 2 vanilla texels on each side with wrap (periodic) or edge (clamped) before bicubic resize!
    pad = 2
    padded = np.pad(src_rgb, ((pad, pad), (0, 0), (0, 0)), mode="wrap" if py else "edge")
    padded = np.pad(padded, ((0, 0), (pad, pad), (0, 0)), mode="wrap" if px else "edge")
    ph, pw = padded.shape[:2]
    # Upscale padded grid so the inner (sh, sw) maps cleanly onto exact (size, size)
    up_w = int(round(size * (pw / float(sw))))
    up_h = int(round(size * (ph / float(sh))))
    x0 = int(round(size * (pad / float(sw))))
    y0 = int(round(size * (pad / float(sh))))

    pad_img = Image.fromarray(padded, mode="RGB")
    rgb_bicubic = np.asarray(pad_img.resize((up_w, up_h), Image.Resampling.BICUBIC), dtype=np.float32)[y0 : y0 + size, x0 : x0 + size]
    rgb_nearest = np.asarray(pad_img.resize((up_w, up_h), Image.Resampling.NEAREST), dtype=np.float32)[y0 : y0 + size, x0 : x0 + size]

    s = max(1.5, blur_sigma * (size / 1028.0))
    # Smooth along Y then X with exact per-axis boundary mode!
    rgb_near_soft = ndimage.gaussian_filter1d(rgb_nearest, sigma=s, axis=0, mode="wrap" if py else "nearest")
    rgb_near_soft = ndimage.gaussian_filter1d(rgb_near_soft, sigma=s, axis=1, mode="wrap" if px else "nearest")
    rgb_bic_soft = ndimage.gaussian_filter1d(rgb_bicubic, sigma=s * 0.55, axis=0, mode="wrap" if py else "nearest")
    rgb_bic_soft = ndimage.gaussian_filter1d(rgb_bic_soft, sigma=s * 0.55, axis=1, mode="wrap" if px else "nearest")

    w_near = float(np.clip(sharpness, 0.0, 0.5))
    rgb_mix = w_near * rgb_near_soft + (1.0 - w_near) * rgb_bic_soft

    # Seam-harmonize outer 3% border along periodic axes so asymmetric vanilla border shading wraps cleanly!
    margin = max(6, int(round(size * 0.032)))
    if px:
        left_avg = 0.5 * (rgb_mix[:, :margin] + rgb_mix[:, -margin:][:, ::-1])
        ramp = smoothstep(0.0, 1.0, np.linspace(0.0, 1.0, margin, dtype=np.float32))[None, :, None]
        rgb_mix[:, :margin] = left_avg * (1.0 - ramp) + rgb_mix[:, :margin] * ramp
        rgb_mix[:, -margin:] = left_avg[:, ::-1] * (1.0 - ramp[:, ::-1]) + rgb_mix[:, -margin:] * ramp[:, ::-1]
    if py:
        top_avg = 0.5 * (rgb_mix[:margin, :] + rgb_mix[-margin:, :][::-1, :])
        ramp = smoothstep(0.0, 1.0, np.linspace(0.0, 1.0, margin, dtype=np.float32))[:, None, None]
        rgb_mix[:margin, :] = top_avg * (1.0 - ramp) + rgb_mix[:margin, :] * ramp
        rgb_mix[-margin:, :] = top_avg[::-1, :] * (1.0 - ramp[::-1, :]) + rgb_mix[-margin:, :] * ramp[::-1, :]

    guide_rgb = np.clip(np.rint(rgb_mix), 0, 255).astype(np.uint8)

    luma = (0.299 * rgb_mix[..., 0] + 0.587 * rgb_mix[..., 1] + 0.114 * rgb_mix[..., 2]) / 255.0
    vis = alpha_u8 > 0
    if np.any(vis):
        lo = float(np.percentile(luma[vis], 3))
        hi = float(np.percentile(luma[vis], 97))
        relief = np.clip((luma - lo) / max(hi - lo, 0.04), 0.0, 1.0).astype(np.float32)
    else:
        relief = normalize01(luma)
    return relief, guide_rgb, alpha_u8


def extract_vanilla_ore_guide(
    rel_name: str,
    ore_kind: str,
    size: int,
    seed: int,
    crystal_cells: int = 22,
    angular: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Use Mojang's exact vanilla ore PNG + *_mers.tga as a layout guide to sculpt
    crisp, multi-faceted 1028x1028 HD mineral crystals / metallic veins nestled
    inside fractured pockets of the host rock.

    Returns:
      - ore_mask: float32 [0, 1] crisp faceted mineral cluster silhouette
      - socket_mask: float32 [0, 1] recessed rock fracture ring around pockets
      - crystal_height: float32 [0, 1] protruding faceted crystal relief
      - facet_id: float32 [0, 1] per-crystal-facet ID for specular & hue variety
      - vanilla_rgb_hd: uint8 (size, size, 3) smooth upscaled vanilla ore RGB
    """
    rgb16 = np.asarray(Image.open(VANILLA_BLOCKS_ROOT / f"{rel_name}.png").convert("RGB"), dtype=np.float32)
    mers_path = VANILLA_BLOCKS_ROOT / f"{rel_name}_mers.tga"
    mers16 = np.asarray(Image.open(mers_path).convert("RGBA")) if mers_path.exists() else None

    if ore_kind == "redstone":
        mask16 = (rgb16[..., 0] - np.maximum(rgb16[..., 1], rgb16[..., 2])) > 24.0
    elif ore_kind == "emerald":
        mask16 = (rgb16[..., 1] - np.maximum(rgb16[..., 0], rgb16[..., 2])) > 20.0
    elif ore_kind == "diamond":
        mask16 = (np.minimum(rgb16[..., 1], rgb16[..., 2]) - rgb16[..., 0]) > 20.0
    elif ore_kind == "lapis":
        mask16 = (mers16[..., 0] > 0) if mers16 is not None else ((rgb16[..., 2] - rgb16[..., 0]) > 20.0)
    else:
        # coal, iron, copper, gold, nether_gold, quartz: Mojang's MERS R>0 marks exact ore pixels!
        if mers16 is not None and np.any(mers16[..., 0] > 0):
            mask16 = mers16[..., 0] > 0
        else:
            mask16 = (rgb16.max(axis=-1) - rgb16.min(axis=-1)) > 24.0

    # Smooth upscaled silhouette field [0, 1]
    mask_f = mask16.astype(np.float32)
    up_lin = upscale_channel(mask_f, size, Image.Resampling.BICUBIC)
    sigma = max(1.5, 11.0 * (size / 1028.0))
    base_field = periodic_gaussian(up_lin, sigma)

    # Faceted crystalline Voronoi + angular fracture warp to turn 16x16 blobs into crisp crystals!
    metric = "manhattan" if angular else "euclidean"
    vor_main = voronoi(
        size,
        cells=crystal_cells,
        jitter=0.82,
        seed=seed + 101,
        metric=metric,
        warp_amp=0.016 if angular else 0.025,
        warp_period=8,
    )
    vor_sub = voronoi(
        size,
        cells=crystal_cells * 2,
        jitter=0.88,
        seed=seed + 211,
        metric="euclidean",
        warp_amp=0.012,
        warp_period=12,
    )
    crisp_ridge = ridged_fbm(size, period=16, octaves=4, persistence=0.55, seed=seed + 307)

    # Perturb boundary with crystal facet shapes so edges snap along angular crystal planes!
    facet_cut = (vor_main.edge - 0.28) * (0.28 if angular else 0.22) + (crisp_ridge - 0.5) * 0.16
    sculpted_field = base_field + facet_cut * smoothstep(0.08, 0.45, base_field) * (1.0 - smoothstep(0.65, 0.95, base_field))

    ore_mask = smoothstep(0.41, 0.49, sculpted_field)

    # Recessed dark rock fracture collar immediately outside each ore pocket
    outer_halo = smoothstep(0.18, 0.43, sculpted_field)
    socket_mask = np.clip(outer_halo * (1.0 - ore_mask), 0.0, 1.0).astype(np.float32)

    # Sharp multi-faceted crystal prism height inside ore clusters
    # Combine Voronoi pyramidal crystal ridge (1 - f1) + crisp bevel at facet edge + dome from cluster core
    core_dome = smoothstep(0.42, 0.88, sculpted_field)
    if angular:
        # Sharp jewel facets: crisp pyramidal/prismatic facets with clean ridge lines
        prism = np.clip(1.0 - vor_main.f1 * 1.15, 0.0, 1.0)
        sub_facet = np.clip(1.0 - vor_sub.f1 * 1.25, 0.0, 1.0)
        edge_bevel = smoothstep(0.015, 0.14, vor_main.edge)
        crystal_height = np.clip(
            core_dome * (0.38 + 0.42 * prism + 0.12 * sub_facet + 0.14 * edge_bevel),
            0.0,
            1.0,
        )
    else:
        # Rounded/hammered metallic veins & anthracite chunks
        lump = np.clip(1.0 - vor_main.f1 * 1.05, 0.0, 1.0)
        micro = fbm(size, period=28, octaves=4, seed=seed + 419)
        crystal_height = np.clip(
            core_dome * (0.35 + 0.40 * lump + 0.15 * crisp_ridge + 0.10 * micro),
            0.0,
            1.0,
        )

    facet_id = np.clip(0.72 * vor_main.cell_id + 0.28 * vor_sub.cell_id, 0.0, 1.0).astype(np.float32)
    vanilla_rgb_hd = np.asarray(
        Image.fromarray(rgb16.astype(np.uint8), mode="RGB").resize((size, size), Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )
    return ore_mask.astype(np.float32), socket_mask, crystal_height.astype(np.float32), facet_id, vanilla_rgb_hd


# ---------- Canonical Cached Base Materials (for cross-block visual coherence) ----------

def get_dirt_base(size: int, seed: int = 1001) -> PBRMaterial:
    """Rich tactile woodland topsoil base shared by dirt & all side-dirt blocks."""
    key = ("dirt", size, seed)
    if key in _BASE_CACHE:
        return _BASE_CACHE[key]

    # Multi-scale organic soil clods + warm loam swirls + fine mineral grit
    loam = domain_warp_fbm(
        size, period=7, octaves=5, persistence=0.55,
        warp_period=4, warp_amp=0.075, seed=seed,
    )
    clods = voronoi(
        size, cells=14, jitter=0.92, seed=seed + 17,
        warp_amp=0.028, warp_period=6,
    )
    crumbs = voronoi(
        size, cells=32, jitter=0.90, seed=seed + 37,
        warp_amp=0.014, warp_period=12,
    )
    fine_grit = fbm(size, period=48, octaves=4, persistence=0.58, seed=seed + 73)

    # Tiny scattered smooth soil pebbles (~5% area, warm gray/tan mineral grains)
    pebble_mask = smoothstep(0.84, 0.92, crumbs.cell_id) * smoothstep(0.10, 0.28, crumbs.edge)
    clod_dome = np.clip(1.0 - clods.f1 * 0.95, 0.0, 1.0)
    crumb_dome = np.clip(1.0 - crumbs.f1 * 1.1, 0.0, 1.0)

    height = np.clip(
        0.34 * loam
        + 0.28 * clod_dome
        + 0.18 * crumb_dome
        + 0.14 * fine_grit
        + 0.14 * pebble_mask,
        0.0,
        1.0,
    ).astype(np.float32)

    # Rich warm Minecraft soil palette (calibrated around vanilla mean [134, 96, 67])
    soil_tone = np.clip(0.48 * loam + 0.24 * clods.cell_id + 0.18 * crumb_dome + 0.10 * fine_grit, 0.0, 1.0)
    albedo = color_ramp(
        soil_tone,
        [
            (0.00, (74, 48, 31)),
            (0.24, (104, 71, 46)),
            (0.52, (136, 97, 66)),
            (0.78, (162, 118, 82)),
            (1.00, (182, 137, 98)),
        ],
        smooth=True,
    )
    # Blend mineral grit pebbles (warm gray/ochre stones in soil)
    pebble_col = color_ramp(
        crumbs.cell_id,
        [(0.80, (124, 118, 112)), (0.90, (158, 149, 138)), (1.00, (186, 174, 158))],
    )
    albedo = mix_rgb(albedo, pebble_col, pebble_mask * 0.85)
    albedo = apply_cavity_ao(albedo, height, strength=0.28, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.10)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.042, brush_amp=0.018, height_amp=0.032, seed=seed + 91)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.04)

    roughness = np.clip(0.84 + 0.11 * (1.0 - height) - 0.24 * pebble_mask, 0.45, 0.96).astype(np.float32)

    mat = PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.6,
        periodic=True,
    )
    _BASE_CACHE[key] = mat
    return mat


def get_stone_base(size: int, seed: int = 2001) -> PBRMaterial:
    """Crisp stratified mineral cave stone (never blurry mush!) shared by stone & all stone ores."""
    key = ("stone", size, seed)
    if key in _BASE_CACHE:
        return _BASE_CACHE[key]

    # Interlocking subtle geological fracture plates + crisp hairline mineral veins
    strata = domain_warp_fbm(
        size, period=(5, 9), octaves=5, persistence=0.54,
        warp_period=(4, 5), warp_amp=0.065, seed=seed,
    )
    plates = voronoi(
        size, cells=(7, 9), jitter=0.88, seed=seed + 23,
        warp_amp=0.032, warp_period=6,
    )
    fracture_veins = ridged_fbm(size, period=(8, 12), octaves=5, persistence=0.56, seed=seed + 41)
    crisp_cracks = smoothstep(0.74, 0.94, fracture_veins)
    plate_seams = 1.0 - smoothstep(0.015, 0.085, plates.edge)
    grain = fbm(size, period=38, octaves=4, persistence=0.58, seed=seed + 67)
    micro_flecks = value_fbm(size, period=72, octaves=2, seed=seed + 83)

    # Terraced mineral height with sharp fracture lines & faceted plate planes
    plate_step = 0.35 + 0.65 * plates.cell_id
    height = np.clip(
        0.34 * strata
        + 0.24 * plate_step
        + 0.22 * grain
        + 0.08 * micro_flecks
        - 0.24 * crisp_cracks
        - 0.14 * plate_seams,
        0.0,
        1.0,
    ).astype(np.float32)

    # Crisp cool-neutral stone palette (vanilla mean [125, 125, 125])
    tone = np.clip(
        0.40 * strata
        + 0.24 * plate_step
        + 0.22 * grain
        + 0.14 * micro_flecks
        - 0.22 * crisp_cracks
        - 0.12 * plate_seams,
        0.0,
        1.0,
    )
    albedo = color_ramp(
        tone,
        [
            (0.00, (78, 80, 84)),
            (0.25, (106, 108, 112)),
            (0.55, (128, 130, 133)),
            (0.80, (148, 150, 152)),
            (1.00, (170, 172, 174)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.24, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.036, brush_amp=0.022, height_amp=0.028, seed=seed + 109)

    roughness = np.clip(0.78 + 0.14 * crisp_cracks + 0.08 * (1.0 - grain) - 0.10 * smoothstep(0.75, 0.95, micro_flecks), 0.56, 0.94).astype(np.float32)

    mat = PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.4,
        periodic=True,
    )
    _BASE_CACHE[key] = mat
    return mat


def get_deepslate_base(size: int, seed: int = 3001, horizontal: bool = True) -> PBRMaterial:
    """Dark stratified metamorphic slate shared by deepslate & all 8 deepslate ores."""
    key = ("deepslate_h" if horizontal else "deepslate_top", size, seed)
    if key in _BASE_CACHE:
        return _BASE_CACHE[key]

    if horizontal:
        # Crisp horizontal laminar slate cleavage sheets!
        layers = domain_warp_fbm(
            size, period=(4, 16), octaves=5, persistence=0.56,
            warp_period=(3, 7), warp_amp=0.042, seed=seed,
        )
        cleavage = ridged_fbm(size, period=(5, 22), octaves=4, persistence=0.58, seed=seed + 19)
        plates = voronoi(size, cells=(5, 11), jitter=0.72, seed=seed + 37, warp_amp=0.022, warp_period=(4, 8))
    else:
        # Top face: concentric/multi-directional fractured stepped slate bedding plates
        layers = domain_warp_fbm(
            size, period=8, octaves=5, persistence=0.56,
            warp_period=5, warp_amp=0.068, seed=seed + 5,
        )
        cleavage = ridged_fbm(size, period=11, octaves=4, persistence=0.58, seed=seed + 29)
        plates = voronoi(size, cells=8, jitter=0.84, seed=seed + 43, warp_amp=0.028, warp_period=6)

    fissures = smoothstep(0.68, 0.92, cleavage)
    seams = 1.0 - smoothstep(0.015, 0.08, plates.edge)
    grain = fbm(size, period=40, octaves=4, persistence=0.55, seed=seed + 71)

    height = np.clip(
        0.38 * layers
        + 0.28 * plates.cell_id
        + 0.16 * grain
        + 0.18 * (1.0 - fissures)
        - 0.18 * seams,
        0.0,
        1.0,
    ).astype(np.float32)

    tone = np.clip(
        0.38 * layers + 0.24 * plates.cell_id + 0.18 * grain + 0.20 * (1.0 - fissures) - 0.18 * seams,
        0.0,
        1.0,
    )
    # Deep cool slate charcoal-indigo palette (vanilla mean [80, 80, 82])
    albedo = color_ramp(
        tone,
        [
            (0.00, (34, 35, 42)),
            (0.25, (54, 56, 64)),
            (0.55, (76, 78, 86)),
            (0.82, (98, 100, 108)),
            (1.00, (124, 126, 134)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.16)
    albedo, height = add_micro_detail(
        albedo, height, speckle_amp=0.032, brush_amp=0.030,
        brush_direction="horizontal" if horizontal else "vertical",
        height_amp=0.028, seed=seed + 101,
    )

    # Cleaved slate faces have a subtle satin mineral sheen, fissures are matte
    roughness = np.clip(0.58 + 0.26 * fissures + 0.14 * seams + 0.08 * (1.0 - grain), 0.46, 0.92).astype(np.float32)

    mat = PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.8,
        periodic=True,
    )
    _BASE_CACHE[key] = mat
    return mat


def get_netherrack_host(size: int, seed: int = 4001) -> PBRMaterial:
    """Porous fractured volcanic crimson-burgundy netherrack host rock for Nether ores."""
    key = ("netherrack", size, seed)
    if key in _BASE_CACHE:
        return _BASE_CACHE[key]

    swirl = domain_warp_fbm(
        size, period=7, octaves=5, persistence=0.58,
        warp_period=4, warp_amp=0.09, seed=seed, warp_levels=2,
    )
    cells = voronoi(size, cells=11, jitter=0.92, seed=seed + 19, warp_amp=0.032, warp_period=6)
    cracks = smoothstep(0.68, 0.92, ridged_fbm(size, period=10, octaves=4, seed=seed + 41))
    pores = smoothstep(0.0, 0.14, cells.edge)
    grain = fbm(size, period=36, octaves=4, seed=seed + 67)

    height = np.clip(0.36 * swirl + 0.26 * (1.0 - cells.f1) + 0.22 * pores + 0.16 * grain - 0.25 * cracks, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.45 * swirl + 0.25 * cells.cell_id + 0.15 * grain + 0.15 * pores - 0.22 * cracks, 0.0, 1.0)
    albedo = color_ramp(
        tone,
        [
            (0.00, (54, 18, 18)),
            (0.28, (86, 30, 29)),
            (0.58, (112, 44, 42)),
            (0.84, (138, 60, 56)),
            (1.00, (158, 76, 70)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.12)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.042, brush_amp=0.020, height_amp=0.032, seed=seed + 89)
    albedo = vibrant_harmonize(albedo, saturation=1.10, contrast=1.05)

    roughness = np.clip(0.82 + 0.12 * cracks + 0.06 * (1.0 - height), 0.70, 0.96).astype(np.float32)
    mat = PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.0,
        periodic=True,
    )
    _BASE_CACHE[key] = mat
    return mat


def get_snow_base(size: int, seed: int = 5001, powdery: bool = False) -> PBRMaterial:
    """Luminous sunlit crystalline snowdrift with sparkling ice micro-glints & high SSS."""
    key = ("powder_snow" if powdery else "snow", size, seed)
    if key in _BASE_CACHE:
        return _BASE_CACHE[key]

    drifts = domain_warp_fbm(
        size, period=(4, 6) if not powdery else (7, 7),
        octaves=4, persistence=0.52, warp_period=3, warp_amp=0.07, seed=seed,
    )
    fluff = fbm(size, period=26 if not powdery else 42, octaves=4, persistence=0.58, seed=seed + 23)
    # Sparkling micro-crystal diamond dust glints!
    sparkle_field = value_fbm(size, period=96 if size >= 512 else 48, octaves=2, seed=seed + 59)
    sparkles = smoothstep(0.86, 0.95, sparkle_field)

    height = np.clip(
        (0.55 if not powdery else 0.35) * drifts
        + (0.35 if not powdery else 0.55) * fluff
        + 0.10 * sparkles,
        0.0,
        1.0,
    ).astype(np.float32)

    tone = np.clip(0.58 * drifts + 0.32 * fluff + 0.14 * sparkles, 0.0, 1.0)
    albedo = color_ramp(
        tone,
        [
            (0.00, (214, 232, 246)),
            (0.30, (232, 244, 252)),
            (0.65, (245, 251, 255)),
            (1.00, (255, 255, 255)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.09, warm_shadow_shift=False)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.018, brush_amp=0.010, height_amp=0.016, seed=seed + 83)

    # Powdery snow is soft matte except tiny specular ice crystal sparkles!
    base_rgh = 0.82 if not powdery else 0.88
    roughness = np.clip(base_rgh + 0.08 * (1.0 - fluff) - 0.66 * sparkles, 0.12, 0.94).astype(np.float32)
    # Rich subsurface scattering for sunlit translucent snow glow in Vibrant Visuals!
    subsurface = np.clip((0.76 if not powdery else 0.84) + 0.12 * drifts - 0.10 * sparkles, 0.55, 0.95).astype(np.float32)

    mat = PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=2.2 if not powdery else 2.6,
        periodic=True,
    )
    _BASE_CACHE[key] = mat
    return mat


def get_tuff_base(size: int, seed: int = 6001) -> PBRMaterial:
    """Porous greenish-ash pyroclastic volcanic tuff shared by all 7 tuff blocks."""
    key = ("tuff", size, seed)
    if key in _BASE_CACHE:
        return _BASE_CACHE[key]

    ash = domain_warp_fbm(size, period=7, octaves=5, persistence=0.56, warp_period=4, warp_amp=0.065, seed=seed)
    clasts = voronoi(size, cells=16, jitter=0.90, seed=seed + 19, warp_amp=0.022, warp_period=8)
    vesicles = voronoi(size, cells=36, jitter=0.92, seed=seed + 41)
    pits = 1.0 - smoothstep(0.08, 0.24, vesicles.f1)
    pit_mask = pits * smoothstep(0.68, 0.85, vesicles.cell_id)
    grain = fbm(size, period=44, octaves=4, seed=seed + 61)

    height = np.clip(0.36 * ash + 0.24 * clasts.cell_id + 0.24 * grain - 0.26 * pit_mask + 0.16 * smoothstep(0.04, 0.16, clasts.edge), 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.42 * ash + 0.26 * clasts.cell_id + 0.20 * grain + 0.12 * smoothstep(0.03, 0.15, clasts.edge) - 0.24 * pit_mask, 0.0, 1.0)
    # Sage-olive volcanic ash palette (vanilla mean [108, 109, 102])
    albedo = color_ramp(
        tone,
        [
            (0.00, (66, 71, 64)),
            (0.28, (90, 94, 86)),
            (0.58, (110, 113, 104)),
            (0.84, (130, 132, 122)),
            (1.00, (148, 150, 140)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.26, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.12)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.038, brush_amp=0.020, height_amp=0.028, seed=seed + 83)

    roughness = np.clip(0.80 + 0.14 * pit_mask + 0.08 * (1.0 - grain), 0.68, 0.95).astype(np.float32)
    mat = PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.5,
        periodic=True,
    )
    _BASE_CACHE[key] = mat
    return mat
