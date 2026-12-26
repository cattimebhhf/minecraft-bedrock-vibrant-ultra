"""
atlas.py - Utilities for UV-mapped entities, non-square assets, vanilla Bedrock
reference guides, alpha RGB edge bleeding, and animated flipbook strips.

Designed so mob, item, block-overlay, and flipbook art workers can synthesize
ultra-HD textures strictly aligned to vanilla UV boxes without bleeding outside
UV islands, breaking model rigging, or exceeding Android GL_MAX_TEXTURE_SIZE.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
from scipy import ndimage

from .pbr import PBRMaterial, height_to_normal


# ---------- Alpha RGB Edge Bleeding (Mipmap Halo Prevention) ----------

def bleed_rgb_into_transparent(rgba: np.ndarray, alpha_threshold: int = 0) -> np.ndarray:
    """
    Fill RGB channels of transparent pixels (alpha <= threshold) with the exact
    RGB of their nearest opaque/active pixel via Euclidean distance transform.

    Default `alpha_threshold=0` preserves low-alpha Bedrock mask pixels (wolf tame
    `alpha=1`, sheep/emissive `alpha=3`, cat tame `alpha=4`) untouched while still
    preventing dark mipmap halos across empty `alpha=0` UV margins.
    """
    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected RGBA (H, W, 4), got shape {arr.shape}")

    transparent = arr[..., 3] <= alpha_threshold
    if not np.any(transparent) or np.all(transparent):
        return arr.copy()

    _, indices = ndimage.distance_transform_edt(transparent, return_indices=True)
    out = arr.copy()
    out[..., 0] = arr[indices[0], indices[1], 0]
    out[..., 1] = arr[indices[0], indices[1], 1]
    out[..., 2] = arr[indices[0], indices[1], 2]
    return out


# ---------- Vanilla Bedrock Reference Loader & UV Island Guide ----------

@dataclass
class UVIsland:
    """Bounding box and boolean mask for a connected non-transparent UV island."""

    index: int
    y0: int
    y1: int  # exclusive
    x0: int
    x1: int  # exclusive
    mask: np.ndarray  # (H, W) bool

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0


@dataclass
class VanillaRef:
    """Read-only representation of a vanilla Bedrock PNG reference texture."""

    path: Path
    width: int
    height: int
    rgba: np.ndarray          # (H, W, 4) uint8
    alpha: np.ndarray         # (H, W) float32 in [0, 1]
    opaque_mask: np.ndarray   # (H, W) bool (alpha > alpha_threshold; default > 0)
    has_transparency: bool

    def extract_uv_islands(self, connectivity: int = 1) -> List[UVIsland]:
        """Extract connected opaque UV islands (bounding boxes + masks)."""
        struct = ndimage.generate_binary_structure(2, connectivity)
        labeled, n = ndimage.label(self.opaque_mask, structure=struct)
        islands: List[UVIsland] = []
        slices = ndimage.find_objects(labeled)
        for idx, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            ys, xs = sl
            islands.append(
                UVIsland(
                    index=idx,
                    y0=int(ys.start),
                    y1=int(ys.stop),
                    x0=int(xs.start),
                    x1=int(xs.stop),
                    mask=(labeled == idx),
                )
            )
        return islands

    def region_mask(
        self,
        target_rgb: Tuple[int, int, int],
        tolerance: float = 35.0,
        require_opaque: bool = True,
    ) -> np.ndarray:
        """Boolean mask of pixels within Euclidean RGB distance `tolerance` of `target_rgb`."""
        rgb = self.rgba[..., :3].astype(np.float32)
        tgt = np.array(target_rgb, dtype=np.float32)
        dist = np.linalg.norm(rgb - tgt, axis=-1)
        m = dist <= float(tolerance)
        if require_opaque:
            m &= self.opaque_mask
        return m

    def palette_colors(self, max_colors: int = 8) -> List[Tuple[int, int, int]]:
        """Return most frequent opaque RGB colors in the vanilla reference."""
        pts = self.rgba[self.opaque_mask, :3]
        if pts.size == 0:
            return []
        uniq, counts = np.unique(pts, axis=0, return_counts=True)
        order = np.argsort(-counts)[:max_colors]
        return [tuple(int(c) for c in uniq[i]) for i in order]


def load_vanilla_ref(path: Union[str, Path], alpha_threshold: int = 0) -> VanillaRef:
    """
    Load a vanilla Bedrock reference PNG/TGA cleanly as RGBA without modifying it.
    Default `alpha_threshold=0` treats any `alpha > 0` pixel (including wolf_tame
    `alpha=1`, sheep/emissive `alpha=3`, cat_tame `alpha=4`) as active UV content.
    """
    p = Path(path)
    img = Image.open(p).convert("RGBA")
    rgba = np.asarray(img, dtype=np.uint8)
    h, w = rgba.shape[:2]
    alpha = (rgba[..., 3].astype(np.float32) / 255.0)
    opaque = rgba[..., 3] > alpha_threshold
    has_trans = bool(np.any(rgba[..., 3] < 255))
    return VanillaRef(
        path=p,
        width=w,
        height=h,
        rgba=rgba,
        alpha=alpha,
        opaque_mask=opaque,
        has_transparency=has_trans,
    )


def compute_aspect_target_size(
    src_h: int,
    src_w: int,
    target_max_dim: int = 1028,
) -> Tuple[int, int]:
    """
    Compute aspect-ratio-preserving HD dimensions from vanilla `(src_h, src_w)`.

    Examples (with target_max_dim=1028):
      - 16x16   -> (1028, 1028)
      - 64x64   -> (1028, 1028)
      - 64x32   -> (514, 1028)   [height=32, width=64 -> H=514, W=1028]
      - 128x64  -> (514, 1028)
      - 256x256 -> (1028, 1028)
    """
    if src_w >= src_h:
        tw = int(target_max_dim)
        th = max(1, int(round(target_max_dim * (src_h / float(src_w)))))
    else:
        th = int(target_max_dim)
        tw = max(1, int(round(target_max_dim * (src_w / float(src_h)))))
    return th, tw


@dataclass
class UpscaledGuide:
    """HD UV-aligned guide derived from a vanilla Bedrock reference texture."""

    target_h: int
    target_w: int
    guide_rgb: np.ndarray      # (H, W, 3) uint8 smooth upscaled color guide (alpha-bled!)
    nearest_rgb: np.ndarray    # (H, W, 3) uint8 crisp nearest-neighbor vanilla color boxes
    alpha_u8: np.ndarray       # (H, W) uint8 UV-safe alpha mask
    island_mask: np.ndarray    # (H, W) bool exact active UV pixels
    edge_distance: np.ndarray  # (H, W) float32 normalized distance from UV island borders [0, 1]

    def map_region_mask(self, vanilla_mask: np.ndarray, smooth_px: float = 0.0) -> np.ndarray:
        """Upscale a boolean vanilla mask to HD target resolution aligned strictly to UV boxes."""
        m_img = Image.fromarray((vanilla_mask.astype(np.uint8) * 255), mode="L")
        up = np.asarray(
            m_img.resize((self.target_w, self.target_h), Image.Resampling.NEAREST),
            dtype=np.float32,
        ) / 255.0
        if smooth_px > 0.0:
            up = ndimage.gaussian_filter(up, sigma=smooth_px)
            up *= self.island_mask.astype(np.float32)
        return np.clip(up, 0.0, 1.0).astype(np.float32)


def upscale_vanilla_guide(
    ref: VanillaRef,
    target_size: Union[int, Tuple[int, int]] = 1028,
    alpha_mode: str = "cutout",
    guide_blur_sigma: float = 0.0,
    alpha_threshold: int = 0,
    bleed_rgb: bool = True,
) -> UpscaledGuide:
    """
    Upscale a vanilla Bedrock reference texture to HD while preserving exact UV
    island boundaries and preventing dark alpha-fringe bleeding.

    `alpha_mode`:
      - `"cutout"` (default, ideal for mobs/leaves/items/dye-alpha/emissive-alpha):
        keeps exact nearest-neighbor alpha values (including 1, 3, 4, 255).
      - `"smooth"`: Lanczos-interpolated alpha (ideal for translucent glass/slime/water).
      - `"binary"`: hard thresholded 0/255 alpha.
    `alpha_threshold`: pixels with `alpha > alpha_threshold` are active UV content
      (default `0` so wolf tame `alpha=1` and sheep/emissive `alpha=3` are preserved!).
    `bleed_rgb`: set False for overlay-alpha textures like `grass_side` where `alpha=0`
      carries valid untinted dirt RGB.
    """
    if isinstance(target_size, (int, np.integer)):
        th, tw = compute_aspect_target_size(ref.height, ref.width, int(target_size))
    else:
        th, tw = int(target_size[0]), int(target_size[1])

    src_rgba = bleed_rgb_into_transparent(ref.rgba, alpha_threshold=alpha_threshold) if bleed_rgb else ref.rgba
    rgb_img = Image.fromarray(np.ascontiguousarray(src_rgba[..., :3]), mode="RGB")

    guide_rgb = np.asarray(
        rgb_img.resize((tw, th), Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )
    if guide_blur_sigma > 0.0:
        guide_rgb = np.clip(
            np.rint(ndimage.gaussian_filter(guide_rgb.astype(np.float32), sigma=(guide_blur_sigma, guide_blur_sigma, 0.0))),
            0, 255,
        ).astype(np.uint8)

    nearest_rgb = np.asarray(
        rgb_img.resize((tw, th), Image.Resampling.NEAREST),
        dtype=np.uint8,
    )

    alpha_src = Image.fromarray(np.ascontiguousarray(ref.rgba[..., 3]), mode="L")
    if alpha_mode == "cutout":
        alpha_u8 = np.asarray(alpha_src.resize((tw, th), Image.Resampling.NEAREST), dtype=np.uint8)
    elif alpha_mode == "smooth":
        alpha_u8 = np.asarray(alpha_src.resize((tw, th), Image.Resampling.LANCZOS), dtype=np.uint8)
    elif alpha_mode == "binary":
        a_raw = np.asarray(alpha_src.resize((tw, th), Image.Resampling.NEAREST), dtype=np.uint8)
        alpha_u8 = np.where(a_raw >= 128, np.uint8(255), np.uint8(0))
    else:
        raise ValueError(f"Unknown alpha_mode {alpha_mode!r}; expected 'cutout', 'smooth', or 'binary'")

    island_mask = alpha_u8 > alpha_threshold
    if np.any(island_mask) and not np.all(island_mask):
        dist = ndimage.distance_transform_edt(island_mask).astype(np.float32)
        max_d = float(dist.max())
        edge_dist = (dist / max(max_d, 1.0)).astype(np.float32)
    else:
        edge_dist = np.ones((th, tw), dtype=np.float32)

    return UpscaledGuide(
        target_h=th,
        target_w=tw,
        guide_rgb=guide_rgb,
        nearest_rgb=nearest_rgb,
        alpha_u8=alpha_u8,
        island_mask=island_mask,
        edge_distance=edge_dist,
    )


def apply_uv_mask(
    material: PBRMaterial,
    alpha_u8: np.ndarray,
    bleed_rgb: bool = True,
    flatten_outside_normals: bool = True,
    zero_outside_emissive_metallic: bool = True,
    alpha_threshold: int = 0,
) -> PBRMaterial:
    """
    Strictly mask a synthesized PBRMaterial to a vanilla UV alpha silhouette.

    - Attaches `alpha_u8` to albedo RGBA (with RGB edge-bleed for mipmap safety).
    - Preserves low-alpha Bedrock mask pixels (`alpha=1..4`) via default `alpha_threshold=0`.
    - Flattens normals outside UV islands to neutral (128, 128, 255).
    - Zeroes metallic & emissive outside UV islands so transparent margins never glow.
    """
    h, w = material.shape
    a = np.asarray(alpha_u8, dtype=np.uint8)
    if a.shape != (h, w):
        raise ValueError(f"alpha_u8 shape {a.shape} must match material {material.shape}")

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = material.albedo[..., :3]
    rgba[..., 3] = a
    if bleed_rgb:
        rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=alpha_threshold)

    inside = a > alpha_threshold
    met = material.metallic.copy()
    emi = material.emissive.copy()
    rgh = material.roughness.copy()
    sub = material.subsurface.copy() if material.subsurface is not None else None
    ht = material.height.copy() if material.height is not None else None

    if zero_outside_emissive_metallic:
        met = np.where(inside, met, 0.0).astype(np.float32)
        emi = np.where(inside, emi, 0.0).astype(np.float32)
        if sub is not None:
            sub = np.where(inside, sub, 0.0).astype(np.float32)

    norm = material.resolve_normal()
    if norm is not None:
        norm = norm.copy()
        if flatten_outside_normals:
            norm[~inside] = np.array([128, 128, 255], dtype=np.uint8)

    return PBRMaterial(
        albedo=rgba,
        height=ht,
        metallic=met,
        emissive=emi,
        roughness=rgh,
        subsurface=sub,
        normal=norm,
        normal_strength=material.normal_strength,
        periodic=False,
    )


# ---------- Animated Flipbook Vertical Strip Builder ----------

@dataclass
class LoopReport:
    """Continuity diagnostics for a looping animated flipbook strip."""

    frame_count: int
    frame_size: Tuple[int, int]
    strip_size: Tuple[int, int]
    wrap_rmse: float       # RMSE between last frame and first frame
    mean_step_rmse: float  # Mean RMSE between consecutive frames k -> k+1
    continuity_ratio: float  # wrap_rmse / mean_step_rmse (close to 1.0 = seamless loop!)
    is_seamless: bool


def measure_loop_continuity(frames: Sequence[np.ndarray], max_ratio: float = 1.65) -> LoopReport:
    """Measure temporal loop continuity across a sequence of animation frames."""
    n = len(frames)
    if n < 2:
        fh, fw = frames[0].shape[:2]
        return LoopReport(n, (fh, fw), (fh * n, fw), 0.0, 0.0, 1.0, True)

    f0 = frames[0].astype(np.float32)
    fh, fw = f0.shape[:2]
    step_rmses = []
    for i in range(n - 1):
        diff = frames[i + 1].astype(np.float32) - frames[i].astype(np.float32)
        step_rmses.append(float(np.sqrt(np.mean(diff * diff))))
    wrap_diff = frames[0].astype(np.float32) - frames[-1].astype(np.float32)
    wrap_rmse = float(np.sqrt(np.mean(wrap_diff * wrap_diff)))
    mean_step = float(np.mean(step_rmses))
    ratio = wrap_rmse / max(mean_step, 1e-5) if mean_step > 1e-5 else (1.0 if wrap_rmse <= 1e-5 else float("inf"))
    return LoopReport(
        frame_count=n,
        frame_size=(fh, fw),
        strip_size=(fh * n, fw),
        wrap_rmse=wrap_rmse,
        mean_step_rmse=mean_step,
        continuity_ratio=ratio,
        is_seamless=(ratio <= max_ratio),
    )


def build_flipbook_strip(
    frames: Sequence[PBRMaterial],
    max_texture_size: int = 8192,
    auto_fit: bool = False,
    check_loop: bool = True,
    max_loop_ratio: float = 1.65,
    normal_convention: str = "directx",
) -> Tuple[PBRMaterial, LoopReport]:
    """
    Assemble a sequence of square `PBRMaterial` animation frames into a vertical
    Bedrock flipbook strip while enforcing Android `GL_MAX_TEXTURE_SIZE` safety.

    Crucially computes per-frame periodic tangent-space normal maps BEFORE vertical
    stacking so frame k's top/bottom borders wrap cleanly to frame k (never bleeding
    gradients across adjacent frames in the strip!).

    Args:
        frames: Non-empty sequence of `PBRMaterial` frames with identical shape.
        max_texture_size: Maximum allowed strip height (default 8192 for Android GPUs).
        auto_fit: If True and total strip height > max_texture_size, downscales each
            frame proportionally so `len(frames) * new_h <= max_texture_size`.
        check_loop: Verify temporal loop continuity (raises ValueError if broken unless
            check_loop=False; LoopReport is always returned).
        max_loop_ratio: Maximum allowed ratio of wrap_rmse / mean_step_rmse.
    """
    if not frames:
        raise ValueError("build_flipbook_strip requires at least 1 frame")

    n = len(frames)
    fh, fw = frames[0].shape
    has_alpha = any(f.has_alpha for f in frames)
    has_sub = any(f.has_subsurface for f in frames)
    has_height = any(f.height is not None for f in frames)
    has_normal = any(f.normal is not None for f in frames) or has_height

    for idx, f in enumerate(frames):
        if f.shape != (fh, fw):
            raise ValueError(f"Frame {idx} shape {f.shape} != frame 0 shape {(fh, fw)}")

    total_h = fh * n
    if total_h > max_texture_size:
        if not auto_fit:
            raise ValueError(
                f"Flipbook strip height {total_h} ({n} frames x {fh}px) exceeds "
                f"GL_MAX_TEXTURE_SIZE={max_texture_size}. Use smaller frame size "
                f"(<= {max_texture_size // n}px) or pass auto_fit=True."
            )
        new_fh = max(1, max_texture_size // n)
        scale = new_fh / float(fh)
        new_fw = max(1, int(round(fw * scale)))
    else:
        new_fh, new_fw = fh, fw

    alb_list: List[np.ndarray] = []
    met_list: List[np.ndarray] = []
    emi_list: List[np.ndarray] = []
    rgh_list: List[np.ndarray] = []
    sub_list: List[np.ndarray] = []
    ht_list: List[np.ndarray] = []
    nrm_list: List[np.ndarray] = []

    for f in frames:
        # Resolve per-frame normal with periodic=True BEFORE stacking!
        nrm = f.normal
        if nrm is None and f.height is not None:
            nrm = height_to_normal(
                f.height,
                strength=f.normal_strength,
                periodic=True,
                convention=normal_convention,
            )

        alb = f.albedo
        if has_alpha and alb.shape[2] == 3:
            tmp = np.empty((fh, fw, 4), dtype=np.uint8)
            tmp[..., :3] = alb
            tmp[..., 3] = 255
            alb = tmp

        met = f.metallic
        emi = f.emissive
        rgh = f.roughness
        sub = f.subsurface if f.subsurface is not None else (np.zeros((fh, fw), dtype=np.float32) if has_sub else None)
        ht = f.height

        if (new_fh, new_fw) != (fh, fw):
            from .pbr import _resize_array, renormalize_normal
            alb = _resize_array(alb, new_fh, new_fw, is_normal=False, is_mer=False)
            def _resize_f32(ch: np.ndarray) -> np.ndarray:
                return np.asarray(
                    Image.fromarray(ch, mode="F").resize((new_fw, new_fh), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
            met = np.clip(_resize_f32(met), 0.0, 1.0)
            emi = np.clip(_resize_f32(emi), 0.0, 1.0)
            rgh = np.clip(_resize_f32(rgh), 0.0, 1.0)
            if sub is not None:
                sub = np.clip(_resize_f32(sub), 0.0, 1.0)
            if ht is not None:
                ht = np.clip(_resize_f32(ht), 0.0, 1.0)
            if nrm is not None:
                nrm_r = np.asarray(
                    Image.fromarray(nrm, mode="RGB").resize((new_fw, new_fh), Image.Resampling.LANCZOS),
                    dtype=np.uint8,
                )
                nrm = renormalize_normal(nrm_r)

        alb_list.append(alb)
        met_list.append(met)
        emi_list.append(emi)
        rgh_list.append(rgh)
        if has_sub and sub is not None:
            sub_list.append(sub)
        if has_height:
            ht_list.append(ht if ht is not None else np.full((new_fh, new_fw), 0.5, dtype=np.float32))
        if has_normal:
            nrm_list.append(
                nrm if nrm is not None else np.broadcast_to(np.array([128, 128, 255], dtype=np.uint8), (new_fh, new_fw, 3)).copy()
            )

    report = measure_loop_continuity(alb_list, max_ratio=max_loop_ratio)
    if check_loop and not report.is_seamless:
        raise ValueError(
            f"Flipbook loop seam detected: wrap_rmse={report.wrap_rmse:.3f}, "
            f"mean_step_rmse={report.mean_step_rmse:.3f}, ratio={report.continuity_ratio:.2f} > {max_loop_ratio}"
        )

    strip = PBRMaterial(
        albedo=np.concatenate(alb_list, axis=0),
        height=np.concatenate(ht_list, axis=0) if has_height else None,
        metallic=np.concatenate(met_list, axis=0),
        emissive=np.concatenate(emi_list, axis=0),
        roughness=np.concatenate(rgh_list, axis=0),
        subsurface=np.concatenate(sub_list, axis=0) if has_sub else None,
        normal=np.concatenate(nrm_list, axis=0) if has_normal else None,
        normal_strength=frames[0].normal_strength,
        periodic=False,
        is_flipbook=True,
        frame_count=n,
    )
    return strip, report
