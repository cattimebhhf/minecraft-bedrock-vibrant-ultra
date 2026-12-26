"""
common.py - Shared palettes, SDF/geometry primitives, base material builders,
and channel-safe multi-profile Bedrock PBR exporter for blocks_building_nether_end.

Fixes Pillow's RGBA premultiplication bug on MERS and RGBA albedo downscaling by
resizing RGB and Alpha / M,E,R,S channels independently and re-enforcing Bedrock's
Metalness-vs-Subsurface mutual exclusion on every subpack level.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from generator.core import (
    PBRMaterial,
    add_micro_detail,
    anisotropic_grain,
    apply_cavity_ao,
    apply_edge_highlight,
    apply_uv_mask,
    bleed_rgb_into_transparent,
    color_ramp,
    compute_aspect_target_size,
    domain_warp_fbm,
    fbm,
    height_to_normal,
    load_vanilla_ref,
    masonry_grid,
    normalize01,
    pack_mer,
    remap,
    renormalize_normal,
    ridged_fbm,
    smoothstep,
    upscale_vanilla_guide,
    value_fbm,
    vibrant_harmonize,
    voronoi,
)
from generator.core import pbr as _core_pbr

PACK_ROOT = Path("/home/antigravity/vibrant_ultra_pack/pack")
REF_ROOT = Path("/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack")
INVENTORY_PATH = Path("/home/antigravity/vibrant_ultra_pack/ref/vanilla_inventory.json")

# Cache coordinate grids per (H, W) so repeated blocks reuse them with zero allocation overhead.
_UV_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}


def seed_for(name: str, offset: int = 0) -> int:
    """Deterministic 32-bit unsigned seed from texture id."""
    h = hashlib.blake2b(f"vibrant_ultra:{name}:{offset}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(h, "little") & 0x7FFFFFFF


def uv_grid(size: Union[int, Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (u, v) float32 grids in [0, 1) with shape (H, W)."""
    if isinstance(size, int):
        h, w = size, size
    else:
        h, w = int(size[0]), int(size[1])
    key = (h, w)
    if key not in _UV_CACHE:
        u = np.broadcast_to((np.arange(w, dtype=np.float32) + 0.5)[None, :] / np.float32(w), (h, w)).copy()
        v = np.broadcast_to((np.arange(h, dtype=np.float32) + 0.5)[:, None] / np.float32(h), (h, w)).copy()
        _UV_CACHE[key] = (u, v)
    return _UV_CACHE[key]


def lerp(a: Union[np.ndarray, float], b: Union[np.ndarray, float], t: Union[np.ndarray, float]) -> np.ndarray:
    return (a * (1.0 - t) + b * t).astype(np.float32)


def lerp_rgb(c0: Sequence[float], c1: Sequence[float], t: np.ndarray) -> np.ndarray:
    """Linearly interpolate two RGB colors using a float32 mask t in [0, 1]."""
    tt = np.clip(t, 0.0, 1.0)[..., None]
    a = np.asarray(c0, dtype=np.float32)
    b = np.asarray(c1, dtype=np.float32)
    return np.clip(np.rint(a * (1.0 - tt) + b * tt), 0, 255).astype(np.uint8)


def blend_rgb(base: np.ndarray, top: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blend two uint8 RGB images with float32 mask in [0, 1]."""
    m = np.clip(mask, 0.0, 1.0)[..., None]
    out = base[..., :3].astype(np.float32) * (1.0 - m) + top[..., :3].astype(np.float32) * m
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def tint_rgb(rgb: Tuple[int, int, int], factor: float, shift: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Tuple[int, int, int]:
    return (
        int(np.clip(round(rgb[0] * factor + shift[0]), 0, 255)),
        int(np.clip(round(rgb[1] * factor + shift[1]), 0, 255)),
        int(np.clip(round(rgb[2] * factor + shift[2]), 0, 255)),
    )


def scale_palette(base: Tuple[int, int, int], lo_f: float = 0.72, hi_f: float = 1.18, warm_hi: float = 0.0) -> List[Tuple[float, Tuple[int, int, int]]]:
    """Generate a rich 5-stop chromatic palette around a base RGB color."""
    r, g, b = base
    c0 = (int(np.clip(r * lo_f * 0.88, 0, 255)), int(np.clip(g * lo_f * 0.85, 0, 255)), int(np.clip(b * lo_f * 0.92, 0, 255)))
    c1 = (int(np.clip(r * (lo_f + 0.14), 0, 255)), int(np.clip(g * (lo_f + 0.12), 0, 255)), int(np.clip(b * (lo_f + 0.15), 0, 255)))
    c2 = (r, g, b)
    c3 = (
        int(np.clip(r * (0.5 + 0.5 * hi_f) + warm_hi * 6, 0, 255)),
        int(np.clip(g * (0.5 + 0.5 * hi_f) + warm_hi * 3, 0, 255)),
        int(np.clip(b * (0.5 + 0.5 * hi_f) - warm_hi * 4, 0, 255)),
    )
    c4 = (
        int(np.clip(r * hi_f + 12 + warm_hi * 10, 0, 255)),
        int(np.clip(g * hi_f + 10 + warm_hi * 5, 0, 255)),
        int(np.clip(b * hi_f + 10 - warm_hi * 4, 0, 255)),
    )
    return [(0.0, c0), (0.25, c1), (0.52, c2), (0.78, c3), (1.0, c4)]


# ---------- Exact Vanilla-Grounded 16 Dye Palettes ----------

DYE_NAMES = [
    "white", "orange", "magenta", "light_blue",
    "yellow", "lime", "pink", "gray",
    "silver", "cyan", "purple", "blue",
    "brown", "green", "red", "black",
]

TERRACOTTA_BASE_RGB: Dict[str, Tuple[int, int, int]] = {
    "plain": (156, 94, 68),
    "white": (212, 180, 162),
    "orange": (166, 86, 39),
    "magenta": (154, 89, 111),
    "light_blue": (114, 110, 141),
    "yellow": (190, 136, 36),
    "lime": (106, 121, 53),
    "pink": (166, 79, 81),
    "gray": (59, 43, 37),
    "silver": (138, 109, 100),
    "cyan": (88, 93, 93),
    "purple": (121, 71, 88),
    "blue": (75, 61, 94),
    "brown": (79, 52, 37),
    "green": (77, 85, 43),
    "red": (147, 61, 47),
    "black": (39, 25, 18),
}

CONCRETE_BASE_RGB: Dict[str, Tuple[int, int, int]] = {
    "white": (212, 217, 218),
    "orange": (228, 100, 8),
    "magenta": (174, 50, 164),
    "light_blue": (38, 142, 204),
    "yellow": (244, 179, 24),
    "lime": (97, 174, 26),
    "pink": (218, 103, 146),
    "gray": (57, 60, 65),
    "silver": (129, 129, 119),
    "cyan": (22, 124, 141),
    "purple": (104, 34, 162),
    "blue": (46, 50, 150),
    "brown": (99, 62, 34),
    "green": (75, 95, 37),
    "red": (148, 35, 35),
    "black": (14, 16, 22),
}

CONCRETE_POWDER_BASE_RGB: Dict[str, Tuple[int, int, int]] = {
    "white": (227, 228, 229),
    "orange": (230, 134, 32),
    "magenta": (196, 86, 188),
    "light_blue": (75, 184, 216),
    "yellow": (236, 202, 56),
    "lime": (128, 193, 44),
    "pink": (232, 155, 184),
    "gray": (79, 83, 88),
    "silver": (158, 158, 151),
    "cyan": (38, 152, 162),
    "purple": (136, 58, 182),
    "blue": (72, 75, 172),
    "brown": (129, 87, 56),
    "green": (99, 122, 46),
    "red": (172, 56, 53),
    "black": (28, 30, 36),
}

WOOL_BASE_RGB: Dict[str, Tuple[int, int, int]] = {
    "white": (235, 237, 238),
    "orange": (243, 120, 22),
    "magenta": (194, 71, 184),
    "light_blue": (60, 178, 221),
    "yellow": (250, 200, 42),
    "lime": (115, 189, 28),
    "pink": (240, 143, 175),
    "gray": (65, 70, 75),
    "silver": (145, 145, 138),
    "cyan": (22, 142, 150),
    "purple": (126, 44, 178),
    "blue": (55, 60, 164),
    "brown": (117, 74, 42),
    "green": (87, 114, 30),
    "red": (166, 41, 36),
    "black": (24, 25, 31),
}

GLASS_BASE_RGB: Dict[str, Tuple[int, int, int]] = {
    "white": (246, 250, 255),
    "orange": (226, 130, 50),
    "magenta": (188, 78, 222),
    "light_blue": (102, 164, 228),
    "yellow": (236, 228, 56),
    "lime": (128, 212, 32),
    "pink": (245, 132, 172),
    "gray": (82, 86, 92),
    "silver": (162, 166, 170),
    "cyan": (74, 146, 168),
    "purple": (136, 66, 192),
    "blue": (54, 84, 192),
    "brown": (112, 82, 54),
    "green": (98, 138, 54),
    "red": (172, 52, 52),
    "black": (28, 30, 38),
}


# ---------- Analytical SDF & Pattern Primitives ----------

def sdf_rounded_box(
    u: np.ndarray,
    v: np.ndarray,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    r: float = 0.0,
) -> np.ndarray:
    """Signed distance to axis-aligned rounded rectangle centered at (cx, cy) with half-sizes (hx, hy)."""
    dx = np.abs(u - cx) - max(hx - r, 0.0)
    dy = np.abs(v - cy) - max(hy - r, 0.0)
    outside = np.sqrt(np.maximum(dx, 0.0) ** 2 + np.maximum(dy, 0.0) ** 2)
    inside = np.minimum(np.maximum(dx, dy), 0.0)
    return (outside + inside - r).astype(np.float32)


def sdf_segment(
    u: np.ndarray,
    v: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> np.ndarray:
    """Unsigned distance to line segment (x0, y0) -> (x1, y1)."""
    px = u - x0
    py = v - y0
    bx = x1 - x0
    by = y1 - y0
    denom = max(bx * bx + by * by, 1e-8)
    t = np.clip((px * bx + py * by) / denom, 0.0, 1.0)
    dx = px - bx * t
    dy = py - by * t
    return np.sqrt(dx * dx + dy * dy).astype(np.float32)


def rect_mask(
    u: np.ndarray,
    v: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    feather: float = 0.002,
) -> np.ndarray:
    """Smooth anti-aliased axis-aligned rectangle mask in [0, 1]."""
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    hx = 0.5 * (x1 - x0)
    hy = 0.5 * (y1 - y0)
    d = sdf_rounded_box(u, v, cx, cy, hx, hy, 0.0)
    return 1.0 - smoothstep(-feather, feather, d)


def frame_bevel(
    u: np.ndarray,
    v: np.ndarray,
    border: float = 0.0625,
    bevel: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Periodic border frame geometry on [0, 1)^2.
    Returns (frame_mask, frame_height, inner_groove_mask).
    """
    d_edge = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    frame_mask = 1.0 - smoothstep(border - 0.004, border + 0.004, d_edge)
    # Bevel rises smoothly from outer edge and inner groove
    outer_slope = smoothstep(0.0, bevel, d_edge)
    inner_slope = smoothstep(0.0, bevel, np.abs(d_edge - border))
    groove = 1.0 - smoothstep(0.003, 0.016, np.abs(d_edge - border))
    height = np.clip(0.35 + 0.55 * outer_slope * (0.65 + 0.35 * inner_slope) - 0.32 * groove, 0.0, 1.0)
    return frame_mask.astype(np.float32), height.astype(np.float32), groove.astype(np.float32)


def hex_honeycomb_grid(
    size: int,
    cols: int = 4,
    warp_amp: float = 0.008,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    100% seamless periodic hexagonal grid (for honeycomb, basalt columns, glowstone).
    Returns (edge_dist, cell_center_dist, cell_id) in [0, 1].
    Note: cols must be even; rows chosen so aspect is close to regular hexagon while periodic.
    """
    u, v = uv_grid(size)
    if warp_amp > 0.0:
        wx = (fbm(size, period=6, octaves=3, seed=seed + 11) - 0.5) * 2.0 * warp_amp
        wy = (fbm(size, period=6, octaves=3, seed=seed + 29) - 0.5) * 2.0 * warp_amp
        u = np.mod(u + wx, 1.0)
        v = np.mod(v + wy, 1.0)

    # Periodic rectangular lattice with offset alternating rows -> Voronoi of brick-staggered centers!
    # Using exact 2-lattice hexagonal tiling (periodic over [0, 1) x [0, 1)):
    # Tile A at (ix, iy), Tile B at (ix + 0.5, iy + 0.5)
    nx = max(2, int(cols))
    ny = max(2, int(round(nx / np.sqrt(3.0) * 2.0)) // 2 * 2)  # even for clean tiling
    # Stretch ratios so cells are regular hexagons
    sx = float(nx)
    sy = float(ny) * 0.5  # each pair of offset rows takes 1/sy in v

    px = u * sx
    py = v * sy

    # Lattice A: integer centers (i, j)
    ax = np.floor(px + 0.5)
    ay = np.floor(py + 0.5)
    dax = px - ax
    day = (py - ay) * (sx / sy)

    # Lattice B: half-shifted centers (i + 0.5, j + 0.5)
    bx = np.floor(px) + 0.5
    by = np.floor(py) + 0.5
    dbx = px - bx
    dby = (py - by) * (sx / sy)

    da2 = dax * dax + day * day
    db2 = dbx * dbx + dby * dby

    use_a = da2 < db2
    rx = np.where(use_a, dax, dbx)
    ry = np.where(use_a, day, dby)
    cx = np.where(use_a, np.mod(ax.astype(np.int32), nx), np.mod(np.floor(bx).astype(np.int32), nx) + nx)
    cy = np.where(use_a, np.mod(ay.astype(np.int32), int(sy)), np.mod(np.floor(by).astype(np.int32), int(sy)))

    # Hexagonal metric distance from center to border
    hex_r = np.maximum(np.abs(rx), 0.5 * np.abs(rx) + 0.8660254 * np.abs(ry)) * 2.0
    edge_dist = np.clip(1.0 - hex_r, 0.0, 1.0).astype(np.float32)
    center_dist = np.clip(np.sqrt(rx * rx + ry * ry) * 1.7, 0.0, 1.0).astype(np.float32)

    h = ((cx.astype(np.uint32) * np.uint32(374761393) + cy.astype(np.uint32) * np.uint32(668265263) + np.uint32(seed)) ^ np.uint32(0x9E3779B9))
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    cid = (((h ^ (h >> np.uint32(16))) & np.uint32(0xFFFFFF)) / np.float32(16777216.0)).astype(np.float32)
    return edge_dist, center_dist, cid


def vanilla_cutout_mask(
    vanilla_rel: str,
    size: Union[int, Tuple[int, int]],
    smooth_sigma: float = 0.0,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load vanilla reference and upscale its cutout alpha mask cleanly.
    Returns (alpha_u8, guide_rgb) at target (H, W).
    """
    ref = load_vanilla_ref(REF_ROOT / vanilla_rel)
    guide = upscale_vanilla_guide(ref, target_size=size, alpha_mode="cutout")
    if smooth_sigma > 0.0:
        a_f = guide.alpha_u8.astype(np.float32) / 255.0
        a_s = ndimage.gaussian_filter(a_f, sigma=smooth_sigma)
        alpha_u8 = np.where(a_s >= threshold, np.uint8(255), np.uint8(0))
    else:
        alpha_u8 = np.where(guide.alpha_u8 >= 128, np.uint8(255), np.uint8(0))
    return alpha_u8, guide.guide_rgb


def vanilla_ref_rgba(vanilla_rel: str, size: Union[int, Tuple[int, int]], resample: str = "nearest") -> np.ndarray:
    """Load vanilla RGBA resized to (H, W) without premultiply corruption."""
    ref = load_vanilla_ref(REF_ROOT / vanilla_rel)
    if isinstance(size, int):
        th, tw = size, size
    else:
        th, tw = int(size[0]), int(size[1])
    bled = bleed_rgb_into_transparent(ref.rgba, alpha_threshold=0)
    filt = Image.Resampling.NEAREST if resample == "nearest" else Image.Resampling.BICUBIC
    rgb = np.asarray(Image.fromarray(bled[..., :3], "RGB").resize((tw, th), filt), dtype=np.uint8)
    a = np.asarray(Image.fromarray(ref.rgba[..., 3], "L").resize((tw, th), Image.Resampling.NEAREST), dtype=np.uint8)
    out = np.empty((th, tw, 4), dtype=np.uint8)
    out[..., :3] = rgb
    out[..., 3] = a
    return out


def render_pixel_glyph(
    pattern: Sequence[str],
    u: np.ndarray,
    v: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    soft_px: float = 0.002,
) -> np.ndarray:
    """Render an ASCII bitmap pattern smoothly inside [x0, x1] x [y0, y1] -> float32 mask [0, 1]."""
    rows = len(pattern)
    cols = len(pattern[0])
    grid = np.zeros((rows, cols), dtype=np.float32)
    for r, line in enumerate(pattern):
        for c, ch in enumerate(line):
            if ch != "." and ch != " ":
                grid[r, c] = 1.0
    h, w = u.shape
    lu = (u - x0) / max(x1 - x0, 1e-6)
    lv = (v - y0) / max(y1 - y0, 1e-6)
    inside = (lu >= 0.0) & (lu < 1.0) & (lv >= 0.0) & (lv < 1.0)
    ix = np.clip((lu * cols).astype(np.int32), 0, cols - 1)
    iy = np.clip((lv * rows).astype(np.int32), 0, rows - 1)
    mask = np.where(inside, grid[iy, ix], 0.0).astype(np.float32)
    if soft_px > 0.0:
        sigma = max(0.8, soft_px * min(h, w))
        mask = smoothstep(0.38, 0.62, ndimage.gaussian_filter(mask, sigma=sigma))
    return mask


# ---------- Shared Base Material Synthesizers (Cohesive Art Direction) ----------

def synth_oak_planks(
    size: int,
    seed: int,
    rows: int = 4,
    cols: int = 2,
    direction: str = "horizontal",
    palette: Optional[Sequence[Tuple[float, Tuple[int, int, int]]]] = None,
    mortar: float = 0.032,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rich illustrated-HD oak plank woodwork (returns albedo_rgb, height, roughness).
    Used across crafting table, bookshelf, beehive, barrel, piston, chests.
    """
    if palette is None:
        palette = [
            (0.00, (92, 62, 32)),
            (0.25, (132, 95, 52)),
            (0.55, (166, 126, 72)),
            (0.82, (194, 154, 94)),
            (1.00, (216, 178, 118)),
        ]
    if direction == "vertical":
        mg = masonry_grid(size, rows=cols, cols=rows, stagger=0.0, mortar_width=mortar, bevel_width=0.055, seed=seed)
    else:
        mg = masonry_grid(size, rows=rows, cols=cols, stagger=0.5, mortar_width=mortar, bevel_width=0.055, seed=seed)

    grain = anisotropic_grain(
        size,
        direction=direction,
        freq_along=3,
        freq_across=34,
        warp_amp=0.028,
        octaves=5,
        persistence=0.55,
        seed=seed + 17,
        ring_freq=4,
        ring_amp=0.28,
    )
    knots = fbm(size, period=12, octaves=3, seed=seed + 53)
    plank_var = (mg.brick_id - 0.5) * 0.22
    field = np.clip(0.42 + (grain - 0.5) * 0.52 + plank_var + (knots - 0.5) * 0.10, 0.0, 1.0)
    field = np.clip(field * (1.0 - 0.55 * mg.mortar_mask), 0.0, 1.0)

    alb = color_ramp(field, palette, smooth=True)
    height = np.clip(mg.height * 0.72 + grain * 0.24 + 0.04, 0.0, 1.0).astype(np.float32)
    alb = apply_cavity_ao(alb, height, strength=0.22)
    alb = apply_edge_highlight(alb, height, strength=0.10)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.02, brush_amp=0.025, brush_direction=direction, height_amp=0.02, seed=seed + 91)
    rough = np.clip(0.62 + (1.0 - grain) * 0.18 + mg.mortar_mask * 0.16, 0.48, 0.92).astype(np.float32)
    return alb, height, rough


def synth_obsidian_base(
    size: int,
    seed: int,
    crying: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Glossy volcanic obsidian glass with conchoidal fractures & deep indigo-violet luster.
    Returns (albedo_rgb, height, roughness, emissive).
    """
    vor = voronoi(size, cells=7, jitter=0.9, seed=seed, warp_amp=0.045, warp_period=5)
    vor2 = voronoi(size, cells=14, jitter=0.85, seed=seed + 19, warp_amp=0.03, warp_period=8)
    swirl = domain_warp_fbm(size, period=6, octaves=5, warp_period=4, warp_amp=0.14, seed=seed + 41, mode="ridged")
    fine = fbm(size, period=20, octaves=4, seed=seed + 77)

    # Conchoidal glossy facets + sharp recessed fractures
    fracture = 1.0 - smoothstep(0.0, 0.11, vor.edge)
    micro_frac = 1.0 - smoothstep(0.0, 0.08, vor2.edge)
    facet_slope = np.clip(0.5 + (vor.cell_id - 0.5) * 0.35 + (swirl - 0.5) * 0.35, 0.0, 1.0)
    height = np.clip(0.75 - 0.42 * fracture - 0.14 * micro_frac + (swirl - 0.5) * 0.18 + (fine - 0.5) * 0.06, 0.0, 1.0).astype(np.float32)

    obs_stops = [
        (0.00, (5, 3, 10)),
        (0.28, (15, 9, 28)),
        (0.55, (28, 18, 52)),
        (0.78, (48, 30, 82)),
        (1.00, (76, 48, 118)),
    ]
    alb = color_ramp(np.clip(facet_slope * (1.0 - 0.55 * fracture) + fine * 0.10, 0.0, 1.0), obs_stops, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.25, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.16)

    rough = np.clip(0.16 + 0.34 * fracture + 0.14 * micro_frac + (1.0 - swirl) * 0.08, 0.10, 0.72).astype(np.float32)
    emissive = np.zeros((size, size), dtype=np.float32)

    if crying:
        vein_mask = smoothstep(0.18, 0.02, vor.edge) * smoothstep(0.32, 0.68, fbm(size, period=4, octaves=3, seed=seed + 131))
        drip_mask = smoothstep(0.10, 0.015, vor2.edge) * smoothstep(0.45, 0.75, swirl)
        glow = np.clip(np.maximum(vein_mask * 1.15, drip_mask * 0.85), 0.0, 1.0)
        core = smoothstep(0.45, 0.92, glow)
        tear_col = color_ramp(
            glow,
            [
                (0.0, (42, 14, 78)),
                (0.35, (118, 34, 212)),
                (0.70, (176, 72, 255)),
                (1.0, (242, 198, 255)),
            ],
            smooth=True,
        )
        alb = blend_rgb(alb, tear_col, smoothstep(0.10, 0.45, glow))
        emissive = np.clip(glow * 0.88 + core * 0.12, 0.0, 0.98).astype(np.float32)
        rough = lerp(rough, 0.08, smoothstep(0.15, 0.6, glow))
        height = np.clip(height - 0.10 * smoothstep(0.2, 0.7, glow), 0.0, 1.0).astype(np.float32)

    return alb, height, rough, emissive


def synth_stone_base(
    size: int,
    seed: int,
    smooth: bool = False,
    dark: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crisp illustrated-HD architectural stone base (returns albedo_rgb, height, roughness)."""
    n1 = fbm(size, period=8, octaves=5, persistence=0.52, seed=seed)
    n2 = domain_warp_fbm(size, period=12, octaves=4, warp_period=6, warp_amp=0.06, seed=seed + 13)
    vor = voronoi(size, cells=10 if not smooth else 6, jitter=0.85, seed=seed + 29)
    cracks = 1.0 - smoothstep(0.0, 0.055 if not smooth else 0.03, vor.edge)

    if smooth:
        height = np.clip(0.55 + (n1 - 0.5) * 0.18 + (n2 - 0.5) * 0.14 - cracks * 0.08, 0.0, 1.0).astype(np.float32)
    else:
        height = np.clip(0.56 + (n1 - 0.5) * 0.34 + (n2 - 0.5) * 0.24 - cracks * 0.24, 0.0, 1.0).astype(np.float32)

    if dark:
        stops = [
            (0.0, (48, 50, 56)),
            (0.3, (74, 77, 84)),
            (0.6, (104, 107, 114)),
            (0.85, (132, 136, 142)),
            (1.0, (158, 162, 168)),
        ]
    else:
        stops = [
            (0.0, (78, 80, 84)),
            (0.28, (112, 115, 118)),
            (0.58, (144, 147, 150)),
            (0.84, (172, 175, 178)),
            (1.0, (198, 200, 202)),
        ]
    alb = color_ramp(np.clip(0.52 * n1 + 0.36 * n2 + 0.12 * vor.cell_id - 0.20 * cracks, 0.0, 1.0), stops, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.20 if not smooth else 0.12)
    alb = apply_edge_highlight(alb, height, strength=0.11 if not smooth else 0.08)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.025, brush_amp=0.015, height_amp=0.018, seed=seed + 71)
    r_base = 0.56 if smooth else 0.72
    rough = np.clip(r_base + (1.0 - height) * 0.18 + cracks * 0.14, 0.38, 0.94).astype(np.float32)
    return alb, height, rough


def synth_iron_metal(
    size: int,
    seed: int,
    dark: bool = False,
    direction: str = "horizontal",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Brushed & subtly hammered forged iron/steel metal (returns albedo, height, metallic, roughness)."""
    brush = anisotropic_grain(size, direction=direction, freq_along=4, freq_across=52, warp_amp=0.015, octaves=4, seed=seed)
    hammer = voronoi(size, cells=12, jitter=0.9, seed=seed + 19)
    wear = fbm(size, period=10, octaves=4, seed=seed + 37)

    dimple = smoothstep(0.0, 0.65, hammer.f1)
    height = np.clip(0.55 + (brush - 0.5) * 0.16 + (dimple - 0.5) * 0.12 + (wear - 0.5) * 0.10, 0.0, 1.0).astype(np.float32)

    if dark:
        stops = [
            (0.0, (36, 39, 45)),
            (0.3, (56, 60, 68)),
            (0.6, (78, 83, 92)),
            (0.85, (104, 110, 120)),
            (1.0, (132, 138, 148)),
        ]
        r_base = 0.36
        m_base = 0.88
    else:
        stops = [
            (0.0, (148, 152, 158)),
            (0.28, (186, 190, 196)),
            (0.58, (216, 220, 226)),
            (0.84, (236, 239, 244)),
            (1.0, (248, 250, 253)),
        ]
        r_base = 0.24
        m_base = 0.94

    field = np.clip(0.45 * brush + 0.35 * wear + 0.20 * dimple, 0.0, 1.0)
    alb = color_ramp(field, stops, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.14, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.12)
    met = np.clip(m_base - (1.0 - wear) * 0.08, 0.72, 0.98).astype(np.float32)
    rgh = np.clip(r_base + (1.0 - brush) * 0.12 + (1.0 - wear) * 0.08, 0.14, 0.56).astype(np.float32)
    return alb, height, met, rgh


def synth_netherrack_base(size: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Craggy crimson-charred volcanic flesh-rock with deep crevices & subtle ember micro-fissures."""
    vor = voronoi(size, cells=7, jitter=0.92, seed=seed, warp_amp=0.055, warp_period=5)
    vor2 = voronoi(size, cells=15, jitter=0.88, seed=seed + 23, warp_amp=0.04, warp_period=8)
    crag = domain_warp_fbm(size, period=7, octaves=5, warp_period=4, warp_amp=0.14, seed=seed + 41)
    ridge = ridged_fbm(size, period=10, octaves=4, seed=seed + 67)

    crevice = 1.0 - smoothstep(0.0, 0.14, vor.edge)
    sub_crev = 1.0 - smoothstep(0.0, 0.10, vor2.edge)
    height = np.clip(
        0.62 * (1.0 - 0.55 * crevice) + 0.22 * crag + 0.16 * ridge - 0.14 * sub_crev,
        0.0, 1.0,
    ).astype(np.float32)

    stops = [
        (0.00, (44, 14, 16)),
        (0.24, (78, 26, 26)),
        (0.52, (112, 42, 40)),
        (0.78, (142, 60, 52)),
        (1.00, (168, 82, 66)),
    ]
    field = np.clip(0.45 * height + 0.35 * crag + 0.20 * vor.cell_id, 0.0, 1.0)
    alb = color_ramp(field, stops, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.30, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.04, brush_amp=0.025, height_amp=0.03, seed=seed + 99)

    # Subtle glowing volcanic ember micro-fissures in deepest hotspots
    ember_spot = smoothstep(0.72, 0.90, fbm(size, period=5, octaves=3, seed=seed + 131))
    ember = np.clip(smoothstep(0.045, 0.006, vor.edge) * ember_spot, 0.0, 1.0)
    ember_col = lerp_rgb((195, 52, 12), (255, 168, 48), ember)
    alb = blend_rgb(alb, ember_col, ember * 0.78)
    emissive = (ember * 0.32).astype(np.float32)
    rough = np.clip(0.74 + crevice * 0.18 - ember * 0.30, 0.42, 0.95).astype(np.float32)
    return alb, height, rough, emissive


def synth_end_stone_base(size: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Porous pale golden-ivory lunar regolith with subtle violet-tinted craters & crisp normal depth."""
    vor_big = voronoi(size, cells=5, jitter=0.9, seed=seed, warp_amp=0.03, warp_period=4)
    vor_mid = voronoi(size, cells=11, jitter=0.88, seed=seed + 17, warp_amp=0.025, warp_period=7)
    vor_sm = voronoi(size, cells=22, jitter=0.85, seed=seed + 31)
    dust = domain_warp_fbm(size, period=9, octaves=5, warp_period=5, warp_amp=0.08, seed=seed + 53)

    # Crater bowls with raised rims (smooth parabolic bowls)
    c1 = np.where(vor_big.cell_id > 0.38, smoothstep(0.42, 0.10, vor_big.f1), 0.0)
    rim1 = np.where(vor_big.cell_id > 0.38, np.exp(-((vor_big.f1 - 0.38) / 0.09) ** 2), 0.0)
    c2 = np.where(vor_mid.cell_id > 0.32, smoothstep(0.38, 0.08, vor_mid.f1), 0.0)
    c3 = smoothstep(0.30, 0.05, vor_sm.f1) * 0.45

    crater_depth = np.clip(c1 * 0.52 + c2 * 0.34 + c3 * 0.18, 0.0, 1.0)
    height = np.clip(0.68 - 0.44 * crater_depth + 0.12 * rim1 + (dust - 0.5) * 0.18, 0.0, 1.0).astype(np.float32)

    stops = [
        (0.00, (148, 138, 118)),
        (0.25, (186, 184, 134)),
        (0.55, (218, 222, 158)),
        (0.82, (234, 240, 178)),
        (1.00, (246, 250, 202)),
    ]
    alb = color_ramp(np.clip(height * 0.72 + dust * 0.28, 0.0, 1.0), stops, smooth=True)
    # Subtle lunar violet tint inside deep crater pits
    violet_pit = color_ramp(crater_depth, [(0.0, (185, 178, 148)), (0.6, (162, 146, 156)), (1.0, (132, 116, 146))], smooth=True)
    alb = blend_rgb(alb, violet_pit, smoothstep(0.35, 0.85, crater_depth) * 0.42)
    alb = apply_cavity_ao(alb, height, strength=0.24, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.03, brush_amp=0.015, height_amp=0.025, seed=seed + 79)
    rough = np.clip(0.72 + crater_depth * 0.18 + (1.0 - dust) * 0.08, 0.55, 0.94).astype(np.float32)
    return alb, height, rough


# ---------- Channel-Safe Multi-Profile Exporter (Zero Pillow RGBA Premultiply Bug!) ----------

def _resize_channel_u8(ch: np.ndarray, new_h: int, new_w: int, method: Image.Resampling) -> np.ndarray:
    return np.asarray(Image.fromarray(ch, mode="L").resize((new_w, new_h), method), dtype=np.uint8)


def _resize_albedo_safe(
    albedo_u8: np.ndarray,
    new_h: int,
    new_w: int,
    alpha_mode: str,
    unsharp: Optional[Tuple[float, int, int]] = None,
) -> np.ndarray:
    """
    Resize RGB or RGBA albedo WITHOUT Pillow RGBA premultiplication!
    Preserves crisp cutout silhouettes and clean translucent alpha while avoiding dark halos.
    """
    h, w = albedo_u8.shape[:2]
    if (h, w) == (new_h, new_w):
        return albedo_u8

    has_alpha = albedo_u8.ndim == 3 and albedo_u8.shape[2] == 4
    if has_alpha:
        # Ensure RGB is bled into transparent pixels before resizing RGB
        src = bleed_rgb_into_transparent(albedo_u8, alpha_threshold=0) if alpha_mode == "cutout" else albedo_u8
        rgb_img = Image.fromarray(src[..., :3], mode="RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
        if unsharp is not None:
            rgb_img = rgb_img.filter(ImageFilter.UnsharpMask(radius=unsharp[0], percent=unsharp[1], threshold=unsharp[2]))
        rgb = np.asarray(rgb_img, dtype=np.uint8)
        if alpha_mode == "cutout":
            # Crisp alpha downscale with slight anti-aliased threshold so cutout stays sharp & connected
            a_soft = _resize_channel_u8(albedo_u8[..., 3], new_h, new_w, Image.Resampling.LANCZOS)
            a_near = _resize_channel_u8(albedo_u8[..., 3], new_h, new_w, Image.Resampling.NEAREST)
            # Keep crisp binary cutout while preserving thin 1-px features from nearest
            a = np.where((a_soft >= 115) | (a_near >= 200), np.uint8(255), np.uint8(0))
        else:
            a = _resize_channel_u8(albedo_u8[..., 3], new_h, new_w, Image.Resampling.LANCZOS)
        out = np.empty((new_h, new_w, 4), dtype=np.uint8)
        out[..., :3] = rgb
        out[..., 3] = a
        if alpha_mode == "cutout":
            out = bleed_rgb_into_transparent(out, alpha_threshold=0)
        return out

    rgb_img = Image.fromarray(albedo_u8, mode="RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
    if unsharp is not None:
        rgb_img = rgb_img.filter(ImageFilter.UnsharpMask(radius=unsharp[0], percent=unsharp[1], threshold=unsharp[2]))
    return np.asarray(rgb_img, dtype=np.uint8)


def _resize_mer_safe(mer_u8: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """
    Resize MER (RGB) or MERS (RGBA) channel-independently (NEVER via Pillow RGBA premultiply!)
    and re-enforce Bedrock's per-pixel Metalness vs Subsurface mutual exclusion rule.
    """
    h, w, ch = mer_u8.shape
    if (h, w) == (new_h, new_w):
        return mer_u8
    out = np.empty((new_h, new_w, ch), dtype=np.uint8)
    for c in range(ch):
        out[..., c] = _resize_channel_u8(mer_u8[..., c], new_h, new_w, Image.Resampling.LANCZOS)
    if ch == 4:
        # Strictly re-enforce Bedrock Vibrant Visuals MERS mutual exclusion:
        # if M > S -> S = 0; if S >= M and S > 0 -> M = 0
        m = out[..., 0]
        s = out[..., 3]
        metal_wins = m > s
        sub_wins = (s >= m) & (s > 0)
        out[..., 3] = np.where(metal_wins, np.uint8(0), s)
        out[..., 0] = np.where(sub_wins, np.uint8(0), m)
    return out


def _resize_normal_safe(normal_u8: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    h, w = normal_u8.shape[:2]
    if (h, w) == (new_h, new_w):
        return normal_u8
    img = Image.fromarray(normal_u8[..., :3], mode="RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
    return renormalize_normal(np.asarray(img, dtype=np.uint8))


def enforce_inventory_contract(mat: PBRMaterial, item: Dict[str, object]) -> PBRMaterial:
    """
    Ensure a synthesized PBRMaterial strictly satisfies every contract field in
    vanilla_inventory.json: exact target size, mer vs mers mode, alpha_mode, and emissive.
    """
    tw, th = item["target_sizes"]["ultra"]  # [W, H]
    if mat.shape != (th, tw):
        raise ValueError(f"{item['id']}: shape {mat.shape} != expected ({th}, {tw})")

    want_mers = (item["pbr_mode"] == "mers")
    alpha_mode = str(item["alpha_mode"])

    # Enforce MER vs MERS mode strictly
    sub = mat.subsurface
    if want_mers and sub is None:
        # Provide subtle non-metal dielectric subsurface default where metalness == 0
        sub = np.where(mat.metallic <= 0.05, np.float32(0.18), np.float32(0.0)).astype(np.float32)
    elif not want_mers and sub is not None:
        sub = None

    # Enforce alpha_mode strictly
    alb = mat.albedo
    if alpha_mode == "opaque" and alb.shape[2] == 4:
        alb = np.ascontiguousarray(alb[..., :3])
    elif alpha_mode in ("cutout", "translucent") and alb.shape[2] == 3:
        rgba = np.empty((th, tw, 4), dtype=np.uint8)
        rgba[..., :3] = alb
        rgba[..., 3] = 255
        alb = rgba

    # Ensure emissive items actually emit light in MER Green channel
    emi = mat.emissive
    if item.get("emissive") and float(emi.max()) < 0.05:
        raise ValueError(f"{item['id']}: inventory requires emissive=True but max emissive={float(emi.max()):.3f}")

    return PBRMaterial(
        albedo=alb,
        height=mat.height,
        metallic=mat.metallic,
        emissive=emi,
        roughness=mat.roughness,
        subsurface=sub,
        normal=mat.normal,
        normal_strength=mat.normal_strength,
        periodic=mat.periodic,
    )


def export_inventory_item(
    item: Dict[str, object],
    mat: PBRMaterial,
    pack_root: Path = PACK_ROOT,
    compress_level: int = 6,
) -> Dict[str, Path]:
    """
    Validate and export a single vanilla_inventory.json texture across:
      - Root pack (Ultra master: 1028x1028 or 1028x514) -> Albedo + MER/MERS + DirectX Normal + .texture_set.json
      - subpacks/vibrant (256x256 or 256x128) -> Albedo + channel-safe MER/MERS + re-normalized Normal + .texture_set.json
      - subpacks/performance (128x128 or 128x64) -> Albedo + channel-safe MER/MERS + .texture_set.json (NO normal!)
    """
    mat = enforce_inventory_contract(mat, item)
    pack_rel = Path(str(item["pack_path"]))
    sub_dir = pack_rel.parent
    base_name = pack_rel.name
    alpha_mode = str(item["alpha_mode"])

    albedo_u8 = mat.albedo
    mer_u8 = mat.pack_mer(enforce_mers_mutex=True)
    normal_u8 = mat.resolve_normal(convention="directx")
    if normal_u8 is None:
        raise ValueError(f"{item['id']}: needs_normal=True but material has neither height nor normal")

    is_mers = mat.has_subsurface
    mer_suffix = "_mers" if is_mers else "_mer"
    mer_key = "metalness_emissive_roughness_subsurface" if is_mers else "metalness_emissive_roughness"
    mer_stem = f"{base_name}{mer_suffix}"
    nrm_stem = f"{base_name}_normal"

    png_jobs: List[Tuple[np.ndarray, Path, int]] = []
    json_jobs: List[Tuple[Dict[str, object], Path]] = []

    # 1. Root Ultra Master
    ultra_dir = pack_root / sub_dir
    png_jobs.append((albedo_u8, ultra_dir / f"{base_name}.png", compress_level))
    png_jobs.append((mer_u8, ultra_dir / f"{mer_stem}.png", compress_level))
    png_jobs.append((normal_u8, ultra_dir / f"{nrm_stem}.png", compress_level))
    json_jobs.append((
        _core_pbr._build_texture_set_json(base_name, "1.21.30", mer_key, mer_stem, nrm_stem),
        ultra_dir / f"{base_name}.texture_set.json",
    ))

    # 2. Subpack Vibrant (256x256 or 256x128)
    vw, vh = item["target_sizes"]["vibrant"]
    vib_dir = pack_root / "subpacks" / "vibrant" / sub_dir
    vib_alb = _resize_albedo_safe(albedo_u8, vh, vw, alpha_mode=alpha_mode, unsharp=(1.0, 70, 3))
    vib_mer = _resize_mer_safe(mer_u8, vh, vw)
    vib_nrm = _resize_normal_safe(normal_u8, vh, vw)
    png_jobs.append((vib_alb, vib_dir / f"{base_name}.png", compress_level))
    png_jobs.append((vib_mer, vib_dir / f"{mer_stem}.png", compress_level))
    png_jobs.append((vib_nrm, vib_dir / f"{nrm_stem}.png", compress_level))
    json_jobs.append((
        _core_pbr._build_texture_set_json(base_name, "1.21.30", mer_key, mer_stem, nrm_stem),
        vib_dir / f"{base_name}.texture_set.json",
    ))

    # 3. Subpack Performance (128x128 or 128x64, NO normal!)
    pw, ph = item["target_sizes"]["performance"]
    perf_dir = pack_root / "subpacks" / "performance" / sub_dir
    perf_alb = _resize_albedo_safe(albedo_u8, ph, pw, alpha_mode=alpha_mode, unsharp=(0.8, 45, 3))
    perf_mer = _resize_mer_safe(mer_u8, ph, pw)
    png_jobs.append((perf_alb, perf_dir / f"{base_name}.png", compress_level))
    png_jobs.append((perf_mer, perf_dir / f"{mer_stem}.png", compress_level))
    json_jobs.append((
        _core_pbr._build_texture_set_json(base_name, "1.21.30", mer_key, mer_stem, None),
        perf_dir / f"{base_name}.texture_set.json",
    ))

    # Parallel PNG encoding + JSON write
    pool = _core_pbr._get_io_pool()
    futs = [pool.submit(_core_pbr._save_png, arr, path, cl) for arr, path, cl in png_jobs]
    for payload, jpath in json_jobs:
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for f in futs:
        f.result()

    return {
        "ultra": ultra_dir / f"{base_name}.png",
        "vibrant": vib_dir / f"{base_name}.png",
        "performance": perf_dir / f"{base_name}.png",
    }
