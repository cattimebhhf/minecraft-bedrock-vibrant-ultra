"""
nether_end_overhaul_v38.py — Complete v3.8 Nether & The End Visual Masterpiece Overhaul:
  1. BRIGHT COLORFUL BLACK HOLE THE END SKY:
     - 1024x1024 Bright Luminous Cosmic Nebula + Relativistic Gargantua Black Hole (end_sky.png)
       with blazing golden-white Einstein photon ring, warped electric-cyan -> magenta -> gold
       accretion disk, gravitational lensing halo arches, polar plasma jets & vivid rainbow starfield!
     - 512x512 Live Orbiting Hero Black Hole End Flash (end_flash.png) + Aurora End Portal!
  2. BRIGHT, VIBRANT, CRYSTAL-CLEAR NETHER & THE END LIGHTING + COLOR GRADING:
     - Lifted Nether ambient from 0.21..0.24 -> 0.74..0.86 (bright warm/teal biome colors!) & sun=98..110 lux
       + lifted shadow gain so every basalt ridge, crimson forest & fortress is vivid and easy to see!
     - Lifted The End sun from 36 -> 128 lux, ambient from 0.14 -> 0.48 (#DFD4FF), sky=0.92, flash=48 lux
       + bright cosmic violet-cyan atmospherics & color grading!
  3. COMPLETE SCULPTED 3D PBR OVERHAUL OF ALL NETHER & THE END BLOCK TEXTURES (ZERO VORONOI CLONES!):
     - Netherrack (layered volcanic scoria), Crimson/Warped Nylium (velvety bioluminescent mycelium),
       Soul Sand & Soul Soil (sculpted volcanic ash with recessed glowing cyan soul-hollows),
       Basalt/Polished/Smooth Basalt (fluted hexagonal volcanic columns),
       Blackstone/Polished/Bricks/Chiseled/Gilded Blackstone (ashlar volcanic slate + 24k gold veins),
       Nether Brick / Red / Cracked / Chiseled (kiln-fired fortress masonry),
       Quartz Ore (faceted translucent quartz crystal clusters), Nether Gold Ore (24k metallic nuggets),
       Ancient Debris (forged Damascus scroll iron-bronze), Glowstone (amber crystal geode),
       Shroomlight (bioluminescent gill lantern), Magma (obsidian plates over glowing molten lava),
       Obsidian & Crying Obsidian (conchoidal volcanic glass + radiant violet-cyan weeping veins),
       Nether/Warped Wart Blocks, Crimson & Warped Stems/Planks/Stripped Stems,
       End Stone (sculpted ivory-champagne lunar moonstone), End Bricks (celestial ashlar masonry),
       Purpur Block & Fluted Temple Pillar (royal amethyst carved marble),
       Chorus Plant & Radiant Star-Lotus Chorus Flower!
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from generator.core.noise import domain_warp_fbm, fbm, normalize01, smoothstep, voronoi
from generator.core.pbr import height_to_normal, pack_mer


def _save_png(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if arr.ndim == 2 else ("RGBA" if arr.shape[2] == 4 else "RGB")
    Image.fromarray(arr, mode=mode).save(dst, format="PNG", compress_level=6)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _write_ts(folder: Path, stem: str, has_sss: bool = False) -> None:
    mer_k = "metalness_emissive_roughness_subsurface" if has_sss else "metalness_emissive_roughness"
    ts = {
        "format_version": "1.21.30",
        "minecraft:texture_set": {
            "color": stem,
            mer_k: f"{stem}_mers",
            "normal": f"{stem}_normal",
        },
    }
    _write_json(folder / f"{stem}.texture_set.json", ts)


def _blur_f(arr: np.ndarray, radius: float) -> np.ndarray:
    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32) / 255.0


def _make_brick_mask(size: int, rows: int, cols: int, mortar_px: float, bevel_px: float, offset_half: bool = True, seed: int = 1):
    """Seamless periodic masonry brick height, mortar mask, and per-brick random ID field."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    row_h = size / float(rows)
    col_w = size / float(cols)
    r_idx = np.floor(yy / row_h).astype(np.int32)
    x_shift = (r_idx % 2) * (col_w * 0.5) if offset_half else 0.0
    xx_s = (xx + x_shift) % size
    c_idx = np.floor(xx_s / col_w).astype(np.int32)

    # Distance to nearest brick edge in pixels
    ly = yy % row_h
    lx = xx_s % col_w
    dy = np.minimum(ly, row_h - ly)
    dx = np.minimum(lx, col_w - lx)
    d_edge = np.minimum(dx, dy)

    # Organic hand-chiseled mortar wobble
    wob = (fbm((size, size), period=16, octaves=3, seed=seed) - 0.5) * (mortar_px * 0.65)
    d_w = d_edge + wob
    mortar = smoothstep(mortar_px * 1.15, mortar_px * 0.45, d_w)
    bevel = smoothstep(mortar_px * 0.55, mortar_px + bevel_px, d_w)

    # Deterministic per-brick variation [0, 1]
    rng = np.random.default_rng(seed + 99)
    table = rng.uniform(0.0, 1.0, (rows + 2, cols + 2)).astype(np.float32)
    brick_id = table[r_idx % rows, c_idx % cols]
    return bevel, mortar, brick_id, dx / col_w, dy / row_h


# ---------------------------------------------------------------------------
# 1. BRIGHT COLORFUL BLACK HOLE THE END SKY (1024x1024) + HERO FLASH (512x512)
# ---------------------------------------------------------------------------

def _render_gargantua_black_hole_layer(size: int, tilt_deg: float = -22.0, radius: float = 0.145, seed: int = 8801) -> Tuple[np.ndarray, np.ndarray]:
    """
    Renders a breathtaking, luminous relativistic Black Hole (Interstellar Gargantua style
    in vibrant cosmic aurora colors: hot white-gold photon ring, blazing electric cyan ->
    radiant magenta-violet -> solar gold warped accretion disk, gravitationally lensed upper
    & lower arches, and twin relativistic polar plasma jets!).
    Returns (rgb_float [0..2.2], occlusion_mask [0..1] for event horizon core).
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1) - 0.5) * 2.0
    v = (yy / (size - 1) - 0.5) * 2.0

    # Tilt black hole cleanly for cinematic composition
    rad = math.radians(tilt_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    xr = u * ca - v * sa
    yr = u * sa + v * ca
    r = np.sqrt(xr * xr + yr * yr + 1e-6)
    ang = np.arctan2(yr, xr)

    # Organic swirling plasma turbulence
    swirl = normalize01(fbm((size, size), period=10, octaves=5, seed=seed))
    fine_swirl = normalize01(fbm((size, size), period=24, octaves=4, seed=seed + 13))

    # 1. Event Horizon Shadow (jet-black core)
    eh_r = radius
    shadow = smoothstep(eh_r * 1.04, eh_r * 0.90, r)  # 1 inside event horizon

    # 2. Razor-Sharp Blazing Photon Ring (Einstein ring hugging the shadow!)
    photon_ring = np.exp(-((r - eh_r * 1.05) / (eh_r * 0.085)) ** 2) * (1.15 + 0.35 * np.cos(ang + 0.5))
    inner_glow = np.exp(-((r - eh_r * 1.18) / (eh_r * 0.28)) ** 2) * (0.65 + 0.35 * swirl)

    # 3. Gravitationally Lensed Upper & Lower Accretion Arches (signature Black Hole silhouette!)
    # Light from the back side of the disk bends over & under the black hole!
    lens_r = np.sqrt((xr * 0.94) ** 2 + (yr * 1.04) ** 2 + 1e-6)
    arch_band = np.exp(-((lens_r - eh_r * 1.54) / (eh_r * 0.46)) ** 2) * (0.48 + 0.52 * smoothstep(0.05, 0.55, np.abs(yr) / (r + 1e-4)))
    arch_stripes = 0.80 + 0.20 * np.sin((lens_r / eh_r) * 10.5 + swirl * 4.5 + fine_swirl * 1.5)
    lensed_arch = arch_band * arch_stripes * smoothstep(eh_r * 0.96, eh_r * 1.14, r)

    # 4. Wide Tilted Relativistic Accretion Disk (flattened ellipse with silky glowing plasma streams!)
    disk_r = np.sqrt((xr * 0.44) ** 2 + (yr * 2.70) ** 2 + 1e-6)
    disk_env = smoothstep(eh_r * 0.85, eh_r * 1.18, disk_r) * np.exp(-((np.abs(disk_r - eh_r * 1.32) / (eh_r * 1.55)) ** 1.55))
    # Silky relativistic plasma streams + Doppler beaming (brighter approaching side!)
    spiral_phase = (disk_r / eh_r) * 6.0 - ang * 2.0 + swirl * 3.8 + fine_swirl * 1.8
    filaments = 0.72 + 0.28 * np.sin(spiral_phase) * (0.65 + 0.35 * fine_swirl)
    doppler = 0.84 + 0.42 * np.clip(-xr / (r + 0.15), -1.0, 1.0)
    # Clean equatorial front plasma ribbon passing smoothly across the center of the black hole!
    equator_band = np.exp(-(((yr - eh_r * 0.04) / (eh_r * 0.23)) ** 2)) * np.exp(-((np.abs(xr) / (eh_r * 2.75)) ** 2.2)) * (0.80 + 0.20 * swirl)
    disk_front = smoothstep(-0.04, 0.14, yr)
    disk_power = disk_env * filaments * doppler * 1.58

    # 5. Twin Luminous Relativistic Polar Plasma Jets (shooting turquoise-violet beams vertically!)
    jet_w = eh_r * (0.20 + 0.38 * np.abs(yr))
    jet_beam = np.exp(-((xr / (jet_w + 1e-4)) ** 2)) * smoothstep(eh_r * 1.08, eh_r * 1.65, np.abs(yr)) * np.exp(-((np.abs(yr) / 0.86) ** 1.7))
    jet_beam *= (0.68 + 0.32 * fine_swirl)

    # 6. Wide Soft Radiant Cosmic Halo (illuminates surrounding nebula!)
    halo = np.exp(-((r / (eh_r * 4.0)) ** 1.55)) * (0.60 + 0.40 * swirl)

    # Vibrant Aurora-Plasma Color Palette (hot white-gold inner -> solar gold -> neon magenta -> electric cyan!)
    radial_t = np.clip((disk_r - eh_r * 0.95) / (eh_r * 2.3), 0.0, 1.0)
    c0 = np.array([1.00, 0.97, 0.86], dtype=np.float32)
    c1 = np.array([1.00, 0.70, 0.28], dtype=np.float32)
    c2 = np.array([1.00, 0.26, 0.84], dtype=np.float32)
    c3 = np.array([0.16, 0.94, 1.00], dtype=np.float32)
    t_a = smoothstep(0.0, 0.30, radial_t)[..., None]
    t_b = smoothstep(0.26, 0.62, radial_t)[..., None]
    t_c = smoothstep(0.55, 0.94, radial_t)[..., None]
    disk_col = c0 * (1.0 - t_a) + c1 * t_a
    disk_col = disk_col * (1.0 - t_b) + c2 * t_b
    disk_col = disk_col * (1.0 - t_c) + c3 * t_c

    arch_t = np.clip(0.32 + 0.45 * swirl + 0.23 * (xr + 0.5), 0.0, 1.0)[..., None]
    arch_col = c1 * (1.0 - arch_t) + c2 * (arch_t * 0.55) + c3 * (arch_t * 0.45)

    # Composite layers cleanly (back arch + jets -> crisp black event horizon -> smooth glowing equatorial ribbon + photon ring!)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb += halo[..., None] * np.array([0.42, 0.24, 0.78], dtype=np.float32) * 0.82
    rgb += lensed_arch[..., None] * arch_col * 1.55
    rgb += jet_beam[..., None] * np.array([0.30, 0.94, 1.00], dtype=np.float32) * 1.05
    rgb += jet_beam[..., None] * np.array([0.92, 0.34, 1.00], dtype=np.float32) * 0.55 * swirl[..., None]
    rgb += (disk_power * (1.0 - disk_front))[..., None] * disk_col * 0.85

    # Pure jet-black event horizon shadow (only crossed by the smooth blazing equatorial plasma ribbon!)
    shadow_occl = shadow * (1.0 - 0.82 * np.clip(equator_band * 1.35, 0.0, 1.0))
    rgb *= (1.0 - shadow_occl[..., None])

    # Add blazing outer front disk, smooth glowing equatorial plasma bridge & razor-sharp golden-white photon ring!
    front_outer = disk_power * disk_front * (1.0 - shadow * 0.92)
    rgb += front_outer[..., None] * disk_col
    rgb += equator_band[..., None] * (c0 * 0.62 + c1 * 0.38) * 1.35
    rgb += photon_ring[..., None] * np.array([1.0, 0.96, 0.82], dtype=np.float32) * 1.65
    rgb += inner_glow[..., None] * np.array([1.0, 0.78, 0.42], dtype=np.float32) * 0.80

    return rgb, shadow_occl


def generate_black_hole_end_sky_1024(size: int = 1024, seed: int = 9901) -> Image.Image:
    """
    1024x1024 BRIGHT COLORFUL COSMIC NEBULA + LUMINOUS BLACK HOLE SKY (textures/environment/end_sky.png)!
    Seamless-edge vibrant nebula rivers (sapphire, luminous violet, electric turquoise-cyan,
    rose-magenta, stardust gold) framing a breathtaking bright Gargantua Black Hole so The End
    is vivid, bright, colorful, and unforgettable 100% of the time!
    """
    neb_w = domain_warp_fbm((size, size), period=4, octaves=5, warp_amp=0.38, seed=seed)
    neb_c = normalize01(fbm((size, size), period=6, octaves=5, seed=seed + 11))
    neb_g = normalize01(fbm((size, size), period=8, octaves=4, seed=seed + 23))
    dust = normalize01(fbm((size, size), period=14, octaves=4, seed=seed + 37))

    # Bright, rich cosmic nebula base (NEVER pitch black!)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb[..., 0] = 0.16 + 0.28 * neb_w
    rgb[..., 1] = 0.12 + 0.22 * neb_c
    rgb[..., 2] = 0.38 + 0.42 * neb_w

    # Flowing luminous nebula bands: electric turquoise-cyan, cosmic orchid-magenta & golden stardust!
    cyan_cloud = smoothstep(0.36, 0.80, neb_c) * (0.58 + 0.42 * dust)
    mag_cloud = smoothstep(0.38, 0.82, neb_w) * (0.58 + 0.42 * (1.0 - neb_c))
    gold_cloud = smoothstep(0.52, 0.88, neb_g) * smoothstep(0.32, 0.72, neb_w)

    rgb += cyan_cloud[..., None] * np.array([0.14, 0.82, 1.00], dtype=np.float32) * 0.72
    rgb += mag_cloud[..., None] * np.array([0.92, 0.24, 0.84], dtype=np.float32) * 0.66
    rgb += gold_cloud[..., None] * np.array([1.00, 0.76, 0.34], dtype=np.float32) * 0.52

    # Crisp sparkling multi-colored starfield + diffraction cross stars!
    rng = np.random.default_rng(seed + 77)
    star_colors = [
        (1.00, 0.98, 0.95),
        (0.68, 0.95, 1.00),
        (1.00, 0.76, 0.96),
        (1.00, 0.88, 0.62),
        (0.76, 0.82, 1.00),
    ]
    # 1,600 crisp pinprick stars
    xs = rng.integers(0, size, 1600)
    ys = rng.integers(0, size, 1600)
    bs = rng.uniform(0.45, 1.15, 1600)
    for x, y, b in zip(xs, ys, bs):
        sc = star_colors[int(rng.integers(0, len(star_colors)))]
        rgb[y, x, 0] += b * sc[0]
        rgb[y, x, 1] += b * sc[1]
        rgb[y, x, 2] += b * sc[2]
    # 55 bright hero stars with soft cross-flare spikes
    for _ in range(55):
        cx = int(rng.integers(12, size - 12))
        cy = int(rng.integers(12, size - 12))
        sc = np.array(star_colors[int(rng.integers(0, len(star_colors)))], dtype=np.float32)
        rad_s = int(rng.integers(5, 11))
        for d in range(-rad_s, rad_s + 1):
            w = math.exp(-abs(d) / (rad_s * 0.36))
            rgb[cy, cx + d] += sc * (0.95 * w)
            rgb[cy + d, cx] += sc * (0.95 * w)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                w = math.exp(-(dx * dx + dy * dy) / 2.2)
                rgb[cy + dy, cx + dx] += sc * (1.15 * w)

    # Composite the Hero Bright Colorful Gargantua Black Hole right in the nebula heart!
    # Gently dim nebula right behind the blazing accretion disk so gold/magenta/cyan plasma never clips to white!
    bh_rgb, bh_shadow = _render_gargantua_black_hole_layer(size, tilt_deg=-20.0, radius=0.148, seed=seed + 201)
    bh_luma = np.clip(np.max(bh_rgb, axis=-1), 0.0, 1.0)
    bg_keep = np.clip(1.0 - bh_shadow - 0.55 * bh_luma, 0.0, 1.0)
    rgb = rgb * bg_keep[..., None] + bh_rgb * 0.92

    # Color-preserving Reinhard highlight compression keeping nebula bright & Black Hole colors razor-vivid!
    rgb_tm = rgb / (1.0 + 0.68 * rgb)
    out = np.clip(np.power(np.clip(rgb_tm, 0.0, 1.0), 0.86) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def generate_black_hole_end_flash_512(size: int = 512, seed: int = 9944) -> Image.Image:
    """
    512x512 Live Radiant Black Hole Accretion-Disk Flash (textures/environment/end_flash.png):
    Clean zero-alpha outer edge so ZERO square boundary ever shows in the End sky!
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1) - 0.5) * 2.0
    v = (yy / (size - 1) - 0.5) * 2.0
    r = np.sqrt(u * u + v * v + 1e-6)

    bh_rgb, bh_shadow = _render_gargantua_black_hole_layer(size, tilt_deg=-24.0, radius=0.19, seed=seed)
    edge_fade = smoothstep(0.96, 0.46, r)
    bh_rgb *= edge_fade[..., None]
    bh_shadow *= edge_fade

    # Smooth alpha covering both the glowing accretion plasma AND the black event horizon core!
    lum = np.max(bh_rgb, axis=-1)
    alpha = np.clip(np.maximum(lum * 1.15, bh_shadow * 0.96), 0.0, 1.0) * edge_fade

    # Un-premultiplied vibrant RGB (clean dark core inside event horizon, blazing cyan-magenta-gold outside!)
    rgb_tm = bh_rgb / (1.0 + 0.35 * bh_rgb)
    rgb_u8 = np.clip(np.power(np.clip(rgb_tm, 0.0, 1.0), 0.85) * 255.0, 0, 255).astype(np.uint8)
    a_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.concatenate([rgb_u8, a_u8[..., None]], axis=-1), mode="RGBA")


def generate_aurora_end_portal_colors(size: int = 16) -> Image.Image:
    """Vibrant turquoise-violet-gold aurora End Portal color ramp."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size - 1)
    r = np.clip(95 + 150 * np.sin(xx * math.pi) + 40 * yy, 0, 255)
    g = np.clip(115 + 130 * np.cos((xx - 0.35) * math.pi) + 35 * (1 - yy), 0, 255)
    b = np.clip(215 + 40 * np.sin((xx + yy) * math.pi), 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# 2. SCULPTED 3D PBR NETHER & THE END BLOCK TEXTURE SUITE (ZERO VORONOI CLONES!)
# ---------------------------------------------------------------------------

def _make_volcanic_netherrack(size: int, seed: int = 7001):
    """Rugged craggy volcanic scoria / fractured igneous rock with porous basaltic grit & 3D directional rock ledges!"""
    # Chunky irregular volcanic rock blocks blended smoothly with multi-scale igneous strata & scoria pores
    vr = voronoi((size, size), cells=6, seed=seed, warp_amp=0.28)
    rock_blocks = smoothstep(0.0, 0.22, vr.edge) * (0.68 + 0.32 * ((vr.cell_id % 11).astype(np.float32) / 10.0))
    crevice = smoothstep(0.08, 0.0, vr.edge) * 0.65
    strata = normalize01(fbm((size, size), period=7, octaves=5, seed=seed + 7))
    crags = normalize01(fbm((size, size), period=16, octaves=4, seed=seed + 15))
    pores = smoothstep(0.68, 0.92, normalize01(fbm((size, size), period=36, octaves=3, seed=seed + 19)))
    grit = normalize01(fbm((size, size), period=72, octaves=2, seed=seed + 31))

    h = np.clip(0.36 * rock_blocks + 0.30 * strata + 0.22 * crags + 0.12 * grit - 0.22 * crevice - 0.14 * pores, 0.0, 1.0)
    # Sculpted directional bevel shade so volcanic crags pop crisply in 3D under ambient & point lights!
    gy, gx = np.gradient(_blur_f(h, 1.2))
    relief = np.clip(0.5 + (gx + gy) * 14.0, 0.18, 0.90)
    ao = np.clip(0.66 + 0.34 * h - 0.20 * crevice - 0.14 * pores, 0.34, 1.0)

    # Rich warm volcanic terracotta-crimson with dusty rust-ochre mineral highlights!
    r = np.clip((104 + 98 * h + 26 * (relief - 0.5)) * ao, 54, 214)
    g = np.clip((40 + 48 * h + 15 * (relief - 0.5)) * ao, 22, 108)
    b = np.clip((36 + 40 * h + 12 * (relief - 0.5)) * ao, 20, 96)
    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.75), strength=6.4, periodic=True)
    rough = np.clip(0.66 + 0.24 * (1.0 - h) - 0.10 * grit, 0.46, 0.90).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), np.float32), np.zeros((size, size), np.float32), rough, np.zeros((size, size), np.float32))
    return alb, mers, norm, h


def _make_nylium(size: int, warped: bool, is_side: bool, seed: int):
    """Velvety alien fungal moss mat with delicate glowing mycelium veins & spore buds."""
    n_alb, n_mers, n_norm, n_h = _make_volcanic_netherrack(size, seed=seed)
    mycel = domain_warp_fbm((size, size), period=8, octaves=5, warp_amp=0.35, seed=seed + 41)
    veins = 1.0 - smoothstep(0.0, 0.14, np.abs(fbm((size, size), period=14, octaves=4, seed=seed + 53) - 0.5))
    tufts = normalize01(fbm((size, size), period=32, octaves=3, seed=seed + 67))
    spores = smoothstep(0.84, 0.96, normalize01(fbm((size, size), period=48, octaves=3, seed=seed + 79)))

    h_moss = np.clip(0.45 * mycel + 0.35 * tufts + 0.20 * veins, 0.0, 1.0)
    if warped:
        # Vivid electric-teal & lush turquoise-jade mycelium with luminous cyan spore glints!
        mr = np.clip(18 + 46 * h_moss + 48 * veins + 70 * spores, 12, 185)
        mg = np.clip(102 + 104 * h_moss + 42 * veins + 55 * spores, 72, 245)
        mb = np.clip(106 + 96 * h_moss + 46 * veins + 62 * spores, 78, 248)
    else:
        # Rich velvet ruby-scarlet mycelium with warm ember-rose veins & golden-pink spores!
        mr = np.clip(118 + 102 * h_moss + 35 * veins + 45 * spores, 86, 245)
        mg = np.clip(22 + 52 * h_moss + 34 * veins + 85 * spores, 18, 175)
        mb = np.clip(34 + 48 * h_moss + 28 * veins + 55 * spores, 24, 145)

    moss_rgb = np.stack([mr, mg, mb], axis=-1)
    emiss = (spores * 0.42 + veins * 0.16).astype(np.float32)

    if not is_side:
        alb = moss_rgb.astype(np.uint8)
        h_fin = h_moss
        em_fin = emiss
        rough = np.clip(0.56 + 0.26 * (1.0 - h_moss) - 0.18 * veins, 0.32, 0.84).astype(np.float32)
    else:
        yy = np.linspace(0.0, 1.0, size)[:, None]
        drip = 0.24 + 0.18 * normalize01(fbm((size, size), period=6, octaves=3, seed=seed + 83))[0:1, :]
        drip_w = smoothstep(0.04, -0.04, yy - drip - 0.06 * (tufts - 0.5))
        alb = np.clip(n_alb.astype(np.float32) * (1.0 - drip_w[..., None]) + moss_rgb * drip_w[..., None], 0, 255).astype(np.uint8)
        h_fin = n_h * (1.0 - drip_w) + (0.62 + 0.38 * h_moss) * drip_w
        em_fin = emiss * drip_w
        rough = np.clip(0.72 * (1.0 - drip_w) + 0.54 * drip_w, 0.35, 0.88).astype(np.float32)

    norm = height_to_normal(_blur_f(h_fin, 0.8), strength=5.4, periodic=True)
    mers = pack_mer(np.zeros((size, size), np.float32), em_fin, rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_soul_block(size: int, is_sand: bool, seed: int):
    """Sculpted dark volcanic ash-sand with wind ripples, carved spirit troughs & glowing cyan soul wisps!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    dune = domain_warp_fbm((size, size), period=6, octaves=5, warp_amp=0.38, seed=seed)
    ripples = 0.5 + 0.5 * np.sin((yy * 10.0 + dune * 2.2) * 2.0 * math.pi)
    grain = normalize01(fbm((size, size), period=56, octaves=3, seed=seed + 11))
    wisps = 1.0 - smoothstep(0.0, 0.14, np.abs(domain_warp_fbm((size, size), period=7, octaves=4, warp_amp=0.45, seed=seed + 29) - 0.5))

    if is_sand:
        h = np.clip(0.46 * dune + 0.24 * ripples + 0.22 * grain + 0.08 * (1.0 - wisps), 0.0, 1.0)
        # Sculptural recessed wind-carved spirit hollows (organic erosion, NOT cartoon emoji!)
        hollow = np.zeros((size, size), dtype=np.float32)
        for cx, cy, rx, ry in [(0.26, 0.30, 0.12, 0.15), (0.74, 0.68, 0.13, 0.16), (0.64, 0.22, 0.09, 0.11), (0.24, 0.78, 0.10, 0.12)]:
            dx = np.minimum(np.abs(xx - cx), 1.0 - np.abs(xx - cx)) / rx
            dy = np.minimum(np.abs(yy - cy), 1.0 - np.abs(yy - cy)) / ry
            d = np.sqrt(dx * dx + dy * dy + 1e-6)
            hollow = np.maximum(hollow, smoothstep(1.0, 0.18, d) * (0.65 + 0.35 * dune))
        h = np.clip(h - 0.44 * hollow, 0.0, 1.0)
        gy, gx = np.gradient(_blur_f(h, 1.4))
        relief = np.clip(0.5 + (gx + gy) * 14.0, 0.15, 0.92)
        glow_cyan = np.clip((hollow * 0.55 + wisps * 0.32) * smoothstep(0.28, 0.82, wisps), 0.0, 0.85).astype(np.float32)
        r = np.clip(56 + 74 * h + 22 * (relief - 0.5) - 20 * hollow, 26, 152)
        g = np.clip(44 + 58 * h + 18 * (relief - 0.5) + 64 * glow_cyan, 22, 168)
        b = np.clip(36 + 48 * h + 14 * (relief - 0.5) + 108 * glow_cyan, 20, 206)
    else:
        # Soul soil: layered fibrous dark volcanic peat with warm umber & cyan mineral veins
        strat = normalize01(fbm((size, size), period=10, octaves=4, seed=seed + 43))
        h = np.clip(0.45 * dune + 0.32 * strat + 0.23 * grain, 0.0, 1.0)
        gy, gx = np.gradient(_blur_f(h, 1.2))
        relief = np.clip(0.5 + (gx + gy) * 14.0, 0.18, 0.90)
        glow_cyan = (smoothstep(0.68, 0.94, wisps) * 0.28).astype(np.float32)
        r = np.clip(54 + 62 * h + 18 * (relief - 0.5), 28, 134)
        g = np.clip(45 + 52 * h + 14 * (relief - 0.5) + 38 * glow_cyan, 24, 142)
        b = np.clip(38 + 46 * h + 12 * (relief - 0.5) + 68 * glow_cyan, 22, 168)

    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.85), strength=5.8, periodic=True)
    rough = np.clip(0.70 + 0.22 * (1.0 - h) - 0.16 * glow_cyan, 0.46, 0.94).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), np.float32), glow_cyan * 0.72, rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_basalt(size: int, kind: str, seed: int):
    """Authentic fluted volcanic basalt columns (side/top/polished/smooth) with crisp slate micro-grain!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = yy / float(size)
    grain = normalize01(fbm((size, size), period=36, octaves=4, seed=seed + 11))
    streak = normalize01(fbm((size, size), period=12, octaves=4, seed=seed + 23))

    if kind in ("side", "polished_side"):
        n_cols = 8 if kind == "side" else 6
        phase = u * n_cols * 2.0 * math.pi
        wob = (fbm((size, size), period=6, octaves=3, seed=seed) - 0.5) * (0.45 if kind == "side" else 0.12)
        flute = 0.5 + 0.5 * np.cos(phase + wob * 3.0)
        crevice = smoothstep(0.18, 0.02, flute)
        v_band = 0.5 + 0.5 * np.sin(v * 6.0 * math.pi + streak * 2.2)
        h = np.clip(0.56 * flute + 0.24 * grain + 0.14 * v_band - 0.25 * crevice, 0.0, 1.0)
        base = 62 if kind == "side" else 74
        span = 68 if kind == "side" else 76
        rough_base = 0.56 if kind == "side" else 0.26
    elif kind in ("top", "polished_top"):
        # Concentric hexagonal crystalline column cross-section!
        dx = np.abs(u - 0.5)
        dy = np.abs(v - 0.5)
        hex_d = np.maximum(dx, dy * 0.866 + dx * 0.5) * 2.0
        rings = 0.5 + 0.5 * np.cos(hex_d * 22.0 + grain * 1.4)
        border = smoothstep(0.92, 0.78, np.maximum(dx, dy) * 2.0)
        h = np.clip(0.45 * border + 0.30 * rings + 0.25 * grain, 0.0, 1.0)
        base, span = (64, 72) if kind == "top" else (78, 78)
        rough_base = 0.52 if kind == "top" else 0.24
    else:
        # Smooth basalt: honed charcoal-slate volcanic stone with subtle mineral sheen!
        sw = domain_warp_fbm((size, size), period=6, octaves=4, warp_amp=0.28, seed=seed)
        h = np.clip(0.65 * sw + 0.35 * grain, 0.0, 1.0)
        base, span, rough_base = 56, 62, 0.30

    r = np.clip(base + span * h, 34, 178)
    g = np.clip(base + 3 + span * h, 36, 182)
    b = np.clip(base + 11 + (span + 6) * h, 42, 196)
    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.7), strength=5.2 if "side" in kind else 4.2, periodic=True)
    rough = np.clip(rough_base + 0.24 * (1.0 - h), 0.16, 0.82).astype(np.float32)
    metal = np.full((size, size), 0.12 if "polished" in kind else 0.06, dtype=np.float32)
    mers = pack_mer(metal, np.zeros((size, size), np.float32), rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_blackstone(size: int, kind: str, seed: int):
    """Sculpted volcanic obsidian-slate masonry (raw, polished, bricks, cracked, chiseled, gilded 24k gold!)."""
    slate = domain_warp_fbm((size, size), period=8, octaves=5, warp_amp=0.35, seed=seed)
    grain = normalize01(fbm((size, size), period=44, octaves=3, seed=seed + 13))
    gold_mask = np.zeros((size, size), dtype=np.float32)

    if kind in ("bricks", "cracked_bricks"):
        bevel, mortar, bid, _, _ = _make_brick_mask(size, rows=4, cols=2, mortar_px=size * 0.014, bevel_px=size * 0.022, seed=seed)
        h = np.clip(0.14 + 0.56 * bevel + 0.18 * slate + 0.12 * grain + 0.08 * (bid - 0.5) - 0.22 * mortar, 0.0, 1.0)
        if kind == "cracked_bricks":
            crack = 1.0 - smoothstep(0.0, 0.055, np.abs(domain_warp_fbm((size, size), period=7, octaves=4, warp_amp=0.45, seed=seed + 61) - 0.5))
            h = np.clip(h - 0.45 * crack, 0.0, 1.0)
        rough_base = 0.34
    elif kind == "polished":
        bevel, mortar, _, _, _ = _make_brick_mask(size, rows=2, cols=2, mortar_px=size * 0.010, bevel_px=size * 0.028, offset_half=False, seed=seed)
        h = np.clip(0.24 + 0.52 * bevel + 0.16 * slate + 0.08 * grain - 0.18 * mortar, 0.0, 1.0)
        rough_base = 0.22
    elif kind == "chiseled":
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
        dx, dy = np.abs(xx - 0.5), np.abs(yy - 0.5)
        frame1 = smoothstep(0.03, 0.0, np.abs(np.maximum(dx, dy) - 0.42))
        frame2 = smoothstep(0.028, 0.0, np.abs(np.maximum(dx, dy) - 0.26))
        snout = smoothstep(0.03, 0.0, np.abs(np.maximum(dx * 1.15, dy * 1.35) - 0.14))
        h = np.clip(0.52 + 0.24 * slate + 0.10 * grain - 0.36 * frame1 - 0.32 * frame2 + 0.22 * snout, 0.0, 1.0)
        rough_base = 0.28
    else:
        # Raw / top / gilded volcanic slate
        strata = normalize01(fbm((size, size), period=14, octaves=4, seed=seed + 29))
        crack = 1.0 - smoothstep(0.0, 0.075, np.abs(domain_warp_fbm((size, size), period=8, octaves=4, warp_amp=0.4, seed=seed + 37) - 0.5))
        h = np.clip(0.48 * slate + 0.32 * strata + 0.20 * grain - 0.32 * crack, 0.0, 1.0)
        rough_base = 0.48
        if kind == "gilded":
            vein = smoothstep(0.62, 0.84, normalize01(domain_warp_fbm((size, size), period=7, octaves=4, warp_amp=0.48, seed=seed + 91)))
            nugget = smoothstep(0.76, 0.88, normalize01(fbm((size, size), period=18, octaves=3, seed=seed + 97)))
            gold_mask = np.clip(vein * 0.85 + nugget, 0.0, 1.0)
            h = np.clip(h + 0.22 * gold_mask, 0.0, 1.0)

    # Rich luminous charcoal-amethyst volcanic slate (never crushed black!)
    r = np.clip(46 + 62 * h, 28, 128)
    g = np.clip(44 + 58 * h, 26, 122)
    b = np.clip(54 + 70 * h, 34, 142)
    if np.any(gold_mask > 0.01):
        gm = gold_mask
        r = r * (1.0 - gm) + (235 + 20 * grain) * gm
        g = g * (1.0 - gm) + (182 + 32 * grain) * gm
        b = b * (1.0 - gm) + (44 + 26 * grain) * gm

    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.7), strength=5.6, periodic=True)
    metal = np.clip(0.10 + 0.88 * gold_mask, 0.0, 0.98).astype(np.float32)
    rough = np.clip((rough_base + 0.24 * (1.0 - h)) * (1.0 - gold_mask) + 0.14 * gold_mask, 0.12, 0.86).astype(np.float32)
    emiss = (gold_mask * 0.14).astype(np.float32)
    mers = pack_mer(metal, emiss, rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_nether_brick(size: int, kind: str, seed: int):
    """Kiln-fired crimson-burgundy fortress bricks with crisp mortar, chamfered bevels & soot patina."""
    grain = normalize01(fbm((size, size), period=44, octaves=3, seed=seed + 13))
    clay = domain_warp_fbm((size, size), period=10, octaves=4, warp_amp=0.25, seed=seed + 7)
    if kind == "chiseled":
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
        dx, dy = np.abs(xx - 0.5), np.abs(yy - 0.5)
        f1 = smoothstep(0.035, 0.0, np.abs(np.maximum(dx, dy) - 0.43))
        f2 = smoothstep(0.030, 0.0, np.abs(np.maximum(dx, dy) - 0.24))
        diamond = smoothstep(0.030, 0.0, np.abs((dx + dy) - 0.20))
        h = np.clip(0.58 + 0.22 * clay + 0.12 * grain - 0.36 * f1 - 0.30 * f2 + 0.18 * diamond, 0.0, 1.0)
        mortar = np.clip(f1 * 0.7 + f2 * 0.5, 0.0, 1.0)
        bid = np.full((size, size), 0.5, dtype=np.float32)
    else:
        bevel, mortar, bid, _, _ = _make_brick_mask(size, rows=4, cols=2, mortar_px=size * 0.016, bevel_px=size * 0.022, seed=seed)
        h = np.clip(0.15 + 0.55 * bevel + 0.16 * clay + 0.10 * grain + 0.08 * (bid - 0.5) - 0.24 * mortar, 0.0, 1.0)
        if kind == "cracked":
            crack = 1.0 - smoothstep(0.0, 0.055, np.abs(domain_warp_fbm((size, size), period=8, octaves=4, warp_amp=0.45, seed=seed + 59) - 0.5))
            h = np.clip(h - 0.44 * crack, 0.0, 1.0)

    if kind == "red":
        r = np.clip(88 + 94 * h + 16 * (bid - 0.5) - 34 * mortar, 36, 198)
        g = np.clip(24 + 36 * h + 14 * mortar, 16, 86)
        b = np.clip(26 + 34 * h + 16 * mortar, 18, 84)
    else:
        r = np.clip(62 + 66 * h + 14 * (bid - 0.5) - 22 * mortar, 30, 146)
        g = np.clip(32 + 40 * h + 8 * mortar, 20, 92)
        b = np.clip(40 + 44 * h + 12 * mortar, 24, 104)

    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.7), strength=5.8, periodic=True)
    rough = np.clip(0.46 + 0.34 * (1.0 - h) + 0.18 * mortar, 0.30, 0.90).astype(np.float32)
    mers = pack_mer(np.full((size, size), 0.06, np.float32), np.zeros((size, size), np.float32), rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_nether_ore(size: int, ore_type: str, seed: int):
    """Faceted quartz crystals OR gleaming 24k gold nuggets erupting from sculpted volcanic netherrack!"""
    n_alb, _, _, n_h = _make_volcanic_netherrack(size, seed=seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    rng = np.random.default_rng(seed + 55)
    ore_mask = np.zeros((size, size), dtype=np.float32)
    ore_facet = np.zeros((size, size), dtype=np.float32)

    n_clusters = 9 if ore_type == "quartz" else 13
    for _ in range(n_clusters):
        cx, cy = float(rng.uniform(0.08, 0.92)), float(rng.uniform(0.08, 0.92))
        n_prisms = 4 if ore_type == "quartz" else 3
        for _p in range(n_prisms):
            px = (cx + float(rng.uniform(-0.055, 0.055))) % 1.0
            py = (cy + float(rng.uniform(-0.055, 0.055))) % 1.0
            ang = float(rng.uniform(0, math.pi))
            sx = float(rng.uniform(0.022, 0.046)) if ore_type == "quartz" else float(rng.uniform(0.018, 0.036))
            sy = sx * float(rng.uniform(1.3, 2.2)) if ore_type == "quartz" else sx * float(rng.uniform(0.85, 1.35))
            dx = np.remainder(xx - px + 0.5, 1.0) - 0.5
            dy = np.remainder(yy - py + 0.5, 1.0) - 0.5
            xr = (dx * math.cos(ang) + dy * math.sin(ang)) / sx
            yr = (-dx * math.sin(ang) + dy * math.cos(ang)) / sy
            if ore_type == "quartz":
                # Sharp diamond/hex crystal prism facet!
                dist = np.abs(xr) * 0.95 + np.abs(yr) * 0.75 + 0.25 * np.maximum(np.abs(xr), np.abs(yr))
                facet = np.clip(0.55 + 0.35 * np.sign(xr) * (1.0 - dist) + 0.25 * (1.0 - np.abs(yr)), 0.15, 1.0)
            else:
                dist = np.sqrt(xr * xr + yr * yr)
                facet = np.clip(1.0 - 0.55 * dist + 0.25 * (xr - yr), 0.2, 1.0)
            m = smoothstep(1.02, 0.74, dist)
            ore_facet = np.where(m > ore_mask, facet, ore_facet)
            ore_mask = np.maximum(ore_mask, m)

    # Dark cavity AO ring right around ore crystal sockets
    cavity = np.clip(_blur_f(ore_mask, size * 0.012) - ore_mask, 0.0, 1.0) * 1.8
    base_rgb = n_alb.astype(np.float32) * (1.0 - 0.42 * cavity[..., None])
    # Sculpted crystal bevel highlight along top-left faces for crisp 3D gem depth!
    gy_o, gx_o = np.gradient(_blur_f(ore_facet * ore_mask, 1.0))
    gem_light = np.clip(0.5 + (gx_o + gy_o) * 16.0, 0.15, 1.0)
    if ore_type == "quartz":
        oc = np.stack([
            np.clip(182 + 66 * ore_facet + 22 * (gem_light - 0.5), 155, 255),
            np.clip(174 + 68 * ore_facet + 22 * (gem_light - 0.5), 148, 252),
            np.clip(180 + 68 * ore_facet + 24 * (gem_light - 0.5), 156, 255),
        ], axis=-1)
        metal = np.zeros((size, size), dtype=np.float32)
        rough = np.clip(0.70 * (1.0 - ore_mask) + (0.09 + 0.08 * (1.0 - ore_facet)) * ore_mask, 0.07, 0.88).astype(np.float32)
        emiss = (ore_mask * 0.14).astype(np.float32)
    else:
        oc = np.stack([
            np.clip(184 + 71 * ore_facet + 28 * (gem_light - 0.5), 145, 255),
            np.clip(124 + 98 * ore_facet + 24 * (gem_light - 0.5), 96, 232),
            np.clip(22 + 54 * ore_facet + 18 * (gem_light - 0.5), 14, 112),
        ], axis=-1)
        metal = (ore_mask * 0.96).astype(np.float32)
        rough = np.clip(0.70 * (1.0 - ore_mask) + (0.10 + 0.10 * (1.0 - ore_facet)) * ore_mask, 0.08, 0.88).astype(np.float32)
        emiss = (ore_mask * 0.18).astype(np.float32)

    alb = np.clip(base_rgb * (1.0 - ore_mask[..., None]) + oc * ore_mask[..., None], 0, 255).astype(np.uint8)
    h_fin = np.clip(n_h * (1.0 - ore_mask) + (0.68 + 0.32 * ore_facet) * ore_mask - 0.18 * cavity, 0.0, 1.0)
    norm = height_to_normal(_blur_f(h_fin, 0.6), strength=6.4, periodic=True)
    mers = pack_mer(metal, emiss, rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_ancient_debris(size: int, is_top: bool, seed: int):
    """Forged Damascus netherite meteorite iron-bronze with concentric ammonite scroll top & layered plate side!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    grain = normalize01(fbm((size, size), period=36, octaves=4, seed=seed + 13))
    if is_top:
        u = (xx - 0.5) * 2.0
        v = (yy - 0.5) * 2.0
        r = np.sqrt(u * u + v * v + 1e-6)
        ang = np.arctan2(v, u)
        spiral = 0.5 + 0.5 * np.sin(r * 24.0 + ang * 2.0 + grain * 1.8)
        frame = smoothstep(0.95, 0.82, np.maximum(np.abs(u), np.abs(v)))
        h = np.clip(0.25 + 0.45 * spiral * frame + 0.20 * frame + 0.14 * grain, 0.0, 1.0)
    else:
        wob = (fbm((size, size), period=8, octaves=3, seed=seed) - 0.5) * 0.14
        layers = 0.5 + 0.5 * np.sin((yy + wob) * 14.0 * math.pi)
        rivets = smoothstep(0.84, 0.95, normalize01(fbm((size, size), period=20, octaves=3, seed=seed + 29)))
        h = np.clip(0.48 * layers + 0.34 * grain + 0.18 * rivets, 0.0, 1.0)

    r = np.clip(78 + 86 * h, 46, 178)
    g = np.clip(54 + 62 * h, 34, 132)
    b = np.clip(48 + 54 * h, 30, 118)
    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.7), strength=6.0, periodic=True)
    metal = np.clip(0.55 + 0.38 * h, 0.45, 0.94).astype(np.float32)
    rough = np.clip(0.20 + 0.34 * (1.0 - h), 0.16, 0.58).astype(np.float32)
    mers = pack_mer(metal, np.zeros((size, size), np.float32), rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_glowstone(size: int, seed: int):
    """Luminous faceted golden-amber crystal geode with thin bronze seams & radiant sunlit crystal prisms!"""
    vr = voronoi((size, size), cells=7, seed=seed, warp_amp=0.06)
    edge = np.clip(vr.edge, 0.0, 1.0)
    seam = smoothstep(0.055, 0.012, edge)
    prism = normalize01(fbm((size, size), period=14, octaves=4, seed=seed + 17))
    # Per-crystal subtle brightness variety from cell_id
    cid_var = 0.72 + 0.28 * ((vr.cell_id % 13).astype(np.float32) / 12.0)
    facet = np.clip(smoothstep(0.012, 0.18, edge) * (0.62 + 0.38 * prism) * cid_var, 0.0, 1.0)

    r = np.clip(112 + 143 * facet, 92, 255)
    g = np.clip(64 + 176 * (facet ** 0.85), 52, 246)
    b = np.clip(22 + 148 * (facet ** 1.45), 16, 198)
    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    h = np.clip(0.24 + 0.76 * facet - 0.26 * seam, 0.0, 1.0)
    norm = height_to_normal(_blur_f(h, 0.6), strength=5.4, periodic=True)
    emiss = np.clip((facet ** 0.7) * 0.96, 0.14, 0.98).astype(np.float32)
    rough = np.clip(0.14 + 0.44 * seam, 0.12, 0.68).astype(np.float32)
    mers = pack_mer(np.full((size, size), 0.14, np.float32), emiss, rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_shroomlight(size: int, seed: int):
    """Organic bioluminescent honey-orange fungal lantern with sculpted glowing golden pores & warm amber hollows!"""
    sw = domain_warp_fbm((size, size), period=6, octaves=5, warp_amp=0.30, seed=seed)
    vr = voronoi((size, size), cells=8, seed=seed + 9, warp_amp=0.08)
    bulb = smoothstep(0.62, 0.12, vr.f1)
    glow_core = np.clip(0.35 * sw + 0.65 * bulb, 0.0, 1.0)
    hot_spot = smoothstep(0.55, 0.92, glow_core)

    r = np.clip(154 + 101 * glow_core, 128, 255)
    g = np.clip(56 + 158 * glow_core + 34 * hot_spot, 44, 246)
    b = np.clip(16 + 78 * glow_core + 98 * hot_spot, 14, 192)
    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(glow_core, 0.8), strength=5.4, periodic=True)
    emiss = np.clip(0.36 + 0.62 * glow_core, 0.32, 0.98).astype(np.float32)
    rough = np.clip(0.24 + 0.30 * (1.0 - glow_core), 0.20, 0.62).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), np.float32), emiss, rough, np.full((size, size), 0.55, np.float32))
    return alb, mers, norm


def _make_magma(size: int, seed: int, n_frames: int = 3):
    """3-frame animated pulsing molten magma over dark charred basalt crust (matches flipbook_textures.json)!"""
    dw = domain_warp_fbm((size, size), period=5, octaves=5, warp_amp=0.42, seed=seed)
    vr = voronoi((size, size), cells=5, seed=seed + 7, warp_amp=0.14)
    grain = normalize01(fbm((size, size), period=32, octaves=4, seed=seed + 23))
    fiss = np.minimum(vr.edge, np.abs(dw - 0.5) * 1.35)
    lava_hot_base = smoothstep(0.085, 0.010, fiss)
    lava_warm = smoothstep(0.165, 0.035, fiss)
    crust = 1.0 - lava_warm

    h = np.clip(0.16 + 0.64 * crust + 0.20 * grain * crust, 0.0, 1.0)
    norm_f = height_to_normal(_blur_f(h, 0.7), strength=6.4, periodic=True)
    rough_f = np.clip(0.72 * crust + 0.14 * lava_warm, 0.12, 0.86).astype(np.float32)

    albs, merss, norms = [], [], []
    pulses = [0.86, 1.14, 0.96] if n_frames == 3 else [0.85 + 0.30 * (0.5 + 0.5 * math.sin(2 * math.pi * i / n_frames)) for i in range(n_frames)]
    for p in pulses:
        lava_hot = np.clip(lava_hot_base * p, 0.0, 1.0)
        lr = np.clip(212 + 43 * lava_hot, 0, 255)
        lg = np.clip(48 + 194 * (lava_hot ** 0.88), 0, 250)
        lb = np.clip(8 + 146 * (lava_hot ** 1.85), 0, 178)
        cr = np.clip(52 + 42 * grain + 38 * lava_warm * p, 36, 134)
        cg = np.clip(30 + 24 * grain + 16 * lava_warm * p, 20, 82)
        cb = np.clip(28 + 20 * grain, 18, 66)

        r = cr * crust + lr * lava_warm
        g = cg * crust + lg * lava_warm
        b = cb * crust + lb * lava_warm
        albs.append(np.stack([r, g, b], axis=-1).astype(np.uint8))
        emiss = np.clip(lava_warm * 0.56 * p + lava_hot * 0.44, 0.0, 0.99).astype(np.float32)
        merss.append(pack_mer(np.zeros((size, size), np.float32), emiss, rough_f, np.zeros((size, size), np.float32)))
        norms.append(norm_f)

    return np.concatenate(albs, axis=0), np.concatenate(merss, axis=0), np.concatenate(norms, axis=0)


def _make_obsidian(size: int, crying: bool, seed: int):
    """Authentic conchoidal-fractured glossy volcanic glass (+ crisp branching neon-violet/cyan weeping veins if crying!)."""
    w1 = domain_warp_fbm((size, size), period=6, octaves=5, warp_amp=0.42, seed=seed)
    ripples = 0.5 + 0.5 * np.sin(w1 * 20.0 + fbm((size, size), period=14, octaves=3, seed=seed + 11) * 4.2)
    shard = normalize01(fbm((size, size), period=18, octaves=4, seed=seed + 23))
    h = np.clip(0.50 * w1 + 0.32 * ripples + 0.18 * shard, 0.0, 1.0)

    r = np.clip(34 + 48 * h + 16 * ripples, 22, 108)
    g = np.clip(22 + 34 * h + 12 * shard, 16, 76)
    b = np.clip(54 + 78 * h + 24 * ripples, 38, 162)
    emiss = np.zeros((size, size), dtype=np.float32)

    if crying:
        # Clean ~20% branching glowing amethyst-cyan crystal fissures over 80% dark glossy obsidian!
        vr = voronoi((size, size), cells=4, seed=seed + 41, warp_amp=0.14)
        mask_gate = smoothstep(0.32, 0.72, normalize01(fbm((size, size), period=6, octaves=3, seed=seed + 53)))
        vein_core = smoothstep(0.052, 0.008, vr.edge) * mask_gate
        vein_halo = smoothstep(0.115, 0.020, vr.edge) * mask_gate
        r = np.clip(r + 165 * vein_halo + 90 * vein_core, 0, 255)
        g = np.clip(g + 56 * vein_halo + 158 * vein_core, 0, 255)
        b = np.clip(b + 215 * vein_halo + 65 * vein_core, 0, 255)
        emiss = np.clip(vein_halo * 0.55 + vein_core * 0.45, 0.0, 0.99).astype(np.float32)
        h = np.clip(h - 0.35 * vein_core, 0.0, 1.0)

    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.6), strength=5.4, periodic=True)
    rough = np.clip(0.14 + 0.16 * (1.0 - ripples), 0.10, 0.36).astype(np.float32)
    mers = pack_mer(np.full((size, size), 0.18, np.float32), emiss, rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_wart_block(size: int, warped: bool, seed: int):
    """Lush sculpted organic mushroom-cap nodules with deep velvet folds & glowing spore tips!"""
    vr = voronoi((size, size), cells=8, seed=seed, warp_amp=0.10)
    nodule = smoothstep(0.68, 0.08, vr.f1)
    c1 = domain_warp_fbm((size, size), period=8, octaves=4, warp_amp=0.30, seed=seed + 11)
    spores = smoothstep(0.84, 0.96, normalize01(fbm((size, size), period=36, octaves=3, seed=seed + 31)))
    h = np.clip(0.58 * nodule + 0.32 * c1 + 0.10 * spores, 0.0, 1.0)
    ao = 0.58 + 0.42 * h
    if warped:
        r = np.clip((20 + 54 * h + 65 * spores) * ao, 12, 175)
        g = np.clip((106 + 128 * h + 50 * spores) * ao, 54, 248)
        b = np.clip((108 + 122 * h + 58 * spores) * ao, 58, 250)
    else:
        r = np.clip((118 + 130 * h + 35 * spores) * ao, 62, 248)
        g = np.clip((22 + 58 * h + 85 * spores) * ao, 14, 182)
        b = np.clip((34 + 52 * h + 55 * spores) * ao, 18, 148)
    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.8), strength=5.6, periodic=True)
    rough = np.clip(0.46 + 0.30 * (1.0 - h), 0.30, 0.80).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), np.float32), (spores * 0.35).astype(np.float32), rough, np.full((size, size), 0.35, np.float32))
    return alb, mers, norm


def _make_nether_wood(size: int, warped: bool, kind: str, seed: int):
    """Alien fluted bioluminescent fungal stems & rich cathedral-grain Nether planks!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    grain = normalize01(fbm((size, size), period=24, octaves=4, seed=seed + 13))
    emiss = np.zeros((size, size), dtype=np.float32)

    if kind == "planks":
        bevel, mortar, bid, _, _ = _make_brick_mask(size, rows=4, cols=1, mortar_px=size * 0.012, bevel_px=size * 0.018, offset_half=False, seed=seed)
        fib = 0.5 + 0.5 * np.sin((yy * 18.0 + grain * 2.2) * math.pi)
        h = np.clip(0.22 + 0.48 * bevel + 0.20 * fib + 0.10 * grain + 0.06 * (bid - 0.5) - 0.22 * mortar, 0.0, 1.0)
        rough_base = 0.42
    elif kind == "top":
        r_d = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 2.0
        rings = 0.5 + 0.5 * np.sin(r_d * 28.0 + grain * 2.4)
        h = np.clip(0.45 + 0.38 * rings + 0.17 * grain, 0.0, 1.0)
        rough_base = 0.48
    else:
        # Stem side (raw with glowing bioluminescent vertical veins, or smooth stripped)
        wob = (fbm((size, size), period=6, octaves=3, seed=seed) - 0.5) * 0.18
        flutes = 0.5 + 0.5 * np.sin((xx + wob) * 16.0 * math.pi)
        h = np.clip(0.55 * flutes + 0.30 * grain + 0.15 * np.sin(yy * 8.0 * math.pi), 0.0, 1.0)
        rough_base = 0.54 if kind == "stem" else 0.38
        if kind == "stem":
            emiss = smoothstep(0.74, 0.94, flutes * (0.6 + 0.4 * grain)).astype(np.float32) * 0.62

    if kind == "stem":
        norm_f = height_to_normal(_blur_f(h, 0.7), strength=5.0, periodic=True)
        rough_f = np.clip(rough_base + 0.24 * (1.0 - h), 0.24, 0.82).astype(np.float32)
        albs, merss, norms = [], [], []
        for fi in range(5):
            phase = 2.0 * math.pi * fi / 5.0
            wave = 0.65 + 0.35 * np.sin(yy * 2.0 * math.pi + phase)
            em_f = np.clip(emiss * (0.75 + 0.50 * wave), 0.0, 0.92).astype(np.float32)
            if warped:
                r = np.clip(28 + 48 * h + 68 * em_f, 20, 172)
                g = np.clip(82 + 96 * h + 104 * em_f, 56, 250)
                b = np.clip(88 + 94 * h + 106 * em_f, 62, 252)
            else:
                r = np.clip(92 + 96 * h + 102 * em_f, 64, 252)
                g = np.clip(32 + 52 * h + 84 * em_f, 22, 192)
                b = np.clip(48 + 56 * h + 42 * em_f, 32, 156)
            albs.append(np.stack([r, g, b], axis=-1).astype(np.uint8))
            merss.append(pack_mer(np.zeros((size, size), np.float32), em_f, rough_f, np.zeros((size, size), np.float32)))
            norms.append(norm_f)
        return np.concatenate(albs, axis=0), np.concatenate(merss, axis=0), np.concatenate(norms, axis=0)

    if warped:
        r = np.clip(28 + 48 * h + 62 * emiss, 20, 165)
        g = np.clip(82 + 96 * h + 95 * emiss, 56, 248)
        b = np.clip(88 + 94 * h + 98 * emiss, 62, 250)
    else:
        r = np.clip(92 + 96 * h + 92 * emiss, 64, 250)
        g = np.clip(32 + 52 * h + 76 * emiss, 22, 182)
        b = np.clip(48 + 56 * h + 38 * emiss, 32, 148)

    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.7), strength=5.0, periodic=True)
    rough = np.clip(rough_base + 0.24 * (1.0 - h), 0.24, 0.82).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), np.float32), emiss, rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_end_stone(size: int, seed: int):
    """Sculpted ivory-champagne lunar moonstone with chiseled stratified craters, mineral ridges & directional AO!"""
    strata = domain_warp_fbm((size, size), period=5, octaves=5, warp_amp=0.35, seed=seed)
    vr = voronoi((size, size), cells=6, seed=seed + 29, warp_amp=0.10)
    craters = smoothstep(0.42, 0.06, vr.f1) * smoothstep(0.35, 0.75, normalize01(fbm((size, size), period=6, octaves=3, seed=seed + 37)))
    crater_rim = smoothstep(0.54, 0.34, vr.f1) * smoothstep(0.18, 0.38, vr.f1)
    pores = normalize01(fbm((size, size), period=24, octaves=4, seed=seed + 13))
    micro = normalize01(fbm((size, size), period=56, octaves=3, seed=seed + 41))

    h = np.clip(0.46 * strata + 0.26 * pores + 0.18 * micro + 0.22 * crater_rim - 0.36 * craters, 0.0, 1.0)
    gy, gx = np.gradient(_blur_f(h, 1.0))
    relief = np.clip(0.5 + (gx + gy) * 16.0, 0.18, 0.92)
    ao = np.clip(0.76 + 0.24 * h - 0.20 * craters, 0.52, 1.0)

    r = np.clip((180 + 68 * h + 24 * (relief - 0.5)) * ao, 134, 250)
    g = np.clip((176 + 68 * h + 22 * (relief - 0.5)) * ao, 130, 248)
    b = np.clip((142 + 60 * h + 18 * (relief - 0.5) + 22 * craters) * ao, 118, 224)
    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.75), strength=6.0, periodic=True)
    rough = np.clip(0.52 + 0.28 * (1.0 - h) - 0.14 * micro, 0.32, 0.84).astype(np.float32)
    mers = pack_mer(np.full((size, size), 0.05, np.float32), np.zeros((size, size), np.float32), rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_end_bricks(size: int, seed: int):
    """Precision-carved celestial End City ashlar masonry in pearl-champagne moonstone with soft amethyst mortar."""
    bevel, mortar, bid, _, _ = _make_brick_mask(size, rows=4, cols=2, mortar_px=size * 0.015, bevel_px=size * 0.024, seed=seed)
    stone = domain_warp_fbm((size, size), period=10, octaves=4, warp_amp=0.25, seed=seed + 19)
    grain = normalize01(fbm((size, size), period=48, octaves=3, seed=seed + 31))
    h = np.clip(0.18 + 0.56 * bevel + 0.16 * stone + 0.10 * grain + 0.06 * (bid - 0.5) - 0.24 * mortar, 0.0, 1.0)

    r = np.clip(178 + 64 * h - 42 * mortar, 126, 248)
    g = np.clip(174 + 64 * h - 44 * mortar, 122, 246)
    b = np.clip(142 + 60 * h - 14 * mortar, 116, 218)
    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.65), strength=5.4, periodic=True)
    rough = np.clip(0.32 + 0.32 * (1.0 - h) + 0.24 * mortar, 0.20, 0.82).astype(np.float32)
    mers = pack_mer(np.full((size, size), 0.08, np.float32), np.zeros((size, size), np.float32), rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_purpur(size: int, kind: str, seed: int):
    """Exquisite royal amethyst-lilac carved temple tiles & classical fluted marble columns!"""
    marble = domain_warp_fbm((size, size), period=6, octaves=5, warp_amp=0.45, seed=seed)
    vein = 1.0 - smoothstep(0.0, 0.09, np.abs(marble - 0.5))
    grain = normalize01(fbm((size, size), period=40, octaves=3, seed=seed + 17))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)

    if kind == "pillar":
        # Classical carved Greek-style fluted temple column with crisp top/bottom cornice trim!
        flutes = 0.5 + 0.5 * np.cos(xx * 8.0 * 2.0 * math.pi)
        cornice = smoothstep(0.10, 0.04, np.minimum(yy, 1.0 - yy))
        groove = smoothstep(0.02, 0.0, np.abs(np.minimum(yy, 1.0 - yy) - 0.11))
        h = np.clip(0.30 + 0.44 * flutes * (1.0 - cornice) + 0.52 * cornice - 0.26 * groove + 0.12 * marble, 0.0, 1.0)
        mortar = groove * 0.75
    elif kind == "pillar_top":
        dx, dy = np.abs(xx - 0.5), np.abs(yy - 0.5)
        r_d = np.sqrt(dx * dx + dy * dy) * 2.0
        border = smoothstep(0.92, 0.82, np.maximum(dx, dy) * 2.0)
        ring = smoothstep(0.04, 0.0, np.abs(r_d - 0.58))
        h = np.clip(0.34 + 0.42 * border - 0.28 * ring + 0.16 * marble, 0.0, 1.0)
        mortar = ring * 0.7
    else:
        # 2x2 sculpted beveled royal marble tiles with double inlaid border!
        bevel, mortar, bid, lx, ly = _make_brick_mask(size, rows=2, cols=2, mortar_px=size * 0.014, bevel_px=size * 0.032, offset_half=False, seed=seed)
        inlay = smoothstep(0.025, 0.0, np.abs(np.minimum(np.minimum(lx, 1.0 - lx), np.minimum(ly, 1.0 - ly)) - 0.14))
        h = np.clip(0.22 + 0.52 * bevel - 0.16 * inlay + 0.14 * marble + 0.08 * grain - 0.24 * mortar, 0.0, 1.0)

    # Luminous amethyst-lavender marble with pearl-white mineral veining!
    r = np.clip(142 + 68 * h + 28 * vein - 34 * mortar, 92, 238)
    g = np.clip(98 + 64 * h + 32 * vein - 28 * mortar, 64, 210)
    b = np.clip(154 + 74 * h + 26 * vein - 30 * mortar, 108, 248)
    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.65), strength=5.4, periodic=True)
    rough = np.clip(0.22 + 0.26 * (1.0 - h) + 0.24 * mortar, 0.16, 0.72).astype(np.float32)
    mers = pack_mer(np.full((size, size), 0.10, np.float32), (vein * 0.08).astype(np.float32), rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


def _make_chorus(size: int, kind: str, seed: int):
    """Sculpted faceted royal-violet alien chorus bark + radiant glowing geometric Star-Lotus Chorus Flower!"""
    edge = np.clip(voronoi((size, size), cells=10, seed=seed).edge, 0.0, 1.0)
    scales = smoothstep(0.02, 0.22, edge)
    grain = normalize01(fbm((size, size), period=28, octaves=3, seed=seed + 19))
    h_bark = np.clip(0.22 + 0.62 * scales + 0.16 * grain, 0.0, 1.0)

    r = np.clip(74 + 68 * h_bark, 46, 162)
    g = np.clip(44 + 48 * h_bark, 28, 114)
    b = np.clip(96 + 84 * h_bark, 64, 198)
    emiss = np.zeros((size, size), dtype=np.float32)
    h = h_bark

    if kind in ("flower", "flower_dead"):
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
        u, v = (xx - 0.5) * 2.0, (yy - 0.5) * 2.0
        rad = np.sqrt(u * u + v * v + 1e-6)
        ang = np.arctan2(v, u)
        # Crisp 8-petal double-tiered crystalline lotus blossom with sculpted petal ribs & bezel recess!
        p_outer = 0.64 + 0.16 * np.abs(np.cos(ang * 4.0))
        p_inner = 0.42 + 0.12 * np.abs(np.cos(ang * 4.0 + math.pi * 0.5))
        m_out = smoothstep(0.025, -0.020, rad - p_outer)
        m_in = smoothstep(0.022, -0.018, rad - p_inner)
        petal_rim = smoothstep(0.045, 0.0, np.abs(rad - p_outer)) * 0.65 + smoothstep(0.035, 0.0, np.abs(rad - p_inner)) * 0.55
        core = smoothstep(0.22, 0.03, rad)
        veins = np.power(np.abs(np.cos(ang * 8.0)), 6.0) * smoothstep(0.10, 0.58, rad)
        ridge = 0.5 + 0.5 * np.cos(ang * 8.0)

        if kind == "flower":
            # Luminous crystalline lilac -> pearl-ivory petals -> glowing solar-gold & rose-magenta heart!
            fr = 178 + 52 * m_in + 36 * core + 24 * veins - 32 * petal_rim
            fg = 132 + 64 * m_in + 78 * core + 22 * veins - 28 * petal_rim
            fb = 224 + 28 * m_out - 48 * core + 18 * veins - 20 * petal_rim
            r = r * (1.0 - m_out) + np.clip(fr, 40, 255) * m_out
            g = g * (1.0 - m_out) + np.clip(fg, 30, 255) * m_out
            b = b * (1.0 - m_out) + np.clip(fb, 60, 255) * m_out
            emiss = np.clip(m_out * 0.42 + m_in * 0.30 + core * 0.28 + veins * 0.15, 0.0, 0.98).astype(np.float32)
            h = np.clip(h_bark * (1.0 - m_out) + (0.58 + 0.20 * m_in + 0.18 * core + 0.10 * veins - 0.14 * petal_rim) * m_out, 0.0, 1.0)
        else:
            # Closed weathered amethyst-slate crystal seed bud!
            dr = 94 + 42 * m_in + 20 * ridge - 24 * petal_rim
            dg = 72 + 36 * m_in + 16 * ridge - 20 * petal_rim
            db = 126 + 48 * m_in + 22 * ridge - 24 * petal_rim
            r = r * (1.0 - m_out) + np.clip(dr, 32, 255) * m_out
            g = g * (1.0 - m_out) + np.clip(dg, 24, 255) * m_out
            b = b * (1.0 - m_out) + np.clip(db, 42, 255) * m_out
            h = np.clip(h_bark * (1.0 - m_out) + (0.56 + 0.28 * m_in + 0.10 * ridge - 0.12 * petal_rim) * m_out, 0.0, 1.0)

    alb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    norm = height_to_normal(_blur_f(h, 0.65), strength=5.8, periodic=True)
    rough = np.clip(0.42 * (1.0 - emiss) + 0.16 * emiss, 0.14, 0.68).astype(np.float32)
    mers = pack_mer(np.full((size, size), 0.08, np.float32), emiss, rough, np.zeros((size, size), np.float32))
    return alb, mers, norm


# ---------------------------------------------------------------------------
# 3. BRIGHT VIBRANT NETHER & THE END LIGHTING / ATMOSPHERICS / COLOR GRADING
# ---------------------------------------------------------------------------

def _make_bright_nether_lighting(ident: str, sun_rgb: list, amb_hex: str, amb_lux: float, sun_lux: float = 104.0, sky_i: float = 0.86) -> dict:
    return {
        "format_version": "1.21.80",
        "minecraft:lighting_settings": {
            "description": {"identifier": ident},
            "directional_lights": {
                "orbital": {
                    "sun": {
                        "illuminance": {"0.0": sun_lux, "1.0": sun_lux},
                        "color": {"0.0": sun_rgb, "1.0": sun_rgb},
                    },
                    "moon": {
                        "illuminance": {"0.0": sun_lux, "1.0": sun_lux},
                        "color": {"0.0": sun_rgb, "1.0": sun_rgb},
                    },
                    "orbital_offset_degrees": 36.0,
                },
                "flash": {"illuminance": 6.0, "color": [255, 148, 68]},
            },
            "emissive": {"desaturation": 0.0},
            "ambient": {"color": amb_hex, "illuminance": amb_lux},
            "sky": {"intensity": sky_i},
        },
    }


def _make_bright_color_grading(ident: str, mid_gain: list, shad_gain: list, sat: list, temp_k: float) -> dict:
    return {
        "format_version": "1.21.90",
        "minecraft:color_grading_settings": {
            "description": {"identifier": ident},
            "color_grading": {
                "midtones": {
                    "contrast": [1.04, 1.04, 1.04],
                    "gain": mid_gain,
                    "gamma": [2.2, 2.2, 2.2],
                    "offset": [0.0, 0.0, 0.0],
                    "saturation": sat,
                },
                "highlights": {
                    "enabled": True,
                    "highlightsMin": 1.15,
                    "contrast": [1.02, 1.02, 1.02],
                    "gain": [1.02, 1.01, 1.02],
                    "gamma": [2.2, 2.2, 2.2],
                    "offset": [0.0, 0.0, 0.0],
                    "saturation": [1.06, 1.05, 1.06],
                },
                "shadows": {
                    "enabled": True,
                    "shadowsMax": 0.34,
                    "contrast": [1.02, 1.02, 1.02],
                    "gain": shad_gain,
                    "gamma": [2.2, 2.2, 2.2],
                    "offset": [0.0, 0.0, 0.0],
                    "saturation": [1.08, 1.08, 1.10],
                },
                "temperature": {"enabled": True, "temperature": temp_k, "type": "color_temperature"},
            },
            "tone_mapping": {"operator": "aces"},
        },
    }


def _make_bright_nether_fog(ident: str, fog_hex: str, start_b: float, end_b: float, vol_d: float, scat: list, hg_g: float) -> dict:
    return {
        "format_version": "1.21.90",
        "minecraft:fog_settings": {
            "description": {"identifier": ident},
            "distance": {
                "air": {"fog_start": start_b, "fog_end": end_b, "fog_color": fog_hex, "render_distance_type": "fixed"},
                "weather": {"fog_start": start_b, "fog_end": end_b, "fog_color": fog_hex, "render_distance_type": "fixed"},
                "water": {"fog_start": 0.0, "fog_end": 55.0, "fog_color": "#4A3A6E", "render_distance_type": "fixed"},
                "lava": {"fog_start": 0.0, "fog_end": 0.85, "fog_color": "#D43800", "render_distance_type": "fixed"},
                "lava_resistance": {"fog_start": 2.0, "fog_end": 6.0, "fog_color": "#D43800", "render_distance_type": "fixed"},
            },
            "volumetric": {
                "density": {
                    "air": {"max_density": vol_d, "uniform": True},
                    "water": {"max_density": 0.04, "uniform": True},
                },
                "media_coefficients": {
                    "air": {"scattering": scat, "absorption": [0.0, 0.0, 0.0]},
                    "water": {"scattering": [0.02, 0.04, 0.06], "absorption": [0.01, 0.01, 0.01]},
                },
                "henyey_greenstein_g": {
                    "air": {"henyey_greenstein_g": hg_g},
                    "water": {"henyey_greenstein_g": 0.80},
                },
            },
        },
    }


def _make_bright_nether_atmos(ident: str, zenith: list, horizon: list) -> dict:
    return {
        "format_version": "1.21.40",
        "minecraft:atmosphere_settings": {
            "description": {"identifier": ident},
            "horizon_blend_stops": {
                "min": {"0.0": 0.0, "1.0": 0.0},
                "start": {"0.0": 0.55, "1.0": 0.55},
                "mie_start": {"0.0": 0.50, "1.0": 0.50},
                "max": {"0.0": 0.25, "1.0": 0.25},
            },
            "rayleigh_strength": {"0.0": 4.2, "1.0": 4.2},
            "sun_mie_strength": {"0.0": 0.35, "1.0": 0.35},
            "moon_mie_strength": {"0.0": 0.12, "1.0": 0.12},
            "sun_glare_shape": {"0.0": 0.03, "1.0": 0.03},
            "sky_zenith_color": {"0.0": zenith, "1.0": zenith},
            "sky_horizon_color": {"0.0": horizon, "1.0": horizon},
        },
    }


# ---------------------------------------------------------------------------
# 4. MASTER v3.8 INSTALLER (RUNS RIGHT BEFORE biomes_client.json & subpacks!)
# ---------------------------------------------------------------------------

def install_nether_end_overhaul_v38(
    stage_root: Path,
    skip_stems: Optional[set] = None,
    skip_end_sky: bool = False,
) -> Dict[str, int]:
    """
    Installs complete v3.8 Nether & The End overhaul into stage_root:
      - Bright Colorful Gargantua Black Hole sky (end_sky.png 1024x1024 + end_flash.png 512x512 + portal)
      - 52 sculpted 1024x/512x 3D PBR Nether & The End block texture sets
      - Bright, luminous, colorful Nether (5 biomes) & The End lighting, atmospherics, fogs & color grading!
    """
    blk = stage_root / "textures/blocks"
    hf = blk / "huge_fungus"
    env = stage_root / "textures/environment"
    blk.mkdir(parents=True, exist_ok=True)
    hf.mkdir(parents=True, exist_ok=True)
    env.mkdir(parents=True, exist_ok=True)

    # A. Bright Colorful Black Hole The End Sky + Hero Flash + Aurora Portal (skipped when v4.1 overrides)
    if not skip_end_sky:
        end_sky = generate_black_hole_end_sky_1024(1024)
        end_flash = generate_black_hole_end_flash_512(512)
        end_portal = generate_aurora_end_portal_colors(16)
        end_sky.save(env / "end_sky.png", format="PNG", compress_level=6)
        end_flash.save(env / "end_flash.png", format="PNG", compress_level=6)
        end_portal.save(env / "end_portal_colors.png", format="PNG", compress_level=6)

    # B. Sculpted 3D PBR Overhaul of ALL Core Nether & The End Block Textures!
    # (folder, stem, builder_callable, has_sss)
    block_jobs = [
        # Core Nether terrain & stones (1024x1024 hero!)
        (blk, "netherrack",                       lambda: _make_volcanic_netherrack(1024, 7001)[:3], False),
        (blk, "crimson_nylium_top",               lambda: _make_nylium(1024, False, False, 7002),    False),
        (blk, "crimson_nylium_side",              lambda: _make_nylium(1024, False, True,  7002),    False),
        (blk, "warped_nylium_top",                lambda: _make_nylium(1024, True,  False, 7003),    False),
        (blk, "warped_nylium_side",               lambda: _make_nylium(1024, True,  True,  7003),    False),
        (blk, "soul_sand",                        lambda: _make_soul_block(1024, True,  7004),       False),
        (blk, "soul_soil",                        lambda: _make_soul_block(1024, False, 7005),       False),
        (blk, "basalt_side",                      lambda: _make_basalt(1024, "side",          7006), False),
        (blk, "basalt_top",                       lambda: _make_basalt(512,  "top",           7006), False),
        (blk, "polished_basalt_side",             lambda: _make_basalt(512,  "polished_side", 7007), False),
        (blk, "polished_basalt_top",              lambda: _make_basalt(512,  "polished_top",  7007), False),
        (blk, "smooth_basalt",                    lambda: _make_basalt(512,  "smooth",        7008), False),
        (blk, "blackstone",                       lambda: _make_blackstone(1024, "raw",            7009), False),
        (blk, "blackstone_top",                   lambda: _make_blackstone(512,  "raw",            7010), False),
        (blk, "polished_blackstone",              lambda: _make_blackstone(512,  "polished",       7011), False),
        (blk, "polished_blackstone_bricks",       lambda: _make_blackstone(1024, "bricks",         7012), False),
        (blk, "cracked_polished_blackstone_bricks",lambda: _make_blackstone(512, "cracked_bricks", 7013), False),
        (blk, "chiseled_polished_blackstone",     lambda: _make_blackstone(512,  "chiseled",       7014), False),
        (blk, "gilded_blackstone",                lambda: _make_blackstone(1024, "gilded",         7015), False),
        (blk, "nether_brick",                     lambda: _make_nether_brick(1024, "normal",       7016), False),
        (blk, "red_nether_brick",                 lambda: _make_nether_brick(512,  "red",          7017), False),
        (blk, "cracked_nether_bricks",            lambda: _make_nether_brick(512,  "cracked",      7018), False),
        (blk, "chiseled_nether_bricks",           lambda: _make_nether_brick(512,  "chiseled",     7019), False),
        (blk, "quartz_ore",                       lambda: _make_nether_ore(1024, "quartz",         7020), False),
        (blk, "nether_gold_ore",                  lambda: _make_nether_ore(1024, "gold",           7021), False),
        (blk, "ancient_debris_side",              lambda: _make_ancient_debris(1024, False,        7022), False),
        (blk, "ancient_debris_top",               lambda: _make_ancient_debris(512,  True,         7022), False),
        (blk, "glowstone",                        lambda: _make_glowstone(1024,                    7023), False),
        (blk, "shroomlight",                      lambda: _make_shroomlight(1024,                  7024), True),
        (blk, "magma",                            lambda: _make_magma(256,                         7025), False),
        (blk, "obsidian",                         lambda: _make_obsidian(1024, False,              7026), False),
        (blk, "crying_obsidian",                  lambda: _make_obsidian(1024, True,               7027), False),
        (blk, "nether_wart_block",                lambda: _make_wart_block(512, False,             7028), True),
        (blk, "warped_wart_block",                lambda: _make_wart_block(512, True,              7029), True),
        # Crimson & Warped Huge Fungus Stems (5-frame animated 256x1280) & Planks
        (hf,  "crimson_log_side",                 lambda: _make_nether_wood(256, False, "stem",    7030), False),
        (hf,  "crimson_log_top",                  lambda: _make_nether_wood(512, False, "top",     7030), False),
        (hf,  "stripped_crimson_stem_side",       lambda: _make_nether_wood(512, False, "stripped",7031), False),
        (hf,  "stripped_crimson_stem_top",        lambda: _make_nether_wood(512, False, "top",     7031), False),
        (hf,  "crimson_planks",                   lambda: _make_nether_wood(512, False, "planks",  7032), False),
        (hf,  "warped_stem_side",                 lambda: _make_nether_wood(256, True,  "stem",    7033), False),
        (hf,  "warped_stem_top",                  lambda: _make_nether_wood(512, True,  "top",     7033), False),
        (hf,  "stripped_warped_stem_side",        lambda: _make_nether_wood(512, True,  "stripped",7034), False),
        (hf,  "stripped_warped_stem_top",         lambda: _make_nether_wood(512, True,  "top",     7034), False),
        (hf,  "warped_planks",                    lambda: _make_nether_wood(512, True,  "planks",  7035), False),
        # Core The End Stones, Architecture & Chorus Flora (1024x1024 hero!)
        (blk, "end_stone",                        lambda: _make_end_stone(1024,                    7036), False),
        (blk, "end_bricks",                       lambda: _make_end_bricks(1024,                   7037), False),
        (blk, "purpur_block",                     lambda: _make_purpur(1024, "block",              7038), False),
        (blk, "purpur_pillar",                    lambda: _make_purpur(1024, "pillar",             7039), False),
        (blk, "purpur_pillar_top",                lambda: _make_purpur(512,  "pillar_top",         7039), False),
        (blk, "chorus_plant",                     lambda: _make_chorus(512,  "plant",              7040), False),
        (blk, "chorus_flower",                    lambda: _make_chorus(512,  "flower",             7041), False),
        (blk, "chorus_flower_dead",               lambda: _make_chorus(512,  "flower_dead",        7042), False),
    ]
    if skip_stems:
        block_jobs = [j for j in block_jobs if j[1] not in skip_stems]

    def _run_blk(job):
        folder, stem, fn, has_sss = job
        alb, mers, norm = fn()
        # Clean up legacy {stem}_mer.png so no unused orphan files remain when switching to {stem}_mers.png
        (folder / f"{stem}_mer.png").unlink(missing_ok=True)
        _save_png(alb, folder / f"{stem}.png")
        _save_png(mers if has_sss else mers[..., :3], folder / f"{stem}_mers.png")
        _save_png(norm, folder / f"{stem}_normal.png")
        _write_ts(folder, stem, has_sss=has_sss)
        return 1

    with ThreadPoolExecutor(max_workers=8) as ex:
        n_blocks = sum(ex.map(_run_blk, block_jobs))

    # C. BRIGHT, VIBRANT NETHER (5 BIOMES) & THE END LIGHTING!
    _write_json(stage_root / "lighting/nether_lighting.json",
                _make_bright_nether_lighting("vibrant_ultra:nether_lighting", [255, 204, 174], "#FFD4BE", 0.82, 108.0, 0.86))
    _write_json(stage_root / "lighting/nether_crimson_lighting.json",
                _make_bright_nether_lighting("vibrant_ultra:nether_crimson_lighting", [255, 186, 198], "#FFC8D2", 0.84, 110.0, 0.88))
    _write_json(stage_root / "lighting/nether_warped_lighting.json",
                _make_bright_nether_lighting("vibrant_ultra:nether_warped_lighting", [188, 244, 255], "#C6F4FF", 0.84, 110.0, 0.88))
    _write_json(stage_root / "lighting/nether_soulsand_lighting.json",
                _make_bright_nether_lighting("vibrant_ultra:nether_soulsand_lighting", [192, 240, 248], "#C8F2F8", 0.78, 104.0, 0.84))
    _write_json(stage_root / "lighting/nether_basalt_lighting.json",
                _make_bright_nether_lighting("vibrant_ultra:nether_basalt_lighting", [224, 218, 242], "#DED8F0", 0.80, 104.0, 0.84))

    end_lighting = {
        "format_version": "1.21.80",
        "minecraft:lighting_settings": {
            "description": {"identifier": "vibrant_ultra:end_lighting"},
            "directional_lights": {
                "orbital": {
                    "sun": {
                        "illuminance": {"0.0": 128.0, "1.0": 128.0},
                        "color": {"0.0": [238, 226, 255], "1.0": [238, 226, 255]},
                    },
                    "moon": {
                        "illuminance": {"0.0": 128.0, "1.0": 128.0},
                        "color": {"0.0": [238, 226, 255], "1.0": [238, 226, 255]},
                    },
                    "orbital_offset_degrees": 36.0,
                },
                "flash": {
                    "illuminance": 48.0,
                    "color": [232, 168, 255],
                },
            },
            "emissive": {"desaturation": 0.0},
            "ambient": {"color": "#E2D8FF", "illuminance": 0.48},
            "sky": {"intensity": 0.92},
        },
    }
    _write_json(stage_root / "lighting/end_lighting.json", end_lighting)

    # D. BRIGHT COLORFUL NETHER & THE END ATMOSPHERICS + LUMINOUS FOGS + COLOR GRADING!
    _write_json(stage_root / "atmospherics/nether_wastes_atmospherics.json",
                _make_bright_nether_atmos("vibrant_ultra:nether_wastes_atmospherics", [112, 36, 26], [186, 72, 42]))
    _write_json(stage_root / "atmospherics/nether_crimson_atmospherics.json",
                _make_bright_nether_atmos("vibrant_ultra:nether_crimson_atmospherics", [132, 26, 48], [204, 58, 86]))
    _write_json(stage_root / "atmospherics/nether_warped_atmospherics.json",
                _make_bright_nether_atmos("vibrant_ultra:nether_warped_atmospherics", [26, 86, 118], [58, 162, 186]))
    _write_json(stage_root / "atmospherics/nether_soulsand_atmospherics.json",
                _make_bright_nether_atmos("vibrant_ultra:nether_soulsand_atmospherics", [34, 96, 108], [76, 164, 178]))
    _write_json(stage_root / "atmospherics/nether_basalt_atmospherics.json",
                _make_bright_nether_atmos("vibrant_ultra:nether_basalt_atmospherics", [92, 84, 112], [148, 138, 172]))

    end_atmos = {
        "format_version": "1.21.40",
        "minecraft:atmosphere_settings": {
            "description": {"identifier": "vibrant_ultra:end_atmospherics"},
            "horizon_blend_stops": {
                "min": {"0.0": 0.0, "1.0": 0.0},
                "start": {"0.0": 0.72, "1.0": 0.72},
                "mie_start": {"0.0": 0.55, "1.0": 0.55},
                "max": {"0.0": 0.25, "1.0": 0.25},
            },
            "rayleigh_strength": {"0.0": 5.2, "1.0": 5.2},
            "sun_mie_strength": {"0.0": 0.42, "1.0": 0.42},
            "moon_mie_strength": {"0.0": 0.26, "1.0": 0.26},
            "sun_glare_shape": {"0.0": 0.04, "1.0": 0.04},
            "sky_zenith_color": {"0.0": [58, 44, 124], "1.0": [58, 44, 124]},
            "sky_horizon_color": {"0.0": [116, 72, 184], "1.0": [116, 72, 184]},
        },
    }
    _write_json(stage_root / "atmospherics/end_atmospherics.json", end_atmos)

    # Bright luminous Nether fogs (zero black smog!) + luminous cosmic violet-cyan End fog!
    _write_json(stage_root / "fogs/nether_wastes_fog_settings.json",
                _make_bright_nether_fog("vibrant_ultra:fog_nether_wastes", "#842C1E", 24.0, 128.0, 0.078, [0.68, 0.26, 0.14], 0.72))
    _write_json(stage_root / "fogs/nether_crimson_fog_settings.json",
                _make_bright_nether_fog("vibrant_ultra:fog_nether_crimson", "#982238", 20.0, 118.0, 0.084, [0.76, 0.22, 0.34], 0.74))
    _write_json(stage_root / "fogs/nether_warped_fog_settings.json",
                _make_bright_nether_fog("vibrant_ultra:fog_nether_warped", "#2A7288", 22.0, 124.0, 0.080, [0.24, 0.68, 0.78], 0.76))
    _write_json(stage_root / "fogs/nether_soulsand_fog_settings.json",
                _make_bright_nether_fog("vibrant_ultra:fog_nether_soulsand", "#327A88", 22.0, 124.0, 0.082, [0.26, 0.70, 0.76], 0.76))
    _write_json(stage_root / "fogs/nether_basalt_fog_settings.json",
                _make_bright_nether_fog("vibrant_ultra:fog_nether_basalt", "#786E92", 20.0, 116.0, 0.088, [0.54, 0.48, 0.66], 0.70))

    end_fog = {
        "format_version": "1.21.90",
        "minecraft:fog_settings": {
            "description": {"identifier": "vibrant_ultra:fog_the_end"},
            "distance": {
                "air": {"fog_start": 0.86, "fog_end": 1.0, "fog_color": "#38246C", "render_distance_type": "render"},
                "weather": {"fog_start": 0.86, "fog_end": 1.0, "fog_color": "#38246C", "render_distance_type": "render"},
                "water": {"fog_start": 0.0, "fog_end": 115.0, "fog_color": "#4E68D8", "render_distance_type": "fixed"},
                "lava": {"fog_start": 0.0, "fog_end": 0.85, "fog_color": "#D43800", "render_distance_type": "fixed"},
                "lava_resistance": {"fog_start": 2.0, "fog_end": 6.0, "fog_color": "#D43800", "render_distance_type": "fixed"},
            },
            "volumetric": {
                "density": {
                    "air": {"max_density": 0.072, "uniform": True},
                    "water": {"max_density": 0.020, "uniform": True},
                },
                "media_coefficients": {
                    "air": {"scattering": [0.46, 0.34, 0.80], "absorption": [0.0, 0.0, 0.0]},
                    "water": {"scattering": [0.014, 0.044, 0.068], "absorption": [0.004, 0.002, 0.001]},
                },
                "henyey_greenstein_g": {
                    "air": {"henyey_greenstein_g": 0.80},
                    "water": {"henyey_greenstein_g": 0.84},
                },
            },
        },
    }
    _write_json(stage_root / "fogs/the_end_fog_settings.json", end_fog)

    # Bright, vibrant color grading (LIFTS dark shadows cleanly instead of crushing them!)
    _write_json(stage_root / "color_grading/nether_color_grading.json",
                _make_bright_color_grading("vibrant_ultra:nether_color_grading", [1.12, 1.06, 1.02], [1.10, 1.06, 1.04], [1.18, 1.14, 1.10], 5450.0))
    _write_json(stage_root / "color_grading/nether_warped_color_grading.json",
                _make_bright_color_grading("vibrant_ultra:nether_warped_color_grading", [1.02, 1.12, 1.16], [1.04, 1.12, 1.14], [1.12, 1.22, 1.22], 7000.0))
    _write_json(stage_root / "color_grading/end_color_grading.json",
                _make_bright_color_grading("vibrant_ultra:end_color_grading", [1.08, 1.06, 1.16], [1.08, 1.06, 1.18], [1.18, 1.14, 1.24], 6800.0))

    return {"nether_end_blocks_overhauled": n_blocks, "end_black_hole_textures": 3}
