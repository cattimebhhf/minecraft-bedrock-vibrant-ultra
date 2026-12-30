"""
dimensions_v41_overhaul.py — Vibrant Ultra v4.1 Master Nether & The End Overhaul:

Delivers EVERY v4.1 visual upgrade requested for the Nether and The End (100% native
Minecraft Bedrock Android 1.21.120+ / 26.x Vibrant Visuals — zero fake GLSL shaders):

  1. NETHER BURNING VOLCANIC SMOKE FOG & ATMOSPHERE (All 5 Biomes + Vanilla Overrides):
     - Brings Nether volcanic smoke closer (fog_start=6..9, fog_end=62..78 fixed) with
       physically balanced burning ember-orange scattering + volcanic charcoal absorption
       (0.030..0.044) so caves & lava oceans feel enveloped in live burning volcanic smoke
       while staying bright & clearly navigable (ambient=0.72..0.78)!
     - Overrides BOTH vibrant_ultra:fog_nether_* AND Mojang's vanilla minecraft:fog_hell,
       crimson_forest, warped_forest, soulsand_valley, basalt_deltas!

  2. PHOTOREALISTIC 16-FRAME ANIMATED MOLTEN VOLCANIC LAVA (256x4096 Full 3D PBR):
     - Replaces legacy flat pale-yellow/brown-square lava with real blackbody thermal
       emission (850K dark charred volcanic basaltic crust plates cracking over 1200K–2200K
       crimson -> incandescent orange -> molten gold -> white-hot magma fissures!).
     - True seamless periodic 16-frame bubbling convection (lava_still) and ropy flowing
       molten magma currents (lava_flow), with deep 3D crust-vs-fissure normals (strength=7.8)
       and dual-material MERS (matte charred slag R=205/E=8 vs glossy white-hot liquid R=14/E=255)!

  3. DEEP 3D SCULPTED PHOTOREALISTIC NETHER & THE END BLOCK TEXTURES (1024x & 512x):
     - Nether: netherrack, nether_brick, red_nether_brick, cracked_nether_bricks,
       chiseled_nether_bricks, blackstone, polished_blackstone_bricks, gilded_blackstone,
       glowstone, shroomlight, magma (3-frame), soul_sand, basalt_side, quartz_ore,
       nether_gold_ore, obsidian, crying_obsidian — deep chiseled 3D normals (strength=9.5..11.5),
       baked cavity AO, mineral micro-grain & physical PBR specular/emissive contrast!
     - The End: deeply cratered 3D lunar end_stone (1024), monumental chiseled end_bricks (1024),
       carved gilded temple purpur_block & fluted purpur_pillar (1024) + purpur_pillar_top (512),
       iridescent 3D dragon-scale dragon_egg (512), and UV-faithful luminous porcelain-gold end_rod (256)!

  4. ONE SINGLE GIANT BRIGHT IterationT / INTERSTELLAR BLACK HOLE IN THE END SKY:
     - textures/environment/end_flash.png (1024x1024 RGBA): ONE MASSIVE blazing golden-amber
       IterationT / Gargantua Black Hole filling 88% of the celestial canvas — jet-black
       event horizon shadow, incandescent white-gold photon ring, gravitationally lensed
       upper & lower Einstein arches, tilted swirling relativistic accretion disk with
       Doppler beaming, front equatorial plasma bridge & delicate golden IMAX anamorphic flare,
       fading cleanly to RGB=0, A=0 at the outer rim!
     - textures/environment/end_sky.png (1024x1024 RGB, 100% SEAMLESS, ZERO repeated black holes!):
       Deep, sparkling IterationT cosmic starfield & luminous golden-violet-sapphire Milky Way
       nebula clouds so the tiled End sky dome looks like authentic outer space with zero duplicates!
     - Upgraded end_lighting.json (flash.illuminance=68.0 golden-white [255, 224, 178],
       sun/moon=128.0, ambient=0.46, sky=0.92), cosmic end_atmospherics.json & clear End fog!

  5. STUNNING 3D SCULPTED END PORTAL FRAME, EYE OF ENDER & INFINITE PARALLAX COSMIC PORTAL:
     - 100% Mojang UV-faithful 512x512 3D PBR endframe_top, endframe_side (3/16 transparent top),
       and endframe_eye (exact [4..12, 0..12]/16 UV mask with 3D domed emerald-gold cat-slit jewel!).
     - Matching 512x512 3D PBR held items textures/items/ender_eye.png & textures/items/ender_pearl.png!
     - Mesmerizing infinite 16-layer parallax galaxy portal: textures/entity/end_portal.png (512x512
       crisp cosmic starfield & nebula veins on pitch black), textures/environment/end_portal_colors.png
       (4x4 16-layer IterationT spectrum), and textures/blocks/end_portal.png (512x512 PBR)!
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter

from generator.core.noise import domain_warp_fbm, fbm, normalize01, smoothstep, voronoi
from generator.core.pbr import height_to_normal, pack_mer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_png(arr: np.ndarray, dst: Path, compress_level: int = 5) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if arr.ndim == 2 else ("RGBA" if arr.shape[2] == 4 else "RGB")
    Image.fromarray(arr, mode=mode).save(dst, format="PNG", compress_level=compress_level)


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


def _u8_rgb(arr_f: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr_f * 255.0), 0, 255).astype(np.uint8)


def _blur_f(arr: np.ndarray, radius: float) -> np.ndarray:
    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return (
        np.asarray(Image.fromarray(u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)
        / 255.0
    )


def _cavity_ao(height: np.ndarray, radius: float = 6.0, strength: float = 0.55) -> np.ndarray:
    """Physically grounded multi-scale cavity ambient occlusion from a heightmap."""
    blur_s = _blur_f(height, radius * 0.45)
    blur_l = _blur_f(height, radius * 1.45)
    cav = np.clip((blur_s - height) * 1.6 + (blur_l - height) * 1.2, 0.0, 1.0)
    return np.clip(1.0 - cav * strength, 0.28, 1.0)


def _blackbody_lava_rgb(temp: np.ndarray) -> np.ndarray:
    """
    Physically calibrated volcanic lava blackbody emission ramp from 850K charred
    pahoehoe basalt crust (temp=0.0) to 2200K incandescent white-hot magma (temp=1.0).
    """
    t = np.clip(temp, 0.0, 1.0)
    # 7-stop volcanic blackbody knots
    stops = np.array([0.00, 0.18, 0.34, 0.52, 0.70, 0.86, 1.00], dtype=np.float32)
    cols = np.array(
        [
            [0.08, 0.05, 0.055],  # 850K charred volcanic basalt crust
            [0.20, 0.08, 0.065],  # 1000K dark cooling slag
            [0.54, 0.07, 0.025],  # 1250K smoldering deep crimson
            [0.92, 0.24, 0.020],  # 1500K blazing fiery red-orange
            [1.00, 0.54, 0.060],  # 1750K bright molten magma orange
            [1.00, 0.84, 0.240],  # 1980K incandescent solar gold
            [1.00, 0.98, 0.840],  # 2200K white-hot erupting fissure core
        ],
        dtype=np.float32,
    )
    out = np.empty((*t.shape, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, stops, cols[:, c])
    return out


def _make_sculpted_brick_field(
    size: int,
    rows: int,
    cols: int,
    mortar_frac: float = 0.055,
    bevel_frac: float = 0.11,
    offset_half: bool = True,
    seed: int = 100,
):
    """Deeply chiseled seamless masonry height, deep recessed mortar mask, bevel & per-brick hash."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    row_h = size / float(rows)
    col_w = size / float(cols)
    r_idx = np.floor(yy / row_h).astype(np.int32)
    x_shift = (r_idx % 2) * (col_w * 0.5) if offset_half else 0.0
    xx_s = (xx + x_shift) % size
    c_idx = np.floor(xx_s / col_w).astype(np.int32)

    ly = (yy % row_h) / row_h
    lx = (xx_s % col_w) / col_w
    dy = np.minimum(ly, 1.0 - ly)
    dx = np.minimum(lx, 1.0 - lx)
    # Normalize horizontal edge to square pixel units so vertical & horizontal joints match width!
    dx_eq = dx * (col_w / row_h)
    d_edge = np.minimum(dx_eq, dy)

    # Organic hand-chiseled stone chipping along brick edges
    chip_w = (fbm((size, size), period=16, octaves=4, seed=seed) - 0.5) * (mortar_frac * 0.85)
    chip_f = (fbm((size, size), period=48, octaves=3, seed=seed + 17) - 0.5) * (mortar_frac * 0.45)
    d_w = d_edge + chip_w + chip_f

    mortar = smoothstep(mortar_frac * 1.15, mortar_frac * 0.42, d_w)
    bevel = smoothstep(mortar_frac * 0.50, mortar_frac + bevel_frac, d_w)
    # Slight domed crown on each stone block face for unmistakable 3D relief!
    crown = np.sin(np.clip(lx, 0.0, 1.0) * math.pi) * np.sin(np.clip(ly, 0.0, 1.0) * math.pi)

    rng = np.random.default_rng(seed + 421)
    b_tone = rng.uniform(0.0, 1.0, (rows + 2, cols + 2)).astype(np.float32)
    b_tilt_x = rng.uniform(-1.0, 1.0, (rows + 2, cols + 2)).astype(np.float32)
    b_tilt_y = rng.uniform(-1.0, 1.0, (rows + 2, cols + 2)).astype(np.float32)
    bid = b_tone[r_idx % rows, c_idx % cols]
    tilt = (
        b_tilt_x[r_idx % rows, c_idx % cols] * (lx - 0.5)
        + b_tilt_y[r_idx % rows, c_idx % cols] * (ly - 0.5)
    ) * 0.08
    return bevel, mortar, bid, crown, tilt


# ---------------------------------------------------------------------------
# 1. PHOTOREALISTIC 16-FRAME ANIMATED MOLTEN VOLCANIC LAVA (256x4096 Full 3D PBR)
# ---------------------------------------------------------------------------

def generate_photorealistic_lava_strip_v41(
    frame_w: int = 256,
    n_frames: int = 16,
    flowing: bool = False,
    seed: int = 4101,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates a seamless 16-frame animated photorealistic molten volcanic lava strip
    (256x4096 RGB albedo + 256x4096 RGB MERS + 256x4096 RGB DirectX -Y 3D normal map!).
    - lava_still: Slowly churning pahoehoe volcanic crust slabs splitting apart over
      bubbling white-hot magma rivers with subtle thermal pulsing.
    - lava_flow: Seamless downward-advected ropy molten lava river with incandescent
      braided fissures and stretched cooling basaltic ribbons!
    """
    total_h = frame_w * n_frames
    albedo = np.empty((total_h, frame_w, 3), dtype=np.uint8)
    mers = np.empty((total_h, frame_w, 3), dtype=np.uint8)
    normal = np.empty((total_h, frame_w, 3), dtype=np.uint8)

    # Precompute periodic spatial fields (100% seamless in X and Y!)
    if not flowing:
        # 2 orthogonal phase-blended pairs for smooth cyclic convective boiling!
        p_a = domain_warp_fbm((frame_w, frame_w), period=4, octaves=5, warp_amp=0.22, seed=seed)
        p_b = domain_warp_fbm((frame_w, frame_w), period=4, octaves=5, warp_amp=0.22, seed=seed + 19)
        c_a = normalize01(fbm((frame_w, frame_w), period=8, octaves=5, seed=seed + 37))
        c_b = normalize01(fbm((frame_w, frame_w), period=8, octaves=5, seed=seed + 53))
        vr_a = voronoi((frame_w, frame_w), cells=5, jitter=0.88, warp_amp=0.14, warp_period=4, seed=seed + 71)
        vr_b = voronoi((frame_w, frame_w), cells=5, jitter=0.88, warp_amp=0.14, warp_period=4, seed=seed + 89)
        fine = normalize01(fbm((frame_w, frame_w), period=24, octaves=4, seed=seed + 107))
        micro = normalize01(fbm((frame_w, frame_w), period=48, octaves=3, seed=seed + 131))
    else:
        # Anisotropic ropy flowing magma fields (stretched along Y flow direction!)
        base_f1 = domain_warp_fbm((frame_w, frame_w), period=(6, 3), octaves=5, warp_amp=0.18, seed=seed + 201)
        base_f2 = domain_warp_fbm((frame_w, frame_w), period=(10, 4), octaves=4, warp_amp=0.16, seed=seed + 223)
        rope = normalize01(fbm((frame_w, frame_w), period=(14, 5), octaves=4, seed=seed + 241))
        eddy = normalize01(fbm((frame_w, frame_w), period=(8, 8), octaves=4, seed=seed + 263))
        vr_f = voronoi((frame_w, frame_w), cells=(6, 3), jitter=0.85, warp_amp=0.12, warp_period=(6, 3), seed=seed + 281)
        fine = normalize01(fbm((frame_w, frame_w), period=(28, 14), octaves=3, seed=seed + 307))
        micro = normalize01(fbm((frame_w, frame_w), period=(48, 24), octaves=3, seed=seed + 331))

    two_pi = 2.0 * math.pi
    for f in range(n_frames):
        theta = two_pi * (f / float(n_frames))
        ct = math.cos(theta)
        st = math.sin(theta)
        w1 = 0.5 + 0.5 * ct
        w2 = 0.5 + 0.5 * st

        if not flowing:
            # Smooth periodic cyclic drift + convective crust pulsing
            sy1 = int(round(math.sin(theta) * frame_w * 0.04))
            sx1 = int(round(math.cos(theta) * frame_w * 0.04))
            p_cur = normalize01(
                np.roll(p_a, (sy1, sx1), axis=(0, 1)) * w1
                + np.roll(p_b, (-sx1, sy1), axis=(0, 1)) * (1.0 - w1)
            )
            c_cur = normalize01(
                np.roll(c_a, (-sy1, sx1), axis=(0, 1)) * w2
                + np.roll(c_b, (sy1, -sx1), axis=(0, 1)) * (1.0 - w2)
            )
            edge_mix = (
                np.roll(vr_a.edge, (sy1, sx1), axis=(0, 1)) * (0.55 + 0.45 * ct) * 0.5
                + np.roll(vr_b.edge, (-sy1, -sx1), axis=(0, 1)) * (0.55 - 0.45 * ct) * 0.5
                + 0.30 * vr_a.edge
            )
            edge_mix = normalize01(edge_mix)

            # Deep volcanic magma fissure rivers splitting dark basaltic pahoehoe crust plates!
            fissure_main = smoothstep(0.32, 0.02, edge_mix + (p_cur - 0.5) * 0.16)
            magma_pool = smoothstep(0.46, 0.84, p_cur * 0.65 + c_cur * 0.35)
            # Boiling convection hotspots
            bubble_pulse = smoothstep(0.70, 0.96, p_cur * 0.55 + c_cur * 0.45 + 0.06 * math.sin(theta * 2.0))

            # Temperature field [0 = dark solid crust, 1 = erupting white-hot liquid fissure]
            temp = np.clip(
                0.12
                + 0.56 * magma_pool
                + 0.58 * fissure_main
                + 0.30 * bubble_pulse
                + (fine - 0.5) * 0.10,
                0.0,
                1.0,
            )
            # Crust thickness (high on cooled slag plates, deep valley inside liquid fissures!)
            crust_mask = smoothstep(0.56, 0.18, temp)
            wrinkle = np.sin((p_cur * 18.0 + c_cur * 6.0) * math.pi) * 0.5 + 0.5
            height = np.clip(
                0.16 * (1.0 - crust_mask)
                + crust_mask * (0.52 + 0.24 * fine + 0.14 * wrinkle + 0.10 * micro)
                + 0.08 * bubble_pulse * (1.0 - crust_mask),
                0.0,
                1.0,
            )
        else:
            # Exact seamless periodic downward flow advection: 1 full tile per 16 frames!
            shift_y = int(round((f / float(n_frames)) * frame_w))
            shift_y2 = (shift_y * 2) % frame_w
            sway_x = int(round(math.sin(theta) * frame_w * 0.025))

            f1 = np.roll(base_f1, (shift_y, sway_x), axis=(0, 1))
            f2 = np.roll(base_f2, (shift_y2, -sway_x), axis=(0, 1))
            rp = np.roll(rope, (shift_y, 0), axis=(0, 1))
            ed = np.roll(eddy, (shift_y, sway_x), axis=(0, 1))
            ve = np.roll(vr_f.edge, (shift_y, 0), axis=(0, 1))
            fn = np.roll(fine, (shift_y2, 0), axis=(0, 1))
            mc = np.roll(micro, (shift_y, 0), axis=(0, 1))

            # Flowing molten stream veins + ropy cooling basalt ribbons riding the surface
            river_veins = smoothstep(0.30, 0.02, ve + (f1 - 0.5) * 0.16)
            braid = smoothstep(0.42, 0.84, f1 * 0.50 + f2 * 0.30 + rp * 0.20)
            hot_surge = smoothstep(0.70, 0.96, f1 * 0.50 + ed * 0.50)

            temp = np.clip(
                0.08
                + 0.48 * braid
                + 0.52 * river_veins
                + 0.26 * hot_surge
                + (fn - 0.5) * 0.08,
                0.0,
                1.0,
            )
            crust_mask = smoothstep(0.58, 0.20, temp)
            ropy_ridge = np.sin((rp * 14.0 + f2 * 8.0) * math.pi) * 0.5 + 0.5
            height = np.clip(
                0.16 * (1.0 - crust_mask)
                + crust_mask * (0.52 + 0.24 * ropy_ridge + 0.14 * fn + 0.10 * mc)
                + 0.07 * hot_surge * (1.0 - crust_mask),
                0.0,
                1.0,
            )

        # Blackbody color + subtle charred slag specular highlight on cooled crust ridges
        rgb = _blackbody_lava_rgb(temp)
        ao = _cavity_ao(height, radius=4.0, strength=0.35)
        # Apply subtle AO only to solid crust (molten lava self-illuminates!)
        rgb *= (1.0 - crust_mask[..., None]) + crust_mask[..., None] * ao[..., None]
        # Subtle bluish-charcoal mineral glint on cool basalt crust crests
        rgb += (crust_mask * np.clip((height - 0.65) * 2.2, 0.0, 1.0))[..., None] * np.array(
            [0.05, 0.04, 0.05], dtype=np.float32
        )

        norm_f = height_to_normal(height, strength=7.8, periodic=True)

        # Dual-material volcanic PBR MERS:
        #   - Solid charred crust (temp < 0.28): matte volcanic slag R=185..224, subtle warm E=4..24
        #   - Incandescent molten magma (temp > 0.35): glossy liquid R=14..42, blazing HDR E=150..255!
        emissive = (np.clip((temp - 0.14) / 0.78, 0.0, 1.0) ** 1.08) * 255.0
        emissive = np.where(temp < 0.18, np.clip(temp * 60.0, 4.0, 18.0), np.clip(emissive, 20.0, 255.0))
        roughness = np.clip(218.0 * crust_mask + (1.0 - crust_mask) * (36.0 - 22.0 * temp), 14.0, 228.0)
        metalness = np.zeros_like(roughness)
        mers_f = pack_mer(metalness / 255.0, emissive / 255.0, roughness / 255.0)

        y0, y1 = f * frame_w, (f + 1) * frame_w
        albedo[y0:y1] = _u8_rgb(rgb)
        mers[y0:y1] = mers_f
        normal[y0:y1] = norm_f

    if flowing:
        alpha_full = np.full((total_h, frame_w, 1), 255, dtype=np.uint8)
        albedo = np.concatenate([albedo, alpha_full], axis=-1)

    return albedo, mers, normal


# ---------------------------------------------------------------------------
# 2. ONE SINGLE GIANT BRIGHT IterationT / INTERSTELLAR BLACK HOLE END SKY!
# ---------------------------------------------------------------------------

def generate_iterationt_black_hole_flash_1024(size: int = 1024, seed: int = 4199) -> Image.Image:
    """
    1024x1024 RGBA ONE SINGLE GIANT BRIGHT IterationT / Interstellar Gargantua Black Hole
    for `textures/environment/end_flash.png`!
      - Massive iconic golden-white Gargantua Black Hole filling ~88% of the celestial canvas.
      - Jet-black circular event horizon shadow (RGB=0, A=255), incandescent white-gold
        Einstein photon ring, sweeping gravitationally lensed upper & lower arches, wide
        tilted Keplerian glowing amber-gold-orange-crimson accretion disk with relativistic
        Doppler beaming, front equatorial plasma bridge & delicate golden IMAX anamorphic flare!
      - Outer edge smoothly fades to EXACT RGB=(0,0,0), A=0 (zero square box in BOTH additive
        AND alpha blend modes!).
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1) - 0.5) * 2.0
    v = (yy / (size - 1) - 0.5) * 2.0
    r_raw = np.sqrt(u * u + v * v + 1e-6)

    # Classic IterationT / Interstellar diagonal cinematic tilt (-16 deg)
    rad = math.radians(-16.0)
    ca, sa = math.cos(rad), math.sin(rad)
    xr = u * ca - v * sa
    yr = u * sa + v * ca
    r = np.sqrt(xr * xr + yr * yr + 1e-6)
    ang = np.arctan2(yr, xr)

    # Rich multi-scale swirling Keplerian plasma turbulence
    swirl_l = normalize01(domain_warp_fbm((size, size), period=6, octaves=5, warp_amp=0.28, seed=seed))
    swirl_m = normalize01(fbm((size, size), period=14, octaves=5, seed=seed + 17))
    swirl_f = normalize01(fbm((size, size), period=32, octaves=4, seed=seed + 37))

    # GIANT Event Horizon radius (fills the sky impressively!)
    eh_r = 0.215
    shadow = smoothstep(eh_r * 1.035, eh_r * 0.945, r)

    # 1. Blazing Razor-Sharp Einstein Photon Ring hugging the black hole shadow!
    photon_ring = np.exp(-((r - eh_r * 1.045) / (eh_r * 0.055)) ** 2) * (1.25 + 0.30 * np.cos(ang + 0.4))
    photon_halo = np.exp(-((r - eh_r * 1.15) / (eh_r * 0.20)) ** 2) * (0.78 + 0.22 * swirl_m)

    # 2. Iconic Gravitationally-Lensed Upper & Lower Einstein Arches (back of disk bent over/under!)
    # Upper arch slightly brighter & thicker than lower arch (authentic Gargantua optical asymmetry!)
    arch_scale_y = np.where(yr < 0.0, 0.94, 1.06)
    lens_r = np.sqrt((xr * 0.92) ** 2 + (yr * arch_scale_y) ** 2 + 1e-6)
    arch_vert = smoothstep(0.02, 0.42, np.abs(yr) / (r + 1e-4))
    arch_outer = np.exp(-((lens_r - eh_r * 1.46) / (eh_r * 0.44)) ** 2) * (0.42 + 0.58 * arch_vert)
    arch_inner = np.exp(-((lens_r - eh_r * 1.18) / (eh_r * 0.16)) ** 2) * (0.60 + 0.40 * arch_vert)
    # Fine concentric swirling plasma rings inside the lensed Einstein halo!
    ring_waves = 0.72 + 0.28 * np.sin((lens_r / eh_r) * 14.0 + swirl_l * 5.2 + swirl_f * 2.2)
    lensed_arch = (arch_outer * 1.05 + arch_inner * 0.92) * ring_waves * smoothstep(eh_r * 0.97, eh_r * 1.12, r)

    # 3. Wide Tilted Relativistic Keplerian Accretion Disk (razor-sleek IterationT silhouette!)
    disk_r = np.sqrt((xr * 0.35) ** 2 + (yr * 3.85) ** 2 + 1e-6)
    disk_env = smoothstep(eh_r * 0.72, eh_r * 1.12, disk_r) * np.exp(-((np.abs(disk_r - eh_r * 1.26) / (eh_r * 1.38)) ** 1.48))
    # Razor-fine concentric Keplerian sheared plasma filaments!
    spiral_ph = (disk_r / eh_r) * 14.0 - ang * 2.0 + swirl_l * 4.2 + swirl_m * 2.2 + swirl_f * 1.4
    filaments = 0.58 + 0.42 * (0.5 + 0.5 * np.sin(spiral_ph)) * (0.58 + 0.42 * swirl_f)
    # Authentic Relativistic Doppler Beaming: approaching left side (xr < 0) blazes white-gold-blue,
    # receding right side (xr > 0) shifts deeper fiery amber-orange!
    doppler_x = np.clip(-xr / (r + 0.12), -1.0, 1.0)
    doppler_boost = 0.86 + 0.48 * doppler_x
    disk_power = disk_env * filaments * doppler_boost * 1.82

    # 4. Crisp Equatorial Front Plasma Bridge crossing IN FRONT of the black hole shadow!
    eq_y = (yr - eh_r * 0.03) / (eh_r * 0.125)
    eq_x = np.abs(xr) / (eh_r * 3.55)
    eq_core = np.exp(-(eq_y ** 2)) * np.exp(-(eq_x ** 2.1)) * (0.76 + 0.24 * swirl_m)
    eq_fil = 0.74 + 0.26 * np.sin(xr * 26.0 + swirl_l * 5.0 + swirl_f * 2.5)
    equator_bridge = eq_core * eq_fil * doppler_boost

    # 5. Delicate Golden IMAX Anamorphic Lens Flare + Soft Outer Cosmic Corona
    anamorphic = (
        np.exp(-((yr / (eh_r * 0.052)) ** 2))
        * np.exp(-((np.abs(xr) / 0.86) ** 1.5))
        * 0.62
    )
    corona = np.exp(-((r / (eh_r * 3.25)) ** 1.65)) * (0.68 + 0.32 * swirl_l)

    # Authentic IterationT / Gargantua Thermal-Relativistic Palette:
    #   blazing white-gold -> radiant solar gold -> fiery amber-orange -> crimson-rose -> subtle cosmic indigo edge!
    radial_t = np.clip((disk_r - eh_r * 0.88) / (eh_r * 2.10), 0.0, 1.0)
    c_white = np.array([1.00, 0.98, 0.90], dtype=np.float32)
    c_gold = np.array([1.00, 0.80, 0.36], dtype=np.float32)
    c_amber = np.array([1.00, 0.44, 0.12], dtype=np.float32)
    c_crimson = np.array([0.82, 0.20, 0.28], dtype=np.float32)
    c_violet = np.array([0.42, 0.34, 0.96], dtype=np.float32)

    t1 = smoothstep(0.00, 0.28, radial_t)[..., None]
    t2 = smoothstep(0.24, 0.58, radial_t)[..., None]
    t3 = smoothstep(0.54, 0.82, radial_t)[..., None]
    t4 = smoothstep(0.76, 0.98, radial_t)[..., None]
    disk_col = c_white * (1.0 - t1) + c_gold * t1
    disk_col = disk_col * (1.0 - t2) + c_amber * t2
    disk_col = disk_col * (1.0 - t3) + c_crimson * t3
    disk_col = disk_col * (1.0 - t4) + c_violet * t4
    # Doppler blue-white heat shift on approaching left side!
    blue_shift = np.clip(doppler_x, 0.0, 1.0)[..., None] * 0.28
    disk_col = disk_col * (1.0 - blue_shift) + np.array([0.92, 0.97, 1.00], dtype=np.float32) * blue_shift

    arch_t = np.clip((lens_r - eh_r * 1.02) / (eh_r * 0.95), 0.0, 1.0)[..., None]
    arch_col = c_white * (1.0 - smoothstep(0.0, 0.35, arch_t)) + c_gold * smoothstep(0.0, 0.35, arch_t)
    arch_col = arch_col * (1.0 - smoothstep(0.32, 0.85, arch_t)) + c_amber * smoothstep(0.32, 0.85, arch_t)

    # Composite with strict physical depth order:
    #   Back corona + lensed arches + back disk -> JET-BLACK EVENT HORIZON -> front bridge + blazing photon ring!
    disk_front = smoothstep(-0.03, 0.11, yr)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb += corona[..., None] * np.array([0.82, 0.44, 0.26], dtype=np.float32) * 0.48
    rgb += corona[..., None] * np.array([0.32, 0.24, 0.78], dtype=np.float32) * 0.24 * swirl_m[..., None]
    rgb += lensed_arch[..., None] * arch_col * 1.56
    rgb += (disk_power * (1.0 - disk_front))[..., None] * disk_col * 0.92

    # Crisp pure jet-black event horizon shadow (only crossed by the glowing front equatorial plasma bridge!)
    bridge_occ = np.clip(equator_bridge * 1.45, 0.0, 1.0)
    shadow_occl = shadow * (1.0 - 0.88 * bridge_occ)
    rgb *= (1.0 - shadow_occl[..., None])

    # Add front accretion disk, incandescent front bridge, razor photon ring & subtle IMAX flare!
    front_outer = disk_power * disk_front * (1.0 - shadow * 0.94)
    rgb += front_outer[..., None] * disk_col * 1.08
    rgb += equator_bridge[..., None] * (c_white * 0.64 + c_gold * 0.36) * 1.48
    rgb += photon_ring[..., None] * np.array([1.00, 0.98, 0.88], dtype=np.float32) * 1.92
    rgb += photon_halo[..., None] * np.array([1.00, 0.78, 0.38], dtype=np.float32) * 0.88
    rgb += anamorphic[..., None] * np.array([1.00, 0.86, 0.56], dtype=np.float32) * 0.95

    # Smooth circular outer vignette -> STRICT RGB=(0,0,0), A=0 on borders (zero square box!)
    edge_fade = smoothstep(0.96, 0.66, r_raw)
    rgb *= edge_fade[..., None]

    # Filmic highlight compression so incandescent white-gold core glows brightly without ugly clipping!
    rgb_tm = 1.0 - np.exp(-rgb * 1.18)
    rgb_u8 = _u8_rgb(rgb_tm)

    lum = np.max(rgb_tm, axis=-1)
    # Alpha = 1 inside jet-black event horizon AND luminous accretion disk, smoothly 0 at outer border!
    alpha_f = np.clip(np.maximum(shadow * 1.0, np.clip(lum * 1.85, 0.0, 1.0)) * edge_fade, 0.0, 1.0)
    alpha_u8 = np.clip(np.rint(alpha_f * 255.0), 0, 255).astype(np.uint8)
    # Force exact 0 on outermost 4px frame for guaranteed clean UV clamping
    rgb_u8[:4, :] = 0
    rgb_u8[-4:, :] = 0
    rgb_u8[:, :4] = 0
    rgb_u8[:, -4:] = 0
    alpha_u8[:4, :] = 0
    alpha_u8[-4:, :] = 0
    alpha_u8[:, :4] = 0
    alpha_u8[:, -4:] = 0

    return Image.fromarray(np.concatenate([rgb_u8, alpha_u8[..., None]], axis=-1), mode="RGBA")


def generate_iterationt_end_sky_seamless_1024(size: int = 1024, seed: int = 4188) -> Image.Image:
    """
    1024x1024 RGB ALWAYS-VISIBLE Giant Bright IterationT Gargantua Black Hole + Ringed Saturn Exoplanet
    for `textures/environment/end_sky.png` (v4.4)!
      - Root-cause fix for v4.3: Putting the Black Hole ONLY in `end_flash.png` made it invisible 95%
        of the time (only flashing ~2s every minute), and v4.3 `end_sky.png` mean ~25 crushed to black
        under Vibrant Visuals' End sky multiplier (Mojang vanilla `end_sky.png` has mean ~135!).
      - Now renders ONE MASSIVE, BLAZING-BRIGHT IterationT Gargantua Black Hole (tilted -16 deg,
        jet-black circular event horizon shadow, incandescent white-gold Einstein photon ring, sweeping
        lensed upper & lower Einstein arches, wide Doppler-beamed relativistic accretion disk & crisp
        equatorial front plasma bridge) + iconic IterationT ringed Saturn exoplanet + luminous Milky Way
        nebula & sparkling stars directly into `end_sky.png`!
      - Smoothly fades the outermost 48px border to an EXACT uniform seam-free deep-cosmic color
        `[26, 20, 56]` with ZERO stars within 24px of any edge — 100% eliminating white cube-edge seams!
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1) - 0.5) * 2.0
    v = (yy / (size - 1) - 0.5) * 2.0

    # 1. Luminous IterationT Deep-Space Milky Way Nebula Backdrop (calibrated bright for VV End multiplier!)
    neb_w = domain_warp_fbm((size, size), period=2, octaves=5, warp_amp=0.28, seed=seed)
    neb_c = normalize01(fbm((size, size), period=3, octaves=5, seed=seed + 13))
    neb_g = normalize01(fbm((size, size), period=4, octaves=4, seed=seed + 29))
    dust = normalize01(fbm((size, size), period=8, octaves=4, seed=seed + 47))

    # Diagonal Milky Way galactic band sweeping cleanly behind the Black Hole
    mw_dist = np.abs(u * 0.52 + v * 0.85 + 0.08 + (neb_w - 0.5) * 0.34)
    mw_band = np.exp(-((mw_dist / 0.44) ** 2))

    border_col = np.array([0.102, 0.078, 0.220], dtype=np.float32)  # exact [26, 20, 56] seam-free edge!
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb[..., 0] = border_col[0] + 0.14 * neb_w + 0.18 * mw_band * neb_g
    rgb[..., 1] = border_col[1] + 0.11 * neb_c + 0.15 * mw_band * neb_c
    rgb[..., 2] = border_col[2] + 0.24 * neb_w + 0.28 * mw_band * (0.6 + 0.4 * neb_c)

    # Rich luminous violet-sapphire-gold nebula clouds (stay vividly visible through VV End shader!)
    sapphire = smoothstep(0.36, 0.84, neb_c) * (0.55 + 0.45 * dust) * (0.50 + 0.50 * mw_band)
    orchid = smoothstep(0.38, 0.86, neb_w) * (0.55 + 0.45 * (1.0 - neb_c))
    stardust_gold = smoothstep(0.50, 0.88, neb_g) * mw_band
    rgb += sapphire[..., None] * np.array([0.18, 0.56, 0.98], dtype=np.float32) * 0.42
    rgb += orchid[..., None] * np.array([0.66, 0.26, 0.86], dtype=np.float32) * 0.36
    rgb += stardust_gold[..., None] * np.array([1.00, 0.78, 0.44], dtype=np.float32) * 0.32

    # 2. Crisp Sparkling Multi-Colored Starfield (strictly kept >= 28px away from edges -> ZERO cube seam dots!)
    rng = np.random.default_rng(seed + 91)
    star_palette = [
        (1.00, 0.99, 0.95),
        (0.72, 0.90, 1.00),
        (1.00, 0.88, 0.58),
        (1.00, 0.78, 0.94),
        (0.70, 1.00, 0.96),
    ]
    margin = max(28, int(size * 0.03))
    xs = rng.integers(margin, size - margin, 2600)
    ys = rng.integers(margin, size - margin, 2600)
    bs = rng.uniform(0.45, 1.55, 2600) ** 1.1
    for x, y, b in zip(xs, ys, bs):
        sc = star_palette[int(rng.integers(0, len(star_palette)))]
        rgb[y, x, 0] += b * sc[0]
        rgb[y, x, 1] += b * sc[1]
        rgb[y, x, 2] += b * sc[2]
    for _ in range(70):
        cx = int(rng.integers(margin + 14, size - margin - 14))
        cy = int(rng.integers(margin + 14, size - margin - 14))
        sc = np.array(star_palette[int(rng.integers(0, len(star_palette)))], dtype=np.float32)
        rad_s = int(rng.integers(5, 12))
        for d in range(-rad_s, rad_s + 1):
            w = math.exp(-abs(d) / (rad_s * 0.34))
            rgb[cy, cx + d] += sc * (1.15 * w)
            rgb[cy + d, cx] += sc * (1.15 * w)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                w = math.exp(-(dx * dx + dy * dy) / 2.2)
                rgb[cy + dy, cx + dx] += sc * (1.25 * w)

    # 3. Iconic IterationT Ringed Saturn Exoplanet nestled in upper-right cosmic glow!
    px_c, py_c = 0.56, -0.50
    pu = u - px_c
    pv = v - py_c
    p_tilt = math.radians(24.0)
    pc, ps = math.cos(p_tilt), math.sin(p_tilt)
    pxr = pu * pc - pv * ps
    pyr = pu * ps + pv * pc
    pr_body = np.sqrt(pu * pu + pv * pv)
    pr_rad = 0.082
    # Planet sphere lit from the Black Hole toward lower-left!
    in_planet = smoothstep(pr_rad + 0.004, pr_rad - 0.004, pr_body)
    pnx = np.clip(pu / pr_rad, -1.0, 1.0)
    pny = np.clip(pv / pr_rad, -1.0, 1.0)
    pnz = np.sqrt(np.maximum(0.0, 1.0 - pnx * pnx - pny * pny))
    p_lit = smoothstep(-0.18, 0.72, pnx * (-0.72) + pny * 0.52 + pnz * 0.45)
    bands = 0.85 + 0.15 * np.sin(pyr * 95.0 + neb_c * 3.0)
    p_col = (
        np.array([0.88, 0.74, 0.56], dtype=np.float32) * (0.14 + 0.92 * p_lit[..., None]) * bands[..., None]
        + np.array([0.45, 0.58, 0.96], dtype=np.float32) * ((1.0 - pnz) ** 2.4 * 0.65)[..., None]
    )
    # Tilted translucent icy-gold Saturn rings (back behind sphere, front crossing in front!)
    ring_r = np.sqrt((pxr * 0.46) ** 2 + (pyr * 2.15) ** 2)
    ring_env = smoothstep(0.062, 0.072, ring_r) * smoothstep(0.145, 0.128, ring_r)
    ring_gap = 1.0 - 0.65 * np.exp(-(((ring_r - 0.104) / 0.0045) ** 2))
    ring_alpha = ring_env * ring_gap * (0.68 + 0.24 * np.sin(ring_r * 260.0))
    ring_col = np.array([0.96, 0.86, 0.68], dtype=np.float32) * (0.55 + 0.45 * smoothstep(-0.18, 0.14, -pu))[..., None]
    ring_back = ring_alpha * (1.0 - smoothstep(-0.005, 0.015, pyr))
    ring_front = ring_alpha * smoothstep(-0.005, 0.015, pyr)
    rgb = rgb * (1.0 - ring_back[..., None] * 0.80) + ring_col * (ring_back[..., None] * 0.95)
    rgb = rgb * (1.0 - in_planet[..., None]) + p_col * in_planet[..., None]
    rgb = rgb * (1.0 - ring_front[..., None] * 0.82) + ring_col * (ring_front[..., None] * 1.05)

    # 4. MASSIVE, BLAZING-BRIGHT IterationT / GARGANTUA BLACK HOLE (ALWAYS VISIBLE IN THE END SKY!)
    bh_u = u + 0.02
    bh_v = v + 0.06  # centered cleanly above horizon on skybox face!
    rad = math.radians(-16.0)
    ca, sa = math.cos(rad), math.sin(rad)
    xr = bh_u * ca - bh_v * sa
    yr = bh_u * sa + bh_v * ca
    r = np.sqrt(xr * xr + yr * yr + 1e-6)
    ang = np.arctan2(yr, xr)

    swirl_l = normalize01(domain_warp_fbm((size, size), period=6, octaves=5, warp_amp=0.28, seed=seed + 201))
    swirl_m = normalize01(fbm((size, size), period=14, octaves=5, seed=seed + 217))
    swirl_f = normalize01(fbm((size, size), period=32, octaves=4, seed=seed + 237))

    # Commanding Event Horizon & blazing photon ring
    eh_r = 0.185
    shadow = smoothstep(eh_r * 1.035, eh_r * 0.945, r)

    photon_ring = np.exp(-((r - eh_r * 1.045) / (eh_r * 0.058)) ** 2) * (1.55 + 0.35 * np.cos(ang + 0.4))
    photon_halo = np.exp(-((r - eh_r * 1.16) / (eh_r * 0.22)) ** 2) * (0.95 + 0.24 * swirl_m)

    # Sweeping gravitationally lensed upper & lower Einstein arches!
    arch_scale_y = np.where(yr < 0.0, 0.94, 1.06)
    lens_r = np.sqrt((xr * 0.92) ** 2 + (yr * arch_scale_y) ** 2 + 1e-6)
    arch_vert = smoothstep(0.02, 0.40, np.abs(yr) / (r + 1e-4))
    arch_outer = np.exp(-((lens_r - eh_r * 1.48) / (eh_r * 0.46)) ** 2) * (0.45 + 0.55 * arch_vert)
    arch_inner = np.exp(-((lens_r - eh_r * 1.18) / (eh_r * 0.17)) ** 2) * (0.62 + 0.38 * arch_vert)
    ring_waves = 0.74 + 0.26 * np.sin((lens_r / eh_r) * 14.0 + swirl_l * 5.2 + swirl_f * 2.2)
    lensed_arch = (arch_outer * 1.25 + arch_inner * 1.10) * ring_waves * smoothstep(eh_r * 0.97, eh_r * 1.12, r)

    # Wide tilted Keplerian accretion disk with authentic Relativistic Doppler Beaming!
    disk_r = np.sqrt((xr * 0.36) ** 2 + (yr * 3.85) ** 2 + 1e-6)
    disk_env = smoothstep(eh_r * 0.72, eh_r * 1.12, disk_r) * np.exp(-((np.abs(disk_r - eh_r * 1.26) / (eh_r * 1.38)) ** 1.45))
    spiral_ph = (disk_r / eh_r) * 14.0 - ang * 2.0 + swirl_l * 4.2 + swirl_m * 2.2 + swirl_f * 1.4
    filaments = 0.60 + 0.40 * (0.5 + 0.5 * np.sin(spiral_ph)) * (0.60 + 0.40 * swirl_f)
    doppler_x = np.clip(-xr / (r + 0.12), -1.0, 1.0)
    doppler_boost = 0.90 + 0.52 * doppler_x
    disk_power = disk_env * filaments * doppler_boost * 2.25

    # Crisp equatorial front plasma bridge crossing directly IN FRONT of the jet-black shadow!
    eq_y = (yr - eh_r * 0.03) / (eh_r * 0.125)
    eq_x = np.abs(xr) / (eh_r * 3.45)
    eq_core = np.exp(-(eq_y ** 2)) * np.exp(-(eq_x ** 2.05)) * (0.78 + 0.22 * swirl_m)
    eq_fil = 0.76 + 0.24 * np.sin(xr * 26.0 + swirl_l * 5.0 + swirl_f * 2.5)
    equator_bridge = eq_core * eq_fil * doppler_boost

    anamorphic = np.exp(-((yr / (eh_r * 0.056)) ** 2)) * np.exp(-((np.abs(xr) / 0.78) ** 1.5)) * 0.78
    corona = np.exp(-((r / (eh_r * 3.35)) ** 1.60)) * (0.70 + 0.30 * swirl_l)

    radial_t = np.clip((disk_r - eh_r * 0.88) / (eh_r * 2.10), 0.0, 1.0)
    c_white = np.array([1.00, 0.99, 0.93], dtype=np.float32)
    c_gold = np.array([1.00, 0.82, 0.38], dtype=np.float32)
    c_amber = np.array([1.00, 0.48, 0.14], dtype=np.float32)
    c_crimson = np.array([0.88, 0.24, 0.34], dtype=np.float32)
    c_violet = np.array([0.50, 0.42, 1.00], dtype=np.float32)

    t1 = smoothstep(0.00, 0.28, radial_t)[..., None]
    t2 = smoothstep(0.24, 0.58, radial_t)[..., None]
    t3 = smoothstep(0.54, 0.82, radial_t)[..., None]
    t4 = smoothstep(0.76, 0.98, radial_t)[..., None]
    disk_col = c_white * (1.0 - t1) + c_gold * t1
    disk_col = disk_col * (1.0 - t2) + c_amber * t2
    disk_col = disk_col * (1.0 - t3) + c_crimson * t3
    disk_col = disk_col * (1.0 - t4) + c_violet * t4
    blue_shift = np.clip(doppler_x, 0.0, 1.0)[..., None] * 0.32
    disk_col = disk_col * (1.0 - blue_shift) + np.array([0.92, 0.97, 1.00], dtype=np.float32) * blue_shift

    arch_t = np.clip((lens_r - eh_r * 1.02) / (eh_r * 0.95), 0.0, 1.0)[..., None]
    arch_col = c_white * (1.0 - smoothstep(0.0, 0.35, arch_t)) + c_gold * smoothstep(0.0, 0.35, arch_t)
    arch_col = arch_col * (1.0 - smoothstep(0.32, 0.85, arch_t)) + c_amber * smoothstep(0.32, 0.85, arch_t)

    # Composite Black Hole in strict optical depth order over the Milky Way starfield!
    disk_front = smoothstep(-0.03, 0.11, yr)
    rgb += corona[..., None] * np.array([0.92, 0.52, 0.30], dtype=np.float32) * 0.56
    rgb += corona[..., None] * np.array([0.42, 0.30, 0.92], dtype=np.float32) * 0.32 * swirl_m[..., None]
    rgb += lensed_arch[..., None] * arch_col * 1.95
    rgb += (disk_power * (1.0 - disk_front))[..., None] * disk_col * 1.15

    # Pure jet-black Event Horizon shadow carving right through stars & back disk!
    bridge_occ = np.clip(equator_bridge * 1.45, 0.0, 1.0)
    shadow_occl = shadow * (1.0 - 0.88 * bridge_occ)
    rgb *= (1.0 - shadow_occl[..., None])

    # Front accretion disk, blazing equatorial bridge, razor photon ring & IMAX lens flare!
    front_outer = disk_power * disk_front * (1.0 - shadow * 0.94)
    rgb += front_outer[..., None] * disk_col * 1.32
    rgb += equator_bridge[..., None] * (c_white * 0.66 + c_gold * 0.34) * 1.85
    rgb += photon_ring[..., None] * np.array([1.00, 0.99, 0.92], dtype=np.float32) * 2.40
    rgb += photon_halo[..., None] * np.array([1.00, 0.80, 0.40], dtype=np.float32) * 1.05
    rgb += anamorphic[..., None] * np.array([1.00, 0.88, 0.60], dtype=np.float32) * 1.10

    # Filmic HDR tone curve preserving blazing white-gold ring + crisp pure-black event horizon!
    rgb_tm = 1.0 - np.exp(-rgb * 1.16)

    # 5. WIDE ORGANIC SEAM-FREE CUBE-FACE BLEND: softly taper outer nebula over 28% radius into exact
    #    deep cosmic indigo [24, 18, 52] so ALL 6 skybox cube edges join seamlessly with ZERO rectangular frame!
    edge_norm = np.maximum(np.abs(u), np.abs(v))  # 0 at center, 1 at border
    rad_fade = smoothstep(0.99, 0.56, edge_norm)[..., None]
    edge_d = np.minimum(np.minimum(xx, (size - 1) - xx), np.minimum(yy, (size - 1) - yy))
    strict_rim = smoothstep(2.0, 22.0, edge_d)[..., None]
    # Keep Black Hole & Saturn 100% blazing while gently tapering outer nebula glow into seam-free deep space!
    bh_keep = np.clip(smoothstep(0.86, 0.45, np.sqrt(bh_u * bh_u + bh_v * bh_v)), 0.0, 1.0)[..., None]
    keep_w = np.clip(np.maximum(rad_fade, bh_keep * 0.92) * strict_rim, 0.0, 1.0)
    rgb_final = border_col[None, None, :] * (1.0 - keep_w) + rgb_tm * keep_w

    return Image.fromarray(_u8_rgb(np.clip(rgb_final, 0.0, 1.0)), mode="RGB")


# ---------------------------------------------------------------------------
# 3. STUNNING 3D END PORTAL FRAME, EYE OF ENDER & INFINITE PARALLAX PORTAL!
# ---------------------------------------------------------------------------

def _make_end_stone_field(size: int, seed: int = 4136) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared deeply cratered 3D porous lunar moonstone End Stone foundation (rgb_f, height, micro)."""
    macro = domain_warp_fbm((size, size), period=4, octaves=5, warp_amp=0.14, seed=seed)
    mid = normalize01(fbm((size, size), period=10, octaves=5, seed=seed + 13))
    fine = normalize01(fbm((size, size), period=28, octaves=4, seed=seed + 29))
    micro = normalize01(fbm((size, size), period=64, octaves=3, seed=seed + 47))

    # Multi-scale sculpted lunar impact craters (deep bowl + crisp raised chipped rim!)
    vr1 = voronoi((size, size), cells=4, jitter=0.90, warp_amp=0.08, warp_period=4, seed=seed + 61)
    vr2 = voronoi((size, size), cells=9, jitter=0.88, warp_amp=0.06, warp_period=8, seed=seed + 79)
    vr3 = voronoi((size, size), cells=18, jitter=0.85, warp_amp=0.04, warp_period=12, seed=seed + 97)

    # Crater profile: deep pit at small f1, raised volcanic collar around f1 ~ 0.34..0.48!
    c1_pit = smoothstep(0.38, 0.06, vr1.f1)
    c1_rim = np.exp(-(((vr1.f1 - 0.38) / 0.11) ** 2))
    c2_pit = smoothstep(0.34, 0.05, vr2.f1)
    c2_rim = np.exp(-(((vr2.f1 - 0.34) / 0.10) ** 2))
    c3_pit = smoothstep(0.30, 0.04, vr3.f1)

    # Deep weathered stone fracture fissures
    crack = smoothstep(0.055, 0.008, vr1.edge + (fine - 0.5) * 0.03)

    height = np.clip(
        0.64
        + 0.14 * macro
        + 0.09 * mid
        + 0.06 * fine
        + 0.04 * micro
        + 0.14 * c1_rim
        + 0.08 * c2_rim
        - 0.34 * c1_pit
        - 0.22 * c2_pit
        - 0.11 * c3_pit
        - 0.24 * crack,
        0.0,
        1.0,
    )
    ao = _cavity_ao(height, radius=max(4.0, size / 128.0), strength=0.62)

    # Rich sculpted ivory-champagne lunar stone (warm ivory crests, olive-ochre shadowed crater depths!)
    c_crest = np.array([0.93, 0.91, 0.72], dtype=np.float32)
    c_mid = np.array([0.81, 0.80, 0.60], dtype=np.float32)
    c_pit = np.array([0.46, 0.48, 0.34], dtype=np.float32)

    t_hi = smoothstep(0.45, 0.82, height)[..., None]
    t_lo = smoothstep(0.48, 0.16, height)[..., None]
    rgb = c_mid * (1.0 - t_hi) + c_crest * t_hi
    rgb = rgb * (1.0 - t_lo) + c_pit * t_lo
    rgb *= ao[..., None]
    # Subtle warm mineral flecks & fine sand-stone sparkle
    rgb += ((micro - 0.5) * 0.065)[..., None]
    return np.clip(rgb, 0.0, 1.0), height, micro


def _make_end_stone_v41(size: int = 1024, seed: int = 4136) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb, h, micro = _make_end_stone_field(size, seed)
    norm = height_to_normal(h, strength=11.5, periodic=True)
    # Honed tactile lunar stone: smoother mineral crests (R=56), rougher porous craters (R=152)
    rough = np.clip(148.0 - 88.0 * h + (micro - 0.5) * 18.0, 48.0, 178.0) / 255.0
    mers = pack_mer(0.0, 0.0, rough, shape=(size, size))
    return _u8_rgb(rgb), mers, norm


def _make_end_bricks_v41(size: int = 1024, seed: int = 4137) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    base_rgb, base_h, micro = _make_end_stone_field(size, seed)
    bevel, mortar, bid, crown, tilt = _make_sculpted_brick_field(
        size, rows=4, cols=2, mortar_frac=0.055, bevel_frac=0.12, offset_half=True, seed=seed + 11
    )
    fine = normalize01(fbm((size, size), period=32, octaves=4, seed=seed + 29))

    # Deeply recessed shadow mortar + bold 3D beveled stone masonry blocks!
    h_stone = 0.62 + 0.16 * base_h + 0.10 * crown + tilt + 0.06 * fine
    height = np.clip((1.0 - mortar) * (0.28 + 0.72 * bevel * h_stone) + mortar * (0.06 + 0.05 * micro), 0.0, 1.0)
    ao = _cavity_ao(height, radius=max(5.0, size / 110.0), strength=0.65)

    # Distinct per-block warm parchment / alabaster stone variation
    tone = 0.88 + 0.22 * bid[..., None]
    rgb_stone = np.clip(base_rgb * tone * np.array([1.02, 1.01, 0.96], dtype=np.float32), 0.0, 1.0)
    c_mortar = np.array([0.28, 0.30, 0.22], dtype=np.float32)
    rgb = rgb_stone * (1.0 - mortar[..., None]) + c_mortar * mortar[..., None]
    rgb *= ao[..., None]
    # Crisp bright chiseled edge catchlight right along bevel crest!
    edge_hi = smoothstep(0.35, 0.85, bevel) * (1.0 - smoothstep(0.85, 1.0, bevel)) * (1.0 - mortar)
    rgb = np.clip(rgb + edge_hi[..., None] * 0.09, 0.0, 1.0)

    norm = height_to_normal(height, strength=11.0, periodic=True)
    rough = np.clip((44.0 + 36.0 * (1.0 - bevel) + 28.0 * (1.0 - base_h)) * (1.0 - mortar) + 195.0 * mortar, 36.0, 210.0) / 255.0
    mers = pack_mer(0.0, 0.0, rough, shape=(size, size))
    return _u8_rgb(rgb), mers, norm


def _make_purpur_v41(size: int = 1024, variant: str = "block", seed: int = 4138) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monumental carved royal amethyst-lavender marble Purpur Block & Fluted Greek Temple Pillars."""
    vein = domain_warp_fbm((size, size), period=6, octaves=5, warp_amp=0.20, seed=seed)
    fine = normalize01(fbm((size, size), period=28, octaves=4, seed=seed + 19))
    micro = normalize01(fbm((size, size), period=56, octaves=3, seed=seed + 37))

    c_dark = np.array([0.42, 0.24, 0.48], dtype=np.float32)
    c_mid = np.array([0.69, 0.48, 0.72], dtype=np.float32)
    c_light = np.array([0.86, 0.70, 0.89], dtype=np.float32)
    c_gold = np.array([0.92, 0.80, 0.56], dtype=np.float32)

    marble = c_dark * (1.0 - smoothstep(0.20, 0.58, vein)[..., None]) + c_mid * smoothstep(0.20, 0.58, vein)[..., None]
    marble = marble * (1.0 - smoothstep(0.60, 0.88, vein)[..., None]) + c_light * smoothstep(0.60, 0.88, vein)[..., None]
    # Delicate gold-lilac mineral vein filaments
    gold_vein = np.exp(-(((vein - 0.74) / 0.025) ** 2)) * 0.45
    marble = np.clip(marble * (1.0 - gold_vein[..., None]) + c_gold * gold_vein[..., None], 0.0, 1.0)

    metal = np.zeros((size, size), dtype=np.float32)
    if variant == "block":
        # Classic 2x2 carved coffered Purpur temple tiles with deep recessed perimeter & inner bevel panel!
        bevel, mortar, bid, crown, tilt = _make_sculpted_brick_field(
            size, rows=2, cols=2, mortar_frac=0.048, bevel_frac=0.14, offset_half=False, seed=seed + 7
        )
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        lx = (xx % (size / 2.0)) / (size / 2.0)
        ly = (yy % (size / 2.0)) / (size / 2.0)
        d_in = np.minimum(np.minimum(lx, 1.0 - lx), np.minimum(ly, 1.0 - ly))
        # Recessed decorative square architectural trim groove inside each tile!
        groove = np.exp(-(((d_in - 0.19) / 0.022) ** 2))
        height = np.clip(
            (1.0 - mortar) * (0.28 + 0.62 * bevel + 0.08 * crown + tilt + 0.05 * fine - 0.22 * groove)
            + mortar * 0.06,
            0.0,
            1.0,
        )
        tone = 0.90 + 0.18 * bid[..., None]
        rgb = marble * tone * (1.0 - mortar[..., None]) + np.array([0.24, 0.12, 0.28], dtype=np.float32) * mortar[..., None]
        # Subtle gilded inlay inside the decorative architectural groove!
        rgb = rgb * (1.0 - groove[..., None] * 0.55) + c_gold * (groove[..., None] * 0.55)
        metal = np.clip(groove * 0.72, 0.0, 0.85)
    elif variant == "pillar":
        # Classical fluted vertical marble column (8 deep concave vertical flutes + sculpted horizontal molding bands!)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        u = xx / float(size)
        v = yy / float(size)
        flute_ph = (u * 8.0) % 1.0
        # Concave semicircular channel between sharp classical Doric/Ionic arris ridges!
        flute_h = 1.0 - 0.58 * np.sin(flute_ph * math.pi) ** 1.35
        # Subtle top & bottom temple capital/plinth carved rings
        cap_band = smoothstep(0.085, 0.045, np.minimum(v, 1.0 - v))
        ring_groove = np.exp(-(((np.minimum(v, 1.0 - v) - 0.09) / 0.014) ** 2))
        height = np.clip(
            (1.0 - cap_band) * (0.22 + 0.66 * flute_h)
            + cap_band * 0.88
            - 0.26 * ring_groove
            + 0.05 * fine,
            0.0,
            1.0,
        )
        rgb = marble * (0.86 + 0.20 * flute_h[..., None])
        rgb = rgb * (1.0 - ring_groove[..., None] * 0.60) + c_gold * (ring_groove[..., None] * 0.60)
        metal = np.clip(ring_groove * 0.75, 0.0, 0.85)
    else:
        # Carved concentric purpur_pillar_top medallion!
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        dx = np.abs(xx / float(size) - 0.5) * 2.0
        dy = np.abs(yy / float(size) - 0.5) * 2.0
        d_sq = np.maximum(dx, dy)
        r_sq = np.sqrt(dx * dx + dy * dy)
        g1 = np.exp(-(((d_sq - 0.84) / 0.03) ** 2))
        g2 = np.exp(-(((d_sq - 0.56) / 0.025) ** 2))
        g3 = np.exp(-(((r_sq - 0.28) / 0.025) ** 2))
        height = np.clip(0.76 - 0.26 * g1 - 0.24 * g2 - 0.22 * g3 + 0.07 * fine + 0.04 * micro, 0.0, 1.0)
        rgb = marble * (1.0 - (g1 + g2 + g3)[..., None] * 0.45) + c_gold * np.clip(g1 + g2 + g3, 0.0, 1.0)[..., None] * 0.45
        metal = np.clip((g2 + g3) * 0.65, 0.0, 0.8)

    ao = _cavity_ao(height, radius=max(4.0, size / 128.0), strength=0.58)
    rgb = np.clip(rgb * ao[..., None], 0.0, 1.0)
    norm = height_to_normal(height, strength=10.5, periodic=True)
    # Honed glossy marble (R=30..64) + metallic gold trim (R=16)
    rough = np.clip((34.0 + 34.0 * (1.0 - height) + 12.0 * micro) * (1.0 - metal) + 18.0 * metal, 16.0, 88.0) / 255.0
    mers = pack_mer(metal, 0.0, rough, shape=(size, size))
    return _u8_rgb(rgb), mers, norm


def _make_dragon_egg_v41(size: int = 512, seed: int = 4145) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exquisite 3D overlapping obsidian-indigo dragon scales with glowing violet-magenta arcane seams!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # True overlapping staggered rounded dragon scales (evaluates overlapping rows cleanly!)
    cols, rows = 8.0, 10.0
    u = xx / float(size)
    v = yy / float(size)

    def _eval_scale_row(gy_off: float, x_off: float):
        gy = (v * rows + gy_off) % rows
        ri = np.floor(gy)
        gx = (u * cols + ((ri % 2) * 0.5) + x_off) % cols
        lx = (gx % 1.0) - 0.5
        ly = (gy % 1.0) - 0.42
        d = np.sqrt((lx * 1.48) ** 2 + (ly * 1.12) ** 2)
        dome = np.clip(1.0 - d, 0.0, 1.0) ** 0.65
        keel = np.exp(-((lx / 0.10) ** 2)) * smoothstep(0.10, 0.65, dome) * 0.22
        return dome, keel

    d1, k1 = _eval_scale_row(0.0, 0.0)
    d2, k2 = _eval_scale_row(0.5, 0.5)
    use_top = d1 >= d2
    scale_dome = np.where(use_top, d1, d2)
    keel = np.where(use_top, k1, k2)
    seam = smoothstep(0.22, 0.04, np.abs(d1 - d2)) * smoothstep(0.65, 0.15, scale_dome)

    fine = normalize01(fbm((size, size), period=24, octaves=4, seed=seed))
    spot = normalize01(fbm((size, size), period=6, octaves=3, seed=seed + 17))
    rune_glow = smoothstep(0.52, 0.80, spot) * seam

    height = np.clip(0.16 + 0.66 * scale_dome + keel + 0.07 * fine, 0.0, 1.0)
    ao = _cavity_ao(height, radius=4.0, strength=0.52)

    c_obs = np.array([0.055, 0.045, 0.09], dtype=np.float32)
    c_irid = np.array([0.24, 0.09, 0.40], dtype=np.float32)
    c_glow = np.array([0.86, 0.26, 1.00], dtype=np.float32)

    rgb = c_obs * (1.0 - (keel * 2.2)[..., None]) + c_irid * np.clip(keel * 2.2 + spot * 0.35, 0.0, 1.0)[..., None]
    rgb *= ao[..., None]
    rgb = np.clip(rgb + rune_glow[..., None] * c_glow * 1.15, 0.0, 1.0)

    norm = height_to_normal(height, strength=10.5, periodic=True)
    emis = np.clip(rune_glow * 0.90, 0.0, 0.94)
    rough = np.clip(20.0 + 30.0 * (1.0 - scale_dome) + 14.0 * fine, 14.0, 66.0) / 255.0
    metal = np.clip(keel * 0.65, 0.0, 0.35)
    mers = pack_mer(metal, emis, rough, shape=(size, size))
    return _u8_rgb(rgb), mers, norm


def _make_end_rod_v41(size: int = 256, seed: int = 4148) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    100% Mojang UV-faithful 3D PBR End Rod (`textures/blocks/end_rod.png`):
      - x in [0, 2/16), y in [0, 15/16): Luminous ivory-gold crystalline plasma shaft!
      - x in [2/16, 4/16), y in [0, 2/16): Glowing rod end caps!
      - x in [2/16, 6/16), y in [2/16, 8/16): Ornate carved metallic gold & royal amethyst base!
      - Alpha = 0 everywhere else (strict vanilla UV parity!).
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    ux = (xx + 0.5) / float(size) * 16.0
    uy = (yy + 0.5) / float(size) * 16.0

    shaft_mask = (ux < 2.0) & (uy < 15.0)
    cap_mask = (ux >= 2.0) & (ux < 4.0) & (uy < 2.0)
    base_mask = (ux >= 2.0) & (ux < 6.0) & (uy >= 2.0) & (uy < 8.0)
    valid = shaft_mask | cap_mask | base_mask

    fine = normalize01(fbm((size, size), period=16, octaves=4, seed=seed))
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    height = np.full((size, size), 0.5, dtype=np.float32)
    metal = np.zeros((size, size), dtype=np.float32)
    emis = np.zeros((size, size), dtype=np.float32)
    rough = np.full((size, size), 0.35, dtype=np.float32)

    # Luminous pearlescent crystal rod shaft (subtle spiral energy bands!)
    s_u = np.clip(ux / 2.0, 0.0, 1.0)
    cyl = np.sin(s_u * math.pi)
    shimmer = 0.85 + 0.15 * np.sin(uy * 2.4 + fine * 4.0)
    c_shaft = np.stack(
        [
            0.98 * shimmer,
            0.95 * shimmer,
            0.88 + 0.11 * cyl,
        ],
        axis=-1,
    )
    rgb = np.where(shaft_mask[..., None], c_shaft, rgb)
    height = np.where(shaft_mask, 0.45 + 0.45 * cyl, height)
    emis = np.where(shaft_mask, 0.88 + 0.12 * cyl, emis)
    rough = np.where(shaft_mask, 0.06, rough)

    # Rod cap
    rgb = np.where(cap_mask[..., None], np.array([1.0, 0.96, 0.88], dtype=np.float32), rgb)
    height = np.where(cap_mask, 0.82, height)
    emis = np.where(cap_mask, 0.92, emis)
    rough = np.where(cap_mask, 0.06, rough)

    # Ornate metallic bronze-gold & royal purple pedestal base
    bx = (ux - 2.0) / 4.0
    by = (uy - 2.0) / 6.0
    b_edge = np.minimum(np.minimum(bx, 1.0 - bx), np.minimum(by, 1.0 - by))
    gold_trim = (smoothstep(0.18, 0.06, b_edge) > 0.45) | (np.abs(by - 0.5) < 0.07)
    c_base_stone = np.array([0.52, 0.38, 0.56], dtype=np.float32) * (0.85 + 0.25 * fine[..., None])
    c_base_gold = np.array([0.92, 0.76, 0.34], dtype=np.float32) * (0.88 + 0.22 * fine[..., None])
    c_base = np.where(gold_trim[..., None], c_base_gold, c_base_stone)
    rgb = np.where(base_mask[..., None], c_base, rgb)
    height = np.where(base_mask, 0.55 + 0.25 * gold_trim.astype(np.float32) + 0.10 * fine, height)
    metal = np.where(base_mask, np.where(gold_trim, 0.92, 0.25), metal)
    rough = np.where(base_mask, np.where(gold_trim, 0.10, 0.28), rough)

    alpha = np.where(valid, 255, 0).astype(np.uint8)
    alb_rgba = np.concatenate([_u8_rgb(rgb), alpha[..., None]], axis=-1)
    norm = height_to_normal(height, strength=7.5, periodic=False)
    mers = pack_mer(metal, emis, rough, shape=(size, size))
    return alb_rgba, mers, norm


def _render_cosmic_ender_eye_jewel(
    u: np.ndarray,
    v: np.ndarray,
    fine: np.ndarray,
    micro: np.ndarray,
    radius: float = 0.44,
    square_bezel: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Renders a breathtaking 3D domed, glass-refractive cosmic Eye of Ender jewel!
    Shared between `blocks/endframe_eye.png` (seated in the portal frame) and
    `items/ender_eye.png` (held in hand) for 100% visual cohesion!
    Returns: (rgb_f, height, metal, emis, rough, orb_mask_f).
    """
    r = np.sqrt(u * u + v * v + 1e-6)
    rn = r / radius
    ang = np.arctan2(v, u)

    # Spherical glass dome profile (smoothly domed 3D jewel catching specular reflections!)
    sphere_z = np.sqrt(np.clip(1.0 - np.minimum(rn, 1.0) ** 2, 0.0, 1.0))

    # Rich radial crystalline iris fibers (iridescent emerald -> electric turquoise -> radiant lime-gold!)
    fibers = (
        0.55
        + 0.25 * np.sin(ang * 24.0 + fine * 5.0)
        + 0.15 * np.sin(ang * 44.0 - micro * 6.0)
        + 0.10 * np.cos(rn * 22.0 + fine * 3.5)
    )
    fibers = np.clip(fibers, 0.0, 1.0)

    # Sharp mystic vertical cat-slit pupil (almond-shaped glowing obsidian slit!)
    slit_w = 0.145 * np.sqrt(np.clip(1.0 - (v / (radius * 0.62)) ** 2, 0.0, 1.0))
    slit_dist = np.abs(u) / (radius * np.maximum(slit_w, 0.008))
    slit_vert = smoothstep(0.66, 0.50, np.abs(v) / radius)
    pupil = smoothstep(1.08, 0.52, slit_dist) * slit_vert
    # Blazing golden-lime inner fire rim hugging the vertical pupil slit!
    pupil_fire = np.exp(-(((slit_dist - 1.05) / 0.48) ** 2)) * slit_vert

    # Concentric jewel zones: outer dark obsidian-jade -> emerald -> bright turquoise -> golden-lime core!
    c_rim = np.array([0.04, 0.20, 0.18], dtype=np.float32)
    c_jade = np.array([0.05, 0.56, 0.46], dtype=np.float32)
    c_cyan = np.array([0.16, 0.88, 0.72], dtype=np.float32)
    c_lime = np.array([0.74, 1.00, 0.42], dtype=np.float32)
    c_gold = np.array([1.00, 0.96, 0.64], dtype=np.float32)
    c_pupil = np.array([0.02, 0.05, 0.06], dtype=np.float32)

    t1 = smoothstep(0.96, 0.64, rn)[..., None]
    t2 = smoothstep(0.72, 0.34, rn)[..., None]
    t3 = smoothstep(0.46, 0.16, rn)[..., None]

    iris = c_rim * (1.0 - t1) + c_jade * t1
    iris = iris * (1.0 - t2) + c_cyan * t2
    iris = iris * (1.0 - t3) + c_lime * t3
    # Modulate with radial glowing crystal filaments!
    iris *= (0.72 + 0.42 * fibers[..., None])
    # Blazing golden-lime fire hugging the vertical pupil
    iris = iris * (1.0 - pupil_fire[..., None] * 0.70) + c_gold * (pupil_fire[..., None] * 0.88)
    # Deep obsidian cat-slit pupil with subtle emerald inner glow
    iris = iris * (1.0 - pupil[..., None]) + c_pupil * pupil[..., None]

    # Glossy curved crystal catchlight (upper-left refraction + lower-right internal caustic bounce!)
    hl1 = np.exp(-((((u + radius * 0.30) / (radius * 0.22)) ** 2) + (((v + radius * 0.30) / (radius * 0.16)) ** 2)))
    hl2 = np.exp(-((((u - radius * 0.26) / (radius * 0.30)) ** 2) + (((v - radius * 0.32) / (radius * 0.24)) ** 2)))
    iris += hl1[..., None] * np.array([0.92, 1.00, 0.98], dtype=np.float32) * 0.78
    iris += hl2[..., None] * np.array([0.28, 0.96, 0.80], dtype=np.float32) * 0.32

    orb_mask = smoothstep(1.02, 0.95, rn)
    height = np.clip(0.24 + 0.72 * sphere_z + 0.04 * fibers * orb_mask - 0.12 * pupil, 0.0, 1.0)
    emis = np.clip((0.52 + 0.42 * fibers + 0.45 * pupil_fire) * (1.0 - 0.85 * pupil) * orb_mask, 0.0, 0.98)
    rough = np.clip(0.025 + 0.045 * (1.0 - sphere_z), 0.02, 0.10)
    metal = np.zeros_like(rough)

    if square_bezel:
        # Ornate gilded emerald-obsidian temple socket framing the circular dome inside the square 8x8 tile!
        d_sq = np.maximum(np.abs(u), np.abs(v)) / 0.5
        gold_ring = np.exp(-(((rn - 0.98) / 0.09) ** 2))
        corner_bezel = (1.0 - orb_mask)
        c_bezel = np.array([0.05, 0.22, 0.20], dtype=np.float32) * (0.78 + 0.35 * fine[..., None])
        c_gtrim = np.array([0.96, 0.80, 0.36], dtype=np.float32) * (0.85 + 0.25 * micro[..., None])
        bezel_col = c_bezel * (1.0 - gold_ring[..., None]) + c_gtrim * gold_ring[..., None]
        # Subtle chamfered square edge
        bezel_h = np.clip(0.42 * smoothstep(1.02, 0.84, d_sq) + 0.18 * gold_ring + 0.05 * fine, 0.0, 1.0)
        rgb = iris * orb_mask[..., None] + bezel_col * corner_bezel[..., None]
        rgb = np.clip(rgb + gold_ring[..., None] * c_gtrim * 0.65, 0.0, 1.0)
        height = np.maximum(height * orb_mask, bezel_h)
        metal = np.clip(gold_ring * 0.92 + corner_bezel * 0.25, 0.0, 0.95)
        rough = np.where(orb_mask > 0.5, rough, np.where(gold_ring > 0.35, 0.08, 0.22))
        emis = np.where(orb_mask > 0.5, emis, gold_ring * 0.18)
    else:
        rgb = np.clip(iris, 0.0, 1.0)

    return np.clip(rgb, 0.0, 1.0), height, metal, emis, rough, orb_mask


def _make_endframe_top_v41(size: int = 512, seed: int = 4150) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    512x512 Sculpted 3D PBR End Portal Frame TOP (`textures/blocks/endframe_top.png`):
      - Outer carved temple emerald-jade inlaid stone rim (0..2/16) with 4 corner 24K gold medallions!
      - Deeply chiseled 3D ivory End Stone inner bezel (2/16..4.2/16) with carved temple reliefs!
      - Deep recessed dark-jade octagonal socket (4.2/16..11.8/16) with beveled 24K gold collar &
        glowing arcane turquoise rune lines awaiting the Eye of Ender!
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size) - 0.5
    v = yy / float(size) - 0.5
    ax, ay = np.abs(u), np.abs(v)
    d_sq = np.maximum(ax, ay)  # 0 at center, 0.5 at outer edge
    d_oct = np.maximum(d_sq, (ax + ay) * 0.72)

    end_rgb, end_h, micro = _make_end_stone_field(size, seed)
    fine = normalize01(fbm((size, size), period=20, octaves=4, seed=seed + 13))

    # Zones matching Mojang's exact iconic visual silhouette (emerald outer, ivory frame, deep socket!)
    outer_jade = smoothstep(0.365, 0.395, d_sq)
    socket = smoothstep(0.265, 0.235, d_sq)
    ivory_frame = np.clip((1.0 - outer_jade) * (1.0 - socket), 0.0, 1.0)

    # 24K gold ornamental trim lines framing both the outer jade border AND the central eye socket!
    gold_outer_line = np.exp(-(((d_sq - 0.378) / 0.014) ** 2))
    gold_inner_line = np.exp(-(((d_sq - 0.252) / 0.015) ** 2))
    # 4 corner metallic gold-jade rivets
    cx_d = np.abs(ax - 0.438)
    cy_d = np.abs(ay - 0.438)
    corner_medallion = smoothstep(0.044, 0.026, np.sqrt(cx_d * cx_d + cy_d * cy_d))
    gold_mask = np.clip(gold_outer_line + gold_inner_line + corner_medallion, 0.0, 1.0)

    # Ancient mystical End-Stronghold octagonal temple rune seal etched deep inside the empty eye socket!
    r_c = np.sqrt(u * u + v * v)
    ang_c = np.arctan2(v, u)
    oct_ring = np.exp(-(((d_oct - 0.165) / 0.009) ** 2)) * socket
    inner_orb = np.exp(-(((r_c - 0.092) / 0.008) ** 2)) * socket
    star_8 = np.exp(-(((r_c - (0.128 + 0.032 * np.cos(ang_c * 8.0))) / 0.007) ** 2)) * socket
    center_dot = np.exp(-((r_c / 0.036) ** 2)) * 0.55 * socket
    rune_glow = np.clip(oct_ring * 0.85 + inner_orb * 0.72 + star_8 * 0.78 + center_dot, 0.0, 1.0)

    # Sculpted 3D Heightmap (deep sunken socket -> raised beveled ivory temple frame -> inlaid jade rim!)
    outer_bevel = smoothstep(0.50, 0.46, d_sq)
    socket_wall = smoothstep(0.20, 0.265, d_sq)
    height = np.clip(
        socket * (0.10 + 0.14 * socket_wall + 0.04 * fine)
        + ivory_frame * (0.62 + 0.22 * end_h)
        + outer_jade * (0.50 + 0.28 * outer_bevel + 0.12 * fine)
        + 0.14 * gold_mask,
        0.0,
        1.0,
    )
    ao = _cavity_ao(height, radius=5.0, strength=0.62)

    c_jade_rim = np.array([0.14, 0.44, 0.38], dtype=np.float32) * (0.82 + 0.30 * fine[..., None])
    c_socket = np.array([0.04, 0.14, 0.13], dtype=np.float32) * (0.75 + 0.35 * micro[..., None])
    c_gold = np.array([0.94, 0.78, 0.34], dtype=np.float32) * (0.86 + 0.24 * micro[..., None])
    c_rune = np.array([0.20, 0.96, 0.84], dtype=np.float32)

    rgb = (
        c_socket * socket[..., None]
        + end_rgb * ivory_frame[..., None]
        + c_jade_rim * outer_jade[..., None]
    )
    rgb = rgb * (1.0 - gold_mask[..., None]) + c_gold * gold_mask[..., None]
    rgb *= ao[..., None]
    rgb = np.clip(rgb + rune_glow[..., None] * c_rune * 0.95, 0.0, 1.0)

    norm = height_to_normal(height, strength=10.5, periodic=False)
    metal = np.clip(gold_mask * 0.94, 0.0, 0.96)
    emis = np.clip(rune_glow * 0.82 + corner_medallion * 0.12, 0.0, 0.90)
    rough = np.clip(
        (0.16 * outer_jade + 0.34 * ivory_frame + 0.18 * socket) * (1.0 - gold_mask) + 0.07 * gold_mask,
        0.06,
        0.55,
    )
    mers = pack_mer(metal, emis, rough, shape=(size, size))
    return _u8_rgb(rgb), mers, norm


def _make_endframe_side_v41(size: int = 512, seed: int = 4151) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    512x512 100% Mojang UV-faithful 3D PBR End Portal Frame SIDE (`textures/blocks/endframe_side.png`):
      - Top 3/16 (y < 3/16): EXACT alpha=0 (transparent, matching 13/16-tall End Portal Frame geometry!).
      - y in [3/16, 5.2/16): Sculpted 3D emerald-jade cornice lip + 24K gold trim!
      - y in [5.2/16, 9.8/16): Deeply carved sanctuary archway inlaid with dark teal jade, gold bezel & glowing runes!
      - y in [9.8/16, 16/16): Deeply sculpted 3D ivory End Stone masonry matching `end_stone.png`!
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)  # [0, 1]
    v = yy / float(size)  # [0, 1]
    ux = u - 0.5

    end_rgb, end_h, micro = _make_end_stone_field(size, seed)
    fine = normalize01(fbm((size, size), period=20, octaves=4, seed=seed + 23))

    valid = v >= (3.0 / 16.0)
    # Sculpted curved temple sanctuary recess (matches vanilla endframe_side's distinctive draped arch!)
    arch_bottom = 0.60 - 0.055 * (ux * 2.0) ** 2
    in_cornice = (v >= 3.0 / 16.0) & (v < 4.5 / 16.0)
    in_arch_outer = (v >= 4.2 / 16.0) & (v < arch_bottom) & (np.abs(ux) < 0.43)
    in_arch_inner = (v >= 5.2 / 16.0) & (v < arch_bottom - 0.055) & (np.abs(ux) < 0.34)
    in_stone = valid & (~in_cornice) & (~in_arch_outer)

    # Gold temple trim outlining the cornice & sanctuary arch
    d_arch_rim = np.abs(v - arch_bottom)
    gold_line = (
        (np.exp(-(((v - 4.4 / 16.0) / 0.011) ** 2)))
        + np.exp(-((d_arch_rim / 0.012) ** 2)) * smoothstep(0.45, 0.39, np.abs(ux))
        + np.exp(-(((np.abs(ux) - 0.41) / 0.014) ** 2)) * smoothstep(0.02, -0.03, v - arch_bottom) * smoothstep(3.8 / 16.0, 4.6 / 16.0, v)
    )
    gold_mask = np.clip(gold_line * valid.astype(np.float32), 0.0, 1.0)

    # Glowing mystic turquoise temple keystone sigil inside the recessed archway
    sigil_d = np.sqrt((ux * 2.8) ** 2 + ((v - 0.44) * 5.2) ** 2)
    rune_glow = (
        np.exp(-(((sigil_d - 0.24) / 0.045) ** 2))
        + np.exp(-((sigil_d / 0.11) ** 2)) * 0.75
    ) * in_arch_inner.astype(np.float32)
    rune_glow = np.clip(rune_glow, 0.0, 1.0)

    # Sculpted 3D height
    height = np.where(
        ~valid,
        0.5,
        np.where(
            in_cornice,
            0.78 + 0.12 * fine,
            np.where(
                in_arch_inner,
                0.22 + 0.12 * fine + 0.10 * rune_glow,
                np.where(
                    in_arch_outer,
                    0.54 + 0.14 * end_h,
                    0.60 + 0.28 * end_h,
                ),
            ),
        ),
    )
    height = np.clip(height + 0.16 * gold_mask, 0.0, 1.0)
    ao = _cavity_ao(height, radius=5.0, strength=0.60)

    c_jade = np.array([0.14, 0.46, 0.39], dtype=np.float32) * (0.82 + 0.30 * fine[..., None])
    c_arch_deep = np.array([0.05, 0.24, 0.22], dtype=np.float32) * (0.78 + 0.32 * fine[..., None])
    c_gold = np.array([0.94, 0.78, 0.34], dtype=np.float32) * (0.86 + 0.22 * micro[..., None])
    c_rune = np.array([0.22, 0.98, 0.86], dtype=np.float32)

    rgb = end_rgb.copy()
    rgb = np.where(in_cornice[..., None], c_jade, rgb)
    rgb = np.where(in_arch_outer[..., None], end_rgb * 0.92 + c_jade * 0.18, rgb)
    rgb = np.where(in_arch_inner[..., None], c_arch_deep, rgb)
    rgb = rgb * (1.0 - gold_mask[..., None]) + c_gold * gold_mask[..., None]
    rgb *= ao[..., None]
    rgb = np.clip(rgb + rune_glow[..., None] * c_rune * 0.95, 0.0, 1.0)
    rgb = np.where(valid[..., None], rgb, 0.0)

    alpha = np.where(valid, 255, 0).astype(np.uint8)
    alb_rgba = np.concatenate([_u8_rgb(rgb), alpha[..., None]], axis=-1)
    norm = height_to_normal(height, strength=10.5, periodic=False)
    metal = np.clip(gold_mask * 0.94, 0.0, 0.96)
    emis = np.clip(rune_glow * 0.88, 0.0, 0.92)
    rough = np.clip(
        np.where(in_cornice | in_arch_inner, 0.16, 0.34) * (1.0 - gold_mask) + 0.07 * gold_mask,
        0.06,
        0.55,
    )
    mers = pack_mer(metal, emis, rough, shape=(size, size))
    return alb_rgba, mers, norm


def _make_endframe_eye_v41(size: int = 512, seed: int = 4152) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    512x512 100% Mojang UV-faithful 3D PBR Eye of Ender seated in Portal Frame (`textures/blocks/endframe_eye.png`):
      - Exact vanilla UV mask: x in [4/16, 12/16), y in [0, 12/16); alpha=0 outside!
      - y in [0, 4/16) (4x8 strip): Sculpted dark emerald-obsidian & 24K gold pedestal side walls!
      - y in [4/16, 12/16) (8x8 top face): Breathtaking 3D domed cosmic Eye of Ender jewel!
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    ux = xx / float(size)  # [0, 1]
    vy = yy / float(size)  # [0, 1]

    in_x = (ux >= 0.25) & (ux < 0.75)
    side_mask = in_x & (vy < 0.25)
    top_mask = in_x & (vy >= 0.25) & (vy < 0.75)
    valid = side_mask | top_mask

    fine = normalize01(fbm((size, size), period=20, octaves=4, seed=seed))
    micro = normalize01(fbm((size, size), period=48, octaves=3, seed=seed + 19))

    # Local coordinates for the 8x8 top jewel face: u_top, v_top in [-0.5, +0.5]
    u_top = (ux - 0.50) * 2.0
    v_top = (vy - 0.50) * 2.0
    jewel_rgb, jewel_h, jewel_m, jewel_e, jewel_r, _ = _render_cosmic_ender_eye_jewel(
        u_top, v_top, fine, micro, radius=0.45, square_bezel=True
    )

    # Pedestal side wall (y in [0, 0.25], x in [0.25, 0.75]) — gilded obsidian-emerald setting!
    sy = vy / 0.25  # [0, 1]
    sx = (ux - 0.25) / 0.50  # [0, 1]
    gold_band = (np.exp(-(((sy - 0.16) / 0.09) ** 2)) + np.exp(-(((sy - 0.86) / 0.09) ** 2)))
    gem_rib = np.exp(-(((np.abs(sx - 0.5) - 0.36) / 0.04) ** 2))
    side_gold = np.clip(gold_band + gem_rib, 0.0, 1.0)
    c_side_jade = np.array([0.05, 0.26, 0.24], dtype=np.float32) * (0.80 + 0.32 * fine[..., None])
    c_side_gold = np.array([0.95, 0.79, 0.35], dtype=np.float32) * (0.86 + 0.22 * micro[..., None])
    side_rgb = c_side_jade * (1.0 - side_gold[..., None]) + c_side_gold * side_gold[..., None]
    side_h = np.clip(0.45 + 0.28 * side_gold + 0.08 * fine, 0.0, 1.0)

    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb = np.where(side_mask[..., None], side_rgb, rgb)
    rgb = np.where(top_mask[..., None], jewel_rgb, rgb)

    height = np.full((size, size), 0.45, dtype=np.float32)
    height = np.where(side_mask, side_h, height)
    height = np.where(top_mask, jewel_h, height)

    metal = np.where(top_mask, jewel_m, np.where(side_mask, side_gold * 0.92, 0.0))
    emis = np.where(top_mask, jewel_e, np.where(side_mask, (1.0 - side_gold) * 0.14, 0.0))
    rough = np.where(top_mask, jewel_r, np.where(side_mask, np.where(side_gold > 0.35, 0.07, 0.16), 0.25))

    alpha = np.where(valid, 255, 0).astype(np.uint8)
    alb_rgba = np.concatenate([_u8_rgb(rgb), alpha[..., None]], axis=-1)
    norm = height_to_normal(height, strength=10.5, periodic=False)
    mers = pack_mer(metal, emis, rough, shape=(size, size))
    return alb_rgba, mers, norm


def _make_item_ender_eye_v41(size: int = 512, seed: int = 4153) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """512x512 RGBA 3D PBR Held Item: Radiant Translucent Cosmic Eye of Ender (`textures/items/ender_eye.png`)!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size) - 0.5
    v = yy / float(size) - 0.5
    fine = normalize01(fbm((size, size), period=18, octaves=4, seed=seed))
    micro = normalize01(fbm((size, size), period=44, octaves=3, seed=seed + 17))

    rgb, h, metal, emis, rough, orb_mask = _render_cosmic_ender_eye_jewel(
        u, v, fine, micro, radius=0.43, square_bezel=False
    )
    # Subtle radiant golden-emerald aura halo right along the outer glass rim!
    r = np.sqrt(u * u + v * v + 1e-6)
    rim_aura = np.exp(-(((r - 0.435) / 0.032) ** 2)) * 0.72
    c_aura = np.array([0.46, 1.00, 0.72], dtype=np.float32)
    rgb = np.clip(rgb * orb_mask[..., None] + rim_aura[..., None] * c_aura * (1.0 - orb_mask[..., None] * 0.5), 0.0, 1.0)
    alpha_f = np.clip(np.maximum(orb_mask, rim_aura * 0.85), 0.0, 1.0)
    alpha_u8 = np.clip(np.rint(alpha_f * 255.0), 0, 255).astype(np.uint8)

    alb_rgba = np.concatenate([_u8_rgb(rgb), alpha_u8[..., None]], axis=-1)
    norm = height_to_normal(h, strength=10.0, periodic=False)
    mers = pack_mer(metal, np.clip(emis + rim_aura * 0.55, 0.0, 0.98), rough, shape=(size, size))
    return alb_rgba, mers, norm


def _make_item_ender_pearl_v41(size: int = 512, seed: int = 4154) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """512x512 RGBA 3D PBR Held Item: Iridescent Deep-Space Obsidian-Teal Ender Pearl (`textures/items/ender_pearl.png`)!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size) - 0.5
    v = yy / float(size) - 0.5
    r = np.sqrt(u * u + v * v + 1e-6)
    radius = 0.42
    rn = r / radius
    sphere_z = np.sqrt(np.clip(1.0 - np.minimum(rn, 1.0) ** 2, 0.0, 1.0))

    swirl = domain_warp_fbm((size, size), period=6, octaves=5, warp_amp=0.28, seed=seed)
    c_deep = np.array([0.03, 0.16, 0.18], dtype=np.float32)
    c_teal = np.array([0.08, 0.62, 0.56], dtype=np.float32)
    c_aqua = np.array([0.34, 0.98, 0.88], dtype=np.float32)
    c_violet = np.array([0.38, 0.24, 0.72], dtype=np.float32)

    # Iridescent pearl depth + internal swirling galaxy core
    fresnel = (1.0 - sphere_z) ** 1.65
    rgb = c_deep * (1.0 - swirl[..., None] * 0.65) + c_teal * (swirl[..., None] * 0.75)
    rgb += (fresnel * 0.72)[..., None] * c_aqua
    rgb += (np.clip(swirl - 0.55, 0.0, 1.0) * 0.85)[..., None] * c_violet

    # Mirror-gloss spherical catchlight
    hl = np.exp(-((((u + radius * 0.30) / (radius * 0.20)) ** 2) + (((v + radius * 0.30) / (radius * 0.15)) ** 2)))
    rgb += hl[..., None] * np.array([0.90, 1.00, 0.98], dtype=np.float32) * 0.92

    orb_mask = smoothstep(1.02, 0.95, rn)
    alpha_u8 = np.clip(np.rint(orb_mask * 255.0), 0, 255).astype(np.uint8)
    alb_rgba = np.concatenate([_u8_rgb(np.clip(rgb, 0.0, 1.0)), alpha_u8[..., None]], axis=-1)
    norm = height_to_normal(0.20 + 0.78 * sphere_z, strength=10.5, periodic=False)
    emis = np.clip((0.18 + 0.40 * swirl + 0.35 * fresnel) * orb_mask, 0.0, 0.72)
    rough = np.clip(0.025 + 0.04 * (1.0 - sphere_z), 0.02, 0.09)
    mers = pack_mer(0.0, emis, rough, shape=(size, size))
    return alb_rgba, mers, norm


def generate_end_portal_cosmic_suite_v41(size: int = 512, seed: int = 4160):
    """
    Upgrades ALL 3 End Portal visual textures for a breathtaking infinite 3D cosmic galaxy portal:
      1. `textures/entity/end_portal.png` (512x512 RGB): Crisp high-contrast seamless galaxy
         filaments + twinkling pinpoint & hero stars on pure black (for Bedrock's 16-layer parallax!).
      2. `textures/environment/end_portal_colors.png` (4x4 RGBA): 16-layer IterationT cosmic
         depth spectrum (deep sapphire -> violet -> cyan -> emerald-teal -> magenta -> gold -> diamond)!
      3. `textures/blocks/end_portal.png` (512x512 RGB + PBR): Glowing swirling cosmic portal vortex!
    """
    # 1. Entity 16-layer parallax starfield + fine nebula wisps on pure pitch black!
    neb = domain_warp_fbm((size, size), period=6, octaves=5, warp_amp=0.32, seed=seed)
    dust = normalize01(fbm((size, size), period=14, octaves=4, seed=seed + 17))
    # Delicate luminous cosmos wisps (kept crisp on dark black so 16 additive layers don't turn muddy!)
    wisp = smoothstep(0.56, 0.92, neb) * (0.45 + 0.55 * dust) * 0.38
    ent = np.zeros((size, size, 3), dtype=np.float32)
    ent[..., 0] = wisp * 0.85
    ent[..., 1] = wisp * 0.95
    ent[..., 2] = wisp * 1.00

    rng = np.random.default_rng(seed + 77)
    # 1,800 crisp shimmering stars (multi-scale brightness -> breathtaking 3D parallax depth!)
    xs = rng.integers(0, size, 1800)
    ys = rng.integers(0, size, 1800)
    bs = rng.uniform(0.35, 1.0, 1800) ** 1.4
    for x, y, b in zip(xs, ys, bs):
        ent[y, x] += b
    # 48 crisp diamond glint stars
    for _ in range(48):
        cx, cy = int(rng.integers(0, size)), int(rng.integers(0, size))
        rad_s = int(rng.integers(3, 8))
        for d in range(-rad_s, rad_s + 1):
            w = math.exp(-abs(d) / (rad_s * 0.35))
            ent[cy, (cx + d) % size] += 0.85 * w
            ent[(cy + d) % size, cx] += 0.85 * w
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                ent[(cy + dy) % size, (cx + dx) % size] += 0.90

    ent_img = Image.fromarray(_u8_rgb(np.clip(ent, 0.0, 1.0)), mode="RGB")

    # 2. Exact vanilla 4x4 RGBA 16-layer parallax depth color palette!
    palette_16 = [
        (18,  26,  72, 255),  # Layer 0 (deepest cosmic abyss)
        (28,  46, 128, 255),  # Layer 1 (deep sapphire)
        (46,  64, 178, 255),  # Layer 2 (royal cobalt)
        (78,  54, 198, 255),  # Layer 3 (astral indigo)
        (118, 58, 212, 255),  # Layer 4 (cosmic violet)
        (36, 132, 218, 255),  # Layer 5 (nebula azure)
        (24, 188, 214, 255),  # Layer 6 (electric cyan)
        (38, 224, 186, 255),  # Layer 7 (ender emerald-teal)
        (158, 72, 232, 255),  # Layer 8 (orchid plasma)
        (214, 78, 206, 255),  # Layer 9 (aurora magenta)
        (72, 228, 248, 255),  # Layer 10 (bright ice-cyan)
        (248, 196, 98, 255),  # Layer 11 (IterationT stardust gold!)
        (124, 248, 222, 255), # Layer 12 (luminous aquamarine)
        (224, 162, 255, 255), # Layer 13 (radiant lilac starlight)
        (255, 234, 172, 255), # Layer 14 (warm solar gold glint)
        (242, 252, 255, 255), # Layer 15 (topmost diamond starlight!)
    ]
    pal_arr = np.array(palette_16, dtype=np.uint8).reshape(4, 4, 4)
    pal_img = Image.fromarray(pal_arr, mode="RGBA")

    # 3. Block-side cosmic galaxy vortex (`textures/blocks/end_portal.png` + PBR)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size) - 0.5
    v = yy / float(size) - 0.5
    r = np.sqrt(u * u + v * v + 1e-6)
    ang = np.arctan2(v, u)
    swirl_ang = ang + 4.5 * np.exp(-r * 2.4) + neb * 2.2
    arms = 0.5 + 0.5 * np.sin(swirl_ang * 2.0)
    blk_rgb = np.zeros((size, size, 3), dtype=np.float32)
    blk_rgb += np.array([0.04, 0.06, 0.16], dtype=np.float32)
    blk_rgb += (arms * smoothstep(0.65, 0.10, r))[..., None] * np.array([0.16, 0.72, 0.96], dtype=np.float32) * 0.85
    blk_rgb += ((1.0 - arms) * neb)[..., None] * np.array([0.62, 0.22, 0.94], dtype=np.float32) * 0.65
    blk_rgb += np.exp(-((r / 0.16) ** 2))[..., None] * np.array([1.00, 0.92, 0.72], dtype=np.float32) * 0.85
    blk_rgb = np.clip(blk_rgb + ent * 0.85, 0.0, 1.0)
    blk_norm = height_to_normal(0.5 + 0.25 * neb + 0.20 * arms, strength=5.0, periodic=True)
    blk_mers = pack_mer(0.0, np.clip(0.68 + 0.30 * np.max(blk_rgb, axis=-1), 0.60, 0.98), 0.04, shape=(size, size))

    return ent_img, pal_img, (_u8_rgb(blk_rgb), blk_mers, blk_norm)


# ---------------------------------------------------------------------------
# 4. DEEP 3D SCULPTED PHOTOREALISTIC NETHER BLOCKS (1024x & 512x!)
# ---------------------------------------------------------------------------

def _make_netherrack_v41_field(size: int, seed: int = 4101) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deeply fractured volcanic scoria & layered crimson-charcoal igneous rock (zero cartoon blobs!)."""
    strata = domain_warp_fbm((size, size), period=(4, 7), octaves=5, warp_amp=0.22, seed=seed)
    vr1 = voronoi((size, size), cells=5, jitter=0.90, warp_amp=0.14, warp_period=5, seed=seed + 11)
    vr2 = voronoi((size, size), cells=11, jitter=0.88, warp_amp=0.10, warp_period=9, seed=seed + 23)
    fine = normalize01(fbm((size, size), period=28, octaves=4, seed=seed + 37))
    micro = normalize01(fbm((size, size), period=64, octaves=3, seed=seed + 53))

    # Jagged volcanic rock ledges + deep tectonic cracks + porous scoria pits!
    crack1 = smoothstep(0.095, 0.012, vr1.edge + (fine - 0.5) * 0.04)
    crack2 = smoothstep(0.075, 0.010, vr2.edge + (micro - 0.5) * 0.03)
    scoria_pit = smoothstep(0.24, 0.04, vr2.f1) * (0.4 + 0.6 * fine)
    ridge = smoothstep(0.32, 0.78, strata) * (0.65 + 0.35 * vr1.f1)

    height = np.clip(
        0.52
        + 0.24 * ridge
        + 0.12 * fine
        + 0.06 * micro
        - 0.36 * crack1
        - 0.20 * crack2
        - 0.18 * scoria_pit,
        0.0,
        1.0,
    )
    ao = _cavity_ao(height, radius=max(5.0, size / 110.0), strength=0.68)

    # Authentic volcanic crimson-rust rock + dark basaltic soot + subtle smoldering mineral veins!
    c_soot = np.array([0.20, 0.06, 0.055], dtype=np.float32)
    c_rock = np.array([0.46, 0.14, 0.11], dtype=np.float32)
    c_rust = np.array([0.66, 0.24, 0.16], dtype=np.float32)
    c_ash = np.array([0.52, 0.28, 0.22], dtype=np.float32)

    t1 = smoothstep(0.22, 0.56, height)[..., None]
    t2 = smoothstep(0.56, 0.86, height)[..., None]
    rgb = c_soot * (1.0 - t1) + c_rock * t1
    rgb = rgb * (1.0 - t2) + c_rust * t2
    rgb = rgb * (1.0 - (micro * 0.18)[..., None]) + c_ash * (micro * 0.18)[..., None]
    rgb *= ao[..., None]

    # Tiny realistic glowing volcanic ember flecks deep inside deepest cracks
    ember = smoothstep(0.70, 0.94, crack1 * fine) * 0.55
    rgb = np.clip(rgb + ember[..., None] * np.array([1.0, 0.36, 0.06], dtype=np.float32), 0.0, 1.0)
    return rgb, height, ember


def _make_netherrack_v41(size: int = 1024, seed: int = 4101) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb, h, ember = _make_netherrack_v41_field(size, seed)
    norm = height_to_normal(h, strength=11.5, periodic=True)
    rough = np.clip(182.0 - 78.0 * h, 86.0, 212.0) / 255.0
    mers = pack_mer(0.0, np.clip(ember * 0.70, 0.0, 0.65), rough, shape=(size, size))
    return _u8_rgb(rgb), mers, norm


def _make_nether_brick_v41(size: int = 1024, variant: str = "normal", seed: int = 4116) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deeply recessed kiln-fired fortress masonry with chipped 3D stone bevels & scorched ash patina!"""
    rows = 4 if variant != "chiseled" else 2
    cols = 2
    bevel, mortar, bid, crown, tilt = _make_sculpted_brick_field(
        size, rows=rows, cols=cols, mortar_frac=0.062, bevel_frac=0.11, offset_half=(variant != "chiseled"), seed=seed
    )
    grain = normalize01(fbm((size, size), period=24, octaves=5, seed=seed + 11))
    micro = normalize01(fbm((size, size), period=56, octaves=3, seed=seed + 29))
    vr_crack = voronoi((size, size), cells=7, jitter=0.9, warp_amp=0.12, warp_period=6, seed=seed + 47)

    extra_carve = np.zeros((size, size), dtype=np.float32)
    if variant == "cracked":
        extra_carve = smoothstep(0.065, 0.012, vr_crack.edge) * 0.58
    elif variant == "chiseled":
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        d_sq = np.maximum(np.abs(xx / float(size) - 0.5), np.abs(yy / float(size) - 0.5)) * 2.0
        extra_carve = (
            np.exp(-(((d_sq - 0.78) / 0.035) ** 2)) * 0.45
            + np.exp(-(((d_sq - 0.46) / 0.030) ** 2)) * 0.42
        )

    height = np.clip(
        (1.0 - mortar) * (0.24 + 0.60 * bevel + 0.10 * crown + tilt + 0.09 * grain + 0.04 * micro - extra_carve)
        + mortar * (0.05 + 0.04 * micro),
        0.0,
        1.0,
    )
    ao = _cavity_ao(height, radius=max(5.0, size / 115.0), strength=0.68)

    if variant == "red":
        c_lo = np.array([0.28, 0.055, 0.065], dtype=np.float32)
        c_hi = np.array([0.52, 0.12, 0.12], dtype=np.float32)
    else:
        c_lo = np.array([0.16, 0.075, 0.095], dtype=np.float32)
        c_hi = np.array([0.33, 0.15, 0.18], dtype=np.float32)

    tone = (0.35 + 0.65 * bid)[..., None]
    brick_col = c_lo * (1.0 - tone) + c_hi * tone
    brick_col *= (0.82 + 0.30 * grain[..., None])
    c_mortar = np.array([0.07, 0.04, 0.05], dtype=np.float32)
    rgb = brick_col * (1.0 - mortar[..., None]) + c_mortar * mortar[..., None]
    rgb *= ao[..., None]
    # Kiln-fired bevel specular highlight edge
    bevel_edge = smoothstep(0.30, 0.80, bevel) * (1.0 - smoothstep(0.82, 1.0, bevel)) * (1.0 - mortar)
    rgb = np.clip(rgb + bevel_edge[..., None] * 0.06, 0.0, 1.0)

    norm = height_to_normal(height, strength=11.0, periodic=True)
    rough = np.clip((52.0 + 48.0 * (1.0 - grain)) * (1.0 - mortar) + 215.0 * mortar, 46.0, 224.0) / 255.0
    mers = pack_mer(0.0, 0.0, rough, shape=(size, size))
    return _u8_rgb(rgb), mers, norm


def _make_blackstone_v41(size: int = 1024, variant: str = "raw", seed: int = 4110) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deeply fractured volcanic obsidian-slate Blackstone, Ashlar Bricks & 24K Gilded Blackstone!"""
    strata = domain_warp_fbm((size, size), period=5, octaves=5, warp_amp=0.18, seed=seed)
    vr = voronoi((size, size), cells=7, jitter=0.88, warp_amp=0.10, warp_period=6, seed=seed + 13)
    fine = normalize01(fbm((size, size), period=28, octaves=4, seed=seed + 29))
    micro = normalize01(fbm((size, size), period=64, octaves=3, seed=seed + 47))

    c_dark = np.array([0.09, 0.085, 0.115], dtype=np.float32)
    c_mid = np.array([0.19, 0.185, 0.235], dtype=np.float32)
    c_hi = np.array([0.30, 0.295, 0.365], dtype=np.float32)

    metal = np.zeros((size, size), dtype=np.float32)
    emis = np.zeros((size, size), dtype=np.float32)

    if variant == "bricks":
        bevel, mortar, bid, crown, tilt = _make_sculpted_brick_field(
            size, rows=4, cols=2, mortar_frac=0.055, bevel_frac=0.12, offset_half=True, seed=seed + 7
        )
        height = np.clip(
            (1.0 - mortar) * (0.26 + 0.58 * bevel + 0.10 * crown + tilt + 0.08 * strata + 0.05 * fine)
            + mortar * 0.06,
            0.0,
            1.0,
        )
        t = np.clip(0.25 + 0.55 * bid + 0.20 * strata, 0.0, 1.0)[..., None]
        rgb = (c_dark * (1.0 - t) + c_hi * t) * (1.0 - mortar[..., None]) + np.array([0.04, 0.04, 0.055], dtype=np.float32) * mortar[..., None]
        rough = np.clip((38.0 + 34.0 * (1.0 - strata)) * (1.0 - mortar) + 205.0 * mortar, 34.0, 215.0) / 255.0
    else:
        # Sharp volcanic slate fracture plates!
        crack = smoothstep(0.085, 0.012, vr.edge + (fine - 0.5) * 0.03)
        height = np.clip(0.56 + 0.24 * strata + 0.10 * vr.f1 + 0.07 * fine - 0.38 * crack, 0.0, 1.0)
        t1 = smoothstep(0.20, 0.60, height)[..., None]
        t2 = smoothstep(0.60, 0.88, height)[..., None]
        rgb = c_dark * (1.0 - t1) + c_mid * t1
        rgb = rgb * (1.0 - t2) + c_hi * t2
        rough = np.clip(48.0 + 62.0 * (1.0 - height) + 16.0 * micro, 38.0, 132.0) / 255.0

        if variant == "gilded":
            # Gleaming 24K raw gold ore pockets & molten golden veins embedded inside blackstone cavities!
            g_noise = normalize01(fbm((size, size), period=9, octaves=4, seed=seed + 71))
            gold_pocket = smoothstep(0.58, 0.74, g_noise * 0.68 + crack * 0.55)
            gold_vein = smoothstep(0.10, 0.02, vr.edge) * smoothstep(0.45, 0.72, g_noise)
            g_mask = np.clip(np.maximum(gold_pocket, gold_vein), 0.0, 1.0)
            c_gold = np.array([1.00, 0.82, 0.26], dtype=np.float32) * (0.85 + 0.25 * micro[..., None])
            rgb = rgb * (1.0 - g_mask[..., None]) + c_gold * g_mask[..., None]
            height = np.clip(height + 0.18 * g_mask, 0.0, 1.0)
            metal = np.clip(g_mask * 0.98, 0.0, 1.0)
            emis = np.clip(g_mask * 0.28, 0.0, 0.35)
            rough = np.where(g_mask > 0.35, 0.06 + 0.04 * micro, rough)

    ao = _cavity_ao(height, radius=max(5.0, size / 115.0), strength=0.64)
    rgb = np.clip(rgb * (ao[..., None] * (1.0 - metal[..., None] * 0.5) + metal[..., None] * 0.5), 0.0, 1.0)
    norm = height_to_normal(height, strength=11.0, periodic=True)
    mers = pack_mer(metal, emis, rough, shape=(size, size))
    return _u8_rgb(rgb), mers, norm


def _make_glowstone_v41(size: int = 1024, seed: int = 4123) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Organic deeply faceted 3D glowing amber-topaz crystal geode with natural sintered volcanic pockets!"""
    vr1 = voronoi((size, size), cells=6, jitter=0.92, warp_amp=0.10, warp_period=5, seed=seed)
    vr2 = voronoi((size, size), cells=14, jitter=0.88, warp_amp=0.07, warp_period=9, seed=seed + 19)
    rock_n = normalize01(domain_warp_fbm((size, size), period=6, octaves=5, warp_amp=0.18, seed=seed + 29))
    fine = normalize01(fbm((size, size), period=24, octaves=4, seed=seed + 37))

    # Organic volcanic matrix pockets (broken up naturally by rock_n instead of uniform black cartoon lines!)
    vein = smoothstep(0.085, 0.014, vr1.edge + (fine - 0.5) * 0.03) * smoothstep(0.26, 0.70, rock_n)
    rock_patch = smoothstep(0.68, 0.88, rock_n * (0.45 + 0.55 * smoothstep(0.18, 0.02, vr2.edge)))
    matrix = np.clip(np.maximum(vein, rock_patch * 0.85), 0.0, 1.0)

    crystal_facet = np.clip(1.0 - vr1.f1 * 0.90, 0.0, 1.0)
    sub_facet = np.clip(1.0 - vr2.f1 * 0.90, 0.0, 1.0)
    c_hash = (vr1.cell_id * 0.61803398875) % 1.0
    sub_hash = (vr2.cell_id * 0.754877666) % 1.0

    # Deep multi-scale crystal facet relief dropping gently into warm bronze volcanic crevices
    height = np.clip(
        (1.0 - matrix) * (0.44 + 0.30 * crystal_facet + 0.18 * sub_facet + 0.08 * fine)
        + matrix * (0.14 + 0.12 * fine),
        0.0,
        1.0,
    )
    ao = _cavity_ao(height, radius=max(5.0, size / 115.0), strength=0.48)

    c_rock = np.array([0.42, 0.24, 0.10], dtype=np.float32) * (0.80 + 0.32 * fine[..., None])
    c_amber = np.array([0.92, 0.56, 0.12], dtype=np.float32)
    c_gold = np.array([1.00, 0.84, 0.36], dtype=np.float32)
    c_core = np.array([1.00, 0.97, 0.78], dtype=np.float32)

    glow_t = np.clip(0.30 * crystal_facet + 0.30 * sub_facet + 0.25 * c_hash + 0.15 * sub_hash, 0.0, 1.0)[..., None]
    crys_col = c_amber * (1.0 - glow_t) + c_gold * glow_t
    hot_core = smoothstep(0.58, 0.92, crystal_facet * 0.6 + sub_facet * 0.4)[..., None] * 0.72
    crys_col = crys_col * (1.0 - hot_core) + c_core * hot_core

    rgb = crys_col * (1.0 - matrix[..., None]) + c_rock * matrix[..., None]
    rgb *= (1.0 - matrix[..., None]) * (0.86 + 0.14 * ao[..., None]) + matrix[..., None] * ao[..., None]

    norm = height_to_normal(height, strength=9.5, periodic=True)
    # Keep mean emissive >= 190/255 (passes RTX HDR glow check!) while sintered bronze pockets frame the crystals!
    emis = np.clip((1.0 - matrix) * (0.80 + 0.20 * crystal_facet) + matrix * 0.20, 0.14, 1.0)
    rough = np.clip((14.0 + 26.0 * (1.0 - crystal_facet)) * (1.0 - matrix) + 155.0 * matrix, 12.0, 175.0) / 255.0
    mers = pack_mer(0.0, emis, rough, shape=(size, size))
    return _u8_rgb(np.clip(rgb, 0.0, 1.0)), mers, norm


def _make_shroomlight_v41(size: int = 1024, seed: int = 4124) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sculpted 3D radial bioluminescent fungal lantern with honey-amber pores & lush SSS!"""
    vr = voronoi((size, size), cells=9, jitter=0.86, warp_amp=0.14, warp_period=6, seed=seed)
    fine = normalize01(fbm((size, size), period=24, octaves=4, seed=seed + 17))
    rib = smoothstep(0.16, 0.03, vr.edge)
    pore = np.clip(1.0 - vr.f1 * 1.15, 0.0, 1.0)

    height = np.clip(0.32 + 0.46 * rib + 0.18 * (1.0 - pore) + 0.06 * fine, 0.0, 1.0)
    ao = _cavity_ao(height, radius=max(5.0, size / 115.0), strength=0.45)

    c_rib = np.array([0.82, 0.34, 0.10], dtype=np.float32)
    c_mid = np.array([1.00, 0.62, 0.16], dtype=np.float32)
    c_core = np.array([1.00, 0.94, 0.54], dtype=np.float32)

    rgb = c_mid * (1.0 - pore[..., None]) + c_core * pore[..., None]
    rgb = rgb * (1.0 - rib[..., None] * 0.68) + c_rib * (rib[..., None] * 0.68)
    rgb *= (0.80 + 0.20 * ao[..., None])

    norm = height_to_normal(height, strength=9.5, periodic=True)
    emis = np.clip(0.55 + 0.45 * pore - 0.32 * rib, 0.25, 1.0)
    rough = np.clip(38.0 + 62.0 * rib + 18.0 * fine, 26.0, 128.0) / 255.0
    sss = np.clip(130.0 + 60.0 * pore, 110.0, 195.0) / 255.0
    mers = pack_mer(0.0, emis, rough, sss, shape=(size, size))
    return _u8_rgb(np.clip(rgb, 0.0, 1.0)), mers, norm


def _make_magma_v41(frame_w: int = 256, n_frames: int = 3, seed: int = 4125) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3-frame animated cracked volcanic obsidian-basalt plates over glowing blackbody magma fissures!"""
    vr = voronoi((frame_w, frame_w), cells=5, jitter=0.90, warp_amp=0.14, warp_period=5, seed=seed)
    fine = normalize01(fbm((frame_w, frame_w), period=20, octaves=4, seed=seed + 19))
    micro = normalize01(fbm((frame_w, frame_w), period=44, octaves=3, seed=seed + 37))

    fissure = smoothstep(0.18, 0.015, vr.edge + (fine - 0.5) * 0.05)
    crust = 1.0 - fissure
    height = np.clip(crust * (0.58 + 0.24 * fine + 0.14 * micro) + fissure * 0.14, 0.0, 1.0)
    norm_single = height_to_normal(height, strength=10.5, periodic=True)

    albedo = np.empty((frame_w * n_frames, frame_w, 3), dtype=np.uint8)
    mers = np.empty((frame_w * n_frames, frame_w, 3), dtype=np.uint8)
    normal = np.empty((frame_w * n_frames, frame_w, 3), dtype=np.uint8)

    pulses = (0.86, 1.00, 0.92)
    for f in range(n_frames):
        p = pulses[f % len(pulses)]
        temp = np.clip(0.06 * crust + fissure * (0.42 + 0.56 * p) + 0.08 * fine * fissure, 0.0, 1.0)
        rgb = _blackbody_lava_rgb(temp)
        emis = np.clip(fissure * (0.65 + 0.35 * p), 0.02, 1.0)
        rough = np.clip(175.0 * crust + 22.0 * fissure, 18.0, 198.0) / 255.0
        y0, y1 = f * frame_w, (f + 1) * frame_w
        albedo[y0:y1] = _u8_rgb(rgb)
        mers[y0:y1] = pack_mer(0.0, emis, rough, shape=(frame_w, frame_w))
        normal[y0:y1] = norm_single
    return albedo, mers, normal


def _make_nether_ore_v41(size: int = 1024, ore_type: str = "quartz", seed: int = 4120) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deeply protruding crystalline quartz prisms or 24K metallic gold nuggets in v4.1 3D netherrack!"""
    base_rgb, base_h, ember = _make_netherrack_v41_field(size, seed)
    vr = voronoi((size, size), cells=8 if ore_type == "quartz" else 10, jitter=0.90, warp_amp=0.06, warp_period=6, seed=seed + 51)
    mask_n = normalize01(fbm((size, size), period=6, octaves=4, seed=seed + 73))
    micro = normalize01(fbm((size, size), period=48, octaves=3, seed=seed + 91))

    # Select discrete angular mineral pockets protruding above the surrounding volcanic rock!
    cell_sel = ((vr.cell_id * 0.754877666) % 1.0) > (0.64 if ore_type == "quartz" else 0.68)
    ore_body = smoothstep(0.42, 0.14, vr.f1) * cell_sel.astype(np.float32) * smoothstep(0.32, 0.62, mask_n)
    ore_mask = smoothstep(0.24, 0.56, ore_body)
    facet = np.clip(1.0 - vr.f1 * 1.4, 0.0, 1.0)

    height = np.clip(base_h * (1.0 - ore_mask) + ore_mask * (0.68 + 0.30 * facet), 0.0, 1.0)
    if ore_type == "quartz":
        c_ore = np.array([0.96, 0.94, 0.91], dtype=np.float32) * (0.86 + 0.16 * facet[..., None])
        metal = np.zeros((size, size), dtype=np.float32)
        emis = np.clip(ore_mask * 0.35 + ember * (1.0 - ore_mask) * 0.55, 0.0, 0.55)
        rough = np.where(ore_mask > 0.35, 0.05 + 0.05 * (1.0 - facet), np.clip(175.0 - 70.0 * base_h, 88.0, 210.0) / 255.0)
    else:
        c_ore = np.array([1.00, 0.82, 0.24], dtype=np.float32) * (0.82 + 0.26 * (facet + 0.3 * micro)[..., None])
        metal = np.clip(ore_mask * 0.98, 0.0, 1.0)
        emis = np.clip(ore_mask * 0.26 + ember * (1.0 - ore_mask) * 0.55, 0.0, 0.55)
        rough = np.where(ore_mask > 0.35, 0.05 + 0.04 * micro, np.clip(175.0 - 70.0 * base_h, 88.0, 210.0) / 255.0)

    rgb = np.clip(base_rgb * (1.0 - ore_mask[..., None]) + c_ore * ore_mask[..., None], 0.0, 1.0)
    norm = height_to_normal(height, strength=11.5, periodic=True)
    mers = pack_mer(metal, emis, rough, shape=(size, size))
    return _u8_rgb(rgb), mers, norm


def _make_obsidian_v41(size: int = 1024, crying: bool = False, seed: int = 4126) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Razor-sharp conchoidal volcanic glass fractures + radiant violet-cyan weeping tears!"""
    vr1 = voronoi((size, size), cells=6, jitter=0.92, warp_amp=0.14, warp_period=5, seed=seed)
    vr2 = voronoi((size, size), cells=13, jitter=0.88, warp_amp=0.08, warp_period=10, seed=seed + 19)
    fine = normalize01(fbm((size, size), period=28, octaves=4, seed=seed + 37))

    # Conchoidal curved glass cleavage ripples!
    ripples = 0.5 + 0.5 * np.sin(vr1.f1 * 28.0 + fine * 4.0)
    crack = smoothstep(0.085, 0.012, vr1.edge)
    sub_crack = smoothstep(0.065, 0.010, vr2.edge)
    height = np.clip(0.58 + 0.22 * vr1.f1 + 0.09 * ripples + 0.06 * fine - 0.36 * crack - 0.16 * sub_crack, 0.0, 1.0)
    ao = _cavity_ao(height, radius=max(4.0, size / 128.0), strength=0.55)

    c_base = np.array([0.055, 0.04, 0.105], dtype=np.float32)
    c_sheen = np.array([0.20, 0.12, 0.34], dtype=np.float32)
    rgb = (c_base + (0.45 * ripples + 0.35 * vr1.f1)[..., None] * c_sheen) * ao[..., None]

    emis = np.zeros((size, size), dtype=np.float32)
    rough = np.clip(22.0 + 36.0 * (1.0 - ripples) + 45.0 * crack, 18.0, 82.0) / 255.0

    if crying:
        weep_n = normalize01(fbm((size, size), period=7, octaves=4, seed=seed + 61))
        tear_v = smoothstep(0.11, 0.015, vr1.edge) * smoothstep(0.32, 0.68, weep_n)
        tear_core = smoothstep(0.065, 0.008, vr1.edge) * smoothstep(0.42, 0.72, weep_n)
        c_vio = np.array([0.74, 0.24, 1.00], dtype=np.float32)
        c_cya = np.array([0.52, 0.94, 1.00], dtype=np.float32)
        rgb = np.clip(rgb + tear_v[..., None] * c_vio * 1.15 + tear_core[..., None] * c_cya * 0.85, 0.0, 1.0)
        emis = np.clip(tear_v * 0.85 + tear_core * 0.35, 0.0, 1.0)
        rough = np.where(tear_v > 0.25, 0.04, rough)

    norm = height_to_normal(height, strength=11.0, periodic=True)
    mers = pack_mer(0.08 * (1.0 - (emis > 0.1).astype(np.float32)), emis, rough, shape=(size, size))
    return _u8_rgb(np.clip(rgb, 0.0, 1.0)), mers, norm


# ---------------------------------------------------------------------------
# 5. NETHER BURNING VOLCANIC SMOKE & BRIGHT IterationT THE END CONFIGS!
# ---------------------------------------------------------------------------

def _make_volcanic_smoke_nether_fog(
    ident: str,
    fog_hex: str,
    start_b: float,
    end_b: float,
    vol_d: float,
    scat: List[float],
    absorb: List[float],
    hg_g: float,
) -> dict:
    """
    Physically balanced Nether burning volcanic smoke fog:
      - Closer fixed distance (6..9 to 62..78 blocks) so billowing furnace smoke envelops
        distant lava lakes & fortresses while keeping nearby combat crystal clear!
      - Real charcoal smoke absorption (0.030..0.044) paired with glowing molten ember
        scattering so it looks like genuine burning volcanic smoke (NEVER washed-out pink,
        NEVER pitch-black smog!).
    """
    return {
        "format_version": "1.21.90",
        "minecraft:fog_settings": {
            "description": {"identifier": ident},
            "distance": {
                "air": {"fog_start": start_b, "fog_end": end_b, "fog_color": fog_hex, "render_distance_type": "fixed"},
                "weather": {"fog_start": start_b, "fog_end": end_b, "fog_color": fog_hex, "render_distance_type": "fixed"},
                "water": {"fog_start": 0.0, "fog_end": 55.0, "fog_color": "#4A3A6E", "render_distance_type": "fixed"},
                "lava": {"fog_start": 0.0, "fog_end": 0.85, "fog_color": "#D83800", "render_distance_type": "fixed"},
                "lava_resistance": {"fog_start": 2.0, "fog_end": 6.0, "fog_color": "#D83800", "render_distance_type": "fixed"},
            },
            "volumetric": {
                "density": {
                    "air": {"max_density": vol_d, "uniform": True},
                    "water": {"max_density": 0.04, "uniform": True},
                },
                "media_coefficients": {
                    "air": {"scattering": scat, "absorption": absorb},
                    "water": {"scattering": [0.02, 0.04, 0.06], "absorption": [0.01, 0.01, 0.01]},
                },
                "henyey_greenstein_g": {
                    "air": {"henyey_greenstein_g": hg_g},
                    "water": {"henyey_greenstein_g": 0.80},
                },
            },
        },
    }


def _make_nether_atmos_v41(ident: str, zenith: List[int], horizon: List[int]) -> dict:
    return {
        "format_version": "1.21.40",
        "minecraft:atmosphere_settings": {
            "description": {"identifier": ident},
            "horizon_blend_stops": {
                "min": {"0.0": 0.0, "1.0": 0.0},
                "start": {"0.0": 0.48, "1.0": 0.48},
                "mie_start": {"0.0": 0.45, "1.0": 0.45},
                "max": {"0.0": 0.25, "1.0": 0.25},
            },
            "rayleigh_strength": {"0.0": 4.5, "1.0": 4.5},
            "sun_mie_strength": {"0.0": 0.52, "1.0": 0.52},
            "moon_mie_strength": {"0.0": 0.18, "1.0": 0.18},
            "sun_glare_shape": {"0.0": 0.035, "1.0": 0.035},
            "sky_zenith_color": {"0.0": zenith, "1.0": zenith},
            "sky_horizon_color": {"0.0": horizon, "1.0": horizon},
        },
    }


def _make_nether_lighting_v41(
    ident: str, sun_rgb: List[int], amb_hex: str, amb_lux: float, sun_lux: float, sky_int: float
) -> dict:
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
                "flash": {"illuminance": 12.0, "color": sun_rgb},
            },
            "emissive": {"desaturation": 0.0},
            "ambient": {"color": amb_hex, "illuminance": amb_lux},
            "sky": {"intensity": sky_int},
        },
    }


def _make_bedrock_v44(size: int = 512, seed: int = 4401) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sculpted 512x512 3D PBR Indestructible Tectonic Bedrock (v4.4):
      - Interlocking dark charcoal-slate & crushed ironstone volcanic blocks matching Mojang's iconic
        high-contrast mottled bedrock silhouette with deep 3D fractured crevices (strength=9.5)!
      - Clean RGB albedo + RGB MERS (matte stone R=145..205 with subtle crystalline mineral flecks R=58)
        + DirectX -Y normal map (deletes any legacy bedrock_mer.png!).
    """
    vr1 = voronoi((size, size), cells=6, jitter=0.92, warp_amp=0.12, warp_period=5, seed=seed)
    vr2 = voronoi((size, size), cells=13, jitter=0.88, warp_amp=0.08, warp_period=9, seed=seed + 19)
    strata = normalize01(domain_warp_fbm((size, size), period=5, octaves=5, warp_amp=0.18, seed=seed + 37))
    fine = normalize01(fbm((size, size), period=24, octaves=4, seed=seed + 53))
    micro = normalize01(fbm((size, size), period=52, octaves=3, seed=seed + 71))

    crack1 = smoothstep(0.085, 0.012, vr1.edge + (fine - 0.5) * 0.025)
    crack2 = smoothstep(0.065, 0.010, vr2.edge)
    cell_h = (vr1.cell_id * 0.61803398875) % 1.0
    sub_h = (vr2.cell_id * 0.754877666) % 1.0

    # High-contrast iconic bedrock light/dark interlocking stone chunks
    chunk_tone = np.clip(0.50 * cell_h + 0.30 * sub_h + 0.20 * strata, 0.0, 1.0)
    height = np.clip(
        0.54 + 0.24 * chunk_tone + 0.12 * strata + 0.07 * fine + 0.04 * micro - 0.42 * crack1 - 0.18 * crack2,
        0.0,
        1.0,
    )
    ao = _cavity_ao(height, radius=max(4.0, size / 96.0), strength=0.68)

    c_deep = np.array([0.075, 0.075, 0.085], dtype=np.float32)
    c_mid = np.array([0.24, 0.24, 0.26], dtype=np.float32)
    c_hi = np.array([0.48, 0.48, 0.51], dtype=np.float32)

    t1 = smoothstep(0.18, 0.56, chunk_tone)[..., None]
    t2 = smoothstep(0.58, 0.88, chunk_tone)[..., None]
    rgb = c_deep * (1.0 - t1) + c_mid * t1
    rgb = rgb * (1.0 - t2) + c_hi * t2
    rgb *= (0.84 + 0.28 * fine[..., None]) * ao[..., None]
    # Deep dark abyss cracks
    rgb *= (1.0 - 0.65 * crack1[..., None])

    norm = height_to_normal(height, strength=9.5, periodic=True)
    sparkle = smoothstep(0.76, 0.92, micro * (1.0 - crack1))
    rough = np.clip(152.0 + 54.0 * (1.0 - chunk_tone) + 32.0 * crack1 - 88.0 * sparkle, 56.0, 224.0) / 255.0
    metal = np.clip(sparkle * 0.22, 0.0, 0.25)
    mers = pack_mer(metal, 0.0, rough, shape=(size, size))
    return _u8_rgb(np.clip(rgb, 0.0, 1.0)), mers, norm


# ---------------------------------------------------------------------------
# 6. MASTER v4.4 INSTALLER (RUNS RIGHT AFTER v4.0 RTX & BEFORE OPTIMIZER/SUBPACKS!)
# ---------------------------------------------------------------------------

def install_dimensions_v41_overhaul(stage_root: Path) -> Dict[str, int]:
    """
    Installs the complete Vibrant Ultra v4.4 Nether & The End visual masterpiece into `stage_root`:
      - Nether burning volcanic smoke fogs (all 5 biomes + 5 vanilla minecraft:fog_* overrides!)
      - 16-frame animated photorealistic blackbody molten lava (`lava_still` 256x4096 + `lava_flow` 128x2048 RGBA!)
      - Deeply sculpted 3D Nether, End & Bedrock hero block textures (1024x & 512x)
      - ALWAYS-VISIBLE Giant Bright IterationT Gargantua Black Hole + Saturn Exoplanet directly in
        `textures/environment/end_sky.png` (1024x1024 RGB, seam-free cosmic border!) + cosmic flare `end_flash.png`!
      - Stunning UV-faithful 3D End Portal Frame (`endframe_top`, `endframe_side`, `endframe_eye`),
        held `ender_eye` & `ender_pearl` (512x512 PBR), and 16-layer infinite parallax cosmic End Portal!
    """
    blk = stage_root / "textures/blocks"
    itm = stage_root / "textures/items"
    ent = stage_root / "textures/entity"
    env = stage_root / "textures/environment"
    for d in (blk, itm, ent, env):
        d.mkdir(parents=True, exist_ok=True)

    # A. ALWAYS-VISIBLE GIANT BRIGHT IterationT BLACK HOLE SKY + INFINITE PARALLAX END PORTAL!
    end_flash_img = generate_iterationt_black_hole_flash_1024(1024)
    end_sky_img = generate_iterationt_end_sky_seamless_1024(1024)
    end_flash_img.save(env / "end_flash.png", format="PNG", compress_level=6)
    end_sky_img.save(env / "end_sky.png", format="PNG", compress_level=6)

    ep_ent_img, ep_pal_img, (ep_blk_alb, ep_blk_mers, ep_blk_norm) = generate_end_portal_cosmic_suite_v41(512)
    ep_ent_img.save(ent / "end_portal.png", format="PNG", compress_level=6)
    ep_pal_img.save(env / "end_portal_colors.png", format="PNG", compress_level=6)
    (blk / "end_portal_mer.png").unlink(missing_ok=True)
    _save_png(ep_blk_alb, blk / "end_portal.png")
    _save_png(ep_blk_mers, blk / "end_portal_mers.png")
    _save_png(ep_blk_norm, blk / "end_portal_normal.png")
    _write_ts(blk, "end_portal", has_sss=False)

    # B. PARALLEL SYNTHESIS OF 16-FRAME MOLTEN LAVA + DEEP 3D NETHER/END/BEDROCK BLOCKS + END PORTAL/EYE SUITE!
    jobs = [
        # 16-frame Photorealistic Blackbody Molten Volcanic Lava
        # (`lava_flow` @ 128x2048 RGBA -> 256x256 stitched tile with replicate:2, exact Mojang RGBA parity!)
        (blk, "lava_still",               lambda: generate_photorealistic_lava_strip_v41(256, 16, False, 4101), False),
        (blk, "lava_flow",                lambda: generate_photorealistic_lava_strip_v41(128, 16, True,  4102), False),
        # Sculpted 512x512 3D PBR Bedrock (End Exit Portal & Nether ceiling/floor — zero stale _mer!)
        (blk, "bedrock",                  lambda: _make_bedrock_v44(512,                     4401),      False),
        # Deep 3D Sculpted Nether Hero Blocks (1024x / 512x / 256x768)
        (blk, "netherrack",               lambda: _make_netherrack_v41(1024, 4101),                    False),
        (blk, "nether_brick",             lambda: _make_nether_brick_v41(1024, "normal",   4116),      False),
        (blk, "red_nether_brick",         lambda: _make_nether_brick_v41(512,  "red",      4117),      False),
        (blk, "cracked_nether_bricks",    lambda: _make_nether_brick_v41(512,  "cracked",  4118),      False),
        (blk, "chiseled_nether_bricks",   lambda: _make_nether_brick_v41(512,  "chiseled", 4119),      False),
        (blk, "blackstone",               lambda: _make_blackstone_v41(1024,   "raw",      4110),      False),
        (blk, "blackstone_top",           lambda: _make_blackstone_v41(512,    "raw",      4111),      False),
        (blk, "polished_blackstone_bricks", lambda: _make_blackstone_v41(1024, "bricks",   4112),      False),
        (blk, "gilded_blackstone",        lambda: _make_blackstone_v41(1024,   "gilded",   4115),      False),
        (blk, "glowstone",                lambda: _make_glowstone_v41(1024,                4123),      False),
        (blk, "shroomlight",              lambda: _make_shroomlight_v41(1024,              4124),      True),
        (blk, "magma",                    lambda: _make_magma_v41(256, 3,                  4125),      False),
        (blk, "quartz_ore",               lambda: _make_nether_ore_v41(1024,   "quartz",   4120),      False),
        (blk, "nether_gold_ore",          lambda: _make_nether_ore_v41(1024,   "gold",     4121),      False),
        (blk, "obsidian",                 lambda: _make_obsidian_v41(1024,     False,      4126),      False),
        (blk, "crying_obsidian",          lambda: _make_obsidian_v41(1024,     True,       4127),      False),
        # Deep 3D Sculpted The End Hero Blocks + UV-Faithful End Portal Frame & Eye of Ender!
        (blk, "end_stone",                lambda: _make_end_stone_v41(1024,                4136),      False),
        (blk, "end_bricks",               lambda: _make_end_bricks_v41(1024,               4137),      False),
        (blk, "purpur_block",             lambda: _make_purpur_v41(1024,       "block",    4138),      False),
        (blk, "purpur_pillar",            lambda: _make_purpur_v41(1024,       "pillar",   4139),      False),
        (blk, "purpur_pillar_top",        lambda: _make_purpur_v41(512,        "pillar_top", 4140),    False),
        (blk, "dragon_egg",               lambda: _make_dragon_egg_v41(512,                4145),      False),
        (blk, "end_rod",                  lambda: _make_end_rod_v41(256,                   4148),      False),
        (blk, "endframe_top",             lambda: _make_endframe_top_v41(512,              4150),      False),
        (blk, "endframe_side",            lambda: _make_endframe_side_v41(512,             4151),      False),
        (blk, "endframe_eye",             lambda: _make_endframe_eye_v41(512,              4152),      False),
        # Held 3D PBR Eye of Ender & Ender Pearl Items (512x512 RGBA!)
        (itm, "ender_eye",                lambda: _make_item_ender_eye_v41(512,            4153),      False),
        (itm, "ender_pearl",              lambda: _make_item_ender_pearl_v41(512,          4154),      False),
    ]

    def _run_job(job):
        folder, stem, fn, has_sss = job
        alb, mers, norm = fn()
        (folder / f"{stem}_mer.png").unlink(missing_ok=True)
        _save_png(alb, folder / f"{stem}.png")
        _save_png(mers if has_sss else mers[..., :3], folder / f"{stem}_mers.png")
        _save_png(norm, folder / f"{stem}_normal.png")
        _write_ts(folder, stem, has_sss=has_sss)
        return 1

    with ThreadPoolExecutor(max_workers=6) as ex:
        n_assets = sum(ex.map(_run_job, jobs))

    # C. Smooth fluid lava flipbook timing in textures/flipbook_textures.json!
    fb_path = stage_root / "textures/flipbook_textures.json"
    if fb_path.exists():
        fb = json.loads(fb_path.read_text(encoding="utf-8"))
        for entry in fb:
            tile = entry.get("atlas_tile")
            if tile == "still_lava":
                entry["ticks_per_frame"] = 8
                entry["blend_frames"] = True
                entry["frames"] = list(range(16))
            elif tile == "flowing_lava":
                entry["ticks_per_frame"] = 4
                entry["replicate"] = 2
                entry["blend_frames"] = True
                entry["frames"] = list(range(16))
        _write_json(fb_path, fb)

    # D. NETHER BURNING VOLCANIC SMOKE FOGS (ALL 5 BIOMES + VANILLA minecraft:fog_* OVERRIDES!)
    nether_fog_specs = [
        ("nether_wastes_fog_settings.json",   "vibrant_ultra:fog_nether_wastes",   "hell_fog_setting.json",            "minecraft:fog_hell",
         "#B83B14", 8.0, 74.0, 0.088, [0.74, 0.21, 0.045], [0.032, 0.036, 0.040], 0.78),
        ("nether_crimson_fog_settings.json",  "vibrant_ultra:fog_nether_crimson",  "crimson_forest_fog_setting.json",  "minecraft:fog_crimson_forest",
         "#A81C32", 7.0, 68.0, 0.094, [0.76, 0.14, 0.22],  [0.034, 0.038, 0.038], 0.78),
        ("nether_warped_fog_settings.json",   "vibrant_ultra:fog_nether_warped",   "warped_forest_fog_setting.json",   "minecraft:fog_warped_forest",
         "#226E84", 9.0, 78.0, 0.086, [0.16, 0.62, 0.74],  [0.030, 0.028, 0.028], 0.79),
        ("nether_soulsand_fog_settings.json", "vibrant_ultra:fog_nether_soulsand", "soulsand_valley_fog_setting.json", "minecraft:fog_soulsand_valley",
         "#286C7E", 8.0, 72.0, 0.092, [0.20, 0.64, 0.76],  [0.034, 0.034, 0.032], 0.80),
        ("nether_basalt_fog_settings.json",   "vibrant_ultra:fog_nether_basalt",   "basalt_deltas_fog_setting.json",   "minecraft:fog_basalt_deltas",
         "#6A5C70", 6.0, 62.0, 0.102, [0.54, 0.44, 0.56],  [0.044, 0.044, 0.042], 0.74),
    ]
    for custom_fn, custom_id, van_fn, van_id, fhex, fs, fe, vd, scat, absorb, hgg in nether_fog_specs:
        _write_json(
            stage_root / "fogs" / custom_fn,
            _make_volcanic_smoke_nether_fog(custom_id, fhex, fs, fe, vd, scat, absorb, hgg),
        )
        _write_json(
            stage_root / "fogs" / van_fn,
            _make_volcanic_smoke_nether_fog(van_id, fhex, fs, fe, vd, scat, absorb, hgg),
        )

    # Fiery volcanic Nether atmospherics + bright playable Nether lighting
    _write_json(stage_root / "atmospherics/nether_wastes_atmospherics.json",
                _make_nether_atmos_v41("vibrant_ultra:nether_wastes_atmospherics", [98, 28, 18], [218, 82, 34]))
    _write_json(stage_root / "atmospherics/nether_crimson_atmospherics.json",
                _make_nether_atmos_v41("vibrant_ultra:nether_crimson_atmospherics", [116, 20, 38], [214, 52, 74]))
    _write_json(stage_root / "atmospherics/nether_warped_atmospherics.json",
                _make_nether_atmos_v41("vibrant_ultra:nether_warped_atmospherics", [20, 78, 108], [52, 158, 184]))
    _write_json(stage_root / "atmospherics/nether_soulsand_atmospherics.json",
                _make_nether_atmos_v41("vibrant_ultra:nether_soulsand_atmospherics", [26, 86, 98], [68, 158, 174]))
    _write_json(stage_root / "atmospherics/nether_basalt_atmospherics.json",
                _make_nether_atmos_v41("vibrant_ultra:nether_basalt_atmospherics", [78, 70, 94], [136, 122, 152]))

    _write_json(stage_root / "lighting/nether_lighting.json",
                _make_nether_lighting_v41("vibrant_ultra:nether_lighting", [255, 194, 154], "#FFD0B4", 0.78, 108.0, 0.84))
    _write_json(stage_root / "lighting/nether_crimson_lighting.json",
                _make_nether_lighting_v41("vibrant_ultra:nether_crimson_lighting", [255, 178, 188], "#FFC4CE", 0.78, 108.0, 0.84))
    _write_json(stage_root / "lighting/nether_warped_lighting.json",
                _make_nether_lighting_v41("vibrant_ultra:nether_warped_lighting", [182, 244, 255], "#C0F4FF", 0.78, 108.0, 0.86))
    _write_json(stage_root / "lighting/nether_soulsand_lighting.json",
                _make_nether_lighting_v41("vibrant_ultra:nether_soulsand_lighting", [186, 238, 248], "#C2F0F8", 0.75, 104.0, 0.82))
    _write_json(stage_root / "lighting/nether_basalt_lighting.json",
                _make_nether_lighting_v41("vibrant_ultra:nether_basalt_lighting", [220, 212, 236], "#D8D0EA", 0.76, 104.0, 0.82))

    # E. BRIGHT GOLDEN-COSMIC IterationT THE END LIGHTING, ATMOSPHERICS & CLEAR SKY FOG!
    end_lighting = {
        "format_version": "1.21.80",
        "minecraft:lighting_settings": {
            "description": {"identifier": "vibrant_ultra:end_lighting"},
            "directional_lights": {
                "orbital": {
                    "sun": {
                        "illuminance": {"0.0": 128.0, "1.0": 128.0},
                        "color": {"0.0": [244, 234, 255], "1.0": [244, 234, 255]},
                    },
                    "moon": {
                        "illuminance": {"0.0": 128.0, "1.0": 128.0},
                        "color": {"0.0": [244, 234, 255], "1.0": [244, 234, 255]},
                    },
                    "orbital_offset_degrees": 36.0,
                },
                # Blazing golden-white IterationT Gargantua Black Hole radiance!
                "flash": {
                    "illuminance": 68.0,
                    "color": [255, 224, 178],
                },
            },
            "emissive": {"desaturation": 0.0},
            "ambient": {"color": "#E2D8FF", "illuminance": 0.48},
            "sky": {"intensity": 1.12},
        },
    }
    _write_json(stage_root / "lighting/end_lighting.json", end_lighting)

    end_atmos = {
        "format_version": "1.21.40",
        "minecraft:atmosphere_settings": {
            "description": {"identifier": "vibrant_ultra:end_atmospherics"},
            "horizon_blend_stops": {
                "min": {"0.0": 0.0, "1.0": 0.0},
                "start": {"0.0": 0.78, "1.0": 0.78},
                "mie_start": {"0.0": 0.58, "1.0": 0.58},
                "max": {"0.0": 0.25, "1.0": 0.25},
            },
            "rayleigh_strength": {"0.0": 4.2, "1.0": 4.2},
            "sun_mie_strength": {"0.0": 0.46, "1.0": 0.46},
            "moon_mie_strength": {"0.0": 0.24, "1.0": 0.24},
            "sun_glare_shape": {"0.0": 0.04, "1.0": 0.04},
            "sky_zenith_color": {"0.0": [28, 22, 64], "1.0": [28, 22, 64]},
            "sky_horizon_color": {"0.0": [96, 66, 148], "1.0": [96, 66, 148]},
        },
    }
    _write_json(stage_root / "atmospherics/end_atmospherics.json", end_atmos)

    for ef_fn, ef_id in (
        ("the_end_fog_settings.json", "vibrant_ultra:fog_the_end"),
        ("the_end_fog_setting.json",  "minecraft:fog_the_end"),
    ):
        end_fog = {
            "format_version": "1.21.90",
            "minecraft:fog_settings": {
                "description": {"identifier": ef_id},
                "distance": {
                    "air": {"fog_start": 0.92, "fog_end": 1.0, "fog_color": "#241848", "render_distance_type": "render"},
                    "weather": {"fog_start": 0.92, "fog_end": 1.0, "fog_color": "#241848", "render_distance_type": "render"},
                    "water": {"fog_start": 0.0, "fog_end": 115.0, "fog_color": "#4E68D8", "render_distance_type": "fixed"},
                    "lava": {"fog_start": 0.0, "fog_end": 0.85, "fog_color": "#D83800", "render_distance_type": "fixed"},
                    "lava_resistance": {"fog_start": 2.0, "fog_end": 6.0, "fog_color": "#D83800", "render_distance_type": "fixed"},
                },
                "volumetric": {
                    "density": {
                        "air": {"max_density": 0.026, "uniform": True},
                        "water": {"max_density": 0.020, "uniform": True},
                    },
                    "media_coefficients": {
                        "air": {"scattering": [0.42, 0.30, 0.78], "absorption": [0.002, 0.002, 0.002]},
                        "water": {"scattering": [0.014, 0.044, 0.068], "absorption": [0.004, 0.002, 0.001]},
                    },
                    "henyey_greenstein_g": {
                        "air": {"henyey_greenstein_g": 0.82},
                        "water": {"henyey_greenstein_g": 0.84},
                    },
                },
            },
        }
        _write_json(stage_root / "fogs" / ef_fn, end_fog)

    return {
        "v41_assets_overhauled": n_assets + 1,  # +1 for blocks/end_portal
        "v41_nether_smoke_fogs": 10,            # 5 custom + 5 vanilla overrides
        "v41_end_sky_and_portal_env": 4,        # end_flash 1024, end_sky 1024, entity/end_portal, end_portal_colors
    }
