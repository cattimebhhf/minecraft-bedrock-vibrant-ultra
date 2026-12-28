"""
build_1024_3d_realism.py - Builds VibrantUltra_1024_3D_Realism.mcpack (v3.5 Sway, 1024 Gear, Java Nether & Galaxy End):
Engineered specifically for high-end Android phones delivering TRUE 1024x1024 3D PBR + ALL v3.5 upgrades:

  1. BALANCED LIGHTER FOG & ULTRA-CLEAR LATE-MORNING TO NOON SKY:
     - Trimmed Overworld volumetric density (~35% lighter) + pushed distance fog_start far back (0.46..0.65)
     - Tightened midday sun Mie glare (0.85 -> 0.14, sun_glare_shape 11 -> 24) & balanced noon lux (118)
       so late morning through noon is crystal clear with minimal haze, while golden morning & afternoon
       deliver crisp diagonal volumetric god-rays (0 absorption, HG g=0.935, 44-deg angled sun)!
  2. ANIMATED WAVING GRASS + COMPLETE PHOTOREALISTIC AQUATIC PLANTS SUITE:
     - 16-frame smooth cantilever wind-sway flipbooks (256x4096, blend_frames: true) for tallgrass,
       continuous 2-block double_plant_grass, fern, double_plant_fern, short/tall_dry_grass!
     - Photorealistic animated underwater seagrass, doubletall seagrass a/b, giant kelp (a/b/c/d, top,
       top_bulb with golden bladders), all 5 living/dead corals (plants/fans/blocks), sea pickle & waterlily!
  3. ALL SWORDS & ALL ARMOR AT FULL 1024x 3D PBR:
     - All 7 swords (1024x1024), all 26 wearable armor models (1024x512 adult, 1024x1024 baby — preserving
       exact Mojang UV islands & dyeable leather alpha!), and all 31 armor inventory icons (1024x1024)!
  4. JAVA-STYLE NETHER (5 Biomes) & COSMIC REALISTIC GALAXY THE END:
     - Authentic Java fixed-distance Nether fog + moody 20-24 lux cavernous lighting + 0.0 emissive desat!
     - 1024x1024 Hubble deep-space Galaxy end_sky + 512x512 live animated Spiral Galaxy Quasar end_flash +
       clear unobstructed End sky fog (fog_start=0.86) + sweeping cosmic violet volumetric light shafts!
  5. 5 DISTINCT PBR REFLECTION TYPES (429+ blocks) + NON-REPETITIVE 7x7 CAUSTICS + 114 NEW BIOME SETS!
"""

from __future__ import annotations

import json
import math
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from generator.core.noise import domain_warp_fbm, fbm, normalize01, smoothstep
from generator.core.pbr import _resize_array, height_to_normal, pack_mer, renormalize_normal
from generator.preview.aquatic_and_swaying_v35 import install_aquatic_and_swaying_v35
from generator.preview.dimensions_nether_end_v35 import install_nether_java_and_end_galaxy_v35
from generator.preview.new_biomes_pbr import install_new_2025_2026_biome_textures
from generator.preview.realism_v34_upgrades import (
    apply_5type_reflections_pass,
    generate_organic_multiscale_caustics,
    install_photorealistic_grass_suite,
)
from generator.preview.weapons_armor_1024_v35 import install_swords_and_armor_1024

PROJECT_ROOT = Path("/home/antigravity/vibrant_ultra_pack")
PACK_ROOT = PROJECT_ROOT / "pack"
DIST_DIR = PROJECT_ROOT / "dist"
STAGE_ROOT = PROJECT_ROOT / "realism_1024_3d_stage"

# Unique RFC-4122 Version 4 UUIDs for 1024x 3D Realism Edition v3.5 (clean first-tap import on Android!)
REALISM_HEADER_UUID = "e72f9c4a-5b81-4d3e-9a14-6c82d5e704b3"
REALISM_MODULE_UUID = "3a91d6e8-4f25-4c7a-8b63-1e49a8f2c5d7"

_ALREADY_COMPRESSED = {".png", ".jpg", ".jpeg", ".webp", ".zip", ".mcpack"}


# ---------------------------------------------------------------------------
# 0. Hero 1024x1024 Full-3D-PBR Selection (~155 primary world textures!)
# ---------------------------------------------------------------------------

def _is_hero_1024_asset(rel_posix: str) -> bool:
    """
    Returns True for the ~155 most visible world blocks, foliage, ores, terrain,
    Nether/End blocks, sky/env, and iconic mobs that receive FULL 1024x1024 Albedo +
    1024x1024 Deep 3D Normal Map + 1024x1024 Per-Pixel MER/MERS!
    Everything else receives Full 256x256 3D PBR (keeping total VRAM ~3.1 GB!).
    """
    if rel_posix.startswith("textures/environment/"):
        return True
    if rel_posix.startswith("textures/entity/"):
        hero_mobs = (
            "dragon/dragon",
            "warden/warden",
            "wither_boss/wither",
            "creeper/creeper",
            "enderman/enderman",
            "zombie/zombie",
            "skeleton/skeleton",
            "wolf/wolf",
            "fox/fox",
            "cow/cow",
            "sheep/sheep",
            "pig/pig",
            "horse2/horse_chestnut",
            "cat/tabby",
        )
        return any(h in rel_posix for h in hero_mobs)

    if not rel_posix.startswith("textures/blocks/"):
        return False

    name = Path(rel_posix).stem.lower()
    # Exact terrain, soil, stone, sand, snow, ice, water, lava, sculk
    hero_exact = {
        "grass_top", "grass_side", "grass_side_carried", "grass_side_snowed", "grass_carried",
        "grass_path_top", "grass_path_side", "dirt", "coarse_dirt", "dirt_podzol_top",
        "dirt_podzol_side", "dirt_with_roots", "mud", "clay", "sand", "red_sand",
        "sandstone_top", "sandstone_normal", "sandstone_bottom", "sandstone_smooth",
        "gravel", "stone", "cobblestone", "cobblestone_mossy", "stone_slab_top",
        "stone_granite", "stone_diorite", "stone_andesite",
        "deepslate", "deepslate_top", "cobbled_deepslate", "deepslate_bricks", "deepslate_tiles",
        "tuff", "calcite", "bedrock", "snow", "ice", "ice_packed", "blue_ice", "mycelium_top",
        "moss_block", "tallgrass", "double_plant_grass_bottom", "double_plant_grass_top", "fern",
        # Building classics
        "brick", "stonebrick", "stonebrick_mossy", "stonebrick_cracked",
        "quartz_block_side", "quartz_block_top", "glass",
        "copper_block", "exposed_copper", "weathered_copper", "oxidized_copper",
        "iron_block", "gold_block", "diamond_block", "emerald_block", "netherite_block",
        "obsidian", "crying_obsidian", "prismarine_bricks", "prismarine_dark", "sea_lantern",
        "glowstone", "lantern", "soul_lantern", "campfire_log_lit", "campfire", "torch_on",
        "bookshelf", "crafting_table_top", "crafting_table_front", "crafting_table_side",
        "furnace_front_off", "furnace_front_on", "furnace_side",
        # Nether & End & Deep Dark
        "netherrack", "soul_sand", "soul_soil", "basalt_side", "basalt_top",
        "blackstone", "blackstone_top", "gilded_blackstone", "nether_brick",
        "crimson_nylium_top", "crimson_nylium_side", "warped_nylium_top", "warped_nylium_side",
        "shroomlight", "magma", "end_stone", "end_bricks", "purpur_block", "purpur_pillar",
        "chorus_plant", "chorus_flower", "sculk", "sculk_catalyst_top", "sculk_catalyst_side",
        "water_still_grey", "water_flow_grey", "lava_still", "lava_flow", "fire_0", "fire_1", "portal",
    }
    if name in hero_exact:
        return True
    # All ores (overworld, deepslate, nether, ancient debris)
    if name.endswith("_ore") or "ancient_debris" in name:
        return True
    # All 12 wood families: logs, planks, and leaves!
    if (
        name.startswith(("log_", "planks_", "leaves_", "stripped_"))
        or name.endswith(("_log", "_log_top", "_planks", "_leaves", "_leaves_opaque", "_stem", "_stem_top", "_block"))
        and any(w in name for w in ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "big_oak", "mangrove", "cherry", "pale_oak", "bamboo", "crimson", "warped", "azalea"))
    ):
        if "trapdoor" not in name and "door" not in name and "sapling" not in name:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Bespoke Photorealistic 1024x1024 Grass, Bushy Leaves, Round Sun & Clouds
# ---------------------------------------------------------------------------

def _generate_photorealistic_grass_top(size: int = 1024) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize a genuinely photorealistic, lush, 3D-layered meadow grass texture at 1024x1024:
    - Strictly neutral grayscale albedo (spread==0) so every biome tints it naturally!
    - 6,500+ curved, tapered, overlapping grass blades across 4 depth strata over dark shadowed roots.
    - Tiny organic clover tufts & dappled sunlit highlights.
    - Deep sculpted 3D blade heightmap -> crisp DirectX -Y Normal map + dewy sunlit MERS (S=180)!
    100% toroidally seamless!
    """
    # Base shadowed root/soil floor (deep organic crevices between grass blades)
    base_h = normalize01(fbm((size, size), period=10, octaves=4, seed=9011))
    fine_h = normalize01(fbm((size, size), period=28, octaves=3, seed=9012))
    soil_h = 0.06 + 0.16 * base_h + 0.06 * fine_h
    soil_luma = 58.0 + 36.0 * base_h + 16.0 * fine_h

    # Render curved grass blades on PIL canvas with toroidal wrap (draw across 3x3 offsets near borders!)
    luma_img = Image.fromarray(np.clip(soil_luma, 0, 255).astype(np.uint8), mode="L")
    height_img = Image.fromarray(np.clip(soil_h * 255.0, 0, 255).astype(np.uint8), mode="L")
    rough_img = Image.fromarray(np.full((size, size), 215, dtype=np.uint8), mode="L")

    d_luma = ImageDraw.Draw(luma_img)
    d_height = ImageDraw.Draw(height_img)
    d_rough = ImageDraw.Draw(rough_img)

    rng = np.random.default_rng(20261227)
    scale = size / 1024.0

    # 4 depth strata: deep underlayer -> mid turf -> lush upper blades -> bright sunlit blade tips
    strata = [
        (2400, (92, 132),  (65, 115),  (165, 195), (22, 46), (4.5, 7.5)),
        (2200, (128, 174), (110, 165), (135, 170), (24, 54), (3.8, 6.5)),
        (1800, (162, 208), (155, 215), (105, 145), (26, 62), (3.2, 5.5)),
        (1100, (195, 240), (205, 252), (82, 120),  (22, 52), (2.4, 4.4)),
    ]

    for count, (l0, l1), (h0, h1), (r0, r1), (len0, len1), (w0, w1) in strata:
        xs = rng.uniform(0, size, count)
        ys = rng.uniform(0, size, count)
        angles = rng.uniform(0, 2.0 * math.pi, count)
        curvs = rng.uniform(-0.55, 0.55, count)
        lengths = rng.uniform(len0 * scale, len1 * scale, count)
        widths = rng.uniform(w0 * scale, w1 * scale, count)
        lumas = rng.integers(l0, l1 + 1, count)
        heights = rng.integers(h0, h1 + 1, count)
        roughs = rng.integers(r0, r1 + 1, count)

        for i in range(count):
            x0, y0 = float(xs[i]), float(ys[i])
            ang = float(angles[i])
            curv = float(curvs[i])
            L = float(lengths[i])
            bw = max(1, int(round(widths[i])))

            # 3-segment curved tapered blade (root -> mid -> tip)
            xm = x0 + math.cos(ang) * (L * 0.52)
            ym = y0 + math.sin(ang) * (L * 0.52)
            x2 = xm + math.cos(ang + curv) * (L * 0.48)
            y2 = ym + math.sin(ang + curv) * (L * 0.48)

            lv = int(lumas[i])
            hv = int(heights[i])
            rv = int(roughs[i])
            # Darker root -> brighter sunlit tip!
            lv_root = max(48, int(lv * 0.72))
            hv_root = max(30, int(hv * 0.72))

            # Toroidal wrap offsets only when blade crosses tile edge
            ox_list = [0]
            oy_list = [0]
            min_x, max_x = min(x0, xm, x2) - bw, max(x0, xm, x2) + bw
            min_y, max_y = min(y0, ym, y2) - bw, max(y0, ym, y2) + bw
            if min_x < 0:
                ox_list.append(size)
            elif max_x >= size:
                ox_list.append(-size)
            if min_y < 0:
                oy_list.append(size)
            elif max_y >= size:
                oy_list.append(-size)

            bw_tip = max(1, int(round(bw * 0.55)))
            for ox in ox_list:
                for oy in oy_list:
                    d_luma.line([(x0 + ox, y0 + oy), (xm + ox, ym + oy)], fill=lv_root, width=bw)
                    d_luma.line([(xm + ox, ym + oy), (x2 + ox, y2 + oy)], fill=lv, width=bw_tip)
                    d_height.line([(x0 + ox, y0 + oy), (xm + ox, ym + oy)], fill=hv_root, width=bw)
                    d_height.line([(xm + ox, ym + oy), (x2 + ox, y2 + oy)], fill=hv, width=bw_tip)
                    d_rough.line([(x0 + ox, y0 + oy), (x2 + ox, y2 + oy)], fill=rv, width=bw)

    # Add subtle organic 3-leaf clover micro-clusters for real meadow realism
    for _ in range(90):
        cx = float(rng.uniform(0, size))
        cy = float(rng.uniform(0, size))
        cr = float(rng.uniform(4.5, 8.0) * scale)
        cl = int(rng.integers(185, 232))
        ch = int(rng.integers(210, 248))
        base_a = float(rng.uniform(0, 2 * math.pi))
        for k in range(3):
            a = base_a + k * (2.0 * math.pi / 3.0)
            lx = cx + math.cos(a) * cr * 0.85
            ly = cy + math.sin(a) * cr * 0.85
            for ox in ([0, size] if lx - cr < 0 else ([0, -size] if lx + cr >= size else [0])):
                for oy in ([0, size] if ly - cr < 0 else ([0, -size] if ly + cr >= size else [0])):
                    bbox = [lx + ox - cr * 0.65, ly + oy - cr * 0.65, lx + ox + cr * 0.65, ly + oy + cr * 0.65]
                    d_luma.ellipse(bbox, fill=cl)
                    d_height.ellipse(bbox, fill=ch)
                    d_rough.ellipse(bbox, fill=105)

    # Macro dappled meadow variation (subtle broad sunlight patches so large fields look alive, not repetitive!)
    macro = normalize01(fbm((size, size), period=3, octaves=3, seed=9019))
    luma_f = np.asarray(luma_img, dtype=np.float32) * (0.88 + 0.22 * macro)
    luma_u8 = np.clip(luma_f, 52.0, 242.0).astype(np.uint8)
    # Strictly neutral grayscale RGB (spread==0) for Bedrock biome tinting!
    albedo = np.stack([luma_u8, luma_u8, luma_u8], axis=-1)

    # Gently smooth heightmap by 0.8px before normal extraction so normal bevels look lush & rounded
    h_smooth = np.asarray(height_img.filter(ImageFilter.GaussianBlur(radius=0.85 * scale)), dtype=np.float32) / 255.0
    normal = height_to_normal(h_smooth, strength=6.2, periodic=True)

    rough_f = np.asarray(rough_img, dtype=np.float32) / 255.0
    metallic = np.zeros((size, size), dtype=np.float32)
    emissive = np.zeros((size, size), dtype=np.float32)
    # Strong backlit Subsurface Scattering on bright blade tips!
    subsurface = np.clip(0.35 + 0.45 * h_smooth, 0.0, 0.82).astype(np.float32)
    mers = pack_mer(metallic, emissive, rough_f, subsurface)
    return albedo, mers, normal


def _generate_photorealistic_grass_side(
    orig_side_rgba: np.ndarray,
    orig_side_mers: np.ndarray,
    orig_side_norm: np.ndarray,
    grass_top_albedo: np.ndarray,
    grass_top_mers: np.ndarray,
    grass_top_norm: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Upgrade grass_side (1024x1024) with lush, realistic overhanging vertical grass blades
    cascading naturally down over the rich dark-loam dirt base while preserving Bedrock's
    exact binary alpha overlay contract (alpha==255 = neutral grayscale biome-tinted grass lip,
    alpha==0 = rich colored soil beneath!).
    """
    size = grass_top_albedo.shape[0]
    side_rgb = _resize_array(orig_side_rgba[:, :, :3], size, size, is_normal=False, is_mer=False)
    side_mers = _resize_array(orig_side_mers, size, size, is_normal=False, is_mer=True)
    side_norm = renormalize_normal(_resize_array(orig_side_norm, size, size, is_normal=True, is_mer=False))

    # Build rich overhanging fringe mask (~16%-38% down from top edge with realistic hanging blade tips!)
    xx = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    wave1 = normalize01(fbm((size, size), period=6, octaves=3, seed=9101)[0, :])
    wave2 = normalize01(fbm((size, size), period=24, octaves=3, seed=9102)[0, :])
    wave3 = normalize01(fbm((size, size), period=64, octaves=2, seed=9103)[0, :])
    fringe_y = (0.14 + 0.14 * wave1 + 0.08 * wave2 + 0.06 * wave3) * size

    yy = np.arange(size, dtype=np.float32)[:, None]
    lip_mask = yy < fringe_y[None, :]

    # Create hanging vertical grass blade shading inside the lip (neutral grayscale!)
    rng = np.random.default_rng(20261228)
    lip_luma = grass_top_albedo[:, :, 0].astype(np.float32).copy()
    # Add vertical blade striations along top edge
    vert_blades = normalize01(fbm((size, size), period=(4, 48), octaves=3, seed=9105))
    lip_luma = np.clip(lip_luma * 0.72 + (85.0 + 145.0 * vert_blades) * 0.35, 62.0, 238.0)
    # Slight darkening right at bottom tips of grass overhang for natural depth
    dist_from_edge = np.clip((fringe_y[None, :] - yy) / (size * 0.045), 0.0, 1.0)
    lip_luma = np.clip(lip_luma * (0.82 + 0.18 * dist_from_edge), 58.0, 238.0).astype(np.uint8)
    lip_rgb = np.stack([lip_luma, lip_luma, lip_luma], axis=-1)

    # Cast soft ambient occlusion shadow onto dirt just below the overhanging grass blades!
    below_dist = np.clip((yy - fringe_y[None, :]) / (size * 0.06), 0.0, 1.0)
    ao_factor = np.where(lip_mask, 1.0, 0.62 + 0.38 * smoothstep(0.0, 1.0, below_dist))
    dirt_rgb = np.clip(side_rgb.astype(np.float32) * ao_factor[:, :, None], 0, 255).astype(np.uint8)

    out_rgb = np.where(lip_mask[:, :, None], lip_rgb, dirt_rgb)
    out_alpha = np.where(lip_mask, 255, 0).astype(np.uint8)
    out_rgba = np.concatenate([out_rgb, out_alpha[:, :, None]], axis=-1)

    out_mers = np.where(lip_mask[:, :, None], grass_top_mers, side_mers)
    # Build raised step bevel on normal map right where grass overhangs dirt!
    out_norm = np.where(lip_mask[:, :, None], grass_top_norm, side_norm)
    return out_rgba, out_mers, out_norm


def _generate_bushy_leaves(
    orig_rgba: np.ndarray,
    is_grayscale_biome: bool,
    seed: int,
    size: int = 1024,
    tint_rgb: Tuple[int, int, int] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize dense, multi-layered, bushy 1024x1024 botanical leaf canopies:
    - 3 distinct depth strata (dark interior twigs/leaves -> mid foliage -> bright sunlit outer leaves!)
    - ~22% organic sky-peeking cutout gaps so trees look airy, feathery, and bushy (not solid cubes!)
    - Deep sculpted 3D leaf normal map + strong backlit Subsurface Scattering (S=215)!
    - Strictly neutral grayscale (spread==0) when is_grayscale_biome=True!
    """
    canvas_rgb = np.zeros((size, size, 3), dtype=np.float32)
    canvas_h = np.zeros((size, size), dtype=np.float32)
    canvas_a = np.zeros((size, size), dtype=np.uint8)

    # Use original leaf colors if pre-colored (e.g. cherry pink, pale oak, azalea)
    if tint_rgb is None and not is_grayscale_biome:
        mask_o = orig_rgba[:, :, 3] > 128 if orig_rgba.shape[2] == 4 else np.ones(orig_rgba.shape[:2], dtype=bool)
        if np.any(mask_o):
            mrgb = orig_rgba[:, :, :3][mask_o].mean(axis=0)
            tint_rgb = (int(mrgb[0]), int(mrgb[1]), int(mrgb[2]))
        else:
            tint_rgb = (110, 158, 72)

    img_l = Image.new("L", (size, size), 0)
    img_h = Image.new("L", (size, size), 0)
    img_a = Image.new("L", (size, size), 0)
    dl = ImageDraw.Draw(img_l)
    dh = ImageDraw.Draw(img_h)
    da = ImageDraw.Draw(img_a)

    rng = np.random.default_rng(seed)
    scale = size / 1024.0

    # Organic cutout mask (leaves ~22% airy sky holes so sunlight & god-rays stream through canopies!)
    gap_field = normalize01(fbm((size, size), period=7, octaves=3, seed=seed + 77))

    # Draw 3 bushy depth layers of individual pointed oval leaves (toroidally wrapped!)
    layers = [
        (460, (68, 108),  (45, 95),   (28, 52), (16, 28)),   # Deep dark interior canopy
        (560, (122, 174), (110, 175), (26, 48), (15, 26)),   # Mid bushy leaf clusters
        (480, (182, 240), (185, 252), (22, 42), (13, 23)),   # Bright sunlit outer protruding leaves
    ]

    for count, (l0, l1), (h0, h1), (rx0, rx1), (ry0, ry1) in layers:
        for _ in range(count):
            cx = float(rng.uniform(0, size))
            cy = float(rng.uniform(0, size))
            # Skip deep canopy gaps so bushy silhouettes stay airy!
            if gap_field[int(cy) % size, int(cx) % size] < 0.25:
                continue
            ang = float(rng.uniform(0, 2.0 * math.pi))
            rx = float(rng.uniform(rx0 * scale, rx1 * scale))
            ry = float(rng.uniform(ry0 * scale, ry1 * scale))
            lv = int(rng.integers(l0, l1 + 1))
            hv = int(rng.integers(h0, h1 + 1))

            # Build pointed botanical leaf polygon (8 vertices)
            pts = []
            for k in range(8):
                t = k * (2.0 * math.pi / 8.0)
                px = math.cos(t) * rx
                # Pinch ends gently for realistic leaf tip & base
                py = math.sin(t) * ry * (0.78 + 0.22 * abs(math.sin(t)))
                rx_p = px * math.cos(ang) - py * math.sin(ang) + cx
                ry_p = px * math.sin(ang) + py * math.cos(ang) + cy
                pts.append((rx_p, ry_p))

            min_x = min(p[0] for p in pts)
            max_x = max(p[0] for p in pts)
            min_y = min(p[1] for p in pts)
            max_y = max(p[1] for p in pts)
            ox_l = [0] + ([size] if min_x < 0 else ([-size] if max_x >= size else []))
            oy_l = [0] + ([size] if min_y < 0 else ([-size] if max_y >= size else []))

            # Center vein highlight line
            vx0 = cx - math.cos(ang) * rx * 0.72
            vy0 = cy - math.sin(ang) * rx * 0.72
            vx1 = cx + math.cos(ang) * rx * 0.72
            vy1 = cy + math.sin(ang) * rx * 0.72
            lv_vein = min(250, lv + 18)
            hv_vein = min(255, hv + 16)

            for ox in ox_l:
                for oy in oy_l:
                    spts = [(p[0] + ox, p[1] + oy) for p in pts]
                    dl.polygon(spts, fill=lv)
                    dh.polygon(spts, fill=hv)
                    da.polygon(spts, fill=255)
                    dl.line([(vx0 + ox, vy0 + oy), (vx1 + ox, vy1 + oy)], fill=lv_vein, width=max(1, int(2.2 * scale)))
                    dh.line([(vx0 + ox, vy0 + oy), (vx1 + ox, vy1 + oy)], fill=hv_vein, width=max(1, int(2.2 * scale)))

    l_arr = np.asarray(img_l, dtype=np.float32)
    a_arr = np.asarray(img_a, dtype=np.uint8)
    h_arr = np.asarray(img_h.filter(ImageFilter.GaussianBlur(radius=1.0 * scale)), dtype=np.float32) / 255.0

    # Bleed leaf luminance into transparent pixels (prevents dark black mipmap fringes!)
    opaque = a_arr > 128
    mean_l = float(l_arr[opaque].mean()) if np.any(opaque) else 155.0
    l_bled = np.where(opaque, l_arr, mean_l)

    if is_grayscale_biome:
        lu8 = np.clip(l_bled, 55.0, 245.0).astype(np.uint8)
        rgb = np.stack([lu8, lu8, lu8], axis=-1)
    else:
        tr, tg, tb = tint_rgb
        fac = l_bled / max(mean_l, 1.0)
        rgb = np.stack([
            np.clip(tr * fac, 18, 255),
            np.clip(tg * fac, 18, 255),
            np.clip(tb * fac, 18, 255),
        ], axis=-1).astype(np.uint8)

    # Preserve opaque variant if original had no alpha transparency
    if orig_rgba.ndim == 3 and orig_rgba.shape[2] == 3:
        albedo = rgb
    elif orig_rgba.shape[2] == 4 and int(orig_rgba[:, :, 3].min()) == 255:
        albedo = rgb
    else:
        albedo = np.concatenate([rgb, a_arr[:, :, None]], axis=-1)

    normal = height_to_normal(h_arr, strength=6.0, periodic=True)
    # Matte-velvet leaves with strong sunlit Subsurface Scattering (S=215) so trees glow from behind!
    rough = np.clip(0.55 + 0.25 * (1.0 - h_arr), 0.42, 0.85).astype(np.float32)
    sss = np.where(opaque, 0.84, 0.65).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, sss)
    return albedo, mers, normal


def _make_round_sun_pair(size: int = 512) -> Tuple[Image.Image, Image.Image]:
    """
    Create dual-pipeline HD Round Sun textures calibrated to Mojang's exact angular scale:
      - Mojang's vanilla sun_vv.png (32x32) draws an 8x8 sun (r=0.125 = 25% width).
      - v3.1 used r=0.40 (3.2x too wide = 10x area!), which blew out into a giant white blob!
      1. sun_vv.png (Vibrant Visuals): Razor-sharp, perfectly smooth circular incandescent disc
         at r_disc=0.160 (32% width — natural majestic shader sun!) with subtle limb darkening
         and a delicate, tightly bounded optical solar corona (alpha peaking 0.22 at rim and
         dropping strictly to 0.0 outside r=0.32!) so Vibrant Visuals HDR bloom + Mie glare
         produce realistic incoming solar glow without ever smearing into a square box!
      2. sun.png (Fancy/Simple additive): Matching crisp circular disc + warm golden corona
         fading cleanly to pure opaque black (0, 0, 0, 255).
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = (size - 1) * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cx) / (size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)

    # Subtle solar photosphere granulation inside disc
    gran = normalize01(fbm((size, size), period=18, octaves=3, seed=8901))

    # --- 1. sun_vv.png: Crisp anti-aliased circular disc (r=0.160) + tight optical inner corona ---
    r_disc = 0.160
    aa_w = 0.009  # ~2.3px crisp anti-aliasing at 512x512
    disc_alpha = smoothstep(r_disc + aa_w, r_disc - aa_w, r)

    # Delicate inner optical corona strictly bounded to r <= 0.32 (ZERO outer box edge!)
    corona_outer = 0.32
    dist_outside = np.maximum(0.0, r - r_disc)
    corona_falloff = np.exp(-dist_outside / 0.042) * smoothstep(corona_outer, r_disc + 0.03, r)
    corona_alpha = corona_falloff * 0.22

    # Warm incandescent white-gold core -> golden solar rim -> soft amber corona
    limb = np.clip(r / r_disc, 0.0, 1.0)
    limb2 = limb * limb
    in_disc = smoothstep(r_disc + 0.012, r_disc - 0.008, r)
    vv_r = np.full_like(r, 1.0)
    vv_g = in_disc * np.clip(0.996 - 0.095 * limb2 + 0.012 * (gran - 0.5), 0.87, 1.0) + (1.0 - in_disc) * 0.90
    vv_b = in_disc * np.clip(0.955 - 0.310 * limb2 + 0.016 * (gran - 0.5), 0.58, 0.97) + (1.0 - in_disc) * 0.58
    vv_a = np.where(r <= corona_outer, np.clip(np.maximum(disc_alpha, corona_alpha), 0.0, 1.0), 0.0)
    sun_vv_rgba = np.stack([vv_r, vv_g, vv_b, vv_a], axis=-1)
    sun_vv_img = Image.fromarray((np.clip(sun_vv_rgba, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA")

    # --- 2. sun.png: Crisp circular disc + warm golden corona + gentle rays on pure black (additive) ---
    disc_f = smoothstep(r_disc + 0.012, r_disc - 0.012, r)
    inner_glow = np.exp(-np.power(r / 0.28, 2.2)) * 0.68
    outer_glow = np.exp(-np.power(r / 0.56, 1.8)) * 0.28
    ang = np.arctan2(dy, dx)
    rays = (0.5 + 0.5 * np.cos(ang * 6.0 + 0.35)) ** 6 * np.exp(-r / 0.42) * 0.14
    edge_fade = smoothstep(0.96, 0.72, r)
    f_r = np.clip((disc_f * 1.0 + inner_glow * 1.0 + outer_glow * 0.96 + rays * 1.0) * edge_fade, 0.0, 1.0)
    f_g = np.clip((disc_f * 0.98 + inner_glow * 0.85 + outer_glow * 0.60 + rays * 0.86) * edge_fade, 0.0, 1.0)
    f_b = np.clip((disc_f * 0.92 + inner_glow * 0.50 + outer_glow * 0.22 + rays * 0.52) * edge_fade, 0.0, 1.0)
    f_a = np.ones_like(r)
    sun_fancy_img = Image.fromarray(
        (np.clip(np.stack([f_r, f_g, f_b, f_a], axis=-1), 0.0, 1.0) * 255.0).astype(np.uint8),
        mode="RGBA",
    )
    return sun_fancy_img, sun_vv_img


def _make_round_moon_pair(cell_size: int = 256) -> Tuple[Image.Image, Image.Image]:
    """
    Create dual-pipeline 8-phase HD Round Moon sheets (4x2 grid = 1024x512):
      1. moon_phases_vv.png (Vibrant Visuals): Crisp round craters & lunar maria matching
         Mojang's cell scale (r_moon=0.32) with strictly ZERO stray outer alpha.
      2. moon_phases.png (Fancy/Simple): Matching crisp 8-phase round moon on pure black.
    """
    w, h = cell_size * 4, cell_size * 2
    yy, xx = np.mgrid[0:cell_size, 0:cell_size].astype(np.float32)
    cx = (cell_size - 1) * 0.5
    dx = (xx - cx) / (cell_size * 0.5)
    dy = (yy - cx) / (cell_size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)
    r_moon = 0.32
    aa = 0.018

    # Spherical moon normal + maria & impact crater albedo (clean luminous rim, zero dark outline!)
    nx = np.clip(dx / r_moon, -1.0, 1.0)
    ny = np.clip(dy / r_moon, -1.0, 1.0)
    nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))

    maria = normalize01(domain_warp_fbm((cell_size, cell_size), period=4, octaves=4, warp_period=3, warp_amp=0.10, seed=8921))
    craters = normalize01(fbm((cell_size, cell_size), period=16, octaves=4, seed=8922))
    surf = np.clip(0.72 + 0.24 * maria + 0.14 * (craters - 0.5), 0.48, 1.0) * (0.86 + 0.14 * nz)

    disc_mask = np.where(r <= r_moon + aa, smoothstep(r_moon + aa, r_moon - aa, r), 0.0)

    # Standard Minecraft 8 lunar phases
    phase_angles = [0.0, 0.25 * math.pi, 0.50 * math.pi, 0.78 * math.pi,
                    math.pi, 1.22 * math.pi, 1.50 * math.pi, 1.75 * math.pi]

    vv_sheet = np.zeros((h, w, 4), dtype=np.float32)
    fancy_sheet = np.zeros((h, w, 3), dtype=np.float32)

    for idx, ang in enumerate(phase_angles):
        row, col = divmod(idx, 4)
        lx, lz = math.sin(ang), math.cos(ang)
        ndotl = nx * lx + nz * lz
        lit = smoothstep(-0.08, 0.14, ndotl)
        illum = 0.08 + 0.92 * lit
        lum = surf * illum

        mr = np.clip(lum * 0.95, 0.0, 1.0)
        mg = np.clip(lum * 0.97, 0.0, 1.0)
        mb = np.clip(lum * 1.00, 0.0, 1.0)
        # On Vibrant Visuals, let unlit crescent side become gently translucent so stars shine cleanly!
        vv_alpha = disc_mask * np.clip(0.14 + 0.86 * lit, 0.0, 1.0)

        y0, y1 = row * cell_size, (row + 1) * cell_size
        x0, x1 = col * cell_size, (col + 1) * cell_size

        vv_sheet[y0:y1, x0:x1, 0] = np.where(vv_alpha > 0.01, mr, 0.92)
        vv_sheet[y0:y1, x0:x1, 1] = np.where(vv_alpha > 0.01, mg, 0.95)
        vv_sheet[y0:y1, x0:x1, 2] = np.where(vv_alpha > 0.01, mb, 1.00)
        vv_sheet[y0:y1, x0:x1, 3] = vv_alpha

        fancy_sheet[y0:y1, x0:x1, 0] = mr * disc_mask
        fancy_sheet[y0:y1, x0:x1, 1] = mg * disc_mask
        fancy_sheet[y0:y1, x0:x1, 2] = mb * disc_mask

    moon_vv = Image.fromarray((np.clip(vv_sheet, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA")
    moon_fancy = Image.fromarray((np.clip(fancy_sheet, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    return moon_fancy, moon_vv


def _make_transparent_clouds_png(size: int = 256) -> Image.Image:
    """
    100% transparent clouds.png (alpha == 0 everywhere) to cleanly remove Minecraft's
    blocky vanilla clouds so ONLY our seamless 6-face 1024x1024 3D volumetric cloud cubemap
    appears in the sky — eliminating duplicate overlapping clouds completely!
    """
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = 255
    rgba[..., 2] = 255
    rgba[..., 3] = 0
    return Image.fromarray(rgba, mode="RGBA")


def _generate_silky_water_textures(
    frame_w: int = 256,
    n_frames: int = 16,
    flowing: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize ultra-smooth, seamless 16-frame animated water flipbook strips (albedo RGBA,
    ultra-glossy MERS RGBA, and silky DirectX -Y normal RGB) with ZERO polygonal Voronoi facets!
    Designed specifically to harmonize with Vibrant Visuals' 22-octave procedural waves so water
    ripples flow organically and reflect a dazzling, shimmering golden sun-path across the surface!
    """
    # Multi-directional periodic sinusoidal wave bank: (kx, ky, omega, amp, phase)
    if not flowing:
        waves = [
            (1, 0,  1, 0.24, 0.3),
            (0, 1, -1, 0.22, 1.7),
            (1, 1,  1, 0.19, 2.5),
            (2, -1, 2, 0.14, 0.9),
            (-1, 2, -1, 0.14, 4.1),
            (2, 2, -2, 0.11, 1.2),
            (3, -1, 2, 0.08, 3.6),
            (-2, 3, -2, 0.08, 5.0),
            (4, 1,  3, 0.055, 2.1),
            (-3, -2, 3, 0.055, 0.6),
            (5, -2, -3, 0.038, 4.4),
            (2, 5,  4, 0.032, 1.8),
        ]
    else:
        # Streamlined flowing river/waterfall current scrolling smoothly along +Y
        waves = [
            (2, 1, -2, 0.24, 0.4),
            (-2, 1, -2, 0.22, 2.1),
            (3, 1, -2, 0.16, 1.3),
            (-3, 2, -4, 0.13, 3.7),
            (4, 1, -2, 0.10, 0.8),
            (-4, 2, -4, 0.08, 4.9),
            (1, 2, -4, 0.14, 2.6),
            (5, 2, -4, 0.06, 1.5),
            (-5, 1, -2, 0.055, 3.2),
            (6, 3, -6, 0.04, 0.2),
        ]

    u = (np.arange(frame_w, dtype=np.float32) / frame_w)[None, :]
    v = (np.arange(frame_w, dtype=np.float32) / frame_w)[:, None]
    two_pi = 2.0 * math.pi

    total_h = frame_w * n_frames
    albedo = np.empty((total_h, frame_w, 4), dtype=np.uint8)
    mers = np.empty((total_h, frame_w, 4), dtype=np.uint8)
    normal = np.empty((total_h, frame_w, 3), dtype=np.uint8)

    # Gentle normal strength so Vibrant Visuals' procedural waves dominate without dark harsh facets
    norm_scale = 0.032 if not flowing else 0.046

    for f in range(n_frames):
        theta = two_pi * (f / n_frames)
        h_val = np.zeros((frame_w, frame_w), dtype=np.float32)
        dh_du = np.zeros((frame_w, frame_w), dtype=np.float32)
        dh_dv = np.zeros((frame_w, frame_w), dtype=np.float32)

        for kx, ky, om, amp, ph in waves:
            arg = two_pi * (kx * u + ky * v) + om * theta + ph
            c = np.cos(arg)
            s = np.sin(arg)
            h_val += amp * c
            # Analytic spatial derivative (scaled down gently by frequency for silky look)
            freq_damp = 1.0 / (1.0 + 0.18 * math.hypot(kx, ky))
            dh_du += -amp * (kx * freq_damp) * s
            dh_dv += -amp * (ky * freq_damp) * s

        # Normalize height to [0, 1] with fixed range for zero frame-to-frame flicker!
        h01 = np.clip(0.5 + h_val * 0.48, 0.0, 1.0)

        # Clean luminous neutral-grayscale albedo (biome-tinted by Bedrock; crisp translucent alpha)
        gray = np.clip(218.0 + 24.0 * h01, 206, 246).astype(np.uint8)
        alpha_v = np.clip(212.0 + 16.0 * h01, 204, 232).astype(np.uint8)

        # DirectX -Y tangent-space normal: nx = -dh/du, ny = +dh/dv (green points down -Y!)
        nx = -dh_du * norm_scale
        ny = dh_dv * norm_scale
        nz = np.ones_like(nx)
        inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
        nx_u8 = np.clip(np.round(nx * inv_l * 127.0 + 128.0), 0, 255).astype(np.uint8)
        ny_u8 = np.clip(np.round(ny * inv_l * 127.0 + 128.0), 0, 255).astype(np.uint8)
        nz_u8 = np.clip(np.round(nz * inv_l * 127.0 + 128.0), 128, 255).astype(np.uint8)

        # Ultra-glossy water MERS (R=8..16 -> dazzling sparkling golden sun-path across ripples!)
        rough_v = np.clip(15.0 - 7.0 * h01, 7, 18).astype(np.uint8) if not flowing else np.clip(18.0 - 7.0 * h01, 9, 22).astype(np.uint8)
        sss_v = np.clip(118.0 + 26.0 * h01, 110, 148).astype(np.uint8)

        y0, y1 = f * frame_w, (f + 1) * frame_w
        albedo[y0:y1, :, 0] = gray
        albedo[y0:y1, :, 1] = gray
        albedo[y0:y1, :, 2] = gray
        albedo[y0:y1, :, 3] = alpha_v

        mers[y0:y1, :, 0] = 0
        mers[y0:y1, :, 1] = 0
        mers[y0:y1, :, 2] = rough_v
        mers[y0:y1, :, 3] = sss_v

        normal[y0:y1, :, 0] = nx_u8
        normal[y0:y1, :, 1] = ny_u8
        normal[y0:y1, :, 2] = nz_u8

    return albedo, mers, normal


def _generate_optical_water_caustics(frame_w: int = 256, n_frames: int = 32) -> Image.Image:
    """
    True physics-based 32-frame optical underwater caustics animation (256x8192 RGB vertical strip):
    Traces 2x2 oversampled sunlight rays refracting through a periodic multi-wave water surface
    with realistic RGB chromatic dispersion onto the seabed using fast vectorized photon splatting!
    Produces razor-crisp, delicate, dancing liquid-gold caustic webs on dark clean troughs
    (mean ~28/255, peak 255 along focused optical filaments — zero blown-out white blotches!).
    """
    # Exact integer periodic wavevectors (kx, ky, omega, amp, phase) -> 100% tileable in X, Y & T!
    waves = [
        (2,  1,  1, 0.0155, 0.4),
        (-1, 2, -1, 0.0150, 1.9),
        (3, -1,  1, 0.0110, 3.1),
        (1,  3, -2, 0.0105, 0.7),
        (-3, -2, 2, 0.0085, 2.4),
        (2, -3, -1, 0.0082, 4.8),
        (4,  2,  2, 0.0058, 1.2),
        (-2, 4, -2, 0.0056, 3.9),
        (5, -1,  3, 0.0040, 0.3),
        (-1, -5, -3, 0.0038, 5.2),
    ]

    ss = 2  # 2x2 oversampling = 4 photons per output pixel (262,144 rays/frame)
    grid_n = frame_w * ss
    u = (np.arange(grid_n, dtype=np.float32) + 0.5) / grid_n
    uu, vv = np.meshgrid(u, u)
    two_pi = 2.0 * math.pi
    n_bins = frame_w * frame_w

    strip = np.empty((frame_w * n_frames, frame_w, 3), dtype=np.uint8)
    # Optical water refractive dispersion across R, G, B (subtle golden-turquoise prism edge!)
    disp_scales = (0.375, 0.398, 0.422)

    for f in range(n_frames):
        theta = two_pi * (f / n_frames)
        gx = np.zeros((grid_n, grid_n), dtype=np.float32)
        gy = np.zeros((grid_n, grid_n), dtype=np.float32)

        for kx, ky, om, amp, ph in waves:
            arg = two_pi * (kx * uu + ky * vv) + om * theta + ph
            s = np.sin(arg)
            gx += -amp * kx * s
            gy += -amp * ky * s

        frame_rgb = np.empty((frame_w, frame_w, 3), dtype=np.float32)
        for ch, k_ref in enumerate(disp_scales):
            rx = ((uu + gx * k_ref) % 1.0) * frame_w
            ry = ((vv + gy * k_ref) % 1.0) * frame_w

            x0 = np.floor(rx).astype(np.int32) % frame_w
            y0 = np.floor(ry).astype(np.int32) % frame_w
            x1 = (x0 + 1) % frame_w
            y1 = (y0 + 1) % frame_w
            tx = (rx - np.floor(rx)).astype(np.float32)
            ty = (ry - np.floor(ry)).astype(np.float32)

            w00 = ((1.0 - tx) * (1.0 - ty)).ravel()
            w10 = (tx * (1.0 - ty)).ravel()
            w01 = ((1.0 - tx) * ty).ravel()
            w11 = (tx * ty).ravel()

            acc = (
                np.bincount((y0 * frame_w + x0).ravel(), weights=w00, minlength=n_bins)
                + np.bincount((y0 * frame_w + x1).ravel(), weights=w10, minlength=n_bins)
                + np.bincount((y1 * frame_w + x0).ravel(), weights=w01, minlength=n_bins)
                + np.bincount((y1 * frame_w + x1).ravel(), weights=w11, minlength=n_bins)
            ).reshape(frame_w, frame_w).astype(np.float32)

            # Convert photon count (baseline = ss*ss = 4.0) to crisp razor-thin bright filaments on dark floor!
            density = acc / float(ss * ss)
            filaments = np.clip((density - 1.18) / 3.45, 0.0, 1.0)
            frame_rgb[:, :, ch] = np.power(filaments, 0.88)

        # Warm sunlit underwater sheen (pure bright crests + subtle golden-aqua shimmer)
        frame_rgb[:, :, 0] = np.clip(frame_rgb[:, :, 0] * 1.00, 0.0, 1.0)
        frame_rgb[:, :, 1] = np.clip(frame_rgb[:, :, 1] * 0.99, 0.0, 1.0)
        frame_rgb[:, :, 2] = np.clip(frame_rgb[:, :, 2] * 0.94, 0.0, 1.0)

        f_u8 = (frame_rgb * 255.0).astype(np.uint8)
        # Subtle 0.6px anti-aliasing blur for silky underwater projection
        f_im = Image.fromarray(f_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=0.55))
        strip[f * frame_w : (f + 1) * frame_w] = np.asarray(f_im, dtype=np.uint8)

    return Image.fromarray(strip, mode="RGB")


def _sample_periodic_bilinear(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Fast vectorized periodic bilinear lookup into a square tileable float32 noise field."""
    n = tex.shape[0]
    fx = (u % 1.0) * n
    fy = (v % 1.0) * n
    x0 = np.floor(fx).astype(np.int32) % n
    y0 = np.floor(fy).astype(np.int32) % n
    x1 = (x0 + 1) % n
    y1 = (y0 + 1) % n
    tx = (fx - np.floor(fx)).astype(np.float32)
    ty = (fy - np.floor(fy)).astype(np.float32)
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return (c00 * (1.0 - tx) + c10 * tx) * (1.0 - ty) + (c01 * (1.0 - tx) + c11 * tx) * ty


def _generate_volumetric_cloud_cubemap(size: int = 1024) -> Tuple[List[Image.Image], Image.Image]:
    """
    Synthesize a 100% mathematically seamless 6-face 3D-projected Overworld Cloud Cubemap
    (textures/environment/overworld_cubemap/cubemap_0.png .. cubemap_5.png) using Mojang's
    empirically verified 12/12-edge face orientation:
      - Face 0 (+Z): ( u, -v, +1)    Face 1 (+X): (+1, -v, -u)
      - Face 2 (-Z): (-u, -v, -1)    Face 3 (-X): (-1, -v, +u)
      - Face 4 (+Y zenith): ( u, +1,  v)
      - Face 5 (-Y nadir):  ( u, -1, -v)  [100% transparent so zero void-bowl artifact!]

    Features:
      - Curved planetary cloud dome projection (clouds naturally foreshorten toward the horizon!)
      - 30+ distinct, puffy, cauliflower-billowing cumulus cloud banks floating across deep blue sky
        (zero swirly blanket artifacts — crisp fair-weather shader sky!) + high silken cirrus wisps
      - 5-step directional light ray-marching for dramatic 3D sunlit tops & sculpted shaded bellies
      - Clean RGBA alpha transparency so Vibrant Visuals' dynamic day/sunset/night sky, round sun,
        round moon, and stars shine directly through the open sky!
      - Smoothstep horizon feathering + edge-bled transparent RGB for zero seam / dark-halo artifacts!
    """
    ns = 1024
    # Distinct fair-weather cumulus archipelago (clean islands separated by wide sapphire sky!)
    m_weather = normalize01(
        domain_warp_fbm((ns, ns), period=5, octaves=4, warp_period=4, warp_amp=0.04, seed=7421)
    ).astype(np.float32)
    # Multi-scale crisp cauliflower cumulus domes (inverted ridged FBM = puffy convex cloud crowns!)
    m_b1 = normalize01(fbm((ns, ns), period=10, octaves=4, seed=7422)).astype(np.float32)
    m_b2 = normalize01(fbm((ns, ns), period=22, octaves=4, seed=7423)).astype(np.float32)
    m_billow = normalize01((1.0 - np.abs(m_b1 * 2.0 - 1.0)) * 0.62 + (1.0 - np.abs(m_b2 * 2.0 - 1.0)) * 0.38).astype(np.float32)
    # Crisp fine cotton-edge micro-puffs
    m_detail = normalize01(fbm((ns, ns), period=44, octaves=4, seed=7424)).astype(np.float32)
    # High-altitude delicate brushed cirrus wisps
    m_cirrus = normalize01(
        domain_warp_fbm((ns, ns), period=(6, 24), octaves=4, warp_period=5, warp_amp=0.06, seed=7425)
    ).astype(np.float32)

    def _eval_cumulus(px: np.ndarray, pz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        w = _sample_periodic_bilinear(m_weather, px * 0.85, pz * 0.85)
        b = _sample_periodic_bilinear(m_billow, px * 1.20, pz * 1.20)
        d = _sample_periodic_bilinear(m_detail, px * 1.85, pz * 1.85)
        # Lush ~30-35% fair-weather coverage: plump billowing cumulus clouds across deep-blue sky!
        shape = w * 0.56 + b * 0.30 + d * 0.14
        cov = smoothstep(0.500, 0.685, shape)
        erode = (1.0 - d) * 0.26 * np.power(1.0 - cov, 0.82)
        dens = np.clip(cov - erode, 0.0, 1.0)
        dens = np.power(dens, 0.68).astype(np.float32)
        return dens, b

    def _render_directions(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
        """Evaluate volumetric cumulus + cirrus RGBA float32 [H, W, 4] for arbitrary 3D unit rays."""
        out = np.zeros(dx.shape + (4,), dtype=np.float32)
        # Edge-bled clean highlight RGB everywhere (prevents dark mipmap borders on alpha=0!)
        out[..., 0] = 0.96
        out[..., 1] = 0.97
        out[..., 2] = 0.99

        active = dy > 0.015
        if not np.any(active):
            return out

        ax = dx[active]
        ay = dy[active]
        az = dz[active]

        # Curved planetary cloud dome intersection (crisp overhead + natural foreshortening toward horizon!)
        R_earth = 8.5
        h_cum = 0.44
        t_cum = np.sqrt((R_earth * ay) ** 2 + 2.0 * R_earth * h_cum + h_cum * h_cum) - R_earth * ay
        px = ax * t_cum * 0.31 + 0.19
        pz = az * t_cum * 0.31 + 0.43

        dens, billow = _eval_cumulus(px, pz)

        # 5-step directional light marching toward sun direction (lx, lz) for crisp 3D cloud depth!
        lx, lz = 0.76, 0.48
        tau = dens * 0.85
        for k, wt in ((1, 0.42), (2, 0.30), (3, 0.22), (4, 0.14), (5, 0.08)):
            step = k * 0.015
            ds, _ = _eval_cumulus(px + lx * step, pz + lz * step)
            tau += ds * (wt * 3.25)

        beer = np.exp(-tau * 1.48)
        silver = np.clip((1.0 - np.exp(-dens * 5.2)) * 0.30, 0.0, 0.32)
        # Luminous pure-white sunlit cumulus tops + bold sculpted silver-slate shaded bellies!
        lit = np.clip(0.16 + 0.74 * beer + 0.34 * billow * beer + silver, 0.0, 1.0)

        # Clean neutral-silver palette so Vibrant Visuals lights them crisp white at noon & fiery gold at sunset!
        sh_r, sh_g, sh_b = 0.50, 0.57, 0.69   # Sculpted 3D cloud shadow belly
        hi_r, hi_g, hi_b = 1.00, 0.996, 0.990  # Luminous crisp sunlit cloud crown
        lit_c = np.power(lit, 0.82)
        cum_r = sh_r + (hi_r - sh_r) * lit_c
        cum_g = sh_g + (hi_g - sh_g) * lit_c
        cum_b = sh_b + (hi_b - sh_b) * lit_c

        # High-altitude delicate silken cirrus streaks in open blue gaps
        h_cir = 0.72
        t_cir = np.sqrt((R_earth * ay) ** 2 + 2.0 * R_earth * h_cir + h_cir * h_cir) - R_earth * ay
        cx = ax * t_cir * 0.18 + 0.52
        cz = az * t_cir * 0.18 + 0.29
        cir_n = _sample_periodic_bilinear(m_cirrus, cx, cz)
        cir_a = smoothstep(0.64, 0.91, cir_n) * 0.30

        # Smoothstep vertical horizon feathering + gentle atmospheric distance melt (zero seams!)
        horiz_fade = smoothstep(0.020, 0.125, ay)
        dist_soft = np.exp(-t_cum * 0.035)
        cum_a = np.clip(dens * 0.98 * horiz_fade * (0.50 + 0.50 * dist_soft), 0.0, 0.98)
        cir_a = np.clip(cir_a * horiz_fade * np.exp(-t_cir * 0.030), 0.0, 0.34)

        # Composite cumulus OVER wispy high cirrus
        a_tot = cum_a + cir_a * (1.0 - cum_a)
        inv_a = np.where(a_tot > 1e-4, 1.0 / np.maximum(a_tot, 1e-4), 0.0)
        cir_w = cir_a * (1.0 - cum_a)
        r_tot = (cum_r * cum_a + 0.98 * cir_w) * inv_a
        g_tot = (cum_g * cum_a + 0.99 * cir_w) * inv_a
        b_tot = (cum_b * cum_a + 1.00 * cir_w) * inv_a

        vis = smoothstep(0.0, 0.035, a_tot)
        out_r = 0.96 * (1.0 - vis) + r_tot * vis
        out_g = 0.97 * (1.0 - vis) + g_tot * vis
        out_b = 0.99 * (1.0 - vis) + b_tot * vis

        out[active, 0] = np.clip(out_r, 0.0, 1.0)
        out[active, 1] = np.clip(out_g, 0.0, 1.0)
        out[active, 2] = np.clip(out_b, 0.0, 1.0)
        out[active, 3] = np.clip(a_tot, 0.0, 1.0)
        return out

    lin = (((np.arange(size, dtype=np.float32) + 0.5) / size) * 2.0 - 1.0)
    uu, vv = np.meshgrid(lin, lin)
    ones = np.ones_like(uu)

    # Empirically verified 12/12 edge-matched Mojang cubemap face directions!
    face_vecs = [
        (uu,   -vv,  ones),   # 0: +Z (South/Front)
        (ones, -vv,  -uu),    # 1: +X (East/Right)
        (-uu,  -vv,  -ones),  # 2: -Z (North/Back)
        (-ones, -vv, uu),     # 3: -X (West/Left)
        (uu,   ones, vv),     # 4: +Y (Top/Zenith)
        (uu,  -ones, -vv),    # 5: -Y (Bottom/Nadir - 100% transparent)
    ]

    faces_arr: List[np.ndarray] = []
    for fidx, (fx, fy, fz) in enumerate(face_vecs):
        if fidx == 5:
            arr = np.zeros((size, size, 4), dtype=np.uint8)
            arr[..., 0], arr[..., 1], arr[..., 2] = 240, 245, 252
            faces_arr.append(arr)
            continue
        inv_l = 1.0 / np.sqrt(fx * fx + fy * fy + fz * fz)
        rgba_f = _render_directions(fx * inv_l, fy * inv_l, fz * inv_l)
        faces_arr.append((np.clip(rgba_f, 0.0, 1.0) * 255.0).astype(np.uint8))

    # Verify mathematical edge seamlessness across all 8 active sky edges (0-1-2-3 ring + 4 top)!
    def _edge_diff(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))

    seam_checks = [
        ("0.R-1.L", _edge_diff(faces_arr[0][:, -1], faces_arr[1][:, 0])),
        ("1.R-2.L", _edge_diff(faces_arr[1][:, -1], faces_arr[2][:, 0])),
        ("2.R-3.L", _edge_diff(faces_arr[2][:, -1], faces_arr[3][:, 0])),
        ("3.R-0.L", _edge_diff(faces_arr[3][:, -1], faces_arr[0][:, 0])),
        ("4.B-0.T", _edge_diff(faces_arr[4][-1, :], faces_arr[0][0, :])),
        ("4.R-1.T", _edge_diff(faces_arr[4][:, -1][::-1], faces_arr[1][0, :])),
        ("4.T-2.T", _edge_diff(faces_arr[4][0, :][::-1], faces_arr[2][0, :])),
        ("4.L-3.T", _edge_diff(faces_arr[4][:, 0], faces_arr[3][0, :])),
    ]
    max_seam = max(d for _, d in seam_checks)
    print(f"[1024_3d] Cubemap 8-edge sky seam verification: max_diff={max_seam:.2f}/255 ({seam_checks})", flush=True)
    assert max_seam < 3.0, f"Cubemap seam mismatch! {seam_checks}"

    faces_img = [Image.fromarray(a, mode="RGBA") for a in faces_arr]

    # Render a stitched Day + Golden-Sunset 360-deg sky panorama preview for visual inspection!
    pw, ph = 1440, 720
    az_g = np.linspace(-math.pi, math.pi, pw, endpoint=False, dtype=np.float32)[None, :]
    el_g = np.linspace(math.pi * 0.49, 0.0, ph // 2, dtype=np.float32)[:, None]
    p_dx = np.cos(el_g) * np.sin(az_g)
    p_dy = np.sin(el_g) * np.ones_like(az_g)
    p_dz = np.cos(el_g) * np.cos(az_g)
    sky_rgba = _render_directions(p_dx, p_dy, p_dz)

    # Top half = Vibrant Midday Sky + Crisp Round Sun; Bottom half = Golden Sunset Sky + Round Sun!
    t_sky = np.clip(p_dy, 0.0, 1.0)
    day_bg = np.stack([
        (148 + (22 - 148) * np.power(t_sky, 0.55)) / 255.0,
        (200 + (88 - 200) * np.power(t_sky, 0.55)) / 255.0,
        (242 + (202 - 242) * np.power(t_sky, 0.55)) / 255.0,
    ], axis=-1)
    # Add crisp round midday sun at (az=0.35, el=0.58)
    s_ang_d = np.arccos(np.clip(
        p_dx * math.cos(0.58) * math.sin(0.35) + p_dy * math.sin(0.58) + p_dz * math.cos(0.58) * math.cos(0.35),
        -1.0, 1.0
    ))
    day_sun = smoothstep(0.055, 0.048, s_ang_d)
    day_glow = np.exp(-s_ang_d / 0.14) * 0.22
    day_bg = np.clip(day_bg + day_sun[..., None] * np.array([1.0, 0.99, 0.92]) + day_glow[..., None] * np.array([1.0, 0.95, 0.80]), 0.0, 1.0)
    day_comp = day_bg * (1.0 - sky_rgba[..., 3:4]) + sky_rgba[..., :3] * sky_rgba[..., 3:4]

    sun_bg = np.stack([
        (255 + (68 - 255) * np.power(t_sky, 0.45)) / 255.0,
        (142 + (68 - 142) * np.power(t_sky, 0.45)) / 255.0,
        (62 + (128 - 62) * np.power(t_sky, 0.45)) / 255.0,
    ], axis=-1)
    s_ang_s = np.arccos(np.clip(
        p_dx * math.cos(0.18) * math.sin(0.0) + p_dy * math.sin(0.18) + p_dz * math.cos(0.18) * math.cos(0.0),
        -1.0, 1.0
    ))
    sun_disc = smoothstep(0.072, 0.064, s_ang_s)
    sun_mie = np.exp(-s_ang_s / 0.34) * 0.65
    sun_bg = np.clip(sun_bg + sun_disc[..., None] * np.array([1.0, 0.96, 0.80]) + sun_mie[..., None] * np.array([1.0, 0.68, 0.28]), 0.0, 1.0)
    # Warm golden sunset tint on volumetric clouds (simulating directional_light_contribution: 0.85!)
    sunset_cloud = np.clip(sky_rgba[..., :3] * np.array([1.08, 0.78, 0.56]) + 0.06 * np.array([1.0, 0.55, 0.25]), 0.0, 1.0)
    sun_comp = sun_bg * (1.0 - sky_rgba[..., 3:4]) + sunset_cloud * sky_rgba[..., 3:4]

    pano = np.vstack([
        (np.clip(day_comp, 0.0, 1.0) * 255.0).astype(np.uint8),
        (np.clip(sun_comp, 0.0, 1.0) * 255.0).astype(np.uint8),
    ])
    return faces_img, Image.fromarray(pano, mode="RGB")


def _make_default_cubemap_json() -> dict:
    """
    Official Bedrock 1.21.130+ Vibrant Visuals Cubemap Lighting Config (minecraft:default_cubemap):
    Automatically applies to ALL Overworld biomes without breaking 1.21.120 biome schemas!
    - Midday: crisp 3D-textured sunlit white cumulus (3.4 lux prevents clipping highlights!)
    - Sunrise/Sunset: clouds catch rich warm amber-gold directional sunlight (0.90 contribution!)
    - Midnight: drops cleanly to 0.10 lux so clouds turn deep dark indigo under twinkling stars!
    """
    return {
        "format_version": "1.21.130",
        "minecraft:cubemap_settings": {
            "description": {
                "identifier": "minecraft:default_cubemap",
            },
            "lighting": {
                "ambient_light_illuminance": {
                    "0.0": 3.4,
                    "0.16": 3.1,
                    "0.22": 2.1,
                    "0.26": 1.6,
                    "0.30": 0.38,
                    "0.36": 0.12,
                    "0.50": 0.10,
                    "0.64": 0.12,
                    "0.70": 0.38,
                    "0.74": 1.6,
                    "0.78": 2.1,
                    "0.84": 3.1,
                    "1.0": 3.4,
                },
                "sky_light_contribution": 0.72,
                "directional_light_contribution": 1.0,
                "affected_by_atmospheric_scattering": True,
                "affected_by_volumetric_scattering": True,
            },
        },
    }


def _boost_normal_3d(norm_u8: np.ndarray, boost: float = 1.75) -> np.ndarray:
    """Strongly sculpt DirectX -Y tangent-space normal XY slopes for unmistakable 3D depth relief."""
    nf = (norm_u8.astype(np.float32) - 128.0) / 127.0
    nx = nf[:, :, 0] * boost
    ny = nf[:, :, 1] * boost
    nz = np.maximum(nf[:, :, 2], 0.12)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    out = np.empty_like(norm_u8)
    out[:, :, 0] = np.clip(np.round(nx * inv_len * 127.0 + 128.0), 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(np.round(ny * inv_len * 127.0 + 128.0), 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(np.round(nz * inv_len * 127.0 + 128.0), 128, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# 2. God-Rays, Deep Shadows, Silky Water & Per-Biome Atmospheric Fog Tuning
# ---------------------------------------------------------------------------

def _tune_biome_fog(raw: dict, density_scale: float = 1.0) -> dict:
    """
    v3.5 LIGHTER, CLEANER BIOME FOG + RAZOR-SHARP VOLUMETRIC GOD-RAYS!
    - Trimmed Overworld volumetric max_density ~35% (0.072..0.148) & pushed distance fog_start far
      back (0.46..0.65) so mountain ridges & valleys stay rich and clear instead of hazy!
    - Tighter forward-scattering Henyey-Greenstein (g=0.935 in sunlit forests) keeps off-axis air
      virtually crystal clear while still carving vivid sunlit volumetric shafts through tree canopies!
    - Zero light-killing absorption ([0.0, 0.0, 0.0]) in sunlit Overworld biomes so shafts stay pure.
    """
    d = json.loads(json.dumps(raw))
    fs = d.get("minecraft:fog_settings", {})
    ident = fs.get("description", {}).get("identifier", "").lower()

    # Curated v3.5 cleaner biome-matched forest & cave mist + razor-sharp god-ray profiles:
    # (key, fog_start, fog_color, air_density, scattering_rgb, absorption_rgb, hg_g)
    biome_profiles = [
        ("dappled_forest", 0.46, "#E69E60", 0.130, [0.78, 0.48, 0.20], [0.0, 0.0, 0.0], 0.935),
        ("birch_forest",   0.52, "#C2E4A2", 0.112, [0.64, 0.78, 0.38], [0.0, 0.0, 0.0], 0.935),
        ("flower_forest",  0.54, "#CEE8BA", 0.105, [0.70, 0.76, 0.52], [0.0, 0.0, 0.0], 0.935),
        ("dark_forest",    0.38, "#45785B", 0.148, [0.30, 0.72, 0.46], [0.0, 0.0, 0.0], 0.940),
        ("bamboo_jungle",  0.44, "#86D896", 0.132, [0.48, 0.78, 0.42], [0.0, 0.0, 0.0], 0.935),
        ("jungle",         0.42, "#4CC89B", 0.140, [0.30, 0.76, 0.56], [0.0, 0.0, 0.0], 0.935),
        ("redwood_taiga",  0.44, "#A69E7C", 0.135, [0.72, 0.62, 0.38], [0.0, 0.0, 0.0], 0.935),
        ("taiga",          0.48, "#6CA8BE", 0.120, [0.38, 0.64, 0.78], [0.0, 0.0, 0.0], 0.930),
        ("cherry",         0.50, "#F6B4D4", 0.118, [0.80, 0.48, 0.66], [0.0, 0.0, 0.0], 0.935),
        ("pale_garden",    0.26, "#9AA2B2", 0.168, [0.58, 0.62, 0.70], [0.014, 0.014, 0.014], 0.90),
        ("swamp",          0.34, "#5A7E50", 0.152, [0.44, 0.70, 0.30], [0.004, 0.003, 0.006], 0.92),
        ("mangrove",       0.36, "#488E78", 0.148, [0.34, 0.72, 0.56], [0.004, 0.002, 0.004], 0.92),
        ("forest",         0.48, "#78C88E", 0.125, [0.44, 0.78, 0.46], [0.0, 0.0, 0.0], 0.935),
        ("sulfur_caves",   0.24, "#94C236", 0.145, [0.60, 0.76, 0.14], [0.010, 0.008, 0.018], 0.85),
        ("ice_caves",      0.24, "#62B4F6", 0.138, [0.26, 0.60, 0.86], [0.010, 0.006, 0.003], 0.87),
        ("lush_caves",     0.28, "#66CCA6", 0.132, [0.34, 0.76, 0.56], [0.008, 0.004, 0.006], 0.87),
        ("deep_dark",      0.16, "#0B1926", 0.115, [0.05, 0.14, 0.20], [0.036, 0.028, 0.024], 0.78),
        ("snow",           0.54, "#B4D8FA", 0.092, [0.48, 0.62, 0.78], [0.0, 0.0, 0.0], 0.930),
        ("frozen",         0.54, "#A8D0F6", 0.092, [0.44, 0.60, 0.78], [0.0, 0.0, 0.0], 0.930),
        ("ice",            0.54, "#9ED0FF", 0.092, [0.40, 0.62, 0.80], [0.0, 0.0, 0.0], 0.930),
        ("mountain",       0.60, "#B4D2EE", 0.080, [0.56, 0.66, 0.76], [0.0, 0.0, 0.0], 0.935),
        ("meadow",         0.56, "#C2E6C6", 0.092, [0.62, 0.76, 0.50], [0.0, 0.0, 0.0], 0.935),
        ("desert",         0.56, "#EDC07A", 0.094, [0.78, 0.58, 0.28], [0.0, 0.0, 0.0], 0.930),
        ("badlands",       0.54, "#E2945E", 0.102, [0.78, 0.46, 0.24], [0.0, 0.0, 0.0], 0.930),
        ("savanna",        0.56, "#E4C482", 0.094, [0.76, 0.62, 0.32], [0.0, 0.0, 0.0], 0.935),
        ("mushroom",       0.46, "#B892DC", 0.112, [0.62, 0.40, 0.78], [0.0, 0.0, 0.0], 0.920),
        ("ocean",          0.65, "#96CEF0", 0.072, [0.44, 0.62, 0.76], [0.0, 0.0, 0.0], 0.930),
        ("river",          0.60, "#A6D6EC", 0.085, [0.54, 0.68, 0.66], [0.0, 0.0, 0.0], 0.935),
        ("beach",          0.64, "#C2E0F0", 0.078, [0.64, 0.68, 0.56], [0.0, 0.0, 0.0], 0.930),
        ("plains",         0.58, "#C4E2D4", 0.082, [0.64, 0.72, 0.50], [0.0, 0.0, 0.0], 0.935),
    ]
    is_dim = any(k in ident for k in ("nether", "crimson", "warped", "soulsand", "basalt", "end"))
    if is_dim:
        # Nether & End fogs are authored directly by install_nether_java_and_end_galaxy_v35!
        return d

    chosen = (0.56, "#BEE0D2", 0.090, [0.62, 0.72, 0.52], [0.0, 0.0, 0.0], 0.935)
    for key, fstart, fcol, adens, scat, absorb, hgg in biome_profiles:
        if key in ident:
            chosen = (fstart, fcol, adens, scat, absorb, hgg)
            break

    fstart, fcol, adens, scat, absorb, hgg = chosen
    is_cave = any(k in ident for k in ("cave", "deep_dark"))
    dist = fs.get("distance", {})
    if isinstance(dist, dict) and "air" in dist and isinstance(dist["air"], dict):
        dist["air"]["fog_start"] = fstart
        dist["air"]["fog_end"] = 1.0
        dist["air"]["fog_color"] = fcol

    vol = fs.get("volumetric", {})
    ds = vol.get("density", {})
    if isinstance(ds, dict):
        if "air" in ds and isinstance(ds["air"], dict):
            ds["air"]["max_density"] = round(adens * density_scale, 5)
            if is_cave:
                ds["air"]["uniform"] = True
                ds["air"].pop("max_density_height", None)
                ds["air"].pop("zero_density_height", None)
            else:
                # Official Bedrock schema: omit 'uniform' when setting height-banded canopy fog!
                ds["air"].pop("uniform", None)
                ds["air"]["max_density_height"] = 112.0
                ds["air"]["zero_density_height"] = 230.0
        if "water" in ds and isinstance(ds["water"], dict):
            # Crystal-clear turquoise-gold underwater god-rays piercing down to the seabed!
            ds["water"]["max_density"] = 0.105
            ds["water"]["uniform"] = True
            ds["water"].pop("max_density_height", None)
            ds["water"].pop("zero_density_height", None)
    mc = vol.get("media_coefficients", {})
    if isinstance(mc, dict):
        if "air" in mc and isinstance(mc["air"], dict):
            mc["air"]["scattering"] = scat
            mc["air"]["absorption"] = absorb
        if "water" in mc and isinstance(mc["water"], dict):
            mc["water"]["scattering"] = [0.058, 0.175, 0.230]
            mc["water"]["absorption"] = [0.022, 0.008, 0.005]
    hg = vol.get("henyey_greenstein_g", {})
    if isinstance(hg, dict):
        if "air" in hg and isinstance(hg["air"], dict):
            hg["air"]["henyey_greenstein_g"] = hgg
        if "water" in hg and isinstance(hg["water"], dict):
            hg["water"]["henyey_greenstein_g"] = 0.88
    return d


def _tune_silky_water_with_caustics(raw: dict, octaves: int = 22) -> dict:
    """
    Schema-validated silky multi-octave ocean & river waves + NON-REPETITIVE wide-area optical caustics!
    caustics.scale = 0.14 stretches ONE multi-scale optical tile across ~7x7 blocks = 49 sq blocks!
    All parameters strictly within Bedrock 1.21.120+ schema bounds and caustics identical across all biomes.
    """
    d = json.loads(json.dumps(raw))
    ws = d.get("minecraft:water_settings", {})
    ident = ws.get("description", {}).get("identifier", "").lower()

    is_deep = any(k in ident for k in ("deep", "cold_ocean", "temperate_ocean", "frozen_ocean"))
    is_warm_ocean = any(k in ident for k in ("warm_ocean", "lukewarm_ocean"))
    is_swamp = any(k in ident for k in ("swamp", "mangrove", "murk"))

    if is_swamp:
        ws["particle_concentrations"] = {
            "cdom": 2.2,
            "chlorophyll": 1.6,
            "suspended_sediment": 2.0,
        }
        ws["waves"] = {
            "enabled": True,
            "depth": 0.20,
            "direction_increment": 72.0,
            "frequency": 1.40,
            "frequency_scaling": 1.16,
            "mix": 0.28,
            "octaves": octaves,
            "pull": 0.14,
            "shape": 1.18,
            "speed": 0.72,
            "speed_scaling": 1.03,
        }
    elif is_deep:
        ws["particle_concentrations"] = {
            "cdom": 0.18,
            "chlorophyll": 0.16,
            "suspended_sediment": 0.08,
        }
        ws["waves"] = {
            "enabled": True,
            "depth": 0.56,
            "direction_increment": 78.0,
            "frequency": 1.35,
            "frequency_scaling": 1.18,
            "mix": 0.24,
            "octaves": octaves,
            "pull": 0.30,
            "shape": 1.42,
            "speed": 1.45,
            "speed_scaling": 1.04,
        }
    elif is_warm_ocean:
        ws["particle_concentrations"] = {
            "cdom": 0.07,
            "chlorophyll": 0.11,
            "suspended_sediment": 0.04,
        }
        ws["waves"] = {
            "enabled": True,
            "depth": 0.44,
            "direction_increment": 76.0,
            "frequency": 1.50,
            "frequency_scaling": 1.18,
            "mix": 0.24,
            "octaves": octaves,
            "pull": 0.26,
            "shape": 1.36,
            "speed": 1.35,
            "speed_scaling": 1.04,
        }
    else:
        # Rivers, beaches, lakes, plains — crystal-clear rippling turquoise water with golden sun reflections!
        ws["particle_concentrations"] = {
            "cdom": 0.12,
            "chlorophyll": 0.12,
            "suspended_sediment": 0.06,
        }
        ws["waves"] = {
            "enabled": True,
            "depth": 0.34,
            "direction_increment": 74.0,
            "frequency": 1.65,
            "frequency_scaling": 1.18,
            "mix": 0.26,
            "octaves": octaves,
            "pull": 0.22,
            "shape": 1.30,
            "speed": 1.55,
            "speed_scaling": 1.04,
        }

    # Wide-area (scale=0.14 -> ~7x7 blocks per tile!), luminous (power=2.6), smooth (0.065s/frame) caustics!
    ws["caustics"] = {
        "enabled": True,
        "frame_length": 0.065,
        "power": 2.6,
        "scale": 0.14,
        "texture": "textures/environment/water_caustics",
    }
    return d


def _tune_godray_atmospherics(raw: dict) -> dict:
    """
    v3.5 CRYSTAL-CLEAR LATE-MORNING TO NOON SKY + RADIANT GOLDEN-HOUR GOD-RAYS!
    - Midday & late-morning (0.86..1.0 / 0.0..0.14): sun_mie_strength dropped to 0.14..0.22 and
      sun_glare_shape tightened to 24.0 -> completely eliminates oversized midday milky haze!
    - Sunrise (0.75) & Golden Sunset (0.25): rich warm golden Mie glow (2.75 / 3.05, shape 8.0)
      so dramatic crepuscular rays bloom across forest canopies when the sun is low!
    """
    d = json.loads(json.dumps(raw))
    a = d.get("minecraft:atmosphere_settings", {})
    ident = a.get("description", {}).get("identifier", "").lower()
    if any(k in ident for k in ("end", "nether", "crimson", "warped", "soulsand", "basalt")):
        return d

    a["horizon_blend_stops"] = {
        "min": {"0.0": 0.0, "1.0": 0.0},
        "start": {
            "0.0": 0.84,
            "0.12": 0.78,
            "0.20": 0.54,
            "0.25": 0.38,
            "0.33": 0.26,
            "0.50": 0.26,
            "0.75": 0.36,
            "0.82": 0.64,
            "0.88": 0.78,
            "1.0": 0.84,
        },
        "mie_start": {
            "0.0": 0.30,
            "0.12": 0.40,
            "0.20": 0.80,
            "0.25": 0.98,
            "0.34": 0.50,
            "0.66": 0.50,
            "0.75": 0.98,
            "0.82": 0.76,
            "0.88": 0.40,
            "1.0": 0.30,
        },
        "max": {"0.0": 0.25, "1.0": 0.25},
    }
    a["rayleigh_strength"] = {
        "0.0": 9.8,
        "0.14": 9.2,
        "0.25": 5.0,
        "0.35": 3.8,
        "0.65": 3.8,
        "0.75": 5.0,
        "0.86": 9.2,
        "1.0": 9.8,
    }
    # Ultra-clear late-morning to noon (0.14..0.22) -> blazing golden sunrise/sunset (2.75 / 3.05)!
    a["sun_mie_strength"] = {
        "0.0": 0.14,
        "0.12": 0.22,
        "0.18": 1.35,
        "0.22": 2.45,
        "0.25": 3.05,
        "0.29": 1.15,
        "0.34": 0.0,
        "0.66": 0.0,
        "0.71": 1.10,
        "0.75": 2.75,
        "0.79": 1.95,
        "0.84": 0.65,
        "0.88": 0.22,
        "1.0": 0.14,
    }
    a["moon_mie_strength"] = {
        "0.0": 0.0,
        "0.32": 0.22,
        "0.50": 0.34,
        "0.68": 0.22,
        "1.0": 0.0,
    }
    # Tight crisp sun disc at noon (24.0!) -> wide dramatic golden halo at sunrise/sunset (8.0)!
    a["sun_glare_shape"] = {
        "0.0": 24.0,
        "0.12": 19.0,
        "0.19": 11.0,
        "0.25": 8.0,
        "0.31": 5.5,
        "0.35": 4.0,
        "0.65": 4.0,
        "0.70": 5.5,
        "0.75": 8.0,
        "0.81": 11.5,
        "0.88": 19.0,
        "1.0": 24.0,
    }
    a["sky_zenith_color"] = {
        "0.0": [16, 78, 202],
        "0.16": [34, 92, 188],
        "0.23": [78, 72, 132],
        "0.28": [34, 34, 74],
        "0.35": [6, 12, 30],
        "0.50": [4, 9, 24],
        "0.65": [6, 12, 30],
        "0.72": [38, 38, 78],
        "0.78": [86, 78, 136],
        "0.86": [36, 94, 190],
        "1.0": [16, 78, 202],
    }
    a["sky_horizon_color"] = {
        "0.0": [126, 188, 242],
        "0.14": [174, 206, 236],
        "0.21": [255, 170, 96],
        "0.25": [255, 134, 54],
        "0.29": [192, 92, 58],
        "0.35": [28, 40, 74],
        "0.50": [12, 22, 48],
        "0.65": [28, 40, 74],
        "0.71": [198, 102, 64],
        "0.75": [255, 148, 72],
        "0.80": [255, 184, 114],
        "0.88": [176, 206, 236],
        "1.0": [126, 188, 242],
    }
    return d


def _tune_shadow_lighting(raw: dict) -> dict:
    """
    v3.5 Balanced Midday Clarity + Peak Golden-Morning/Afternoon Diagonal God-Rays:
    - 44-deg uniform orbital tilt across ALL biomes
    - Clean 118 lux at noon (0.0) & 124 lux late morning (0.88) so midday air stays crisp & fog-free,
      peaking at 136 lux in golden morning (0.80) & afternoon (0.19) for cinematic sunbeams!
    """
    d = json.loads(json.dumps(raw))
    ls = d.get("minecraft:lighting_settings", {})
    ident = ls.get("description", {}).get("identifier", "").lower()

    orb = ls.get("directional_lights", {}).get("orbital", {})
    orb["orbital_offset_degrees"] = 44.0
    ls["emissive"] = {"desaturation": 0.02}
    if any(k in ident for k in ("nether", "crimson", "warped", "soulsand", "basalt", "end")):
        return d

    orb["sun"] = {
        "illuminance": {
            "0.0": 118.0,
            "0.12": 124.0,
            "0.19": 136.0,
            "0.25": 92.0,
            "0.285": 10.0,
            "0.298": 0.0,
            "0.702": 0.0,
            "0.715": 10.0,
            "0.75": 92.0,
            "0.80": 136.0,
            "0.88": 124.0,
            "1.0": 118.0,
        },
        "color": {
            "0.0": [255, 244, 218],
            "0.14": [255, 224, 168],
            "0.21": [255, 172, 86],
            "0.25": [255, 138, 52],
            "0.29": [255, 102, 36],
            "0.50": [255, 114, 44],
            "0.71": [255, 110, 42],
            "0.75": [255, 148, 64],
            "0.80": [255, 192, 114],
            "0.88": [255, 232, 192],
            "1.0": [255, 244, 218],
        },
    }
    orb["moon"] = {
        "illuminance": {
            "0.0": 0.0, "0.28": 0.0, "0.32": 0.72, "0.50": 0.96, "0.68": 0.72, "0.72": 0.0, "1.0": 0.0,
        },
        "color": {"0.0": [156, 192, 255], "1.0": [156, 192, 255]},
    }
    ls["ambient"] = {"color": "#80A2D8", "illuminance": 0.018}
    ls["sky"] = {"intensity": 0.24}
    return d


def _tune_realism_color_grading(raw: dict) -> dict:
    """
    Uniform ACES filmic tone curve + silky unclipped sun-facing highlights +
    deep velvety cool-tinted cinematic shadows!
    """
    d = json.loads(json.dumps(raw))
    cg = d.get("minecraft:color_grading_settings", {})
    ident = cg.get("description", {}).get("identifier", "").lower()
    cg["tone_mapping"] = {"operator": "aces"}
    if any(k in ident for k in ("nether", "end", "deep_dark")):
        return d

    is_cold = any(k in ident for k in ("snow", "cold", "ice", "taiga"))
    is_warm = any(k in ident for k in ("desert", "badlands", "savanna"))
    temp_k = 6200.0 if is_cold else (5150.0 if is_warm else 5750.0)
    cg["color_grading"] = {
        "midtones": {
            "contrast": [1.11, 1.11, 1.10],
            "gain": [1.02, 1.01, 0.98] if not is_cold else [0.99, 1.01, 1.04],
            "gamma": [2.2, 2.2, 2.2],
            "offset": [0.0, 0.0, 0.0],
            "saturation": [1.14, 1.15, 1.09],
        },
        "highlights": {
            "enabled": True,
            "highlightsMin": 1.08,
            "contrast": [1.03, 1.03, 1.02],
            "gain": [0.98, 0.95, 0.89] if not is_cold else [0.96, 0.97, 0.99],
            "gamma": [2.2, 2.2, 2.2],
            "offset": [0.0, 0.0, 0.0],
            "saturation": [1.08, 1.05, 1.01],
        },
        "shadows": {
            "enabled": True,
            "shadowsMax": 0.36,
            "contrast": [1.14, 1.13, 1.15],
            "gain": [0.80, 0.83, 0.91],
            "gamma": [2.2, 2.2, 2.2],
            "offset": [0.0, 0.0, 0.0],
            "saturation": [1.08, 1.07, 1.10],
        },
        "temperature": {"enabled": True, "temperature": temp_k, "type": "color_temperature"},
    }
    return d


# ---------------------------------------------------------------------------
# 3. Main Hybrid 1024x Full-3D-PBR Builder
# ---------------------------------------------------------------------------

def _is_pot(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _nearest_pot(v: int, max_pot: int = 1024, min_pot: int = 16) -> int:
    pots = [p for p in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192) if min_pot <= p <= max_pot]
    return min(pots, key=lambda p: abs(p - v))


def _convert_pot_1024_pbr(src: Path, dst: Path, is_normal: bool, is_mer: bool) -> None:
    """Convert a 1028px master PNG to strict Power-of-Two 1024px (boosts normal 3D relief 1.75x!)."""
    im = Image.open(src)
    arr = np.asarray(im)
    h, w = arr.shape[:2]

    if "colormap" in src.parts:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return

    is_fb = h > w and (h % w == 0) and (h // w) >= 2 and ("entity" not in src.parts)
    if is_fb:
        n_frames = h // w
        new_w = _nearest_pot(w, max_pot=1024)
        while new_w * n_frames > 8192 and new_w > 16:
            new_w //= 2
        new_h = new_w * n_frames
    else:
        n_frames = 1
        new_w = _nearest_pot(w, max_pot=1024)
        new_h = _nearest_pot(h, max_pot=1024)

    if new_w == w and new_h == h:
        out_arr = arr.copy()
    elif is_normal:
        out_arr = _resize_array(arr, new_h, new_w, is_flipbook=is_fb, n_frames=n_frames, is_normal=True, is_mer=False)
        out_arr = renormalize_normal(out_arr)
    elif is_mer:
        out_arr = _resize_array(arr, new_h, new_w, is_flipbook=is_fb, n_frames=n_frames, is_normal=False, is_mer=True)
    else:
        out_arr = _resize_array(arr, new_h, new_w, is_flipbook=is_fb, n_frames=n_frames, is_normal=False, is_mer=False)

    if is_normal:
        out_arr = _boost_normal_3d(out_arr, boost=1.75)

    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if out_arr.ndim == 2 else ("RGBA" if out_arr.shape[2] == 4 else "RGB")
    Image.fromarray(out_arr, mode=mode).save(dst, format="PNG", compress_level=6)


def _save_arr(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if arr.ndim == 2 else ("RGBA" if arr.shape[2] == 4 else "RGB")
    Image.fromarray(arr, mode=mode).save(dst, format="PNG", compress_level=6)


def build_1024_3d_realism_pack() -> Path:
    t0 = time.perf_counter()
    if STAGE_ROOT.exists():
        shutil.rmtree(STAGE_ROOT)
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)

    vibrant_src = PACK_ROOT / "subpacks" / "vibrant"  # Verified 256x Full 3D PBR source!
    inv = json.loads((PROJECT_ROOT / "ref/vanilla_inventory.json").read_text())
    tint_by_path: Dict[str, str] = {}
    for wval in inv["workers"].values():
        items = wval if isinstance(wval, list) else (wval.get("textures", []) if isinstance(wval, dict) else [])
        for e in items:
            if isinstance(e, dict) and "pack_path" in e:
                tint_by_path[e["pack_path"] + ".png"] = e.get("tint_mode", "none")

    # 1. Manifest: v3.5 Clear Midday Sky, Swaying Grass & Aquatic Plants, 1024x Swords/Armor, Java Nether & Galaxy End
    manifest = {
        "format_version": 2,
        "header": {
            "name": "Vibrant Ultra — 1024x 3D Realism v3.5 (Sway, 1024 Gear, Nether & End)",
            "description": (
                "v3.5 Realism Overhaul: Balanced lighter fog & crystal-clear late-morning to noon sky with "
                "golden-hour volumetric god-rays, 16-frame animated wind-swaying grass/ferns & underwater "
                "seagrass/kelp/living corals/sea_pickle/waterlily, ALL 7 swords & ALL armor sets at 1024x "
                "full 3D PBR, authentic Java-feel 5-biome Nether, Cosmic Galaxy The End (1024x Galaxy sky + "
                "live animated Spiral Galaxy Quasar End Flash), non-repeating caustics & 5 PBR reflection types!"
            ),
            "uuid": REALISM_HEADER_UUID,
            "version": [3, 5, 0],
            "min_engine_version": [1, 21, 120],
        },
        "modules": [
            {
                "description": "Vibrant Ultra 1024x 3D Realism v3.5 Sway, 1024 Gear, Java Nether & Galaxy End Module",
                "type": "resources",
                "uuid": REALISM_MODULE_UUID,
                "version": [3, 5, 0],
            }
        ],
        "capabilities": ["pbr"],
        "subpacks": [
            {
                "folder_name": "smooth_64x",
                "name": "Android Smooth 64x 3D PBR + Sway, Gear, Nether & End (Lightweight)",
                "memory_tier": 4,
            },
            {
                "folder_name": "realism_1024_3d",
                "name": "1024x 3D Realism + Sway, 1024 Gear, Nether & End (Flagship)",
                "memory_tier": 12,
            },
        ],
    }
    (STAGE_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(PACK_ROOT / "pack_icon.png", STAGE_ROOT / "pack_icon.png")

    # 2. Write Upgraded Vibrant Visuals JSONs (Cubemap Lighting, God-Rays, Deep Shadows, Silky Water, 40 Biome Fogs!)
    shutil.copytree(PACK_ROOT / "biomes", STAGE_ROOT / "biomes")
    shutil.copytree(PACK_ROOT / "pbr", STAGE_ROOT / "pbr")
    # Tune pbr/global.json fallbacks so held items, tools & actors also exhibit crisp specular IBL reflections!
    pbr_g = json.loads((STAGE_ROOT / "pbr/global.json").read_text())
    pbr_g["minecraft:pbr_fallback_settings"] = {
        "blocks": {"global_metalness_emissive_roughness_subsurface": [0, 0, 185, 0]},
        "actors": {"global_metalness_emissive_roughness_subsurface": [0, 0, 160, 16]},
        "particles": {"global_metalness_emissive_roughness_subsurface": [0, 0, 225, 0]},
        "items": {"global_metalness_emissive_roughness_subsurface": [16, 0, 118, 0]},
    }
    (STAGE_ROOT / "pbr/global.json").write_text(json.dumps(pbr_g, indent=2) + "\n", encoding="utf-8")
    shutil.copytree(PACK_ROOT / "shadows", STAGE_ROOT / "shadows")

    # Dynamic Vibrant Visuals cubemap lighting (1.21.130+ / 26.x: minecraft:default_cubemap applies to ALL Overworld biomes!)
    (STAGE_ROOT / "cubemaps").mkdir(parents=True, exist_ok=True)
    (STAGE_ROOT / "cubemaps/cubemap.json").write_text(
        json.dumps(_make_default_cubemap_json(), indent=2) + "\n", encoding="utf-8"
    )

    for sub, fn in [
        ("atmospherics", _tune_godray_atmospherics),
        ("lighting", _tune_shadow_lighting),
        ("color_grading", _tune_realism_color_grading),
    ]:
        (STAGE_ROOT / sub).mkdir(parents=True, exist_ok=True)
        for p in sorted((PACK_ROOT / sub).glob("*.json")):
            out = fn(json.loads(p.read_text()))
            (STAGE_ROOT / sub / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Local lighting (warm campfires/lanterns/torches)
    (STAGE_ROOT / "local_lighting").mkdir(parents=True, exist_ok=True)
    ll = json.loads((PACK_ROOT / "local_lighting/local_lighting.json").read_text())
    ll["minecraft:local_light_settings"].update({
        "minecraft:campfire": {"light_color": "#FF881A", "light_type": "point_light"},
        "minecraft:lantern": {"light_color": "#FFA432", "light_type": "point_light"},
        "minecraft:torch": {"light_color": "#FFAC3A", "light_type": "point_light"},
        "minecraft:candle": {"light_color": "#FFB848", "light_type": "point_light"},
        "minecraft:cave_vines_body_with_berries": {"light_color": "#FFAE3C", "light_type": "point_light"},
        "minecraft:cave_vines_head_with_berries": {"light_color": "#FFAE3C", "light_type": "point_light"},
    })
    (STAGE_ROOT / "local_lighting/local_lighting.json").write_text(json.dumps(ll, indent=2) + "\n", encoding="utf-8")

    # Silky realistic 22-octave ocean/river waves + physics-based optical caustics (100% schema valid!)
    (STAGE_ROOT / "water").mkdir(parents=True, exist_ok=True)
    for p in sorted((vibrant_src / "water").glob("*.json")):
        out = _tune_silky_water_with_caustics(json.loads(p.read_text()), octaves=22)
        (STAGE_ROOT / "water" / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Distinct biome-colored forest & cave volumetric fogs + dramatic canopy god-rays!
    (STAGE_ROOT / "fogs").mkdir(parents=True, exist_ok=True)
    for p in sorted((vibrant_src / "fogs").glob("*.json")):
        out = _tune_biome_fog(json.loads(p.read_text()), density_scale=1.0)
        (STAGE_ROOT / "fogs" / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Generate 7 dedicated v3.3 forest & new-biome fogs and rebind their .client_biome.json files!
    forest_fog_tpl = json.loads((vibrant_src / "fogs" / "forest_fog_settings.json").read_text())
    caves_fog_tpl = json.loads((vibrant_src / "fogs" / "caves_fog_settings.json").read_text())
    new_dedicated_fogs = [
        ("dappled_forest_fog_settings.json", "vibrant_ultra:fog_dappled_forest", forest_fog_tpl),
        ("birch_forest_fog_settings.json",   "vibrant_ultra:fog_birch_forest",   forest_fog_tpl),
        ("flower_forest_fog_settings.json",  "vibrant_ultra:fog_flower_forest",  forest_fog_tpl),
        ("bamboo_jungle_fog_settings.json",  "vibrant_ultra:fog_bamboo_jungle",  forest_fog_tpl),
        ("redwood_taiga_fog_settings.json",  "vibrant_ultra:fog_redwood_taiga",  forest_fog_tpl),
        ("sulfur_caves_fog_settings.json",   "vibrant_ultra:fog_sulfur_caves",   caves_fog_tpl),
        ("ice_caves_fog_settings.json",      "vibrant_ultra:fog_ice_caves",      caves_fog_tpl),
    ]
    for fname, fog_id, tpl in new_dedicated_fogs:
        raw_f = json.loads(json.dumps(tpl))
        raw_f["minecraft:fog_settings"]["description"]["identifier"] = fog_id
        tuned_f = _tune_biome_fog(raw_f, density_scale=1.0)
        (STAGE_ROOT / "fogs" / fname).write_text(json.dumps(tuned_f, indent=2) + "\n", encoding="utf-8")

    biome_fog_rebind = {
        "dappled_forest":             "vibrant_ultra:fog_dappled_forest",
        "birch_forest":               "vibrant_ultra:fog_birch_forest",
        "birch_forest_hills":         "vibrant_ultra:fog_birch_forest",
        "birch_forest_hills_mutated": "vibrant_ultra:fog_birch_forest",
        "birch_forest_mutated":       "vibrant_ultra:fog_birch_forest",
        "flower_forest":              "vibrant_ultra:fog_flower_forest",
        "bamboo_jungle":              "vibrant_ultra:fog_bamboo_jungle",
        "bamboo_jungle_hills":        "vibrant_ultra:fog_bamboo_jungle",
        "mega_taiga":                 "vibrant_ultra:fog_redwood_taiga",
        "mega_taiga_hills":           "vibrant_ultra:fog_redwood_taiga",
        "redwood_taiga_hills_mutated":"vibrant_ultra:fog_redwood_taiga",
        "redwood_taiga_mutated":      "vibrant_ultra:fog_redwood_taiga",
        "sulfur_caves":               "vibrant_ultra:fog_sulfur_caves",
        "ice_caves":                  "vibrant_ultra:fog_ice_caves",
    }
    for b_name, new_fog_id in biome_fog_rebind.items():
        bp = STAGE_ROOT / "biomes" / f"{b_name}.client_biome.json"
        if bp.exists():
            bd = json.loads(bp.read_text(encoding="utf-8"))
            bd["minecraft:client_biome"]["components"]["minecraft:fog_appearance"] = {
                "fog_identifier": new_fog_id
            }
            bp.write_text(json.dumps(bd, indent=2) + "\n", encoding="utf-8")

    # Textures metadata
    (STAGE_ROOT / "textures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PACK_ROOT / "textures/textures_list.json", STAGE_ROOT / "textures/textures_list.json")
    shutil.copy2(PACK_ROOT / "textures/flipbook_textures.json", STAGE_ROOT / "textures/flipbook_textures.json")

    # Lightweight VV-only subpacks/realism_1024_3d (zero PNG duplication!)
    r_sub = STAGE_ROOT / "subpacks" / "realism_1024_3d"
    (r_sub / "shadows").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PACK_ROOT / "shadows/global.json", r_sub / "shadows/global.json")

    # 3. Copy ALL .texture_set.json (with FULL normal + MER/MERS!) & classify exact companion PNGs
    root_normals: Set[Path] = set()
    root_mers: Set[Path] = set()
    vib_normals: Set[Path] = set()
    vib_mers: Set[Path] = set()

    for p in sorted((PACK_ROOT / "textures").rglob("*.texture_set.json")):
        rel = p.relative_to(PACK_ROOT)
        dst = STAGE_ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        ts = json.loads(p.read_text(encoding="utf-8")).get("minecraft:texture_set", {})
        if isinstance(ts.get("normal"), str):
            root_normals.add((p.parent / f"{ts['normal']}.png").resolve())
            vib_normals.add((vibrant_src / rel.parent / f"{ts['normal']}.png").resolve())
        for mk in ("metalness_emissive_roughness", "metalness_emissive_roughness_subsurface"):
            if isinstance(ts.get(mk), str):
                root_mers.add((p.parent / f"{ts[mk]}.png").resolve())
                vib_mers.add((vibrant_src / rel.parent / f"{ts[mk]}.png").resolve())

    # 4. Build Hybrid 1024x Full-3D-PBR (Hero ~289 assets) + 256x Full-3D-PBR (Secondary assets)
    png_to_base_rel: Dict[str, str] = {}
    for p in sorted((PACK_ROOT / "textures").rglob("*.texture_set.json")):
        rel_dir = p.relative_to(PACK_ROOT).parent
        ts = json.loads(p.read_text(encoding="utf-8")).get("minecraft:texture_set", {})
        base_color = ts.get("color")
        if isinstance(base_color, str):
            base_rel = (rel_dir / f"{base_color}.png").as_posix()
            for k in ("color", "metalness_emissive_roughness", "metalness_emissive_roughness_subsurface", "normal", "heightmap"):
                v = ts.get(k)
                if isinstance(v, str):
                    png_to_base_rel[(rel_dir / f"{v}.png").as_posix()] = base_rel

    hero_tasks: List[Tuple[Path, Path, bool, bool]] = []
    sec_tasks: List[Tuple[Path, Path, bool]] = []
    hero_bases: Set[str] = set()

    for p in sorted((PACK_ROOT / "textures").rglob("*.png")):
        rel = p.relative_to(PACK_ROOT)
        rel_s = rel.as_posix()
        base_rel = png_to_base_rel.get(rel_s, rel_s)
        dst = STAGE_ROOT / rel

        if _is_hero_1024_asset(base_rel):
            hero_bases.add(base_rel)
            rsrc = p.resolve()
            hero_tasks.append((p, dst, rsrc in root_normals, rsrc in root_mers))
        else:
            vsrc = vibrant_src / rel
            if vsrc.exists():
                sec_tasks.append((vsrc, dst, vsrc.resolve() in vib_normals))
            else:
                hero_tasks.append((p, dst, p.resolve() in root_normals, p.resolve() in root_mers))

    print(
        f"[1024_3d] Converting {len(hero_bases)} HERO 1024x Full-3D-PBR sets ({len(hero_tasks)} PNGs) "
        f"+ {len(sec_tasks)} secondary 256x 3D-PBR PNGs...",
        flush=True,
    )

    def _do_hero(t):
        src, dst, is_n, is_m = t
        _convert_pot_1024_pbr(src, dst, is_normal=is_n, is_mer=is_m)

    def _do_sec(t):
        vsrc, dst, is_n = t
        dst.parent.mkdir(parents=True, exist_ok=True)
        if is_n:
            arr = np.asarray(Image.open(vsrc))
            _save_arr(_boost_normal_3d(arr, boost=1.65), dst)
        else:
            shutil.copy2(vsrc, dst)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_do_hero, hero_tasks))
        list(ex.map(_do_sec, sec_tasks))

    # 5. (Deferred to Step 9c: complete v3.4 photorealistic grass terrain + standing grass/fern suite
    #     installed cleanly into BOTH root and smooth_64x right after subpack extraction!)

    # 6. OVERWRITE ALL 12 LEAF FAMILIES WITH BUSHY, 3-LAYER 1024x1024 BOTANICAL LEAVES + 3D NORMALS + SSS!
    print("[1024_3d] Synthesizing bushy 3-layer 1024x1024 botanical leaves across all tree types...", flush=True)
    leaf_ts_files = sorted(
        p for p in (STAGE_ROOT / "textures/blocks").glob("*.texture_set.json")
        if ("leaves" in p.stem.lower() and "carried" not in p.stem.lower())
    )

    def _upgrade_leaf(ts_p: Path, idx: int) -> None:
        ts = json.loads(ts_p.read_text(encoding="utf-8")).get("minecraft:texture_set", {})
        c_name = ts.get("color")
        if not isinstance(c_name, str):
            return
        alb_p = ts_p.parent / f"{c_name}.png"
        if not alb_p.exists():
            return
        rel_s = alb_p.relative_to(STAGE_ROOT).as_posix()
        is_gray = tint_by_path.get(rel_s, "none") == "grayscale_biome"
        orig_arr = np.asarray(Image.open(alb_p))
        tint = None
        if "cherry" in c_name:
            tint = (244, 174, 206)
        elif "pale_oak" in c_name:
            tint = (146, 154, 146)
        elif "azalea_leaves_flowers" in c_name:
            tint = (128, 166, 86)
        elif "azalea_leaves" in c_name:
            tint = (104, 152, 68)
        alb_new, mers_new, norm_new = _generate_bushy_leaves(
            orig_arr, is_grayscale_biome=is_gray, seed=5000 + idx * 31, size=1024, tint_rgb=tint
        )
        _save_arr(alb_new, alb_p)
        m_name = ts.get("metalness_emissive_roughness_subsurface") or ts.get("metalness_emissive_roughness")
        if isinstance(m_name, str):
            _save_arr(mers_new if "subsurface" in ts else mers_new[:, :, :3], ts_p.parent / f"{m_name}.png")
        n_name = ts.get("normal")
        if isinstance(n_name, str):
            _save_arr(norm_new, ts_p.parent / f"{n_name}.png")

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda pair: _upgrade_leaf(pair[1], pair[0]), enumerate(leaf_ts_files)))

    # 7. OVERWRITE WATER STRIPS + v3.4 NON-REPETITIVE MULTI-SCALE 32-FRAME OPTICAL CAUSTICS!
    print("[1024_3d] Synthesizing silky mirror water strips + v3.4 non-repetitive multi-scale optical caustics...", flush=True)
    ws_alb, ws_mers, ws_norm = _generate_silky_water_textures(frame_w=256, n_frames=16, flowing=False)
    wf_alb, wf_mers, wf_norm = _generate_silky_water_textures(frame_w=256, n_frames=16, flowing=True)
    caustics_256 = generate_organic_multiscale_caustics(frame_w=256, n_frames=32)

    blk_dir = STAGE_ROOT / "textures/blocks"
    for prefix, (wa, wm, wn) in (
        ("water_still_grey", (ws_alb, ws_mers, ws_norm)),
        ("water_flow_grey", (wf_alb, wf_mers, wf_norm)),
        ("cauldron_water", (ws_alb, ws_mers, ws_norm)),
    ):
        _save_arr(wa, blk_dir / f"{prefix}.png")
        _save_arr(wm, blk_dir / f"{prefix}_mers.png")
        _save_arr(wn, blk_dir / f"{prefix}_normal.png")

    # 8. INSTALL PROPERLY SCALED ROUND SUN/MOON + 100%-TRANSPARENT CLOUDS.PNG + SEAMLESS 1024 VOLUMETRIC CUBEMAP!
    print("[1024_3d] Synthesizing calibrated round sun/moon, transparent clouds.png & 1024x1024 cloud cubemap...", flush=True)
    sun_fancy, sun_vv = _make_round_sun_pair(512)
    moon_fancy, moon_vv = _make_round_moon_pair(256)
    clouds_transparent = _make_transparent_clouds_png(256)
    cubemap_faces, sky_pano_preview = _generate_volumetric_cloud_cubemap(1024)

    env_dir = STAGE_ROOT / "textures/environment"
    cubemap_dir = env_dir / "overworld_cubemap"
    cubemap_dir.mkdir(parents=True, exist_ok=True)

    sun_fancy.save(env_dir / "sun.png", format="PNG", compress_level=7)
    sun_vv.save(env_dir / "sun_vv.png", format="PNG", compress_level=7)
    moon_fancy.save(env_dir / "moon_phases.png", format="PNG", compress_level=7)
    moon_vv.save(env_dir / "moon_phases_vv.png", format="PNG", compress_level=7)
    clouds_transparent.save(env_dir / "clouds.png", format="PNG", compress_level=7)
    caustics_256.save(env_dir / "water_caustics.png", format="PNG", compress_level=7)
    for fi, fimg in enumerate(cubemap_faces):
        fimg.save(cubemap_dir / f"cubemap_{fi}.png", format="PNG", compress_level=7)

    # 9. Embed Smooth 64x 3D PBR Fallback subpack (matching transparent clouds, optical caustics, silky water, sun & cubemap!)
    smooth_src = DIST_DIR / "VibrantUltra_Cinematic_Golden_Edition.mcpack"
    smooth_sub = STAGE_ROOT / "subpacks" / "smooth_64x"
    if smooth_src.exists():
        print("[1024_3d] Embedding Smooth 64x 3D PBR fallback subpack...", flush=True)
        with zipfile.ZipFile(smooth_src, "r") as sz:
            for info in sz.infolist():
                name = info.filename
                if name.startswith(("textures/", "shadows/")) and not name.endswith("/") and name != "textures/textures_list.json":
                    dst = smooth_sub / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(sz.read(name))
        sm_env = smooth_sub / "textures/environment"
        sm_cm = sm_env / "overworld_cubemap"
        sm_cm.mkdir(parents=True, exist_ok=True)
        sun_fancy.save(sm_env / "sun.png", format="PNG", compress_level=7)
        sun_vv.save(sm_env / "sun_vv.png", format="PNG", compress_level=7)
        moon_fancy.save(sm_env / "moon_phases.png", format="PNG", compress_level=7)
        moon_vv.save(sm_env / "moon_phases_vv.png", format="PNG", compress_level=7)
        clouds_transparent.save(sm_env / "clouds.png", format="PNG", compress_level=7)
        caustics_128 = generate_organic_multiscale_caustics(frame_w=128, n_frames=32)
        caustics_128.save(sm_env / "water_caustics.png", format="PNG", compress_level=7)
        for fi, fimg in enumerate(cubemap_faces):
            f_arr = np.asarray(fimg)
            _save_arr(_resize_array(f_arr, 512, 512, is_normal=False, is_mer=False), sm_cm / f"cubemap_{fi}.png")
        sm_ws_alb, sm_ws_mers, sm_ws_norm = _generate_silky_water_textures(frame_w=64, n_frames=16, flowing=False)
        sm_wf_alb, sm_wf_mers, sm_wf_norm = _generate_silky_water_textures(frame_w=64, n_frames=16, flowing=True)
        sm_blk = smooth_sub / "textures/blocks"
        for prefix, (wa, wm, wn) in (
            ("water_still_grey", (sm_ws_alb, sm_ws_mers, sm_ws_norm)),
            ("water_flow_grey", (sm_wf_alb, sm_wf_mers, sm_wf_norm)),
            ("cauldron_water", (sm_ws_alb, sm_ws_mers, sm_ws_norm)),
        ):
            _save_arr(wa, sm_blk / f"{prefix}.png")
            _save_arr(wm, sm_blk / f"{prefix}_mers.png")
            _save_arr(wn, sm_blk / f"{prefix}_normal.png")

    # 9b. INSTALL ALL 114 NEW 2025-2026 BIOME 3D PBR TEXTURE SETS into BOTH root and smooth_64x!
    print("[1024_3d] Synthesizing 114 new 2025-2026 biome 3D PBR texture sets (root + smooth_64x)...", flush=True)
    new_biome_count = install_new_2025_2026_biome_textures(STAGE_ROOT, smooth_sub if smooth_sub.exists() else None)
    print(f"[1024_3d] Installed {new_biome_count} new 2025-2026 biome 3D PBR texture sets!", flush=True)

    # 9c. INSTALL COMPLETE v3.4 PHOTOREALISTIC GRASS SUITE (Terrain + ALL Standing Grass & Ferns!)
    print("[1024_3d] Synthesizing v3.4 photorealistic grass terrain & arching blade grass/fern suite...", flush=True)
    install_photorealistic_grass_suite(STAGE_ROOT, smooth_sub if smooth_sub.exists() else None)

    # 9d. APPLY v3.4 5-TYPE PHYSICALLY REALISTIC REFLECTIONS ENGINE across ALL materials (root + smooth_64x)!
    print("[1024_3d] Applying 5-Type Physical PBR Reflections Pass (Metals, Crystal/Ice, Water/Wet Puddles, Stone/Wood, Dew)...", flush=True)
    refl_stats = apply_5type_reflections_pass(STAGE_ROOT, smooth_sub if smooth_sub.exists() else None)
    print(f"[1024_3d] 5-Type Reflections applied: {refl_stats}", flush=True)

    # 9e. INSTALL v3.5 ANIMATED SWAYING GRASS + COMPLETE AQUATIC PLANTS SUITE (root + smooth_64x)!
    print("[1024_3d] Synthesizing v3.5 16-frame waving grass/ferns & photorealistic underwater plants (seagrass, kelp, corals, pickle, lily)...", flush=True)
    aq_stats = install_aquatic_and_swaying_v35(STAGE_ROOT, smooth_sub if smooth_sub.exists() else None)
    print(f"[1024_3d] Aquatic & Swaying Animations installed: {aq_stats}", flush=True)

    # 9f. INSTALL v3.5 ALL SWORDS & ALL ARMOR AT FULL 1024x 3D PBR (root 1024px + smooth_64x)!
    print("[1024_3d] Forging ALL 7 swords (1024x1024), ALL 26 wearable armor models (1024px) & ALL 31 armor icons (1024x1024)...", flush=True)
    gear_stats = install_swords_and_armor_1024(STAGE_ROOT, smooth_sub if smooth_sub.exists() else None)
    print(f"[1024_3d] 1024x Swords & Armor installed: {gear_stats}", flush=True)

    # 9g. INSTALL v3.5 JAVA-STYLE 5-BIOME NETHER & COSMIC GALAXY THE END (root + smooth_64x)!
    print("[1024_3d] Installing Java-style 5-biome Nether & Cosmic Galaxy The End (1024x Galaxy sky + live animated Quasar Flash)...", flush=True)
    dim_stats = install_nether_java_and_end_galaxy_v35(STAGE_ROOT, smooth_sub if smooth_sub.exists() else None)
    print(f"[1024_3d] Java Nether & Cosmic Galaxy End installed: {dim_stats}", flush=True)

    # 10. Measure exact VRAM & verify every root PNG is strict Power-of-Two (per-frame for strips)
    root_px, root_cnt, non_pot = 0, 0, []
    for p in (STAGE_ROOT / "textures").rglob("*.png"):
        w, h = Image.open(p).size
        root_px += w * h
        root_cnt += 1
        if not ((_is_pot(w) and _is_pot(h)) or (_is_pot(w) and h % w == 0 and h <= 8192)):
            non_pot.append((str(p.relative_to(STAGE_ROOT)), w, h))
    assert not non_pot, f"Found non-POT textures: {non_pot[:10]}"
    print(
        f"[1024_3d] Root verified: {root_cnt} PNGs (0 non-POT!) | "
        f"{root_px * 5.33 / (1024**2):.1f} MB ({root_px * 5.33 / (1024**3):.2f} GB) raw RGBA8+mips",
        flush=True,
    )

    # Save visual audit samples BEFORE packaging/cleanup!
    sample_dir = PROJECT_ROOT / "previews" / "realism_1024_3d_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sky_pano_preview.save(sample_dir / "sky_day_sunset_panorama.png", format="PNG", compress_level=6)
    caustics_256.crop((0, 0, 256, 256)).save(sample_dir / "v34_water_caustics_f0.png", format="PNG")
    Image.fromarray(ws_norm[:256, :256], mode="RGB").save(sample_dir / "v32_water_still_normal_f0.png", format="PNG")
    for rel, out_n in [
        ("textures/blocks/grass_top.png", "grass_top_1024.png"),
        ("textures/blocks/grass_side_carried.png", "v34_grass_side_carried.png"),
        ("textures/blocks/tallgrass.png", "v35_tallgrass_strip.png"),
        ("textures/blocks/seagrass.png", "v35_seagrass_strip.png"),
        ("textures/blocks/kelp_top_bulb.png", "v35_kelp_top_bulb_strip.png"),
        ("textures/blocks/coral_plant_red.png", "v35_coral_plant_red_strip.png"),
        ("textures/blocks/coral_fan_blue.png", "v35_coral_fan_blue_strip.png"),
        ("textures/blocks/sea_pickle.png", "v35_sea_pickle.png"),
        ("textures/blocks/waterlily.png", "v35_waterlily.png"),
        ("textures/items/diamond_sword.png", "v35_diamond_sword_1024.png"),
        ("textures/items/netherite_sword.png", "v35_netherite_sword_1024.png"),
        ("textures/items/gold_sword.png", "v35_gold_sword_1024.png"),
        ("textures/items/copper_sword.png", "v35_copper_sword_1024.png"),
        ("textures/items/netherite_chestplate.png", "v35_netherite_chestplate_1024.png"),
        ("textures/items/diamond_helmet.png", "v35_diamond_helmet_1024.png"),
        ("textures/models/armor/netherite_1.png", "v35_armor_netherite_1_1024.png"),
        ("textures/models/armor/diamond_1.png", "v35_armor_diamond_1_1024.png"),
        ("textures/models/armor/chain_1.png", "v35_armor_chain_1_1024.png"),
        ("textures/environment/end_sky.png", "v35_end_sky_galaxy_1024.png"),
        ("textures/environment/end_flash.png", "v35_end_flash_quasar_512.png"),
    ]:
        sp = STAGE_ROOT / rel
        if sp.exists():
            shutil.copy2(sp, sample_dir / out_n)

    # 11. Package .mcpack + full integrity, schema & visual invariant check!
    out_mcpack = DIST_DIR / "VibrantUltra_1024_3D_Realism.mcpack"
    with zipfile.ZipFile(out_mcpack, "w", allowZip64=True) as zf:
        for p in sorted(STAGE_ROOT.rglob("*")):
            if not p.is_file():
                continue
            arc = p.relative_to(STAGE_ROOT).as_posix()
            ct = zipfile.ZIP_STORED if p.suffix.lower() in _ALREADY_COMPRESSED else zipfile.ZIP_DEFLATED
            zf.write(p, arcname=arc, compress_type=ct, compresslevel=6)

    with zipfile.ZipFile(out_mcpack, "r") as z:
        bad = z.testzip()
        assert bad is None, f"Corrupt entry: {bad}"
        names = set(z.namelist())
        required_sky = [
            "cubemaps/cubemap.json",
            "textures/environment/sun.png",
            "textures/environment/sun_vv.png",
            "textures/environment/moon_phases.png",
            "textures/environment/moon_phases_vv.png",
            "textures/environment/clouds.png",
            "textures/environment/water_caustics.png",
            "textures/environment/end_sky.png",
            "textures/environment/end_flash.png",
            "textures/environment/end_portal_colors.png",
            "textures/textures_list.json",
            "textures/flipbook_textures.json",
        ] + [f"textures/environment/overworld_cubemap/cubemap_{i}.png" for i in range(6)]
        missing_sky = [r for r in required_sky if r not in names]
        assert not missing_sky, f"Missing sky/water/end assets: {missing_sky}"

        # Verify key v3.5 aquatic, swaying, 1024x swords/armor, Nether & End assets exist!
        required_v35 = [
            "textures/blocks/grass_top.texture_set.json",
            "textures/blocks/grass_side.texture_set.json",
            "textures/blocks/tallgrass.texture_set.json",
            "textures/blocks/double_plant_grass_top.texture_set.json",
            "textures/blocks/double_plant_grass_bottom.texture_set.json",
            "textures/blocks/fern.texture_set.json",
            "textures/blocks/seagrass.texture_set.json",
            "textures/blocks/seagrass_doubletall_top_a.texture_set.json",
            "textures/blocks/seagrass_doubletall_bottom_a.texture_set.json",
            "textures/blocks/kelp_a.texture_set.json",
            "textures/blocks/kelp_top_bulb.texture_set.json",
            "textures/blocks/coral_plant_blue.texture_set.json",
            "textures/blocks/coral_fan_red.texture_set.json",
            "textures/blocks/sea_pickle.texture_set.json",
            "textures/blocks/waterlily.texture_set.json",
            "textures/items/wood_sword.texture_set.json",
            "textures/items/stone_sword.texture_set.json",
            "textures/items/copper_sword.texture_set.json",
            "textures/items/iron_sword.texture_set.json",
            "textures/items/gold_sword.texture_set.json",
            "textures/items/diamond_sword.texture_set.json",
            "textures/items/netherite_sword.texture_set.json",
            "textures/models/armor/leather_1.texture_set.json",
            "textures/models/armor/chain_1.texture_set.json",
            "textures/models/armor/copper_1.texture_set.json",
            "textures/models/armor/iron_1.texture_set.json",
            "textures/models/armor/gold_1.texture_set.json",
            "textures/models/armor/diamond_1.texture_set.json",
            "textures/models/armor/netherite_1.texture_set.json",
            "textures/models/armor/turtle_1.texture_set.json",
            "textures/models/armor/elytra.texture_set.json",
            "lighting/nether_crimson_lighting.json",
            "lighting/nether_basalt_lighting.json",
        ]
        missing_v35 = [r for r in required_v35 if r not in names]
        assert not missing_v35, f"Missing v3.5 assets: {missing_v35}"

        # Verify ALL 7 swords are 1024x1024 & adult armor models are 1024x512 & leather_1 keeps exact dye alphas {0, 1, 255}!
        for sw in ("wood", "stone", "copper", "iron", "gold", "diamond", "netherite"):
            with z.open(f"textures/items/{sw}_sword.png") as f:
                assert Image.open(f).size == (1024, 1024), f"{sw}_sword not 1024x1024!"
        for am in ("leather_1", "chain_1", "copper_1", "iron_1", "gold_1", "diamond_1", "netherite_1", "turtle_1", "elytra"):
            with z.open(f"textures/models/armor/{am}.png") as f:
                im = Image.open(f)
                assert im.size == (1024, 512), f"{am} not 1024x512! got {im.size}"
                if am == "leather_1":
                    ua = set(np.unique(np.asarray(im)[..., 3]).tolist())
                    assert ua == {0, 1, 255}, f"leather_1 lost Bedrock dyeable alpha! got {ua}"

        # Verify animated grass, seagrass & kelp are 256x4096 (16 frames) & registered in flipbook_textures.json!
        fb_list = json.loads(z.read("textures/flipbook_textures.json"))
        fb_tiles = {(e.get("atlas_tile"), e.get("atlas_index")) for e in fb_list}
        for req_tile in [
            ("short_grass", None), ("tallgrass", 0), ("tallgrass", 2),
            ("tall_grass_top", None), ("tall_grass_bottom", None),
            ("seagrass_short", None), ("seagrass_tall_top_a", None),
            ("kelp_a", None), ("kelp_top_bulb", None), ("tube_coral", None), ("fire_coral_fan", None),
        ]:
            assert req_tile in fb_tiles, f"Missing flipbook entry for {req_tile}!"
        for strip_p in ("textures/blocks/tallgrass.png", "textures/blocks/seagrass.png", "textures/blocks/kelp_a.png", "textures/blocks/coral_plant_blue.png"):
            with z.open(strip_p) as f:
                assert Image.open(f).size == (256, 4096), f"{strip_p} expected 256x4096!"

        # Verify End Galaxy textures & clear midday fog / Java Nether fog invariants!
        with z.open("textures/environment/end_sky.png") as f:
            assert Image.open(f).size == (1024, 1024), "end_sky must be 1024x1024!"
        with z.open("textures/environment/end_flash.png") as f:
            assert Image.open(f).size == (512, 512), "end_flash must be 512x512!"
        dfog = json.loads(z.read("fogs/dappled_forest_fog_settings.json"))["minecraft:fog_settings"]
        assert dfog["volumetric"]["density"]["air"]["max_density"] <= 0.14, "Dappled forest fog not trimmed!"
        nfog = json.loads(z.read("fogs/nether_wastes_fog_settings.json"))["minecraft:fog_settings"]
        assert nfog["distance"]["air"]["render_distance_type"] == "fixed", "Nether fog must use Java fixed distance!"
        efog = json.loads(z.read("fogs/the_end_fog_settings.json"))["minecraft:fog_settings"]
        assert efog["distance"]["air"]["fog_start"] >= 0.80, "End fog_start should keep Galaxy sky clear!"
        datm = json.loads(z.read("atmospherics/atmospherics.json"))["minecraft:atmosphere_settings"]
        assert datm["sun_mie_strength"]["0.0"] <= 0.20, "Noon sun_mie_strength must be ultra-clear!"

        # Verify clouds.png is 100% transparent (ZERO duplicate vanilla clouds!)
        for c_path in ("textures/environment/clouds.png", "subpacks/smooth_64x/textures/environment/clouds.png"):
            if c_path in names:
                with z.open(c_path) as f:
                    c_arr = np.asarray(Image.open(f).convert("RGBA"))
                    assert int(c_arr[..., 3].max()) == 0, f"{c_path} must be 100% transparent!"

        # Verify sun_vv.png is properly scaled & has zero alpha outside corona_outer
        with z.open("textures/environment/sun_vv.png") as f:
            s_arr = np.asarray(Image.open(f).convert("RGBA"))
            assert int(s_arr[0, 0, 3]) == 0 and int(s_arr[0, -1, 3]) == 0, "sun_vv corners must be alpha=0!"
            assert int(s_arr[256, 256, 3]) == 255, "sun_vv center must be opaque!"
            assert int(s_arr[256, 40, 3]) == 0, "sun_vv outer margin must be alpha=0!"

        # Verify water_caustics.png is vertical strip of 32 square frames <= 8192 & registered in textures_list.json
        tlist = json.loads(z.read("textures/textures_list.json"))
        assert "textures/environment/water_caustics" in tlist, "water_caustics missing from textures_list.json!"
        with z.open("textures/environment/water_caustics.png") as f:
            cw, ch = Image.open(f).size
            assert cw == 256 and ch == 8192, f"Expected 256x8192 caustics, got {cw}x{ch}"

        # Strict Bedrock schema validation on ALL water/*.json, atmospherics/*.json, fogs/*.json & biomes/*.json!
        caustics_ref = None
        defined_fog_ids: Set[str] = set()
        defined_light_ids: Set[str] = set()
        for n in sorted(names):
            if n.startswith("lighting/") and n.endswith(".json"):
                defined_light_ids.add(json.loads(z.read(n))["minecraft:lighting_settings"]["description"]["identifier"])
            elif n.startswith("water/") and n.endswith(".json"):
                ws = json.loads(z.read(n))["minecraft:water_settings"]
                w = ws["waves"]
                c = ws["caustics"]
                assert w["enabled"] is True, f"{n}: waves must be enabled"
                assert 0.0 <= w["depth"] <= 3.0, f"{n}: depth out of range"
                assert 0.01 <= w["frequency"] <= 3.0, f"{n}: frequency {w['frequency']} out of [0.01, 3.0]"
                assert 1 <= w["octaves"] <= 30, f"{n}: octaves out of [1, 30]"
                assert 1.0 <= w["shape"] <= 10.0, f"{n}: shape out of [1, 10]"
                assert 0.01 <= w["speed"] <= 10.0, f"{n}: speed out of [0.01, 10]"
                assert 0.1 <= c["scale"] <= 5.0 and abs(c["scale"] - 0.14) < 1e-6, f"{n}: caustics scale={c['scale']}"
                assert 1.0 <= c["power"] <= 6.0, f"{n}: caustics power out of [1, 6]"
                if caustics_ref is None:
                    caustics_ref = c
                else:
                    assert c == caustics_ref, f"{n}: caustics must be identical across all biomes!"
            elif n.startswith("atmospherics/") and n.endswith(".json"):
                a = json.loads(z.read(n))["minecraft:atmosphere_settings"]
                for k, hi in (("rayleigh_strength", 11.0), ("sun_mie_strength", 60.0), ("moon_mie_strength", 20.0), ("sun_glare_shape", 50.0)):
                    val = a.get(k)
                    if isinstance(val, dict):
                        for kv in val.values():
                            assert 0.0 <= kv <= hi, f"{n}: {k}={kv} > {hi}"
            elif n.startswith("fogs/") and n.endswith(".json"):
                fs = json.loads(z.read(n))["minecraft:fog_settings"]
                fid = fs["description"]["identifier"]
                defined_fog_ids.add(fid)
                vol = fs.get("volumetric", {})
                for med, dcfg in vol.get("density", {}).items():
                    md = float(dcfg["max_density"])
                    assert 0.0 <= md <= 1.0, f"{n}: density.{med}.max_density={md} out of [0,1]"
                    if dcfg.get("uniform") is True:
                        assert "max_density_height" not in dcfg and "zero_density_height" not in dcfg, (
                            f"{n}: density.{med} mixes uniform=true with height bounds!"
                        )
                    elif "max_density_height" in dcfg or "zero_density_height" in dcfg:
                        assert "uniform" not in dcfg, f"{n}: density.{med} should omit uniform when height-banded"
                        assert float(dcfg["zero_density_height"]) >= float(dcfg["max_density_height"]) + 1.0, (
                            f"{n}: density.{med} zero_density_height must be >= max_density_height + 1"
                        )
                for med, mcfg in vol.get("media_coefficients", {}).items():
                    for ck in ("scattering", "absorption"):
                        arr_c = mcfg.get(ck)
                        if isinstance(arr_c, list):
                            assert len(arr_c) == 3 and all(0.0 <= float(x) <= 1.0 for x in arr_c), (
                                f"{n}: media_coefficients.{med}.{ck}={arr_c} out of [0,1]"
                            )
                for med, hcfg in vol.get("henyey_greenstein_g", {}).items():
                    gv = float(hcfg["henyey_greenstein_g"])
                    assert -1.0 <= gv <= 1.0, f"{n}: hg_g.{med}={gv} out of [-1,1]"

        # Verify ALL 90 client biomes bind to defined fog & lighting identifiers!
        biome_cnt = 0
        for n in sorted(names):
            if n.startswith("biomes/") and n.endswith(".client_biome.json"):
                biome_cnt += 1
                comps = json.loads(z.read(n))["minecraft:client_biome"]["components"]
                fog_id = comps.get("minecraft:fog_appearance", {}).get("fog_identifier")
                assert fog_id in defined_fog_ids, f"{n}: fog_identifier {fog_id!r} not in fogs/*.json!"
                l_id = comps.get("minecraft:lighting_identifier", {}).get("lighting_identifier")
                if l_id:
                    assert l_id in defined_light_ids, f"{n}: lighting_identifier {l_id!r} not in lighting/*.json!"
        assert biome_cnt == 90, f"Expected 90 biomes, found {biome_cnt}"
        assert len(defined_fog_ids) == 40, f"Expected 40 fog definitions (33 + 7 new), found {len(defined_fog_ids)}"

        bad_refs = []
        for n in names:
            if n.endswith(".texture_set.json"):
                ts = json.loads(z.read(n))["minecraft:texture_set"]
                folder = n.rsplit("/", 1)[0]
                for k in ("color", "metalness_emissive_roughness", "metalness_emissive_roughness_subsurface", "normal", "heightmap"):
                    v = ts.get(k)
                    if isinstance(v, str) and f"{folder}/{v}.png" not in names:
                        bad_refs.append((n, k, f"{folder}/{v}.png"))
        assert not bad_refs, f"Broken texture_set refs: {bad_refs[:5]}"

        # Verify ALL biome-tinted grass & foliage textures are strict neutral grayscale (R == G == B)!
        for gname in (
            "textures/blocks/grass_top.png",
            "textures/blocks/tallgrass.png",
            "textures/blocks/double_plant_grass_top.png",
            "textures/blocks/double_plant_grass_bottom.png",
            "textures/blocks/fern.png",
            "textures/blocks/waterlily.png",
            "textures/blocks/leaves_oak.png",
            "textures/blocks/leaf_litter.png",
            "textures/blocks/bush.png",
            "textures/blocks/wildflowers_stem.png",
        ):
            with z.open(gname) as f:
                arr = np.asarray(Image.open(f))
                spread = int(np.max(arr[:, :, :3].max(axis=2) - arr[:, :, :3].min(axis=2)))
                assert spread == 0, f"{gname} not neutral grayscale! spread={spread}"
        total_files = len(names)

    size_mb = out_mcpack.stat().st_size / (1024.0 * 1024.0)
    print(
        f"\n[1024_3d] BUILT {out_mcpack.name} | {total_files:,d} files | {size_mb:.1f} MB | "
        f"biomes=90 | fogs=40 | testzip=OK | bad_refs=0 | schemas=OK in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    shutil.rmtree(STAGE_ROOT)
    return out_mcpack


if __name__ == "__main__":
    build_1024_3d_realism_pack()
