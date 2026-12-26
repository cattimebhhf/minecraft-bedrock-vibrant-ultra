"""
soil_grass.py - Procedural PBR synthesis for all 23 Natural Soil, Grass,
Podzol, Mycelium, Farmland, Mud, Clay & Muddy Mangrove Root textures.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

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
    height_to_normal,
    masonry_grid,
    normalize01,
    ridged_fbm,
    smoothstep,
    turbulence,
    value_fbm,
    vibrant_harmonize,
    voronoi,
)

from .common import (
    get_dirt_base,
    get_snow_base,
    make_overhang_mask,
    mix_rgb,
    seed_for,
    to_neutral_grayscale,
    uv_grids,
    vanilla_cutout_alpha,
)


def _synth_grass_turf_fields(size: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize lush intertwining turf grass blades + delicate clover micro-tufts.
    Returns (luma01, height, clover_mask) all float32 in [0, 1].
    """
    # Four overlapping fibrous grass blade directions (horizontal, vertical, +diag, -diag)
    b_h = anisotropic_grain(size, direction="horizontal", freq_along=12, freq_across=54, warp_amp=0.055, octaves=4, seed=seed + 11)
    b_v = anisotropic_grain(size, direction="vertical", freq_along=12, freq_across=54, warp_amp=0.055, octaves=4, seed=seed + 29)
    # Cross-woven tuft waves + crisp individual blade ridges
    tuft_macro = domain_warp_fbm(size, period=7, octaves=4, persistence=0.55, warp_period=4, warp_amp=0.08, seed=seed + 47)
    blade_ridges = ridged_fbm(size, period=26, octaves=4, persistence=0.58, seed=seed + 71)
    fine_blades = ridged_fbm(size, period=52, octaves=3, persistence=0.55, seed=seed + 97)

    # Tiny scattered 3-leaf clover / herb micro-clusters via small Voronoi cells
    clov = voronoi(size, cells=26, jitter=0.90, seed=seed + 131, warp_amp=0.015, warp_period=10)
    clover_mask = smoothstep(0.82, 0.94, clov.cell_id) * smoothstep(0.08, 0.25, clov.edge) * (1.0 - smoothstep(0.32, 0.52, clov.f1))

    # Crisp interwoven blade canopy (highest on blade tips, dark in tiny root gaps)
    blades = np.maximum(b_h, b_v) * 0.55 + (0.5 * (b_h + b_v)) * 0.45
    canopy = np.clip(
        0.34 * blades
        + 0.24 * blade_ridges
        + 0.18 * fine_blades
        + 0.24 * tuft_macro
        + 0.12 * clover_mask,
        0.0,
        1.0,
    ).astype(np.float32)

    height = np.clip(0.35 * blades + 0.30 * blade_ridges + 0.20 * fine_blades + 0.15 * tuft_macro + 0.10 * clover_mask, 0.0, 1.0).astype(np.float32)
    return canopy, height, clover_mask.astype(np.float32)


def gen_grass_top(size: int) -> PBRMaterial:
    """Strictly neutral grayscale biome-tinted lush fibrous grass turf top (MERS)."""
    seed = seed_for("grass_top")
    canopy, height, clover = _synth_grass_turf_fields(size, seed)

    # Calibrated around vanilla grass_top mean ~147 (range 84..216) for rich biome tinting!
    albedo = to_neutral_grayscale(canopy, lo=84.0, hi=216.0)
    albedo = apply_cavity_ao(albedo, height, strength=0.26, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.036, brush_amp=0.028, height_amp=0.028, seed=seed + 151)
    # Re-guarantee strict neutral grayscale (R == G == B, spread == 0!)
    albedo = to_neutral_grayscale(albedo, lo=82.0, hi=216.0)

    roughness = np.clip(0.80 + 0.14 * (1.0 - height) - 0.10 * clover, 0.62, 0.94).astype(np.float32)
    subsurface = np.clip(0.30 + 0.28 * height + 0.12 * clover, 0.18, 0.62).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.6,
        periodic=True,
    )


def gen_grass_carried(size: int) -> PBRMaterial:
    """Pre-colored lush meadow-emerald grass top for inventory icon (MERS)."""
    seed = seed_for("grass_carried")
    canopy, height, clover = _synth_grass_turf_fields(size, seed)

    albedo = color_ramp(
        canopy,
        [
            (0.00, (44, 78, 22)),
            (0.28, (68, 114, 34)),
            (0.58, (96, 152, 48)),
            (0.84, (124, 182, 62)),
            (1.00, (152, 206, 82)),
        ],
        smooth=True,
    )
    clover_col = color_ramp(clover, [(0.0, (78, 134, 42)), (1.0, (122, 188, 72))])
    albedo = mix_rgb(albedo, clover_col, clover * 0.55)
    albedo = apply_cavity_ao(albedo, height, strength=0.24, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.12)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.032, brush_amp=0.025, height_amp=0.026, seed=seed + 157)
    albedo = vibrant_harmonize(albedo, saturation=1.14, contrast=1.05)

    roughness = np.clip(0.78 + 0.14 * (1.0 - height) - 0.10 * clover, 0.60, 0.94).astype(np.float32)
    subsurface = np.clip(0.32 + 0.28 * height + 0.12 * clover, 0.18, 0.62).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.6,
        periodic=True,
    )


def _synth_grass_side_components(size: int, seed: int) -> Tuple[PBRMaterial, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared vertical hanging grass-lip blade pattern & dirt base for grass_side variants."""
    dirt = get_dirt_base(size)
    lip_mask_soft, shadow_under = make_overhang_mask(
        size, mean_depth=0.22, wave_amp=0.075, seed=seed + 13, blade_jaggedness=0.065, sharpness=0.010,
    )
    # Crisp hanging vertical grass blades along the overhang lip
    blades_v = anisotropic_grain(
        size, direction="vertical", freq_along=8, freq_across=58,
        warp_amp=0.042, octaves=4, seed=seed + 41,
    )
    blade_ridges = ridged_fbm(size, period=(48, 12), octaves=4, persistence=0.58, seed=seed + 79)
    tuft_var = fbm(size, period=(10, 8), octaves=3, seed=seed + 103)

    lip_luma = np.clip(0.45 * blades_v + 0.35 * blade_ridges + 0.20 * tuft_var, 0.0, 1.0).astype(np.float32)
    lip_height = np.clip(0.55 + 0.25 * blades_v + 0.20 * blade_ridges, 0.0, 1.0).astype(np.float32)
    return dirt, lip_mask_soft, shadow_under, lip_luma, lip_height


def gen_grass_side(size: int) -> PBRMaterial:
    """
    Bedrock `overlay_alpha_mask` grass_side (MERS):
    - alpha == 0: FULL untinted brown dirt RGB preserved!
    - alpha == 255: STRICTLY neutral grayscale hanging grass blade overhang lip!
    """
    seed = seed_for("grass_side")
    dirt, lip_soft, shadow_under, lip_luma, lip_height = _synth_grass_side_components(size, seed)

    # Strictly binary mask (0 = dirt, 255 = biome-tinted grayscale grass overhang)
    lip_bin = lip_soft >= 0.5
    alpha_u8 = np.where(lip_bin, np.uint8(255), np.uint8(0))

    # Dirt with soft contact ambient occlusion shadow directly beneath the overhanging grass lip
    dirt_rgb = dirt.albedo.astype(np.float32)
    dirt_rgb *= (1.0 - 0.30 * shadow_under)[..., None]
    dirt_rgb_u8 = np.clip(np.rint(dirt_rgb), 0, 255).astype(np.uint8)

    # Neutral grayscale grass overhang calibrated around vanilla mean ~154
    lip_gray = to_neutral_grayscale(lip_luma, lo=112.0, hi=204.0)
    lip_gray = apply_cavity_ao(lip_gray, lip_height, strength=0.20, warm_shadow_shift=False)
    lip_gray = to_neutral_grayscale(lip_gray, lo=108.0, hi=206.0)

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.where(lip_bin[..., None], lip_gray, dirt_rgb_u8)
    rgba[..., 3] = alpha_u8

    # Physical overhanging grass step heightmap
    height = np.where(lip_bin, np.clip(0.45 + 0.52 * lip_height, 0.0, 1.0), dirt.height * 0.62).astype(np.float32)
    roughness = np.where(lip_bin, np.clip(0.78 + 0.14 * (1.0 - lip_height), 0.62, 0.94), dirt.roughness).astype(np.float32)
    subsurface = np.where(lip_bin, np.clip(0.34 + 0.24 * lip_height, 0.22, 0.58), 0.0).astype(np.float32)

    return PBRMaterial(
        albedo=rgba,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.6,
        periodic=True,
    )


def gen_grass_side_carried(size: int) -> PBRMaterial:
    """Pre-colored opaque grass_side_carried for inventory (MERS)."""
    seed = seed_for("grass_side_carried")
    dirt, lip_soft, shadow_under, lip_luma, lip_height = _synth_grass_side_components(size, seed)

    dirt_rgb = np.clip(np.rint(dirt.albedo.astype(np.float32) * (1.0 - 0.30 * shadow_under)[..., None]), 0, 255).astype(np.uint8)
    lip_green = color_ramp(
        lip_luma,
        [
            (0.00, (54, 92, 28)),
            (0.35, (86, 138, 44)),
            (0.70, (124, 178, 62)),
            (1.00, (162, 206, 86)),
        ],
        smooth=True,
    )
    lip_green = apply_cavity_ao(lip_green, lip_height, strength=0.20, warm_shadow_shift=True)

    albedo = mix_rgb(dirt_rgb, lip_green, lip_soft)
    albedo = vibrant_harmonize(albedo, saturation=1.10, contrast=1.04)

    height = np.clip(dirt.height * 0.62 * (1.0 - lip_soft) + (0.45 + 0.52 * lip_height) * lip_soft, 0.0, 1.0).astype(np.float32)
    roughness = np.clip(dirt.roughness * (1.0 - lip_soft) + (0.80 + 0.12 * (1.0 - lip_height)) * lip_soft, 0.50, 0.96).astype(np.float32)
    subsurface = np.clip(0.45 * lip_soft, 0.0, 0.58).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.6,
        periodic=True,
    )


def _gen_snowed_grass_side(size: int, name: str, mean_depth: float) -> PBRMaterial:
    """Thick pillowy snow overhang draped over rich brown dirt (MERS, opaque)."""
    seed = seed_for(name)
    dirt = get_dirt_base(size)
    snow = get_snow_base(size)

    snow_mask, shadow_under = make_overhang_mask(
        size, mean_depth=mean_depth, wave_amp=0.095, seed=seed + 17, blade_jaggedness=0.025, sharpness=0.016,
    )
    # Soft pillowy rounded snow lip volume + icy blue contact shadow on snow bottom rim
    snow_lip_edge = snow_mask * (1.0 - snow_mask) * 4.0
    dirt_rgb = dirt.albedo.astype(np.float32)
    dirt_rgb[..., 0] *= (1.0 - 0.34 * shadow_under)
    dirt_rgb[..., 1] *= (1.0 - 0.28 * shadow_under)
    dirt_rgb[..., 2] *= (1.0 - 0.20 * shadow_under)
    dirt_rgb_u8 = np.clip(np.rint(dirt_rgb), 0, 255).astype(np.uint8)

    # Cool glacier-blue underside bounce on lower curve of snow drape
    snow_rgb = snow.albedo.astype(np.float32)
    snow_rgb[..., 0] *= (1.0 - 0.14 * snow_lip_edge)
    snow_rgb[..., 1] *= (1.0 - 0.06 * snow_lip_edge)
    snow_rgb_u8 = np.clip(np.rint(snow_rgb), 0, 255).astype(np.uint8)

    albedo = mix_rgb(dirt_rgb_u8, snow_rgb_u8, snow_mask)
    height = np.clip(dirt.height * 0.58 * (1.0 - snow_mask) + (0.56 + 0.42 * snow.height) * snow_mask, 0.0, 1.0).astype(np.float32)
    roughness = np.clip(dirt.roughness * (1.0 - snow_mask) + snow.roughness * snow_mask, 0.12, 0.96).astype(np.float32)
    subsurface = np.clip(snow.subsurface * snow_mask, 0.0, 0.92).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.4,
        periodic=True,
    )


def gen_grass_side_snowed(size: int) -> PBRMaterial:
    return _gen_snowed_grass_side(size, "grass_side_snowed", mean_depth=0.34)


def gen_grass_block_snow(size: int) -> PBRMaterial:
    return _gen_snowed_grass_side(size, "grass_block_snow", mean_depth=0.35)


def gen_grass_path_top(size: int) -> PBRMaterial:
    """Sun-baked trodden golden-ochre earth footpath with flattened pebbles & dry straw flecks (MER)."""
    seed = seed_for("grass_path_top")
    earth = domain_warp_fbm(size, period=7, octaves=5, persistence=0.55, warp_period=4, warp_amp=0.07, seed=seed)
    worn = fbm(size, period=16, octaves=4, persistence=0.55, seed=seed + 23)
    pebbles = voronoi(size, cells=18, jitter=0.90, seed=seed + 41, warp_amp=0.018, warp_period=8)
    cracks = smoothstep(0.76, 0.94, ridged_fbm(size, period=12, octaves=4, seed=seed + 67))
    straw = anisotropic_grain(size, direction="horizontal", freq_along=10, freq_across=44, warp_amp=0.05, octaves=3, seed=seed + 89)
    straw_mask = smoothstep(0.74, 0.88, straw) * smoothstep(0.45, 0.75, worn)

    flat_pebble = smoothstep(0.80, 0.91, pebbles.cell_id) * smoothstep(0.08, 0.24, pebbles.edge)
    height = np.clip(0.46 * earth + 0.26 * worn + 0.16 * flat_pebble + 0.08 * straw_mask - 0.24 * cracks, 0.0, 1.0).astype(np.float32)

    tone = np.clip(0.52 * earth + 0.28 * worn + 0.20 * pebbles.cell_id - 0.18 * cracks, 0.0, 1.0)
    # Warm golden-ochre compacted dirt path (vanilla mean [148, 121, 65])
    albedo = color_ramp(
        tone,
        [
            (0.00, (108, 84, 42)),
            (0.30, (136, 109, 56)),
            (0.60, (158, 130, 69)),
            (0.85, (176, 148, 82)),
            (1.00, (194, 166, 98)),
        ],
        smooth=True,
    )
    straw_col = color_ramp(straw, [(0.0, (174, 148, 78)), (1.0, (212, 186, 108))])
    peb_col = color_ramp(pebbles.cell_id, [(0.75, (132, 122, 104)), (1.0, (168, 156, 136))])
    albedo = mix_rgb(albedo, straw_col, straw_mask * 0.45)
    albedo = mix_rgb(albedo, peb_col, flat_pebble * 0.65)
    albedo = apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.10)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.036, brush_amp=0.018, height_amp=0.024, seed=seed + 113)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.04)

    roughness = np.clip(0.76 + 0.14 * cracks + 0.08 * (1.0 - earth) - 0.18 * flat_pebble, 0.54, 0.94).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.0,
        periodic=True,
    )


def gen_grass_path_side(size: int) -> PBRMaterial:
    """15/16-height dirt side with compacted golden-ochre path crust along top (MER, RGBA row-0 cutout)."""
    seed = seed_for("grass_path_side")
    dirt = get_dirt_base(size)
    path_top = gen_grass_path_top(size)
    alpha_u8, _ = vanilla_cutout_alpha("grass_path_side.png", size)

    # Crust sits just below transparent row 0 (v ~ 1/16 to 3.5/16)
    crust_mask, shadow_under = make_overhang_mask(
        size, mean_depth=0.20, wave_amp=0.035, seed=seed + 19, blade_jaggedness=0.020, sharpness=0.012,
    )
    dirt_rgb = np.clip(np.rint(dirt.albedo.astype(np.float32) * (1.0 - 0.28 * shadow_under)[..., None]), 0, 255).astype(np.uint8)
    rgb = mix_rgb(dirt_rgb, path_top.albedo, crust_mask)

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha_u8
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)

    height = np.clip(dirt.height * 0.72 * (1.0 - crust_mask) + (0.50 + 0.45 * path_top.height) * crust_mask, 0.0, 1.0).astype(np.float32)
    roughness = np.clip(dirt.roughness * (1.0 - crust_mask) + path_top.roughness * crust_mask, 0.50, 0.96).astype(np.float32)
    normal = height_to_normal(height, strength=3.3, periodic=True)
    normal[alpha_u8 == 0] = np.array([128, 128, 255], dtype=np.uint8)

    return PBRMaterial(
        albedo=rgba,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal=normal,
        normal_strength=3.3,
        periodic=True,
    )


def gen_dirt(size: int) -> PBRMaterial:
    return get_dirt_base(size)


def gen_coarse_dirt(size: int) -> PBRMaterial:
    """Rugged dark soil packed with angular gravel pebbles, quartz grit & woody twigs (MER)."""
    seed = seed_for("coarse_dirt")
    dirt = get_dirt_base(size)

    # Abundant coarse angular gravel stones embedded throughout the darker soil
    stones_lg = voronoi(size, cells=12, jitter=0.92, seed=seed + 13, warp_amp=0.022, warp_period=6)
    stones_sm = voronoi(size, cells=26, jitter=0.90, seed=seed + 37, warp_amp=0.016, warp_period=10)
    twig_h = anisotropic_grain(size, direction="horizontal", freq_along=8, freq_across=48, warp_amp=0.04, octaves=3, seed=seed + 59)
    twig_v = anisotropic_grain(size, direction="vertical", freq_along=8, freq_across=48, warp_amp=0.04, octaves=3, seed=seed + 83)
    grit = fbm(size, period=36, octaves=4, seed=seed + 101)

    stone_lg_mask = smoothstep(0.68, 0.78, stones_lg.cell_id) * smoothstep(0.06, 0.22, stones_lg.edge)
    stone_sm_mask = smoothstep(0.64, 0.76, stones_sm.cell_id) * smoothstep(0.06, 0.24, stones_sm.edge)
    pebble_mask = np.clip(np.maximum(stone_lg_mask, stone_sm_mask * 0.9), 0.0, 1.0)
    twig_mask = smoothstep(0.82, 0.92, np.maximum(twig_h, twig_v)) * (1.0 - pebble_mask) * smoothstep(0.55, 0.80, grit)

    # Deepen dirt base slightly for authentic coarse_dirt contrast (vanilla mean [119, 85, 59])
    dark_dirt = np.clip(np.rint(dirt.albedo.astype(np.float32) * np.array([0.86, 0.85, 0.84], dtype=np.float32)), 0, 255).astype(np.uint8)
    stone_tone = np.clip(0.55 * stones_lg.cell_id + 0.45 * stones_sm.cell_id, 0.0, 1.0)
    stone_col = color_ramp(
        stone_tone,
        [
            (0.00, (92, 88, 84)),
            (0.50, (134, 128, 122)),
            (0.80, (164, 156, 148)),
            (1.00, (190, 182, 170)),
        ],
    )
    twig_col = color_ramp(twig_h, [(0.0, (98, 72, 46)), (1.0, (148, 114, 78))])

    pebble_h = np.clip((1.0 - stones_lg.f1 * 0.95) * stone_lg_mask + (1.0 - stones_sm.f1 * 1.1) * stone_sm_mask * 0.7, 0.0, 1.0)
    height = np.clip(dirt.height * 0.62 + 0.38 * pebble_h + 0.14 * twig_mask, 0.0, 1.0).astype(np.float32)

    albedo = mix_rgb(dark_dirt, stone_col, pebble_mask * 0.90)
    albedo = mix_rgb(albedo, twig_col, twig_mask * 0.75)
    albedo = apply_cavity_ao(albedo, height, strength=0.34, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.044, brush_amp=0.020, height_amp=0.032, seed=seed + 137)

    roughness = np.clip(0.88 - 0.24 * pebble_mask + 0.08 * (1.0 - height), 0.56, 0.96).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.2,
        periodic=True,
    )


def _synth_podzol_surface(size: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fallen crisscrossing amber & russet pine needles over dark taiga forest humus."""
    # Multi-directional overlapping needle mats
    n_h = anisotropic_grain(size, direction="horizontal", freq_along=9, freq_across=58, warp_amp=0.045, octaves=4, seed=seed + 11)
    n_v = anisotropic_grain(size, direction="vertical", freq_along=9, freq_across=58, warp_amp=0.045, octaves=4, seed=seed + 31)
    humus = domain_warp_fbm(size, period=7, octaves=5, persistence=0.56, warp_period=4, warp_amp=0.08, seed=seed + 53)
    needles_ridge = ridged_fbm(size, period=28, octaves=4, persistence=0.60, seed=seed + 79)
    bark_chips = voronoi(size, cells=16, jitter=0.90, seed=seed + 101)
    chip_mask = smoothstep(0.80, 0.90, bark_chips.cell_id) * smoothstep(0.08, 0.22, bark_chips.edge)

    needle_layer = np.clip(0.45 * np.maximum(n_h, n_v) + 0.35 * needles_ridge + 0.20 * humus, 0.0, 1.0)
    height = np.clip(0.45 * needle_layer + 0.25 * humus + 0.18 * needles_ridge + 0.14 * chip_mask, 0.0, 1.0).astype(np.float32)

    # Rich autumn-taiga russet & burnt sienna needle palette (vanilla mean [91, 63, 24])
    albedo = color_ramp(
        needle_layer,
        [
            (0.00, (44, 28, 12)),
            (0.28, (72, 46, 18)),
            (0.58, (104, 70, 26)),
            (0.82, (134, 92, 36)),
            (1.00, (162, 114, 48)),
        ],
        smooth=True,
    )
    chip_col = color_ramp(bark_chips.cell_id, [(0.75, (64, 42, 22)), (1.0, (98, 66, 36))])
    albedo = mix_rgb(albedo, chip_col, chip_mask * 0.65)
    albedo = apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.12)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.040, brush_amp=0.028, height_amp=0.030, seed=seed + 127)
    albedo = vibrant_harmonize(albedo, saturation=1.12, contrast=1.05)

    roughness = np.clip(0.82 + 0.12 * (1.0 - height) - 0.10 * smoothstep(0.7, 0.95, needle_layer), 0.65, 0.96).astype(np.float32)
    subsurface = np.clip(0.10 + 0.18 * smoothstep(0.45, 0.92, needle_layer), 0.05, 0.30).astype(np.float32)
    return albedo, height, roughness, subsurface


def gen_dirt_podzol_top(size: int) -> PBRMaterial:
    albedo, height, roughness, subsurface = _synth_podzol_surface(size, seed_for("dirt_podzol_top"))
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.8,
        periodic=True,
    )


def gen_dirt_podzol_side(size: int) -> PBRMaterial:
    """Brown dirt side topped by thick overhanging russet pine-needle blanket (MERS)."""
    seed = seed_for("dirt_podzol_side")
    dirt = get_dirt_base(size)
    pod_alb, pod_h, pod_rgh, pod_sss = _synth_podzol_surface(size, seed + 5)

    lip_mask, shadow_under = make_overhang_mask(
        size, mean_depth=0.26, wave_amp=0.075, seed=seed + 23, blade_jaggedness=0.045, sharpness=0.014,
    )
    dirt_rgb = np.clip(np.rint(dirt.albedo.astype(np.float32) * (1.0 - 0.34 * shadow_under)[..., None]), 0, 255).astype(np.uint8)
    albedo = mix_rgb(dirt_rgb, pod_alb, lip_mask)

    height = np.clip(dirt.height * 0.64 * (1.0 - lip_mask) + (0.48 + 0.50 * pod_h) * lip_mask, 0.0, 1.0).astype(np.float32)
    roughness = np.clip(dirt.roughness * (1.0 - lip_mask) + pod_rgh * lip_mask, 0.60, 0.96).astype(np.float32)
    subsurface = np.clip(pod_sss * lip_mask, 0.0, 0.32).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.8,
        periodic=True,
    )


def gen_dirt_with_roots(size: int) -> PBRMaterial:
    """Rich soil interlaced with winding gnarled pale-tan tree/azalea roots (MERS)."""
    seed = seed_for("dirt_with_roots")
    dirt = get_dirt_base(size)

    # Branching meandering root networks via domain-warped ridged_fbm at two scales!
    roots_lg = domain_warp_fbm(
        size, period=5, octaves=3, persistence=0.55,
        warp_period=3, warp_amp=0.14, seed=seed + 13, mode="ridged", warp_levels=2,
    )
    roots_sm = domain_warp_fbm(
        size, period=11, octaves=3, persistence=0.52,
        warp_period=5, warp_amp=0.11, seed=seed + 37, mode="ridged", warp_levels=1,
    )
    root_weave = fbm(size, period=8, octaves=3, seed=seed + 59)  # modulates diving in/out of soil
    bark_grain = anisotropic_grain(size, direction="vertical", freq_along=8, freq_across=48, warp_amp=0.05, octaves=3, seed=seed + 73)

    # Cylindrical root ridge profile protruding smoothly out of the dirt
    r_lg_mask = smoothstep(0.72, 0.86, roots_lg) * smoothstep(0.28, 0.62, root_weave)
    r_sm_mask = smoothstep(0.76, 0.90, roots_sm) * smoothstep(0.32, 0.68, 1.0 - root_weave)
    root_mask = np.clip(np.maximum(r_lg_mask, r_sm_mask * 0.85), 0.0, 1.0)
    root_cyl = np.clip(np.maximum(
        smoothstep(0.70, 0.96, roots_lg) * r_lg_mask,
        smoothstep(0.74, 0.96, roots_sm) * r_sm_mask * 0.85,
    ), 0.0, 1.0)

    # Warm pale-tan/cinnamon gnarled root palette contrasting clearly against loamy brown dirt
    root_tone = np.clip(0.55 * root_cyl + 0.30 * bark_grain + 0.15 * root_weave, 0.0, 1.0)
    root_col = color_ramp(
        root_tone,
        [
            (0.00, (112, 80, 56)),
            (0.40, (154, 114, 82)),
            (0.75, (186, 144, 108)),
            (1.00, (210, 170, 132)),
        ],
        smooth=True,
    )

    albedo = mix_rgb(dirt.albedo, root_col, root_mask)
    height = np.clip(dirt.height * 0.65 * (1.0 - root_mask * 0.6) + (0.45 + 0.55 * root_cyl) * root_mask, 0.0, 1.0).astype(np.float32)
    albedo = apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.036, brush_amp=0.022, height_amp=0.026, seed=seed + 97)

    roughness = np.clip(dirt.roughness * (1.0 - root_mask) + (0.74 + 0.14 * (1.0 - bark_grain)) * root_mask, 0.58, 0.96).astype(np.float32)
    subsurface = np.clip(0.18 * root_mask, 0.0, 0.22).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=4.0,
        periodic=True,
    )


def _gen_farmland(size: int, wet: bool) -> PBRMaterial:
    """Tilled agricultural soil with 4 crisp horizontal plowed furrows (dry matte vs wet glossy)."""
    name = "farmland_wet" if wet else "farmland_dry"
    seed = seed_for(name)
    u, v = uv_grids(size)

    # 4 iconic plowed furrows across the block (matching vanilla's 4-row tilled pattern!)
    row_warp = (fbm(size, period=(6, 4), octaves=3, seed=seed + 13) - 0.5) * 0.032
    phase = (v + row_warp) * 4.0 * 2.0 * np.pi
    # Rounded plowed ridge crest + sharper V-trough groove
    furrow_wave = 0.5 + 0.5 * np.sin(phase)
    ridge_shape = np.power(np.clip(furrow_wave, 0.0, 1.0), 0.72).astype(np.float32)
    trough_mask = smoothstep(0.45, 0.08, ridge_shape)

    clods = voronoi(size, cells=(18, 12), jitter=0.90, seed=seed + 29, warp_amp=0.02, warp_period=6)
    crumbs = fbm(size, period=34, octaves=4, persistence=0.58, seed=seed + 53)
    loam = domain_warp_fbm(size, period=8, octaves=4, warp_period=4, warp_amp=0.06, seed=seed + 71)

    height = np.clip(
        0.54 * ridge_shape
        + 0.22 * (1.0 - clods.f1)
        + 0.14 * crumbs
        + 0.10 * loam,
        0.0,
        1.0,
    ).astype(np.float32)

    tone = np.clip(0.42 * ridge_shape + 0.26 * loam + 0.18 * clods.cell_id + 0.14 * crumbs, 0.0, 1.0)
    if wet:
        # Deep hydrated espresso-chocolate farmland (vanilla mean [81, 44, 15])
        albedo = color_ramp(
            tone,
            [
                (0.00, (34, 17, 6)),
                (0.30, (58, 30, 11)),
                (0.62, (82, 45, 17)),
                (0.86, (104, 58, 22)),
                (1.00, (120, 70, 28)),
            ],
            smooth=True,
        )
        # Glossy rainwater / moisture film collecting in furrow troughs & hollows!
        puddle = np.clip(trough_mask * 0.78 + smoothstep(0.42, 0.20, height) * 0.45, 0.0, 1.0)
        roughness = np.clip(0.58 - 0.42 * puddle + 0.08 * (1.0 - crumbs), 0.12, 0.68).astype(np.float32)
        ao_str = 0.26
    else:
        # Warm dusty sun-baked tilled soil (vanilla mean [143, 102, 70])
        albedo = color_ramp(
            tone,
            [
                (0.00, (78, 52, 34)),
                (0.28, (112, 78, 52)),
                (0.58, (144, 104, 71)),
                (0.84, (168, 124, 86)),
                (1.00, (188, 142, 102)),
            ],
            smooth=True,
        )
        roughness = np.clip(0.86 + 0.10 * (1.0 - ridge_shape) + 0.04 * (1.0 - crumbs), 0.76, 0.97).astype(np.float32)
        ao_str = 0.30

    albedo = apply_cavity_ao(albedo, height, strength=ao_str, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.12)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.038, brush_amp=0.018, height_amp=0.026, seed=seed + 97)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.05)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.2,
        periodic=True,
    )


def gen_farmland_dry(size: int) -> PBRMaterial:
    return _gen_farmland(size, wet=False)


def gen_farmland_wet(size: int) -> PBRMaterial:
    return _gen_farmland(size, wet=True)


def _synth_mycelium_surface(size: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Velvety lavender-mauve fungal web interlaced with delicate pale-lilac hyphal threads."""
    velvet = domain_warp_fbm(
        size, period=7, octaves=5, persistence=0.56,
        warp_period=4, warp_amp=0.085, seed=seed + 11, warp_levels=2,
    )
    hyphae = domain_warp_fbm(
        size, period=16, octaves=4, persistence=0.58,
        warp_period=6, warp_amp=0.075, seed=seed + 37, mode="ridged",
    )
    fine_web = ridged_fbm(size, period=34, octaves=3, persistence=0.55, seed=seed + 67)
    spores = voronoi(size, cells=28, jitter=0.92, seed=seed + 91)
    pore_pits = (1.0 - smoothstep(0.08, 0.26, spores.f1)) * smoothstep(0.72, 0.88, spores.cell_id)

    web_mask = smoothstep(0.62, 0.88, hyphae)
    height = np.clip(0.44 * velvet + 0.24 * web_mask + 0.16 * fine_web - 0.20 * pore_pits, 0.0, 1.0).astype(np.float32)

    tone = np.clip(0.50 * velvet + 0.28 * web_mask + 0.16 * fine_web - 0.16 * pore_pits, 0.0, 1.0)
    # Velvety lavender-gray fungal palette (vanilla mean [111, 98, 101])
    albedo = color_ramp(
        tone,
        [
            (0.00, (74, 64, 70)),
            (0.32, (98, 86, 94)),
            (0.62, (118, 104, 114)),
            (0.84, (142, 126, 138)),
            (1.00, (168, 152, 166)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.24, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.10)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.032, brush_amp=0.022, height_amp=0.022, seed=seed + 113)
    albedo = vibrant_harmonize(albedo, saturation=1.10, contrast=1.04)

    roughness = np.clip(0.84 + 0.10 * (1.0 - web_mask) + 0.06 * pore_pits, 0.72, 0.96).astype(np.float32)
    subsurface = np.clip(0.24 + 0.20 * web_mask + 0.10 * velvet, 0.14, 0.48).astype(np.float32)
    return albedo, height, roughness, subsurface


def gen_mycelium_top(size: int) -> PBRMaterial:
    albedo, height, roughness, subsurface = _synth_mycelium_surface(size, seed_for("mycelium_top"))
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.2,
        periodic=True,
    )


def gen_mycelium_side(size: int) -> PBRMaterial:
    """Dark earth side topped by overhanging velvety lavender mycelium mat with hyphal tendrils (MERS)."""
    seed = seed_for("mycelium_side")
    dirt = get_dirt_base(size)
    myc_alb, myc_h, myc_rgh, myc_sss = _synth_mycelium_surface(size, seed + 7)

    lip_mask, shadow_under = make_overhang_mask(
        size, mean_depth=0.25, wave_amp=0.080, seed=seed + 29, blade_jaggedness=0.055, sharpness=0.013,
    )
    dirt_rgb = np.clip(np.rint(dirt.albedo.astype(np.float32) * (1.0 - 0.32 * shadow_under)[..., None]), 0, 255).astype(np.uint8)
    albedo = mix_rgb(dirt_rgb, myc_alb, lip_mask)

    height = np.clip(dirt.height * 0.62 * (1.0 - lip_mask) + (0.48 + 0.48 * myc_h) * lip_mask, 0.0, 1.0).astype(np.float32)
    roughness = np.clip(dirt.roughness * (1.0 - lip_mask) + myc_rgh * lip_mask, 0.64, 0.96).astype(np.float32)
    subsurface = np.clip(myc_sss * lip_mask, 0.0, 0.48).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.5,
        periodic=True,
    )


def gen_mud(size: int) -> PBRMaterial:
    """Dark glistening wet mangrove silt with glossy rainwater slicks & viscous swirls (MER)."""
    seed = seed_for("mud")
    swirl = domain_warp_fbm(
        size, period=6, octaves=5, persistence=0.54,
        warp_period=3, warp_amp=0.11, seed=seed, warp_levels=2,
    )
    mounds = voronoi(size, cells=9, jitter=0.90, seed=seed + 23, warp_amp=0.04, warp_period=5)
    silt = fbm(size, period=28, octaves=4, persistence=0.55, seed=seed + 47)

    # Viscous rounded mud lumps + flat glossy rainwater hollows
    mound_h = smoothstep(0.10, 0.72, 1.0 - mounds.f1)
    raw_h = np.clip(0.48 * swirl + 0.34 * mound_h + 0.18 * silt, 0.0, 1.0)
    # Shallow puddles flatten the lowest ~28% into glossy reflective pools
    puddle_mask = smoothstep(0.42, 0.24, raw_h)
    height = np.clip(raw_h * (1.0 - 0.75 * puddle_mask) + 0.26 * (0.75 * puddle_mask), 0.0, 1.0).astype(np.float32)

    # Dark cool slate-umber mangrove mud (vanilla mean [60, 57, 60])
    tone = np.clip(0.55 * swirl + 0.25 * mound_h + 0.20 * silt - 0.16 * puddle_mask, 0.0, 1.0)
    albedo = color_ramp(
        tone,
        [
            (0.00, (34, 32, 36)),
            (0.32, (48, 45, 50)),
            (0.65, (62, 58, 63)),
            (0.88, (76, 71, 75)),
            (1.00, (90, 84, 86)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=False)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.026, brush_amp=0.015, height_amp=0.018, seed=seed + 79)

    # Wet glossy puddle slicks (R=0.14) vs damp viscous mud (R=0.46-0.58)
    roughness = np.clip(0.54 - 0.40 * puddle_mask + 0.08 * (1.0 - swirl), 0.12, 0.66).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.0,
        periodic=True,
    )


def gen_packed_mud(size: int) -> PBRMaterial:
    """Warm sun-baked adobe earth studded with criss-crossing golden straw flecks & dry cracks (MER)."""
    seed = seed_for("packed_mud")
    adobe = domain_warp_fbm(size, period=7, octaves=5, persistence=0.55, warp_period=4, warp_amp=0.07, seed=seed)
    cracks = smoothstep(0.78, 0.94, ridged_fbm(size, period=11, octaves=4, seed=seed + 23))
    grain = fbm(size, period=34, octaves=4, seed=seed + 47)

    # Multi-directional chopped golden straw stalks embedded in adobe
    st_h = anisotropic_grain(size, direction="horizontal", freq_along=12, freq_across=62, warp_amp=0.035, octaves=3, seed=seed + 71)
    st_v = anisotropic_grain(size, direction="vertical", freq_along=12, freq_across=62, warp_amp=0.035, octaves=3, seed=seed + 97)
    patch_h = fbm(size, period=14, octaves=2, seed=seed + 113)
    patch_v = fbm(size, period=14, octaves=2, seed=seed + 131)
    straw_h = smoothstep(0.74, 0.88, st_h) * smoothstep(0.54, 0.74, patch_h)
    straw_v = smoothstep(0.74, 0.88, st_v) * smoothstep(0.54, 0.74, patch_v)
    straw_mask = np.clip(np.maximum(straw_h, straw_v), 0.0, 1.0)

    height = np.clip(0.48 * adobe + 0.28 * grain + 0.20 * straw_mask - 0.26 * cracks, 0.0, 1.0).astype(np.float32)

    tone = np.clip(0.54 * adobe + 0.30 * grain + 0.16 * (1.0 - cracks), 0.0, 1.0)
    # Sun-baked terracotta-adobe palette (vanilla mean [142, 106, 79])
    albedo = color_ramp(
        tone,
        [
            (0.00, (98, 70, 50)),
            (0.32, (126, 93, 68)),
            (0.64, (148, 111, 82)),
            (0.88, (168, 130, 98)),
            (1.00, (184, 146, 112)),
        ],
        smooth=True,
    )
    straw_col = color_ramp(np.maximum(st_h, st_v), [(0.70, (186, 152, 92)), (1.00, (224, 194, 128))])
    albedo = mix_rgb(albedo, straw_col, straw_mask * 0.82)
    albedo = apply_cavity_ao(albedo, height, strength=0.26, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.11)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.036, brush_amp=0.018, height_amp=0.025, seed=seed + 157)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.04)

    roughness = np.clip(0.84 + 0.10 * cracks - 0.12 * straw_mask + 0.05 * (1.0 - grain), 0.68, 0.96).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.4,
        periodic=True,
    )


def gen_mud_bricks(size: int) -> PBRMaterial:
    """Hand-molded sun-dried adobe mud brick masonry with recessed sandy mortar & straw flecks (MER)."""
    seed = seed_for("mud_bricks")
    # Classic 4x2 running bond with organic slight handmade wobble!
    grid = masonry_grid(
        size, rows=4, cols=2, stagger=0.5,
        mortar_width=0.068, bevel_width=0.10,
        jitter=0.04, warp_amp=0.008, warp_period=8, seed=seed,
    )
    clay_tex = domain_warp_fbm(size, period=9, octaves=5, persistence=0.54, warp_period=5, warp_amp=0.055, seed=seed + 19)
    straw = anisotropic_grain(size, direction="horizontal", freq_along=10, freq_across=54, warp_amp=0.04, octaves=3, seed=seed + 43)
    straw_patch = fbm(size, period=12, octaves=2, seed=seed + 61)
    straw_mask = smoothstep(0.76, 0.90, straw) * smoothstep(0.56, 0.78, straw_patch) * (1.0 - grid.mortar_mask)
    grain = fbm(size, period=38, octaves=4, seed=seed + 83)

    # Brick face tone varies gently per handmade brick (grid.brick_id)
    brick_var = (grid.brick_id - 0.5) * 0.24
    brick_tone = np.clip(0.48 * clay_tex + 0.24 * grain + 0.28 * grid.height + brick_var, 0.0, 1.0)
    brick_col = color_ramp(
        brick_tone,
        [
            (0.00, (98, 70, 52)),
            (0.30, (126, 93, 70)),
            (0.62, (150, 113, 86)),
            (0.86, (170, 132, 102)),
            (1.00, (186, 148, 116)),
        ],
        smooth=True,
    )
    straw_col = color_ramp(straw, [(0.72, (182, 148, 92)), (1.00, (218, 186, 124))])
    brick_col = mix_rgb(brick_col, straw_col, straw_mask * 0.65)

    mortar_col = color_ramp(grain, [(0.0, (78, 58, 46)), (0.5, (104, 80, 66)), (1.0, (124, 98, 82))])
    albedo = mix_rgb(brick_col, mortar_col, grid.mortar_mask)

    height = np.clip(
        grid.height * (0.68 + 0.20 * clay_tex + 0.12 * grain + 0.08 * straw_mask)
        + grid.mortar_mask * (0.14 + 0.12 * grain),
        0.0,
        1.0,
    ).astype(np.float32)

    albedo = apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.036, brush_amp=0.018, height_amp=0.024, seed=seed + 109)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.05)

    roughness = np.clip(0.80 + 0.14 * grid.mortar_mask + 0.08 * (1.0 - clay_tex) - 0.10 * straw_mask, 0.66, 0.96).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.0,
        periodic=True,
    )


def gen_clay(size: int) -> PBRMaterial:
    """Smooth damp malleable blue-gray mineral clay with silky sheen & lower roughness (MER)."""
    seed = seed_for("clay")
    folds = domain_warp_fbm(
        size, period=6, octaves=5, persistence=0.50,
        warp_period=3, warp_amp=0.10, seed=seed, warp_levels=2,
    )
    hollows = voronoi(size, cells=8, jitter=0.88, seed=seed + 23, warp_amp=0.035, warp_period=5)
    fine_silt = fbm(size, period=30, octaves=4, persistence=0.48, seed=seed + 53)

    # Soft thumb-smoothed conchoidal hollows & silky damp ridges
    smooth_cup = smoothstep(0.08, 0.85, 1.0 - hollows.f1)
    height = np.clip(0.54 * folds + 0.30 * smooth_cup + 0.16 * fine_silt, 0.0, 1.0).astype(np.float32)

    tone = np.clip(0.56 * folds + 0.26 * smooth_cup + 0.18 * fine_silt, 0.0, 1.0)
    # Cool blue-gray mineral clay (vanilla mean [160, 166, 179])
    albedo = color_ramp(
        tone,
        [
            (0.00, (124, 132, 148)),
            (0.32, (146, 153, 168)),
            (0.62, (162, 169, 183)),
            (0.86, (176, 182, 196)),
            (1.00, (192, 198, 210)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.16, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.10)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.018, brush_amp=0.014, height_amp=0.014, seed=seed + 79)

    # Damp smooth mineral clay sheen (significantly glossier than dry dirt/stone!)
    roughness = np.clip(0.42 + 0.18 * (1.0 - folds) + 0.06 * (1.0 - fine_silt), 0.34, 0.64).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=2.5,
        periodic=True,
    )


def _gen_muddy_mangrove_roots(size: int, is_top: bool) -> PBRMaterial:
    """Interwoven gnarled woody mangrove root knots packed tightly with wet glistening mud (MER)."""
    name = "muddy_mangrove_roots_top" if is_top else "muddy_mangrove_roots_side"
    seed = seed_for(name)
    mud = gen_mud(size)

    if is_top:
        # Swirling interwoven root crowns across top face
        r1 = domain_warp_fbm(size, period=6, octaves=4, persistence=0.55, warp_period=4, warp_amp=0.14, seed=seed + 11, mode="ridged", warp_levels=2)
        r2 = domain_warp_fbm(size, period=11, octaves=3, persistence=0.52, warp_period=5, warp_amp=0.11, seed=seed + 31, mode="ridged")
        bark = anisotropic_grain(size, direction="horizontal", freq_along=8, freq_across=44, warp_amp=0.06, octaves=4, seed=seed + 59)
    else:
        # Dense tangled vertical mangrove prop roots descending through wet silt
        r1 = domain_warp_fbm(size, period=(10, 4), octaves=4, persistence=0.56, warp_period=(5, 3), warp_amp=0.09, seed=seed + 11, mode="ridged", warp_levels=2)
        r2 = domain_warp_fbm(size, period=(18, 6), octaves=3, persistence=0.52, warp_period=(6, 4), warp_amp=0.07, seed=seed + 31, mode="ridged")
        bark = anisotropic_grain(size, direction="vertical", freq_along=6, freq_across=52, warp_amp=0.05, octaves=4, seed=seed + 59)

    root_field = np.clip(0.68 * r1 + 0.32 * r2, 0.0, 1.0)
    root_mask = smoothstep(0.46, 0.62, root_field)
    root_dome = smoothstep(0.44, 0.92, root_field)

    # Damp dark brown mangrove bark roots (vanilla mean [68, 58, 48])
    bark_tone = np.clip(0.48 * root_dome + 0.38 * bark + 0.14 * r2, 0.0, 1.0)
    root_col = color_ramp(
        bark_tone,
        [
            (0.00, (44, 34, 24)),
            (0.35, (68, 52, 36)),
            (0.68, (92, 72, 50)),
            (1.00, (116, 92, 66)),
        ],
        smooth=True,
    )

    albedo = mix_rgb(mud.albedo, root_col, root_mask)
    height = np.clip(mud.height * 0.42 * (1.0 - root_mask) + (0.42 + 0.56 * root_dome + 0.08 * bark) * root_mask, 0.0, 1.0).astype(np.float32)
    albedo = apply_cavity_ao(albedo, height, strength=0.34, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(
        albedo, height, speckle_amp=0.034, brush_amp=0.026,
        brush_direction="horizontal" if is_top else "vertical",
        height_amp=0.026, seed=seed + 89,
    )

    # Glossy wet mud crevices (R=0.18-0.38) vs damp fibrous bark roots (R=0.68-0.84)
    roughness = np.clip(mud.roughness * 0.78 * (1.0 - root_mask) + (0.68 + 0.16 * (1.0 - bark)) * root_mask, 0.12, 0.90).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.2,
        periodic=True,
    )


def gen_muddy_mangrove_roots_side(size: int) -> PBRMaterial:
    return _gen_muddy_mangrove_roots(size, is_top=False)


def gen_muddy_mangrove_roots_top(size: int) -> PBRMaterial:
    return _gen_muddy_mangrove_roots(size, is_top=True)


GENERATORS: Dict[str, Callable[[int], PBRMaterial]] = {
    "grass_top": gen_grass_top,
    "grass_side": gen_grass_side,
    "grass_carried": gen_grass_carried,
    "grass_side_carried": gen_grass_side_carried,
    "grass_side_snowed": gen_grass_side_snowed,
    "grass_block_snow": gen_grass_block_snow,
    "grass_path_top": gen_grass_path_top,
    "grass_path_side": gen_grass_path_side,
    "dirt": gen_dirt,
    "coarse_dirt": gen_coarse_dirt,
    "dirt_podzol_top": gen_dirt_podzol_top,
    "dirt_podzol_side": gen_dirt_podzol_side,
    "dirt_with_roots": gen_dirt_with_roots,
    "farmland_dry": gen_farmland_dry,
    "farmland_wet": gen_farmland_wet,
    "mycelium_top": gen_mycelium_top,
    "mycelium_side": gen_mycelium_side,
    "mud": gen_mud,
    "packed_mud": gen_packed_mud,
    "mud_bricks": gen_mud_bricks,
    "clay": gen_clay,
    "muddy_mangrove_roots_side": gen_muddy_mangrove_roots_side,
    "muddy_mangrove_roots_top": gen_muddy_mangrove_roots_top,
}
