"""
sand_sandstone.py - Procedural PBR synthesis for all 13 Sand, Red Sand,
Gravel, Sandstone & Red Sandstone textures.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple

import numpy as np

from generator.core import (
    PBRMaterial,
    add_micro_detail,
    apply_cavity_ao,
    apply_edge_highlight,
    color_ramp,
    domain_warp_fbm,
    fbm,
    masonry_grid,
    ridged_fbm,
    smoothstep,
    value_fbm,
    vibrant_harmonize,
    voronoi,
)

from .common import (
    bevel_frame,
    mix_rgb,
    seed_for,
    uv_grids,
    vanilla_sculpt_guide,
)

SANDSTONE_PALETTE: Sequence[Tuple[float, Tuple[int, int, int]]] = [
    (0.00, (164, 140, 92)),
    (0.28, (198, 178, 126)),
    (0.58, (220, 206, 158)),
    (0.84, (234, 224, 178)),
    (1.00, (246, 238, 198)),
]

RED_SANDSTONE_PALETTE: Sequence[Tuple[float, Tuple[int, int, int]]] = [
    (0.00, (124, 56, 14)),
    (0.28, (160, 80, 22)),
    (0.58, (188, 100, 31)),
    (0.84, (210, 118, 44)),
    (1.00, (228, 138, 62)),
]


def _gen_sand_variant(size: int, name: str, is_red: bool) -> PBRMaterial:
    """Wind-rippled desert dunes + fine tactile quartz micro-grains & specular sparkles (MER)."""
    seed = seed_for(name)
    u, v = uv_grids(size)

    # Graceful periodic wind-sculpted desert dune ripples (gentle oblique orientation)
    warp = domain_warp_fbm(size, period=4, octaves=3, persistence=0.5, warp_period=2, warp_amp=0.06, seed=seed + 11)
    ripple_phase = (v * 5.0 + u * 2.0 + (warp - 0.5) * 1.15) * 2.0 * np.pi
    # Asymmetric windward/leeward sand dune profile!
    ripples = 0.5 + 0.5 * np.sin(ripple_phase + 0.28 * np.sin(ripple_phase))
    ripples = np.power(np.clip(ripples, 0.0, 1.0), 0.85).astype(np.float32)

    macro_drift = fbm(size, period=5, octaves=4, persistence=0.52, seed=seed + 29)
    fine_grains = fbm(size, period=56, octaves=3, persistence=0.60, seed=seed + 53)
    # Sparkling sunlit quartz micro-crystals scattered across sand surface!
    quartz_field = value_fbm(size, period=112 if size >= 512 else 56, octaves=2, seed=seed + 83)
    sparkles = smoothstep(0.85, 0.94, quartz_field)

    height = np.clip(0.52 * ripples + 0.24 * macro_drift + 0.18 * fine_grains + 0.08 * sparkles, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.46 * ripples + 0.28 * macro_drift + 0.22 * fine_grains + 0.14 * sparkles, 0.0, 1.0)

    if is_red:
        palette = [
            (0.00, (148, 72, 20)),
            (0.30, (176, 92, 28)),
            (0.62, (196, 107, 36)),
            (0.86, (214, 122, 46)),
            (1.00, (232, 144, 68)),
        ]
    else:
        palette = [
            (0.00, (186, 168, 122)),
            (0.30, (208, 194, 148)),
            (0.62, (224, 212, 166)),
            (0.86, (236, 226, 182)),
            (1.00, (248, 240, 202)),
        ]

    albedo = color_ramp(tone, palette, smooth=True)
    albedo = apply_cavity_ao(albedo, height, strength=0.14, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.08)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.028, brush_amp=0.012, height_amp=0.020, seed=seed + 109)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.03)

    # Matte granular sand with dazzling low-roughness quartz micro-glints!
    roughness = np.clip(0.85 + 0.08 * (1.0 - ripples) - 0.65 * sparkles, 0.16, 0.94).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=2.6,
        periodic=True,
    )


def gen_sand(size: int) -> PBRMaterial:
    return _gen_sand_variant(size, "sand", is_red=False)


def gen_red_sand(size: int) -> PBRMaterial:
    return _gen_sand_variant(size, "red_sand", is_red=True)


def gen_gravel(size: int) -> PBRMaterial:
    """Tightly packed rounded multicolored river pebbles with deep Voronoi crevice normals (MER)."""
    seed = seed_for("gravel")

    # Three layered Voronoi pebble scales: main cobbles, medium filler stones, fine grit
    v1 = voronoi(size, cells=12, jitter=0.92, seed=seed + 11, warp_amp=0.022, warp_period=6)
    v2 = voronoi(size, cells=22, jitter=0.92, seed=seed + 37, warp_amp=0.016, warp_period=10)
    v3 = voronoi(size, cells=38, jitter=0.90, seed=seed + 71)
    rock_grain = fbm(size, period=38, octaves=4, persistence=0.56, seed=seed + 97)

    # Rounded convex dome per pebble with deep crisp Voronoi crevices
    dome1 = np.sqrt(np.clip(smoothstep(0.02, 0.30, v1.edge) * (1.0 - v1.f1 * 0.65), 0.0, 1.0))
    dome2 = np.sqrt(np.clip(smoothstep(0.02, 0.28, v2.edge) * (1.0 - v2.f1 * 0.65), 0.0, 1.0))
    dome3 = np.sqrt(np.clip(smoothstep(0.02, 0.26, v3.edge) * (1.0 - v3.f1 * 0.70), 0.0, 1.0))

    # Height-select pebbles cleanly so smaller pebbles tuck naturally into crevices between large ones!
    h1 = dome1 * (0.76 + 0.24 * v1.cell_id)
    h2 = dome2 * (0.62 + 0.24 * v2.cell_id)
    h3 = dome3 * 0.44

    use_1 = h1 >= np.maximum(h2, h3)
    use_2 = (~use_1) & (h2 >= h3)
    pebble_h = np.maximum(h1, np.maximum(h2, h3)).astype(np.float32)
    pebble_id = np.where(use_1, v1.cell_id, np.where(use_2, v2.cell_id, v3.cell_id)).astype(np.float32)
    crevice = smoothstep(0.32, 0.05, pebble_h)

    height = np.clip(0.84 * pebble_h + 0.16 * rock_grain, 0.0, 1.0).astype(np.float32)

    # Multicolored natural river pebble palette (flint charcoal, cool slate, warm taupe, pale quartz, subtle tan)
    # Use pebble_id cleanly to give each individual stone a cohesive geological color!
    pebble_pal = color_ramp(
        pebble_id,
        [
            (0.00, (82, 80, 82)),     # dark flint
            (0.18, (112, 108, 108)),  # cool river gray
            (0.38, (134, 126, 120)),  # warm taupe pebble
            (0.56, (124, 126, 132)),  # blue-slate cobble
            (0.74, (150, 142, 134)),  # warm sandstone pebble
            (0.88, (164, 162, 160)),  # pale limestone
            (1.00, (184, 178, 170)),  # bright quartz stone
        ],
        smooth=False,
    )
    # Modulate pebble surface gently by fine rock grain & dome curvature
    mod = (0.86 + 0.22 * rock_grain + 0.10 * pebble_h)[..., None]
    albedo = np.clip(np.rint(pebble_pal.astype(np.float32) * mod), 0, 255).astype(np.uint8)
    # Dark earthy grit inside deep pebble crevices
    grit_col = np.broadcast_to(np.array([56, 52, 50], dtype=np.uint8), (size, size, 3))
    albedo = mix_rgb(albedo, grit_col, crevice * 0.72)

    albedo = apply_cavity_ao(albedo, height, strength=0.38, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.036, brush_amp=0.015, height_amp=0.024, seed=seed + 131)

    # Smooth water-worn river pebbles (R=0.58-0.78) vs rough dark interstitial grit (R=0.92)
    roughness = np.clip(0.62 + 0.18 * (1.0 - pebble_id) + 0.26 * crevice, 0.52, 0.95).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.6,
        periodic=True,
    )


def _sandstone_strata_fields(size: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared sedimentary sandstone micro-grain, horizontal bedding strata, and quartz sparkle."""
    strata = domain_warp_fbm(
        size, period=(3, 14), octaves=5, persistence=0.55,
        warp_period=(3, 6), warp_amp=0.035, seed=seed + 11,
    )
    grain = fbm(size, period=44, octaves=4, persistence=0.56, seed=seed + 37)
    pits = voronoi(size, cells=26, jitter=0.92, seed=seed + 61)
    pit_mask = (1.0 - smoothstep(0.06, 0.20, pits.f1)) * smoothstep(0.76, 0.90, pits.cell_id)
    sparkle = smoothstep(0.88, 0.96, value_fbm(size, period=96 if size >= 512 else 48, octaves=2, seed=seed + 89))
    return strata, grain, pit_mask.astype(np.float32), sparkle.astype(np.float32)


def _gen_sandstone_top(size: int, name: str, palette: Sequence[Tuple[float, Tuple[int, int, int]]]) -> PBRMaterial:
    """Smooth compacted wind-planed sandstone slab top with subtle dressed border & quartz sparkle (MER)."""
    seed = seed_for(name)
    strata, grain, pit_mask, sparkle = _sandstone_strata_fields(size, seed)
    swirl = domain_warp_fbm(size, period=6, octaves=4, persistence=0.52, warp_period=3, warp_amp=0.06, seed=seed + 131)
    b_dh, groove, bevel = bevel_frame(size, border_frac=0.045, bevel_frac=0.045, groove_depth=0.22)

    height = np.clip(0.54 + 0.20 * swirl + 0.16 * grain - 0.14 * pit_mask + b_dh, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.45 * swirl + 0.35 * grain + 0.16 * (1.0 - pit_mask) + 0.12 * bevel - 0.24 * groove + 0.12 * sparkle, 0.0, 1.0)
    albedo = color_ramp(tone, palette, smooth=True)
    albedo = apply_cavity_ao(albedo, height, strength=0.20, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.12)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.028, brush_amp=0.014, height_amp=0.020, seed=seed + 163)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.03)

    roughness = np.clip(0.78 + 0.12 * pit_mask + 0.10 * groove - 0.52 * sparkle, 0.22, 0.94).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.0,
        periodic=True,
    )


def _gen_sandstone_bottom(size: int, name: str, palette: Sequence[Tuple[float, Tuple[int, int, int]]]) -> PBRMaterial:
    """Rough raw fractured sedimentary sandstone underside with cobble-like cleaved bedding (MER)."""
    seed = seed_for(name)
    strata, grain, pit_mask, sparkle = _sandstone_strata_fields(size, seed)
    chunks = voronoi(size, cells=9, jitter=0.90, seed=seed + 137, warp_amp=0.032, warp_period=6)
    cracks = smoothstep(0.70, 0.92, ridged_fbm(size, period=10, octaves=4, seed=seed + 173))
    seam = 1.0 - smoothstep(0.02, 0.14, chunks.edge)

    height = np.clip(0.38 * (1.0 - chunks.f1 * 0.75) + 0.26 * strata + 0.20 * grain + 0.16 * chunks.cell_id - 0.24 * cracks - 0.18 * seam, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.36 * strata + 0.28 * chunks.cell_id + 0.20 * grain + 0.16 * (1.0 - seam) - 0.24 * cracks - 0.14 * pit_mask, 0.0, 1.0)
    albedo = color_ramp(tone, palette, smooth=True)
    albedo = apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.036, brush_amp=0.018, height_amp=0.028, seed=seed + 199)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.05)

    roughness = np.clip(0.84 + 0.10 * cracks + 0.06 * seam - 0.45 * sparkle, 0.30, 0.96).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.0,
        periodic=True,
    )


def _gen_sandstone_normal_side(size: int, name: str, palette: Sequence[Tuple[float, Tuple[int, int, int]]]) -> PBRMaterial:
    """
    Iconic layered desert sandstone side (`sandstone_normal` / `red_sandstone_normal`):
    - Top ~25%: smooth dressed cap course with subtle vertical joints
    - Lower ~75%: rich horizontal sedimentary bedding strata with weathered crevices
    """
    seed = seed_for(name)
    u, v = uv_grids(size)
    strata, grain, pit_mask, sparkle = _sandstone_strata_fields(size, seed)

    # Dressed upper cap frieze (v < 0.25) separated by crisp horizontal shadow groove
    cap_groove = np.exp(-((v - 0.25) / 0.016) ** 2).astype(np.float32)
    top_cap = smoothstep(0.26, 0.23, v)

    # Fine horizontal sedimentary bedding bands across lower 75%
    band_warp = (fbm(size, period=(4, 6), octaves=3, seed=seed + 127) - 0.5) * 0.025
    bedding = 0.5 + 0.5 * np.sin((v + band_warp) * 9.0 * 2.0 * np.pi)
    bedding_fine = 0.5 + 0.5 * np.sin((v + band_warp * 1.4) * 21.0 * 2.0 * np.pi)
    sed_layers = np.clip(0.55 * bedding + 0.25 * bedding_fine + 0.20 * strata, 0.0, 1.0)

    # Subtle weathered sedimentary pockets in lower raw stone
    raw_chunks = voronoi(size, cells=(10, 14), jitter=0.82, seed=seed + 151, warp_amp=0.020, warp_period=6)
    raw_seam = (1.0 - smoothstep(0.015, 0.09, raw_chunks.edge)) * (1.0 - top_cap)

    # Clean vertical dressed joints inside upper cap band only
    cap_joints = (np.exp(-((np.mod(u * 2.0 + 0.5, 1.0) - 0.5) / 0.022) ** 2)) * top_cap

    height = np.clip(
        top_cap * (0.72 + 0.14 * grain - 0.26 * cap_joints)
        + (1.0 - top_cap) * (0.44 + 0.26 * sed_layers + 0.18 * grain - 0.18 * raw_seam - 0.14 * pit_mask)
        - 0.36 * cap_groove,
        0.0,
        1.0,
    ).astype(np.float32)

    tone = np.clip(
        top_cap * (0.64 + 0.22 * grain + 0.10 * strata - 0.28 * cap_joints)
        + (1.0 - top_cap) * (0.36 * sed_layers + 0.32 * strata + 0.20 * grain + 0.12 * raw_chunks.cell_id - 0.20 * raw_seam - 0.14 * pit_mask)
        - 0.34 * cap_groove
        + 0.10 * sparkle,
        0.0,
        1.0,
    )
    albedo = color_ramp(tone, palette, smooth=True)
    albedo = apply_cavity_ao(albedo, height, strength=0.28, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.032, brush_amp=0.018, height_amp=0.024, seed=seed + 181)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.05)

    roughness = np.clip(0.80 + 0.12 * raw_seam + 0.12 * cap_groove - 0.48 * sparkle, 0.25, 0.96).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.8,
        periodic=True,
    )


def _gen_sandstone_smooth_side(size: int, name: str, palette: Sequence[Tuple[float, Tuple[int, int, int]]]) -> PBRMaterial:
    """Architectural Cut Sandstone (`sandstone_smooth` / `red_sandstone_smooth`) with crisp friezes & ashlar blocks (MER)."""
    seed = seed_for(name)
    u, v = uv_grids(size)
    strata, grain, pit_mask, sparkle = _sandstone_strata_fields(size, seed)

    # Top frieze band (v < 0.22), bottom frieze band (v > 0.80), smooth ashlar center course with clean joints!
    g_top = np.exp(-((v - 0.21) / 0.013) ** 2).astype(np.float32)
    g_bot = np.exp(-((v - 0.81) / 0.013) ** 2).astype(np.float32)
    in_center = smoothstep(0.21, 0.24, v) * smoothstep(0.81, 0.78, v)
    in_frieze = 1.0 - in_center

    # Clean architectural ashlar vertical seams (offset between frieze and center course)
    v_seam_center = np.exp(-((np.mod(u * 2.0, 1.0) - 0.5) / 0.018) ** 2) * in_center
    v_seam_frieze = np.exp(-((np.mod(u * 2.0 + 0.5, 1.0) - 0.5) / 0.018) ** 2) * in_frieze
    grooves = np.clip(g_top + g_bot + 0.85 * v_seam_center + 0.75 * v_seam_frieze, 0.0, 1.0)

    # Subtle stepped relief highlight along borders of frieze bands
    bevel_edge = np.exp(-((v - 0.235) / 0.016) ** 2) + np.exp(-((v - 0.785) / 0.016) ** 2)

    height = np.clip(
        0.64
        + 0.10 * strata
        + 0.12 * grain
        + 0.08 * in_center
        + 0.06 * bevel_edge
        - 0.42 * grooves
        - 0.06 * pit_mask,
        0.0,
        1.0,
    ).astype(np.float32)

    tone = np.clip(
        0.54
        + 0.16 * strata
        + 0.18 * grain
        + 0.08 * in_frieze
        + 0.10 * bevel_edge
        - 0.36 * grooves
        + 0.10 * sparkle,
        0.0,
        1.0,
    )
    albedo = color_ramp(tone, palette, smooth=True)
    albedo = apply_cavity_ao(albedo, height, strength=0.24, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.026, brush_amp=0.014, height_amp=0.018, seed=seed + 193)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.04)

    roughness = np.clip(0.72 + 0.18 * grooves + 0.06 * (1.0 - grain) - 0.45 * sparkle, 0.24, 0.94).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.6,
        periodic=True,
    )


def _gen_sandstone_carved_side(
    size: int,
    name: str,
    vanilla_fn: str,
    palette: Sequence[Tuple[float, Tuple[int, int, int]]],
) -> PBRMaterial:
    """
    Chiseled Sandstone (`sandstone_carved` Creeper glyph / `red_sandstone_carved` Wither glyph):
    Sculpted directly from Mojang's iconic hieroglyphic relief with razor-crisp chiseled sandstone normals!
    """
    seed = seed_for(name)
    strata, grain, pit_mask, sparkle = _sandstone_strata_fields(size, seed)
    relief, _, _ = vanilla_sculpt_guide(
        vanilla_fn, size, sharpness=0.18, blur_sigma=9.5, periodic_x=True, periodic_y=False,
    )

    # Sharpen carved hieroglyphic grooves via S-curve while preserving smooth chiseled bevels!
    carved = smoothstep(0.18, 0.84, relief)
    recessed = smoothstep(0.45, 0.15, relief)

    height = np.clip(
        0.16
        + 0.64 * carved
        + 0.12 * grain
        + 0.08 * strata
        - 0.08 * pit_mask,
        0.0,
        1.0,
    ).astype(np.float32)

    tone = np.clip(
        0.22
        + 0.56 * carved
        + 0.14 * grain
        + 0.10 * strata
        - 0.18 * recessed
        + 0.10 * sparkle,
        0.0,
        1.0,
    )
    albedo = color_ramp(tone, palette, smooth=True)
    albedo = apply_cavity_ao(albedo, height, strength=0.34, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.18)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.028, brush_amp=0.015, height_amp=0.018, seed=seed + 211)
    albedo = vibrant_harmonize(albedo, saturation=1.09, contrast=1.06)

    roughness = np.clip(0.74 + 0.16 * recessed + 0.06 * (1.0 - grain) - 0.45 * sparkle, 0.24, 0.95).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.2,
        periodic=True,
    )


def gen_sandstone_top(size: int) -> PBRMaterial:
    return _gen_sandstone_top(size, "sandstone_top", SANDSTONE_PALETTE)


def gen_sandstone_bottom(size: int) -> PBRMaterial:
    return _gen_sandstone_bottom(size, "sandstone_bottom", SANDSTONE_PALETTE)


def gen_sandstone_normal(size: int) -> PBRMaterial:
    return _gen_sandstone_normal_side(size, "sandstone_normal", SANDSTONE_PALETTE)


def gen_sandstone_smooth(size: int) -> PBRMaterial:
    return _gen_sandstone_smooth_side(size, "sandstone_smooth", SANDSTONE_PALETTE)


def gen_sandstone_carved(size: int) -> PBRMaterial:
    return _gen_sandstone_carved_side(size, "sandstone_carved", "sandstone_carved.png", SANDSTONE_PALETTE)


def gen_red_sandstone_top(size: int) -> PBRMaterial:
    return _gen_sandstone_top(size, "red_sandstone_top", RED_SANDSTONE_PALETTE)


def gen_red_sandstone_bottom(size: int) -> PBRMaterial:
    return _gen_sandstone_bottom(size, "red_sandstone_bottom", RED_SANDSTONE_PALETTE)


def gen_red_sandstone_normal(size: int) -> PBRMaterial:
    return _gen_sandstone_normal_side(size, "red_sandstone_normal", RED_SANDSTONE_PALETTE)


def gen_red_sandstone_smooth(size: int) -> PBRMaterial:
    return _gen_sandstone_smooth_side(size, "red_sandstone_smooth", RED_SANDSTONE_PALETTE)


def gen_red_sandstone_carved(size: int) -> PBRMaterial:
    return _gen_sandstone_carved_side(size, "red_sandstone_carved", "red_sandstone_carved.png", RED_SANDSTONE_PALETTE)


GENERATORS: Dict[str, Callable[[int], PBRMaterial]] = {
    "sand": gen_sand,
    "red_sand": gen_red_sand,
    "gravel": gen_gravel,
    "sandstone_top": gen_sandstone_top,
    "sandstone_bottom": gen_sandstone_bottom,
    "sandstone_normal": gen_sandstone_normal,
    "sandstone_smooth": gen_sandstone_smooth,
    "sandstone_carved": gen_sandstone_carved,
    "red_sandstone_top": gen_red_sandstone_top,
    "red_sandstone_bottom": gen_red_sandstone_bottom,
    "red_sandstone_normal": gen_red_sandstone_normal,
    "red_sandstone_smooth": gen_red_sandstone_smooth,
    "red_sandstone_carved": gen_red_sandstone_carved,
}
