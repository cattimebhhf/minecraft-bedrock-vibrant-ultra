"""
stone_cave.py - Procedural PBR synthesis for all 43 Stone, Cobblestone,
Smooth Stone, Granite/Diorite/Andesite, Bedrock, Calcite, Dripstone,
Deepslate, Reinforced Deepslate & Tuff textures.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple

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
    height_blend,
    height_to_normal,
    masonry_grid,
    ridged_fbm,
    smoothstep,
    value_fbm,
    vibrant_harmonize,
    voronoi,
)

from .common import (
    bevel_frame,
    get_deepslate_base,
    get_stone_base,
    get_tuff_base,
    mix_rgb,
    seed_for,
    uv_grids,
    vanilla_cutout_alpha,
    vanilla_sculpt_guide,
)


# ---------- Stone, Cobblestone & Smooth Stone ----------

def gen_stone(size: int) -> PBRMaterial:
    return get_stone_base(size)


def _synth_cobblestone_fields(size: int, seed: int, cells: Tuple[int, int] = (5, 6), angular: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build interlocking fieldstone cobbles with beveled domes and recessed mortar."""
    vor = voronoi(
        size, cells=cells, jitter=0.86, seed=seed + 11,
        metric="euclidean", warp_amp=0.032 if not angular else 0.022, warp_period=5,
    )
    sub_fract = ridged_fbm(size, period=12, octaves=4, persistence=0.55, seed=seed + 37)
    rock_tex = domain_warp_fbm(size, period=10, octaves=4, persistence=0.55, warp_period=5, warp_amp=0.05, seed=seed + 61)
    grain = fbm(size, period=38, octaves=4, seed=seed + 89)

    mortar_w = 0.065 if not angular else 0.055
    bevel_w = 0.24 if not angular else 0.14
    mortar = 1.0 - smoothstep(mortar_w * 0.55, mortar_w * 1.35, vor.edge)
    bevel = smoothstep(mortar_w * 0.8, mortar_w + bevel_w, vor.edge)
    dome = np.power(np.clip(bevel, 0.0, 1.0), 0.55 if not angular else 0.42)
    # Slight per-stone face tilt/elevation + mineral surface chiseling
    stone_elev = 0.72 + 0.28 * vor.cell_id
    height = np.clip(
        dome * stone_elev * (0.72 + 0.16 * rock_tex + 0.12 * grain - 0.12 * smoothstep(0.75, 0.95, sub_fract))
        + mortar * (0.08 + 0.10 * grain),
        0.0,
        1.0,
    ).astype(np.float32)

    tone = np.clip(
        0.38 * vor.cell_id + 0.28 * rock_tex + 0.20 * dome + 0.14 * grain - 0.32 * mortar - 0.12 * smoothstep(0.76, 0.94, sub_fract),
        0.0,
        1.0,
    ).astype(np.float32)
    return height, tone, mortar.astype(np.float32), vor.cell_id.astype(np.float32)


def gen_cobblestone(size: int) -> PBRMaterial:
    """Interlocking hand-laid beveled rounded fieldstones with recessed mortar crevices (MER)."""
    seed = seed_for("cobblestone")
    height, tone, mortar, cid = _synth_cobblestone_fields(size, seed, cells=(5, 6), angular=False)

    # Subtle cool/warm stone-to-stone variety around vanilla cobblestone mean [127, 127, 127]
    base_col = color_ramp(
        tone,
        [
            (0.00, (54, 55, 58)),
            (0.24, (92, 93, 96)),
            (0.54, (128, 129, 130)),
            (0.80, (156, 157, 156)),
            (1.00, (184, 184, 182)),
        ],
        smooth=True,
    )
    # Gentle warm/cool per-cobble tint shift so adjacent cobbles read as distinct stones
    shift = np.stack([
        1.0 + (cid - 0.5) * 0.08,
        1.0 + (cid - 0.5) * 0.03,
        1.0 - (cid - 0.5) * 0.07,
    ], axis=-1)
    albedo = np.clip(np.rint(base_col.astype(np.float32) * shift), 0, 255).astype(np.uint8)
    mortar_col = np.broadcast_to(np.array([46, 47, 50], dtype=np.uint8), (size, size, 3))
    albedo = mix_rgb(albedo, mortar_col, mortar * 0.78)

    albedo = apply_cavity_ao(albedo, height, strength=0.38, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.18)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.038, brush_amp=0.018, height_amp=0.026, seed=seed + 131)

    roughness = np.clip(0.76 + 0.18 * mortar + 0.08 * (1.0 - height), 0.62, 0.96).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.6,
        periodic=True,
    )


def gen_cobblestone_mossy(size: int) -> PBRMaterial:
    """Cobblestone overgrown with lush velvety emerald-olive moss creeping out of mortar crevices (MERS)."""
    seed = seed_for("cobblestone_mossy")
    cobble = gen_cobblestone(size)

    # Organic moss growth patches preferring recessed mortar crevices & climbing stone shoulders!
    moss_macro = domain_warp_fbm(size, period=5, octaves=4, persistence=0.56, warp_period=3, warp_amp=0.09, seed=seed + 17)
    moss_tufts = ridged_fbm(size, period=26, octaves=4, persistence=0.58, seed=seed + 43)
    moss_micro = fbm(size, period=52, octaves=3, seed=seed + 71)

    crevice_bias = smoothstep(0.55, 0.14, cobble.height)
    moss_weight = np.clip(0.55 * moss_macro + 0.58 * crevice_bias - 0.18, 0.0, 1.0)
    moss_h = np.clip(0.45 + 0.35 * moss_tufts + 0.20 * moss_micro, 0.0, 1.0).astype(np.float32)
    moss_mask = height_blend(cobble.height, moss_h, moss_weight, contrast=0.14)

    moss_tone = np.clip(0.42 * moss_macro + 0.36 * moss_tufts + 0.22 * moss_micro, 0.0, 1.0)
    moss_col = color_ramp(
        moss_tone,
        [
            (0.00, (38, 62, 24)),
            (0.32, (62, 96, 36)),
            (0.65, (88, 128, 48)),
            (0.88, (114, 154, 62)),
            (1.00, (138, 176, 78)),
        ],
        smooth=True,
    )
    moss_col = apply_cavity_ao(moss_col, moss_h, strength=0.22, warm_shadow_shift=True)

    albedo = mix_rgb(cobble.albedo, moss_col, moss_mask)
    albedo = vibrant_harmonize(albedo, saturation=1.10, contrast=1.04)

    height = np.clip(cobble.height * (1.0 - moss_mask) + (0.35 + 0.62 * moss_h) * moss_mask, 0.0, 1.0).astype(np.float32)
    roughness = np.clip(cobble.roughness * (1.0 - moss_mask) + (0.86 + 0.08 * (1.0 - moss_tufts)) * moss_mask, 0.60, 0.96).astype(np.float32)
    subsurface = np.clip((0.26 + 0.24 * moss_tufts) * moss_mask, 0.0, 0.52).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=4.4,
        periodic=True,
    )


def gen_stone_slab_top(size: int) -> PBRMaterial:
    """Smooth Stone (`stone_slab_top`): machine-honed architectural stone slab with clean beveled rim (MER)."""
    seed = seed_for("stone_slab_top")
    honed = domain_warp_fbm(size, period=6, octaves=4, persistence=0.48, warp_period=3, warp_amp=0.045, seed=seed)
    stipple = fbm(size, period=48, octaves=4, persistence=0.52, seed=seed + 29)
    b_dh, groove, bevel = bevel_frame(size, border_frac=0.056, bevel_frac=0.044, groove_depth=0.34)

    height = np.clip(0.62 + 0.12 * honed + 0.10 * stipple + b_dh, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.56 + 0.16 * honed + 0.14 * stipple + 0.14 * bevel - 0.36 * groove, 0.0, 1.0)
    # Bright architectural smooth stone (vanilla mean [158, 158, 158])
    albedo = color_ramp(
        tone,
        [
            (0.00, (94, 96, 100)),
            (0.28, (132, 134, 137)),
            (0.60, (160, 161, 163)),
            (0.86, (178, 179, 180)),
            (1.00, (198, 199, 200)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.020, brush_amp=0.012, height_amp=0.014, seed=seed + 53)

    roughness = np.clip(0.50 + 0.24 * groove + 0.10 * (1.0 - stipple), 0.42, 0.84).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.2,
        periodic=True,
    )


def gen_stone_slab_side(size: int) -> PBRMaterial:
    """Double Smooth Stone Slab side (`stone_slab_side`) with crisp central horizontal joint & staggered seams (MER)."""
    seed = seed_for("stone_slab_side")
    u, v = uv_grids(size)
    honed = domain_warp_fbm(size, period=(5, 8), octaves=4, persistence=0.48, warp_period=3, warp_amp=0.04, seed=seed)
    stipple = fbm(size, period=48, octaves=4, persistence=0.52, seed=seed + 31)

    # Top/bottom slab bands split cleanly at v=0.5, with subtle outer top/bottom bevels & staggered vertical joints
    mid_groove = np.exp(-((v - 0.5) / 0.018) ** 2).astype(np.float32)
    edge_groove = np.exp(-(np.minimum(v, 1.0 - v) / 0.018) ** 2).astype(np.float32)
    v_top_joint = np.exp(-((np.mod(u + 0.25, 1.0) - 0.5) / 0.012) ** 2) * (v < 0.5)
    v_bot_joint = np.exp(-((np.mod(u + 0.75, 1.0) - 0.5) / 0.012) ** 2) * (v >= 0.5)
    grooves = np.clip(mid_groove + 0.85 * edge_groove + 0.72 * (v_top_joint + v_bot_joint), 0.0, 1.0)

    bevel_lip = np.exp(-((np.abs(v - 0.5) - 0.032) / 0.014) ** 2) + np.exp(-((np.minimum(v, 1.0 - v) - 0.032) / 0.014) ** 2)
    bevel_lip = np.clip(bevel_lip, 0.0, 1.0).astype(np.float32)

    height = np.clip(0.66 + 0.10 * honed + 0.10 * stipple + 0.08 * bevel_lip - 0.44 * grooves, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.60 + 0.14 * honed + 0.14 * stipple + 0.14 * bevel_lip - 0.38 * grooves, 0.0, 1.0)
    albedo = color_ramp(
        tone,
        [
            (0.00, (104, 106, 110)),
            (0.30, (144, 145, 148)),
            (0.62, (168, 169, 171)),
            (0.86, (188, 189, 190)),
            (1.00, (212, 213, 214)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.018, brush_amp=0.012, height_amp=0.014, seed=seed + 67)

    roughness = np.clip(0.48 + 0.26 * grooves + 0.08 * (1.0 - stipple), 0.40, 0.84).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.4,
        periodic=True,
    )


# ---------- Igneous Trio: Granite, Diorite, Andesite (+ Polished Variants) ----------

def _gen_igneous(size: int, kind: str, polished: bool) -> PBRMaterial:
    """
    Crystalline igneous rock (granite, diorite, andesite) and high-gloss beveled
    polished architectural tiles (`*_smooth`).
    """
    name = f"stone_{kind}_smooth" if polished else f"stone_{kind}"
    seed = seed_for(name)

    if kind == "granite":
        # Interlocking rose-salmon feldspar + smoky quartz + dark biotite mica crystals!
        c1 = voronoi(size, cells=22, jitter=0.92, seed=seed + 11, warp_amp=0.018, warp_period=8)
        c2 = voronoi(size, cells=44, jitter=0.90, seed=seed + 31)
        macro = domain_warp_fbm(size, period=7, octaves=4, persistence=0.54, warp_period=4, warp_amp=0.06, seed=seed + 53)
        mica = smoothstep(0.80, 0.91, c2.cell_id) * smoothstep(0.05, 0.22, c2.edge)
        quartz = smoothstep(0.05, 0.16, c2.cell_id) * (1.0 - smoothstep(0.16, 0.25, c2.cell_id))
        tone = np.clip(0.45 * c1.cell_id + 0.30 * macro + 0.25 * c2.cell_id, 0.0, 1.0)
        albedo = color_ramp(
            tone,
            [
                (0.00, (108, 68, 56)),
                (0.30, (138, 92, 74)),
                (0.60, (160, 112, 92)),
                (0.84, (182, 134, 112)),
                (1.00, (204, 162, 142)),
            ],
            smooth=False,
        )
        # Sparkling dark biotite mica & milky quartz phenocrysts!
        albedo = mix_rgb(albedo, np.broadcast_to(np.array([62, 48, 44], dtype=np.uint8), (size, size, 3)), mica * 0.72)
        albedo = mix_rgb(albedo, np.broadcast_to(np.array([216, 198, 188], dtype=np.uint8), (size, size, 3)), quartz * 0.65)
        sparkle = np.clip(mica + quartz, 0.0, 1.0)
        raw_h = np.clip(0.42 * macro + 0.34 * (1.0 - c1.f1) + 0.24 * (1.0 - c2.f1), 0.0, 1.0)
    elif kind == "diorite":
        # High-contrast salt-and-pepper snowy plagioclase feldspar + charcoal hornblende speckles!
        c1 = voronoi(size, cells=16, jitter=0.92, seed=seed + 13, warp_amp=0.022, warp_period=6)
        c2 = voronoi(size, cells=34, jitter=0.90, seed=seed + 37, warp_amp=0.014, warp_period=10)
        macro = domain_warp_fbm(size, period=6, octaves=4, persistence=0.55, warp_period=4, warp_amp=0.07, seed=seed + 59)
        dark_horn = smoothstep(0.68, 0.80, 0.55 * c1.cell_id + 0.45 * c2.cell_id) * smoothstep(0.04, 0.20, c2.edge)
        tone = np.clip(0.46 * macro + 0.30 * c1.cell_id + 0.24 * c2.cell_id, 0.0, 1.0)
        albedo = color_ramp(
            tone,
            [
                (0.00, (124, 126, 132)),
                (0.28, (170, 172, 176)),
                (0.58, (206, 208, 210)),
                (0.84, (228, 230, 232)),
                (1.00, (244, 246, 248)),
            ],
            smooth=False,
        )
        # Bold dark charcoal-slate hornblende crystal inclusions
        horn_col = color_ramp(c2.cell_id, [(0.6, (72, 74, 80)), (1.0, (112, 114, 120))])
        albedo = mix_rgb(albedo, horn_col, dark_horn * 0.85)
        sparkle = np.clip(dark_horn + smoothstep(0.82, 0.96, c2.cell_id), 0.0, 1.0)
        raw_h = np.clip(0.40 * macro + 0.34 * (1.0 - c1.f1) + 0.26 * (1.0 - c2.f1), 0.0, 1.0)
    else:  # andesite
        # Fine-grained cool dove-gray volcanic igneous stone with crisp mineral phenocrysts
        c1 = voronoi(size, cells=20, jitter=0.90, seed=seed + 17, warp_amp=0.020, warp_period=6)
        c2 = voronoi(size, cells=42, jitter=0.90, seed=seed + 41)
        macro = domain_warp_fbm(size, period=8, octaves=5, persistence=0.54, warp_period=4, warp_amp=0.06, seed=seed + 67)
        flecks = smoothstep(0.80, 0.92, c2.cell_id)
        tone = np.clip(0.48 * macro + 0.28 * c1.cell_id + 0.24 * c2.cell_id + 0.10 * flecks, 0.0, 1.0)
        albedo = color_ramp(
            tone,
            [
                (0.00, (94, 96, 100)),
                (0.30, (120, 122, 126)),
                (0.60, (138, 140, 142)),
                (0.84, (156, 158, 160)),
                (1.00, (176, 178, 180)),
            ],
            smooth=True,
        )
        sparkle = flecks
        raw_h = np.clip(0.46 * macro + 0.30 * (1.0 - c1.f1) + 0.24 * (1.0 - c2.f1), 0.0, 1.0)

    if polished:
        # Glossy mirror-honed architectural stone tile with crisp beveled perimeter border!
        b_dh, groove, bevel = bevel_frame(size, border_frac=0.056, bevel_frac=0.048, groove_depth=0.40)
        height = np.clip(0.72 + 0.10 * raw_h + b_dh, 0.0, 1.0).astype(np.float32)
        # Subtle dark seam groove & bright honed bevel edge catchlight
        rgb_f = albedo.astype(np.float32)
        rgb_f *= (1.0 - 0.38 * groove + 0.12 * bevel)[..., None]
        albedo = np.clip(np.rint(rgb_f), 0, 255).astype(np.uint8)
        albedo = apply_cavity_ao(albedo, height, strength=0.18, warm_shadow_shift=(kind == "granite"))
        albedo = apply_edge_highlight(albedo, height, strength=0.14)
        albedo, height = add_micro_detail(albedo, height, speckle_amp=0.014, brush_amp=0.010, height_amp=0.008, seed=seed + 109)
        albedo = vibrant_harmonize(albedo, saturation=1.10, contrast=1.05)

        # Glossy mirror-honed surface (R=0.15-0.28) vs matte beveled groove (R=0.58)
        base_r = 0.17 if kind != "andesite" else 0.21
        roughness = np.clip(base_r + 0.08 * (1.0 - raw_h) - 0.05 * sparkle + 0.38 * groove, 0.12, 0.68).astype(np.float32)
        n_str = 3.2
    else:
        cracks = smoothstep(0.76, 0.94, ridged_fbm(size, period=12, octaves=4, seed=seed + 97))
        height = np.clip(0.78 * raw_h + 0.22 * (1.0 - cracks), 0.0, 1.0).astype(np.float32)
        albedo = apply_cavity_ao(albedo, height, strength=0.28, warm_shadow_shift=(kind == "granite"))
        albedo = apply_edge_highlight(albedo, height, strength=0.14)
        albedo, height = add_micro_detail(albedo, height, speckle_amp=0.036, brush_amp=0.018, height_amp=0.026, seed=seed + 109)
        albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.05)

        roughness = np.clip(0.76 + 0.14 * cracks + 0.08 * (1.0 - raw_h) - 0.38 * sparkle, 0.26, 0.94).astype(np.float32)
        n_str = 3.8

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=n_str,
        periodic=True,
    )


def gen_stone_granite(size: int) -> PBRMaterial:
    return _gen_igneous(size, "granite", polished=False)


def gen_stone_granite_smooth(size: int) -> PBRMaterial:
    return _gen_igneous(size, "granite", polished=True)


def gen_stone_diorite(size: int) -> PBRMaterial:
    return _gen_igneous(size, "diorite", polished=False)


def gen_stone_diorite_smooth(size: int) -> PBRMaterial:
    return _gen_igneous(size, "diorite", polished=True)


def gen_stone_andesite(size: int) -> PBRMaterial:
    return _gen_igneous(size, "andesite", polished=False)


def gen_stone_andesite_smooth(size: int) -> PBRMaterial:
    return _gen_igneous(size, "andesite", polished=True)


# ---------- Bedrock, Calcite & Dripstone Suite ----------

def gen_bedrock(size: int) -> PBRMaterial:
    """Forbidding ultra-dense fractured primordial volcanic basaltic strata (MER)."""
    seed = seed_for("bedrock")
    plates = voronoi(size, cells=7, jitter=0.90, seed=seed + 11, metric="euclidean", warp_amp=0.035, warp_period=5)
    shards = voronoi(size, cells=15, jitter=0.92, seed=seed + 37, metric="manhattan", warp_amp=0.022, warp_period=8)
    fissures = ridged_fbm(size, period=9, octaves=5, persistence=0.60, seed=seed + 61)
    swirl = domain_warp_fbm(size, period=8, octaves=5, persistence=0.58, warp_period=4, warp_amp=0.09, seed=seed + 89, warp_levels=2)

    abyss_cracks = smoothstep(0.62, 0.88, fissures)
    plate_chasm = 1.0 - smoothstep(0.02, 0.14, plates.edge)
    # Extreme stark contrast between jagged sheared basalt plates & deep obsidian chasms
    contrast_plate = smoothstep(0.22, 0.78, 0.55 * plates.cell_id + 0.45 * shards.cell_id)
    height = np.clip(
        0.44 * contrast_plate + 0.24 * swirl + 0.20 * (1.0 - shards.f1) - 0.36 * abyss_cracks - 0.28 * plate_chasm,
        0.0,
        1.0,
    ).astype(np.float32)

    tone = np.clip(
        0.48 * contrast_plate + 0.26 * swirl + 0.16 * (1.0 - shards.f1) - 0.42 * abyss_cracks - 0.34 * plate_chasm,
        0.0,
        1.0,
    )
    # High-contrast primordial charcoal/basalt/granite palette (vanilla mean [85, 85, 85], range 51..151)
    albedo = color_ramp(
        tone,
        [
            (0.00, (16, 17, 20)),
            (0.22, (38, 40, 44)),
            (0.48, (76, 78, 82)),
            (0.76, (124, 126, 130)),
            (1.00, (166, 168, 172)),
        ],
        smooth=False,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.40, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.20)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.042, brush_amp=0.022, height_amp=0.032, seed=seed + 113)

    # Slight dense volcanic metallic sheen on sheared obsidian plates
    metallic = np.clip(0.18 * smoothstep(0.45, 0.82, 1.0 - contrast_plate) * (1.0 - abyss_cracks), 0.0, 0.24).astype(np.float32)
    roughness = np.clip(0.46 + 0.42 * abyss_cracks + 0.22 * plate_chasm + 0.12 * (1.0 - contrast_plate), 0.34, 0.94).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=metallic,
        emissive=0.0,
        roughness=roughness,
        normal_strength=5.0,
        periodic=True,
    )


def gen_calcite(size: int) -> PBRMaterial:
    """Luminous milky-white crystalline rhombohedral calcite facets with mineral SSS (MERS)."""
    seed = seed_for("calcite")
    facets = voronoi(size, cells=9, jitter=0.86, seed=seed + 11, metric="manhattan", warp_amp=0.025, warp_period=5)
    sub_f = voronoi(size, cells=18, jitter=0.88, seed=seed + 37, metric="euclidean", warp_amp=0.018, warp_period=8)
    veins = domain_warp_fbm(size, period=7, octaves=5, persistence=0.52, warp_period=4, warp_amp=0.08, seed=seed + 61, mode="ridged")
    crystal_seam = 1.0 - smoothstep(0.015, 0.085, facets.edge)
    cloud = fbm(size, period=10, octaves=4, seed=seed + 83)

    # Stepped translucent calcite cleavage planes
    cleavage = 0.55 * (1.0 - facets.f1 * 0.7) + 0.25 * facets.cell_id + 0.20 * (1.0 - sub_f.f1 * 0.7)
    height = np.clip(0.62 * cleavage + 0.22 * cloud - 0.16 * crystal_seam + 0.10 * veins, 0.0, 1.0).astype(np.float32)

    tone = np.clip(0.42 * cleavage + 0.30 * cloud + 0.22 * facets.cell_id - 0.18 * crystal_seam + 0.10 * smoothstep(0.7, 0.95, veins), 0.0, 1.0)
    # Creamy alabaster-white crystalline calcite (vanilla mean [223, 224, 220])
    albedo = color_ramp(
        tone,
        [
            (0.00, (176, 178, 174)),
            (0.28, (206, 208, 204)),
            (0.60, (226, 228, 224)),
            (0.86, (240, 243, 240)),
            (1.00, (252, 254, 252)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.14, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.12)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.018, brush_amp=0.012, height_amp=0.016, seed=seed + 109)

    # Glossy crystal cleavage planes (R=0.22-0.42) + glowing milky alabaster subsurface scattering!
    roughness = np.clip(0.24 + 0.18 * (1.0 - facets.cell_id) + 0.24 * crystal_seam, 0.18, 0.64).astype(np.float32)
    subsurface = np.clip(0.36 + 0.18 * cloud + 0.10 * (1.0 - crystal_seam), 0.24, 0.60).astype(np.float32)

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


def _synth_dripstone_surface(size: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertically fluted damp cave travertine / flowstone speleothem."""
    flutes = anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=22, warp_amp=0.045, octaves=5, seed=seed + 11)
    drip_ridges = domain_warp_fbm(
        size, period=(16, 4), octaves=4, persistence=0.56,
        warp_period=(6, 3), warp_amp=0.055, seed=seed + 37, mode="ridged",
    )
    strata = fbm(size, period=(6, 18), octaves=4, persistence=0.52, seed=seed + 61)
    wet_streaks = smoothstep(0.62, 0.86, flutes * 0.6 + drip_ridges * 0.4)

    height = np.clip(0.42 * flutes + 0.34 * drip_ridges + 0.24 * strata, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.44 * flutes + 0.32 * drip_ridges + 0.24 * strata, 0.0, 1.0)
    # Warm cave speleothem terracotta-taupe (vanilla mean [134, 107, 92])
    albedo = color_ramp(
        tone,
        [
            (0.00, (88, 66, 60)),
            (0.30, (116, 89, 78)),
            (0.60, (138, 110, 94)),
            (0.86, (160, 134, 112)),
            (1.00, (182, 158, 130)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.28, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.032, brush_amp=0.024, brush_direction="vertical", height_amp=0.024, seed=seed + 89)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.04)

    # Damp cave mineral film with glossy vertical water rivulets!
    roughness = np.clip(0.66 - 0.34 * wet_streaks + 0.12 * (1.0 - flutes), 0.26, 0.82).astype(np.float32)
    return albedo, height, roughness


def gen_dripstone_block(size: int) -> PBRMaterial:
    albedo, height, roughness = _synth_dripstone_surface(size, seed_for("dripstone_block"))
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.0,
        periodic=True,
    )


def _gen_pointed_dripstone(size: int, name: str) -> PBRMaterial:
    """Cutout stalactite / stalagmite with exact vanilla silhouette & 3D cylindrical fluted relief (MER)."""
    seed = seed_for(name)
    alpha_u8, edge_dist = vanilla_cutout_alpha(f"{name}.png", size)
    albedo_base, surf_h, rgh_base = _synth_dripstone_surface(size, seed)

    # Sculpt genuine 3D cylindrical taper profile from interior distance to silhouette border!
    cyl_dome = np.sqrt(np.clip(edge_dist * 1.35, 0.0, 1.0)).astype(np.float32)
    height = np.clip(0.58 * cyl_dome + 0.42 * surf_h, 0.0, 1.0).astype(np.float32)

    # Subtle darkening near silhouette edges for rich cylindrical volume
    shade = (0.76 + 0.28 * cyl_dome)[..., None]
    rgb = np.clip(np.rint(albedo_base.astype(np.float32) * shade), 0, 255).astype(np.uint8)

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha_u8
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)

    normal = height_to_normal(height, strength=4.2, periodic=False)
    normal[alpha_u8 == 0] = np.array([128, 128, 255], dtype=np.uint8)

    return PBRMaterial(
        albedo=rgba,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=rgh_base,
        normal=normal,
        normal_strength=4.2,
        periodic=False,
    )


# ---------- Deepslate Suite (9 textures in `deepslate/` + 3 Reinforced Deepslate) ----------

DEEPSLATE_PALETTE: Sequence[Tuple[float, Tuple[int, int, int]]] = [
    (0.00, (28, 30, 36)),
    (0.28, (48, 50, 58)),
    (0.58, (70, 72, 80)),
    (0.84, (94, 96, 104)),
    (1.00, (120, 122, 130)),
]


def gen_deepslate(size: int) -> PBRMaterial:
    return get_deepslate_base(size, horizontal=True)


def gen_deepslate_top(size: int) -> PBRMaterial:
    return get_deepslate_base(size, horizontal=False)


def gen_cobbled_deepslate(size: int) -> PBRMaterial:
    """Rugged fractured jagged dark slate cobbles with deep ink-black crevices (MER)."""
    seed = seed_for("deepslate/cobbled_deepslate")
    height, tone, mortar, cid = _synth_cobblestone_fields(size, seed, cells=(5, 6), angular=True)

    albedo = color_ramp(tone, DEEPSLATE_PALETTE, smooth=True)
    # Deep abyssal dark slate crevices
    mortar_col = np.broadcast_to(np.array([22, 24, 30], dtype=np.uint8), (size, size, 3))
    albedo = mix_rgb(albedo, mortar_col, mortar * 0.85)
    albedo = apply_cavity_ao(albedo, height, strength=0.38, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.18)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.036, brush_amp=0.022, height_amp=0.028, seed=seed + 131)

    roughness = np.clip(0.62 + 0.24 * mortar + 0.10 * (1.0 - height), 0.50, 0.94).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.8,
        periodic=True,
    )


def gen_polished_deepslate(size: int) -> PBRMaterial:
    """Sleek mirror-honed architectural dark slate tile with crisp precision beveled frame (MER)."""
    seed = seed_for("deepslate/polished_deepslate")
    base = get_deepslate_base(size, horizontal=True)
    b_dh, groove, bevel = bevel_frame(size, border_frac=0.056, bevel_frac=0.048, groove_depth=0.42)

    height = np.clip(0.72 + 0.10 * base.height + b_dh, 0.0, 1.0).astype(np.float32)
    rgb_f = base.albedo.astype(np.float32) * 0.94
    rgb_f *= (1.0 - 0.44 * groove + 0.18 * bevel)[..., None]
    albedo = np.clip(np.rint(rgb_f), 0, 255).astype(np.uint8)
    albedo = apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.16)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.015, brush_amp=0.012, height_amp=0.008, seed=seed + 71)

    roughness = np.clip(0.24 + 0.10 * (1.0 - base.height) + 0.42 * groove, 0.18, 0.78).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.6,
        periodic=True,
    )


def _add_jagged_cracks(
    albedo: np.ndarray,
    height: np.ndarray,
    roughness: np.ndarray,
    seed: int,
    crack_color: Tuple[int, int, int] = (14, 15, 20),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carve dramatic jagged lightning-bolt tectonic cracks into a masonry block."""
    size = height.shape[0]
    cr1 = domain_warp_fbm(size, period=5, octaves=4, persistence=0.60, warp_period=3, warp_amp=0.11, seed=seed + 17, mode="ridged")
    cr2 = domain_warp_fbm(size, period=9, octaves=3, persistence=0.58, warp_period=4, warp_amp=0.08, seed=seed + 43, mode="ridged")
    patch = fbm(size, period=4, octaves=3, seed=seed + 71)
    # Sharp hairline fracture trenches concentrated in organic cracked zones
    c_main = smoothstep(0.84, 0.94, cr1) * smoothstep(0.32, 0.62, patch)
    c_branch = smoothstep(0.88, 0.96, cr2) * smoothstep(0.45, 0.72, patch)
    crack_mask = np.clip(np.maximum(c_main, c_branch * 0.85), 0.0, 1.0).astype(np.float32)

    # Chipped fracture edge halo directly adjacent to crack
    crack_halo = smoothstep(0.76, 0.85, cr1) * smoothstep(0.35, 0.65, patch) * (1.0 - crack_mask)

    new_h = np.clip(height - 0.58 * crack_mask - 0.10 * crack_halo, 0.0, 1.0).astype(np.float32)
    c_col = np.broadcast_to(np.array(crack_color, dtype=np.uint8), albedo.shape)
    new_alb = mix_rgb(albedo, c_col, crack_mask * 0.90)
    # Subtle lighter chipped mineral lip along crack edge
    new_alb_f = new_alb.astype(np.float32) * (1.0 + 0.14 * crack_halo)[..., None]
    new_alb = np.clip(np.rint(new_alb_f), 0, 255).astype(np.uint8)
    new_rgh = np.clip(roughness + 0.30 * crack_mask, 0.0, 0.98).astype(np.float32)
    return new_alb, new_h, new_rgh


def _gen_deepslate_masonry(size: int, name: str, rows: int, cols: int, dark_scale: float, cracked: bool) -> PBRMaterial:
    """Deepslate Bricks (4x2) & Deepslate Tiles (4x4) with optional dramatic jagged cracks (MER)."""
    seed = seed_for(name)
    grid = masonry_grid(
        size, rows=rows, cols=cols, stagger=0.5,
        mortar_width=0.056 if rows == 4 and cols == 2 else 0.072,
        bevel_width=0.09, jitter=0.015, warp_amp=0.004, warp_period=8, seed=seed + 7,
    )
    slate = domain_warp_fbm(size, period=(5, 16), octaves=4, persistence=0.55, warp_period=4, warp_amp=0.04, seed=seed + 23)
    grain = fbm(size, period=40, octaves=4, seed=seed + 53)

    brick_var = (grid.brick_id - 0.5) * 0.28
    tone = np.clip(0.42 * slate + 0.22 * grain + 0.32 * grid.height + brick_var + 0.10 * grid.bevel_mask, 0.0, 1.0)
    brick_col = color_ramp(tone, DEEPSLATE_PALETTE, smooth=True)
    if dark_scale != 1.0:
        brick_col = np.clip(np.rint(brick_col.astype(np.float32) * dark_scale), 0, 255).astype(np.uint8)
    mortar_col = np.broadcast_to(np.array([22, 24, 29], dtype=np.uint8), (size, size, 3))
    albedo = mix_rgb(brick_col, mortar_col, grid.mortar_mask)

    height = np.clip(
        grid.height * (0.72 + 0.16 * slate + 0.12 * grain) + grid.mortar_mask * 0.10,
        0.0,
        1.0,
    ).astype(np.float32)
    roughness = np.clip(0.52 + 0.34 * grid.mortar_mask + 0.12 * (1.0 - slate), 0.40, 0.94).astype(np.float32)

    if cracked:
        albedo, height, roughness = _add_jagged_cracks(albedo, height, roughness, seed + 173)

    albedo = apply_cavity_ao(albedo, height, strength=0.32, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.18)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.030, brush_amp=0.022, height_amp=0.020, seed=seed + 97)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.4,
        periodic=True,
    )


def gen_deepslate_bricks(size: int) -> PBRMaterial:
    return _gen_deepslate_masonry(size, "deepslate/deepslate_bricks", rows=4, cols=2, dark_scale=0.96, cracked=False)


def gen_cracked_deepslate_bricks(size: int) -> PBRMaterial:
    return _gen_deepslate_masonry(size, "deepslate/cracked_deepslate_bricks", rows=4, cols=2, dark_scale=0.92, cracked=True)


def gen_deepslate_tiles(size: int) -> PBRMaterial:
    return _gen_deepslate_masonry(size, "deepslate/deepslate_tiles", rows=4, cols=4, dark_scale=0.78, cracked=False)


def gen_cracked_deepslate_tiles(size: int) -> PBRMaterial:
    return _gen_deepslate_masonry(size, "deepslate/cracked_deepslate_tiles", rows=4, cols=4, dark_scale=0.75, cracked=True)


def gen_chiseled_deepslate(size: int) -> PBRMaterial:
    """Ancient-City concentric carved labyrinth deepslate guided by vanilla relief (MER)."""
    seed = seed_for("deepslate/chiseled_deepslate")
    relief, _, _ = vanilla_sculpt_guide(
        "deepslate/chiseled_deepslate.png", size, sharpness=0.18, blur_sigma=9.0, periodic_x=True, periodic_y=True,
    )
    slate = domain_warp_fbm(size, period=9, octaves=4, persistence=0.54, warp_period=4, warp_amp=0.04, seed=seed + 19)
    grain = fbm(size, period=40, octaves=4, seed=seed + 47)

    carved = smoothstep(0.16, 0.84, relief)
    groove = smoothstep(0.42, 0.14, relief)
    height = np.clip(0.12 + 0.70 * carved + 0.10 * slate + 0.08 * grain, 0.0, 1.0).astype(np.float32)

    tone = np.clip(0.12 + 0.62 * carved + 0.14 * slate + 0.10 * grain - 0.18 * groove, 0.0, 1.0)
    albedo = color_ramp(
        tone,
        [
            (0.00, (20, 22, 26)),
            (0.32, (40, 42, 48)),
            (0.64, (62, 64, 72)),
            (0.88, (86, 88, 96)),
            (1.00, (112, 114, 122)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.36, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.20)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.028, brush_amp=0.018, height_amp=0.018, seed=seed + 83)

    roughness = np.clip(0.46 + 0.36 * groove + 0.10 * (1.0 - grain), 0.36, 0.92).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.6,
        periodic=True,
    )


def _gen_reinforced_deepslate(size: int, face: str) -> PBRMaterial:
    """
    Ancient City Portal Frame Reinforced Deepslate (`top`, `side`, `bottom`):
    Fossilized pale bone-ivory corner braces & border framing locked around dark
    forged metallic-slate reinforced core plates!
    """
    name = f"reinforced_deepslate_{face}"
    seed = seed_for(name)
    relief, guide_rgb, _ = vanilla_sculpt_guide(
        f"{name}.png", size, sharpness=0.18, blur_sigma=8.5, periodic_x=True, periodic_y=(face != "side"),
    )

    # Identify pale fossilized-bone framing vs dark reinforced slate-iron interior from vanilla guide!
    g_f = guide_rgb.astype(np.float32)
    luma_g = (0.299 * g_f[..., 0] + 0.587 * g_f[..., 1] + 0.114 * g_f[..., 2]) / 255.0
    # Bone regions are bright ivory/sage-tinted (luma > 0.44); dark slate-iron core is dark!
    bone_mask = smoothstep(0.38, 0.56, luma_g)
    teal_rim = smoothstep(0.28, 0.44, luma_g) * (1.0 - bone_mask)

    bone_grain = anisotropic_grain(size, direction="vertical" if face == "side" else "horizontal", freq_along=8, freq_across=36, warp_amp=0.04, octaves=4, seed=seed + 19)
    slate_tex = domain_warp_fbm(size, period=9, octaves=5, persistence=0.56, warp_period=4, warp_amp=0.05, seed=seed + 47)
    cracks = smoothstep(0.76, 0.94, ridged_fbm(size, period=12, octaves=4, seed=seed + 71))

    # Forged bone-ivory braces (vanilla p90 [187, 195, 155]) + verdigris teal rim + dark forged iron-slate core!
    bone_col = color_ramp(
        np.clip(0.45 * relief + 0.35 * bone_grain + 0.20 * slate_tex, 0.0, 1.0),
        [
            (0.00, (108, 126, 108)),
            (0.35, (148, 162, 134)),
            (0.72, (186, 194, 156)),
            (1.00, (214, 218, 182)),
        ],
        smooth=True,
    )
    teal_col = color_ramp(
        slate_tex,
        [(0.0, (48, 72, 68)), (0.5, (76, 104, 96)), (1.0, (106, 134, 122))],
        smooth=True,
    )
    core_col = color_ramp(
        np.clip(0.50 * slate_tex + 0.35 * relief + 0.15 * (1.0 - cracks), 0.0, 1.0),
        [
            (0.00, (22, 24, 28)),
            (0.40, (42, 46, 52)),
            (0.75, (64, 68, 76)),
            (1.00, (88, 92, 100)),
        ],
        smooth=True,
    )

    albedo = mix_rgb(core_col, teal_col, teal_rim * 0.85)
    albedo = mix_rgb(albedo, bone_col, bone_mask)

    height = np.clip(
        0.16 + 0.56 * smoothstep(0.15, 0.85, relief) + 0.14 * bone_mask + 0.12 * slate_tex - 0.12 * cracks,
        0.0,
        1.0,
    ).astype(np.float32)

    albedo = apply_cavity_ao(albedo, height, strength=0.34, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.18)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.028, brush_amp=0.018, height_amp=0.020, seed=seed + 101)

    # Dark reinforced forged-slate ribs have metallic glint; pale bone braces are dielectric satin!
    metallic = np.clip(0.36 * (1.0 - bone_mask) * smoothstep(0.22, 0.55, relief), 0.0, 0.42).astype(np.float32)
    roughness = np.clip(0.38 * (1.0 - bone_mask) + 0.64 * bone_mask + 0.18 * cracks + 0.10 * (1.0 - relief), 0.28, 0.90).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=metallic,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.4,
        periodic=True,
    )


def gen_reinforced_deepslate_top(size: int) -> PBRMaterial:
    return _gen_reinforced_deepslate(size, "top")


def gen_reinforced_deepslate_side(size: int) -> PBRMaterial:
    return _gen_reinforced_deepslate(size, "side")


def gen_reinforced_deepslate_bottom(size: int) -> PBRMaterial:
    return _gen_reinforced_deepslate(size, "bottom")


# ---------- Tuff Suite (7 textures) ----------

TUFF_PALETTE: Sequence[Tuple[float, Tuple[int, int, int]]] = [
    (0.00, (58, 63, 56)),
    (0.28, (82, 88, 79)),
    (0.58, (104, 109, 99)),
    (0.84, (126, 130, 120)),
    (1.00, (148, 150, 140)),
]


def gen_tuff(size: int) -> PBRMaterial:
    return get_tuff_base(size)


def gen_polished_tuff(size: int) -> PBRMaterial:
    """Honed sage-gray volcanic tuff architectural tile with beveled border (MER)."""
    seed = seed_for("polished_tuff")
    base = get_tuff_base(size)
    b_dh, groove, bevel = bevel_frame(size, border_frac=0.056, bevel_frac=0.048, groove_depth=0.38)

    height = np.clip(0.70 + 0.12 * base.height + b_dh, 0.0, 1.0).astype(np.float32)
    rgb_f = base.albedo.astype(np.float32) * np.array([0.92, 0.96, 0.96], dtype=np.float32)
    rgb_f *= (1.0 - 0.36 * groove + 0.14 * bevel)[..., None]
    albedo = np.clip(np.rint(rgb_f), 0, 255).astype(np.uint8)
    albedo = apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.018, brush_amp=0.012, height_amp=0.010, seed=seed + 71)

    roughness = np.clip(0.30 + 0.10 * (1.0 - base.height) + 0.36 * groove, 0.24, 0.80).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=3.4,
        periodic=True,
    )


def gen_tuff_bricks(size: int) -> PBRMaterial:
    """Dressed volcanic tuff masonry bricks (4x2 running bond) with deep joints (MER)."""
    seed = seed_for("tuff_bricks")
    grid = masonry_grid(
        size, rows=4, cols=2, stagger=0.5,
        mortar_width=0.056, bevel_width=0.095,
        jitter=0.012, warp_amp=0.004, warp_period=8, seed=seed + 7,
    )
    ash = domain_warp_fbm(size, period=8, octaves=4, persistence=0.55, warp_period=4, warp_amp=0.05, seed=seed + 29)
    grain = fbm(size, period=40, octaves=4, seed=seed + 53)

    brick_var = (grid.brick_id - 0.5) * 0.24
    tone = np.clip(0.42 * ash + 0.22 * grain + 0.32 * grid.height + brick_var + 0.10 * grid.bevel_mask, 0.0, 1.0)
    brick_col = color_ramp(tone, TUFF_PALETTE, smooth=True)
    mortar_col = np.broadcast_to(np.array([46, 50, 44], dtype=np.uint8), (size, size, 3))
    albedo = mix_rgb(brick_col, mortar_col, grid.mortar_mask)

    height = np.clip(grid.height * (0.72 + 0.16 * ash + 0.12 * grain) + grid.mortar_mask * 0.10, 0.0, 1.0).astype(np.float32)
    albedo = apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.16)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.032, brush_amp=0.016, height_amp=0.022, seed=seed + 89)

    roughness = np.clip(0.68 + 0.22 * grid.mortar_mask + 0.10 * (1.0 - ash), 0.56, 0.94).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.2,
        periodic=True,
    )


def _gen_chiseled_tuff(size: int, name: str) -> PBRMaterial:
    """Trial-Chambers carved geometric tuff & chiseled tuff bricks guided by vanilla relief (MER)."""
    seed = seed_for(name)
    relief, _, _ = vanilla_sculpt_guide(
        f"{name}.png", size, sharpness=0.18, blur_sigma=9.0, periodic_x=True, periodic_y=name.endswith("_top"),
    )
    ash = domain_warp_fbm(size, period=9, octaves=4, persistence=0.54, warp_period=4, warp_amp=0.045, seed=seed + 19)
    grain = fbm(size, period=42, octaves=4, seed=seed + 47)

    carved = smoothstep(0.16, 0.84, relief)
    groove = smoothstep(0.42, 0.14, relief)
    height = np.clip(0.14 + 0.68 * carved + 0.10 * ash + 0.08 * grain, 0.0, 1.0).astype(np.float32)

    tone = np.clip(0.16 + 0.62 * carved + 0.14 * ash + 0.10 * grain - 0.18 * groove, 0.0, 1.0)
    albedo = color_ramp(tone, TUFF_PALETTE, smooth=True)
    albedo = apply_cavity_ao(albedo, height, strength=0.32, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.18)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.028, brush_amp=0.016, height_amp=0.018, seed=seed + 83)

    roughness = np.clip(0.60 + 0.28 * groove + 0.10 * (1.0 - grain), 0.48, 0.94).astype(np.float32)
    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.4,
        periodic=True,
    )


GENERATORS: Dict[str, Callable[[int], PBRMaterial]] = {
    "stone": gen_stone,
    "cobblestone": gen_cobblestone,
    "cobblestone_mossy": gen_cobblestone_mossy,
    "stone_slab_top": gen_stone_slab_top,
    "stone_slab_side": gen_stone_slab_side,
    "stone_granite": gen_stone_granite,
    "stone_granite_smooth": gen_stone_granite_smooth,
    "stone_diorite": gen_stone_diorite,
    "stone_diorite_smooth": gen_stone_diorite_smooth,
    "stone_andesite": gen_stone_andesite,
    "stone_andesite_smooth": gen_stone_andesite_smooth,
    "bedrock": gen_bedrock,
    "calcite": gen_calcite,
    "dripstone_block": gen_dripstone_block,
    "pointed_dripstone_up_tip": lambda s: _gen_pointed_dripstone(s, "pointed_dripstone_up_tip"),
    "pointed_dripstone_up_frustum": lambda s: _gen_pointed_dripstone(s, "pointed_dripstone_up_frustum"),
    "pointed_dripstone_up_middle": lambda s: _gen_pointed_dripstone(s, "pointed_dripstone_up_middle"),
    "pointed_dripstone_up_base": lambda s: _gen_pointed_dripstone(s, "pointed_dripstone_up_base"),
    "pointed_dripstone_up_merge": lambda s: _gen_pointed_dripstone(s, "pointed_dripstone_up_merge"),
    "pointed_dripstone_down_tip": lambda s: _gen_pointed_dripstone(s, "pointed_dripstone_down_tip"),
    "pointed_dripstone_down_frustum": lambda s: _gen_pointed_dripstone(s, "pointed_dripstone_down_frustum"),
    "pointed_dripstone_down_middle": lambda s: _gen_pointed_dripstone(s, "pointed_dripstone_down_middle"),
    "pointed_dripstone_down_base": lambda s: _gen_pointed_dripstone(s, "pointed_dripstone_down_base"),
    "pointed_dripstone_down_merge": lambda s: _gen_pointed_dripstone(s, "pointed_dripstone_down_merge"),
    "deepslate/deepslate": gen_deepslate,
    "deepslate/deepslate_top": gen_deepslate_top,
    "deepslate/cobbled_deepslate": gen_cobbled_deepslate,
    "deepslate/polished_deepslate": gen_polished_deepslate,
    "deepslate/deepslate_bricks": gen_deepslate_bricks,
    "deepslate/cracked_deepslate_bricks": gen_cracked_deepslate_bricks,
    "deepslate/deepslate_tiles": gen_deepslate_tiles,
    "deepslate/cracked_deepslate_tiles": gen_cracked_deepslate_tiles,
    "deepslate/chiseled_deepslate": gen_chiseled_deepslate,
    "reinforced_deepslate_top": gen_reinforced_deepslate_top,
    "reinforced_deepslate_side": gen_reinforced_deepslate_side,
    "reinforced_deepslate_bottom": gen_reinforced_deepslate_bottom,
    "tuff": gen_tuff,
    "polished_tuff": gen_polished_tuff,
    "tuff_bricks": gen_tuff_bricks,
    "chiseled_tuff": lambda s: _gen_chiseled_tuff(s, "chiseled_tuff"),
    "chiseled_tuff_top": lambda s: _gen_chiseled_tuff(s, "chiseled_tuff_top"),
    "chiseled_tuff_bricks": lambda s: _gen_chiseled_tuff(s, "chiseled_tuff_bricks"),
    "chiseled_tuff_bricks_top": lambda s: _gen_chiseled_tuff(s, "chiseled_tuff_bricks_top"),
}
