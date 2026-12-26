"""
masonry_colors.py - Bespoke illustrated-HD PBR generators for:
  - Masonry (5): brick, stonebrick, stonebrick_mossy, stonebrick_cracked, stonebrick_carved
  - Quartz (8): side, top, bottom, chiseled, chiseled_top, lines, lines_top, bricks
  - Terracotta (17): hardened_clay + 16 dyed terracotta
  - Concrete (16): 16 poured architectural concrete
  - Concrete Powder (16): 16 granular mineral pigment powders
  - Wool (16, MERS): 16 woven textile wool fabrics with yarn twist & subsurface
  - Glass (18): clear cutout glass, tinted glass, 16 translucent stained glass
Total: 96 textures.
"""

from __future__ import annotations

from typing import Dict, Tuple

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
    masonry_grid,
    ridged_fbm,
    smoothstep,
    value_fbm,
    vibrant_harmonize,
    voronoi,
    weave_pattern,
)

from .common import (
    CONCRETE_BASE_RGB,
    CONCRETE_POWDER_BASE_RGB,
    DYE_NAMES,
    GLASS_BASE_RGB,
    TERRACOTTA_BASE_RGB,
    WOOL_BASE_RGB,
    blend_rgb,
    frame_bevel,
    lerp,
    lerp_rgb,
    scale_palette,
    sdf_rounded_box,
    sdf_segment,
    seed_for,
    tint_rgb,
    uv_grid,
)


# ---------- 1. Masonry (5) ----------

def gen_brick(size: int) -> PBRMaterial:
    seed = seed_for("brick")
    mg = masonry_grid(
        size, rows=4, cols=2, stagger=0.5,
        mortar_width=0.075, bevel_width=0.10,
        jitter=0.0, warp_amp=0.008, warp_period=6, seed=seed,
    )
    clay_grain = domain_warp_fbm(size, period=12, octaves=5, warp_period=6, warp_amp=0.06, seed=seed + 13)
    kiln_blush = fbm(size, period=6, octaves=4, seed=seed + 29)
    pores = voronoi(size, cells=28, jitter=0.9, seed=seed + 47)
    mortar_sand = value_fbm(size, period=36, octaves=4, seed=seed + 61)

    # Slight per-brick firing tone & subtle worn edge chipping
    chip = smoothstep(0.18, 0.04, pores.f1) * mg.bevel_mask * 0.22
    brick_h = np.clip(
        mg.height * 0.78 + clay_grain * 0.14 + (kiln_blush - 0.5) * 0.08 - chip,
        0.0, 1.0,
    )
    mortar_h = np.clip(0.14 + mortar_sand * 0.14, 0.0, 1.0)
    height = lerp(brick_h, mortar_h, mg.mortar_mask)

    # Kiln-fired terracotta palette with rich per-brick color diversity
    brick_tone = np.clip(0.18 + mg.brick_id * 0.56 + (clay_grain - 0.5) * 0.24 + (kiln_blush - 0.5) * 0.18, 0.0, 1.0)
    brick_alb = color_ramp(
        brick_tone,
        [
            (0.00, (112, 46, 34)),
            (0.25, (144, 62, 44)),
            (0.52, (168, 78, 54)),
            (0.78, (186, 94, 64)),
            (1.00, (206, 118, 82)),
        ],
        smooth=True,
    )
    # Subtle kiln soot darkening on occasional bricks
    soot = smoothstep(0.68, 0.94, fbm(size, period=5, octaves=3, seed=seed + 83)) * (1.0 - mg.mortar_mask) * 0.26
    brick_alb = blend_rgb(brick_alb, np.full_like(brick_alb, (68, 34, 28)), soot)

    mortar_alb = color_ramp(
        mortar_sand,
        [
            (0.0, (154, 146, 134)),
            (0.5, (186, 179, 166)),
            (1.0, (212, 206, 194)),
        ],
        smooth=True,
    )
    alb = blend_rgb(brick_alb, mortar_alb, mg.mortar_mask)
    alb = apply_cavity_ao(alb, height, strength=0.26, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.035, brush_amp=0.018, height_amp=0.025, seed=seed + 109)
    alb = vibrant_harmonize(alb, saturation=1.10, contrast=1.04, warmth=0.04)

    rough = lerp(
        np.clip(0.72 + (1.0 - clay_grain) * 0.14 + chip * 0.2, 0.60, 0.90),
        np.clip(0.88 + (1.0 - mortar_sand) * 0.08, 0.84, 0.97),
        mg.mortar_mask,
    )
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=3.6, periodic=True)


def _stonebrick_core(size: int, seed: int, carved: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared sculpted limestone ashlar stone bricks. Returns (alb, height, rough, mortar_mask)."""
    if carved:
        u, v = uv_grid(size)
        # Concentric carved stone relief (classic Minecraft chiseled stone bricks)
        d_outer = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        # Stepped channels at r=0.44, 0.30, 0.16
        g1 = 1.0 - smoothstep(0.010, 0.032, np.abs(d_outer - 0.44))
        g2 = 1.0 - smoothstep(0.012, 0.034, np.abs(d_outer - 0.29))
        g3 = 1.0 - smoothstep(0.012, 0.032, np.abs(d_outer - 0.145))
        # Subtle corner notches joining rings
        diag = 1.0 - smoothstep(0.008, 0.024, np.abs(np.abs(u - 0.5) - np.abs(v - 0.5)))
        notch = diag * smoothstep(0.28, 0.32, d_outer) * (1.0 - smoothstep(0.42, 0.45, d_outer))
        # Outer seam
        outer_seam = 1.0 - smoothstep(0.0, 0.022, 0.5 - d_outer)
        grooves = np.clip(np.maximum.reduce([g1, g2, g3, notch * 0.85, outer_seam * 0.8]), 0.0, 1.0)
        # Stepped relief terraces
        terrace = 0.72 + 0.10 * smoothstep(0.29, 0.25, d_outer) + 0.10 * smoothstep(0.145, 0.11, d_outer)
        base_h = np.clip(terrace - 0.52 * grooves, 0.12, 1.0)
        mortar_mask = grooves
        brick_var = (smoothstep(0.29, 0.27, d_outer) - 0.5) * 0.08
    else:
        mg = masonry_grid(
            size, rows=2, cols=2, stagger=0.5,
            mortar_width=0.048, bevel_width=0.075,
            warp_amp=0.006, warp_period=6, seed=seed,
        )
        base_h = np.clip(0.18 + 0.76 * mg.height, 0.0, 1.0)
        mortar_mask = mg.mortar_mask
        brick_var = (mg.brick_id - 0.5) * 0.18

    strata = domain_warp_fbm(size, period=9, octaves=5, warp_period=5, warp_amp=0.08, seed=seed + 19)
    chisel = anisotropic_grain(size, direction="horizontal", freq_along=6, freq_across=28, warp_amp=0.02, octaves=4, seed=seed + 37)
    fine = fbm(size, period=22, octaves=4, seed=seed + 59)

    height = np.clip(base_h * 0.82 + strata * 0.12 + chisel * 0.06 - 0.04 * (1.0 - fine), 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.45 + (strata - 0.5) * 0.40 + brick_var + (chisel - 0.5) * 0.16 - mortar_mask * 0.38, 0.0, 1.0)
    alb = color_ramp(
        tone,
        [
            (0.00, (56, 58, 62)),
            (0.22, (88, 91, 95)),
            (0.50, (124, 127, 130)),
            (0.78, (156, 159, 161)),
            (1.00, (186, 189, 190)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.25, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.028, brush_amp=0.018, height_amp=0.02, seed=seed + 89)
    rough = np.clip(0.68 + (1.0 - strata) * 0.14 + mortar_mask * 0.18, 0.52, 0.94).astype(np.float32)
    return alb, height, rough, mortar_mask


def gen_stonebrick(size: int) -> PBRMaterial:
    alb, height, rough, _ = _stonebrick_core(size, seed_for("stonebrick"), carved=False)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=3.4, periodic=True)


def gen_stonebrick_carved(size: int) -> PBRMaterial:
    alb, height, rough, _ = _stonebrick_core(size, seed_for("stonebrick_carved"), carved=True)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=3.8, periodic=True)


def gen_stonebrick_cracked(size: int) -> PBRMaterial:
    seed = seed_for("stonebrick_cracked")
    alb, height, rough, mortar = _stonebrick_core(size, seed_for("stonebrick"), carved=False)
    # Branching Voronoi tectonic cracks across the masonry
    v1 = voronoi(size, cells=5, jitter=0.92, seed=seed + 11, warp_amp=0.055, warp_period=5)
    v2 = voronoi(size, cells=11, jitter=0.88, seed=seed + 31, warp_amp=0.04, warp_period=8)
    crack_zone = smoothstep(0.32, 0.70, fbm(size, period=4, octaves=3, seed=seed + 53))
    c_main = smoothstep(0.065, 0.008, v1.edge) * np.clip(crack_zone * 1.25, 0.25, 1.0)
    c_branch = smoothstep(0.045, 0.006, v2.edge) * crack_zone * 0.75
    cracks = np.clip(np.maximum(c_main, c_branch), 0.0, 1.0)

    # Spalled slightly lighter chip rim right beside the dark crack
    spall = smoothstep(0.095, 0.05, v1.edge) * (1.0 - c_main) * crack_zone * 0.55
    height = np.clip(height - 0.55 * cracks - 0.08 * spall, 0.02, 1.0).astype(np.float32)
    alb = blend_rgb(alb, np.full_like(alb, (34, 35, 39)), cracks * 0.86)
    alb = blend_rgb(alb, np.full_like(alb, (164, 166, 168)), spall * 0.22)
    alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=False)
    rough = np.clip(rough + cracks * 0.20, 0.52, 0.96).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=3.8, periodic=True)


def gen_stonebrick_mossy(size: int) -> PBRMaterial:
    seed = seed_for("stonebrick_mossy")
    alb, height, rough, mortar = _stonebrick_core(size, seed_for("stonebrick"), carved=False)
    moss_spread = domain_warp_fbm(size, period=5, octaves=4, warp_period=4, warp_amp=0.14, seed=seed + 7)
    moss_tufts = fbm(size, period=26, octaves=4, seed=seed + 23)
    moss_h = np.clip(0.55 + moss_tufts * 0.35 + (moss_spread - 0.5) * 0.2, 0.0, 1.0).astype(np.float32)

    # Moss prefers mortar joints and creeps organically across damp stone faces
    moss_weight = np.clip(mortar * 0.72 + smoothstep(0.42, 0.74, moss_spread) * 0.78, 0.0, 1.0)
    moss_mask = height_blend(height, moss_h, moss_weight, contrast=0.12)

    moss_alb = color_ramp(
        np.clip(0.55 * moss_tufts + 0.45 * moss_spread, 0.0, 1.0),
        [
            (0.00, (38, 62, 22)),
            (0.32, (62, 98, 34)),
            (0.65, (86, 132, 46)),
            (1.00, (124, 166, 66)),
        ],
        smooth=True,
    )
    out_alb = blend_rgb(alb, moss_alb, moss_mask)
    out_h = lerp(height, np.clip(height * 0.45 + 0.35 + moss_tufts * 0.22, 0.0, 1.0), moss_mask)
    out_alb = apply_cavity_ao(out_alb, out_h, strength=0.20)
    out_alb = vibrant_harmonize(out_alb, saturation=1.10, contrast=1.03)
    out_rgh = lerp(rough, np.clip(0.82 + (1.0 - moss_tufts) * 0.12, 0.76, 0.95), moss_mask)
    subsurface = (moss_mask * 0.42).astype(np.float32)
    return PBRMaterial(
        albedo=out_alb, height=out_h, metallic=0.0, emissive=0.0,
        roughness=out_rgh, subsurface=subsurface, normal_strength=3.5, periodic=True,
    )


# ---------- 2. Quartz Marble Family (8) ----------

def _quartz_marble(size: int, seed: int, satin: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lustrous Carrara-cream marble base with delicate mineral veins & low roughness."""
    u, v = uv_grid(size)
    warp1 = domain_warp_fbm(size, period=4, octaves=5, warp_period=3, warp_amp=0.22, seed=seed, mode="fbm", warp_levels=2)
    vein_raw = ridged_fbm(size, period=5, octaves=4, seed=seed + 17)
    veins = smoothstep(0.62, 0.92, vein_raw * 0.65 + warp1 * 0.45)
    fine_vein = smoothstep(0.76, 0.96, ridged_fbm(size, period=11, octaves=3, seed=seed + 41))
    cloud = fbm(size, period=6, octaves=4, seed=seed + 67)

    field = np.clip(0.62 + (cloud - 0.5) * 0.26 - veins * 0.34 - fine_vein * 0.16, 0.0, 1.0)
    alb = color_ramp(
        field,
        [
            (0.00, (176, 166, 154)),
            (0.28, (208, 199, 188)),
            (0.58, (232, 226, 217)),
            (0.84, (244, 240, 234)),
            (1.00, (252, 250, 246)),
        ],
        smooth=True,
    )
    height = np.clip(0.62 + (cloud - 0.5) * 0.08 - veins * 0.08 - fine_vein * 0.05, 0.0, 1.0).astype(np.float32)
    r_base = 0.34 if satin else 0.18
    rough = np.clip(r_base + veins * 0.12 + (1.0 - cloud) * 0.06, 0.12, 0.48).astype(np.float32)
    return alb, height, rough


def gen_quartz(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    satin = (name == "quartz_block_bottom")
    alb, height, rough = _quartz_marble(size, seed, satin=satin)

    if name in ("quartz_block_side", "quartz_block_top", "quartz_block_bottom"):
        _, fh, groove = frame_bevel(u, v, border=0.055, bevel=0.028)
        height = np.clip(height * 0.45 + fh * 0.55, 0.0, 1.0)
        alb = blend_rgb(alb, np.full_like(alb, (186, 178, 168)), groove * 0.35)
        rough = np.clip(rough + groove * 0.14, 0.12, 0.55)
    elif name == "quartz_block_chiseled":
        d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        # Classical Greek-key / stepped square frieze
        g1 = 1.0 - smoothstep(0.010, 0.026, np.abs(d - 0.42))
        g2 = 1.0 - smoothstep(0.010, 0.026, np.abs(d - 0.28))
        g3 = 1.0 - smoothstep(0.010, 0.026, np.abs(d - 0.14))
        # Inner cross channels at midpoints of outer band
        ax = np.minimum(np.abs(u - 0.5), np.abs(v - 0.5))
        cross = (1.0 - smoothstep(0.010, 0.024, ax)) * smoothstep(0.28, 0.30, d) * (1.0 - smoothstep(0.41, 0.43, d))
        outer = 1.0 - smoothstep(0.0, 0.018, 0.5 - d)
        grooves = np.clip(np.maximum.reduce([g1, g2, g3, cross, outer * 0.7]), 0.0, 1.0)
        relief = 0.72 + 0.08 * smoothstep(0.28, 0.24, d) + 0.08 * smoothstep(0.14, 0.10, d) - 0.48 * grooves
        height = np.clip(relief * 0.85 + height * 0.15, 0.08, 1.0)
        alb = blend_rgb(alb, np.full_like(alb, (172, 162, 150)), grooves * 0.45)
        rough = np.clip(rough + grooves * 0.24, 0.14, 0.62)
    elif name == "quartz_block_chiseled_top":
        d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
        g_sq = 1.0 - smoothstep(0.010, 0.026, np.abs(d - 0.40))
        g_sq2 = 1.0 - smoothstep(0.010, 0.026, np.abs(d - 0.22))
        g_circ = 1.0 - smoothstep(0.010, 0.026, np.abs(r - 0.31))
        grooves = np.clip(np.maximum.reduce([g_sq, g_sq2, g_circ]), 0.0, 1.0)
        height = np.clip(0.74 - 0.46 * grooves + (height - 0.5) * 0.22, 0.10, 1.0)
        alb = blend_rgb(alb, np.full_like(alb, (174, 165, 154)), grooves * 0.42)
        rough = np.clip(rough + grooves * 0.22, 0.14, 0.60)
    elif name == "quartz_block_lines":
        # Classical fluted marble pillar (4 deep concave flutes with crisp fillets + subtle horizontal trim)
        flutes = 4.0
        phase = (u * flutes) % 1.0
        # Concave semicircular flute profile between flat fillets
        flute_t = np.abs(phase - 0.5) * 2.0  # 0 at flute center, 1 at fillet ridge
        concave = np.where(flute_t < 0.76, 0.14 + 0.78 * (flute_t / 0.76) ** 2, 0.92)
        fillet_edge = 1.0 - smoothstep(0.015, 0.055, np.abs(flute_t - 0.76))
        # Subtle capital/base grooves near v=0 and v=1 (periodic)
        band = (1.0 - smoothstep(0.02, 0.055, np.minimum(v, 1.0 - v))) * 0.12
        height = np.clip(concave * 0.86 + (height - 0.5) * 0.14 + band, 0.06, 1.0).astype(np.float32)
        groove_shade = np.clip((1.0 - concave) * 0.85 + fillet_edge * 0.35, 0.0, 1.0)
        alb = blend_rgb(alb, np.full_like(alb, (158, 150, 140)), groove_shade * 0.62)
        rough = np.clip(rough + groove_shade * 0.18, 0.14, 0.56).astype(np.float32)
    elif name == "quartz_block_lines_top":
        r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
        rings = 0.5 + 0.5 * np.cos(r * 2.0 * np.pi * 6.0)
        d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        outer = 1.0 - smoothstep(0.0, 0.025, 0.5 - d)
        height = np.clip(0.58 + 0.22 * rings - 0.35 * outer + (height - 0.5) * 0.20, 0.10, 1.0)
        alb = blend_rgb(alb, np.full_like(alb, (182, 174, 164)), (1.0 - rings) * 0.20 + outer * 0.35)
        rough = np.clip(rough + (1.0 - rings) * 0.10, 0.14, 0.52)
    elif name == "quartz_bricks":
        mg = masonry_grid(size, rows=2, cols=2, stagger=0.5, mortar_width=0.042, bevel_width=0.065, seed=seed + 101)
        height = np.clip(mg.height * 0.80 + height * 0.20, 0.05, 1.0)
        brick_shift = (mg.brick_id - 0.5) * 14.0
        rgb_f = np.clip(alb.astype(np.float32) + brick_shift[..., None], 0, 255).astype(np.uint8)
        alb = blend_rgb(rgb_f, np.full_like(alb, (168, 160, 150)), mg.mortar_mask * 0.85)
        rough = lerp(rough, np.float32(0.68), mg.mortar_mask)

    alb = apply_cavity_ao(alb, height, strength=0.18, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.12)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.014, brush_amp=0.012, height_amp=0.012, seed=seed + 151)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=2.8, periodic=True)


# ---------- 3. Terracotta (17) ----------

def gen_terracotta(color_key: str, size: int) -> PBRMaterial:
    name = "hardened_clay" if color_key == "plain" else f"hardened_clay_stained_{color_key}"
    seed = seed_for(name)
    base_rgb = TERRACOTTA_BASE_RGB[color_key]

    # Sun-baked warm ceramic clay: subtle trowel striations + kiln mottling + fine mineral pores
    swirl = domain_warp_fbm(size, period=5, octaves=5, warp_period=3, warp_amp=0.12, seed=seed)
    striations = anisotropic_grain(size, direction="horizontal", freq_along=4, freq_across=18, warp_amp=0.045, octaves=4, seed=seed + 19)
    pores = voronoi(size, cells=26, jitter=0.9, seed=seed + 43)
    fine = value_fbm(size, period=28, octaves=3, seed=seed + 71)

    pinholes = smoothstep(0.14, 0.03, pores.f1) * 0.16
    field = np.clip(0.50 * swirl + 0.30 * striations + 0.20 * fine - pinholes * 0.4, 0.0, 1.0)
    height = np.clip(0.58 + (swirl - 0.5) * 0.18 + (striations - 0.5) * 0.14 - pinholes, 0.0, 1.0).astype(np.float32)

    palette = scale_palette(base_rgb, lo_f=0.80, hi_f=1.14, warm_hi=0.5)
    alb = color_ramp(field, palette, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.15, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.08)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.022, brush_amp=0.018, height_amp=0.018, seed=seed + 97)
    alb = vibrant_harmonize(alb, saturation=1.06, contrast=1.03, warmth=0.03)

    rough = np.clip(0.72 + (1.0 - swirl) * 0.12 + pinholes * 0.30, 0.62, 0.92).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=2.1, periodic=True)


# ---------- 4. Concrete (16) ----------

def gen_concrete(color_key: str, size: int) -> PBRMaterial:
    seed = seed_for(f"concrete_{color_key}")
    base_rgb = CONCRETE_BASE_RGB[color_key]

    # Smooth architectural poured concrete with subtle formwork trowel clouds & tiny air-bubble pinholes
    cloud = domain_warp_fbm(size, period=4, octaves=4, warp_period=3, warp_amp=0.09, seed=seed)
    trowel = fbm(size, period=12, octaves=4, seed=seed + 17)
    bubbles = voronoi(size, cells=22, jitter=0.92, seed=seed + 37)
    # Sparse air pockets (only on ~25% of cells)
    pore_mask = np.where(bubbles.cell_id > 0.74, smoothstep(0.16, 0.04, bubbles.f1), 0.0)
    fine_agg = value_fbm(size, period=48, octaves=3, seed=seed + 61)

    height = np.clip(0.62 + (cloud - 0.5) * 0.12 + (trowel - 0.5) * 0.08 - pore_mask * 0.32, 0.0, 1.0).astype(np.float32)
    field = np.clip(0.52 + (cloud - 0.5) * 0.24 + (trowel - 0.5) * 0.16 + (fine_agg - 0.5) * 0.10 - pore_mask * 0.25, 0.0, 1.0)

    lo_f = 0.84 if color_key != "black" else 0.72
    hi_f = 1.10 if color_key != "black" else 1.35
    palette = scale_palette(base_rgb, lo_f=lo_f, hi_f=hi_f)
    alb = color_ramp(field, palette, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.12, warm_shadow_shift=False)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.016, brush_amp=0.010, height_amp=0.012, seed=seed + 83)
    alb = vibrant_harmonize(alb, saturation=1.06, contrast=1.02)

    rough = np.clip(0.60 + (1.0 - cloud) * 0.10 + pore_mask * 0.24, 0.50, 0.88).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=1.7, periodic=True)


# ---------- 5. Concrete Powder (16) ----------

def gen_concrete_powder(color_key: str, size: int) -> PBRMaterial:
    seed = seed_for(f"concrete_powder_{color_key}")
    base_rgb = CONCRETE_POWDER_BASE_RGB[color_key]

    # Fine granular mineral pigment dust: dual-scale Voronoi grains + soft powder ripples
    grains_coarse = voronoi(size, cells=34, jitter=0.92, seed=seed)
    grains_fine = voronoi(size, cells=68, jitter=0.95, seed=seed + 19)
    ripples = domain_warp_fbm(size, period=6, octaves=4, warp_period=4, warp_amp=0.10, seed=seed + 41)
    dust = value_fbm(size, period=64, octaves=3, seed=seed + 67)

    g_h = 0.45 * (1.0 - smoothstep(0.0, 0.75, grains_coarse.f1)) + 0.35 * (1.0 - smoothstep(0.0, 0.75, grains_fine.f1))
    height = np.clip(0.28 + 0.48 * g_h + (ripples - 0.5) * 0.24, 0.0, 1.0).astype(np.float32)

    # Multi-grain mineral salt-and-pepper pigment richness
    grain_tint = (grains_coarse.cell_id - 0.5) * 0.34 + (grains_fine.cell_id - 0.5) * 0.28
    field = np.clip(0.50 + grain_tint + (ripples - 0.5) * 0.22 + (dust - 0.5) * 0.14, 0.0, 1.0)

    palette = scale_palette(base_rgb, lo_f=0.72, hi_f=1.22)
    alb = color_ramp(field, palette, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.18, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.10)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.042, brush_amp=0.010, height_amp=0.032, seed=seed + 91)
    alb = vibrant_harmonize(alb, saturation=1.08, contrast=1.04)

    rough = np.clip(0.88 + (1.0 - g_h) * 0.08 + (1.0 - dust) * 0.04, 0.84, 0.98).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=3.0, periodic=True)


# ---------- 6. Wool (16, MERS) ----------

def gen_wool(color_key: str, size: int) -> PBRMaterial:
    seed = seed_for(f"wool_colored_{color_key}")
    base_rgb = WOOL_BASE_RGB[color_key]

    # Rich woven textile yarn + directional fiber twist + plush micro-fuzz
    w_h, warp_over, tid = weave_pattern(size, threads_x=24, threads_y=24, seed=seed)
    fiber_x = anisotropic_grain(size, direction="horizontal", freq_along=8, freq_across=64, warp_amp=0.018, octaves=3, seed=seed + 13)
    fiber_y = anisotropic_grain(size, direction="vertical", freq_along=8, freq_across=64, warp_amp=0.018, octaves=3, seed=seed + 29)
    yarn_twist = np.where(warp_over > 0.5, fiber_y, fiber_x)
    soft_cloud = fbm(size, period=6, octaves=4, seed=seed + 53)
    fuzz = value_fbm(size, period=72, octaves=3, seed=seed + 79)

    height = np.clip(w_h * 0.72 + yarn_twist * 0.18 + fuzz * 0.10, 0.0, 1.0).astype(np.float32)
    field = np.clip(
        0.46 + (w_h - 0.5) * 0.36 + (tid - 0.5) * 0.22 + (yarn_twist - 0.5) * 0.16 + (soft_cloud - 0.5) * 0.14,
        0.0, 1.0,
    )

    lo_f = 0.72 if color_key != "black" else 0.55
    hi_f = 1.18 if color_key != "black" else 1.55
    palette = scale_palette(base_rgb, lo_f=lo_f, hi_f=hi_f)
    alb = color_ramp(field, palette, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.09)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.026, brush_amp=0.022, height_amp=0.024, seed=seed + 101)
    alb = vibrant_harmonize(alb, saturation=1.10, contrast=1.04)

    rough = np.clip(0.86 + (1.0 - w_h) * 0.10 + fuzz * 0.04, 0.82, 0.97).astype(np.float32)
    # Soft backlit fabric subsurface scattering (MERS)
    subsurface = np.clip(0.14 + 0.10 * w_h, 0.10, 0.26).astype(np.float32)
    return PBRMaterial(
        albedo=alb, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, subsurface=subsurface, normal_strength=3.2, periodic=True,
    )


# ---------- 7. Glass & Stained Glass (18) ----------

def _glass_diagonal_streaks(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Crisp iconic Minecraft diagonal glass glint streaks in top-left & bottom-right corners."""
    d1 = sdf_segment(u, v, 0.14, 0.28, 0.28, 0.14)
    d2 = sdf_segment(u, v, 0.16, 0.37, 0.22, 0.31)
    d3 = sdf_segment(u, v, 0.72, 0.86, 0.86, 0.72)
    d4 = sdf_segment(u, v, 0.78, 0.69, 0.84, 0.63)
    s1 = 1.0 - smoothstep(0.010, 0.022, d1)
    s2 = 1.0 - smoothstep(0.008, 0.018, d2)
    s3 = 1.0 - smoothstep(0.010, 0.022, d3)
    s4 = 1.0 - smoothstep(0.008, 0.018, d4)
    return np.clip(np.maximum.reduce([s1, s2 * 0.85, s3, s4 * 0.85]), 0.0, 1.0).astype(np.float32)


def gen_clear_glass(size: int) -> PBRMaterial:
    seed = seed_for("glass")
    u, v = uv_grid(size)
    # Crisp beveled outer frame matching vanilla 1/16px border + diagonal specular streaks (cutout alpha!)
    d_edge = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    frame_outer = d_edge <= 0.0625
    frame_inner_line = (d_edge > 0.0625) & (d_edge <= 0.082)
    streaks = _glass_diagonal_streaks(u, v)

    # Cutout alpha: crisp 255 on frame & reflection streaks, 0 on transparent pane interior!
    opaque_mask = frame_outer | (streaks > 0.38)
    alpha_u8 = np.where(opaque_mask, np.uint8(255), np.uint8(0))

    # Subtle glass micro-wave + beveled border height
    wave = fbm(size, period=4, octaves=3, seed=seed)
    bev = smoothstep(0.0, 0.026, d_edge) * (1.0 - smoothstep(0.042, 0.066, d_edge))
    height = np.clip(0.50 + 0.36 * bev + (wave - 0.5) * 0.04 + streaks * 0.08, 0.0, 1.0).astype(np.float32)

    # Cool crystal sky-white glass tint on frame & specular glints
    frame_rgb = color_ramp(
        np.clip(0.55 + 0.35 * bev + (wave - 0.5) * 0.18, 0.0, 1.0),
        [
            (0.0, (162, 206, 224)),
            (0.45, (204, 232, 244)),
            (0.85, (236, 248, 255)),
            (1.0, (252, 255, 255)),
        ],
        smooth=True,
    )
    streak_rgb = np.full_like(frame_rgb, (242, 252, 255))
    rgb = blend_rgb(frame_rgb, streak_rgb, smoothstep(0.30, 0.70, streaks))
    # Subtle darker outer rim seam for tile readability
    rim = 1.0 - smoothstep(0.0, 0.015, d_edge)
    rgb = blend_rgb(rgb, np.full_like(rgb, (148, 192, 212)), rim * 0.45)

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha_u8
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)

    # Ultra-glossy glass roughness (0.05-0.11) for crisp Vibrant Visuals reflections!
    rough = np.clip(0.055 + 0.055 * rim + 0.03 * (1.0 - bev) * frame_inner_line.astype(np.float32), 0.04, 0.14).astype(np.float32)
    return PBRMaterial(albedo=rgba, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=1.4, periodic=True)


def gen_tinted_glass(size: int) -> PBRMaterial:
    seed = seed_for("tinted_glass")
    u, v = uv_grid(size)
    d_edge = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    frame_m, fh, groove = frame_bevel(u, v, border=0.072, bevel=0.028)
    streaks = _glass_diagonal_streaks(u, v)
    wave = domain_warp_fbm(size, period=5, octaves=3, warp_period=3, warp_amp=0.06, seed=seed)

    # Deep smoky amethyst-charcoal glass
    pane_rgb = color_ramp(
        np.clip(0.45 + (wave - 0.5) * 0.28, 0.0, 1.0),
        [
            (0.0, (24, 18, 36)),
            (0.5, (42, 32, 58)),
            (1.0, (68, 52, 88)),
        ],
        smooth=True,
    )
    frame_rgb = color_ramp(
        fh,
        [
            (0.0, (18, 12, 28)),
            (0.5, (46, 34, 62)),
            (1.0, (92, 72, 118)),
        ],
        smooth=True,
    )
    rgb = blend_rgb(pane_rgb, frame_rgb, frame_m)
    rgb = blend_rgb(rgb, np.full_like(rgb, (168, 146, 206)), streaks * 0.45)

    # Translucent alpha matching vanilla [110, 200]
    alpha_f = lerp(115.0, 205.0, frame_m) + streaks * 42.0
    alpha_u8 = np.clip(np.rint(alpha_f), 95, 225).astype(np.uint8)

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha_u8

    height = np.clip(0.48 + (fh - 0.5) * 0.55 * frame_m + (wave - 0.5) * 0.05 + streaks * 0.04, 0.0, 1.0).astype(np.float32)
    rough = np.clip(0.065 + 0.06 * frame_m + 0.04 * groove, 0.05, 0.18).astype(np.float32)
    return PBRMaterial(albedo=rgba, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=1.6, periodic=True)


def gen_stained_glass(color_key: str, size: int) -> PBRMaterial:
    seed = seed_for(f"glass_{color_key}")
    base_rgb = GLASS_BASE_RGB[color_key]
    u, v = uv_grid(size)

    frame_m, fh, groove = frame_bevel(u, v, border=0.066, bevel=0.025)
    streaks = _glass_diagonal_streaks(u, v)
    wave = domain_warp_fbm(size, period=4, octaves=3, warp_period=3, warp_amp=0.05, seed=seed)

    # Clean luminous stained-glass color across pane, slightly richer beveled edge frame, crisp bright glints
    pane_col = color_ramp(
        np.clip(0.50 + (wave - 0.5) * 0.16, 0.0, 1.0),
        [
            (0.0, tint_rgb(base_rgb, 0.88)),
            (0.5, base_rgb),
            (1.0, tint_rgb(base_rgb, 1.12, (8, 8, 8))),
        ],
        smooth=True,
    )
    frame_col = color_ramp(
        fh,
        [
            (0.0, tint_rgb(base_rgb, 0.68)),
            (0.5, tint_rgb(base_rgb, 0.96)),
            (1.0, tint_rgb(base_rgb, 1.24, (24, 24, 24))),
        ],
        smooth=True,
    )
    rgb = blend_rgb(pane_col, frame_col, frame_m)
    highlight_col = tint_rgb(base_rgb, 1.25, (65, 65, 65))
    rgb = blend_rgb(rgb, np.full_like(rgb, highlight_col), streaks * 0.62)

    # Translucent alpha faithfully matching vanilla (~102 interior pane, ~168 frame, ~150 specular streaks)
    alpha_f = lerp(102.0, 170.0, frame_m)
    alpha_f = np.maximum(alpha_f, 102.0 + streaks * 56.0)
    alpha_u8 = np.clip(np.rint(alpha_f), 90, 185).astype(np.uint8)

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha_u8

    height = np.clip(0.50 + (fh - 0.5) * 0.45 * frame_m + (wave - 0.5) * 0.035 + streaks * 0.025, 0.0, 1.0).astype(np.float32)
    rough = np.clip(0.055 + 0.045 * frame_m + 0.03 * groove - 0.015 * streaks, 0.045, 0.14).astype(np.float32)
    return PBRMaterial(albedo=rgba, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=1.4, periodic=True)


# ---------- Registry Dispatcher ----------

def build_masonry_colors_registry() -> Dict[str, callable]:
    reg: Dict[str, callable] = {
        "brick": gen_brick,
        "stonebrick": gen_stonebrick,
        "stonebrick_mossy": gen_stonebrick_mossy,
        "stonebrick_cracked": gen_stonebrick_cracked,
        "stonebrick_carved": gen_stonebrick_carved,
        "hardened_clay": lambda s: gen_terracotta("plain", s),
        "glass": gen_clear_glass,
        "tinted_glass": gen_tinted_glass,
    }
    for q in (
        "quartz_block_side",
        "quartz_block_top",
        "quartz_block_bottom",
        "quartz_block_chiseled",
        "quartz_block_chiseled_top",
        "quartz_block_lines",
        "quartz_block_lines_top",
        "quartz_bricks",
    ):
        reg[q] = (lambda n: lambda s: gen_quartz(n, s))(q)

    for c in DYE_NAMES:
        reg[f"hardened_clay_stained_{c}"] = (lambda col: lambda s: gen_terracotta(col, s))(c)
        reg[f"concrete_{c}"] = (lambda col: lambda s: gen_concrete(col, s))(c)
        reg[f"concrete_powder_{c}"] = (lambda col: lambda s: gen_concrete_powder(col, s))(c)
        reg[f"wool_colored_{c}"] = (lambda col: lambda s: gen_wool(col, s))(c)
        reg[f"glass_{c}"] = (lambda col: lambda s: gen_stained_glass(col, s))(c)
    return reg
