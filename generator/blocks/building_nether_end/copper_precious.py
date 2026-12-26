"""
copper_precious.py - Bespoke illustrated-HD PBR generators for:
  - Copper family (44): 4 oxidation stages (fresh, exposed, weathered, oxidized)
    x 11 architectural forms (block, cut, chiseled, grate, 4 bulb states, door top/bottom, trapdoor)
  - Precious & Mineral blocks (16): iron, gold, diamond, emerald, lapis, redstone,
    coal, amethyst (+ budding + cluster), netherite, obsidian, crying_obsidian,
    prismarine_bricks, prismarine_dark, glowstone.
Total: 60 textures.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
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
    domain_warp_fbm,
    fbm,
    height_blend,
    masonry_grid,
    ridged_fbm,
    smoothstep,
    value_fbm,
    vibrant_harmonize,
    voronoi,
)

from .common import (
    blend_rgb,
    frame_bevel,
    lerp,
    lerp_rgb,
    sdf_rounded_box,
    sdf_segment,
    seed_for,
    synth_iron_metal,
    synth_obsidian_base,
    uv_grid,
    vanilla_cutout_mask,
)


# ---------- 1. Physically-Based 4-Stage Oxidizing Copper Engine (44) ----------

_COPPER_STAGES = {
    "fresh": {
        "prefix": "",
        "patina_bias": -1.0,  # virtually zero verdigris
        "metal_stops": [
            (0.00, (124, 58, 36)),
            (0.28, (176, 88, 56)),
            (0.58, (216, 118, 76)),
            (0.84, (240, 152, 108)),
            (1.00, (254, 188, 146)),
        ],
        "metal_rough": 0.21,
        "metal_val": 0.96,
        "bulb_lum": 0.96,
    },
    "exposed": {
        "prefix": "exposed_",
        "patina_bias": 0.30,  # ~28% mottled verdigris in recesses
        "metal_stops": [
            (0.00, (104, 60, 46)),
            (0.28, (146, 88, 68)),
            (0.58, (178, 112, 88)),
            (0.84, (206, 138, 110)),
            (1.00, (226, 166, 136)),
        ],
        "metal_rough": 0.30,
        "metal_val": 0.90,
        "bulb_lum": 0.82,
    },
    "weathered": {
        "prefix": "weathered_",
        "patina_bias": 0.60,  # ~58% verdigris patina, bare copper on raised peaks
        "metal_stops": [
            (0.00, (92, 62, 48)),
            (0.32, (132, 92, 72)),
            (0.65, (164, 118, 92)),
            (1.00, (194, 146, 116)),
        ],
        "metal_rough": 0.36,
        "metal_val": 0.84,
        "bulb_lum": 0.66,
    },
    "oxidized": {
        "prefix": "oxidized_",
        "patina_bias": 0.92,  # rich verdigris patina with subtle worn bare copper edge glints
        "metal_stops": [
            (0.00, (86, 62, 48)),
            (0.40, (124, 92, 72)),
            (1.00, (164, 124, 98)),
        ],
        "metal_rough": 0.40,
        "metal_val": 0.78,
        "bulb_lum": 0.50,
    },
}

_VERDIGRIS_STOPS = [
    (0.00, (34, 86, 74)),
    (0.28, (54, 128, 108)),
    (0.58, (76, 168, 142)),
    (0.84, (106, 200, 170)),
    (1.00, (144, 224, 194)),
]


def _synth_copper_surface(
    size: int,
    stage: str,
    base_height: np.ndarray,
    recess_mask: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply hammered copper + physically-based verdigris oxidation patina onto a sculpted
    structural heightmap. Returns (albedo_rgb, final_height, metallic, roughness).
    """
    cfg = _COPPER_STAGES[stage]
    hammer = voronoi(size, cells=14, jitter=0.9, seed=seed)
    brush = anisotropic_grain(size, direction="horizontal", freq_along=4, freq_across=44, warp_amp=0.02, octaves=4, seed=seed + 17)
    patina_noise = domain_warp_fbm(size, period=5, octaves=5, warp_period=3, warp_amp=0.14, seed=seed + 37)
    patina_grain = fbm(size, period=22, octaves=4, seed=seed + 61)

    dimples = smoothstep(0.0, 0.7, hammer.f1)
    metal_h = np.clip(base_height + (dimples - 0.5) * 0.08 + (brush - 0.5) * 0.05, 0.0, 1.0).astype(np.float32)

    metal_field = np.clip(0.45 * brush + 0.30 * dimples + 0.25 * base_height, 0.0, 1.0)
    metal_alb = color_ramp(metal_field, cfg["metal_stops"], smooth=True)
    metal_met = np.clip(cfg["metal_val"] - (1.0 - dimples) * 0.06, 0.65, 0.98).astype(np.float32)
    metal_rgh = np.clip(cfg["metal_rough"] + (1.0 - brush) * 0.10 + recess_mask * 0.14, 0.14, 0.58).astype(np.float32)

    pbias = float(cfg["patina_bias"])
    if pbias <= 0.0:
        patina_mask = np.zeros((size, size), dtype=np.float32)
    else:
        # Patina gathers preferentially in recessed joints and spreads organically with height-blend
        p_weight = np.clip(pbias + recess_mask * 0.28 + (patina_noise - 0.5) * 0.55 - (base_height - 0.5) * 0.24, 0.0, 1.0)
        if stage == "oxidized":
            # Keep subtle bare-metal glints only on high hammered peaks/bevels
            wear_glint = smoothstep(0.76, 0.95, base_height) * smoothstep(0.62, 0.88, dimples) * smoothstep(0.55, 0.85, patina_noise)
            patina_mask = np.clip(smoothstep(0.22, 0.48, p_weight) * (1.0 - 0.72 * wear_glint), 0.0, 1.0)
        else:
            patina_mask = smoothstep(0.44, 0.64, p_weight)

    patina_alb = color_ramp(np.clip(0.55 * patina_noise + 0.45 * patina_grain, 0.0, 1.0), _VERDIGRIS_STOPS, smooth=True)
    # Dark tarnished copper rim right along the patina oxidation front!
    ox_rim = np.clip(patina_mask * (1.0 - patina_mask) * 4.0, 0.0, 1.0)
    alb = blend_rgb(metal_alb, patina_alb, patina_mask)
    alb = blend_rgb(alb, np.full_like(alb, (68, 52, 42)), ox_rim * 0.42)

    height = np.clip(metal_h + patina_mask * (patina_grain - 0.45) * 0.07, 0.0, 1.0).astype(np.float32)
    alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.022, brush_amp=0.015, height_amp=0.018, seed=seed + 97)
    alb = vibrant_harmonize(alb, saturation=1.08, contrast=1.04)

    # Physically authentic PBR: patina is matte dielectric mineral (M~0.04, R~0.80); bare copper is glossy metal!
    met = lerp(metal_met, np.float32(0.04), smoothstep(0.25, 0.72, patina_mask))
    rgh = lerp(metal_rgh, np.clip(0.76 + (1.0 - patina_grain) * 0.14, 0.70, 0.92), smoothstep(0.20, 0.70, patina_mask))
    return alb, height, met, rgh


def _rivets(u: np.ndarray, v: np.ndarray, pts: list, radius: float = 0.026) -> np.ndarray:
    out = np.zeros_like(u, dtype=np.float32)
    for rx, ry in pts:
        r = np.sqrt((u - rx) ** 2 + (v - ry) ** 2)
        dome = np.sqrt(np.clip(1.0 - (r / radius) ** 2, 0.0, 1.0))
        out = np.maximum(out, dome)
    return out


def gen_copper_variant(stage: str, form: str, size: int, vanilla_rel: str) -> PBRMaterial:
    prefix = _COPPER_STAGES[stage]["prefix"]
    name = f"{prefix}{form}"
    seed = seed_for(name)
    u, v = uv_grid(size)

    if form == "copper_block" or form == "copper":
        # Heavy riveted architectural copper plate block
        frame_m, fh, groove = frame_bevel(u, v, border=0.085, bevel=0.032)
        riv = _rivets(u, v, [(0.15, 0.15), (0.85, 0.15), (0.15, 0.85), (0.85, 0.85)], radius=0.032)
        base_h = np.clip(0.56 + (fh - 0.5) * 0.45 + riv * 0.24 - groove * 0.22, 0.08, 1.0)
        alb, h, met, rgh = _synth_copper_surface(size, stage, base_h, groove, seed)
        return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.0, periodic=True)

    if form == "cut_copper":
        mg = masonry_grid(size, rows=2, cols=2, stagger=0.0, mortar_width=0.045, bevel_width=0.075, seed=seed + 3)
        base_h = np.clip(0.18 + 0.74 * mg.height, 0.05, 1.0)
        alb, h, met, rgh = _synth_copper_surface(size, stage, base_h, mg.mortar_mask, seed)
        # Subtle per-panel tone shift
        shift = ((mg.brick_id - 0.5) * 14.0)[..., None]
        alb = np.clip(alb.astype(np.float32) + shift, 0, 255).astype(np.uint8)
        return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=True)

    if form == "chiseled_copper":
        # Ornate embossed square-labyrinth relief with corner rivets
        d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        g1 = 1.0 - smoothstep(0.010, 0.028, np.abs(d - 0.42))
        g2 = 1.0 - smoothstep(0.010, 0.028, np.abs(d - 0.28))
        g3 = 1.0 - smoothstep(0.010, 0.028, np.abs(d - 0.14))
        outer = 1.0 - smoothstep(0.0, 0.020, 0.5 - d)
        # Radial spokes connecting outer and mid rings
        ax = np.minimum(np.abs(u - 0.5), np.abs(v - 0.5))
        spokes = (1.0 - smoothstep(0.012, 0.028, ax)) * smoothstep(0.14, 0.17, d) * (1.0 - smoothstep(0.41, 0.44, d))
        recess = np.clip(np.maximum.reduce([g1, g2, g3, outer * 0.85, spokes * 0.75]), 0.0, 1.0)
        riv = _rivets(u, v, [(0.11, 0.11), (0.89, 0.11), (0.11, 0.89), (0.89, 0.89), (0.5, 0.5)], radius=0.032)
        base_h = np.clip(0.70 - 0.44 * recess + 0.12 * smoothstep(0.28, 0.24, d) + riv * 0.22, 0.08, 1.0)
        alb, h, met, rgh = _synth_copper_surface(size, stage, base_h, recess, seed)
        return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.6, periodic=True)

    if form == "copper_grate":
        alpha_u8, _ = vanilla_cutout_mask(vanilla_rel, size, smooth_sigma=1.6, threshold=0.48)
        solid = alpha_u8 > 127
        dist_in = ndimage.distance_transform_edt(solid).astype(np.float32)
        bevel_px = max(8.0, size * 0.024)
        bar_h = np.clip(0.22 + 0.68 * smoothstep(0.0, bevel_px, dist_in), 0.0, 1.0)
        recess = 1.0 - smoothstep(0.0, bevel_px * 0.65, dist_in)
        riv = _rivets(u, v, [(0.05, 0.05), (0.95, 0.05), (0.05, 0.95), (0.95, 0.95)], radius=0.022)
        base_h = np.clip(bar_h + riv * 0.18, 0.0, 1.0)
        alb, h, met, rgh = _synth_copper_surface(size, stage, base_h, recess, seed)
        mat = PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=True)
        return apply_uv_mask(mat, alpha_u8, bleed_rgb=True)

    if form.startswith("copper_bulb"):
        is_lit = ("_lit" in form)
        is_powered = ("_powered" in form)
        # Bolted copper cage frame + recessed frosted glowing filament chamber + central redstone node
        d_box = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        r_ctr = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)

        outer_frame = smoothstep(0.32, 0.36, d_box)
        # Diagonal cage struts framing the glass chamber
        strut_d = np.minimum(np.abs((u - 0.5) - (v - 0.5)), np.abs((u - 0.5) + (v - 0.5)))
        cage = (1.0 - smoothstep(0.028, 0.042, strut_d)) * (1.0 - outer_frame) * smoothstep(0.11, 0.14, r_ctr)
        center_ring = (1.0 - smoothstep(0.088, 0.115, r_ctr)) * smoothstep(0.052, 0.072, r_ctr)
        metal_mask = np.clip(np.maximum.reduce([outer_frame, cage, center_ring]), 0.0, 1.0)
        chamber_mask = np.clip((1.0 - metal_mask) * smoothstep(0.068, 0.085, r_ctr), 0.0, 1.0)
        redstone_gem = 1.0 - smoothstep(0.052, 0.072, r_ctr)

        riv = _rivets(u, v, [(0.11, 0.11), (0.89, 0.11), (0.11, 0.89), (0.89, 0.89)], radius=0.030)
        recess = np.clip((1.0 - smoothstep(0.0, 0.03, np.abs(d_box - 0.35))) + (1.0 - smoothstep(0.0, 0.02, 0.5 - d_box)), 0.0, 1.0)
        metal_h = np.clip(0.45 + 0.34 * metal_mask + 0.18 * riv - 0.24 * recess, 0.05, 1.0)
        m_alb, m_h, m_met, m_rgh = _synth_copper_surface(size, stage, metal_h, recess, seed)

        # Filament lens chamber
        lens_cells = voronoi(size, cells=10, jitter=0.75, seed=seed + 51)
        fil_glow = np.clip(1.0 - r_ctr / 0.36, 0.0, 1.0)
        if is_lit:
            lum = float(_COPPER_STAGES[stage]["bulb_lum"])
            lens_field = np.clip(0.28 + 0.55 * fil_glow + 0.22 * (1.0 - lens_cells.f1), 0.0, 1.0)
            lens_alb = color_ramp(
                lens_field,
                [
                    (0.00, (176, 78, 22)),
                    (0.35, (238, 138, 38)),
                    (0.72, (255, 206, 98)),
                    (1.00, (255, 248, 212)),
                ],
                smooth=True,
            )
            lens_emi = np.clip(lum * (0.62 + 0.38 * fil_glow), 0.0, 0.98)
            lens_rgh = np.float32(0.14)
        else:
            lens_field = np.clip(0.35 + 0.35 * (1.0 - lens_cells.f1) + 0.25 * fil_glow, 0.0, 1.0)
            lens_alb = color_ramp(
                lens_field,
                [
                    (0.00, (32, 24, 22)),
                    (0.45, (64, 48, 40)),
                    (0.85, (108, 78, 58)),
                    (1.00, (148, 108, 78)),
                ],
                smooth=True,
            )
            lens_emi = np.float32(0.0)
            lens_rgh = np.float32(0.24)

        # Central redstone indicator gem
        gem_dome = np.sqrt(np.clip(1.0 - (r_ctr / 0.072) ** 2, 0.0, 1.0))
        if is_powered:
            gem_alb = color_ramp(gem_dome, [(0.0, (135, 14, 14)), (0.5, (238, 34, 28)), (1.0, (255, 198, 168))], smooth=True)
            gem_emi = np.clip(0.55 + 0.43 * gem_dome, 0.0, 0.98)
        else:
            gem_alb = color_ramp(gem_dome, [(0.0, (44, 14, 16)), (0.6, (88, 24, 26)), (1.0, (124, 38, 40))], smooth=True)
            gem_emi = np.float32(0.0)

        alb = blend_rgb(m_alb, lens_alb, chamber_mask)
        alb = blend_rgb(alb, gem_alb, redstone_gem)
        height = lerp(m_h, np.clip(0.30 + 0.16 * (1.0 - lens_cells.f1), 0.15, 0.65), chamber_mask)
        height = lerp(height, np.clip(0.52 + 0.40 * gem_dome, 0.0, 1.0), redstone_gem)
        met = lerp(m_met, np.float32(0.0), np.clip(chamber_mask + redstone_gem, 0.0, 1.0))
        rgh = lerp(m_rgh, lens_rgh, chamber_mask)
        rgh = lerp(rgh, np.float32(0.12), redstone_gem)
        emi = np.clip(chamber_mask * lens_emi + redstone_gem * gem_emi, 0.0, 0.98).astype(np.float32)

        return PBRMaterial(albedo=alb, height=height, metallic=met, emissive=emi, roughness=rgh, normal_strength=3.2, periodic=True)

    if form in ("copper_door_top", "copper_trapdoor"):
        alpha_u8, _ = vanilla_cutout_mask(vanilla_rel, size, smooth_sigma=1.2, threshold=0.48)
        solid = alpha_u8 > 127
        dist_in = ndimage.distance_transform_edt(solid).astype(np.float32)
        bevel_px = max(10.0, size * 0.032)
        frame_h = np.clip(0.28 + 0.60 * smoothstep(0.0, bevel_px, dist_in), 0.0, 1.0)
        recess = 1.0 - smoothstep(0.0, bevel_px * 0.55, dist_in)
        riv = _rivets(u, v, [(0.10, 0.10), (0.90, 0.10), (0.10, 0.90), (0.90, 0.90)], radius=0.028)
        base_h = np.clip(frame_h + riv * 0.18, 0.0, 1.0)
        alb, h, met, rgh = _synth_copper_surface(size, stage, base_h, recess, seed)
        mat = PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=False)
        return apply_uv_mask(mat, alpha_u8, bleed_rgb=True)

    # copper_door_bottom (solid riveted double-panel reinforced door, cutout RGBA opaque=255)
    p1 = 1.0 - smoothstep(-0.018, 0.018, sdf_rounded_box(u, v, 0.5, 0.28, 0.30, 0.16, 0.02))
    p2 = 1.0 - smoothstep(-0.018, 0.018, sdf_rounded_box(u, v, 0.5, 0.72, 0.30, 0.16, 0.02))
    panels = np.clip(np.maximum(p1, p2), 0.0, 1.0)
    recess = np.clip(panels * (1.0 - panels) * 4.0, 0.0, 1.0)
    riv = _rivets(u, v, [(0.10, 0.08), (0.90, 0.08), (0.10, 0.50), (0.90, 0.50), (0.10, 0.92), (0.90, 0.92)], radius=0.028)
    base_h = np.clip(0.68 - 0.22 * panels + 0.20 * riv - 0.14 * recess, 0.10, 1.0)
    alb, h, met, rgh = _synth_copper_surface(size, stage, base_h, recess, seed)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = alb
    rgba[..., 3] = 255
    return PBRMaterial(albedo=rgba, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=False)


# ---------- 2. Precious & Mineral Blocks (16) ----------

def gen_iron_block(size: int) -> PBRMaterial:
    seed = seed_for("iron_block")
    u, v = uv_grid(size)
    alb, bh, met, rgh = synth_iron_metal(size, seed, dark=False, direction="horizontal")
    frame_m, fh, groove = frame_bevel(u, v, border=0.075, bevel=0.032)
    # Subtle inner chamfered double-frame architectural steel plate
    d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
    inner_g = 1.0 - smoothstep(0.005, 0.016, np.abs(d - 0.36))
    height = np.clip(bh * 0.45 + fh * 0.55 - inner_g * 0.16, 0.05, 1.0).astype(np.float32)
    alb = blend_rgb(alb, np.full_like(alb, (142, 148, 156)), np.clip(groove * 0.55 + inner_g * 0.42, 0.0, 1.0))
    alb = apply_cavity_ao(alb, height, strength=0.16, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    rgh = np.clip(rgh + groove * 0.16 + inner_g * 0.12, 0.16, 0.55).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=met, emissive=0.0, roughness=rgh, normal_strength=2.6, periodic=True)


def gen_gold_block(size: int) -> PBRMaterial:
    seed = seed_for("gold_block")
    u, v = uv_grid(size)
    brush = anisotropic_grain(size, direction="horizontal", freq_along=4, freq_across=48, warp_amp=0.018, octaves=4, seed=seed)
    sheen = domain_warp_fbm(size, period=5, octaves=4, warp_period=3, warp_amp=0.08, seed=seed + 19)
    frame_m, fh, groove = frame_bevel(u, v, border=0.082, bevel=0.036)
    d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
    inner_bevel = 1.0 - smoothstep(0.006, 0.020, np.abs(d - 0.34))

    height = np.clip(0.55 + (fh - 0.5) * 0.62 + (brush - 0.5) * 0.10 - inner_bevel * 0.20, 0.06, 1.0).astype(np.float32)
    field = np.clip(0.36 * brush + 0.34 * sheen + 0.30 * height, 0.0, 1.0)
    alb = color_ramp(
        field,
        [
            (0.00, (172, 114, 18)),
            (0.26, (218, 158, 32)),
            (0.55, (248, 204, 58)),
            (0.82, (255, 228, 96)),
            (1.00, (255, 246, 166)),
        ],
        smooth=True,
    )
    alb = blend_rgb(alb, np.full_like(alb, (158, 98, 16)), np.clip(groove * 0.55 + inner_bevel * 0.45, 0.0, 1.0))
    alb = apply_cavity_ao(alb, height, strength=0.18, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.16)
    alb = vibrant_harmonize(alb, saturation=1.08, contrast=1.04)

    met = np.clip(0.97 - groove * 0.08, 0.85, 0.99).astype(np.float32)
    rgh = np.clip(0.15 + (1.0 - brush) * 0.08 + groove * 0.18 + inner_bevel * 0.12, 0.10, 0.45).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=met, emissive=0.0, roughness=rgh, normal_strength=2.8, periodic=True)


def gen_diamond_block(size: int) -> PBRMaterial:
    seed = seed_for("diamond_block")
    u, v = uv_grid(size)
    # Brilliant-cut faceted crystalline cyan-aqua diamond tiles
    vor = voronoi(size, cells=7, jitter=0.72, seed=seed)
    vor2 = voronoi(size, cells=14, jitter=0.78, seed=seed + 23)
    frame_m, fh, groove = frame_bevel(u, v, border=0.075, bevel=0.038)

    # Sharp prismatic crystalline facet planes
    facet_ridge = smoothstep(0.0, 0.14, vor.edge)
    sub_facet = smoothstep(0.0, 0.12, vor2.edge)
    sparkle = smoothstep(0.76, 0.96, np.abs(np.sin((u + v) * np.pi * 6.0 + vor.cell_id * 6.28)))
    prismatic = np.clip(0.32 + 0.38 * vor.cell_id + 0.20 * (1.0 - vor.f1) + 0.18 * sparkle - 0.16 * (1.0 - facet_ridge), 0.0, 1.0)

    height = np.clip(
        0.52 + 0.24 * facet_ridge + 0.10 * sub_facet + (fh - 0.5) * 0.38 - 0.18 * groove,
        0.08, 1.0,
    ).astype(np.float32)
    alb = color_ramp(
        prismatic,
        [
            (0.00, (24, 152, 168)),
            (0.25, (48, 206, 212)),
            (0.55, (92, 238, 234)),
            (0.82, (162, 252, 246)),
            (1.00, (236, 255, 254)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.14, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.22)
    alb = vibrant_harmonize(alb, saturation=1.10, contrast=1.06)

    # Mirror-glossy crystal (R=0.06-0.13) with subtle dielectric sparkle
    rgh = np.clip(0.065 + (1.0 - facet_ridge) * 0.065 + groove * 0.08, 0.05, 0.22).astype(np.float32)
    met = np.clip(0.08 + sparkle * 0.14, 0.04, 0.26).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.0, periodic=True)


def gen_emerald_block(size: int) -> PBRMaterial:
    seed = seed_for("emerald_block")
    u, v = uv_grid(size)
    # Regal emerald-cut octagonal stepped gemstone facets!
    ax = np.abs(u - 0.5)
    ay = np.abs(v - 0.5)
    oct_d = np.maximum(np.maximum(ax, ay), (ax + ay) * 0.7071)

    # Stepped concentric emerald-cut terraces
    step1 = smoothstep(0.47, 0.44, oct_d)
    step2 = smoothstep(0.35, 0.31, oct_d)
    step3 = smoothstep(0.22, 0.18, oct_d)
    ridge1 = 1.0 - smoothstep(0.008, 0.022, np.abs(oct_d - 0.44))
    ridge2 = 1.0 - smoothstep(0.008, 0.022, np.abs(oct_d - 0.31))
    ridge3 = 1.0 - smoothstep(0.008, 0.022, np.abs(oct_d - 0.18))
    # Corner miter facet lines
    miter = 1.0 - smoothstep(0.006, 0.018, np.abs(ax - ay))
    inclusions = domain_warp_fbm(size, period=7, octaves=4, warp_period=4, warp_amp=0.10, seed=seed)

    # Subtle directional facet shading (top-left bright, bottom-right deep rich green, all symmetric)
    facet_tone = np.clip(
        0.24 + 0.18 * step1 + 0.18 * step2 + 0.22 * step3
        + 0.16 * (inclusions - 0.5) + 0.16 * np.maximum.reduce([ridge1, ridge2, ridge3]),
        0.0, 1.0,
    )
    height = np.clip(0.24 + 0.22 * step1 + 0.24 * step2 + 0.22 * step3 - 0.08 * miter * (1.0 - step3), 0.05, 1.0).astype(np.float32)

    alb = color_ramp(
        facet_tone,
        [
            (0.00, (12, 84, 34)),
            (0.25, (22, 138, 52)),
            (0.54, (36, 192, 78)),
            (0.82, (88, 232, 128)),
            (1.00, (176, 254, 198)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.16, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.20)
    alb = vibrant_harmonize(alb, saturation=1.12, contrast=1.06)

    rgh = np.clip(0.08 + 0.07 * (1.0 - step2) + 0.05 * (1.0 - inclusions), 0.06, 0.22).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.06, emissive=0.0, roughness=rgh, normal_strength=3.0, periodic=True)


def gen_lapis_block(size: int) -> PBRMaterial:
    seed = seed_for("lapis_block")
    u, v = uv_grid(size)
    # Deep royal ultramarine lazurite veined with calcite wisps & metallic golden pyrite flecks!
    swirl = domain_warp_fbm(size, period=6, octaves=5, warp_period=4, warp_amp=0.16, seed=seed, warp_levels=2)
    calcite_raw = ridged_fbm(size, period=7, octaves=4, seed=seed + 19)
    calcite = smoothstep(0.74, 0.94, calcite_raw * 0.7 + swirl * 0.35)
    pyrite_vor = voronoi(size, cells=24, jitter=0.92, seed=seed + 43)
    pyrite = np.where(pyrite_vor.cell_id > 0.84, smoothstep(0.24, 0.06, pyrite_vor.f1), 0.0)
    frame_m, fh, groove = frame_bevel(u, v, border=0.055, bevel=0.025)

    height = np.clip(0.55 + (swirl - 0.5) * 0.18 + (fh - 0.5) * 0.28 + pyrite * 0.14 - groove * 0.18, 0.06, 1.0).astype(np.float32)
    alb = color_ramp(
        np.clip(0.45 + (swirl - 0.5) * 0.65, 0.0, 1.0),
        [
            (0.00, (14, 30, 88)),
            (0.30, (24, 52, 134)),
            (0.62, (34, 78, 174)),
            (0.88, (54, 108, 206)),
            (1.00, (86, 142, 230)),
        ],
        smooth=True,
    )
    # Subtle pale blue-white calcite streaks
    alb = blend_rgb(alb, np.full_like(alb, (162, 188, 232)), calcite * 0.38)
    # Gleaming metallic golden pyrite flecks!
    pyrite_col = lerp_rgb((196, 152, 42), (255, 224, 102), pyrite)
    alb = blend_rgb(alb, pyrite_col, smoothstep(0.25, 0.75, pyrite))
    alb = apply_cavity_ao(alb, height, strength=0.18, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.12)
    alb = vibrant_harmonize(alb, saturation=1.12, contrast=1.05)

    met = np.clip(smoothstep(0.30, 0.75, pyrite) * 0.92, 0.0, 0.94).astype(np.float32)
    rgh = lerp(np.clip(0.38 + (1.0 - swirl) * 0.16 + calcite * 0.14, 0.28, 0.66), np.float32(0.18), smoothstep(0.30, 0.75, pyrite))
    return PBRMaterial(albedo=alb, height=height, metallic=met, emissive=0.0, roughness=rgh, normal_strength=2.8, periodic=True)


def gen_redstone_block(size: int) -> PBRMaterial:
    seed = seed_for("redstone_block")
    u, v = uv_grid(size)
    vor = voronoi(size, cells=8, jitter=0.85, seed=seed, warp_amp=0.04, warp_period=5)
    vor2 = voronoi(size, cells=16, jitter=0.88, seed=seed + 23)
    pulse = domain_warp_fbm(size, period=5, octaves=4, warp_period=4, warp_amp=0.12, seed=seed + 47)
    frame_m, fh, groove = frame_bevel(u, v, border=0.068, bevel=0.030)

    veins = smoothstep(0.14, 0.015, vor.edge)
    sub_veins = smoothstep(0.09, 0.01, vor2.edge) * 0.55
    energy = np.clip(np.maximum(veins, sub_veins) * (0.65 + 0.35 * pulse), 0.0, 1.0)

    height = np.clip(0.62 + (fh - 0.5) * 0.36 + (vor.cell_id - 0.5) * 0.14 - veins * 0.28 - groove * 0.20, 0.06, 1.0).astype(np.float32)
    facet = np.clip(0.28 + 0.42 * vor.cell_id + 0.30 * pulse, 0.0, 1.0)
    alb = color_ramp(
        facet,
        [
            (0.00, (94, 8, 8)),
            (0.32, (148, 16, 14)),
            (0.68, (198, 28, 18)),
            (1.00, (238, 52, 28)),
        ],
        smooth=True,
    )
    glow_col = color_ramp(energy, [(0.0, (190, 22, 14)), (0.55, (255, 62, 26)), (1.0, (255, 212, 140))], smooth=True)
    alb = blend_rgb(alb, glow_col, smoothstep(0.15, 0.65, energy))
    alb = apply_cavity_ao(alb, height, strength=0.18, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.16)
    alb = vibrant_harmonize(alb, saturation=1.15, contrast=1.06)

    emissive = np.clip(0.24 + 0.68 * energy + 0.10 * pulse, 0.18, 0.96).astype(np.float32)
    rgh = np.clip(0.18 + (1.0 - vor.cell_id) * 0.14 - energy * 0.08, 0.10, 0.42).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=emissive, roughness=rgh, normal_strength=3.2, periodic=True)


def gen_coal_block(size: int) -> PBRMaterial:
    seed = seed_for("coal_block")
    # Fractured anthracite coal chunks with conchoidal vitreous cleavage faces
    vor = voronoi(size, cells=8, jitter=0.90, seed=seed, warp_amp=0.04, warp_period=5)
    vor2 = voronoi(size, cells=18, jitter=0.88, seed=seed + 19)
    cleave = ridged_fbm(size, period=12, octaves=4, seed=seed + 41)
    dust = fbm(size, period=20, octaves=4, seed=seed + 67)

    seam = 1.0 - smoothstep(0.0, 0.10, vor.edge)
    sub_seam = 1.0 - smoothstep(0.0, 0.08, vor2.edge)
    height = np.clip(0.68 - 0.36 * seam - 0.14 * sub_seam + (vor.cell_id - 0.5) * 0.18 + (cleave - 0.5) * 0.16, 0.04, 1.0).astype(np.float32)

    field = np.clip(0.32 * vor.cell_id + 0.38 * cleave + 0.30 * dust - 0.35 * seam, 0.0, 1.0)
    alb = color_ramp(
        field,
        [
            (0.00, (6, 6, 8)),
            (0.30, (16, 16, 20)),
            (0.62, (28, 29, 34)),
            (0.86, (44, 46, 52)),
            (1.00, (64, 68, 76)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.28, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.032, brush_amp=0.015, height_amp=0.025, seed=seed + 91)

    # Anthracite has glossy vitreous cleavage facets amidst matte soot crevices
    rgh = np.clip(0.46 + 0.36 * seam + 0.14 * (1.0 - cleave), 0.34, 0.94).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.6, periodic=True)


def _amethyst_core(size: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Faceted crystalline violet quartz mosaic (returns alb, height, rough, subsurface)."""
    vor = voronoi(size, cells=7, jitter=0.82, seed=seed)
    vor2 = voronoi(size, cells=15, jitter=0.85, seed=seed + 19)
    internal = domain_warp_fbm(size, period=6, octaves=4, warp_period=4, warp_amp=0.12, seed=seed + 41)

    facet_edge = 1.0 - smoothstep(0.0, 0.11, vor.edge)
    sub_edge = 1.0 - smoothstep(0.0, 0.09, vor2.edge)
    # Angled crystalline planes
    crystal_h = np.clip(0.76 - 0.36 * vor.f1 - 0.18 * facet_edge - 0.08 * sub_edge + (vor.cell_id - 0.5) * 0.14, 0.08, 1.0).astype(np.float32)

    field = np.clip(0.32 * vor.cell_id + 0.34 * (1.0 - vor.f1) + 0.24 * internal + 0.18 * facet_edge, 0.0, 1.0)
    alb = color_ramp(
        field,
        [
            (0.00, (68, 42, 118)),
            (0.28, (108, 72, 172)),
            (0.58, (148, 104, 214)),
            (0.84, (198, 152, 246)),
            (1.00, (248, 216, 255)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, crystal_h, strength=0.16, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, crystal_h, strength=0.22)
    alb = vibrant_harmonize(alb, saturation=1.12, contrast=1.06)

    rgh = np.clip(0.11 + 0.12 * facet_edge + 0.06 * (1.0 - internal), 0.08, 0.32).astype(np.float32)
    sub = np.clip(0.36 + 0.22 * (1.0 - vor.f1), 0.22, 0.62).astype(np.float32)
    return alb, crystal_h, rgh, sub


def gen_amethyst_block(size: int) -> PBRMaterial:
    alb, h, rgh, sub = _amethyst_core(size, seed_for("amethyst_block"))
    return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, subsurface=sub, normal_strength=3.2, periodic=True)


def gen_budding_amethyst(size: int) -> PBRMaterial:
    seed = seed_for("budding_amethyst")
    u, v = uv_grid(size)
    alb, h, rgh, sub = _amethyst_core(size, seed)

    # Glowing crystalline X-fissure bud nodes (iconic budding amethyst cross-cracks!)
    d1 = sdf_segment(u, v, 0.14, 0.14, 0.86, 0.86)
    d2 = sdf_segment(u, v, 0.86, 0.14, 0.14, 0.86)
    w_jit = (fbm(size, period=10, octaves=3, seed=seed + 77) - 0.5) * 0.032
    x_dist = np.minimum(d1, d2) + w_jit
    x_groove = 1.0 - smoothstep(0.014, 0.048, np.abs(x_dist))
    x_core = 1.0 - smoothstep(0.004, 0.022, np.abs(x_dist))
    # Dark framing halo around X-fissure
    x_halo = (1.0 - smoothstep(0.04, 0.085, np.abs(x_dist))) * (1.0 - x_groove)

    alb = blend_rgb(alb, np.full_like(alb, (46, 22, 86)), x_halo * 0.65)
    bud_col = color_ramp(
        np.clip(x_groove * 0.6 + x_core * 0.6, 0.0, 1.0),
        [(0.0, (132, 68, 210)), (0.55, (216, 146, 255)), (1.0, (255, 236, 255))],
        smooth=True,
    )
    alb = blend_rgb(alb, bud_col, x_groove * 0.90)
    h = np.clip(h - 0.18 * x_halo + 0.14 * x_core, 0.05, 1.0).astype(np.float32)
    emi = np.clip(0.55 * x_groove + 0.35 * x_core, 0.0, 0.90).astype(np.float32)
    sub = np.clip(sub + 0.18 * x_groove, 0.20, 0.72).astype(np.float32)
    return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=emi, roughness=rgh, subsurface=sub, normal_strength=3.4, periodic=True)


def gen_amethyst_cluster(size: int) -> PBRMaterial:
    seed = seed_for("amethyst_cluster")
    u, v = uv_grid(size)
    alpha_u8, guide_rgb = vanilla_cutout_mask("textures/blocks/amethyst_cluster.png", size, smooth_sigma=1.4, threshold=0.45)
    solid = alpha_u8 > 127
    dist_in = ndimage.distance_transform_edt(solid).astype(np.float32)

    # Crisp faceted spire ridges oriented vertically + luminous glowing crystal tips!
    spire_facets = voronoi(size, cells=(10, 5), jitter=0.65, seed=seed)
    c_ridge = smoothstep(0.0, max(12.0, size * 0.055), dist_in)
    # Bright luminous crystal tips near top (v small) and outer spires
    tip_glow = smoothstep(0.78, 0.16, v) * smoothstep(0.20, 0.85, c_ridge + 0.35)
    height = np.clip(0.25 + 0.55 * c_ridge + 0.18 * (1.0 - spire_facets.f1), 0.0, 1.0).astype(np.float32)

    field = np.clip(0.22 + 0.42 * tip_glow + 0.24 * (1.0 - spire_facets.f1) + 0.16 * spire_facets.cell_id, 0.0, 1.0)
    alb = color_ramp(
        field,
        [
            (0.00, (66, 36, 118)),
            (0.28, (118, 72, 186)),
            (0.56, (168, 114, 232)),
            (0.80, (226, 174, 252)),
            (1.00, (255, 232, 255)),
        ],
        smooth=True,
    )
    # Blend subtle vanilla brightness modulation so the 3 spire planes pop cleanly
    g_lum = guide_rgb.astype(np.float32).mean(axis=-1) / 255.0
    alb = np.clip(alb.astype(np.float32) * (0.78 + 0.42 * g_lum[..., None]), 0, 255).astype(np.uint8)
    alb = apply_edge_highlight(alb, height, strength=0.22, periodic=False)

    emi = np.clip(smoothstep(0.45, 0.92, tip_glow) * 0.72 + smoothstep(0.75, 0.98, g_lum) * 0.22, 0.0, 0.88).astype(np.float32)
    rgh = np.clip(0.10 + 0.12 * (1.0 - c_ridge), 0.08, 0.28).astype(np.float32)
    sub = np.clip(0.42 + 0.24 * tip_glow, 0.30, 0.68).astype(np.float32)
    mat = PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=emi, roughness=rgh, subsurface=sub, normal_strength=3.6, periodic=False)
    return apply_uv_mask(mat, alpha_u8, bleed_rgb=True)


def gen_netherite_block(size: int) -> PBRMaterial:
    seed = seed_for("netherite_block")
    u, v = uv_grid(size)
    # Dark forged damascus-grained obsidian-titanium alloy tiles with chamfered seams
    mg = masonry_grid(size, rows=2, cols=2, stagger=0.5, mortar_width=0.048, bevel_width=0.085, seed=seed)
    damascus = domain_warp_fbm(size, period=8, octaves=5, warp_period=4, warp_amp=0.18, seed=seed + 17, mode="ridged", warp_levels=2)
    brush = anisotropic_grain(size, direction="horizontal", freq_along=5, freq_across=54, warp_amp=0.018, octaves=4, seed=seed + 41)
    hammer = voronoi(size, cells=14, jitter=0.9, seed=seed + 67)

    height = np.clip(mg.height * 0.72 + 0.16 * damascus + 0.08 * brush + 0.04 * hammer.f1, 0.04, 1.0).astype(np.float32)
    field = np.clip(0.30 + 0.34 * damascus + 0.20 * brush + 0.16 * mg.brick_id - 0.32 * mg.mortar_mask, 0.0, 1.0)
    alb = color_ramp(
        field,
        [
            (0.00, (24, 21, 24)),
            (0.28, (46, 41, 45)),
            (0.56, (68, 62, 67)),
            (0.82, (92, 85, 92)),
            (1.00, (124, 114, 122)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.18)

    met = np.clip(0.92 - mg.mortar_mask * 0.35 - (1.0 - damascus) * 0.06, 0.45, 0.96).astype(np.float32)
    rgh = np.clip(0.26 + 0.12 * (1.0 - brush) + 0.28 * mg.mortar_mask, 0.18, 0.68).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=True)


def gen_obsidian(size: int, crying: bool = False) -> PBRMaterial:
    name = "crying_obsidian" if crying else "obsidian"
    alb, h, rgh, emi = synth_obsidian_base(size, seed_for(name), crying=crying)
    return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=emi, roughness=rgh, normal_strength=3.4, periodic=True)


def gen_prismarine_bricks(size: int) -> PBRMaterial:
    seed = seed_for("prismarine_bricks")
    mg = masonry_grid(size, rows=4, cols=2, stagger=0.5, mortar_width=0.055, bevel_width=0.085, warp_amp=0.006, seed=seed)
    irid = domain_warp_fbm(size, period=6, octaves=5, warp_period=4, warp_amp=0.14, seed=seed + 19)
    scale = voronoi(size, cells=18, jitter=0.85, seed=seed + 43)

    height = np.clip(mg.height * 0.78 + irid * 0.14 + (1.0 - scale.f1) * 0.08, 0.04, 1.0).astype(np.float32)
    field = np.clip(0.22 + 0.34 * mg.brick_id + 0.32 * irid + 0.14 * (1.0 - scale.f1) - 0.38 * mg.mortar_mask, 0.0, 1.0)
    alb = color_ramp(
        field,
        [
            (0.00, (32, 76, 68)),
            (0.26, (56, 128, 114)),
            (0.55, (86, 168, 154)),
            (0.82, (118, 198, 186)),
            (1.00, (158, 226, 214)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.16)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.022, brush_amp=0.015, height_amp=0.018, seed=seed + 71)
    alb = vibrant_harmonize(alb, saturation=1.10, contrast=1.04)

    # Wet iridescent sea-stone sheen
    rgh = np.clip(0.24 + 0.16 * (1.0 - irid) + 0.26 * mg.mortar_mask, 0.18, 0.68).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=True)


def gen_prismarine_dark(size: int) -> PBRMaterial:
    seed = seed_for("prismarine_dark")
    # Deep sea-emerald geometric 4x4 waffle/diamond-grid prismarine tiles
    mg = masonry_grid(size, rows=4, cols=4, stagger=0.0, mortar_width=0.085, bevel_width=0.12, seed=seed)
    irid = domain_warp_fbm(size, period=6, octaves=5, warp_period=4, warp_amp=0.12, seed=seed + 23)
    fine = fbm(size, period=18, octaves=4, seed=seed + 53)

    height = np.clip(mg.height * 0.78 + irid * 0.14 + fine * 0.08, 0.04, 1.0).astype(np.float32)
    field = np.clip(0.22 + 0.36 * irid + 0.28 * mg.brick_id + 0.14 * fine - 0.42 * mg.mortar_mask, 0.0, 1.0)
    alb = color_ramp(
        field,
        [
            (0.00, (18, 36, 32)),
            (0.28, (34, 66, 56)),
            (0.58, (50, 96, 82)),
            (0.84, (72, 134, 112)),
            (1.00, (104, 168, 144)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.24, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.16)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.02, brush_amp=0.014, height_amp=0.018, seed=seed + 79)

    rgh = np.clip(0.22 + 0.14 * (1.0 - irid) + 0.28 * mg.mortar_mask, 0.16, 0.66).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=True)


def gen_glowstone(size: int) -> PBRMaterial:
    seed = seed_for("glowstone")
    # Crystalline amber-honeycomb mineral nuggets glowing brightly inside sintered bronze matrix!
    vor1 = voronoi(size, cells=7, jitter=0.88, seed=seed, warp_amp=0.04, warp_period=5)
    vor2 = voronoi(size, cells=14, jitter=0.86, seed=seed + 19, warp_amp=0.03, warp_period=8)
    crackle = ridged_fbm(size, period=12, octaves=4, seed=seed + 41)

    matrix = 1.0 - smoothstep(0.02, 0.16, vor1.edge)
    sub_web = (1.0 - smoothstep(0.015, 0.11, vor2.edge)) * 0.55
    crystal_core = smoothstep(0.58, 0.05, vor1.f1) * (1.0 - matrix * 0.85)
    glow_field = np.clip(crystal_core * (0.72 + 0.28 * vor1.cell_id) + (1.0 - matrix) * 0.28 - sub_web * 0.35, 0.0, 1.0)

    height = np.clip(0.32 + 0.48 * (1.0 - matrix) + 0.14 * crystal_core + 0.08 * crackle - 0.12 * sub_web, 0.04, 1.0).astype(np.float32)
    alb = color_ramp(
        glow_field,
        [
            (0.00, (74, 42, 18)),
            (0.22, (124, 78, 32)),
            (0.48, (198, 138, 52)),
            (0.74, (248, 206, 108)),
            (1.00, (255, 248, 214)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.20, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb = vibrant_harmonize(alb, saturation=1.12, contrast=1.05)

    emissive = np.clip(smoothstep(0.18, 0.82, glow_field) * 0.96, 0.0, 0.98).astype(np.float32)
    rgh = lerp(np.float32(0.76), np.float32(0.16), smoothstep(0.20, 0.72, glow_field))
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=emissive, roughness=rgh, normal_strength=3.4, periodic=True)


# ---------- Registry Dispatcher ----------

def build_copper_precious_registry() -> Dict[str, callable]:
    reg: Dict[str, callable] = {}

    for stage, cfg in _COPPER_STAGES.items():
        p = cfg["prefix"]
        base_block = "copper_block" if stage == "fresh" else f"{p}copper"
        forms = [
            (base_block, "copper_block" if stage == "fresh" else "copper"),
            (f"{p}cut_copper", "cut_copper"),
            (f"{p}chiseled_copper", "chiseled_copper"),
            (f"{p}copper_grate", "copper_grate"),
            (f"{p}copper_bulb", "copper_bulb"),
            (f"{p}copper_bulb_lit", "copper_bulb_lit"),
            (f"{p}copper_bulb_powered", "copper_bulb_powered"),
            (f"{p}copper_bulb_lit_powered", "copper_bulb_lit_powered"),
            (f"{p}copper_door_top", "copper_door_top"),
            (f"{p}copper_door_bottom", "copper_door_bottom"),
            (f"{p}copper_trapdoor", "copper_trapdoor"),
        ]
        for tex_id, form_key in forms:
            vrel = f"textures/blocks/{tex_id}.png"
            reg[tex_id] = (lambda st, fk, vr: lambda s: gen_copper_variant(st, fk, s, vr))(stage, form_key, vrel)

    reg.update({
        "iron_block": gen_iron_block,
        "gold_block": gen_gold_block,
        "diamond_block": gen_diamond_block,
        "emerald_block": gen_emerald_block,
        "lapis_block": gen_lapis_block,
        "redstone_block": gen_redstone_block,
        "coal_block": gen_coal_block,
        "amethyst_block": gen_amethyst_block,
        "budding_amethyst": gen_budding_amethyst,
        "amethyst_cluster": gen_amethyst_cluster,
        "netherite_block": gen_netherite_block,
        "obsidian": lambda s: gen_obsidian(s, crying=False),
        "crying_obsidian": lambda s: gen_obsidian(s, crying=True),
        "prismarine_bricks": gen_prismarine_bricks,
        "prismarine_dark": gen_prismarine_dark,
        "glowstone": gen_glowstone,
    })
    return reg
