"""
nether_end.py - Bespoke illustrated-HD PBR generators for:
  - Nether Overhaul Blocks (34): netherrack, soul_sand, soul_soil, basalt (5),
    blackstone (7 incl. gilded_blackstone), shroomlight, nether bricks (4),
    crimson/warped nylium (4), wart blocks (2), Nether cutout flora (8).
  - End Dimension & Froglights (19): end_stone, end_bricks, purpur (3),
    chorus (3), dragon_egg, end_rod, endframe (3), froglights (6).
Total: 53 textures.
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
    hex_honeycomb_grid,
    lerp,
    lerp_rgb,
    rect_mask,
    sdf_rounded_box,
    sdf_segment,
    seed_for,
    synth_end_stone_base,
    synth_netherrack_base,
    uv_grid,
    vanilla_cutout_mask,
    vanilla_ref_rgba,
)


# ---------- 1. Nether Rock, Soil & Basalt (8) ----------

def gen_netherrack(size: int) -> PBRMaterial:
    alb, h, rgh, emi = synth_netherrack_base(size, seed_for("netherrack"))
    return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=emi, roughness=rgh, normal_strength=3.8, periodic=True)


def gen_soul_sand(size: int) -> PBRMaterial:
    seed = seed_for("soul_sand")
    u, v = uv_grid(size)
    swirl = domain_warp_fbm(size, period=5, octaves=5, warp_period=3, warp_amp=0.22, seed=seed, warp_levels=2)
    ridges = ridged_fbm(size, period=7, octaves=4, seed=seed + 11)
    grit = value_fbm(size, period=48, octaves=4, seed=seed + 19)

    # Large haunting carved tormented spectral visages filling the block toroidally!
    face_centers = [(0.26, 0.27, 0.24), (0.76, 0.34, 0.22), (0.48, 0.79, 0.25)]
    cavity = np.zeros((size, size), dtype=np.float32)
    brow_ridge = np.zeros((size, size), dtype=np.float32)
    for fx, fy, rad in face_centers:
        du = ((u - fx + 0.5) % 1.0) - 0.5
        dv = ((v - fy + 0.5) % 1.0) - 0.5
        du_w = du + (swirl - 0.5) * 0.075
        dv_w = dv + (swirl - 0.5) * 0.075
        # Cheekbone / brow swelling around the carved visage
        face_halo = np.sqrt((du_w / (rad * 0.82)) ** 2 + (dv_w / (rad * 0.92)) ** 2)
        brow_ridge = np.maximum(brow_ridge, smoothstep(1.15, 0.45, face_halo))
        # Deep hollow eyes (slightly tilted inward for anguished look)
        el = np.sqrt(((du_w + rad * 0.30) / (rad * 0.20)) ** 2 + ((dv_w + rad * 0.22) / (rad * 0.24)) ** 2)
        er = np.sqrt(((du_w - rad * 0.30) / (rad * 0.20)) ** 2 + ((dv_w + rad * 0.22) / (rad * 0.24)) ** 2)
        # Elongated gaping wailing mouth
        mth = np.sqrt((du_w / (rad * 0.26)) ** 2 + ((dv_w - rad * 0.32) / (rad * 0.36)) ** 2)
        eyes = np.maximum(smoothstep(1.15, 0.20, el), smoothstep(1.15, 0.20, er))
        mouth = smoothstep(1.15, 0.18, mth)
        cavity = np.maximum(cavity, np.maximum(eyes, mouth))

    height = np.clip(
        0.48 + 0.16 * brow_ridge + (swirl - 0.5) * 0.32 + (ridges - 0.5) * 0.16 + (grit - 0.5) * 0.10 - cavity * 0.54,
        0.03, 1.0,
    ).astype(np.float32)
    field = np.clip(
        0.44 + 0.14 * brow_ridge + (swirl - 0.5) * 0.44 + (ridges - 0.5) * 0.22 + (grit - 0.5) * 0.14 - cavity * 0.58,
        0.0, 1.0,
    )
    alb = color_ramp(
        field,
        [
            (0.00, (18, 13, 11)),
            (0.24, (42, 31, 25)),
            (0.52, (72, 54, 43)),
            (0.78, (104, 80, 64)),
            (1.00, (136, 108, 88)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.34, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.042, brush_amp=0.025, height_amp=0.030, seed=seed + 67)

    # Subtle haunted spectral cyan whisper deep inside wailing sockets (atmospheric, never garish!)
    soul_glint = smoothstep(0.70, 0.98, cavity) * (0.35 + 0.65 * swirl)
    alb = blend_rgb(alb, np.full_like(alb, (36, 152, 174)), soul_glint * 0.34)
    emissive = (soul_glint * 0.16).astype(np.float32)
    rough = np.clip(0.84 + cavity * 0.12 - soul_glint * 0.20, 0.60, 0.96).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=emissive, roughness=rough, normal_strength=3.8, periodic=True)


def gen_soul_soil(size: int) -> PBRMaterial:
    seed = seed_for("soul_soil")
    # Swirling dark ashen-peat volcanic furrows
    swirl = domain_warp_fbm(size, period=6, octaves=5, warp_period=3, warp_amp=0.22, seed=seed, warp_levels=2)
    ridges = ridged_fbm(size, period=8, octaves=4, seed=seed + 23)
    grit = value_fbm(size, period=40, octaves=3, seed=seed + 53)

    height = np.clip(0.42 + 0.34 * swirl + 0.18 * ridges + (grit - 0.5) * 0.10, 0.06, 1.0).astype(np.float32)
    field = np.clip(0.45 * swirl + 0.35 * ridges + 0.20 * grit, 0.0, 1.0)
    alb = color_ramp(
        field,
        [
            (0.00, (28, 22, 19)),
            (0.28, (54, 42, 35)),
            (0.58, (78, 60, 49)),
            (0.84, (102, 80, 66)),
            (1.00, (128, 104, 88)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.26, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.11)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.032, brush_amp=0.022, height_amp=0.025, seed=seed + 79)
    rough = np.clip(0.84 + (1.0 - ridges) * 0.10, 0.74, 0.96).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=3.3, periodic=True)


def gen_basalt(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)

    basalt_stops = [
        (0.00, (30, 31, 38)),
        (0.26, (52, 53, 62)),
        (0.55, (78, 79, 86)),
        (0.82, (104, 105, 110)),
        (1.00, (134, 136, 142)),
    ]

    if name == "basalt_side":
        # Rough vertical hexagonal volcanic columns with craggy striations
        cols = anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=18, warp_amp=0.022, octaves=5, seed=seed)
        vor = voronoi(size, cells=(8, 3), jitter=0.65, seed=seed + 19, warp_amp=0.02, warp_period=4)
        fissure = 1.0 - smoothstep(0.0, 0.10, vor.edge)
        height = np.clip(0.58 + (cols - 0.5) * 0.34 - fissure * 0.38 + (vor.cell_id - 0.5) * 0.14, 0.04, 1.0).astype(np.float32)
        field = np.clip(0.45 * cols + 0.35 * height + 0.20 * vor.cell_id, 0.0, 1.0)
        rough = np.clip(0.72 + fissure * 0.18 + (1.0 - cols) * 0.10, 0.56, 0.94).astype(np.float32)
        nstr = 3.8
    elif name == "basalt_top":
        # Hexagonal columnar volcanic rock cap!
        edge_d, ctr_d, cid = hex_honeycomb_grid(size, cols=4, warp_amp=0.015, seed=seed)
        grain = fbm(size, period=16, octaves=4, seed=seed + 29)
        crack = 1.0 - smoothstep(0.0, 0.14, edge_d)
        height = np.clip(0.72 - 0.45 * crack + (cid - 0.5) * 0.14 + (grain - 0.5) * 0.12, 0.05, 1.0).astype(np.float32)
        field = np.clip(0.42 + 0.28 * cid + 0.22 * grain - 0.38 * crack + 0.16 * smoothstep(0.18, 0.06, edge_d) * (1.0 - crack), 0.0, 1.0)
        rough = np.clip(0.70 + crack * 0.20, 0.56, 0.94).astype(np.float32)
        nstr = 3.6
    elif name == "polished_basalt_side":
        # Sleek vertically fluted satin-honed volcanic basalt
        flutes = 6.0
        wave = 0.5 + 0.5 * np.cos(u * flutes * 2.0 * np.pi)
        grain = anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=36, warp_amp=0.012, octaves=4, seed=seed)
        height = np.clip(0.42 + 0.38 * wave + (grain - 0.5) * 0.12, 0.08, 1.0).astype(np.float32)
        field = np.clip(0.32 + 0.40 * wave + 0.28 * grain, 0.0, 1.0)
        rough = np.clip(0.32 + (1.0 - wave) * 0.14 + (1.0 - grain) * 0.08, 0.22, 0.56).astype(np.float32)
        nstr = 3.0
    elif name == "polished_basalt_top":
        # Honed concentric square/hexagonal polished basalt cap
        d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        g1 = 1.0 - smoothstep(0.008, 0.025, np.abs(d - 0.40))
        g2 = 1.0 - smoothstep(0.008, 0.025, np.abs(d - 0.22))
        outer = 1.0 - smoothstep(0.0, 0.020, 0.5 - d)
        grain = domain_warp_fbm(size, period=8, octaves=4, warp_period=4, warp_amp=0.08, seed=seed)
        recess = np.clip(np.maximum.reduce([g1, g2, outer * 0.7]), 0.0, 1.0)
        height = np.clip(0.74 - 0.36 * recess + (grain - 0.5) * 0.12, 0.10, 1.0).astype(np.float32)
        field = np.clip(0.48 + (grain - 0.5) * 0.34 + 0.14 * smoothstep(0.22, 0.18, d) - 0.35 * recess, 0.0, 1.0)
        rough = np.clip(0.30 + recess * 0.24 + (1.0 - grain) * 0.08, 0.22, 0.62).astype(np.float32)
        nstr = 3.0
    else:  # smooth_basalt
        swirl = domain_warp_fbm(size, period=5, octaves=5, warp_period=3, warp_amp=0.20, seed=seed, warp_levels=2)
        bands = 0.5 + 0.5 * np.sin((swirl * 5.0) * np.pi)
        height = np.clip(0.46 + 0.24 * swirl + 0.18 * bands, 0.08, 1.0).astype(np.float32)
        field = np.clip(0.35 * swirl + 0.45 * bands + 0.20 * height, 0.0, 1.0)
        rough = np.clip(0.38 + (1.0 - bands) * 0.16, 0.26, 0.62).astype(np.float32)
        nstr = 2.6

    alb = color_ramp(field, basalt_stops, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.24, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.024, brush_amp=0.016, brush_direction="vertical" if "side" in name else "horizontal", height_amp=0.018, seed=seed + 83)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=nstr, periodic=True)


# ---------- 2. Blackstone Family (7, incl. Gilded Blackstone!) ----------

def _blackstone_surface(size: int, seed: int, polished: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vor = voronoi(size, cells=6 if not polished else 9, jitter=0.90, seed=seed, warp_amp=0.04 if not polished else 0.02, warp_period=5)
    swirl = domain_warp_fbm(size, period=8, octaves=5, warp_period=4, warp_amp=0.10, seed=seed + 17)
    seam = 1.0 - smoothstep(0.0, 0.10 if not polished else 0.04, vor.edge)
    height = np.clip(0.66 - (0.34 if not polished else 0.10) * seam + (swirl - 0.5) * 0.18 + (vor.cell_id - 0.5) * 0.14, 0.05, 1.0).astype(np.float32)
    field = np.clip(0.32 * vor.cell_id + 0.42 * swirl + 0.26 * height - (0.32 if not polished else 0.12) * seam, 0.0, 1.0)
    stops = [
        (0.00, (14, 11, 15)),
        (0.28, (28, 23, 30)),
        (0.56, (44, 38, 48)),
        (0.84, (64, 58, 72)),
        (1.00, (88, 82, 98)),
    ]
    alb = color_ramp(field, stops, smooth=True)
    rough = np.clip((0.36 if polished else 0.68) + seam * 0.20 + (1.0 - swirl) * 0.10, 0.26, 0.94).astype(np.float32)
    return alb, height, rough, seam


def gen_blackstone(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)

    if name in ("blackstone", "blackstone_top"):
        alb, h, rgh, _ = _blackstone_surface(size, seed, polished=False)
        alb = apply_cavity_ao(alb, h, strength=0.28, warm_shadow_shift=False)
        alb = apply_edge_highlight(alb, h, strength=0.14)
        alb, h = add_micro_detail(alb, h, speckle_amp=0.03, brush_amp=0.015, height_amp=0.022, seed=seed + 61)
        return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.6, periodic=True)

    if name == "polished_blackstone":
        alb, h, rgh, _ = _blackstone_surface(size, seed, polished=True)
        _, fh, groove = frame_bevel(u, v, border=0.065, bevel=0.030)
        h = np.clip(h * 0.45 + fh * 0.55 - groove * 0.18, 0.06, 1.0).astype(np.float32)
        alb = apply_cavity_ao(alb, h, strength=0.20, warm_shadow_shift=False)
        alb = apply_edge_highlight(alb, h, strength=0.16)
        return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=2.8, periodic=True)

    if name in ("polished_blackstone_bricks", "cracked_polished_blackstone_bricks"):
        alb, bh, rgh, _ = _blackstone_surface(size, seed_for("polished_blackstone_bricks"), polished=True)
        mg = masonry_grid(size, rows=2, cols=2, stagger=0.5, mortar_width=0.048, bevel_width=0.078, warp_amp=0.005, seed=seed_for("polished_blackstone_bricks") + 7)
        h = np.clip(mg.height * 0.78 + bh * 0.22, 0.05, 1.0).astype(np.float32)
        alb = blend_rgb(alb, np.full_like(alb, (16, 12, 18)), mg.mortar_mask * 0.85)
        rgh = lerp(rgh, np.float32(0.84), mg.mortar_mask)
        if name == "cracked_polished_blackstone_bricks":
            cv = voronoi(size, cells=5, jitter=0.92, seed=seed + 19, warp_amp=0.05, warp_period=5)
            cz = smoothstep(0.30, 0.72, fbm(size, period=4, octaves=3, seed=seed + 41))
            cr = smoothstep(0.062, 0.008, cv.edge) * np.clip(cz * 1.2, 0.25, 1.0)
            h = np.clip(h - 0.52 * cr, 0.02, 1.0).astype(np.float32)
            alb = blend_rgb(alb, np.full_like(alb, (10, 8, 12)), cr * 0.90)
            rgh = np.clip(rgh + cr * 0.25, 0.28, 0.96).astype(np.float32)
        alb = apply_cavity_ao(alb, h, strength=0.24, warm_shadow_shift=False)
        alb = apply_edge_highlight(alb, h, strength=0.16)
        return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.5, periodic=True)

    if name == "chiseled_polished_blackstone":
        # Iconic Piglin Snout relief carved into polished dark blackstone!
        alb, bh, rgh, _ = _blackstone_surface(size, seed, polished=True)
        d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        outer_frame = 1.0 - smoothstep(0.010, 0.028, np.abs(d - 0.42))
        # Snout oval-box in center
        snout = 1.0 - smoothstep(-0.015, 0.015, sdf_rounded_box(u, v, 0.5, 0.52, 0.24, 0.16, 0.04))
        snout_rim = np.clip(snout * (1.0 - snout) * 4.0, 0.0, 1.0)
        # Two vertical nostrils inside snout
        n1 = 1.0 - smoothstep(-0.010, 0.010, sdf_rounded_box(u, v, 0.39, 0.52, 0.045, 0.09, 0.015))
        n2 = 1.0 - smoothstep(-0.010, 0.010, sdf_rounded_box(u, v, 0.61, 0.52, 0.045, 0.09, 0.015))
        # Fierce brow & tusks
        brow = 1.0 - smoothstep(-0.012, 0.012, sdf_rounded_box(u, v, 0.5, 0.24, 0.30, 0.045, 0.015))
        tusk_l = 1.0 - smoothstep(-0.010, 0.010, sdf_rounded_box(u, v, 0.22, 0.66, 0.045, 0.12, 0.015))
        tusk_r = 1.0 - smoothstep(-0.010, 0.010, sdf_rounded_box(u, v, 0.78, 0.66, 0.045, 0.12, 0.015))
        nostrils = np.maximum(n1, n2)
        raised = np.clip(np.maximum.reduce([snout * 0.9, brow * 0.75, tusk_l * 0.85, tusk_r * 0.85]), 0.0, 1.0)
        h = np.clip(0.46 + 0.36 * raised - 0.42 * nostrils - 0.32 * outer_frame + (bh - 0.5) * 0.18, 0.05, 1.0).astype(np.float32)
        alb = blend_rgb(alb, np.full_like(alb, (12, 9, 14)), np.clip(nostrils * 0.9 + outer_frame * 0.75, 0.0, 1.0))
        alb = blend_rgb(alb, np.full_like(alb, (84, 78, 92)), raised * 0.30)
        alb = apply_cavity_ao(alb, h, strength=0.26, warm_shadow_shift=False)
        alb = apply_edge_highlight(alb, h, strength=0.18)
        return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.8, periodic=True)

    # gilded_blackstone: volcanic blackstone inlaid with gleaming metallic gold nuggets & veins!
    alb, bh, rgh, seam = _blackstone_surface(size, seed, polished=False)
    nug_vor = voronoi(size, cells=9, jitter=0.92, seed=seed + 29, warp_amp=0.045, warp_period=6)
    vein_n = ridged_fbm(size, period=9, octaves=4, seed=seed + 53)
    # Gold chunks & veins nestled into ~24% of cells/seams
    gold_nug = np.where(nug_vor.cell_id > 0.72, smoothstep(0.42, 0.18, nug_vor.f1), 0.0)
    gold_vein = smoothstep(0.76, 0.92, vein_n) * smoothstep(0.45, 0.75, fbm(size, period=5, octaves=3, seed=seed + 77)) * 0.9
    gold_mask = smoothstep(0.28, 0.55, np.maximum(gold_nug, gold_vein))
    gold_shimmer = fbm(size, period=20, octaves=4, seed=seed + 101)
    gold_alb = color_ramp(
        np.clip(0.35 + 0.45 * gold_shimmer + 0.25 * gold_mask, 0.0, 1.0),
        [
            (0.00, (166, 108, 16)),
            (0.32, (224, 166, 36)),
            (0.68, (254, 214, 68)),
            (1.00, (255, 246, 162)),
        ],
        smooth=True,
    )
    alb = blend_rgb(alb, gold_alb, gold_mask)
    h = np.clip(bh + gold_mask * 0.18, 0.04, 1.0).astype(np.float32)
    alb = apply_cavity_ao(alb, h, strength=0.26, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, h, strength=0.16)
    met = (gold_mask * 0.96).astype(np.float32)
    rgh = lerp(rgh, np.clip(0.16 + (1.0 - gold_shimmer) * 0.10, 0.12, 0.30), gold_mask)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.6, periodic=True)


# ---------- 3. Nether Bricks & Shroomlight (5) ----------

def gen_nether_brick(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    is_red = ("red_nether" in name)
    is_cracked = ("cracked" in name)
    is_chiseled = ("chiseled" in name)

    if is_chiseled:
        u, v = uv_grid(size)
        d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        g1 = 1.0 - smoothstep(0.010, 0.028, np.abs(d - 0.42))
        g2 = 1.0 - smoothstep(0.010, 0.028, np.abs(d - 0.26))
        # Ornate Nether skull-arch / diamond centerpiece
        dia = np.abs(u - 0.5) + np.abs(v - 0.5)
        g3 = 1.0 - smoothstep(0.010, 0.026, np.abs(dia - 0.18))
        outer = 1.0 - smoothstep(0.0, 0.022, 0.5 - d)
        mortar = np.clip(np.maximum.reduce([g1, g2, g3, outer * 0.8]), 0.0, 1.0)
        base_h = np.clip(0.74 - 0.48 * mortar + 0.10 * smoothstep(0.18, 0.14, dia), 0.08, 1.0)
        brick_id = np.full((size, size), 0.5, dtype=np.float32)
    else:
        mg = masonry_grid(size, rows=4, cols=2, stagger=0.5, mortar_width=0.085, bevel_width=0.095, warp_amp=0.007, seed=seed)
        base_h = np.clip(0.14 + 0.80 * mg.height, 0.04, 1.0)
        mortar = mg.mortar_mask
        brick_id = mg.brick_id

    grain = domain_warp_fbm(size, period=10, octaves=5, warp_period=5, warp_amp=0.08, seed=seed + 19)
    soot = fbm(size, period=18, octaves=4, seed=seed + 41)
    height = np.clip(base_h * 0.82 + grain * 0.12 + soot * 0.06, 0.04, 1.0).astype(np.float32)

    field = np.clip(0.24 + 0.36 * brick_id + 0.28 * grain + 0.12 * soot - 0.48 * mortar, 0.0, 1.0)
    if is_red:
        stops = [
            (0.00, (24, 4, 6)),
            (0.26, (56, 8, 12)),
            (0.55, (92, 16, 20)),
            (0.82, (124, 28, 30)),
            (1.00, (152, 46, 44)),
        ]
    else:
        stops = [
            (0.00, (16, 8, 11)),
            (0.26, (34, 17, 22)),
            (0.55, (52, 26, 32)),
            (0.82, (70, 38, 46)),
            (1.00, (92, 54, 64)),
        ]
    alb = color_ramp(field, stops, smooth=True)
    if is_cracked:
        cv = voronoi(size, cells=5, jitter=0.92, seed=seed + 71, warp_amp=0.05, warp_period=5)
        cr = smoothstep(0.065, 0.008, cv.edge) * np.clip(smoothstep(0.25, 0.72, fbm(size, period=4, octaves=3, seed=seed + 97)) * 1.25, 0.25, 1.0)
        height = np.clip(height - 0.54 * cr, 0.02, 1.0).astype(np.float32)
        alb = blend_rgb(alb, np.full_like(alb, (10, 4, 6)), cr * 0.90)

    alb = apply_cavity_ao(alb, height, strength=0.26, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.03, brush_amp=0.016, height_amp=0.022, seed=seed + 113)
    rough = np.clip(0.62 + mortar * 0.24 + (1.0 - grain) * 0.12, 0.48, 0.94).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=3.6, periodic=True)


def gen_shroomlight(size: int) -> PBRMaterial:
    seed = seed_for("shroomlight")
    # Warm golden-orange bioluminescent fungal lantern with organic cellular light pores!
    vor1 = voronoi(size, cells=7, jitter=0.86, seed=seed, warp_amp=0.05, warp_period=5)
    vor2 = voronoi(size, cells=16, jitter=0.88, seed=seed + 23, warp_amp=0.035, warp_period=8)
    organic = domain_warp_fbm(size, period=6, octaves=4, warp_period=4, warp_amp=0.14, seed=seed + 47)

    ribs = 1.0 - smoothstep(0.02, 0.16, vor1.edge)
    pores = smoothstep(0.55, 0.06, vor1.f1) * (1.0 - ribs * 0.7)
    sub_pores = smoothstep(0.45, 0.06, vor2.f1) * 0.45
    glow = np.clip(pores * 0.85 + sub_pores * 0.35 + (organic - 0.5) * 0.20, 0.0, 1.0)

    height = np.clip(0.35 + 0.42 * pores + 0.16 * (1.0 - ribs) + 0.10 * organic, 0.05, 1.0).astype(np.float32)
    alb = color_ramp(
        np.clip(glow * 0.85 + (1.0 - ribs) * 0.22, 0.0, 1.0),
        [
            (0.00, (148, 42, 8)),
            (0.25, (212, 84, 16)),
            (0.52, (250, 146, 46)),
            (0.78, (255, 206, 118)),
            (1.00, (255, 246, 212)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.18, warm_shadow_shift=True)
    alb = vibrant_harmonize(alb, saturation=1.14, contrast=1.05)

    emissive = np.clip(0.32 + 0.66 * glow, 0.22, 0.98).astype(np.float32)
    rough = np.clip(0.42 + ribs * 0.28 - pores * 0.18, 0.22, 0.78).astype(np.float32)
    sub = np.clip(0.42 + 0.28 * glow, 0.30, 0.72).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=emissive, roughness=rough, subsurface=sub, normal_strength=3.2, periodic=True)


# ---------- 4. Nylium, Wart Blocks & Nether Cutout Flora (14, MERS) ----------

def _fungal_carpet(size: int, seed: int, warped: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lush alien fungal mycelium carpet (returns alb, height, rough, subsurface)."""
    swirl = domain_warp_fbm(size, period=7, octaves=5, warp_period=4, warp_amp=0.14, seed=seed)
    tufts = voronoi(size, cells=14, jitter=0.90, seed=seed + 19, warp_amp=0.035, warp_period=7)
    fine = fbm(size, period=26, octaves=4, seed=seed + 43)

    domes = smoothstep(0.65, 0.10, tufts.f1)
    height = np.clip(0.38 + 0.32 * domes + 0.20 * swirl + 0.10 * fine, 0.05, 1.0).astype(np.float32)
    field = np.clip(0.35 * domes + 0.35 * swirl + 0.20 * tufts.cell_id + 0.10 * fine, 0.0, 1.0)
    if warped:
        stops = [
            (0.00, (14, 62, 60)),
            (0.28, (22, 108, 96)),
            (0.58, (34, 152, 134)),
            (0.84, (78, 194, 168)),
            (1.00, (132, 228, 202)),
        ]
    else:
        stops = [
            (0.00, (74, 10, 18)),
            (0.28, (124, 22, 32)),
            (0.58, (166, 38, 46)),
            (0.84, (202, 68, 68)),
            (1.00, (230, 108, 96)),
        ]
    alb = color_ramp(field, stops, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.22)
    alb = apply_edge_highlight(alb, height, strength=0.12)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.03, brush_amp=0.02, height_amp=0.024, seed=seed + 71)
    alb = vibrant_harmonize(alb, saturation=1.12, contrast=1.04)
    rough = np.clip(0.74 + (1.0 - domes) * 0.16, 0.62, 0.92).astype(np.float32)
    sub = np.clip(0.30 + 0.24 * domes, 0.22, 0.56).astype(np.float32)
    return alb, height, rough, sub


def gen_nylium(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    warped = ("warped" in name)
    if name.endswith("_top"):
        alb, h, rgh, sub = _fungal_carpet(size, seed, warped=warped)
        return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, subsurface=sub, normal_strength=3.4, periodic=True)

    # _side: lush alien fungal carpet draping organically over craggy netherrack!
    u, v = uv_grid(size)
    nr_alb, nr_h, nr_rgh, nr_emi = synth_netherrack_base(size, seed_for("netherrack"))
    fg_alb, fg_h, fg_rgh, fg_sub = _fungal_carpet(size, seed, warped=warped)

    drip_wave = fbm(size, period=(6, 2), octaves=4, seed=seed + 109)
    drip_fine = fbm(size, period=(16, 4), octaves=3, seed=seed + 131)
    cutoff = 0.24 + (drip_wave - 0.5) * 0.22 + (drip_fine - 0.5) * 0.08
    # Wrap-friendly lip: solid at very top (v near 0), organic scalloped drips down to ~0.35
    lip = 1.0 - smoothstep(-0.035, 0.035, v - cutoff)

    alb = blend_rgb(nr_alb, fg_alb, lip)
    h = lerp(nr_h, np.clip(fg_h * 0.85 + 0.15, 0.0, 1.0), lip)
    rgh = lerp(nr_rgh, fg_rgh, lip)
    emi = (nr_emi * (1.0 - lip)).astype(np.float32)
    sub = (fg_sub * lip).astype(np.float32)
    return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=emi, roughness=rgh, subsurface=sub, normal_strength=3.6, periodic=True)


def gen_wart_block(warped: bool, size: int) -> PBRMaterial:
    name = "warped_wart_block" if warped else "nether_wart_block"
    seed = seed_for(name)
    # Plump organic bulbous fungal spore-cap clusters
    v1 = voronoi(size, cells=7, jitter=0.90, seed=seed, warp_amp=0.05, warp_period=5)
    v2 = voronoi(size, cells=16, jitter=0.88, seed=seed + 23, warp_amp=0.03, warp_period=8)
    skin = fbm(size, period=20, octaves=4, seed=seed + 53)

    lobes = smoothstep(0.70, 0.08, v1.f1)
    bumps = smoothstep(0.55, 0.08, v2.f1)
    crev = 1.0 - smoothstep(0.0, 0.14, v1.edge)
    height = np.clip(0.24 + 0.52 * lobes + 0.16 * bumps - 0.18 * crev + (skin - 0.5) * 0.08, 0.04, 1.0).astype(np.float32)

    field = np.clip(0.45 * lobes + 0.25 * v1.cell_id + 0.20 * bumps + 0.10 * skin - 0.30 * crev, 0.0, 1.0)
    if warped:
        stops = [
            (0.00, (10, 58, 66)),
            (0.28, (18, 102, 108)),
            (0.58, (24, 142, 146)),
            (0.84, (54, 184, 180)),
            (1.00, (112, 224, 214)),
        ]
    else:
        stops = [
            (0.00, (66, 4, 8)),
            (0.28, (112, 10, 16)),
            (0.58, (152, 22, 26)),
            (0.84, (192, 48, 42)),
            (1.00, (226, 86, 68)),
        ]
    alb = color_ramp(field, stops, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.26)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.028, brush_amp=0.018, height_amp=0.022, seed=seed + 89)
    alb = vibrant_harmonize(alb, saturation=1.14, contrast=1.05)

    rough = np.clip(0.58 + crev * 0.26 + (1.0 - lobes) * 0.12, 0.44, 0.90).astype(np.float32)
    sub = np.clip(0.32 + 0.30 * lobes, 0.22, 0.64).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, subsurface=sub, normal_strength=3.6, periodic=True)


def gen_nether_cutout_flora(name: str, size: int) -> PBRMaterial:
    """Bespoke organic illustrated-HD PBR for all 8 Nether cutout plants (fungi, roots, weeping/twisting vines)."""
    seed = seed_for(name)
    vrel = f"textures/blocks/{name}.png"
    alpha_u8, guide_rgb = vanilla_cutout_mask(vrel, size, smooth_sigma=1.5, threshold=0.45)
    solid = alpha_u8 > 127
    dist_in = ndimage.distance_transform_edt(solid).astype(np.float32)
    thick_px = max(8.0, size * 0.032)
    round_h = smoothstep(0.0, thick_px, dist_in)

    # Organic fibrous stem & petal/cap texture modulated over vanilla color guide!
    fiber = anisotropic_grain(size, direction="vertical", freq_along=6, freq_across=36, warp_amp=0.035, octaves=4, seed=seed)
    organic = domain_warp_fbm(size, period=12, octaves=4, warp_period=6, warp_amp=0.10, seed=seed + 19)
    spots = voronoi(size, cells=18, jitter=0.88, seed=seed + 43)

    height = np.clip(0.22 + 0.56 * round_h + (fiber - 0.5) * 0.16 + (organic - 0.5) * 0.12, 0.0, 1.0).astype(np.float32)
    # Enrich vanilla colors cleanly into crisp painterly illustrated botanical detail
    base_f = guide_rgb.astype(np.float32)
    mod = 0.84 + 0.22 * fiber + 0.18 * (organic - 0.5) + 0.12 * (round_h - 0.5)
    alb = np.clip(np.rint(base_f * mod[..., None]), 0, 255).astype(np.uint8)

    # Extra bioluminescent / speckled cap detail on crimson & warped fungi
    if "fungus" in name:
        warped = ("warped" in name)
        spot_m = np.where(spots.cell_id > 0.65, smoothstep(0.26, 0.08, spots.f1), 0.0) * smoothstep(0.3, 0.7, round_h)
        spot_col = (242, 168, 72) if warped else (255, 178, 96)
        alb = blend_rgb(alb, np.full_like(alb, spot_col), spot_m * 0.55)

    alb = apply_cavity_ao(alb, height, strength=0.18, periodic=False)
    alb = apply_edge_highlight(alb, height, strength=0.14, periodic=False)
    alb = vibrant_harmonize(alb, saturation=1.18, contrast=1.06)

    rough = np.clip(0.64 + (1.0 - round_h) * 0.18 + (1.0 - fiber) * 0.08, 0.48, 0.88).astype(np.float32)
    sub = np.clip(0.36 + 0.26 * round_h, 0.24, 0.66).astype(np.float32)
    mat = PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rough, subsurface=sub, normal_strength=3.2, periodic=False)
    return apply_uv_mask(mat, alpha_u8, bleed_rgb=True)


# ---------- 5. End Dimension Overhaul Blocks (13) ----------

def gen_end_stone(size: int) -> PBRMaterial:
    alb, h, rgh = synth_end_stone_base(size, seed_for("end_stone"))
    return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.5, periodic=True)


def gen_end_bricks(size: int) -> PBRMaterial:
    seed = seed_for("end_bricks")
    es_alb, es_h, es_rgh = synth_end_stone_base(size, seed)
    mg = masonry_grid(size, rows=2, cols=2, stagger=0.5, mortar_width=0.048, bevel_width=0.075, warp_amp=0.005, seed=seed + 13)

    height = np.clip(mg.height * 0.76 + es_h * 0.24, 0.05, 1.0).astype(np.float32)
    shift = ((mg.brick_id - 0.5) * 18.0)[..., None]
    alb = np.clip(es_alb.astype(np.float32) + shift, 0, 255).astype(np.uint8)
    alb = blend_rgb(alb, np.full_like(alb, (148, 146, 102)), mg.mortar_mask * 0.85)
    alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    rgh = lerp(np.clip(es_rgh - 0.08, 0.45, 0.85), np.float32(0.86), mg.mortar_mask)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=True)


def gen_purpur(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    marble = domain_warp_fbm(size, period=6, octaves=5, warp_period=4, warp_amp=0.12, seed=seed)
    sheen = ridged_fbm(size, period=10, octaves=4, seed=seed + 23)

    if name == "purpur_block":
        mg = masonry_grid(size, rows=2, cols=2, stagger=0.0, mortar_width=0.052, bevel_width=0.085, seed=seed + 7)
        base_h = np.clip(0.18 + 0.76 * mg.height, 0.05, 1.0)
        seam = mg.mortar_mask
        tile_var = (mg.brick_id - 0.5) * 0.14
    elif name == "purpur_pillar":
        # Fluted royal lavender chorus column
        flutes = 4.0
        wave = 0.5 + 0.5 * np.cos(u * flutes * 2.0 * np.pi)
        cap_groove = 1.0 - smoothstep(0.015, 0.045, np.minimum(v, 1.0 - v))
        base_h = np.clip(0.36 + 0.48 * wave - 0.24 * cap_groove, 0.06, 1.0)
        seam = np.clip((1.0 - wave) * 0.45 + cap_groove * 0.8, 0.0, 1.0)
        tile_var = np.float32(0.0)
    else:  # purpur_pillar_top
        d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        g1 = 1.0 - smoothstep(0.010, 0.028, np.abs(d - 0.36))
        g2 = 1.0 - smoothstep(0.010, 0.028, np.abs(d - 0.18))
        outer = 1.0 - smoothstep(0.0, 0.022, 0.5 - d)
        seam = np.clip(np.maximum.reduce([g1, g2, outer * 0.8]), 0.0, 1.0)
        base_h = np.clip(0.76 - 0.44 * seam, 0.08, 1.0)
        tile_var = smoothstep(0.18, 0.15, d) * 0.10

    height = np.clip(base_h * 0.82 + marble * 0.12 + sheen * 0.06, 0.05, 1.0).astype(np.float32)
    field = np.clip(0.42 + (marble - 0.5) * 0.34 + (sheen - 0.5) * 0.18 + tile_var - seam * 0.38, 0.0, 1.0)
    alb = color_ramp(
        field,
        [
            (0.00, (98, 62, 104)),
            (0.28, (142, 96, 146)),
            (0.56, (176, 128, 178)),
            (0.84, (204, 162, 206)),
            (1.00, (232, 202, 234)),
        ],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.20, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.16)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.018, brush_amp=0.015, height_amp=0.014, seed=seed + 67)
    alb = vibrant_harmonize(alb, saturation=1.10, contrast=1.04)

    # Subtle metallic-luster violet seams & sleek honed chorus stone!
    met = np.clip(seam * 0.32, 0.0, 0.35).astype(np.float32)
    rgh = np.clip(0.32 + (1.0 - marble) * 0.12 + seam * 0.16, 0.22, 0.62).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.0, periodic=True)


def gen_chorus(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    # Alien indigo-purple scaled organic tendrils
    vor = voronoi(size, cells=9, jitter=0.84, seed=seed, warp_amp=0.04, warp_period=6)
    swirl = domain_warp_fbm(size, period=8, octaves=4, warp_period=4, warp_amp=0.12, seed=seed + 23)
    scale_seam = 1.0 - smoothstep(0.0, 0.12, vor.edge)
    height = np.clip(0.68 - 0.36 * scale_seam + (1.0 - vor.f1) * 0.18 + (swirl - 0.5) * 0.12, 0.06, 1.0).astype(np.float32)

    field = np.clip(0.28 + 0.32 * (1.0 - vor.f1) + 0.24 * swirl + 0.16 * vor.cell_id - 0.34 * scale_seam, 0.0, 1.0)
    alb = color_ramp(
        field,
        [
            (0.00, (38, 18, 44)),
            (0.28, (68, 36, 74)),
            (0.58, (98, 58, 104)),
            (0.84, (132, 88, 138)),
            (1.00, (168, 124, 174)),
        ],
        smooth=True,
    )
    emi = np.zeros((size, size), dtype=np.float32)
    sub = np.clip(0.24 + 0.18 * (1.0 - scale_seam), 0.16, 0.45).astype(np.float32)

    if name == "chorus_flower":
        # Radiant alabaster-violet glowing petal rosette in the center!
        r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
        ang = np.arctan2(v - 0.5, u - 0.5)
        petals = 0.28 + 0.065 * np.cos(ang * 4.0)
        bloom = 1.0 - smoothstep(-0.05, 0.05, r - petals)
        core = 1.0 - smoothstep(0.04, 0.18, r)
        petal_col = color_ramp(
            np.clip(0.30 + 0.50 * core + 0.20 * bloom, 0.0, 1.0),
            [
                (0.0, (168, 128, 188)),
                (0.45, (226, 206, 240)),
                (0.80, (248, 242, 254)),
                (1.0, (255, 255, 255)),
            ],
            smooth=True,
        )
        alb = blend_rgb(alb, petal_col, bloom)
        height = np.clip(height + 0.22 * bloom + 0.12 * core, 0.0, 1.0).astype(np.float32)
        emi = np.clip(bloom * 0.58 + core * 0.36, 0.0, 0.94).astype(np.float32)
        sub = np.clip(sub + bloom * 0.32, 0.18, 0.76).astype(np.float32)
    elif name == "chorus_flower_dead":
        # Withered darkened geometric rosette bud
        r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
        ang = np.arctan2(v - 0.5, u - 0.5)
        petals = 0.26 + 0.05 * np.cos(ang * 4.0)
        wither = 1.0 - smoothstep(-0.04, 0.04, r - petals)
        alb = blend_rgb(alb, np.full_like(alb, (48, 26, 54)), wither * 0.72)
        height = np.clip(height - 0.14 * wither, 0.04, 1.0).astype(np.float32)

    alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    rgh = np.clip(0.62 + scale_seam * 0.22 - emi * 0.35, 0.20, 0.88).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=emi, roughness=rgh, subsurface=sub, normal_strength=3.4, periodic=True)


def gen_dragon_egg(size: int) -> PBRMaterial:
    seed = seed_for("dragon_egg")
    # Obsidian-purple overlapping dragon scale micro-texture with mystic violet emissive spots & rims!
    vor = voronoi(size, cells=14, jitter=0.72, seed=seed, warp_amp=0.025, warp_period=6)
    vor_spot = voronoi(size, cells=7, jitter=0.88, seed=seed + 31)
    sheen = domain_warp_fbm(size, period=8, octaves=4, warp_period=4, warp_amp=0.10, seed=seed + 59)

    scale_ridge = 1.0 - smoothstep(0.0, 0.12, vor.edge)
    scale_dome = smoothstep(0.65, 0.05, vor.f1)
    height = np.clip(0.32 + 0.52 * scale_dome - 0.24 * scale_ridge + (sheen - 0.5) * 0.08, 0.04, 1.0).astype(np.float32)

    # Obsidian-violet scale body
    alb = color_ramp(
        np.clip(0.24 + 0.42 * scale_dome + 0.22 * sheen + 0.12 * vor.cell_id, 0.0, 1.0),
        [
            (0.00, (5, 4, 9)),
            (0.30, (12, 9, 20)),
            (0.62, (24, 16, 38)),
            (0.88, (44, 24, 68)),
            (1.00, (68, 36, 102)),
        ],
        smooth=True,
    )
    # Iconic mystic lavender-magenta glowing spots & subtle glowing scale-rim energy!
    spots = np.where(vor_spot.cell_id > 0.56, smoothstep(0.32, 0.10, vor_spot.f1), 0.0)
    rim_glint = scale_ridge * smoothstep(0.55, 0.88, sheen) * 0.45
    mystic = np.clip(np.maximum(spots * 0.92, rim_glint), 0.0, 1.0)
    mystic_col = color_ramp(mystic, [(0.0, (48, 16, 86)), (0.55, (148, 54, 218)), (1.0, (226, 138, 255))], smooth=True)
    alb = blend_rgb(alb, mystic_col, smoothstep(0.15, 0.72, mystic) * 0.85)
    alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.16)

    emi = np.clip(mystic * 0.62, 0.0, 0.68).astype(np.float32)
    rgh = np.clip(0.20 + scale_ridge * 0.24 - mystic * 0.08, 0.12, 0.52).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=emi, roughness=rgh, normal_strength=3.6, periodic=True)


def gen_end_rod(size: int) -> PBRMaterial:
    seed = seed_for("end_rod")
    u, v = uv_grid(size)
    # STRICT vanilla UV atlas cutout:
    #   x in [0, 2/16), y in [0, 15/16) -> glowing alabaster shaft!
    #   x in [2/16, 4/16), y in [0, 2/16) -> glowing top cap!
    #   x in [2/16, 6/16), y in [2/16, 8/16) -> purpur metallic base pedestal!
    alpha_u8, _ = vanilla_cutout_mask("textures/blocks/end_rod.png", size, smooth_sigma=0.0)
    shaft_mask = ((u < 2.0 / 16.0) & (v < 15.0 / 16.0)) | ((u >= 2.0 / 16.0) & (u < 4.0 / 16.0) & (v < 2.0 / 16.0))
    base_mask = (u >= 2.0 / 16.0) & (u < 6.0 / 16.0) & (v >= 2.0 / 16.0) & (v < 8.0 / 16.0)

    # Cylindrical glowing shaft profile across [0, 2/16)
    shaft_u = np.clip(u / (2.0 / 16.0), 0.0, 1.0)
    cyl = np.sin(np.pi * shaft_u)
    shimmer = fbm(size, period=12, octaves=3, seed=seed)

    beam_alb = color_ramp(
        np.clip(0.45 + 0.45 * cyl + (shimmer - 0.5) * 0.12, 0.0, 1.0),
        [
            (0.0, (218, 204, 232)),
            (0.4, (242, 234, 250)),
            (0.8, (254, 250, 255)),
            (1.0, (255, 255, 255)),
        ],
        smooth=True,
    )
    # Brushed purpur-bronze metallic pedestal base
    bu = np.clip((u - 2.0 / 16.0) / (4.0 / 16.0), 0.0, 1.0)
    bv = np.clip((v - 2.0 / 16.0) / (6.0 / 16.0), 0.0, 1.0)
    b_edge = np.minimum(np.minimum(bu, 1.0 - bu), np.minimum(bv, 1.0 - bv))
    b_bevel = smoothstep(0.0, 0.18, b_edge)
    base_alb = color_ramp(
        np.clip(0.32 + 0.48 * b_bevel + (shimmer - 0.5) * 0.16, 0.0, 1.0),
        [
            (0.0, (78, 56, 86)),
            (0.45, (132, 102, 138)),
            (0.85, (176, 146, 182)),
            (1.0, (212, 186, 218)),
        ],
        smooth=True,
    )

    alb = np.where(base_mask[..., None], base_alb, beam_alb)
    height = np.where(shaft_mask, 0.40 + 0.55 * cyl, np.where(base_mask, 0.30 + 0.55 * b_bevel, 0.5)).astype(np.float32)
    met = np.where(base_mask, np.float32(0.76), np.float32(0.0)).astype(np.float32)
    emi = np.where(shaft_mask, np.clip(0.82 + 0.16 * cyl, 0.78, 0.98), np.float32(0.0)).astype(np.float32)
    rgh = np.where(base_mask, np.float32(0.28), np.float32(0.12)).astype(np.float32)

    mat = PBRMaterial(albedo=alb, height=height, metallic=met, emissive=emi, roughness=rgh, normal_strength=2.6, periodic=False)
    return apply_uv_mask(mat, alpha_u8, bleed_rgb=True)


def gen_endframe(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    es_alb, es_h, es_rgh = synth_end_stone_base(size, seed_for("end_stone"))
    teal_grain = domain_warp_fbm(size, period=10, octaves=4, warp_period=5, warp_amp=0.10, seed=seed + 19)
    teal_alb = color_ramp(
        teal_grain,
        [
            (0.00, (16, 52, 48)),
            (0.32, (32, 92, 84)),
            (0.65, (56, 132, 118)),
            (1.00, (96, 174, 156)),
        ],
        smooth=True,
    )
    gold_trim_alb = color_ramp(teal_grain, [(0.0, (148, 128, 72)), (0.5, (198, 178, 108)), (1.0, (238, 224, 156))], smooth=True)

    if name == "endframe_top":
        d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        # Ornate carved emerald-teal bezel surrounding recessed ancient rune socket
        outer_rim = smoothstep(0.43, 0.45, d)
        bezel = smoothstep(0.25, 0.27, d) * (1.0 - outer_rim)
        gold_inlay = (1.0 - smoothstep(0.008, 0.020, np.abs(d - 0.27))) + (1.0 - smoothstep(0.008, 0.020, np.abs(d - 0.43)))
        gold_inlay = np.clip(gold_inlay, 0.0, 1.0)
        # Recessed dark inner eye socket
        socket = 1.0 - smoothstep(0.23, 0.26, d)
        alb = blend_rgb(es_alb, teal_alb, bezel)
        alb = blend_rgb(alb, np.full_like(alb, (16, 36, 36)), socket * 0.85)
        alb = blend_rgb(alb, gold_trim_alb, gold_inlay * 0.88)
        h = np.clip(es_h * 0.4 + 0.52 * bezel + 0.40 * outer_rim - 0.28 * socket + 0.14 * gold_inlay, 0.04, 1.0).astype(np.float32)
        alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=False)
        alb = apply_edge_highlight(alb, h, strength=0.14)
        met = (gold_inlay * 0.72).astype(np.float32)
        rgh = lerp(np.clip(es_rgh, 0.45, 0.85), np.float32(0.32), np.clip(bezel * 0.7 + gold_inlay, 0.0, 1.0))
        return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=True)

    if name == "endframe_side":
        # Exact vanilla UV rows: visible height is y in [3/16, 16/16) (top 3 rows unused; filled cleanly for opaque mode!)
        # Ornate emerald-teal draped cornice in rows [3/16, 10/16) over ancient End stone base [10/16, 16/16)
        drape_v = 0.62 - 0.12 * np.cos((u - 0.5) * 2.0 * np.pi)
        drape = 1.0 - smoothstep(-0.03, 0.03, v - drape_v)
        # Gold trim ribbon at cornice base & top lip (y=3/16)
        gold_lip = (1.0 - smoothstep(0.008, 0.022, np.abs(v - drape_v))) + (1.0 - smoothstep(0.008, 0.024, np.abs(v - 3.5 / 16.0)))
        gold_lip = np.clip(gold_lip, 0.0, 1.0)
        # Subtle recessed emerald medallion on side
        med = 1.0 - smoothstep(-0.015, 0.015, sdf_rounded_box(u, v, 0.5, 0.40, 0.26, 0.10, 0.03))
        alb = blend_rgb(es_alb, teal_alb, drape)
        alb = blend_rgb(alb, np.full_like(alb, (18, 48, 46)), med * 0.45)
        alb = blend_rgb(alb, gold_trim_alb, gold_lip * 0.85)
        h = np.clip(es_h * 0.55 + 0.26 * drape - 0.14 * med + 0.16 * gold_lip, 0.05, 1.0).astype(np.float32)
        alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=False)
        alb = apply_edge_highlight(alb, h, strength=0.14)
        met = (gold_lip * 0.72).astype(np.float32)
        rgh = lerp(es_rgh, np.float32(0.32), np.clip(drape * 0.7 + gold_lip, 0.0, 1.0))
        return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=True)

    # endframe_eye: UV box x in [4/16, 12/16), y in [0, 12/16)
    #   rows [0, 4/16): dark emerald-obsidian side bands
    #   rows [4/16, 12/16): top face with hypnotic glowing emerald-cyan Ender Eye & vertical slit pupil!
    cx, cy = 0.5, 0.5  # center of [4/16, 12/16) x [4/16, 12/16) is (0.5, 0.5)!
    r = np.sqrt((u - cx) ** 2 + (v - cy) ** 2)
    iris = 1.0 - smoothstep(0.14, 0.22, r)
    iris_ring = smoothstep(0.05, 0.11, r) * (1.0 - smoothstep(0.15, 0.21, r))
    pupil = 1.0 - smoothstep(-0.012, 0.012, sdf_rounded_box(u, v, cx, cy, 0.028, 0.125, 0.014))

    swirl = domain_warp_fbm(size, period=12, octaves=4, warp_period=6, warp_amp=0.14, seed=seed + 37)
    orb_alb = color_ramp(
        np.clip(0.30 + 0.50 * swirl + 0.25 * iris, 0.0, 1.0),
        [
            (0.00, (6, 28, 30)),
            (0.35, (18, 72, 68)),
            (0.70, (44, 152, 124)),
            (1.00, (112, 232, 184)),
        ],
        smooth=True,
    )
    glow_iris_col = color_ramp(
        np.clip(iris_ring + 0.35 * swirl, 0.0, 1.0),
        [(0.0, (24, 132, 108)), (0.5, (72, 238, 178)), (1.0, (206, 255, 228))],
        smooth=True,
    )
    alb = blend_rgb(orb_alb, glow_iris_col, iris_ring * 0.92)
    alb = blend_rgb(alb, np.full_like(alb, (4, 8, 12)), pupil * 0.96)
    h = np.clip(0.45 + 0.38 * iris - 0.18 * pupil + (swirl - 0.5) * 0.10, 0.05, 1.0).astype(np.float32)
    emi = np.clip(iris_ring * 0.94 * (1.0 - pupil) + iris * 0.28 * (1.0 - pupil), 0.0, 0.96).astype(np.float32)
    rgh = np.clip(0.10 + (1.0 - iris) * 0.16, 0.06, 0.35).astype(np.float32)
    return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=emi, roughness=rgh, normal_strength=2.8, periodic=False)


# ---------- 6. Froglights (6, MERS, Emissive) ----------

_FROGLIGHT_PALETTES = {
    "ochre": [
        (0.00, (194, 148, 72)),
        (0.30, (232, 198, 118)),
        (0.62, (250, 236, 178)),
        (0.86, (255, 250, 220)),
        (1.00, (255, 255, 244)),
    ],
    "pearlescent": [
        (0.00, (166, 128, 178)),
        (0.30, (214, 178, 222)),
        (0.62, (242, 222, 242)),
        (0.86, (254, 244, 252)),
        (1.00, (255, 254, 255)),
    ],
    "verdant": [
        (0.00, (108, 172, 112)),
        (0.30, (158, 214, 158)),
        (0.62, (206, 240, 206)),
        (0.86, (238, 252, 238)),
        (1.00, (252, 255, 252)),
    ],
}


def gen_froglight(variant: str, is_top: bool, size: int) -> PBRMaterial:
    name = f"{variant}_froglight_{'top' if is_top else 'side'}"
    seed = seed_for(name)
    u, v = uv_grid(size)

    # Iridescent frosted crystalline pearl lantern with luminous inner core!
    pearl = domain_warp_fbm(size, period=6, octaves=4, warp_period=3, warp_amp=0.14, seed=seed)
    cells = voronoi(size, cells=10, jitter=0.82, seed=seed + 19)
    d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
    r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)

    if is_top:
        # Soft luminous central pearl rosette framed by sculpted frosted border
        core = 1.0 - smoothstep(0.12, 0.44, r)
        rim = smoothstep(0.36, 0.47, d)
        height = np.clip(0.54 + 0.24 * core + 0.14 * rim + (pearl - 0.5) * 0.14 - 0.08 * cells.f1, 0.08, 1.0).astype(np.float32)
        lum = np.clip(0.34 + 0.52 * core + 0.18 * pearl - 0.22 * rim, 0.0, 1.0)
    else:
        # Side face: soft translucent horizontal/framed frosted lantern panels with glowing heart
        frame_m, fh, groove = frame_bevel(u, v, border=0.095, bevel=0.042)
        core = 1.0 - smoothstep(0.10, 0.46, r)
        height = np.clip(0.50 + 0.28 * (fh - 0.5) * frame_m + 0.20 * core + (pearl - 0.5) * 0.12, 0.08, 1.0).astype(np.float32)
        lum = np.clip(0.30 + 0.56 * core + 0.18 * pearl - 0.28 * frame_m - 0.12 * groove, 0.0, 1.0)

    alb = color_ramp(lum, _FROGLIGHT_PALETTES[variant], smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.12, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, height, strength=0.12)
    alb = vibrant_harmonize(alb, saturation=1.10, contrast=1.03)

    emissive = np.clip(0.45 + 0.52 * lum, 0.36, 0.97).astype(np.float32)
    rough = np.clip(0.16 + 0.22 * (1.0 - lum) + 0.08 * cells.f1, 0.10, 0.46).astype(np.float32)
    sub = np.clip(0.48 + 0.26 * lum, 0.38, 0.76).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=emissive, roughness=rough, subsurface=sub, normal_strength=2.2, periodic=True)


# ---------- Registry Dispatcher ----------

def build_nether_end_registry() -> Dict[str, callable]:
    reg: Dict[str, callable] = {
        "netherrack": gen_netherrack,
        "soul_sand": gen_soul_sand,
        "soul_soil": gen_soul_soil,
        "shroomlight": gen_shroomlight,
        "nether_wart_block": lambda s: gen_wart_block(False, s),
        "warped_wart_block": lambda s: gen_wart_block(True, s),
        "end_stone": gen_end_stone,
        "end_bricks": gen_end_bricks,
        "dragon_egg": gen_dragon_egg,
        "end_rod": gen_end_rod,
    }
    for b in ("basalt_side", "basalt_top", "polished_basalt_side", "polished_basalt_top", "smooth_basalt"):
        reg[b] = (lambda n: lambda s: gen_basalt(n, s))(b)
    for bl in (
        "blackstone", "blackstone_top", "polished_blackstone",
        "polished_blackstone_bricks", "cracked_polished_blackstone_bricks",
        "chiseled_polished_blackstone", "gilded_blackstone",
    ):
        reg[bl] = (lambda n: lambda s: gen_blackstone(n, s))(bl)
    for nb in ("nether_brick", "red_nether_brick", "chiseled_nether_bricks", "cracked_nether_bricks"):
        reg[nb] = (lambda n: lambda s: gen_nether_brick(n, s))(nb)
    for ny in ("crimson_nylium_top", "crimson_nylium_side", "warped_nylium_top", "warped_nylium_side"):
        reg[ny] = (lambda n: lambda s: gen_nylium(n, s))(ny)
    for fl in (
        "crimson_fungus", "warped_fungus", "crimson_roots", "warped_roots",
        "weeping_vines", "weeping_vines_plant", "twisting_vines_base", "twisting_vines_bottom",
    ):
        reg[fl] = (lambda n: lambda s: gen_nether_cutout_flora(n, s))(fl)
    for pu in ("purpur_block", "purpur_pillar", "purpur_pillar_top"):
        reg[pu] = (lambda n: lambda s: gen_purpur(n, s))(pu)
    for ch in ("chorus_plant", "chorus_flower", "chorus_flower_dead"):
        reg[ch] = (lambda n: lambda s: gen_chorus(n, s))(ch)
    for ef in ("endframe_top", "endframe_side", "endframe_eye"):
        reg[ef] = (lambda n: lambda s: gen_endframe(n, s))(ef)
    for fg in ("ochre", "pearlescent", "verdant"):
        reg[f"{fg}_froglight_top"] = (lambda v: lambda s: gen_froglight(v, True, s))(fg)
        reg[f"{fg}_froglight_side"] = (lambda v: lambda s: gen_froglight(v, False, s))(fg)
    return reg
