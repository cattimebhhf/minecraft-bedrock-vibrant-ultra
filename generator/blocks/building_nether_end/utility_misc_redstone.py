"""
utility_misc_redstone.py - Bespoke illustrated-HD PBR generators for:
  - TNT (3): top, side (with crisp illustrated "TNT" label!), bottom
  - Sponge (2, MERS): sponge, sponge_wet
  - Bone Block (2, MERS): top, side
  - Beehive (4) & Bee Nest (5, MERS): top, side, front, front_honey, bottom
  - Beacon (1, emissive), Lodestone (2), Respawn Anchor (6: bottom + side0..4)
  - Iron Fixtures & Ladder (5, cutout): iron_bars, ladder, door_iron_lower/upper, iron_trapdoor
  - Slime, Honey & Honeycomb (5, translucent/MERS)
  - Noteblock (1), Jukebox (2), Pistons (5), Observer (5), Dispenser (1), Dropper (1)
Total: 47 textures.
"""

from __future__ import annotations

from typing import Dict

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
    masonry_grid,
    smoothstep,
    value_fbm,
    vibrant_harmonize,
    voronoi,
    weave_pattern,
)

from .common import (
    blend_rgb,
    frame_bevel,
    hex_honeycomb_grid,
    lerp,
    lerp_rgb,
    rect_mask,
    render_pixel_glyph,
    sdf_rounded_box,
    sdf_segment,
    seed_for,
    synth_iron_metal,
    synth_oak_planks,
    synth_obsidian_base,
    synth_stone_base,
    uv_grid,
    vanilla_cutout_mask,
)


# ---------- 1. TNT (3) ----------

_TNT_GLYPH = [
    "#####..#...#..#####",
    "..#....##..#....#..",
    "..#....#.#.#....#..",
    "..#....#..##....#..",
    "..#....#...#....#..",
]


def gen_tnt(face: str, size: int) -> PBRMaterial:
    seed = seed_for(f"tnt_{face}")
    u, v = uv_grid(size)
    paper_n = fbm(size, period=20, octaves=4, seed=seed)

    if face in ("top", "bottom"):
        # 4x4 grid of bundled circular crimson dynamite stick ends bound with cord!
        gu = (u * 4.0) % 1.0 - 0.5
        gv = (v * 4.0) % 1.0 - 0.5
        r = np.sqrt(gu * gu + gv * gv)
        stick = 1.0 - smoothstep(0.41, 0.48, r)
        inner_core = 1.0 - smoothstep(0.12, 0.19, r)
        ring = smoothstep(0.32, 0.37, r) * stick
        alb = color_ramp(
            np.clip(0.32 + 0.45 * stick + 0.20 * paper_n, 0.0, 1.0),
            [(0.0, (44, 14, 14)), (0.35, (124, 24, 22)), (0.72, (192, 38, 30)), (1.0, (226, 62, 48))],
            smooth=True,
        )
        # Paper-wrapped collar & fuse dots on top
        alb = blend_rgb(alb, np.full_like(alb, (218, 206, 186)), ring * 0.55)
        if face == "top":
            # Dark cord fuse tips & central tying cord
            cord = np.maximum(
                1.0 - smoothstep(0.015, 0.032, np.abs(u - 0.5)),
                1.0 - smoothstep(0.015, 0.032, np.abs(v - 0.5)),
            )
            alb = blend_rgb(alb, np.full_like(alb, (34, 30, 28)), np.clip(inner_core * 0.90 + cord * 0.72, 0.0, 1.0))
            h = np.clip(0.20 + 0.58 * stick + 0.16 * inner_core + 0.12 * cord, 0.05, 1.0).astype(np.float32)
        else:
            alb = blend_rgb(alb, np.full_like(alb, (72, 22, 20)), inner_core * 0.70)
            h = np.clip(0.22 + 0.58 * stick - 0.10 * inner_core, 0.05, 1.0).astype(np.float32)
        alb = apply_cavity_ao(alb, h, strength=0.24, warm_shadow_shift=True)
        return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=np.float32(0.72), normal_strength=3.4, periodic=True)

    # tnt_side: vertical crimson sticks + crisp off-white paper band + bold "TNT" typography!
    sticks_phase = (u * 4.0) % 1.0
    cyl = np.maximum(np.sin(np.pi * sticks_phase), 0.0) ** 0.65
    stick_alb = color_ramp(
        np.clip(0.24 + 0.56 * cyl + (paper_n - 0.5) * 0.16, 0.0, 1.0),
        [(0.0, (68, 12, 12)), (0.32, (148, 24, 22)), (0.68, (206, 38, 30)), (1.0, (238, 66, 52))],
        smooth=True,
    )
    # Dark iron/cord banding straps above & below the paper label
    strap1 = 1.0 - smoothstep(0.012, 0.024, np.abs(v - 0.27))
    strap2 = 1.0 - smoothstep(0.012, 0.024, np.abs(v - 0.73))
    band = rect_mask(u, v, 0.0, 0.28, 1.0, 0.72, 0.004)
    paper_alb = color_ramp(
        np.clip(0.55 + (paper_n - 0.5) * 0.30, 0.0, 1.0),
        [(0.0, (194, 188, 174)), (0.5, (232, 228, 218)), (1.0, (250, 248, 242))],
        smooth=True,
    )
    letters = render_pixel_glyph(_TNT_GLYPH, u, v, 0.09, 0.36, 0.91, 0.64, soft_px=0.0025)

    alb = blend_rgb(stick_alb, paper_alb, band)
    alb = blend_rgb(alb, np.full_like(alb, (24, 22, 26)), letters * 0.96)
    alb = blend_rgb(alb, np.full_like(alb, (48, 42, 38)), np.clip(np.maximum(strap1, strap2), 0.0, 1.0) * 0.85)

    h = lerp(np.clip(0.28 + 0.56 * cyl, 0.0, 1.0), np.clip(0.76 + (paper_n - 0.5) * 0.06 - letters * 0.06, 0.0, 1.0), band)
    h = np.clip(h + np.maximum(strap1, strap2) * 0.14, 0.05, 1.0).astype(np.float32)
    alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, h, strength=0.12)
    rgh = lerp(np.float32(0.54), np.float32(0.84), band)
    return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=True)


# ---------- 2. Sponge & Bone Block (4, MERS) ----------

def gen_sponge(wet: bool, size: int) -> PBRMaterial:
    name = "sponge_wet" if wet else "sponge"
    seed = seed_for(name)
    v1 = voronoi(size, cells=7, jitter=0.90, seed=seed, warp_amp=0.045, warp_period=5)
    v2 = voronoi(size, cells=16, jitter=0.90, seed=seed + 19, warp_amp=0.035, warp_period=8)
    fiber = domain_warp_fbm(size, period=18, octaves=4, warp_period=8, warp_amp=0.08, seed=seed + 43)

    # Organic porous sea-sponge holes (deep cavities + spongy yellow webbing!)
    hole1 = np.where(v1.cell_id > 0.35, smoothstep(0.36, 0.08, v1.f1), 0.0)
    hole2 = np.where(v2.cell_id > 0.42, smoothstep(0.32, 0.06, v2.f1), 0.0)
    holes = np.clip(np.maximum(hole1, hole2 * 0.72), 0.0, 1.0)

    height = np.clip(0.74 - 0.56 * holes + (fiber - 0.5) * 0.16, 0.04, 1.0).astype(np.float32)
    field = np.clip(0.62 - 0.54 * holes + (fiber - 0.5) * 0.24, 0.0, 1.0)
    if wet:
        stops = [(0.0, (68, 72, 24)), (0.30, (112, 122, 40)), (0.62, (154, 168, 56)), (0.88, (186, 198, 74)), (1.0, (212, 220, 96))]
        rgh = np.clip(0.20 + holes * 0.22 + (1.0 - fiber) * 0.10, 0.14, 0.54).astype(np.float32)
        sub = np.clip(0.36 * (1.0 - holes * 0.5), 0.14, 0.42).astype(np.float32)
    else:
        stops = [(0.0, (108, 92, 28)), (0.28, (158, 146, 48)), (0.58, (198, 192, 74)), (0.85, (226, 224, 102)), (1.0, (244, 242, 134))]
        rgh = np.clip(0.86 + holes * 0.10, 0.78, 0.96).astype(np.float32)
        sub = np.clip(0.26 * (1.0 - holes * 0.5), 0.12, 0.32).astype(np.float32)

    alb = color_ramp(field, stops, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.30, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.032, brush_amp=0.018, height_amp=0.025, seed=seed + 79)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rgh, subsurface=sub, normal_strength=3.8, periodic=True)


def gen_bone_block(is_top: bool, size: int) -> PBRMaterial:
    name = "bone_block_top" if is_top else "bone_block_side"
    seed = seed_for(name)
    u, v = uv_grid(size)

    ivory_stops = [
        (0.00, (148, 142, 122)),
        (0.28, (192, 186, 162)),
        (0.58, (222, 218, 196)),
        (0.84, (238, 234, 216)),
        (1.00, (248, 246, 232)),
    ]
    if is_top:
        # Concentric skeletal ivory cortex surrounding porous marrow center!
        r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
        warp = (fbm(size, period=6, octaves=4, seed=seed) - 0.5) * 0.08
        rw = r + warp
        marrow = 1.0 - smoothstep(0.16, 0.24, rw)
        rings = 0.5 + 0.5 * np.cos(rw * 2.0 * np.pi * 7.0)
        pores = voronoi(size, cells=22, jitter=0.9, seed=seed + 23)
        marrow_pores = marrow * smoothstep(0.32, 0.06, pores.f1)
        height = np.clip(0.68 - 0.34 * marrow - 0.22 * marrow_pores + 0.12 * rings * (1.0 - marrow), 0.06, 1.0).astype(np.float32)
        field = np.clip(0.55 + 0.25 * rings - 0.42 * marrow - 0.22 * marrow_pores, 0.0, 1.0)
    else:
        # Striated vertical skeletal ivory ridges & fine Haversian bone grooves!
        grain = anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=28, warp_amp=0.025, octaves=5, seed=seed)
        flutes = 0.5 + 0.5 * np.cos(u * 2.0 * np.pi * 4.0 + (grain - 0.5) * 0.8)
        cracks = fbm(size, period=(16, 4), octaves=4, seed=seed + 29)
        height = np.clip(0.42 + 0.32 * flutes + 0.18 * grain + (cracks - 0.5) * 0.12, 0.06, 1.0).astype(np.float32)
        field = np.clip(0.38 + 0.32 * flutes + 0.24 * grain + (cracks - 0.5) * 0.14, 0.0, 1.0)

    alb = color_ramp(field, ivory_stops, smooth=True)
    alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb, height = add_micro_detail(alb, height, speckle_amp=0.022, brush_amp=0.016, brush_direction="vertical" if not is_top else "horizontal", height_amp=0.018, seed=seed + 71)
    rgh = np.clip(0.52 + (1.0 - height) * 0.26, 0.38, 0.86).astype(np.float32)
    sub = np.clip(0.24 + 0.12 * height, 0.16, 0.40).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rgh, subsurface=sub, normal_strength=3.2, periodic=True)


# ---------- 3. Beehive (4) & Bee Nest (5) ----------

def gen_beehive_nest(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    is_nest = name.startswith("bee_nest")
    has_honey = name.endswith("_honey")
    is_front = ("front" in name)
    is_top_bot = name.endswith("_top") or name.endswith("_bottom")

    if not is_nest:
        # Crafted slatted oak carpentry beehive!
        alb, h, rgh = synth_oak_planks(size, seed, rows=4, cols=1 if not is_top_bot else 2, direction="horizontal")
        sub = np.zeros((size, size), dtype=np.float32) if has_honey else None
        if is_front:
            # Carved dark wooden entrance slots (2 tiered bee doorways!)
            s1 = rect_mask(u, v, 0.14, 0.20, 0.86, 0.36, 0.006)
            s2 = rect_mask(u, v, 0.14, 0.56, 0.86, 0.72, 0.006)
            slots = np.clip(np.maximum(s1, s2), 0.0, 1.0)
            alb = blend_rgb(alb, np.full_like(alb, (24, 16, 10)), slots * 0.94)
            h = lerp(h, np.float32(0.08), slots)
            if has_honey:
                # Glossy golden honey brimming & dripping from the hive entrance slits!
                drip_w = fbm(size, period=(10, 4), octaves=3, seed=seed + 41)
                drip1 = rect_mask(u, v, 0.16, 0.26, 0.84, 0.44, 0.015) * smoothstep(0.32, 0.62, drip_w + (0.36 - v) * 4.0)
                drip2 = rect_mask(u, v, 0.16, 0.62, 0.84, 0.82, 0.015) * smoothstep(0.32, 0.62, drip_w + (0.72 - v) * 4.0)
                honey_m = np.clip(np.maximum.reduce([slots * 0.95, drip1, drip2]), 0.0, 1.0)
                honey_alb = color_ramp(
                    np.clip(0.38 + 0.45 * drip_w + 0.17 * honey_m, 0.0, 1.0),
                    [(0.0, (176, 86, 8)), (0.45, (238, 154, 18)), (0.85, (255, 206, 62)), (1.0, (255, 238, 136))],
                    smooth=True,
                )
                alb = blend_rgb(alb, honey_alb, honey_m)
                h = lerp(h, np.float32(0.76), honey_m)
                rgh = lerp(rgh, np.float32(0.10), honey_m)
                sub = (honey_m * 0.58).astype(np.float32)
        alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=True)
        return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, subsurface=sub, normal_strength=3.2, periodic=True)

    # Wild papery layered golden-amber Bee Nest (all 5 faces use MERS!)
    nest_stops = [
        (0.00, (118, 72, 18)),
        (0.28, (176, 118, 34)),
        (0.58, (218, 162, 54)),
        (0.84, (242, 198, 86)),
        (1.00, (254, 228, 134)),
    ]
    if is_top_bot:
        # Concentric papery wild nest rings + hexagonal wax hint!
        r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
        w = (fbm(size, period=7, octaves=4, seed=seed) - 0.5) * 0.09
        rings = 0.5 + 0.5 * np.cos((r + w) * 2.0 * np.pi * 6.0)
        edge_d, _, _ = hex_honeycomb_grid(size, cols=6, warp_amp=0.012, seed=seed + 17)
        h = np.clip(0.38 + 0.34 * rings + 0.20 * smoothstep(0.0, 0.25, edge_d), 0.06, 1.0).astype(np.float32)
        field = np.clip(0.32 + 0.44 * rings + 0.24 * edge_d, 0.0, 1.0)
    else:
        # Layered horizontal papery ridges draping organically around the wild nest
        layers = anisotropic_grain(size, direction="horizontal", freq_along=4, freq_across=16, warp_amp=0.045, octaves=5, seed=seed)
        stripes = 0.5 + 0.5 * np.sin((v * 8.0 + (layers - 0.5) * 1.4) * 2.0 * np.pi)
        h = np.clip(0.35 + 0.38 * stripes + 0.22 * layers, 0.06, 1.0).astype(np.float32)
        field = np.clip(0.28 + 0.42 * stripes + 0.30 * layers, 0.0, 1.0)

    alb = color_ramp(field, nest_stops, smooth=True)
    rgh = np.clip(0.76 + (1.0 - h) * 0.14, 0.64, 0.94).astype(np.float32)
    sub = np.clip(0.28 + 0.16 * h, 0.18, 0.46).astype(np.float32)

    if is_front:
        hole = 1.0 - smoothstep(-0.015, 0.015, sdf_rounded_box(u, v, 0.5, 0.54, 0.22, 0.12, 0.06))
        alb = blend_rgb(alb, np.full_like(alb, (28, 16, 8)), hole * 0.95)
        h = lerp(h, np.float32(0.08), hole)
        if has_honey:
            drip_n = fbm(size, period=(10, 4), octaves=3, seed=seed + 61)
            drip = rect_mask(u, v, 0.22, 0.54, 0.78, 0.88, 0.02) * smoothstep(0.30, 0.62, drip_n + (0.68 - v) * 3.0)
            hm = np.clip(np.maximum(hole * 0.95, drip), 0.0, 1.0)
            h_alb = color_ramp(np.clip(0.4 + 0.45 * drip_n + 0.15 * hm, 0.0, 1.0), [(0.0, (186, 94, 10)), (0.5, (246, 166, 22)), (1.0, (255, 232, 118))], smooth=True)
            alb = blend_rgb(alb, h_alb, hm)
            h = lerp(h, np.float32(0.78), hm)
            rgh = lerp(rgh, np.float32(0.10), hm)
            sub = lerp(sub, np.float32(0.64), hm)

    alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, h, strength=0.12)
    return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, subsurface=sub, normal_strength=3.4, periodic=True)


# ---------- 4. Beacon, Lodestone & Respawn Anchor (9) ----------

def gen_beacon(size: int) -> PBRMaterial:
    seed = seed_for("beacon")
    u, v = uv_grid(size)
    # Radiant crystalline Nether Star prism glowing intensely inside turquoise crystal housing!
    r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
    vor = voronoi(size, cells=10, jitter=0.75, seed=seed)
    swirl = domain_warp_fbm(size, period=6, octaves=4, warp_period=4, warp_amp=0.14, seed=seed + 19)
    frame_m, fh, groove = frame_bevel(u, v, border=0.08, bevel=0.032)

    star_core = 1.0 - smoothstep(0.06, 0.42, r)
    # Subtle 4-point Nether Star rays radiating outward
    rays = np.maximum(1.0 - smoothstep(0.02, 0.10, np.abs(u - 0.5)), 1.0 - smoothstep(0.02, 0.10, np.abs(v - 0.5))) * (1.0 - smoothstep(0.18, 0.44, r))
    lum = np.clip(0.32 + 0.55 * star_core + 0.25 * rays + 0.16 * (1.0 - vor.f1) + (swirl - 0.5) * 0.12 - 0.30 * frame_m, 0.0, 1.0)

    alb = color_ramp(
        lum,
        [
            (0.00, (36, 132, 138)),
            (0.28, (76, 198, 198)),
            (0.58, (148, 240, 238)),
            (0.84, (218, 254, 252)),
            (1.00, (252, 255, 255)),
        ],
        smooth=True,
    )
    height = np.clip(0.45 + 0.35 * star_core + 0.25 * fh * frame_m + 0.12 * (1.0 - vor.f1), 0.08, 1.0).astype(np.float32)
    alb = apply_edge_highlight(alb, height, strength=0.18)
    emi = np.clip(0.42 + 0.56 * np.maximum(star_core, rays * 0.85), 0.35, 0.98).astype(np.float32)
    rgh = np.clip(0.08 + 0.10 * frame_m + 0.06 * groove, 0.05, 0.26).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=emi, roughness=rgh, normal_strength=2.6, periodic=True)


def gen_lodestone(is_top: bool, size: int) -> PBRMaterial:
    name = "lodestone_top" if is_top else "lodestone_side"
    seed = seed_for(name)
    u, v = uv_grid(size)
    st_alb, st_h, st_r = synth_stone_base(size, seed, smooth=True, dark=True)
    iron_alb, iron_h, iron_m, iron_r = synth_iron_metal(size, seed + 23, dark=False)

    d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
    if is_top:
        # Chiseled concentric magnetic iron compass rings inlaid in honed dark stone!
        ring1 = 1.0 - smoothstep(0.015, 0.036, np.abs(d - 0.38))
        ring2 = 1.0 - smoothstep(0.015, 0.036, np.abs(d - 0.20))
        center_node = 1.0 - smoothstep(0.075, 0.095, d)
        inlay = np.clip(np.maximum.reduce([ring1, ring2, center_node]), 0.0, 1.0)
        grooves = 1.0 - smoothstep(0.008, 0.022, np.abs(d - 0.30))
    else:
        # Chiseled masonry border + magnetic iron chevron/band framing center stone slab!
        mg = masonry_grid(size, rows=2, cols=2, stagger=0.5, mortar_width=0.045, bevel_width=0.07, seed=seed + 7)
        band = (1.0 - smoothstep(0.028, 0.045, np.abs(v - 0.5))) + (1.0 - smoothstep(0.028, 0.045, np.abs(u - 0.5)))
        center_box = 1.0 - smoothstep(0.22, 0.25, d)
        inlay = np.clip(np.maximum(band * 0.72, center_box * (1.0 - smoothstep(0.14, 0.16, d))), 0.0, 1.0)
        grooves = mg.mortar_mask

    alb = blend_rgb(st_alb, iron_alb, inlay * 0.88)
    alb = blend_rgb(alb, np.full_like(alb, (28, 30, 36)), grooves * 0.75)
    h = np.clip(st_h * 0.58 + 0.28 * inlay - 0.32 * grooves, 0.05, 1.0).astype(np.float32)
    alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, h, strength=0.16)
    met = (inlay * 0.88).astype(np.float32)
    rgh = lerp(st_r, iron_r, inlay)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=True)


def gen_respawn_anchor(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    if name == "respawn_anchor_bottom":
        obs_alb, obs_h, obs_r, _ = synth_obsidian_base(size, seed, crying=False)
        return PBRMaterial(albedo=obs_alb, height=obs_h, metallic=0.0, emissive=0.0, roughness=obs_r, normal_strength=3.4, periodic=True)

    charge = int(name[-1])  # 0..4
    obs_alb, obs_h, obs_r, cry_emi = synth_obsidian_base(size, seed_for("respawn_anchor_side"), crying=True)
    # Carved crying-obsidian rune altar frame + 4 graduated golden glowstone charge meter bars!
    frame_m, fh, groove = frame_bevel(u, v, border=0.10, bevel=0.030)
    meter_recess = 1.0 - smoothstep(-0.010, 0.010, sdf_rounded_box(u, v, 0.5, 0.50, 0.26, 0.30, 0.02))

    # 4 vertical charge bars inside [0.22, 0.78] from bottom up
    bars_lit = np.zeros((size, size), dtype=np.float32)
    bars_unlit = np.zeros((size, size), dtype=np.float32)
    for k in range(4):
        # Bar k=0 at bottom (y=0.66..0.75), k=3 at top (y=0.25..0.34)
        cy = 0.70 - k * 0.135
        bm = 1.0 - smoothstep(-0.008, 0.008, sdf_rounded_box(u, v, 0.5, cy, 0.20, 0.044, 0.012))
        if k < charge:
            bars_lit = np.maximum(bars_lit, bm)
        else:
            bars_unlit = np.maximum(bars_unlit, bm)

    glow_n = fbm(size, period=14, octaves=3, seed=seed + 37)
    lit_col = color_ramp(np.clip(0.45 + 0.45 * bars_lit + 0.20 * glow_n, 0.0, 1.0), [(0.0, (192, 98, 18)), (0.5, (255, 192, 58)), (1.0, (255, 248, 198))], smooth=True)
    alb = blend_rgb(obs_alb, np.full_like(obs_alb, (14, 10, 22)), meter_recess * 0.80)
    alb = blend_rgb(alb, np.full_like(alb, (34, 24, 48)), bars_unlit * 0.85)
    alb = blend_rgb(alb, lit_col, bars_lit * 0.96)
    h = np.clip(obs_h * 0.65 + fh * 0.28 - meter_recess * 0.24 + bars_lit * 0.16, 0.04, 1.0).astype(np.float32)
    alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, h, strength=0.14)

    # Keep subtle weeping violet glow ONLY when charge > 0 (side0 has emissive=False in inventory!)
    if charge == 0:
        emi = np.zeros((size, size), dtype=np.float32)
    else:
        emi = np.clip(np.maximum(cry_emi * 0.42 * (1.0 - meter_recess), bars_lit * 0.96), 0.0, 0.98).astype(np.float32)
    rgh = lerp(obs_r, np.float32(0.14), bars_lit)
    return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=emi, roughness=rgh, normal_strength=3.4, periodic=True)


# ---------- 5. Iron Fixtures & Ladder (5, cutout) ----------

def gen_iron_fixture_or_ladder(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    vrel = f"textures/blocks/{name}.png"
    alpha_u8, _ = vanilla_cutout_mask(vrel, size, smooth_sigma=1.0, threshold=0.48)
    solid = alpha_u8 > 127
    dist_in = ndimage.distance_transform_edt(solid).astype(np.float32)
    bevel_px = max(8.0, size * 0.028)
    bar_h = np.clip(0.24 + 0.66 * smoothstep(0.0, bevel_px, dist_in), 0.0, 1.0).astype(np.float32)

    if name == "ladder":
        u, v = uv_grid(size)
        alb, wh, rgh = synth_oak_planks(size, seed, rows=4, cols=2, direction="horizontal")
        # Vertical side rails vs horizontal rungs
        is_rail = (u < 0.28) | (u > 0.72)
        v_grain = anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=36, warp_amp=0.02, octaves=4, seed=seed + 13)
        rail_alb = color_ramp(np.clip(0.35 + 0.45 * v_grain + 0.20 * bar_h, 0.0, 1.0), [(0.0, (78, 52, 26)), (0.5, (144, 106, 58)), (1.0, (194, 152, 92))], smooth=True)
        alb = np.where(is_rail[..., None], rail_alb, alb)
        h = np.clip(bar_h * 0.78 + wh * 0.22, 0.0, 1.0).astype(np.float32)
        alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=True, periodic=False)
        alb = apply_edge_highlight(alb, h, strength=0.14, periodic=False)
        mat = PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=False)
        return apply_uv_mask(mat, alpha_u8, bleed_rgb=True)

    # Forged iron bars, iron doors, iron trapdoor!
    iron_alb, iron_h, iron_m, iron_r = synth_iron_metal(size, seed, dark=(name == "iron_bars"))
    if name == "door_iron_lower":
        u, v = uv_grid(size)
        p1 = 1.0 - smoothstep(-0.016, 0.016, sdf_rounded_box(u, v, 0.5, 0.28, 0.30, 0.16, 0.02))
        p2 = 1.0 - smoothstep(-0.016, 0.016, sdf_rounded_box(u, v, 0.5, 0.72, 0.30, 0.16, 0.02))
        panels = np.clip(np.maximum(p1, p2), 0.0, 1.0)
        h = np.clip(0.72 - 0.24 * panels + (iron_h - 0.5) * 0.24, 0.08, 1.0).astype(np.float32)
        iron_alb = apply_cavity_ao(iron_alb, h, strength=0.20, warm_shadow_shift=False, periodic=False)
        iron_alb = apply_edge_highlight(iron_alb, h, strength=0.16, periodic=False)
        rgba = np.empty((size, size, 4), dtype=np.uint8)
        rgba[..., :3] = iron_alb
        rgba[..., 3] = 255
        return PBRMaterial(albedo=rgba, height=h, metallic=iron_m, emissive=0.0, roughness=iron_r, normal_strength=3.2, periodic=False)

    h = np.clip(bar_h * 0.76 + iron_h * 0.24, 0.0, 1.0).astype(np.float32)
    iron_alb = apply_cavity_ao(iron_alb, h, strength=0.20, warm_shadow_shift=False, periodic=False)
    iron_alb = apply_edge_highlight(iron_alb, h, strength=0.16, periodic=False)
    mat = PBRMaterial(albedo=iron_alb, height=h, metallic=iron_m, emissive=0.0, roughness=iron_r, normal_strength=3.4, periodic=False)
    return apply_uv_mask(mat, alpha_u8, bleed_rgb=True)


# ---------- 6. Slime, Honey & Honeycomb (5, translucent/MERS) ----------

def gen_slime(size: int) -> PBRMaterial:
    seed = seed_for("slime")
    u, v = uv_grid(size)
    # Translucent emerald jelly with glossy suspended inner cube, micro-bubbles & wet sheen!
    jelly = domain_warp_fbm(size, period=5, octaves=4, warp_period=3, warp_amp=0.12, seed=seed)
    bub = voronoi(size, cells=16, jitter=0.92, seed=seed + 19)
    bubbles = np.where(bub.cell_id > 0.74, smoothstep(0.24, 0.06, bub.f1), 0.0)
    d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
    inner_cube = 1.0 - smoothstep(0.32, 0.36, d)
    rim = smoothstep(0.42, 0.49, d)

    field = np.clip(0.38 + 0.28 * inner_cube + 0.20 * jelly + 0.24 * bubbles - 0.14 * rim, 0.0, 1.0)
    rgb = color_ramp(
        field,
        [(0.0, (56, 138, 46)), (0.35, (92, 184, 72)), (0.70, (124, 214, 96)), (1.0, (186, 246, 158))],
        smooth=True,
    )
    # Vanilla translucent alpha (~180) slightly denser on inner gel core & bubbles!
    alpha_u8 = np.clip(np.rint(168.0 + 28.0 * inner_cube + 18.0 * bubbles + 12.0 * rim), 150, 215).astype(np.uint8)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha_u8

    h = np.clip(0.50 + 0.18 * jelly + 0.16 * bubbles + 0.12 * inner_cube, 0.10, 1.0).astype(np.float32)
    rgh = np.clip(0.075 + 0.06 * (1.0 - jelly), 0.05, 0.18).astype(np.float32)
    sub = np.clip(0.62 + 0.14 * inner_cube, 0.50, 0.80).astype(np.float32)
    return PBRMaterial(albedo=rgba, height=h, metallic=0.0, emissive=0.0, roughness=rgh, subsurface=sub, normal_strength=2.0, periodic=True)


def gen_honey(face: str, size: int) -> PBRMaterial:
    seed = seed_for(f"honey_{face}")
    u, v = uv_grid(size)
    swirl = domain_warp_fbm(size, period=5, octaves=4, warp_period=3, warp_amp=0.14, seed=seed)
    bub = voronoi(size, cells=14, jitter=0.90, seed=seed + 23)
    bubbles = np.where(bub.cell_id > 0.76, smoothstep(0.22, 0.06, bub.f1), 0.0)
    d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
    inner = 1.0 - smoothstep(0.32, 0.37, d)

    field = np.clip(0.36 + 0.30 * swirl + 0.22 * inner + 0.18 * bubbles, 0.0, 1.0)
    rgb = color_ramp(
        field,
        [(0.0, (206, 108, 6)), (0.35, (244, 158, 16)), (0.72, (254, 202, 58)), (1.0, (255, 238, 134))],
        smooth=True,
    )
    # Match vanilla translucency (~190 top/side, ~132 bottom)
    base_a = 132.0 if face == "bottom" else 188.0
    alpha_u8 = np.clip(np.rint(base_a + 18.0 * inner + 12.0 * bubbles), 115, 215).astype(np.uint8)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha_u8

    h = np.clip(0.50 + 0.18 * swirl + 0.14 * bubbles + 0.10 * inner, 0.10, 1.0).astype(np.float32)
    rgh = np.clip(0.09 + 0.07 * (1.0 - swirl), 0.06, 0.22).astype(np.float32)
    sub = np.clip(0.58 + 0.16 * inner, 0.46, 0.78).astype(np.float32)
    return PBRMaterial(albedo=rgba, height=h, metallic=0.0, emissive=0.0, roughness=rgh, subsurface=sub, normal_strength=2.0, periodic=True)


def gen_honeycomb(size: int) -> PBRMaterial:
    seed = seed_for("honeycomb")
    # Crisp 100% periodic hexagonal golden beeswax cells!
    edge_d, ctr_d, cid = hex_honeycomb_grid(size, cols=6, warp_amp=0.010, seed=seed)
    wax_n = fbm(size, period=18, octaves=4, seed=seed + 29)

    wall = 1.0 - smoothstep(0.05, 0.22, edge_d)
    cup = smoothstep(0.18, 0.65, edge_d)
    height = np.clip(0.32 + 0.56 * wall + (cid - 0.5) * 0.10 + (wax_n - 0.5) * 0.08, 0.06, 1.0).astype(np.float32)

    field = np.clip(0.28 + 0.42 * wall + 0.20 * cid + 0.14 * wax_n - 0.16 * cup, 0.0, 1.0)
    alb = color_ramp(
        field,
        [(0.0, (164, 78, 6)), (0.30, (216, 124, 14)), (0.62, (246, 174, 34)), (0.86, (255, 212, 86)), (1.0, (255, 238, 148))],
        smooth=True,
    )
    alb = apply_cavity_ao(alb, height, strength=0.24, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    alb = vibrant_harmonize(alb, saturation=1.10, contrast=1.04)

    rgh = lerp(np.float32(0.22), np.float32(0.46), wall)
    sub = np.clip(0.42 + 0.20 * wall, 0.30, 0.64).astype(np.float32)
    return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rgh, subsurface=sub, normal_strength=3.6, periodic=True)


# ---------- 7. Noteblock, Jukebox, Pistons, Observer, Dispenser, Dropper (15) ----------

def gen_noteblock_jukebox(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    mahog_pal = [
        (0.00, (54, 24, 18)),
        (0.28, (88, 42, 30)),
        (0.58, (118, 58, 42)),
        (0.84, (146, 76, 56)),
        (1.00, (172, 98, 72)),
    ]
    alb, h, rgh = synth_oak_planks(size, seed, rows=4, cols=2, direction="horizontal", palette=mahog_pal)
    frame_m, fh, groove = frame_bevel(u, v, border=0.095, bevel=0.030)
    alb = blend_rgb(alb, np.full_like(alb, (46, 20, 16)), groove * 0.72)
    h = np.clip(h * 0.65 + fh * 0.35 - groove * 0.18, 0.06, 1.0).astype(np.float32)
    met = np.zeros((size, size), dtype=np.float32)

    if name == "noteblock":
        # Acoustic woven speaker grille pattern inside mahogany frame + brass corner rivets
        w_h, _, _ = weave_pattern(size, threads_x=20, threads_y=20, seed=seed + 17)
        inner = 1.0 - frame_m
        grille = color_ramp(w_h, [(0.0, (42, 20, 16)), (0.5, (78, 38, 28)), (1.0, (116, 62, 44))], smooth=True)
        alb = blend_rgb(alb, grille, inner * 0.68)
        h = lerp(h, np.clip(0.36 + 0.34 * w_h, 0.0, 1.0), inner * 0.65)
    elif name == "jukebox_top":
        # Recessed vinyl record slot framed by gleaming diamond/steel bezel!
        slot = rect_mask(u, v, 0.18, 0.455, 0.82, 0.545, 0.005)
        bezel = rect_mask(u, v, 0.14, 0.415, 0.86, 0.585, 0.006) * (1.0 - slot)
        alb = blend_rgb(alb, np.full_like(alb, (96, 224, 224)), bezel * 0.75)
        alb = blend_rgb(alb, np.full_like(alb, (12, 10, 14)), slot * 0.96)
        h = np.clip(h + 0.16 * bezel - 0.55 * slot, 0.04, 1.0).astype(np.float32)
        met = (bezel * 0.45).astype(np.float32)
        rgh = lerp(rgh, np.float32(0.12), bezel)

    alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, h, strength=0.14)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=True)


def gen_piston(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    oak_alb, oak_h, oak_r = synth_oak_planks(size, seed, rows=4, cols=2, direction="horizontal")
    st_alb, st_h, st_r = synth_stone_base(size, seed + 13, smooth=False)
    iron_alb, iron_h, iron_m, iron_r = synth_iron_metal(size, seed + 29, dark=True)

    if name in ("piston_top_normal", "piston_top_sticky"):
        # Oak piston pusher head framed by riveted dark-iron rim!
        frame_m, fh, groove = frame_bevel(u, v, border=0.095, bevel=0.030)
        alb = blend_rgb(oak_alb, iron_alb, frame_m * 0.75)
        h = np.clip(oak_h * 0.60 + fh * 0.40 - groove * 0.20, 0.06, 1.0).astype(np.float32)
        met = (frame_m * 0.72).astype(np.float32)
        rgh = lerp(oak_r, iron_r, frame_m * 0.75)
        sub = None
        if name == "piston_top_sticky":
            # Glossy translucent emerald slime gel splattered organically across the center!
            splat_n = domain_warp_fbm(size, period=6, octaves=4, warp_period=3, warp_amp=0.16, seed=seed + 61)
            r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
            slime_m = smoothstep(0.40, 0.22, r + (splat_n - 0.5) * 0.24)
            slime_col = color_ramp(
                np.clip(0.32 + 0.45 * splat_n + 0.23 * slime_m, 0.0, 1.0),
                [(0.0, (56, 146, 44)), (0.5, (108, 202, 76)), (1.0, (176, 244, 134))],
                smooth=True,
            )
            alb = blend_rgb(alb, slime_col, slime_m * 0.92)
            h = np.clip(h + 0.22 * slime_m, 0.0, 1.0).astype(np.float32)
            met = lerp(met, np.float32(0.0), slime_m)
            rgh = lerp(rgh, np.float32(0.10), slime_m)
            sub = (slime_m * 0.56).astype(np.float32)
        alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=True)
        alb = apply_edge_highlight(alb, h, strength=0.14)
        return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, subsurface=sub, normal_strength=3.2, periodic=True)

    if name == "piston_side":
        # Upper wooden pusher collar (v < 0.25) + riveted iron strap (0.25..0.34) + chiseled stone piston body!
        head = 1.0 - smoothstep(0.24, 0.26, v)
        strap = rect_mask(u, v, 0.0, 0.25, 1.0, 0.35, 0.006)
        side_rails = np.maximum(rect_mask(u, v, 0.0, 0.35, 0.14, 1.0, 0.006), rect_mask(u, v, 0.86, 0.35, 1.0, 1.0, 0.006))
        metal_m = np.clip(np.maximum(strap, side_rails * 0.78), 0.0, 1.0)
        alb = blend_rgb(st_alb, oak_alb, head)
        alb = blend_rgb(alb, iron_alb, metal_m)
        h = lerp(st_h * 0.70, np.clip(oak_h * 0.72 + 0.22, 0.0, 1.0), head)
        h = lerp(h, np.clip(iron_h * 0.35 + 0.62, 0.0, 1.0), metal_m)
        met = (metal_m * iron_m).astype(np.float32)
        rgh = lerp(lerp(st_r, oak_r, head), iron_r, metal_m)
    elif name == "piston_bottom":
        frame_m, fh, groove = frame_bevel(u, v, border=0.10, bevel=0.03)
        alb = blend_rgb(st_alb, iron_alb, frame_m * 0.45)
        h = np.clip(st_h * 0.65 + fh * 0.35, 0.06, 1.0).astype(np.float32)
        met = (frame_m * 0.40).astype(np.float32)
        rgh = lerp(st_r, iron_r, frame_m * 0.45)
    else:  # piston_inner
        # Recessed dark machined piston shaft housing inside stone/iron collar!
        frame_m, fh, groove = frame_bevel(u, v, border=0.14, bevel=0.032)
        shaft = 1.0 - smoothstep(-0.012, 0.012, sdf_rounded_box(u, v, 0.5, 0.5, 0.13, 0.13, 0.02))
        alb = blend_rgb(np.full_like(st_alb, (28, 30, 34)), st_alb, frame_m)
        alb = blend_rgb(alb, oak_alb, shaft)
        h = lerp(np.float32(0.14), np.clip(st_h * 0.5 + fh * 0.45, 0.0, 1.0), frame_m)
        h = lerp(h, np.float32(0.68), shaft)
        met = (frame_m * 0.30).astype(np.float32)
        rgh = lerp(np.float32(0.75), st_r, frame_m)

    alb = apply_cavity_ao(alb, h, strength=0.24, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, h, strength=0.14)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=True)


def gen_observer(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    st_alb, st_h, st_r = synth_stone_base(size, seed, smooth=(name == "observer_top"), dark=True)
    iron_alb, iron_h, iron_m, iron_r = synth_iron_metal(size, seed + 19, dark=True)
    frame_m, fh, groove = frame_bevel(u, v, border=0.085, bevel=0.028)

    alb = blend_rgb(st_alb, iron_alb, frame_m * 0.48)
    h = np.clip(st_h * 0.58 + fh * 0.36 - groove * 0.18, 0.06, 1.0).astype(np.float32)
    met = (frame_m * 0.42).astype(np.float32)
    rgh = lerp(st_r, iron_r, frame_m * 0.48)
    emi = np.zeros((size, size), dtype=np.float32)

    if name == "observer_front":
        # Iconic carved stone scowling watchful Observer face!
        brow = rect_mask(u, v, 0.16, 0.18, 0.84, 0.31, 0.008)
        eye_l = rect_mask(u, v, 0.18, 0.32, 0.42, 0.48, 0.006)
        eye_r = rect_mask(u, v, 0.58, 0.32, 0.82, 0.48, 0.006)
        pupil_l = rect_mask(u, v, 0.25, 0.36, 0.35, 0.45, 0.005)
        pupil_r = rect_mask(u, v, 0.65, 0.36, 0.75, 0.45, 0.005)
        mouth = rect_mask(u, v, 0.24, 0.62, 0.76, 0.78, 0.008)
        eyes = np.maximum(eye_l, eye_r)
        pupils = np.maximum(pupil_l, pupil_r)

        alb = blend_rgb(alb, np.full_like(alb, (182, 186, 192)), brow * 0.55)
        alb = blend_rgb(alb, np.full_like(alb, (218, 224, 232)), eyes * 0.72)
        alb = blend_rgb(alb, np.full_like(alb, (18, 20, 24)), np.clip(np.maximum(pupils, mouth), 0.0, 1.0) * 0.94)
        h = np.clip(h + 0.24 * brow - 0.32 * eyes - 0.46 * mouth, 0.04, 1.0).astype(np.float32)
    elif name == "observer_top":
        # Bold chiseled directional arrow pointing toward v=0 (front of observer)!
        # Triangle arrowhead + rectangular shaft
        tri = ((v >= 0.14) & (v <= 0.52) & (np.abs(u - 0.5) <= (v - 0.14) * 0.92)).astype(np.float32)
        tri = ndimage.gaussian_filter(tri, sigma=max(1.0, size * 0.003))
        shaft = rect_mask(u, v, 0.38, 0.50, 0.62, 0.86, 0.006)
        arrow = np.clip(np.maximum(tri, shaft), 0.0, 1.0)
        alb = blend_rgb(alb, np.full_like(alb, (176, 180, 188)), arrow * 0.68)
        h = np.clip(h + 0.26 * arrow, 0.06, 1.0).astype(np.float32)
    elif name in ("observer_back", "observer_back_lit"):
        lit = (name == "observer_back_lit")
        r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
        bezel = (1.0 - smoothstep(0.16, 0.21, r))
        gem = 1.0 - smoothstep(0.11, 0.14, r)
        dome = np.sqrt(np.clip(1.0 - (r / 0.14) ** 2, 0.0, 1.0))
        alb = blend_rgb(alb, iron_alb, bezel * 0.85)
        if lit:
            gem_col = color_ramp(dome, [(0.0, (162, 14, 14)), (0.5, (255, 36, 26)), (1.0, (255, 224, 178))], smooth=True)
            emi = np.clip(gem * (0.68 + 0.30 * dome), 0.0, 0.98).astype(np.float32)
        else:
            gem_col = color_ramp(dome, [(0.0, (36, 12, 14)), (0.6, (78, 20, 22)), (1.0, (112, 34, 34))], smooth=True)
        alb = blend_rgb(alb, gem_col, gem)
        h = np.clip(h + 0.16 * bezel + 0.24 * gem * dome, 0.06, 1.0).astype(np.float32)
        met = lerp(met, iron_m, bezel * (1.0 - gem))
        rgh = lerp(rgh, np.float32(0.12), gem)
    else:  # observer_side
        # Banded stone & dark iron reinforcement trim
        band = rect_mask(u, v, 0.0, 0.42, 1.0, 0.58, 0.008)
        alb = blend_rgb(alb, iron_alb, band * 0.65)
        h = np.clip(h + 0.14 * band, 0.06, 1.0).astype(np.float32)
        met = lerp(met, iron_m, band * 0.65)

    alb = apply_cavity_ao(alb, h, strength=0.24, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, h, strength=0.14)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=emi, roughness=rgh, normal_strength=3.4, periodic=True)


def gen_dispenser_dropper(is_dropper: bool, size: int) -> PBRMaterial:
    name = "dropper_front_horizontal" if is_dropper else "dispenser_front_horizontal"
    seed = seed_for(name)
    u, v = uv_grid(size)
    st_alb, st_h, st_r = synth_stone_base(size, seed, smooth=False)
    mg = masonry_grid(size, rows=4, cols=2, stagger=0.5, mortar_width=0.04, bevel_width=0.06, seed=seed + 7)
    iron_alb, _, iron_m, iron_r = synth_iron_metal(size, seed + 23, dark=True)

    alb = blend_rgb(st_alb, np.full_like(st_alb, (56, 58, 62)), mg.mortar_mask * 0.72)
    h = np.clip(st_h * 0.45 + mg.height * 0.55, 0.06, 1.0).astype(np.float32)

    if not is_dropper:
        # Iconic Dispenser surprised circular nozzle mouth + raised stone brow!
        r = np.sqrt((u - 0.5) ** 2 + (v - 0.54) ** 2)
        mouth = 1.0 - smoothstep(0.16, 0.19, r)
        ring = (1.0 - smoothstep(0.19, 0.25, r)) * (1.0 - mouth)
        brow = rect_mask(u, v, 0.20, 0.20, 0.80, 0.30, 0.008)
        alb = blend_rgb(alb, iron_alb, ring * 0.72)
        alb = blend_rgb(alb, np.full_like(alb, (16, 16, 20)), mouth * 0.96)
        alb = blend_rgb(alb, np.full_like(alb, (166, 168, 174)), brow * 0.35)
        h = np.clip(h + 0.18 * ring + 0.16 * brow - 0.55 * mouth, 0.04, 1.0).astype(np.float32)
        met = (ring * iron_m * 0.75).astype(np.float32)
        rgh = lerp(st_r, iron_r, ring * 0.75)
    else:
        # Iconic Dropper triangular smiling chute + steel lip!
        tri = ((v >= 0.42) & (v <= 0.76) & (np.abs(u - 0.5) <= (0.76 - v) * 0.75)).astype(np.float32)
        tri = ndimage.gaussian_filter(tri, sigma=max(1.2, size * 0.004))
        mouth = smoothstep(0.45, 0.65, tri)
        ring = smoothstep(0.12, 0.45, tri) * (1.0 - mouth)
        alb = blend_rgb(alb, iron_alb, ring * 0.75)
        alb = blend_rgb(alb, np.full_like(alb, (16, 16, 20)), mouth * 0.96)
        h = np.clip(h + 0.16 * ring - 0.54 * mouth, 0.04, 1.0).astype(np.float32)
        met = (ring * iron_m * 0.75).astype(np.float32)
        rgh = lerp(st_r, iron_r, ring * 0.75)

    alb = apply_cavity_ao(alb, h, strength=0.26, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, h, strength=0.14)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=True)


# ---------- Registry Dispatcher ----------

def build_utility_misc_redstone_registry() -> Dict[str, callable]:
    reg: Dict[str, callable] = {
        "sponge": lambda s: gen_sponge(False, s),
        "sponge_wet": lambda s: gen_sponge(True, s),
        "bone_block_top": lambda s: gen_bone_block(True, s),
        "bone_block_side": lambda s: gen_bone_block(False, s),
        "beacon": gen_beacon,
        "lodestone_top": lambda s: gen_lodestone(True, s),
        "lodestone_side": lambda s: gen_lodestone(False, s),
        "slime": gen_slime,
        "honeycomb": gen_honeycomb,
        "dispenser_front_horizontal": lambda s: gen_dispenser_dropper(False, s),
        "dropper_front_horizontal": lambda s: gen_dispenser_dropper(True, s),
    }
    for f in ("top", "side", "bottom"):
        reg[f"tnt_{f}"] = (lambda fc: lambda s: gen_tnt(fc, s))(f)
        reg[f"honey_{f}"] = (lambda fc: lambda s: gen_honey(fc, s))(f)
    for b in (
        "beehive_top", "beehive_side", "beehive_front", "beehive_front_honey",
        "bee_nest_top", "bee_nest_side", "bee_nest_front", "bee_nest_front_honey", "bee_nest_bottom",
    ):
        reg[b] = (lambda n: lambda s: gen_beehive_nest(n, s))(b)
    for ra in (
        "respawn_anchor_bottom", "respawn_anchor_side0", "respawn_anchor_side1",
        "respawn_anchor_side2", "respawn_anchor_side3", "respawn_anchor_side4",
    ):
        reg[ra] = (lambda n: lambda s: gen_respawn_anchor(n, s))(ra)
    for fx in ("iron_bars", "ladder", "door_iron_lower", "door_iron_upper", "iron_trapdoor"):
        reg[fx] = (lambda n: lambda s: gen_iron_fixture_or_ladder(n, s))(fx)
    for nb in ("noteblock", "jukebox_top", "jukebox_side"):
        reg[nb] = (lambda n: lambda s: gen_noteblock_jukebox(n, s))(nb)
    for p in ("piston_top_normal", "piston_top_sticky", "piston_side", "piston_bottom", "piston_inner"):
        reg[p] = (lambda n: lambda s: gen_piston(n, s))(p)
    for ob in ("observer_front", "observer_side", "observer_top", "observer_back", "observer_back_lit"):
        reg[ob] = (lambda n: lambda s: gen_observer(n, s))(ob)
    return reg
