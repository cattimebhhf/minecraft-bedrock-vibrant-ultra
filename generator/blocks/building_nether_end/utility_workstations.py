"""
utility_workstations.py - Bespoke illustrated-HD PBR generators for:
  - Torches (5, cutout): torch_on, soul_torch, redstone_torch_on/off, copper_torch
  - Redstone Lamp (2): off, on
  - Crafting Table (3): top, front, side
  - Furnaces / Blast Furnace / Smoker (11)
  - Bookshelves (5): bookshelf + 4 chiseled_bookshelf faces
  - Enchanting Table (3): top, side (y=4..16 UV), bottom
  - Barrel (4): top, top_open, side, bottom
  - Block Chest Icons (7) + World Chest Entities (5, exact vanilla UV islands!)
  - Smithing Table (4), Anvil (2), Stonecutter (3)
Total: 57 textures.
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
    load_vanilla_ref,
    masonry_grid,
    smoothstep,
    upscale_vanilla_guide,
    value_fbm,
    vibrant_harmonize,
    voronoi,
    weave_pattern,
)

from .common import (
    REF_ROOT,
    blend_rgb,
    frame_bevel,
    lerp,
    lerp_rgb,
    rect_mask,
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


# ---------- 1. Torches (5, cutout, exact vanilla UV stick & flame head) ----------

def gen_torch(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    vrel = f"textures/blocks/{name}.png"
    # Keep EXACT vanilla pixel silhouette so 3D Bedrock torch geometry maps cleanly!
    alpha_u8, _ = vanilla_cutout_mask(vrel, size, smooth_sigma=0.0)

    # Wood handle grain (rows 8..16, cols 7..9)
    wood_g = anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=48, warp_amp=0.015, octaves=4, seed=seed)
    cyl = np.sin(np.pi * np.clip((u - 7.0 / 16.0) / (2.0 / 16.0), 0.0, 1.0))

    if name == "copper_torch":
        # Oxidized/fresh copper sleeve near neck + oak handle
        handle_alb = color_ramp(
            np.clip(0.32 + 0.44 * cyl + (wood_g - 0.5) * 0.28, 0.0, 1.0),
            [(0.0, (82, 52, 28)), (0.5, (148, 96, 54)), (1.0, (206, 134, 82))],
            smooth=True,
        )
        collar = rect_mask(u, v, 0.42, 0.48, 0.58, 0.58, feather=0.005)
        handle_alb = blend_rgb(handle_alb, np.full_like(handle_alb, (94, 178, 146)), collar * 0.80)
        met = (collar * 0.72).astype(np.float32)
    else:
        handle_alb = color_ramp(
            np.clip(0.30 + 0.45 * cyl + (wood_g - 0.5) * 0.30, 0.0, 1.0),
            [(0.0, (66, 44, 22)), (0.45, (118, 82, 42)), (0.85, (164, 122, 68)), (1.0, (194, 152, 92))],
            smooth=True,
        )
        met = np.zeros((size, size), dtype=np.float32)

    # Glowing flame/ember head in rows 5..8 (v in [0.31, 0.52])
    head_zone = 1.0 - smoothstep(0.47, 0.53, v)
    r_tip = np.sqrt(((u - 0.5) / 0.09) ** 2 + ((v - 0.44) / 0.09) ** 2)
    tip_core = np.clip(1.0 - r_tip * 0.75, 0.0, 1.0)
    flicker = fbm(size, period=16, octaves=3, seed=seed + 29)
    tip_val = np.clip(tip_core * 0.8 + flicker * 0.25, 0.0, 1.0)

    if name == "torch_on":
        tip_alb = color_ramp(tip_val, [(0.0, (168, 54, 12)), (0.45, (255, 142, 32)), (0.8, (255, 224, 96)), (1.0, (255, 254, 224))], smooth=True)
        emi = (head_zone * np.clip(0.68 + 0.30 * tip_core, 0.0, 0.98)).astype(np.float32)
    elif name == "soul_torch":
        tip_alb = color_ramp(tip_val, [(0.0, (14, 92, 126)), (0.45, (42, 214, 242)), (0.8, (148, 248, 255)), (1.0, (236, 255, 255))], smooth=True)
        emi = (head_zone * np.clip(0.72 + 0.26 * tip_core, 0.0, 0.98)).astype(np.float32)
    elif name == "copper_torch":
        tip_alb = color_ramp(tip_val, [(0.0, (24, 118, 72)), (0.45, (86, 234, 146)), (0.8, (186, 255, 206)), (1.0, (242, 255, 244))], smooth=True)
        emi = (head_zone * np.clip(0.72 + 0.26 * tip_core, 0.0, 0.98)).astype(np.float32)
    elif name == "redstone_torch_on":
        tip_alb = color_ramp(tip_val, [(0.0, (132, 10, 10)), (0.45, (242, 32, 22)), (0.8, (255, 136, 86)), (1.0, (255, 232, 186))], smooth=True)
        emi = (head_zone * np.clip(0.70 + 0.28 * tip_core, 0.0, 0.98)).astype(np.float32)
    else:  # redstone_torch_off
        tip_alb = color_ramp(tip_val, [(0.0, (38, 12, 12)), (0.55, (76, 22, 20)), (1.0, (112, 36, 32))], smooth=True)
        emi = np.zeros((size, size), dtype=np.float32)

    alb = blend_rgb(handle_alb, tip_alb, head_zone)
    height = np.clip(0.32 + 0.55 * cyl + 0.12 * head_zone * tip_core + (wood_g - 0.5) * 0.08, 0.0, 1.0).astype(np.float32)
    rgh = lerp(np.float32(0.74), np.float32(0.18 if name != "redstone_torch_off" else 0.55), head_zone)

    mat = PBRMaterial(albedo=alb, height=height, metallic=met, emissive=emi, roughness=rgh, normal_strength=2.8, periodic=False)
    return apply_uv_mask(mat, alpha_u8, bleed_rgb=True)


# ---------- 2. Redstone Lamp (2) ----------

def gen_redstone_lamp(lit: bool, size: int) -> PBRMaterial:
    name = "redstone_lamp_on" if lit else "redstone_lamp_off"
    seed = seed_for(name)
    u, v = uv_grid(size)

    # Dark sculpted bronze-wood lattice cage framing an amber crystalline diffuser!
    frame_m, fh, groove = frame_bevel(u, v, border=0.09, bevel=0.032)
    # Cross & diamond Mullion cage
    d_x = np.minimum(np.abs(u - 0.5), np.abs(v - 0.5))
    cross = 1.0 - smoothstep(0.026, 0.042, d_x)
    d_dia = np.abs(np.abs(u - 0.5) + np.abs(v - 0.5) - 0.44)
    diamond = 1.0 - smoothstep(0.022, 0.038, d_dia)
    cage = np.clip(np.maximum.reduce([frame_m, cross * 0.92, diamond * 0.85]), 0.0, 1.0)

    wood_n = fbm(size, period=16, octaves=4, seed=seed)
    cage_alb = color_ramp(
        np.clip(0.35 + 0.35 * fh + 0.25 * wood_n - 0.25 * groove, 0.0, 1.0),
        [(0.0, (44, 24, 14)), (0.45, (84, 48, 26)), (0.85, (124, 74, 40)), (1.0, (156, 98, 56))],
        smooth=True,
    )

    cells = voronoi(size, cells=12, jitter=0.82, seed=seed + 23)
    r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
    center_glow = np.clip(1.0 - r * 1.35, 0.0, 1.0)
    crystal = np.clip(0.35 + 0.45 * center_glow + 0.25 * (1.0 - cells.f1), 0.0, 1.0)

    if lit:
        glass_alb = color_ramp(
            crystal,
            [(0.0, (186, 102, 26)), (0.35, (242, 168, 58)), (0.72, (255, 224, 132)), (1.0, (255, 252, 224))],
            smooth=True,
        )
        emi = np.clip((1.0 - cage * 0.92) * (0.62 + 0.36 * crystal), 0.0, 0.98).astype(np.float32)
        g_rgh = np.float32(0.14)
    else:
        glass_alb = color_ramp(
            crystal,
            [(0.0, (62, 34, 18)), (0.45, (108, 64, 34)), (0.85, (148, 92, 52)), (1.0, (182, 122, 74))],
            smooth=True,
        )
        emi = np.zeros((size, size), dtype=np.float32)
        g_rgh = np.float32(0.28)

    alb = blend_rgb(glass_alb, cage_alb, cage)
    height = np.clip(lerp(0.32 + 0.16 * (1.0 - cells.f1), 0.72 + 0.18 * fh, cage), 0.06, 1.0).astype(np.float32)
    alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.14)

    met = (cage * 0.25).astype(np.float32)
    rgh = lerp(g_rgh, np.float32(0.62), cage)
    return PBRMaterial(albedo=alb, height=height, metallic=met, emissive=emi, roughness=rgh, normal_strength=3.2, periodic=True)


# ---------- 3. Crafting Table (3) ----------

def gen_crafting_table(face: str, size: int) -> PBRMaterial:
    seed = seed_for(f"crafting_table_{face}")
    u, v = uv_grid(size)
    oak_alb, oak_h, oak_rgh = synth_oak_planks(size, seed, rows=4, cols=2, direction="horizontal")
    dark_wood_alb, dark_h, dark_rgh = synth_oak_planks(
        size, seed + 17, rows=2, cols=2, direction="horizontal",
        palette=[(0.0, (56, 32, 18)), (0.4, (86, 52, 28)), (0.8, (118, 72, 40)), (1.0, (144, 92, 54))],
    )

    if face == "top":
        # Rich dark mahogany frame surrounding a crisp inlaid 3x3 oak crafting grid!
        frame_m, fh, groove = frame_bevel(u, v, border=0.125, bevel=0.032)
        # 3x3 inlaid grid inside [0.125, 0.875]
        gu = (u - 0.125) / 0.75 * 3.0
        gv = (v - 0.125) / 0.75 * 3.0
        in_grid = (u >= 0.125) & (u <= 0.875) & (v >= 0.125) & (v <= 0.875)
        grid_line_u = 1.0 - smoothstep(0.025, 0.055, np.abs(gu - np.round(gu)))
        grid_line_v = 1.0 - smoothstep(0.025, 0.055, np.abs(gv - np.round(gv)))
        grid_lines = np.where(in_grid, np.maximum(grid_line_u, grid_line_v), 0.0).astype(np.float32)

        alb = blend_rgb(oak_alb, dark_wood_alb, frame_m)
        alb = blend_rgb(alb, np.full_like(alb, (48, 28, 16)), np.clip(grid_lines * 0.85 + groove * 0.70, 0.0, 1.0))
        height = np.clip(lerp(oak_h * 0.75, 0.65 + fh * 0.30, frame_m) - 0.32 * grid_lines - 0.20 * groove, 0.06, 1.0).astype(np.float32)
        alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=True)
        alb = apply_edge_highlight(alb, height, strength=0.14)
        rgh = lerp(oak_rgh, np.float32(0.56), frame_m)
        return PBRMaterial(albedo=alb, height=height, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=True)

    # front & side: oak workbench cabinet with dark frame posts + gleaming iron tools!
    top_rim = rect_mask(u, v, 0.0, 0.0, 1.0, 0.18, feather=0.006)
    posts = np.maximum(rect_mask(u, v, 0.0, 0.0, 0.11, 1.0, 0.006), rect_mask(u, v, 0.89, 0.0, 1.0, 1.0, 0.006))
    trim = np.clip(np.maximum(top_rim, posts), 0.0, 1.0)
    alb = blend_rgb(oak_alb, dark_wood_alb, trim)
    height = lerp(oak_h * 0.72, np.clip(dark_h * 0.85 + 0.15, 0.0, 1.0), trim)
    met = np.zeros((size, size), dtype=np.float32)
    rgh = lerp(oak_rgh, dark_rgh, trim)

    iron_alb, iron_h, iron_m, iron_r = synth_iron_metal(size, seed + 41, dark=False)
    leather_col = np.full_like(alb, (112, 62, 34))

    if face == "front":
        # Hanging iron handsaw (left) + iron hammer (right)
        saw_blade = rect_mask(u, v, 0.22, 0.42, 0.42, 0.82, 0.006)
        saw_teeth = (np.sin(v * 2.0 * np.pi * 16.0) > 0.0).astype(np.float32) * rect_mask(u, v, 0.41, 0.44, 0.45, 0.80, 0.004)
        saw_handle = rect_mask(u, v, 0.22, 0.26, 0.44, 0.42, 0.008) * (1.0 - rect_mask(u, v, 0.27, 0.31, 0.39, 0.37, 0.005))
        hammer_head = rect_mask(u, v, 0.56, 0.30, 0.80, 0.43, 0.008)
        hammer_shaft = rect_mask(u, v, 0.65, 0.43, 0.72, 0.82, 0.006)
        metal_tools = np.clip(np.maximum.reduce([saw_blade, saw_teeth, hammer_head]), 0.0, 1.0)
        wood_tools = np.clip(np.maximum(saw_handle, hammer_shaft), 0.0, 1.0)
    else:
        # Hanging carpenter's pliers/shears (left) + iron T-square & leather apron pouch (right)
        s_top = rect_mask(u, v, 0.20, 0.28, 0.48, 0.38, 0.006)
        s_leg = rect_mask(u, v, 0.31, 0.38, 0.38, 0.82, 0.006)
        pouch = 1.0 - smoothstep(-0.012, 0.012, sdf_rounded_box(u, v, 0.68, 0.58, 0.14, 0.22, 0.03))
        pouch_strap = rect_mask(u, v, 0.64, 0.24, 0.72, 0.38, 0.006)
        metal_tools = np.clip(np.maximum(s_top, s_leg), 0.0, 1.0)
        wood_tools = np.clip(np.maximum(pouch, pouch_strap), 0.0, 1.0)

    alb = blend_rgb(alb, leather_col, wood_tools * 0.92)
    alb = blend_rgb(alb, iron_alb, metal_tools)
    height = lerp(height, np.float32(0.84), wood_tools)
    height = lerp(height, np.clip(iron_h * 0.35 + 0.62, 0.0, 1.0), metal_tools)
    met = lerp(met, iron_m, metal_tools)
    rgh = lerp(rgh, np.float32(0.72), wood_tools)
    rgh = lerp(rgh, iron_r, metal_tools)

    alb = apply_cavity_ao(alb, height, strength=0.22, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, height, strength=0.14)
    return PBRMaterial(albedo=alb, height=height, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=True)


# ---------- 4. Furnace, Blast Furnace & Smoker (11) ----------

def gen_furnace_family(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)

    if name.startswith("furnace_"):
        st_alb, st_h, st_rgh = synth_stone_base(size, seed, smooth=(name == "furnace_top"))
        mg = masonry_grid(size, rows=4, cols=2, stagger=0.5, mortar_width=0.045, bevel_width=0.06, seed=seed + 7)
        if name == "furnace_top":
            frame_m, fh, groove = frame_bevel(u, v, border=0.09, bevel=0.032)
            # 2x2 smooth stone cap slabs
            mg2 = masonry_grid(size, rows=2, cols=2, stagger=0.0, mortar_width=0.038, bevel_width=0.055, seed=seed + 9)
            h = np.clip(st_h * 0.35 + mg2.height * 0.45 + fh * 0.20, 0.08, 1.0).astype(np.float32)
            alb = blend_rgb(st_alb, np.full_like(st_alb, (68, 70, 74)), np.clip(mg2.mortar_mask * 0.7 + groove * 0.5, 0.0, 1.0))
            alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=False)
            return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=st_rgh, normal_strength=3.0, periodic=True)

        # Furnace masonry side / front
        h = np.clip(st_h * 0.42 + mg.height * 0.58, 0.06, 1.0).astype(np.float32)
        alb = blend_rgb(st_alb, np.full_like(st_alb, (52, 54, 58)), mg.mortar_mask * 0.78)
        rgh = lerp(st_rgh, np.float32(0.88), mg.mortar_mask)
        emi = np.zeros((size, size), dtype=np.float32)
        met = np.zeros((size, size), dtype=np.float32)

        if name in ("furnace_front_off", "furnace_front_on"):
            lit = (name == "furnace_front_on")
            # Upper smelting chamber slot + lower arched firebox opening
            upper_box = 1.0 - smoothstep(-0.012, 0.012, sdf_rounded_box(u, v, 0.5, 0.27, 0.34, 0.12, 0.02))
            lower_box = 1.0 - smoothstep(-0.012, 0.012, sdf_rounded_box(u, v, 0.5, 0.71, 0.32, 0.16, 0.06))
            # Stone lintel band separating upper & lower chambers
            openings = np.clip(np.maximum(upper_box, lower_box), 0.0, 1.0)
            dark_chamber = np.full_like(alb, (22, 22, 25))
            alb = blend_rgb(alb, dark_chamber, openings * 0.94)
            h = lerp(h, np.float32(0.10), openings)

            if lit:
                fire_n = domain_warp_fbm(size, period=9, octaves=4, warp_period=5, warp_amp=0.14, seed=seed + 53)
                # Blazing coals at bottom of lower hearth + glowing flames licking upward
                flame_y = smoothstep(0.54, 0.84, v)
                flame_core = lower_box * np.clip(0.35 + 0.55 * flame_y + 0.35 * fire_n, 0.0, 1.0)
                upper_glow = upper_box * np.clip(0.28 + 0.42 * fire_n, 0.0, 1.0)
                fire_val = np.clip(np.maximum(flame_core, upper_glow * 0.72), 0.0, 1.0)
                fire_alb = color_ramp(
                    fire_val,
                    [(0.0, (92, 18, 6)), (0.30, (216, 62, 12)), (0.65, (255, 148, 28)), (0.90, (255, 226, 102)), (1.0, (255, 252, 214))],
                    smooth=True,
                )
                alb = blend_rgb(alb, fire_alb, smoothstep(0.18, 0.52, fire_val))
                emi = np.clip(smoothstep(0.15, 0.78, fire_val) * 0.96, 0.0, 0.98).astype(np.float32)
                rgh = lerp(rgh, np.float32(0.20), smoothstep(0.25, 0.70, fire_val))
            else:
                # Subtle iron grate bars across upper slot
                bars = (np.sin(u * 2.0 * np.pi * 10.0) > 0.35).astype(np.float32) * upper_box
                alb = blend_rgb(alb, np.full_like(alb, (68, 72, 78)), bars * 0.72)
                met = (bars * 0.80).astype(np.float32)
                h = lerp(h, np.float32(0.42), bars)

        alb = apply_cavity_ao(alb, h, strength=0.26, warm_shadow_shift=False)
        alb = apply_edge_highlight(alb, h, strength=0.14)
        return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=emi, roughness=rgh, normal_strength=3.4, periodic=True)

    if name.startswith("blast_furnace_"):
        iron_alb, iron_h, iron_m, iron_r = synth_iron_metal(size, seed, dark=True)
        st_alb, st_h, st_r = synth_stone_base(size, seed + 19, smooth=True, dark=False)
        if name == "blast_furnace_top":
            frame_m, fh, groove = frame_bevel(u, v, border=0.11, bevel=0.032)
            # Riveted iron outer plate + concentric dark vent cross
            d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
            inner = 1.0 - smoothstep(0.28, 0.31, d)
            h = np.clip(iron_h * 0.45 + fh * 0.45 - inner * 0.22 - groove * 0.18, 0.06, 1.0).astype(np.float32)
            alb = blend_rgb(iron_alb, np.full_like(iron_alb, (34, 36, 42)), inner * 0.55 + groove * 0.45)
            alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=False)
            alb = apply_edge_highlight(alb, h, strength=0.16)
            return PBRMaterial(albedo=alb, height=h, metallic=iron_m, emissive=0.0, roughness=iron_r, normal_strength=3.2, periodic=True)

        # Lower smooth stone base (v > 0.56), upper riveted dark-steel blast furnace hood (v <= 0.56)
        hood = 1.0 - smoothstep(0.54, 0.58, v)
        stone_seam = (1.0 - smoothstep(0.010, 0.025, np.abs(v - 0.56)))
        alb = blend_rgb(st_alb, iron_alb, hood)
        h = lerp(st_h * 0.72, np.clip(iron_h * 0.65 + 0.30, 0.0, 1.0), hood) - 0.25 * stone_seam
        met = lerp(np.float32(0.0), iron_m, hood)
        rgh = lerp(st_r, iron_r, hood)

        if name == "blast_furnace_front_off":
            # Industrial slatted blast-furnace mouth & upper intake louvers
            hearth = 1.0 - smoothstep(-0.012, 0.012, sdf_rounded_box(u, v, 0.5, 0.73, 0.34, 0.15, 0.03))
            louvers = (np.sin(v * 2.0 * np.pi * 16.0) > 0.1).astype(np.float32) * rect_mask(u, v, 0.16, 0.16, 0.84, 0.44, 0.008)
            alb = blend_rgb(alb, np.full_like(alb, (20, 22, 26)), np.clip(hearth * 0.94 + louvers * 0.65, 0.0, 1.0))
            h = np.clip(h - 0.48 * hearth - 0.22 * louvers, 0.04, 1.0).astype(np.float32)
            met = lerp(met, np.float32(0.15), hearth)

        alb = apply_cavity_ao(alb, h, strength=0.24, warm_shadow_shift=False)
        alb = apply_edge_highlight(alb, h, strength=0.14)
        return PBRMaterial(albedo=alb, height=np.clip(h, 0.0, 1.0), metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=True)

    # Smoker (top, side, bottom, front_off): dark charred timber posts + stone smokebox!
    st_alb, st_h, st_r = synth_stone_base(size, seed, smooth=False)
    char_wood, cw_h, cw_r = synth_oak_planks(
        size, seed + 23, rows=4, cols=2, direction="vertical",
        palette=[(0.0, (40, 28, 20)), (0.35, (68, 48, 32)), (0.72, (98, 72, 48)), (1.0, (124, 94, 66))],
    )
    if name == "smoker_bottom":
        return PBRMaterial(albedo=st_alb, height=st_h, metallic=0.0, emissive=0.0, roughness=st_r, normal_strength=3.0, periodic=True)
    if name == "smoker_top":
        r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
        flue = 1.0 - smoothstep(0.24, 0.28, r)
        ring = (1.0 - smoothstep(0.27, 0.34, r)) * (1.0 - flue)
        alb = blend_rgb(st_alb, np.full_like(st_alb, (26, 26, 30)), flue * 0.94)
        alb = blend_rgb(alb, np.full_like(st_alb, (72, 74, 80)), ring * 0.78)
        h = np.clip(st_h * 0.65 + 0.25 * ring - 0.45 * flue, 0.05, 1.0).astype(np.float32)
        alb = apply_cavity_ao(alb, h, strength=0.24, warm_shadow_shift=False)
        return PBRMaterial(albedo=alb, height=h, metallic=(ring * 0.80).astype(np.float32), emissive=0.0, roughness=lerp(st_r, np.float32(0.36), ring), normal_strength=3.2, periodic=True)

    # smoker_side / smoker_front_off: oak timber frame on top/bottom/sides framing stone smoke chamber
    frame_m, fh, groove = frame_bevel(u, v, border=0.14, bevel=0.032)
    alb = blend_rgb(st_alb, char_wood, frame_m)
    h = lerp(st_h * 0.68, np.clip(cw_h * 0.72 + 0.24, 0.0, 1.0), frame_m)
    rgh = lerp(st_r, cw_r, frame_m)
    if name == "smoker_front_off":
        arch = 1.0 - smoothstep(-0.015, 0.015, sdf_rounded_box(u, v, 0.5, 0.60, 0.26, 0.22, 0.14))
        alb = blend_rgb(alb, np.full_like(alb, (18, 16, 18)), arch * 0.95)
        h = lerp(h, np.float32(0.08), arch)
    alb = apply_cavity_ao(alb, h, strength=0.24, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, h, strength=0.14)
    return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=True)


# ---------- 5. Bookshelves (5) ----------

_BOOK_SPINE_COLORS = [
    (148, 34, 34),   # crimson leather
    (36, 72, 146),   # royal navy
    (44, 112, 58),   # forest emerald
    (168, 114, 34),  # burnished amber
    (104, 46, 124),  # plum velvet
    (132, 74, 44),   # chestnut leather
    (34, 108, 116),  # deep teal
    (176, 56, 46),   # vermilion
]


def _render_book_row(
    u: np.ndarray,
    v: np.ndarray,
    v0: float,
    v1: float,
    n_books: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a row of distinct leather-bound tomes with gold-leaf spine bands."""
    h, w = u.shape
    rng = np.random.default_rng(seed)
    mask = np.zeros((h, w), dtype=np.float32)
    alb = np.zeros((h, w, 3), dtype=np.uint8)
    bh = np.full((h, w), 0.12, dtype=np.float32)
    met = np.zeros((h, w), dtype=np.float32)
    rgh = np.full((h, w), 0.85, dtype=np.float32)

    leather_grain = fbm((h, w), period=28, octaves=4, seed=seed + 19)
    # Partition [0.02, 0.98] across n_books with realistic slight width & height variation
    widths = rng.uniform(0.75, 1.25, size=n_books)
    widths = widths / widths.sum() * 0.94
    x_cur = 0.03
    for i in range(n_books):
        bw = float(widths[i])
        x0 = x_cur + 0.004
        x1 = x_cur + bw - 0.004
        x_cur += bw
        top_pad = float(rng.uniform(0.015, 0.075)) * (v1 - v0)
        by0 = v0 + top_pad
        by1 = v1 - 0.006

        in_book = (u >= x0) & (u <= x1) & (v >= by0) & (v <= by1)
        if not np.any(in_book):
            continue
        lu = np.clip((u - x0) / max(x1 - x0, 1e-5), 0.0, 1.0)
        lv = np.clip((v - by0) / max(by1 - by0, 1e-5), 0.0, 1.0)
        # Rounded cylindrical leather spine profile!
        spine_curve = np.maximum(np.sin(np.pi * lu), 0.0) ** 0.65
        base_col = _BOOK_SPINE_COLORS[int(rng.integers(0, len(_BOOK_SPINE_COLORS)))]

        # Gold-leaf decorative horizontal spine bands (2-3 ribs per book!)
        gold_band = (
            (np.abs(lv - 0.16) < 0.045)
            | (np.abs(lv - 0.82) < 0.045)
            | ((i % 2 == 0) & (np.abs(lv - 0.30) < 0.032))
        )
        # Ribbed spine elevation
        rib = np.where(gold_band, 0.12, 0.0).astype(np.float32)

        shade = (0.68 + 0.36 * spine_curve + (leather_grain - 0.5) * 0.18)
        b_rgb = np.clip(np.rint(np.array(base_col, dtype=np.float32) * shade[..., None]), 0, 255).astype(np.uint8)
        gold_rgb = np.clip(np.rint(np.array([232, 186, 62], dtype=np.float32) * (0.78 + 0.32 * spine_curve)[..., None]), 0, 255).astype(np.uint8)
        b_rgb = np.where(gold_band[..., None], gold_rgb, b_rgb)

        alb = np.where(in_book[..., None], b_rgb, alb)
        bh = np.where(in_book, np.clip(0.36 + 0.44 * spine_curve + rib, 0.0, 1.0), bh)
        met = np.where(in_book & gold_band, np.float32(0.92), met)
        rgh = np.where(in_book, np.where(gold_band, np.float32(0.20), np.float32(0.56)), rgh)
        mask = np.where(in_book, np.float32(1.0), mask)

    return alb, bh, met, rgh, mask


def gen_bookshelf(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    oak_alb, oak_h, oak_rgh = synth_oak_planks(size, seed, rows=4, cols=2, direction="horizontal")

    if name == "bookshelf":
        # Two oak shelves (v in [0.09, 0.45] and [0.55, 0.91]) packed with ornate leather tomes!
        shelf1 = rect_mask(u, v, 0.0, 0.085, 1.0, 0.46, 0.004)
        shelf2 = rect_mask(u, v, 0.0, 0.545, 1.0, 0.915, 0.004)
        cavities = np.clip(np.maximum(shelf1, shelf2), 0.0, 1.0)

        alb = blend_rgb(oak_alb, np.full_like(oak_alb, (24, 16, 12)), cavities * 0.92)
        h = lerp(np.clip(oak_h * 0.8 + 0.18, 0.0, 1.0), np.float32(0.08), cavities)
        met = np.zeros((size, size), dtype=np.float32)
        rgh = lerp(oak_rgh, np.float32(0.92), cavities)

        b1_alb, b1_h, b1_m, b1_r, m1 = _render_book_row(u, v, 0.095, 0.455, 7, seed + 11)
        b2_alb, b2_h, b2_m, b2_r, m2 = _render_book_row(u, v, 0.555, 0.91, 7, seed + 37)

        for b_a, b_h, b_m, b_r, bm in ((b1_alb, b1_h, b1_m, b1_r, m1), (b2_alb, b2_h, b2_m, b2_r, m2)):
            alb = blend_rgb(alb, b_a, bm)
            h = lerp(h, b_h, bm)
            met = lerp(met, b_m, bm)
            rgh = lerp(rgh, b_r, bm)

        alb = apply_cavity_ao(alb, h, strength=0.24, warm_shadow_shift=True)
        alb = apply_edge_highlight(alb, h, strength=0.12)
        return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=True)

    if name in ("chiseled_bookshelf_top", "chiseled_bookshelf_side"):
        frame_m, fh, groove = frame_bevel(u, v, border=0.08, bevel=0.028)
        h = np.clip(oak_h * 0.65 + fh * 0.35 - groove * 0.18, 0.06, 1.0).astype(np.float32)
        alb = blend_rgb(oak_alb, np.full_like(oak_alb, (78, 52, 28)), groove * 0.55)
        alb = apply_cavity_ao(alb, h, strength=0.20, warm_shadow_shift=True)
        return PBRMaterial(albedo=alb, height=h, metallic=0.0, emissive=0.0, roughness=oak_rgh, normal_strength=3.0, periodic=True)

    # chiseled_bookshelf_empty / chiseled_bookshelf_occupied (2 rows x 3 cubbies)
    occupied = (name == "chiseled_bookshelf_occupied")
    cubbies = np.zeros((size, size), dtype=np.float32)
    alb = oak_alb.copy()
    h = np.clip(oak_h * 0.78 + 0.18, 0.0, 1.0).astype(np.float32)
    met = np.zeros((size, size), dtype=np.float32)
    rgh = oak_rgh.copy()

    xs = [(0.07, 0.31), (0.38, 0.62), (0.69, 0.93)]
    ys = [(0.08, 0.45), (0.55, 0.92)]
    slot_idx = 0
    for y0, y1 in ys:
        for x0, x1 in xs:
            m = rect_mask(u, v, x0, y0, x1, y1, 0.005)
            cubbies = np.maximum(cubbies, m)
            alb = blend_rgb(alb, np.full_like(alb, (22, 14, 10)), m * 0.94)
            h = lerp(h, np.float32(0.08), m)
            if occupied:
                # 2 ornate books standing inside each cubby
                lu = np.clip((u - x0) / (x1 - x0), 0.0, 1.0)
                lv = np.clip((v - y0) / (y1 - y0), 0.0, 1.0)
                in_slot = (u >= x0 + 0.01) & (u <= x1 - 0.01) & (v >= y0 + 0.025) & (v <= y1 - 0.008)
                col = _BOOK_SPINE_COLORS[slot_idx % len(_BOOK_SPINE_COLORS)]
                curve = np.maximum(np.sin(np.pi * np.clip((lu - 0.04) / 0.92, 0.0, 1.0)), 0.0) ** 0.6
                gold = (np.abs(lv - 0.22) < 0.06) | (np.abs(lv - 0.78) < 0.06)
                b_rgb = np.clip(np.rint(np.array(col, dtype=np.float32) * (0.68 + 0.38 * curve)[..., None]), 0, 255).astype(np.uint8)
                g_rgb = np.clip(np.rint(np.array([236, 190, 64], dtype=np.float32) * (0.76 + 0.30 * curve)[..., None]), 0, 255).astype(np.uint8)
                b_rgb = np.where(gold[..., None], g_rgb, b_rgb)
                alb = np.where(in_slot[..., None], b_rgb, alb)
                h = np.where(in_slot, np.clip(0.45 + 0.38 * curve, 0.0, 1.0), h)
                met = np.where(in_slot & gold, np.float32(0.92), met)
                rgh = np.where(in_slot, np.where(gold, np.float32(0.20), np.float32(0.55)), rgh)
            slot_idx += 1

    alb = apply_cavity_ao(alb, h, strength=0.24, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, h, strength=0.13)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.4, periodic=True)


# ---------- 6. Enchanting Table (3) ----------

def gen_enchanting_table(face: str, size: int) -> PBRMaterial:
    seed = seed_for(f"enchanting_table_{face}")
    u, v = uv_grid(size)
    obs_alb, obs_h, obs_rgh, _ = synth_obsidian_base(size, seed_for("obsidian"), crying=False)

    if face == "bottom":
        return PBRMaterial(albedo=obs_alb, height=obs_h, metallic=0.0, emissive=0.0, roughness=obs_rgh, normal_strength=3.2, periodic=True)

    # Plush royal crimson woven velvet cloth + embroidered gold filigree + inlaid cut diamonds!
    w_h, _, _ = weave_pattern(size, threads_x=32, threads_y=32, seed=seed + 11)
    velvet_f = fbm(size, period=10, octaves=4, seed=seed + 29)
    velvet_alb = color_ramp(
        np.clip(0.35 + 0.38 * w_h + 0.27 * velvet_f, 0.0, 1.0),
        [(0.0, (78, 8, 16)), (0.35, (132, 16, 28)), (0.72, (176, 26, 40)), (1.0, (214, 52, 62))],
        smooth=True,
    )
    gold_alb = color_ramp(velvet_f, [(0.0, (186, 132, 24)), (0.5, (244, 198, 56)), (1.0, (255, 238, 134))], smooth=True)
    dia_alb = color_ramp(velvet_f, [(0.0, (34, 186, 198)), (0.5, (92, 242, 238)), (1.0, (218, 255, 252))], smooth=True)

    if face == "top":
        d = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
        cloth = 1.0 - smoothstep(0.32, 0.35, d)
        gold_border = (1.0 - smoothstep(0.012, 0.028, np.abs(d - 0.32))) + (1.0 - smoothstep(0.008, 0.020, np.abs(d - 0.20)))
        gold_border = np.clip(gold_border, 0.0, 1.0)
        # 4 gleaming inlaid cut diamond corner accents!
        dia = np.zeros((size, size), dtype=np.float32)
        for cx, cy in [(0.125, 0.125), (0.875, 0.125), (0.125, 0.875), (0.875, 0.875)]:
            dd = np.abs(u - cx) + np.abs(v - cy)
            dia = np.maximum(dia, 1.0 - smoothstep(0.085, 0.105, dd))

        alb = blend_rgb(obs_alb, velvet_alb, cloth)
        alb = blend_rgb(alb, gold_alb, gold_border * 0.92)
        alb = blend_rgb(alb, dia_alb, dia)
        h = np.clip(obs_h * 0.55 + 0.30 * cloth * (0.65 + 0.35 * w_h) + 0.18 * gold_border + 0.28 * dia, 0.05, 1.0).astype(np.float32)
        met = np.clip(gold_border * 0.92, 0.0, 0.95).astype(np.float32)
        rgh = lerp(obs_rgh, np.float32(0.84), cloth)
        rgh = lerp(rgh, np.float32(0.18), gold_border)
        rgh = lerp(rgh, np.float32(0.07), dia)
        # Arcane shimmer on diamond inlays & inner golden sigil
        emi = np.clip(dia * 0.48 + gold_border * 0.22, 0.0, 0.65).astype(np.float32)
    else:
        # enchanting_table_side: exact vanilla UV rows y in [4/16, 16/16)!
        # Rows 4..8: draped crimson velvet valance with scalloped gold fringe & diamond corner gems; rows 8..16: obsidian base!
        scallop = 0.50 + 0.055 * np.cos((u - 0.5) * 2.0 * np.pi * 2.0)
        cloth = 1.0 - smoothstep(-0.025, 0.025, v - scallop)
        gold_hem = (1.0 - smoothstep(0.010, 0.026, np.abs(v - scallop))) + (1.0 - smoothstep(0.008, 0.022, np.abs(v - 4.5 / 16.0)))
        gold_hem = np.clip(gold_hem, 0.0, 1.0)
        dia_l = 1.0 - smoothstep(0.075, 0.095, np.abs(u - 0.11) + np.abs(v - 0.36))
        dia_r = 1.0 - smoothstep(0.075, 0.095, np.abs(u - 0.89) + np.abs(v - 0.36))
        dia = np.maximum(dia_l, dia_r)

        alb = blend_rgb(obs_alb, velvet_alb, cloth)
        alb = blend_rgb(alb, gold_alb, gold_hem * 0.92)
        alb = blend_rgb(alb, dia_alb, dia)
        h = np.clip(obs_h * 0.60 + 0.28 * cloth * (0.65 + 0.35 * w_h) + 0.16 * gold_hem + 0.28 * dia, 0.05, 1.0).astype(np.float32)
        met = np.clip(gold_hem * 0.92, 0.0, 0.95).astype(np.float32)
        rgh = lerp(obs_rgh, np.float32(0.84), cloth)
        rgh = lerp(rgh, np.float32(0.18), gold_hem)
        rgh = lerp(rgh, np.float32(0.07), dia)
        emi = np.clip(dia * 0.52 + gold_hem * 0.18, 0.0, 0.65).astype(np.float32)

    alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, h, strength=0.14)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=emi, roughness=rgh, normal_strength=3.2, periodic=True)


# ---------- 7. Barrel (4) ----------

def gen_barrel(face: str, size: int) -> PBRMaterial:
    seed = seed_for(f"barrel_{face}")
    u, v = uv_grid(size)
    spruce_pal = [
        (0.00, (66, 44, 24)),
        (0.28, (98, 68, 38)),
        (0.58, (128, 92, 54)),
        (0.84, (154, 114, 70)),
        (1.00, (176, 136, 88)),
    ]
    stave_dir = "vertical" if face == "side" else "horizontal"
    wood_alb, wood_h, wood_r = synth_oak_planks(size, seed, rows=6 if face == "side" else 4, cols=1 if face == "side" else 2, direction=stave_dir, palette=spruce_pal)
    iron_alb, iron_h, iron_m, iron_r = synth_iron_metal(size, seed + 29, dark=True)

    if face == "bottom":
        frame_m, fh, groove = frame_bevel(u, v, border=0.07, bevel=0.025)
        h = np.clip(wood_h * 0.72 + fh * 0.28, 0.06, 1.0).astype(np.float32)
        return PBRMaterial(albedo=wood_alb, height=h, metallic=0.0, emissive=0.0, roughness=wood_r, normal_strength=3.0, periodic=True)

    if face == "side":
        # Two riveted dark-iron forged hoops wrapping vertical coopered spruce staves!
        hoop1 = 1.0 - smoothstep(0.036, 0.048, np.abs(v - 0.21))
        hoop2 = 1.0 - smoothstep(0.036, 0.048, np.abs(v - 0.79))
        hoops = np.clip(np.maximum(hoop1, hoop2), 0.0, 1.0)
        # Rivets spaced periodically along each hoop
        riv = np.zeros((size, size), dtype=np.float32)
        for rx in (0.125, 0.375, 0.625, 0.875):
            for ry in (0.21, 0.79):
                rr = np.sqrt((u - rx) ** 2 + (v - ry) ** 2)
                riv = np.maximum(riv, np.sqrt(np.clip(1.0 - (rr / 0.022) ** 2, 0.0, 1.0)))
        alb = blend_rgb(wood_alb, iron_alb, hoops)
        h = lerp(wood_h * 0.74, np.clip(iron_h * 0.30 + 0.66 + riv * 0.16, 0.0, 1.0), hoops)
        met = lerp(np.float32(0.0), iron_m, hoops)
        rgh = lerp(wood_r, iron_r, hoops)
    elif face == "top":
        frame_m, fh, groove = frame_bevel(u, v, border=0.10, bevel=0.030)
        # Recessed dark iron handle bar in upper center
        handle = 1.0 - smoothstep(-0.010, 0.010, sdf_rounded_box(u, v, 0.5, 0.27, 0.14, 0.035, 0.015))
        alb = blend_rgb(wood_alb, np.full_like(wood_alb, (48, 32, 18)), groove * 0.70)
        alb = blend_rgb(alb, iron_alb, handle)
        h = np.clip(wood_h * 0.68 + fh * 0.28 - groove * 0.22 + handle * 0.20, 0.06, 1.0).astype(np.float32)
        met = (handle * iron_m).astype(np.float32)
        rgh = lerp(wood_r, iron_r, handle)
    else:  # top_open
        frame_m, fh, groove = frame_bevel(u, v, border=0.12, bevel=0.030)
        interior = 1.0 - frame_m
        # Dark hollow barrel interior with shadowed plank bottom
        inner_wood = np.clip(wood_alb.astype(np.float32) * 0.26, 0, 255).astype(np.uint8)
        alb = blend_rgb(inner_wood, wood_alb, frame_m)
        h = lerp(np.float32(0.10), np.clip(wood_h * 0.50 + fh * 0.45, 0.0, 1.0), frame_m)
        met = np.zeros((size, size), dtype=np.float32)
        rgh = lerp(np.float32(0.92), wood_r, frame_m)

    alb = apply_cavity_ao(alb, h, strength=0.24, warm_shadow_shift=True)
    alb = apply_edge_highlight(alb, h, strength=0.13)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=True)


# ---------- 8. Chest Block Icons (7) & World Chest Entities (5) ----------

def _ender_chest_surface(h: int, w: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deep arcane obsidian-teal Ender Chest panel surface (returns alb, height, met, rgh, emi)."""
    swirl = domain_warp_fbm((h, w), period=8, octaves=5, warp_period=4, warp_amp=0.14, seed=seed)
    vor = voronoi((h, w), cells=10, jitter=0.88, seed=seed + 19, warp_amp=0.035, warp_period=6)
    cracks = 1.0 - smoothstep(0.0, 0.10, vor.edge)
    height = np.clip(0.68 - 0.34 * cracks + (swirl - 0.5) * 0.18, 0.06, 1.0).astype(np.float32)
    alb = color_ramp(
        np.clip(0.32 + 0.44 * swirl + 0.24 * vor.cell_id - 0.35 * cracks, 0.0, 1.0),
        [(0.0, (6, 14, 18)), (0.30, (14, 34, 38)), (0.62, (24, 58, 62)), (0.86, (40, 92, 94)), (1.0, (68, 134, 132))],
        smooth=True,
    )
    # Subtle glowing cyan-emerald arcane vein shimmer inside fractures
    glow = cracks * smoothstep(0.45, 0.85, swirl)
    alb = blend_rgb(alb, np.full_like(alb, (62, 232, 212)), glow * 0.65)
    emi = np.clip(glow * 0.72, 0.0, 0.78).astype(np.float32)
    met = np.zeros((h, w), dtype=np.float32)
    rgh = np.clip(0.24 + 0.28 * cracks + (1.0 - swirl) * 0.10, 0.16, 0.68).astype(np.float32)
    return alb, height, met, rgh, emi


def gen_chest_block(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    is_ender = name.startswith("ender_")
    is_trapped = name.startswith("trapped_")
    is_front = name.endswith("_front")
    is_top = name.endswith("_top")

    frame_m, fh, groove = frame_bevel(u, v, border=0.095, bevel=0.030)
    iron_alb, iron_h, iron_m, iron_r = synth_iron_metal(size, seed + 17, dark=True)

    if is_ender:
        alb, h, met, rgh, emi = _ender_chest_surface(size, size, seed)
        # Ornate dark-obsidian trim + gleaming metallic golden latch
        alb = blend_rgb(alb, np.full_like(alb, (14, 24, 28)), frame_m * 0.55)
        h = np.clip(h * 0.65 + fh * 0.35, 0.06, 1.0).astype(np.float32)
        latch_col = (232, 198, 72)
    else:
        chest_wood_pal = [
            (0.00, (78, 46, 16)),
            (0.28, (124, 78, 28)),
            (0.58, (164, 108, 42)),
            (0.84, (194, 136, 58)),
            (1.00, (218, 162, 82)),
        ]
        alb, h, rgh = synth_oak_planks(size, seed, rows=4, cols=2, direction="horizontal", palette=chest_wood_pal)
        alb = blend_rgb(alb, iron_alb, frame_m * 0.72)
        h = lerp(h * 0.72, np.clip(fh * 0.85 + 0.12, 0.0, 1.0), frame_m)
        met = (frame_m * 0.65).astype(np.float32)
        rgh = lerp(rgh, iron_r, frame_m * 0.72)
        emi = np.zeros((size, size), dtype=np.float32)
        latch_col = (214, 218, 224)

    if not is_top:
        # Lid seam line at v = 0.32
        lid_seam = 1.0 - smoothstep(0.010, 0.025, np.abs(v - 0.32))
        alb = blend_rgb(alb, np.full_like(alb, (22, 18, 16)), lid_seam * 0.85)
        h = np.clip(h - 0.30 * lid_seam, 0.05, 1.0).astype(np.float32)

    if is_front:
        # Metallic lock clasp centered on lid seam!
        clasp = 1.0 - smoothstep(-0.010, 0.010, sdf_rounded_box(u, v, 0.5, 0.36, 0.085, 0.13, 0.015))
        if is_trapped:
            ring = 1.0 - smoothstep(-0.010, 0.010, sdf_rounded_box(u, v, 0.5, 0.36, 0.115, 0.155, 0.02))
            ring = np.clip(ring - clasp, 0.0, 1.0)
            alb = blend_rgb(alb, np.full_like(alb, (186, 36, 26)), ring * 0.88)
        alb = blend_rgb(alb, np.full_like(alb, latch_col), clasp * 0.94)
        h = lerp(h, np.float32(0.92), clasp)
        met = lerp(met, np.float32(0.95), clasp)
        rgh = lerp(rgh, np.float32(0.18), clasp)

    alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=not is_ender)
    alb = apply_edge_highlight(alb, h, strength=0.14)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=emi, roughness=rgh, normal_strength=3.2, periodic=True)


def gen_chest_entity(variant: str, target_hw: Tuple[int, int]) -> PBRMaterial:
    """
    UV-strict illustrated-HD PBR generator for all 5 placed World Chest entities:
      - normal (1028x1028), double_normal (514x1028), ender (1028x1028),
        trapped (1028x1028), trapped_double (514x1028).
    Strictly preserves EVERY vanilla UV island (lock latch + lid + base) via atlas.py!
    """
    vrel = f"textures/entity/chest/{variant}.png"
    seed = seed_for(f"entity_chest_{variant}")
    th, tw = target_hw
    ref = load_vanilla_ref(REF_ROOT / vrel)
    guide = upscale_vanilla_guide(ref, target_size=(th, tw), alpha_mode="cutout")
    alpha_u8 = np.where(guide.alpha_u8 >= 128, np.uint8(255), np.uint8(0))
    u, v = uv_grid((th, tw))

    is_ender = (variant == "ender")
    is_trapped = ("trapped" in variant)
    is_double = ("double" in variant)

    # Exact vanilla UV layout:
    # Single chest (64x64): latch in x=[0,6) y=[0,5); lid & base in x=[0,56) y=[0,43)
    # Double chest (128x64): latch in x=[0,6) y=[0,5); lid & base in x=[0,88) y=[0,43)
    ref_w = float(ref.width)
    ref_h = float(ref.height)
    px_x = u * ref_w
    px_y = v * ref_h
    latch_mask = ((px_x < 6.0) & (px_y < 5.0)).astype(np.float32)

    # Identify border/trim regions directly from vanilla luminance + crisp panel bevels!
    g_rgb = guide.nearest_rgb.astype(np.float32)
    g_lum = g_rgb.mean(axis=-1) / 255.0

    # Procedural fine wood / arcane obsidian base at full (th, tw) resolution
    grain = anisotropic_grain((th, tw), direction="horizontal", freq_along=6, freq_across=52, warp_amp=0.02, octaves=4, seed=seed)
    fine = fbm((th, tw), period=(24 if is_double else 16, 16), octaves=4, seed=seed + 23)

    # Detect dark metal trim border from vanilla guide (or exact panel borders!)
    if is_ender:
        e_alb, e_h, e_m, e_r, e_emi = _ender_chest_surface(th, tw, seed)
        # Preserve exact vanilla rim vs bright arcane panel shading
        dark_trim = smoothstep(0.16, 0.08, g_lum) * (1.0 - latch_mask)
        teal_gem = smoothstep(0.26, 0.44, g_lum) * (1.0 - latch_mask)
        alb = blend_rgb(e_alb, np.full_like(e_alb, (10, 18, 22)), dark_trim * 0.65)
        alb = blend_rgb(alb, np.full_like(e_alb, (52, 168, 156)), teal_gem * 0.55)
        # Gleaming 24k gold clasp on Ender Chest!
        gold_latch = color_ramp(np.clip(0.4 + 0.4 * grain + 0.2 * fine, 0.0, 1.0), [(0.0, (176, 128, 24)), (0.5, (238, 198, 62)), (1.0, (255, 242, 146))], smooth=True)
        alb = blend_rgb(alb, gold_latch, latch_mask)
        height = np.clip(e_h * 0.72 + 0.22 * dark_trim + 0.26 * latch_mask + (grain - 0.5) * 0.08, 0.05, 1.0).astype(np.float32)
        met = np.clip(latch_mask * 0.96 + dark_trim * 0.35, 0.0, 0.98).astype(np.float32)
        rgh = lerp(e_r, np.float32(0.18), latch_mask)
        emi = np.clip(np.maximum(e_emi, teal_gem * 0.78) * (1.0 - latch_mask), 0.0, 0.92).astype(np.float32)
    else:
        # Warm handcrafted oak chest with dark forged-iron corner strapping & silver-steel latch!
        iron_rim = smoothstep(0.28, 0.16, g_lum) * (1.0 - latch_mask)
        # Detect subtle crimson trapped-chest highlight directly from vanilla R-G excess!
        red_hint = smoothstep(22.0, 48.0, g_rgb[..., 0] - g_rgb[..., 1]) * (1.0 - latch_mask) if is_trapped else np.zeros((th, tw), dtype=np.float32)

        wood_field = np.clip(0.30 + 0.44 * grain + 0.26 * fine + (g_lum - 0.38) * 0.65, 0.0, 1.0)
        wood_alb = color_ramp(
            wood_field,
            [(0.0, (74, 44, 16)), (0.28, (124, 78, 28)), (0.58, (164, 108, 42)), (0.84, (194, 136, 58)), (1.0, (218, 162, 82))],
            smooth=True,
        )
        iron_alb = color_ramp(np.clip(0.4 + 0.4 * grain + 0.2 * fine, 0.0, 1.0), [(0.0, (32, 34, 38)), (0.5, (58, 62, 68)), (1.0, (92, 98, 106))], smooth=True)
        latch_alb = color_ramp(np.clip(0.4 + 0.4 * grain + 0.2 * fine, 0.0, 1.0), [(0.0, (144, 148, 154)), (0.5, (198, 204, 212)), (1.0, (242, 246, 252))], smooth=True)

        alb = blend_rgb(wood_alb, iron_alb, iron_rim * 0.90)
        if is_trapped:
            alb = blend_rgb(alb, np.full_like(alb, (176, 36, 28)), red_hint * 0.80)
        alb = blend_rgb(alb, latch_alb, latch_mask)

        height = np.clip(0.44 + 0.24 * grain + 0.22 * iron_rim + 0.30 * latch_mask, 0.06, 1.0).astype(np.float32)
        met = np.clip(iron_rim * 0.84 + latch_mask * 0.95, 0.0, 0.96).astype(np.float32)
        rgh = lerp(np.clip(0.62 + (1.0 - grain) * 0.16, 0.48, 0.84), np.float32(0.32), iron_rim)
        rgh = lerp(rgh, np.float32(0.20), latch_mask)
        emi = np.zeros((th, tw), dtype=np.float32)

    alb = apply_cavity_ao(alb, height, strength=0.18, warm_shadow_shift=not is_ender, periodic=False)
    alb = apply_edge_highlight(alb, height, strength=0.12, periodic=False)
    mat = PBRMaterial(albedo=alb, height=height, metallic=met, emissive=emi, roughness=rgh, normal_strength=3.0, periodic=False)
    return apply_uv_mask(mat, alpha_u8, bleed_rgb=True)


# ---------- 9. Smithing Table (4), Anvil (2), Stonecutter (3) ----------

def gen_smithing_table(face: str, size: int) -> PBRMaterial:
    seed = seed_for(f"smithing_table_{face}")
    u, v = uv_grid(size)
    iron_alb, iron_h, iron_m, iron_r = synth_iron_metal(size, seed, dark=True)
    crimson_wood_pal = [
        (0.00, (36, 14, 22)),
        (0.32, (62, 24, 36)),
        (0.68, (88, 36, 52)),
        (1.00, (118, 52, 70)),
    ]
    wood_alb, wood_h, wood_r = synth_oak_planks(size, seed + 19, rows=4, cols=2, direction="vertical", palette=crimson_wood_pal)

    if face == "bottom":
        return PBRMaterial(albedo=wood_alb, height=wood_h, metallic=0.0, emissive=0.0, roughness=wood_r, normal_strength=3.0, periodic=True)

    if face == "top":
        frame_m, fh, groove = frame_bevel(u, v, border=0.09, bevel=0.032)
        # Forged blacksmith top plate with subtle embossed hammer & tongs tool silhouettes!
        h_head = rect_mask(u, v, 0.24, 0.24, 0.46, 0.36, 0.008)
        h_shaft = rect_mask(u, v, 0.32, 0.36, 0.38, 0.76, 0.006)
        tongs_l = 1.0 - smoothstep(0.015, 0.028, sdf_segment(u, v, 0.56, 0.24, 0.74, 0.76))
        tongs_r = 1.0 - smoothstep(0.015, 0.028, sdf_segment(u, v, 0.74, 0.24, 0.56, 0.76))
        tools = np.clip(np.maximum.reduce([h_head, h_shaft, tongs_l, tongs_r]), 0.0, 1.0)
        alb = blend_rgb(iron_alb, np.full_like(iron_alb, (162, 168, 178)), tools * 0.55)
        alb = blend_rgb(alb, np.full_like(iron_alb, (28, 30, 36)), groove * 0.70)
        h = np.clip(iron_h * 0.45 + fh * 0.40 + tools * 0.22 - groove * 0.20, 0.06, 1.0).astype(np.float32)
        alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=False)
        alb = apply_edge_highlight(alb, h, strength=0.16)
        return PBRMaterial(albedo=alb, height=h, metallic=np.clip(iron_m + tools * 0.06, 0.0, 0.98), emissive=0.0, roughness=lerp(iron_r, np.float32(0.24), tools), normal_strength=3.2, periodic=True)

    # front & side: riveted forged-iron top apron (v < 0.30) over crimson-mahogany timber base!
    apron = 1.0 - smoothstep(0.28, 0.32, v)
    alb = blend_rgb(wood_alb, iron_alb, apron)
    h = lerp(wood_h * 0.72, np.clip(iron_h * 0.50 + 0.46, 0.0, 1.0), apron)
    met = lerp(np.float32(0.0), iron_m, apron)
    rgh = lerp(wood_r, iron_r, apron)
    if face == "front":
        # Hanging forged iron blacksmith hammer & tongs rack on front!
        rack = rect_mask(u, v, 0.20, 0.40, 0.80, 0.47, 0.006)
        hang1 = rect_mask(u, v, 0.30, 0.47, 0.37, 0.82, 0.006)
        hang2 = rect_mask(u, v, 0.63, 0.47, 0.70, 0.80, 0.006)
        fixtures = np.clip(np.maximum.reduce([rack, hang1, hang2]), 0.0, 1.0)
        alb = blend_rgb(alb, iron_alb, fixtures)
        h = lerp(h, np.float32(0.84), fixtures)
        met = lerp(met, iron_m, fixtures)
        rgh = lerp(rgh, iron_r, fixtures)
    alb = apply_cavity_ao(alb, h, strength=0.24, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, h, strength=0.14)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=True)


def gen_anvil(name: str, size: int) -> PBRMaterial:
    seed = seed_for(name)
    u, v = uv_grid(size)
    alb, h, met, rgh = synth_iron_metal(size, seed, dark=True)
    # Heavy hammered cast-iron anvil surface with subtle forged hammer dimples
    if name == "anvil_top_damaged_0":
        # Exact visible UV region x in [3/16, 13/16) — beveled forged face rim
        d_x = np.minimum(np.abs(u - 3.0 / 16.0), np.abs(u - 13.0 / 16.0))
        d_y = np.minimum(v, 1.0 - v)
        rim = 1.0 - smoothstep(0.0, 0.04, np.minimum(d_x, d_y))
        h = np.clip(h * 0.75 + 0.18 - 0.16 * rim, 0.06, 1.0).astype(np.float32)
        alb = blend_rgb(alb, np.full_like(alb, (124, 130, 140)), (1.0 - rim) * 0.14)
    else:
        frame_m, fh, groove = frame_bevel(u, v, border=0.08, bevel=0.03)
        h = np.clip(h * 0.65 + fh * 0.35, 0.06, 1.0).astype(np.float32)
    alb = apply_cavity_ao(alb, h, strength=0.20, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, h, strength=0.16)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.0, periodic=True)


def gen_stonecutter(face: str, size: int) -> PBRMaterial:
    seed = seed_for(f"stonecutter2_{face}")
    u, v = uv_grid(size)
    st_alb, st_h, st_r = synth_stone_base(size, seed, smooth=(face == "top"))
    iron_alb, iron_h, iron_m, iron_r = synth_iron_metal(size, seed + 29, dark=True)

    if face == "bottom":
        return PBRMaterial(albedo=st_alb, height=st_h, metallic=0.0, emissive=0.0, roughness=st_r, normal_strength=3.0, periodic=True)

    if face == "top":
        frame_m, fh, groove = frame_bevel(u, v, border=0.08, bevel=0.025)
        # Central recessed steel sawblade track slot + 4 corner bolt brackets
        slot = rect_mask(u, v, 0.12, 0.455, 0.88, 0.545, 0.005)
        slot_rim = rect_mask(u, v, 0.10, 0.43, 0.90, 0.57, 0.005) * (1.0 - slot)
        alb = blend_rgb(st_alb, iron_alb, slot_rim * 0.85)
        alb = blend_rgb(alb, np.full_like(st_alb, (18, 20, 24)), slot * 0.96)
        h = np.clip(st_h * 0.55 + fh * 0.35 + 0.14 * slot_rim - 0.55 * slot, 0.04, 1.0).astype(np.float32)
        met = (slot_rim * iron_m).astype(np.float32)
        rgh = lerp(st_r, iron_r, slot_rim)
    else:  # side: exact visible UV rows y in [7/16, 16/16)!
        # Dark stone architectural arch & corner pilasters inside rows [7/16, 16/16)
        top_lip = rect_mask(u, v, 0.0, 0.43, 1.0, 0.56, 0.006)
        side_cols = np.maximum(rect_mask(u, v, 0.0, 0.43, 0.18, 1.0, 0.006), rect_mask(u, v, 0.82, 0.43, 1.0, 1.0, 0.006))
        mid_band = rect_mask(u, v, 0.0, 0.56, 1.0, 0.68, 0.006)
        dark_trim = np.clip(np.maximum(side_cols, mid_band), 0.0, 1.0)
        alb = blend_rgb(st_alb, np.full_like(st_alb, (72, 74, 78)), dark_trim * 0.65)
        alb = blend_rgb(alb, iron_alb, top_lip * 0.40)
        h = np.clip(st_h * 0.60 + 0.25 * top_lip + 0.14 * side_cols - 0.18 * mid_band, 0.06, 1.0).astype(np.float32)
        met = (top_lip * 0.40).astype(np.float32)
        rgh = lerp(st_r, np.float32(0.50), top_lip * 0.5)

    alb = apply_cavity_ao(alb, h, strength=0.22, warm_shadow_shift=False)
    alb = apply_edge_highlight(alb, h, strength=0.14)
    return PBRMaterial(albedo=alb, height=h, metallic=met, emissive=0.0, roughness=rgh, normal_strength=3.2, periodic=True)


# ---------- Registry Dispatcher ----------

def build_utility_workstations_registry() -> Dict[str, callable]:
    reg: Dict[str, callable] = {
        "redstone_lamp_off": lambda s: gen_redstone_lamp(False, s),
        "redstone_lamp_on": lambda s: gen_redstone_lamp(True, s),
    }
    for t in ("torch_on", "soul_torch", "redstone_torch_on", "redstone_torch_off", "copper_torch"):
        reg[t] = (lambda n: lambda s: gen_torch(n, s))(t)
    for f in ("top", "front", "side"):
        reg[f"crafting_table_{f}"] = (lambda fc: lambda s: gen_crafting_table(fc, s))(f)
    for fn in (
        "furnace_top", "furnace_side", "furnace_front_off", "furnace_front_on",
        "blast_furnace_top", "blast_furnace_side", "blast_furnace_front_off",
        "smoker_top", "smoker_side", "smoker_bottom", "smoker_front_off",
    ):
        reg[fn] = (lambda n: lambda s: gen_furnace_family(n, s))(fn)
    for bs in ("bookshelf", "chiseled_bookshelf_top", "chiseled_bookshelf_side", "chiseled_bookshelf_empty", "chiseled_bookshelf_occupied"):
        reg[bs] = (lambda n: lambda s: gen_bookshelf(n, s))(bs)
    for f in ("top", "side", "bottom"):
        reg[f"enchanting_table_{f}"] = (lambda fc: lambda s: gen_enchanting_table(fc, s))(f)
    for f in ("top", "top_open", "side", "bottom"):
        reg[f"barrel_{f}"] = (lambda fc: lambda s: gen_barrel(fc, s))(f)
    for ch in ("chest_top", "chest_side", "chest_front", "trapped_chest_front", "ender_chest_top", "ender_chest_side", "ender_chest_front"):
        reg[ch] = (lambda n: lambda s: gen_chest_block(n, s))(ch)
    for f in ("top", "front", "side", "bottom"):
        reg[f"smithing_table_{f}"] = (lambda fc: lambda s: gen_smithing_table(fc, s))(f)
    for a in ("anvil_base", "anvil_top_damaged_0"):
        reg[a] = (lambda n: lambda s: gen_anvil(n, s))(a)
    for f in ("top", "side", "bottom"):
        reg[f"stonecutter2_{f}"] = (lambda fc: lambda s: gen_stonecutter(fc, s))(f)

    # 5 World Chest Entities (accept (th, tw) tuple or int — we dispatch with target_hw from inventory!)
    reg["entity/chest/normal"] = lambda hw: gen_chest_entity("normal", hw)
    reg["entity/chest/double_normal"] = lambda hw: gen_chest_entity("double_normal", hw)
    reg["entity/chest/ender"] = lambda hw: gen_chest_entity("ender", hw)
    reg["entity/chest/trapped"] = lambda hw: gen_chest_entity("trapped", hw)
    reg["entity/chest/trapped_double"] = lambda hw: gen_chest_entity("trapped_double", hw)
    return reg
