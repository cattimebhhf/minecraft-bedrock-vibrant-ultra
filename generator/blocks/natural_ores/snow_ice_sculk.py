"""
snow_ice_sculk.py - Procedural PBR synthesis for all 21 Snow, Powder Snow,
Ice, Packed Ice, Blue Ice, Frosted Ice (0..3), and static Sculk textures.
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
    ridged_fbm,
    smoothstep,
    value_fbm,
    vibrant_harmonize,
    voronoi,
)

from .common import (
    get_snow_base,
    mix_rgb,
    seed_for,
    uv_grids,
    vanilla_cutout_alpha,
    vanilla_sculpt_guide,
)


# ---------- Snow & Ice Family ----------

def gen_snow(size: int) -> PBRMaterial:
    return get_snow_base(size, powdery=False)


def gen_powder_snow(size: int) -> PBRMaterial:
    return get_snow_base(size, powdery=True)


def _synth_glacial_ice(
    size: int,
    seed: int,
    palette,
    translucent: bool = False,
    base_alpha: float = 190.0,
    frost_stage: int = 0,
    base_roughness: float = 0.08,
    sss_level: float = 0.84,
) -> PBRMaterial:
    """
    Crisp crystalline glacial ice with internal refracted fracture planes,
    trapped frost micro-bubbles, glossy low roughness, and icy subsurface scattering (MERS).
    """
    u, v = uv_grids(size)
    # Angular internal ice stress fractures & broad glacial crystal panes
    panes = voronoi(size, cells=7, jitter=0.86, seed=seed + 11, metric="manhattan", warp_amp=0.025, warp_period=4)
    fract_1 = domain_warp_fbm(size, period=(6, 10), octaves=4, persistence=0.55, warp_period=3, warp_amp=0.075, seed=seed + 29, mode="ridged")
    fract_2 = ridged_fbm(size, period=14, octaves=4, persistence=0.55, seed=seed + 53)
    # Diagonal specular ice sheen streaks (classic Minecraft crystalline diagonal gleam!)
    diag_phase = (u * 2.0 + v * 2.0 + (fbm(size, period=4, octaves=3, seed=seed + 71) - 0.5) * 0.45) * 2.0 * np.pi
    glint_bands = np.power(0.5 + 0.5 * np.sin(diag_phase), 3.0).astype(np.float32)

    bubbles = voronoi(size, cells=34, jitter=0.92, seed=seed + 97)
    air_bubbles = (1.0 - smoothstep(0.05, 0.22, bubbles.f1)) * smoothstep(0.76, 0.92, bubbles.cell_id)

    internal_cracks = np.clip(
        smoothstep(0.76, 0.93, fract_1) * 0.85
        + smoothstep(0.80, 0.95, fract_2) * 0.55
        + (1.0 - smoothstep(0.015, 0.06, panes.edge)) * 0.50,
        0.0,
        1.0,
    ).astype(np.float32)

    # Progressive Frost Walker cracking (stages 0..3)
    frost_crack = np.zeros((size, size), dtype=np.float32)
    if frost_stage > 0:
        shatter = voronoi(size, cells=4 + frost_stage * 2, jitter=0.88, seed=seed + 131 + frost_stage * 17, warp_amp=0.032, warp_period=6)
        sub_shat = voronoi(size, cells=8 + frost_stage * 3, jitter=0.90, seed=seed + 173 + frost_stage * 19, warp_amp=0.022, warp_period=10)
        w1 = 0.028 + 0.032 * frost_stage
        w2 = 0.018 + 0.024 * frost_stage
        c1 = 1.0 - smoothstep(w1 * 0.35, w1, shatter.edge)
        c2 = (1.0 - smoothstep(w2 * 0.35, w2, sub_shat.edge)) * (0.45 if frost_stage == 1 else (0.75 if frost_stage == 2 else 1.0))
        frost_crack = np.clip(np.maximum(c1, c2), 0.0, 1.0).astype(np.float32)

    depth_cloud = domain_warp_fbm(size, period=5, octaves=4, persistence=0.52, warp_period=3, warp_amp=0.06, seed=seed + 197)

    # Ice surface height: glass-smooth crystal facets with shallow engraved fracture lines
    height = np.clip(
        0.64
        + 0.14 * depth_cloud
        + 0.10 * panes.cell_id
        + 0.08 * glint_bands
        - 0.22 * internal_cracks
        - 0.42 * frost_crack,
        0.0,
        1.0,
    ).astype(np.float32)

    tone = np.clip(
        0.42 * depth_cloud
        + 0.22 * panes.cell_id
        + 0.22 * glint_bands
        + 0.24 * internal_cracks
        + 0.22 * air_bubbles
        + 0.30 * frost_crack,
        0.0,
        1.0,
    )
    rgb = color_ramp(tone, palette, smooth=True)
    # Crisp bright white frost edges on fractures & bubbles
    frost_white = np.broadcast_to(np.array([232, 246, 255], dtype=np.uint8), (size, size, 3))
    rgb = mix_rgb(rgb, frost_white, np.clip(internal_cracks * 0.42 + air_bubbles * 0.45 + frost_crack * 0.65, 0.0, 0.90))
    rgb = apply_cavity_ao(rgb, height, strength=0.10, warm_shadow_shift=False)
    rgb = apply_edge_highlight(rgb, height, strength=0.12)
    rgb, height = add_micro_detail(rgb, height, speckle_amp=0.014, brush_amp=0.012, height_amp=0.010, seed=seed + 223)
    rgb = vibrant_harmonize(rgb, saturation=1.10, contrast=1.04)

    if translucent:
        # Match vanilla translucent ice alpha (~190 clear pane, ~238 along frost cracks/internal fractures)
        alpha_f = np.clip(base_alpha + 28.0 * internal_cracks + 48.0 * frost_crack + 14.0 * glint_bands, 168.0, 244.0)
        albedo = np.empty((size, size, 4), dtype=np.uint8)
        albedo[..., :3] = rgb
        albedo[..., 3] = np.rint(alpha_f).astype(np.uint8)
    else:
        albedo = rgb

    # Mirror-slick glossy ice (R=0.05-0.18) with frostier cracks (R=0.35-0.55)
    roughness = np.clip(
        base_roughness + 0.08 * (1.0 - glint_bands) + 0.22 * internal_cracks + 0.36 * frost_crack + 0.14 * air_bubbles,
        0.04,
        0.62,
    ).astype(np.float32)
    subsurface = np.clip(sss_level - 0.16 * frost_crack + 0.08 * depth_cloud, 0.55, 0.96).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=2.2 if frost_stage == 0 else (2.6 + 0.4 * frost_stage),
        periodic=True,
    )


ICE_PALETTE = [
    (0.00, (112, 160, 246)),
    (0.32, (136, 178, 252)),
    (0.65, (162, 198, 255)),
    (0.88, (196, 222, 255)),
    (1.00, (234, 246, 255)),
]

PACKED_ICE_PALETTE = [
    (0.00, (104, 152, 238)),
    (0.30, (132, 174, 248)),
    (0.62, (156, 194, 254)),
    (0.86, (188, 218, 255)),
    (1.00, (226, 242, 255)),
]

BLUE_ICE_PALETTE = [
    (0.00, (74, 130, 242)),
    (0.30, (98, 154, 252)),
    (0.62, (124, 176, 255)),
    (0.86, (162, 206, 255)),
    (1.00, (214, 238, 255)),
]


def gen_ice(size: int) -> PBRMaterial:
    return _synth_glacial_ice(size, seed_for("ice"), ICE_PALETTE, translucent=True, base_alpha=186.0, base_roughness=0.07, sss_level=0.86)


def gen_ice_packed(size: int) -> PBRMaterial:
    return _synth_glacial_ice(size, seed_for("ice_packed"), PACKED_ICE_PALETTE, translucent=False, base_roughness=0.12, sss_level=0.78)


def gen_blue_ice(size: int) -> PBRMaterial:
    return _synth_glacial_ice(size, seed_for("blue_ice"), BLUE_ICE_PALETTE, translucent=False, base_roughness=0.06, sss_level=0.84)


def gen_frosted_ice_0(size: int) -> PBRMaterial:
    return _synth_glacial_ice(size, seed_for("frosted_ice_0"), ICE_PALETTE, translucent=True, base_alpha=188.0, frost_stage=0, base_roughness=0.10, sss_level=0.84)


def gen_frosted_ice_1(size: int) -> PBRMaterial:
    return _synth_glacial_ice(size, seed_for("frosted_ice_1"), ICE_PALETTE, translucent=True, base_alpha=188.0, frost_stage=1, base_roughness=0.11, sss_level=0.82)


def gen_frosted_ice_2(size: int) -> PBRMaterial:
    return _synth_glacial_ice(size, seed_for("frosted_ice_2"), ICE_PALETTE, translucent=True, base_alpha=190.0, frost_stage=2, base_roughness=0.12, sss_level=0.80)


def gen_frosted_ice_3(size: int) -> PBRMaterial:
    return _synth_glacial_ice(size, seed_for("frosted_ice_3"), ICE_PALETTE, translucent=True, base_alpha=192.0, frost_stage=3, base_roughness=0.14, sss_level=0.78)


# ---------- Deep Dark / Sculk Family (12 Static Blocks — ALL MERS!) ----------

def _synth_sculk_matrix(
    size: int,
    seed: int,
    star_density: float = 0.84,
    teal_richness: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Deep dark wet organic sculk flesh inlaid with glowing cyan bioluminescent star-specks!
    Returns (rgb, height, emissive, roughness, subsurface, star_mask).
    """
    flesh = domain_warp_fbm(
        size, period=7, octaves=5, persistence=0.56,
        warp_period=4, warp_amp=0.10, seed=seed + 11, warp_levels=2,
    )
    veins = domain_warp_fbm(
        size, period=12, octaves=4, persistence=0.55,
        warp_period=5, warp_amp=0.075, seed=seed + 37, mode="ridged",
    )
    cells = voronoi(size, cells=14, jitter=0.92, seed=seed + 61, warp_amp=0.03, warp_period=6)

    # Bioluminescent cyan star-like specks & pulsing micro-nodules!
    s_lg = voronoi(size, cells=18, jitter=0.92, seed=seed + 89)
    s_sm = voronoi(size, cells=38, jitter=0.92, seed=seed + 113)
    star_lg = (1.0 - smoothstep(0.03, 0.20, s_lg.f1)) * smoothstep(star_density, star_density + 0.11, s_lg.cell_id)
    star_sm = (1.0 - smoothstep(0.02, 0.18, s_sm.f1)) * smoothstep(star_density - 0.04, star_density + 0.08, s_sm.cell_id)
    star_mask = np.clip(np.maximum(star_lg, star_sm * 0.88), 0.0, 1.0).astype(np.float32)

    vein_glow = smoothstep(0.76, 0.94, veins) * smoothstep(0.45, 0.85, flesh) * teal_richness

    height = np.clip(0.42 * flesh + 0.28 * (1.0 - cells.f1 * 0.85) + 0.18 * veins + 0.16 * star_mask, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.48 * flesh + 0.26 * (1.0 - cells.f1) + 0.26 * vein_glow, 0.0, 1.0)
    # Midnight abyssal dark teal organic matrix
    rgb = color_ramp(
        tone,
        [
            (0.00, (4, 12, 18)),
            (0.32, (7, 22, 30)),
            (0.65, (11, 38, 48)),
            (0.88, (18, 66, 78)),
            (1.00, (32, 114, 128)),
        ],
        smooth=True,
    )
    # Glowing cyan-turquoise star specks
    cyan_star = color_ramp(star_mask, [(0.0, (14, 148, 168)), (0.5, (38, 224, 236)), (1.0, (162, 252, 255))])
    rgb = mix_rgb(rgb, cyan_star, np.clip(star_mask * 0.95 + vein_glow * 0.35, 0.0, 1.0))
    rgb = apply_cavity_ao(rgb, height, strength=0.22, warm_shadow_shift=False)
    rgb, height = add_micro_detail(rgb, height, speckle_amp=0.022, brush_amp=0.015, height_amp=0.016, seed=seed + 149)

    # Wet glossy organic dark-teal sheen (R=0.18-0.40) + subtle bioluminescent SSS!
    emissive = np.clip(star_mask * 0.85 + vein_glow * 0.22, 0.0, 0.90).astype(np.float32)
    roughness = np.clip(0.20 + 0.22 * (1.0 - flesh) - 0.10 * star_mask, 0.10, 0.48).astype(np.float32)
    subsurface = np.clip(0.14 + 0.24 * flesh + 0.20 * star_mask, 0.08, 0.52).astype(np.float32)
    return rgb, height, emissive, roughness, subsurface, star_mask


def _synth_sculk_bone(size: int, seed: int, relief: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ancient pale fossilized bone-ivory plating used on sculk catalyst & shrieker."""
    grain = anisotropic_grain(size, direction="vertical", freq_along=8, freq_across=40, warp_amp=0.04, octaves=4, seed=seed + 19)
    pores = fbm(size, period=34, octaves=4, seed=seed + 43)
    cracks = smoothstep(0.80, 0.95, ridged_fbm(size, period=14, octaves=3, seed=seed + 71))

    tone = np.clip(0.45 * relief + 0.30 * grain + 0.25 * pores - 0.24 * cracks, 0.0, 1.0)
    # Pale aged ivory-sage bone (vanilla p90 [187, 195, 155]..[209, 214, 182])
    rgb = color_ramp(
        tone,
        [
            (0.00, (112, 128, 108)),
            (0.32, (154, 168, 138)),
            (0.66, (188, 196, 160)),
            (0.90, (212, 218, 184)),
            (1.00, (232, 236, 206)),
        ],
        smooth=True,
    )
    height = np.clip(0.32 + 0.48 * relief + 0.14 * grain + 0.06 * pores - 0.20 * cracks, 0.0, 1.0).astype(np.float32)
    roughness = np.clip(0.56 + 0.20 * cracks + 0.14 * (1.0 - grain), 0.44, 0.88).astype(np.float32)
    subsurface = np.clip(0.18 + 0.14 * relief, 0.10, 0.34).astype(np.float32)
    return rgb, height, roughness, subsurface


def _synth_amethyst_crystal(size: int, seed: int, relief: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sparkling multi-faceted crystalline purple-magenta amethyst for calibrated sculk sensor."""
    facets = voronoi(size, cells=14, jitter=0.85, seed=seed + 17, metric="manhattan", warp_amp=0.015, warp_period=6)
    sub_f = voronoi(size, cells=28, jitter=0.88, seed=seed + 41, metric="euclidean")
    facet_ridge = np.clip(1.0 - facets.f1 * 1.15, 0.0, 1.0)
    crystal_edge = smoothstep(0.02, 0.16, facets.edge)

    height = np.clip(0.32 * relief + 0.44 * facet_ridge + 0.14 * (1.0 - sub_f.f1) + 0.10 * crystal_edge, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.35 * relief + 0.35 * facet_ridge + 0.30 * facets.cell_id, 0.0, 1.0)
    rgb = color_ramp(
        tone,
        [
            (0.00, (86, 52, 148)),
            (0.32, (134, 86, 198)),
            (0.65, (186, 134, 234)),
            (0.88, (230, 178, 248)),
            (1.00, (254, 224, 254)),
        ],
        smooth=False,
    )
    rgb = apply_edge_highlight(rgb, height, strength=0.18)
    emissive = np.clip(0.28 + 0.46 * smoothstep(0.45, 0.92, tone) + 0.15 * relief, 0.18, 0.82).astype(np.float32)
    roughness = np.clip(0.10 + 0.14 * (1.0 - facet_ridge), 0.06, 0.28).astype(np.float32)
    subsurface = np.clip(0.36 + 0.22 * facet_ridge, 0.24, 0.62).astype(np.float32)
    return rgb, height, emissive, roughness, subsurface


def gen_sculk_catalyst_top(size: int) -> PBRMaterial:
    seed = seed_for("sculk_catalyst_top")
    rgb, height, emissive, roughness, subsurface, _ = _synth_sculk_matrix(size, seed, star_density=0.80, teal_richness=0.55)
    return PBRMaterial(
        albedo=rgb,
        height=height,
        metallic=0.0,
        emissive=emissive,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.6,
        periodic=True,
    )


def gen_sculk_catalyst_side(size: int) -> PBRMaterial:
    """Glossy glowing sculk membrane cascading over ancient carved pale bone side walls (MERS)."""
    seed = seed_for("sculk_catalyst_side")
    relief, guide_rgb, _ = vanilla_sculpt_guide(
        "sculk_catalyst_side.png", size, sharpness=0.18, blur_sigma=8.5, periodic_x=True, periodic_y=False,
    )
    g_luma = (0.299 * guide_rgb[..., 0] + 0.587 * guide_rgb[..., 1] + 0.114 * guide_rgb[..., 2]) / 255.0
    # Bright pale bone walls vs dark overhanging organic sculk membrane!
    bone_mask = smoothstep(0.24, 0.42, g_luma)
    sculk_mask = 1.0 - bone_mask

    sculk_rgb, sculk_h, sculk_em, sculk_rgh, sculk_sss, _ = _synth_sculk_matrix(size, seed + 13, star_density=0.80, teal_richness=0.50)
    bone_rgb, bone_h, bone_rgh, bone_sss = _synth_sculk_bone(size, seed + 37, relief)

    albedo = mix_rgb(sculk_rgb, bone_rgb, bone_mask)
    height = np.clip(sculk_h * 0.78 * sculk_mask + (0.25 + 0.72 * bone_h) * bone_mask, 0.0, 1.0).astype(np.float32)
    albedo = apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)

    emissive = np.clip(sculk_em * sculk_mask, 0.0, 0.88).astype(np.float32)
    roughness = np.clip(sculk_rgh * sculk_mask + bone_rgh * bone_mask, 0.12, 0.90).astype(np.float32)
    subsurface = np.clip(sculk_sss * sculk_mask + bone_sss * bone_mask, 0.08, 0.54).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=emissive,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=4.0,
        periodic=True,
    )


def gen_sculk_catalyst_bottom(size: int) -> PBRMaterial:
    """Fossilized ancient bone base inlaid with glossy dark sculk pockets (MERS)."""
    seed = seed_for("sculk_catalyst_bottom")
    relief, guide_rgb, _ = vanilla_sculpt_guide(
        "sculk_catalyst_bottom.png", size, sharpness=0.18, blur_sigma=9.0, periodic_x=True, periodic_y=True,
    )
    g_luma = (0.299 * guide_rgb[..., 0] + 0.587 * guide_rgb[..., 1] + 0.114 * guide_rgb[..., 2]) / 255.0
    bone_mask = smoothstep(0.28, 0.46, g_luma)
    sculk_mask = 1.0 - bone_mask

    sculk_rgb, sculk_h, _, sculk_rgh, sculk_sss, _ = _synth_sculk_matrix(size, seed + 17, star_density=0.92, teal_richness=0.45)
    bone_rgb, bone_h, bone_rgh, bone_sss = _synth_sculk_bone(size, seed + 41, relief)

    albedo = mix_rgb(sculk_rgb, bone_rgb, bone_mask)
    height = np.clip(sculk_h * 0.45 * sculk_mask + (0.35 + 0.62 * bone_h) * bone_mask, 0.0, 1.0).astype(np.float32)
    albedo = apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)

    roughness = np.clip(sculk_rgh * sculk_mask + bone_rgh * bone_mask, 0.14, 0.90).astype(np.float32)
    subsurface = np.clip(sculk_sss * sculk_mask + bone_sss * bone_mask, 0.08, 0.46).astype(np.float32)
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


def gen_sculk_sensor_top(size: int) -> PBRMaterial:
    """Deep resonant ocean-teal acoustic membrane with bioluminescent cyan vibration rings (MERS)."""
    seed = seed_for("sculk_sensor_top")
    u, v = uv_grids(size)
    dist_c = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
    # Concentric subtle sonar ripple membrane
    rings = 0.5 + 0.5 * np.sin(dist_c * 24.0 * np.pi)
    flesh = domain_warp_fbm(size, period=8, octaves=5, persistence=0.55, warp_period=4, warp_amp=0.08, seed=seed + 11)
    veins = ridged_fbm(size, period=14, octaves=4, persistence=0.56, seed=seed + 37)

    # Outer dark sculpted frame + vibrant ocean-teal inner resonant membrane
    border_d = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    rim_mask = 1.0 - smoothstep(0.055, 0.11, border_d)
    nodes = smoothstep(0.84, 0.95, veins) * (1.0 - rim_mask)
    ring_glow = smoothstep(0.75, 0.96, rings) * smoothstep(0.45, 0.10, dist_c) * 0.45

    height = np.clip(0.48 * flesh + 0.20 * rings * (1.0 - rim_mask) + 0.18 * veins + 0.24 * rim_mask, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.45 * flesh + 0.22 * rings + 0.22 * veins - 0.40 * rim_mask + 0.25 * nodes, 0.0, 1.0)
    # Resonant ocean-teal palette (vanilla mean [7, 70, 84])
    albedo = color_ramp(
        tone,
        [
            (0.00, (3, 24, 32)),
            (0.28, (5, 52, 66)),
            (0.58, (8, 76, 92)),
            (0.84, (18, 128, 146)),
            (1.00, (56, 224, 236)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.24, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.022, brush_amp=0.015, height_amp=0.016, seed=seed + 71)

    emissive = np.clip(nodes * 0.72 + ring_glow * 0.38, 0.0, 0.80).astype(np.float32)
    roughness = np.clip(0.24 + 0.20 * (1.0 - flesh) + 0.14 * rim_mask, 0.14, 0.56).astype(np.float32)
    subsurface = np.clip(0.24 + 0.22 * (1.0 - rim_mask), 0.10, 0.52).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=emissive,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.6,
        periodic=True,
    )


def gen_sculk_sensor_side(size: int) -> PBRMaterial:
    """Half-height dark organic sculk sensor side with vibrant teal top lip (MERS, RGBA cutout)."""
    seed = seed_for("sculk_sensor_side")
    u, v = uv_grids(size)
    alpha_u8, _ = vanilla_cutout_alpha("sculk_sensor_side.png", size)
    sculk_rgb, sculk_h, _, sculk_rgh, sculk_sss, _ = _synth_sculk_matrix(size, seed + 11, star_density=0.88, teal_richness=0.55)

    # Bright ocean-teal rim along the top edge of the half-slab (v around 0.50..0.60)
    top_lip = smoothstep(0.62, 0.51, v) * (v >= 0.49)
    teal_lip_col = color_ramp(sculk_h, [(0.0, (6, 56, 68)), (0.5, (14, 96, 112)), (1.0, (32, 168, 182))], smooth=True)
    rgb = mix_rgb(sculk_rgb, teal_lip_col, top_lip * 0.82)

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha_u8
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)

    height = np.clip(sculk_h * 0.82 + 0.18 * top_lip, 0.0, 1.0).astype(np.float32)
    normal = height_to_normal(height, strength=3.6, periodic=True)
    normal[alpha_u8 == 0] = np.array([128, 128, 255], dtype=np.uint8)

    return PBRMaterial(
        albedo=rgba,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=sculk_rgh,
        subsurface=sculk_sss,
        normal=normal,
        normal_strength=3.6,
        periodic=True,
    )


def gen_sculk_sensor_bottom(size: int) -> PBRMaterial:
    seed = seed_for("sculk_sensor_bottom")
    rgb, height, _, roughness, subsurface, _ = _synth_sculk_matrix(size, seed, star_density=0.90, teal_richness=0.35)
    return PBRMaterial(
        albedo=rgb,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.4,
        periodic=True,
    )


def gen_sculk_shrieker_top(size: int) -> PBRMaterial:
    """4 fossilized pale bone corner prongs framing hollow center with subtle cyan soul-rim (MERS, RGBA cutout)."""
    seed = seed_for("sculk_shrieker_top")
    alpha_u8, edge_dist = vanilla_cutout_alpha("sculk_shrieker_top.png", size)
    relief, _, _ = vanilla_sculpt_guide("sculk_shrieker_top.png", size, sharpness=0.18, blur_sigma=7.5, periodic=False)
    bone_rgb, bone_h, bone_rgh, bone_sss = _synth_sculk_bone(size, seed + 13, relief)

    # Sculpted curved 3D prong bevel + subtle inner glowing cyan soul-edge facing the center!
    u, v = uv_grids(size)
    dist_c = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
    inner_glow = smoothstep(0.42, 0.25, dist_c) * smoothstep(0.0, 0.35, edge_dist) * (1.0 - smoothstep(0.35, 0.72, edge_dist))
    cyan_col = np.broadcast_to(np.array([48, 224, 236], dtype=np.uint8), (size, size, 3))
    rgb = mix_rgb(bone_rgb, cyan_col, inner_glow * 0.42)

    height = np.clip(0.55 * np.sqrt(np.clip(edge_dist, 0.0, 1.0)) + 0.45 * bone_h, 0.0, 1.0).astype(np.float32)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha_u8
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)

    emissive = np.where(alpha_u8 > 0, np.clip(inner_glow * 0.65, 0.0, 0.70), 0.0).astype(np.float32)
    normal = height_to_normal(height, strength=3.8, periodic=False)
    normal[alpha_u8 == 0] = np.array([128, 128, 255], dtype=np.uint8)

    return PBRMaterial(
        albedo=rgba,
        height=height,
        metallic=0.0,
        emissive=emissive,
        roughness=bone_rgh,
        subsurface=np.where(alpha_u8 > 0, bone_sss, 0.0).astype(np.float32),
        normal=normal,
        normal_strength=3.8,
        periodic=False,
    )


def gen_sculk_shrieker_side(size: int) -> PBRMaterial:
    """Arched fossilized ivory bone prongs rising from a wet dark organic sculk base (MERS, RGBA cutout)."""
    seed = seed_for("sculk_shrieker_side")
    alpha_u8, edge_dist = vanilla_cutout_alpha("sculk_shrieker_side.png", size)
    relief, guide_rgb, _ = vanilla_sculpt_guide(
        "sculk_shrieker_side.png", size, sharpness=0.18, blur_sigma=8.5, periodic_x=True, periodic_y=False,
    )
    g_luma = (0.299 * guide_rgb[..., 0] + 0.587 * guide_rgb[..., 1] + 0.114 * guide_rgb[..., 2]) / 255.0
    bone_mask = smoothstep(0.28, 0.46, g_luma)
    sculk_mask = 1.0 - bone_mask

    sculk_rgb, sculk_h, _, sculk_rgh, sculk_sss, _ = _synth_sculk_matrix(size, seed + 17, star_density=0.88, teal_richness=0.50)
    bone_rgb, bone_h, bone_rgh, bone_sss = _synth_sculk_bone(size, seed + 41, relief)

    rgb = mix_rgb(sculk_rgb, bone_rgb, bone_mask)
    height = np.clip(sculk_h * 0.65 * sculk_mask + (0.35 + 0.62 * bone_h) * bone_mask, 0.0, 1.0).astype(np.float32)
    rgb = apply_cavity_ao(rgb, height, strength=0.28, warm_shadow_shift=False)
    rgb = apply_edge_highlight(rgb, height, strength=0.14)

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha_u8
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)

    roughness = np.clip(sculk_rgh * sculk_mask + bone_rgh * bone_mask, 0.14, 0.90).astype(np.float32)
    subsurface = np.where(alpha_u8 > 0, np.clip(sculk_sss * sculk_mask + bone_sss * bone_mask, 0.08, 0.50), 0.0).astype(np.float32)
    normal = height_to_normal(height, strength=3.8, periodic=True)
    normal[alpha_u8 == 0] = np.array([128, 128, 255], dtype=np.uint8)

    return PBRMaterial(
        albedo=rgba,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal=normal,
        normal_strength=3.8,
        periodic=True,
    )


def gen_sculk_shrieker_bottom(size: int) -> PBRMaterial:
    seed = seed_for("sculk_shrieker_bottom")
    rgb, height, _, roughness, subsurface, _ = _synth_sculk_matrix(size, seed, star_density=0.90, teal_richness=0.35)
    return PBRMaterial(
        albedo=rgb,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.4,
        periodic=True,
    )


def gen_calibrated_sculk_sensor_top(size: int) -> PBRMaterial:
    """Resonant ocean-teal sculk sensor top inlaid with glowing faceted amethyst crystal conduit (MERS)."""
    seed = seed_for("calibrated_sculk_sensor_top")
    base = gen_sculk_sensor_top(size)
    relief, guide_rgb, _ = vanilla_sculpt_guide(
        "calibrated_sculk_sensor_top.png", size, sharpness=0.18, blur_sigma=8.5, periodic_x=True, periodic_y=False,
    )

    # Detect purple-violet amethyst crystal inlay from vanilla guide (R > G + 8 or high purple chroma)
    gf = guide_rgb.astype(np.float32)
    ame_score = (gf[..., 0] - gf[..., 1] * 0.65) / 255.0 + (gf[..., 2] - gf[..., 1]) / 320.0
    ame_mask = smoothstep(0.10, 0.34, ame_score)

    ame_rgb, ame_h, ame_em, ame_rgh, ame_sss = _synth_amethyst_crystal(size, seed + 23, relief)

    albedo = mix_rgb(base.albedo, ame_rgb, ame_mask)
    height = np.clip(base.height * (1.0 - ame_mask) + (0.45 + 0.55 * ame_h) * ame_mask, 0.0, 1.0).astype(np.float32)
    emissive = np.clip(base.emissive * (1.0 - ame_mask) + ame_em * ame_mask, 0.0, 0.85).astype(np.float32)
    roughness = np.clip(base.roughness * (1.0 - ame_mask) + ame_rgh * ame_mask, 0.06, 0.62).astype(np.float32)
    subsurface = np.clip(base.subsurface * (1.0 - ame_mask) + ame_sss * ame_mask, 0.10, 0.62).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=emissive,
        roughness=roughness,
        subsurface=subsurface,
        normal_strength=3.8,
        periodic=True,
    )


def gen_calibrated_sculk_sensor_amethyst(size: int) -> PBRMaterial:
    """Multi-faceted luminous purple-magenta amethyst crystal shard cutout (MERS, RGBA cutout)."""
    seed = seed_for("calibrated_sculk_sensor_amethyst")
    alpha_u8, edge_dist = vanilla_cutout_alpha("calibrated_sculk_sensor_amethyst.png", size)
    relief, _, _ = vanilla_sculpt_guide(
        "calibrated_sculk_sensor_amethyst.png", size, sharpness=0.18, blur_sigma=7.5, periodic=False,
    )
    ame_rgb, ame_h, ame_em, ame_rgh, ame_sss = _synth_amethyst_crystal(size, seed + 19, relief)

    # Sharp prismatic crystal ridge curving out from the silhouette border
    prism_h = np.clip(0.55 * np.sqrt(np.clip(edge_dist, 0.0, 1.0)) + 0.45 * ame_h, 0.0, 1.0).astype(np.float32)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = ame_rgb
    rgba[..., 3] = alpha_u8
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)

    emissive = np.where(alpha_u8 > 0, ame_em, 0.0).astype(np.float32)
    subsurface = np.where(alpha_u8 > 0, ame_sss, 0.0).astype(np.float32)
    normal = height_to_normal(prism_h, strength=4.2, periodic=False)
    normal[alpha_u8 == 0] = np.array([128, 128, 255], dtype=np.uint8)

    return PBRMaterial(
        albedo=rgba,
        height=prism_h,
        metallic=0.0,
        emissive=emissive,
        roughness=ame_rgh,
        subsurface=subsurface,
        normal=normal,
        normal_strength=4.2,
        periodic=False,
    )


def gen_calibrated_sculk_sensor_input_side(size: int) -> PBRMaterial:
    """Half-height sculk sensor side with inlaid luminous amethyst comparator port (MERS, RGBA cutout)."""
    seed = seed_for("calibrated_sculk_sensor_input_side")
    base = gen_sculk_sensor_side(size)
    alpha_u8, _ = vanilla_cutout_alpha("calibrated_sculk_sensor_input_side.png", size)
    relief, guide_rgb, _ = vanilla_sculpt_guide(
        "calibrated_sculk_sensor_input_side.png", size, sharpness=0.18, blur_sigma=8.5, periodic_x=True, periodic_y=False,
    )

    gf = guide_rgb.astype(np.float32)
    ame_score = (gf[..., 0] - gf[..., 1] * 0.65) / 255.0 + (gf[..., 2] - gf[..., 1]) / 320.0
    ame_mask = smoothstep(0.10, 0.34, ame_score) * (alpha_u8 > 0)

    ame_rgb, ame_h, ame_em, ame_rgh, ame_sss = _synth_amethyst_crystal(size, seed + 31, relief)

    rgb = mix_rgb(base.albedo[..., :3], ame_rgb, ame_mask)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = alpha_u8
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)

    height = np.clip(base.height * (1.0 - ame_mask) + (0.45 + 0.55 * ame_h) * ame_mask, 0.0, 1.0).astype(np.float32)
    emissive = np.where(alpha_u8 > 0, np.clip(ame_em * ame_mask, 0.0, 0.85), 0.0).astype(np.float32)
    roughness = np.clip(base.roughness * (1.0 - ame_mask) + ame_rgh * ame_mask, 0.06, 0.56).astype(np.float32)
    subsurface = np.where(alpha_u8 > 0, np.clip(base.subsurface * (1.0 - ame_mask) + ame_sss * ame_mask, 0.08, 0.62), 0.0).astype(np.float32)
    normal = height_to_normal(height, strength=3.8, periodic=True)
    normal[alpha_u8 == 0] = np.array([128, 128, 255], dtype=np.uint8)

    return PBRMaterial(
        albedo=rgba,
        height=height,
        metallic=0.0,
        emissive=emissive,
        roughness=roughness,
        subsurface=subsurface,
        normal=normal,
        normal_strength=3.8,
        periodic=True,
    )


GENERATORS: Dict[str, Callable[[int], PBRMaterial]] = {
    "snow": gen_snow,
    "powder_snow": gen_powder_snow,
    "ice": gen_ice,
    "ice_packed": gen_ice_packed,
    "blue_ice": gen_blue_ice,
    "frosted_ice_0": gen_frosted_ice_0,
    "frosted_ice_1": gen_frosted_ice_1,
    "frosted_ice_2": gen_frosted_ice_2,
    "frosted_ice_3": gen_frosted_ice_3,
    "sculk_catalyst_top": gen_sculk_catalyst_top,
    "sculk_catalyst_side": gen_sculk_catalyst_side,
    "sculk_catalyst_bottom": gen_sculk_catalyst_bottom,
    "sculk_sensor_top": gen_sculk_sensor_top,
    "sculk_sensor_side": gen_sculk_sensor_side,
    "sculk_sensor_bottom": gen_sculk_sensor_bottom,
    "sculk_shrieker_top": gen_sculk_shrieker_top,
    "sculk_shrieker_side": gen_sculk_shrieker_side,
    "sculk_shrieker_bottom": gen_sculk_shrieker_bottom,
    "calibrated_sculk_sensor_top": gen_calibrated_sculk_sensor_top,
    "calibrated_sculk_sensor_amethyst": gen_calibrated_sculk_sensor_amethyst,
    "calibrated_sculk_sensor_input_side": gen_calibrated_sculk_sensor_input_side,
}
