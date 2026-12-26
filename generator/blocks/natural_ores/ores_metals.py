"""
ores_metals.py - Procedural PBR synthesis for all 23 Overworld Stone Ores,
Deepslate Ores, Nether Ores, Ancient Debris & Raw Metal Blocks.

Every ore uses Mojang's exact vanilla texture + MERS mask via `common.extract_vanilla_ore_guide`
as a silhouette layout guide so iconic Minecraft vein clusters stay 100% recognizable
while rendering crisp, protruding, multi-faceted 1028x1028 mineral crystals & metallic veins!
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
    color_ramp,
    domain_warp_fbm,
    fbm,
    ridged_fbm,
    smoothstep,
    value_fbm,
    vibrant_harmonize,
    voronoi,
)

from .common import (
    extract_vanilla_ore_guide,
    get_deepslate_base,
    get_netherrack_host,
    get_stone_base,
    mix_rgb,
    seed_for,
    uv_grids,
    vanilla_sculpt_guide,
)


def _compose_ore_block(
    size: int,
    name: str,
    host: PBRMaterial,
    ore_kind: str,
    palette: Sequence[Tuple[float, Tuple[int, int, int]]],
    metallic_val: float,
    roughness_range: Tuple[float, float],
    emissive_range: Tuple[float, float],
    angular: bool = True,
    crystal_cells: int = 24,
    protrusion: float = 0.36,
    secondary_mask_fn=None,
) -> PBRMaterial:
    """
    Embed multi-faceted HD mineral crystals or forged metallic veins into a host rock
    strictly following the vanilla Bedrock ore cluster layout.
    """
    seed = seed_for(name)
    ore_mask, socket_mask, crystal_h, facet_id, vanilla_rgb = extract_vanilla_ore_guide(
        name, ore_kind, size, seed, crystal_cells=crystal_cells, angular=angular,
    )

    # Fine internal mineral shimmer / crystalline striation inside ore facets
    micro_cryst = ridged_fbm(size, period=34, octaves=3, persistence=0.55, seed=seed + 503)
    facet_tone = np.clip(0.46 * crystal_h + 0.38 * facet_id + 0.16 * micro_cryst, 0.0, 1.0)
    ore_rgb = color_ramp(facet_tone, palette, smooth=(not angular))

    # Crisp specular facet glint highlight along sharp crystal ridges
    ridge_sparkle = smoothstep(0.68, 0.94, crystal_h) * smoothstep(0.45, 0.90, facet_id)

    # Host rock darkens around each recessed fracture socket where the mineral erupts!
    host_rgb_f = host.albedo.astype(np.float32) * (1.0 - 0.34 * socket_mask)[..., None]
    host_rgb = np.clip(np.rint(host_rgb_f), 0, 255).astype(np.uint8)

    # Optional dual-mineral material override (e.g. Copper verdigris patina or Lapis gold pyrite flecks)
    met_ore = np.full((size, size), float(metallic_val), dtype=np.float32)
    r_lo, r_hi = roughness_range
    rgh_ore = np.clip(r_hi - (r_hi - r_lo) * np.clip(0.6 * crystal_h + 0.4 * facet_id, 0.0, 1.0), r_lo, r_hi).astype(np.float32)
    e_lo, e_hi = emissive_range
    if e_hi > 0.0:
        # Selective crystal-facet emissive glow (strongest on bright crystal facets & cores — never flat neon!)
        emi_ore = np.clip(
            e_lo + (e_hi - e_lo) * np.clip(0.55 * smoothstep(0.35, 0.92, facet_tone) + 0.45 * ridge_sparkle, 0.0, 1.0),
            0.0,
            e_hi,
        ).astype(np.float32)
    else:
        emi_ore = np.zeros((size, size), dtype=np.float32)

    if secondary_mask_fn is not None:
        ore_rgb, met_ore, rgh_ore, emi_ore = secondary_mask_fn(
            ore_rgb, met_ore, rgh_ore, emi_ore, vanilla_rgb, crystal_h, facet_id, seed,
        )

    # Composite mineral crystals into recessed host rock sockets
    albedo = mix_rgb(host_rgb, ore_rgb, ore_mask)
    host_h = np.clip(host.height * (1.0 - 0.30 * socket_mask), 0.0, 1.0)
    ore_elev = np.clip(0.52 + protrusion * crystal_h + 0.08 * micro_cryst, 0.0, 1.0)
    height = np.clip(host_h * (1.0 - ore_mask) + ore_elev * ore_mask, 0.0, 1.0).astype(np.float32)

    # Apply subtle cavity AO & crisp crystal edge catchlights
    albedo = apply_cavity_ao(albedo, height, strength=0.20, warm_shadow_shift=False)
    albedo = apply_edge_highlight(albedo, height, strength=0.16)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.04)

    metallic = np.clip(host.metallic * (1.0 - ore_mask) + met_ore * ore_mask, 0.0, 1.0).astype(np.float32)
    emissive = np.clip(emi_ore * smoothstep(0.25, 0.72, ore_mask), 0.0, 0.90).astype(np.float32)
    roughness = np.clip(host.roughness * (1.0 - ore_mask) + rgh_ore * ore_mask, 0.04, 0.96).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=metallic,
        emissive=emissive,
        roughness=roughness,
        normal_strength=4.2 if angular else 3.8,
        periodic=True,
    )


def _copper_verdigris_hook(
    ore_rgb: np.ndarray,
    met_ore: np.ndarray,
    rgh_ore: np.ndarray,
    emi_ore: np.ndarray,
    vanilla_rgb: np.ndarray,
    crystal_h: np.ndarray,
    facet_id: np.ndarray,
    seed: int,
):
    """Apply oxidized verdigris-turquoise copper crust strictly where Mojang's copper_ore places green patina."""
    vf = vanilla_rgb.astype(np.float32)
    # Turquoise/green patina pixels in vanilla copper_ore have G >= R
    patina_score = (vf[..., 1] - vf[..., 0] + 10.0) / 48.0
    patina_noise = fbm(ore_rgb.shape[0], period=18, octaves=3, seed=seed + 701)
    patina_mask = smoothstep(0.32, 0.65, patina_score + (patina_noise - 0.5) * 0.25)

    patina_col = color_ramp(
        np.clip(0.55 * crystal_h + 0.45 * facet_id, 0.0, 1.0),
        [
            (0.00, (38, 102, 86)),
            (0.45, (64, 148, 122)),
            (0.82, (94, 186, 152)),
            (1.00, (132, 214, 182)),
        ],
        smooth=True,
    )
    out_rgb = mix_rgb(ore_rgb, patina_col, patina_mask)
    out_met = (met_ore * (1.0 - patina_mask) + 0.06 * patina_mask).astype(np.float32)
    out_rgh = (rgh_ore * (1.0 - patina_mask) + 0.64 * patina_mask).astype(np.float32)
    return out_rgb, out_met, out_rgh, emi_ore


def _lapis_pyrite_hook(
    ore_rgb: np.ndarray,
    met_ore: np.ndarray,
    rgh_ore: np.ndarray,
    emi_ore: np.ndarray,
    vanilla_rgb: np.ndarray,
    crystal_h: np.ndarray,
    facet_id: np.ndarray,
    seed: int,
):
    """Add authentic tiny gleaming metallic golden pyrite flecks inside deep ultramarine lapis lazuli."""
    size = ore_rgb.shape[0]
    pyrite_f = value_fbm(size, period=72 if size >= 512 else 36, octaves=2, seed=seed + 733)
    pyrite_mask = smoothstep(0.83, 0.92, pyrite_f) * smoothstep(0.35, 0.70, crystal_h)
    gold_col = np.broadcast_to(np.array([228, 192, 92], dtype=np.uint8), (size, size, 3))

    out_rgb = mix_rgb(ore_rgb, gold_col, pyrite_mask * 0.90)
    out_met = np.clip(met_ore + 0.88 * pyrite_mask, 0.0, 0.92).astype(np.float32)
    out_rgh = np.clip(rgh_ore * (1.0 - 0.5 * pyrite_mask), 0.10, 0.45).astype(np.float32)
    return out_rgb, out_met, out_rgh, emi_ore


# ---------- Ore Mineral Palettes & PBR Profiles ----------

COAL_PAL = [
    (0.00, (12, 13, 16)),
    (0.32, (24, 26, 30)),
    (0.65, (40, 42, 48)),
    (0.88, (58, 62, 70)),
    (1.00, (82, 86, 94)),
]

IRON_PAL = [
    (0.00, (118, 86, 68)),
    (0.28, (164, 126, 102)),
    (0.58, (202, 166, 138)),
    (0.84, (228, 198, 174)),
    (1.00, (248, 228, 210)),
]

COPPER_PAL = [
    (0.00, (132, 62, 34)),
    (0.30, (186, 94, 52)),
    (0.62, (226, 126, 76)),
    (0.86, (246, 160, 108)),
    (1.00, (255, 196, 152)),
]

GOLD_PAL = [
    (0.00, (158, 102, 16)),
    (0.28, (214, 152, 24)),
    (0.60, (248, 198, 42)),
    (0.85, (255, 228, 92)),
    (1.00, (255, 248, 168)),
]

REDSTONE_PAL = [
    (0.00, (108, 8, 12)),
    (0.30, (172, 18, 22)),
    (0.62, (228, 34, 34)),
    (0.86, (255, 86, 72)),
    (1.00, (255, 172, 148)),
]

EMERALD_PAL = [
    (0.00, (12, 84, 42)),
    (0.28, (22, 142, 68)),
    (0.58, (38, 198, 94)),
    (0.84, (96, 238, 136)),
    (1.00, (186, 255, 204)),
]

DIAMOND_PAL = [
    (0.00, (20, 118, 134)),
    (0.28, (38, 176, 188)),
    (0.58, (76, 222, 226)),
    (0.84, (148, 246, 248)),
    (1.00, (222, 255, 255)),
]

LAPIS_PAL = [
    (0.00, (14, 34, 108)),
    (0.30, (24, 62, 158)),
    (0.62, (42, 98, 206)),
    (0.86, (78, 138, 236)),
    (1.00, (132, 182, 252)),
]

QUARTZ_PAL = [
    (0.00, (174, 164, 154)),
    (0.30, (208, 198, 188)),
    (0.62, (232, 226, 218)),
    (0.86, (246, 242, 238)),
    (1.00, (255, 254, 252)),
]


def _make_overworld_ore(size: int, ore_kind: str, is_deepslate: bool) -> PBRMaterial:
    name = f"deepslate/deepslate_{ore_kind}_ore" if is_deepslate else f"{ore_kind}_ore"
    host = get_deepslate_base(size, horizontal=True) if is_deepslate else get_stone_base(size)

    if ore_kind == "coal":
        return _compose_ore_block(size, name, host, "coal", COAL_PAL, 0.08, (0.24, 0.44), (0.0, 0.0), angular=False, crystal_cells=20, protrusion=0.30)
    if ore_kind == "iron":
        return _compose_ore_block(size, name, host, "iron", IRON_PAL, 0.90, (0.22, 0.38), (0.0, 0.0), angular=False, crystal_cells=22, protrusion=0.34)
    if ore_kind == "copper":
        return _compose_ore_block(
            size, name, host, "copper", COPPER_PAL, 0.92, (0.20, 0.34), (0.0, 0.0),
            angular=False, crystal_cells=22, protrusion=0.34, secondary_mask_fn=_copper_verdigris_hook,
        )
    if ore_kind == "gold":
        return _compose_ore_block(size, name, host, "gold", GOLD_PAL, 0.96, (0.12, 0.26), (0.12, 0.38), angular=False, crystal_cells=24, protrusion=0.36)
    if ore_kind == "redstone":
        return _compose_ore_block(size, name, host, "redstone", REDSTONE_PAL, 0.0, (0.12, 0.26), (0.42, 0.84), angular=True, crystal_cells=26, protrusion=0.38)
    if ore_kind == "emerald":
        return _compose_ore_block(size, name, host, "emerald", EMERALD_PAL, 0.0, (0.06, 0.18), (0.38, 0.78), angular=True, crystal_cells=22, protrusion=0.42)
    if ore_kind == "diamond":
        return _compose_ore_block(size, name, host, "diamond", DIAMOND_PAL, 0.0, (0.04, 0.15), (0.42, 0.85), angular=True, crystal_cells=26, protrusion=0.40)
    if ore_kind == "lapis":
        return _compose_ore_block(
            size, name, host, "lapis", LAPIS_PAL, 0.0, (0.16, 0.32), (0.18, 0.42),
            angular=True, crystal_cells=26, protrusion=0.36, secondary_mask_fn=_lapis_pyrite_hook,
        )
    raise ValueError(f"Unknown ore_kind: {ore_kind}")


def gen_nether_gold_ore(size: int) -> PBRMaterial:
    host = get_netherrack_host(size)
    return _compose_ore_block(
        size, "nether_gold_ore", host, "nether_gold", GOLD_PAL,
        metallic_val=0.96, roughness_range=(0.14, 0.26), emissive_range=(0.24, 0.45),
        angular=False, crystal_cells=26, protrusion=0.36,
    )


def gen_quartz_ore(size: int) -> PBRMaterial:
    host = get_netherrack_host(size)
    return _compose_ore_block(
        size, "quartz_ore", host, "quartz", QUARTZ_PAL,
        metallic_val=0.0, roughness_range=(0.10, 0.24), emissive_range=(0.22, 0.42),
        angular=True, crystal_cells=24, protrusion=0.40,
    )


# ---------- Ancient Debris (Top & Side) ----------

def gen_ancient_debris_side(size: int) -> PBRMaterial:
    """Ancient weathered dark bronze-umber stratified metallic plates & volcanic slag seams (MER)."""
    seed = seed_for("ancient_debris_side")
    relief, _, _ = vanilla_sculpt_guide(
        "ancient_debris_side.png", size, sharpness=0.16, blur_sigma=10.0, periodic_x=True, periodic_y=True,
    )
    # Layered horizontal forged-metal straps & oxidized volcanic slag crevices
    strata = domain_warp_fbm(
        size, period=(4, 15), octaves=5, persistence=0.56,
        warp_period=(3, 6), warp_amp=0.05, seed=seed + 11,
    )
    brushed = anisotropic_grain(size, direction="horizontal", freq_along=6, freq_across=42, warp_amp=0.04, octaves=4, seed=seed + 37)
    slag_cracks = smoothstep(0.70, 0.92, ridged_fbm(size, period=(6, 16), octaves=4, seed=seed + 61))

    metal_bands = smoothstep(0.34, 0.66, 0.58 * relief + 0.42 * strata) * (1.0 - slag_cracks * 0.85)
    height = np.clip(0.18 + 0.48 * metal_bands + 0.20 * strata + 0.14 * brushed - 0.30 * slag_cracks, 0.0, 1.0).astype(np.float32)

    tone = np.clip(0.45 * metal_bands + 0.30 * strata + 0.25 * brushed - 0.34 * slag_cracks, 0.0, 1.0)
    # Dark scorched bronze-umber ancient alloy (vanilla mean [95, 63, 55])
    albedo = color_ramp(
        tone,
        [
            (0.00, (28, 14, 12)),
            (0.28, (64, 34, 28)),
            (0.58, (98, 64, 54)),
            (0.84, (132, 98, 86)),
            (1.00, (164, 134, 120)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.34, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.18)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.032, brush_amp=0.026, brush_direction="horizontal", height_amp=0.024, seed=seed + 97)
    albedo = vibrant_harmonize(albedo, saturation=1.08, contrast=1.06)

    # High metallic sheen on exposed forged bronze strata, matte in charred slag seams!
    metallic = np.clip(0.14 + 0.74 * metal_bands, 0.08, 0.90).astype(np.float32)
    roughness = np.clip(0.78 - 0.46 * metal_bands + 0.14 * slag_cracks + 0.08 * (1.0 - brushed), 0.24, 0.90).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=metallic,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.4,
        periodic=True,
    )


def gen_ancient_debris_top(size: int) -> PBRMaterial:
    """Iconic coiled/concentric forged ancient bronze-netherite strata rings (MER)."""
    seed = seed_for("ancient_debris_top")
    u, v = uv_grids(size)
    relief, _, _ = vanilla_sculpt_guide(
        "ancient_debris_top.png", size, sharpness=0.15, blur_sigma=11.0, periodic_x=True, periodic_y=True,
    )

    # Concentric organically warped forged spiral rings reinforcing vanilla's coiled top motif!
    dx = u - 0.5
    dy = v - 0.5
    r = np.sqrt(dx * dx + dy * dy)
    warp = (domain_warp_fbm(size, period=6, octaves=4, warp_period=3, warp_amp=0.08, seed=seed + 19) - 0.5) * 0.075
    rings = 0.5 + 0.5 * np.sin((r + warp) * 16.0 * np.pi)
    rings = np.power(np.clip(rings, 0.0, 1.0), 0.75).astype(np.float32)
    fine_metal = fbm(size, period=34, octaves=4, seed=seed + 53)
    cracks = smoothstep(0.76, 0.94, ridged_fbm(size, period=12, octaves=4, seed=seed + 79))

    coil = np.clip(0.62 * smoothstep(0.18, 0.84, relief) + 0.38 * rings, 0.0, 1.0)
    metal_mask = smoothstep(0.32, 0.65, coil) * (1.0 - cracks * 0.8)

    height = np.clip(0.14 + 0.62 * coil + 0.14 * fine_metal - 0.28 * cracks, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.12 + 0.66 * coil + 0.18 * fine_metal - 0.32 * cracks, 0.0, 1.0)
    albedo = color_ramp(
        tone,
        [
            (0.00, (24, 12, 10)),
            (0.26, (58, 30, 24)),
            (0.56, (96, 66, 56)),
            (0.82, (138, 114, 104)),
            (1.00, (176, 158, 146)),
        ],
        smooth=True,
    )
    albedo = apply_cavity_ao(albedo, height, strength=0.36, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.20)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.030, brush_amp=0.018, height_amp=0.022, seed=seed + 107)

    metallic = np.clip(0.12 + 0.78 * metal_mask, 0.08, 0.92).astype(np.float32)
    roughness = np.clip(0.76 - 0.48 * metal_mask + 0.16 * cracks, 0.22, 0.90).astype(np.float32)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=metallic,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.6,
        periodic=True,
    )


# ---------- Raw Metal Blocks (Raw Iron, Raw Copper, Raw Gold) ----------

def _gen_raw_metal_block(
    size: int,
    name: str,
    palette: Sequence[Tuple[float, Tuple[int, int, int]]],
    crevice_color: Tuple[int, int, int],
    metal_peak: float,
    rgh_range: Tuple[float, float],
    verdigris: bool = False,
) -> PBRMaterial:
    """
    Compressed chunky metallic raw ore nuggets fused together with bulbous hammered
    domes, crisp metallic luster on raised chunks, and dark oxidized crevices (MER).
    """
    seed = seed_for(name)
    # Multi-scale bulbous ore nuggets
    n1 = voronoi(size, cells=7, jitter=0.90, seed=seed + 11, warp_amp=0.032, warp_period=5)
    n2 = voronoi(size, cells=14, jitter=0.90, seed=seed + 37, warp_amp=0.022, warp_period=8)
    hammer = ridged_fbm(size, period=18, octaves=4, persistence=0.55, seed=seed + 61)
    grain = fbm(size, period=38, octaves=4, seed=seed + 89)

    dome1 = np.sqrt(np.clip(smoothstep(0.02, 0.30, n1.edge) * (1.0 - n1.f1 * 0.55), 0.0, 1.0))
    dome2 = np.sqrt(np.clip(smoothstep(0.02, 0.28, n2.edge) * (1.0 - n2.f1 * 0.60), 0.0, 1.0))
    h1 = dome1 * (0.76 + 0.24 * n1.cell_id)
    h2 = dome2 * (0.64 + 0.22 * n2.cell_id)
    use_1 = h1 >= h2
    nugget_h = np.maximum(h1, h2).astype(np.float32)
    nugget_id = np.where(use_1, n1.cell_id, n2.cell_id).astype(np.float32)
    crevice = smoothstep(0.36, 0.06, nugget_h)

    height = np.clip(0.76 * nugget_h + 0.14 * hammer + 0.10 * grain, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.46 * nugget_h + 0.30 * nugget_id + 0.14 * hammer + 0.10 * grain, 0.0, 1.0)
    albedo = color_ramp(tone, palette, smooth=True)

    # Dark earthy/oxidized mineral crevices between raw metal lumps
    crev_arr = np.broadcast_to(np.array(crevice_color, dtype=np.uint8), (size, size, 3))
    albedo = mix_rgb(albedo, crev_arr, crevice * 0.80)

    r_lo, r_hi = rgh_range
    metallic = np.clip(metal_peak * (1.0 - crevice * 0.82), 0.10, 0.98).astype(np.float32)
    roughness = np.clip(r_lo + (r_hi - r_lo) * (1.0 - nugget_h) + 0.45 * crevice, r_lo, 0.88).astype(np.float32)

    if verdigris:
        # Raw copper has iconic patches of oxidized verdigris-turquoise malachite nestled in valleys!
        pat_noise = domain_warp_fbm(size, period=6, octaves=4, warp_period=3, warp_amp=0.07, seed=seed + 137)
        pat_mask = smoothstep(0.54, 0.74, pat_noise + crevice * 0.35) * (1.0 - smoothstep(0.78, 0.95, nugget_h))
        pat_col = color_ramp(
            np.clip(0.55 * nugget_h + 0.45 * grain, 0.0, 1.0),
            [(0.0, (36, 98, 84)), (0.5, (64, 146, 124)), (1.0, (104, 192, 164))],
            smooth=True,
        )
        albedo = mix_rgb(albedo, pat_col, pat_mask * 0.88)
        metallic = (metallic * (1.0 - pat_mask * 0.90)).astype(np.float32)
        roughness = np.clip(roughness * (1.0 - pat_mask) + 0.68 * pat_mask, 0.14, 0.90).astype(np.float32)

    albedo = apply_cavity_ao(albedo, height, strength=0.34, warm_shadow_shift=True)
    albedo = apply_edge_highlight(albedo, height, strength=0.18)
    albedo, height = add_micro_detail(albedo, height, speckle_amp=0.030, brush_amp=0.018, height_amp=0.022, seed=seed + 163)
    albedo = vibrant_harmonize(albedo, saturation=1.10, contrast=1.05)

    return PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=metallic,
        emissive=0.0,
        roughness=roughness,
        normal_strength=4.6,
        periodic=True,
    )


def gen_raw_iron_block(size: int) -> PBRMaterial:
    return _gen_raw_metal_block(
        size,
        "raw_iron_block",
        palette=[
            (0.00, (104, 78, 56)),
            (0.28, (146, 114, 86)),
            (0.58, (178, 146, 116)),
            (0.84, (212, 180, 152)),
            (1.00, (240, 214, 190)),
        ],
        crevice_color=(64, 46, 34),
        metal_peak=0.90,
        rgh_range=(0.20, 0.40),
        verdigris=False,
    )


def gen_raw_copper_block(size: int) -> PBRMaterial:
    return _gen_raw_metal_block(
        size,
        "raw_copper_block",
        palette=[
            (0.00, (116, 56, 32)),
            (0.28, (168, 86, 52)),
            (0.58, (214, 118, 76)),
            (0.84, (242, 154, 108)),
            (1.00, (255, 192, 148)),
        ],
        crevice_color=(56, 44, 38),
        metal_peak=0.93,
        rgh_range=(0.18, 0.36),
        verdigris=True,
    )


def gen_raw_gold_block(size: int) -> PBRMaterial:
    return _gen_raw_metal_block(
        size,
        "raw_gold_block",
        palette=[
            (0.00, (144, 86, 14)),
            (0.28, (198, 134, 22)),
            (0.58, (236, 182, 38)),
            (0.84, (252, 222, 74)),
            (1.00, (255, 246, 148)),
        ],
        crevice_color=(82, 46, 10),
        metal_peak=0.97,
        rgh_range=(0.12, 0.28),
        verdigris=False,
    )


GENERATORS: Dict[str, Callable[[int], PBRMaterial]] = {
    "coal_ore": lambda s: _make_overworld_ore(s, "coal", is_deepslate=False),
    "deepslate/deepslate_coal_ore": lambda s: _make_overworld_ore(s, "coal", is_deepslate=True),
    "iron_ore": lambda s: _make_overworld_ore(s, "iron", is_deepslate=False),
    "deepslate/deepslate_iron_ore": lambda s: _make_overworld_ore(s, "iron", is_deepslate=True),
    "copper_ore": lambda s: _make_overworld_ore(s, "copper", is_deepslate=False),
    "deepslate/deepslate_copper_ore": lambda s: _make_overworld_ore(s, "copper", is_deepslate=True),
    "gold_ore": lambda s: _make_overworld_ore(s, "gold", is_deepslate=False),
    "deepslate/deepslate_gold_ore": lambda s: _make_overworld_ore(s, "gold", is_deepslate=True),
    "redstone_ore": lambda s: _make_overworld_ore(s, "redstone", is_deepslate=False),
    "deepslate/deepslate_redstone_ore": lambda s: _make_overworld_ore(s, "redstone", is_deepslate=True),
    "emerald_ore": lambda s: _make_overworld_ore(s, "emerald", is_deepslate=False),
    "deepslate/deepslate_emerald_ore": lambda s: _make_overworld_ore(s, "emerald", is_deepslate=True),
    "diamond_ore": lambda s: _make_overworld_ore(s, "diamond", is_deepslate=False),
    "deepslate/deepslate_diamond_ore": lambda s: _make_overworld_ore(s, "diamond", is_deepslate=True),
    "lapis_ore": lambda s: _make_overworld_ore(s, "lapis", is_deepslate=False),
    "deepslate/deepslate_lapis_ore": lambda s: _make_overworld_ore(s, "lapis", is_deepslate=True),
    "nether_gold_ore": gen_nether_gold_ore,
    "quartz_ore": gen_quartz_ore,
    "ancient_debris_side": gen_ancient_debris_side,
    "ancient_debris_top": gen_ancient_debris_top,
    "raw_iron_block": gen_raw_iron_block,
    "raw_copper_block": gen_raw_copper_block,
    "raw_gold_block": gen_raw_gold_block,
}
