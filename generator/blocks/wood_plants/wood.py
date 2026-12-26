"""
wood.py - Studio-grade illustrated-HD PBR wood architecture generators for ALL 12
Minecraft wood families (Oak, Spruce, Birch, Jungle, Acacia, Dark Oak, Mangrove,
Cherry, Pale Oak, Bamboo, Crimson, Warped).

Generates:
- Species-authentic bark (seamless periodic in X & Y)
- Concentric annual growth-ring log tops & stripped log tops (seamless periodic edges)
- Planed directional stripped logs with cathedral grain & knots
- 4-board horizontal wooden planks with per-board variation, bevels & carpenter pegs
- Bundled cylindrical bamboo blocks, hollow cut culm tops, and 2x2 bamboo parquet mosaic
- Vanilla-aligned architectural doors & trapdoors with directional stile/rail wood grain,
  beveled panel recesses, exact window cutouts, and forged metallic hinges/handles
- Gnarled cylindrical mangrove root lattices
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

from generator.core import atlas, noise, pbr
from .palettes import WOOD_SPECS, WoodSpec


def _coord_grid(size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return periodic normalized (u, v) meshgrid in [0, 1) of shape (size, size)."""
    lin = np.arange(size, dtype=np.float32) / np.float32(size)
    u = np.broadcast_to(lin[None, :], (size, size))
    v = np.broadcast_to(lin[:, None], (size, size))
    return u, v


def _periodic_dist_to_point(u: np.ndarray, v: np.ndarray, cx: float, cy: float) -> Tuple[np.ndarray, np.ndarray]:
    dx = np.abs(u - np.float32(cx))
    dx = np.minimum(dx, np.float32(1.0) - dx)
    dy = np.abs(v - np.float32(cy))
    dy = np.minimum(dy, np.float32(1.0) - dy)
    return dx, dy


def _add_wood_knots(
    grain: np.ndarray,
    height: np.ndarray,
    size: int,
    seed: int,
    direction: str = "horizontal",
    count: int = 2,
    strength: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inject realistic periodic elliptical wood knots with swirling dark rings."""
    rng = np.random.default_rng(seed + 7717)
    u, v = _coord_grid(size)
    knot_dark = np.zeros((size, size), dtype=np.float32)
    h_mod = height.copy()
    g_mod = grain.copy()

    for _ in range(count):
        cx = float(rng.uniform(0.12, 0.88))
        cy = float(rng.uniform(0.12, 0.88))
        rx = float(rng.uniform(0.032, 0.058)) if direction == "horizontal" else float(rng.uniform(0.018, 0.032))
        ry = float(rng.uniform(0.018, 0.032)) if direction == "horizontal" else float(rng.uniform(0.032, 0.058))
        dx, dy = _periodic_dist_to_point(u, v, cx, cy)
        r = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)
        mask = 1.0 - noise.smoothstep(0.45, 1.35, r)
        core = 1.0 - noise.smoothstep(0.0, 0.72, r)
        rings = 0.5 + 0.5 * np.sin(r * np.float32(16.0))
        knot_dark = np.maximum(knot_dark, np.clip(core * 0.75 + mask * (0.35 + 0.35 * rings) * strength, 0.0, 1.0))
        # Subtle recessed groove at knot edge, raised dense wood core
        h_mod = h_mod - mask * np.float32(0.12 * strength) + core * np.float32(0.07 * strength)
        g_mod = g_mod * (1.0 - mask * np.float32(0.45 * strength)) + (rings * 0.32) * (mask * np.float32(0.45 * strength))

    return np.clip(g_mod, 0.0, 1.0), np.clip(h_mod, 0.0, 1.0), knot_dark


# ==============================================================================
# 1. SPECIES-AUTHENTIC BARK / LOG SIDES
# ==============================================================================

def make_bark(species: str, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """Synthesize seamless periodic species-authentic tree bark."""
    spec = WOOD_SPECS[species]
    style = spec.bark_style
    r_ridge, r_crev = spec.bark_roughness

    if style == "birch":
        return _make_birch_bark(spec, size, seed)
    if style == "cherry":
        return _make_cherry_bark(spec, size, seed)
    if style == "spruce":
        return _make_spruce_bark(spec, size, seed)
    if style == "jungle":
        return _make_jungle_bark(spec, size, seed)
    if style == "acacia":
        return _make_acacia_bark(spec, size, seed)
    if style == "mangrove":
        return _make_mangrove_bark(spec, size, seed)
    if style == "pale_oak":
        return _make_furrowed_bark(spec, size, seed, ridge_freq=(20, 3), warp_amp=0.050, plate_cells=(16, 3), deep_cracks=True)
    if style == "dark_oak":
        return _make_furrowed_bark(spec, size, seed, ridge_freq=(16, 3), warp_amp=0.055, plate_cells=(14, 3), deep_cracks=True)
    # Default: Oak deeply furrowed vertical bark
    return _make_furrowed_bark(spec, size, seed, ridge_freq=(18, 3), warp_amp=0.045, plate_cells=(16, 3), deep_cracks=False)


def _make_furrowed_bark(
    spec: WoodSpec,
    size: int,
    seed: int,
    ridge_freq: Tuple[int, int],
    warp_amp: float,
    plate_cells: Tuple[int, int],
    deep_cracks: bool,
) -> pbr.PBRMaterial:
    """Deeply furrowed vertical fibrous tree bark (Oak, Dark Oak, Pale Oak)."""
    # Primary deep vertical bark ridges + secondary fine fibrous bark ribs
    ridged = noise.domain_warp_fbm(
        size, period=ridge_freq, octaves=5, persistence=0.56,
        warp_period=(5, 3), warp_octaves=3, warp_amp=warp_amp,
        seed=seed + 11, mode="ridged", warp_levels=1,
    )
    ridged_fine = noise.domain_warp_fbm(
        size, period=(ridge_freq[0] * 2, ridge_freq[1] * 2), octaves=4, persistence=0.52,
        warp_period=(6, 4), warp_octaves=2, warp_amp=warp_amp * 0.5,
        seed=seed + 23, mode="ridged", warp_levels=1,
    )
    # Elongated vertical bark strips (high X count, low Y count -> fibrous vertical fissures, NOT cobblestone!)
    vor = noise.voronoi(
        size, cells=plate_cells, jitter=0.78, seed=seed + 37,
        warp_amp=0.032, warp_period=(5, 2), need_f2=False,
    )
    # Narrow deep vertical crevices modulated by ridged noise so fissures vary organically in depth
    cracks = (1.0 - noise.smoothstep(0.015, 0.14 if deep_cracks else 0.11, vor.edge)) * (0.45 + 0.55 * (1.0 - ridged))
    fibers = noise.anisotropic_grain(
        size, direction="vertical", freq_along=4, freq_across=64,
        warp_amp=0.022, octaves=5, seed=seed + 71,
    )
    macro = noise.fbm(size, period=(6, 3), octaves=4, seed=seed + 109)

    # Combine fibrous vertical ridges + elongated bark strips
    plate_height = np.clip(0.42 * ridged + 0.22 * ridged_fine + 0.24 * fibers + 0.12 * (1.0 - vor.f1 * 0.5), 0.0, 1.0)
    height = np.clip(plate_height * (1.0 - 0.52 * cracks) - (0.12 if deep_cracks else 0.07) * cracks, 0.0, 1.0)
    height = noise.normalize01(height)

    tone = np.clip(height * 0.68 + fibers * 0.14 + macro * 0.12 + vor.cell_id * 0.06 - cracks * 0.22, 0.0, 1.0)
    albedo = pbr.color_ramp(tone, spec.bark_stops, smooth=True)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.32, warm_shadow_shift=(spec.name != "pale_oak"))
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.034, brush_amp=0.032,
        brush_direction="vertical", height_amp=0.026, seed=seed + 211,
    )
    if spec.name != "pale_oak":
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.10, contrast=1.06, warmth=0.03)
    else:
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.02, contrast=1.08, warmth=-0.02)

    r_ridge, r_crev = spec.bark_roughness
    rough = np.clip(r_crev - (r_crev - r_ridge) * height + 0.05 * (fibers - 0.5), 0.58, 0.96).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=rough,
        normal_strength=spec.bark_normal_strength,
        periodic=True,
    )


def _make_spruce_bark(spec: WoodSpec, size: int, seed: int) -> pbr.PBRMaterial:
    """Rugged scaly reddish-brown shingled conifer bark."""
    vor_big = noise.voronoi(
        size, cells=(12, 5), jitter=0.86, seed=seed + 17,
        warp_amp=0.032, warp_period=(5, 4), need_f2=False,
    )
    vor_fine = noise.voronoi(
        size, cells=(22, 10), jitter=0.84, seed=seed + 53,
        warp_amp=0.022, warp_period=(6, 6), need_f2=False,
    )
    # Overlapping plate lift & rough fibrous interior
    scale_groove = 1.0 - noise.smoothstep(0.015, 0.13, vor_big.edge)
    sub_groove = 1.0 - noise.smoothstep(0.015, 0.11, vor_fine.edge)
    fibers = noise.anisotropic_grain(size, direction="vertical", freq_along=5, freq_across=52, warp_amp=0.024, seed=seed + 89)
    ridge = noise.ridged_fbm(size, period=(16, 5), octaves=4, seed=seed + 131)

    height = (
        0.44 * (1.0 - scale_groove * 0.78)
        + 0.20 * (1.0 - sub_groove * 0.62)
        + 0.20 * ridge
        + 0.16 * fibers
        + 0.07 * (vor_big.cell_id - 0.5)
    )
    height = noise.normalize01(height)

    tone = np.clip(height * 0.70 + vor_big.cell_id * 0.16 + fibers * 0.14 - scale_groove * 0.24, 0.0, 1.0)
    albedo = pbr.color_ramp(tone, spec.bark_stops, smooth=True)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.34, warm_shadow_shift=True)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.038, brush_amp=0.028,
        brush_direction="vertical", height_amp=0.028, seed=seed + 193,
    )
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.14, contrast=1.06, warmth=0.04)

    r_ridge, r_crev = spec.bark_roughness
    rough = np.clip(r_crev - (r_crev - r_ridge) * height + 0.06 * scale_groove, 0.62, 0.96).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=rough,
        normal_strength=spec.bark_normal_strength,
        periodic=True,
    )


def _make_birch_bark(spec: WoodSpec, size: int, seed: int) -> pbr.PBRMaterial:
    """Crisp papery white birch bark with iconic horizontal dark charcoal lenticels & peeling curls."""
    u, v = _coord_grid(size)
    # Smooth horizontal papery grain
    paper = noise.anisotropic_grain(size, direction="horizontal", freq_along=4, freq_across=30, warp_amp=0.020, octaves=4, seed=seed + 13)
    macro = noise.fbm(size, period=(4, 6), octaves=4, seed=seed + 29)
    peel_bands = noise.domain_warp_fbm(size, period=(2, 14), octaves=4, warp_period=(3, 6), warp_amp=0.028, seed=seed + 47)

    # Sharp horizontal lenticels (multi-scale horizontal anisotropic dashes)
    lent_fine = noise.domain_warp_fbm(size, period=(6, 52), octaves=4, persistence=0.52, warp_period=(3, 12), warp_amp=0.010, seed=seed + 83)
    lent_med = noise.domain_warp_fbm(size, period=(4, 24), octaves=4, persistence=0.55, warp_period=(3, 8), warp_amp=0.014, seed=seed + 113)
    lent_mask = np.clip(
        noise.smoothstep(0.62, 0.72, lent_fine) * 0.85
        + noise.smoothstep(0.65, 0.75, lent_med) * 0.98,
        0.0, 1.0,
    )

    # Iconic dark diamond/eye-shaped birch branch knot scars (5 per tile, periodic)
    rng = np.random.default_rng(seed + 509)
    knot_scar = np.zeros((size, size), dtype=np.float32)
    scar_warp = (noise.fbm(size, period=(8, 8), octaves=3, seed=seed + 521) - 0.5) * 0.04
    for _ in range(5):
        cx = float(rng.uniform(0.0, 1.0))
        cy = float(rng.uniform(0.0, 1.0))
        rx = float(rng.uniform(0.065, 0.13))
        ry = float(rng.uniform(0.018, 0.036))
        dx, dy = _periodic_dist_to_point(u, v, cx, cy)
        d = np.sqrt((dx / rx) ** 2 + ((dy + scar_warp * 0.35) / ry) ** 2)
        knot_scar = np.maximum(knot_scar, 1.0 - noise.smoothstep(0.40, 0.92, d))

    # Warm tan peeling under-bark near a few horizontal splits
    peel_tear = noise.smoothstep(0.75, 0.85, peel_bands) * (1.0 - knot_scar)

    # Height: smooth white paper high, lenticels & knot scars recessed crevices
    height = (
        0.72
        + 0.14 * paper
        + 0.08 * macro
        - 0.34 * lent_mask
        - 0.46 * knot_scar
        - 0.18 * peel_tear
    )
    height = noise.normalize01(height)

    # Base white papery birch color
    white_tone = np.clip(0.55 + 0.25 * paper + 0.20 * macro, 0.0, 1.0)
    white_rgb = pbr.color_ramp(white_tone, [
        (0.0, (192, 188, 178)),
        (0.45, (224, 222, 214)),
        (0.82, (242, 240, 235)),
        (1.0, (252, 250, 246)),
    ], smooth=True).astype(np.float32)

    # Warm buff/tan peeling inner bark
    tan_rgb = pbr.color_ramp(paper, [
        (0.0, (132, 108, 84)),
        (0.5, (168, 144, 114)),
        (1.0, (196, 174, 142)),
    ], smooth=True).astype(np.float32)

    # Charcoal-umber dark lenticels & rough branch scars
    dark_rgb = pbr.color_ramp(paper, [
        (0.0, (28, 26, 24)),
        (0.5, (48, 44, 40)),
        (1.0, (78, 72, 64)),
    ], smooth=True).astype(np.float32)

    rgb = white_rgb * (1.0 - peel_tear[..., None] * 0.65) + tan_rgb * (peel_tear[..., None] * 0.65)
    dark_mix = np.clip(np.maximum(lent_mask * 0.94, knot_scar), 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - dark_mix) + dark_rgb * dark_mix
    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=False)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.10)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.022, brush_amp=0.020,
        brush_direction="horizontal", height_amp=0.018, seed=seed + 257,
    )

    r_ridge, r_crev = spec.bark_roughness
    rough = np.clip(r_ridge + (r_crev - r_ridge) * np.clip(dark_mix[..., 0] + peel_tear * 0.4, 0.0, 1.0) + 0.05 * (paper - 0.5), 0.46, 0.92).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=rough,
        normal_strength=spec.bark_normal_strength,
        periodic=True,
    )


def _make_cherry_bark(spec: WoodSpec, size: int, seed: int) -> pbr.PBRMaterial:
    """Glossy reddish-plum cherry bark with crisp horizontal pale dusty-pink lenticel bands."""
    u, v = _coord_grid(size)
    base_grain = noise.anisotropic_grain(size, direction="horizontal", freq_along=4, freq_across=32, warp_amp=0.016, octaves=4, seed=seed + 19)
    macro = noise.fbm(size, period=(3, 8), octaves=4, seed=seed + 73)

    # Signature horizontal Prunus cherry bark lenticels (crisp slender horizontal raised dashes!)
    lent_a = noise.fbm(size, period=(5, 48), octaves=3, persistence=0.5, seed=seed + 107)
    lent_b = noise.fbm(size, period=(3, 24), octaves=3, persistence=0.5, seed=seed + 149)
    lenticels = np.clip(
        noise.smoothstep(0.62, 0.72, lent_a) * 0.85
        + noise.smoothstep(0.65, 0.75, lent_b) * 0.95,
        0.0, 1.0,
    )
    # Subtle horizontal papery bark band lines
    band_lines = noise.ridged_fbm(size, period=(2, 16), octaves=3, seed=seed + 41)
    crevice = 1.0 - noise.smoothstep(0.18, 0.45, band_lines)

    height = 0.56 + 0.16 * base_grain + 0.10 * band_lines + 0.28 * lenticels - 0.20 * crevice
    height = noise.normalize01(height)

    bark_tone = np.clip(0.24 + 0.42 * base_grain + 0.20 * macro - 0.22 * crevice, 0.0, 0.76)
    bark_rgb = pbr.color_ramp(bark_tone, spec.bark_stops, smooth=True).astype(np.float32)
    # Pale dusty-rose / copper-tan lenticel dashes standing out cleanly against dark plum bark!
    lent_rgb = pbr.color_ramp(base_grain, [
        (0.0, (148, 92, 108)),
        (0.5, (186, 126, 138)),
        (1.0, (216, 158, 166)),
    ], smooth=True).astype(np.float32)

    rgb = bark_rgb * (1.0 - lenticels[..., None] * 0.88) + lent_rgb * (lenticels[..., None] * 0.88)
    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.26, warm_shadow_shift=True)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.022, brush_amp=0.024,
        brush_direction="horizontal", height_amp=0.018, seed=seed + 227,
    )
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.15, contrast=1.06, warmth=0.02)

    r_ridge, r_crev = spec.bark_roughness
    rough = np.clip(r_ridge + 0.28 * lenticels + 0.24 * crevice + 0.05 * (base_grain - 0.5), 0.38, 0.86).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=rough,
        normal_strength=spec.bark_normal_strength,
        periodic=True,
    )


def _make_jungle_bark(spec: WoodSpec, size: int, seed: int) -> pbr.PBRMaterial:
    """Warm ridged tropical bark with lush emerald moss nestled in vertical crevices."""
    base_mat = _make_furrowed_bark(spec, size, seed, ridge_freq=(12, 4), warp_amp=0.055, plate_cells=(9, 4), deep_cracks=False)
    moss_patch = noise.domain_warp_fbm(size, period=(5, 3), octaves=4, warp_period=(4, 4), warp_amp=0.08, seed=seed + 311)
    moss_fuzz = noise.fbm(size, period=(24, 24), octaves=4, seed=seed + 347)
    # Moss favors recessed bark grooves + moist vertical streaks
    moss_weight = np.clip(noise.smoothstep(0.46, 0.72, moss_patch) * (0.45 + 0.55 * (1.0 - base_mat.height)), 0.0, 1.0)
    moss_mask = pbr.height_blend(base_mat.height, moss_fuzz * 0.75 + 0.25, moss_weight, contrast=0.14)

    moss_rgb = pbr.color_ramp(np.clip(0.55 * moss_fuzz + 0.45 * moss_patch, 0.0, 1.0), [
        (0.0, (40, 74, 22)),
        (0.45, (64, 108, 32)),
        (0.80, (92, 138, 42)),
        (1.0, (118, 162, 54)),
    ], smooth=True)
    moss_mat = pbr.PBRMaterial(
        albedo=moss_rgb,
        height=np.clip(base_mat.height * 0.7 + moss_fuzz * 0.35 + 0.08, 0.0, 1.0),
        metallic=0.0,
        emissive=0.0,
        roughness=np.clip(0.82 - 0.14 * moss_fuzz, 0.65, 0.90).astype(np.float32),
        normal_strength=spec.bark_normal_strength,
        periodic=True,
    )
    blended = pbr.blend_materials(base_mat, moss_mat, moss_mask * 0.82)
    blended.normal_strength = spec.bark_normal_strength
    return blended


def _make_acacia_bark(spec: WoodSpec, size: int, seed: int) -> pbr.PBRMaterial:
    """Silvery-ash deeply fissured savanna bark with crisscrossing weathered diamond ridges."""
    # Intersecting diagonal/vertical ridges using Voronoi diamond cells + ridged fBm
    vor = noise.voronoi(
        size, cells=(9, 5), jitter=0.80, seed=seed + 23,
        warp_amp=0.06, warp_period=(4, 3), need_f2=False,
    )
    ridged = noise.domain_warp_fbm(
        size, period=(12, 5), octaves=5, persistence=0.58,
        warp_period=(5, 4), warp_amp=0.075, seed=seed + 59, mode="ridged",
    )
    cracks = 1.0 - noise.smoothstep(0.02, 0.24, vor.edge)
    fibers = noise.anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=44, warp_amp=0.04, seed=seed + 97)
    dust = noise.fbm(size, period=(6, 6), octaves=4, seed=seed + 137)

    height = noise.normalize01((0.52 * ridged + 0.28 * fibers + 0.20 * (1.0 - vor.f1 * 0.5)) * (1.0 - 0.72 * cracks))
    tone = np.clip(height * 0.76 + dust * 0.14 + vor.cell_id * 0.10 - cracks * 0.24, 0.0, 1.0)
    albedo = pbr.color_ramp(tone, spec.bark_stops, smooth=True)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.36, warm_shadow_shift=False)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.16)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.042, brush_amp=0.028,
        brush_direction="vertical", height_amp=0.032, seed=seed + 239,
    )
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.04, contrast=1.08, warmth=0.01)

    r_ridge, r_crev = spec.bark_roughness
    rough = np.clip(r_crev - (r_crev - r_ridge) * height + 0.05 * cracks, 0.72, 0.96).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, normal_strength=spec.bark_normal_strength, periodic=True,
    )


def _make_mangrove_bark(spec: WoodSpec, size: int, seed: int) -> pbr.PBRMaterial:
    """Gnarled twisted wetland mangrove bark with sinuous roots and damp crevices."""
    gnarl = noise.domain_warp_fbm(
        size, period=(10, 4), octaves=5, persistence=0.56,
        warp_period=(3, 3), warp_octaves=3, warp_amp=0.11,
        seed=seed + 31, mode="ridged", warp_levels=2,
    )
    fibers = noise.anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=38, warp_amp=0.065, seed=seed + 67)
    vor = noise.voronoi(size, cells=(8, 4), jitter=0.90, seed=seed + 101, warp_amp=0.07, warp_period=(4, 3), need_f2=False)
    grooves = 1.0 - noise.smoothstep(0.02, 0.20, vor.edge)

    height = noise.normalize01((0.58 * gnarl + 0.24 * fibers + 0.18 * (1.0 - vor.f1 * 0.5)) * (1.0 - 0.62 * grooves))
    tone = np.clip(height * 0.78 + vor.cell_id * 0.12 + fibers * 0.10 - grooves * 0.22, 0.0, 1.0)
    albedo = pbr.color_ramp(tone, spec.bark_stops, smooth=True)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.35, warm_shadow_shift=True)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.036, brush_amp=0.028,
        brush_direction="vertical", height_amp=0.028, seed=seed + 263,
    )
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.12, contrast=1.06, warmth=0.03)

    # Wetland bark: damp glossy lower fissures, drier fibrous ridges
    r_damp, r_dry = spec.bark_roughness
    rough = np.clip(r_damp + (r_dry - r_damp) * height - 0.10 * grooves, 0.48, 0.90).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, normal_strength=spec.bark_normal_strength, periodic=True,
    )


# ==============================================================================
# 2. LOG TOPS & STRIPPED LOG TOPS (ANNUAL GROWTH RINGS + BARK COLLAR)
# ==============================================================================

def make_log_top(species: str, size: int = 1028, seed: int = 0, stripped: bool = False) -> pbr.PBRMaterial:
    """
    Synthesize cut log cross-section with annual growth rings, radial heartwood cracks,
    sapwood/heartwood contrast, and (when not stripped) an outer bark ring.
    Guarantees 100% seamless outer edges across both X and Y.
    """
    spec = WOOD_SPECS[species]
    u, v = _coord_grid(size)
    dx = u - np.float32(0.5)
    dy = v - np.float32(0.5)

    # Squircle distance so the bark collar hugs all 4 square log faces authentically
    r_euclid = np.sqrt(dx * dx + dy * dy) * np.float32(2.0)  # 0 center -> 1 face mid -> 1.414 corner
    r_cheb = np.maximum(np.abs(dx), np.abs(dy)) * np.float32(2.0)  # 0 center -> 1 at all 4 square edges
    r_blend = 0.65 * r_euclid + 0.35 * r_cheb
    angle = np.arctan2(dy, dx)  # [-pi, pi]

    # Periodic warp fields so outer perimeter tiles seamlessly with zero seam jump
    warp1 = noise.fbm(size, period=(5, 5), octaves=4, seed=seed + 19)
    warp2 = noise.fbm(size, period=(10, 10), octaves=3, seed=seed + 53)
    fine_grain = noise.fbm(size, period=(36, 36), octaves=4, seed=seed + 89)

    # Smooth fade of radial warp near border so edge pixels are purely periodic!
    edge_fade = 1.0 - noise.smoothstep(0.84, 0.97, r_cheb)
    r_warped = r_blend + (warp1 - 0.5) * np.float32(0.14) * edge_fade + (warp2 - 0.5) * np.float32(0.05) * edge_fade

    # Concentric annual growth rings with realistic asymmetric earlywood/latewood profile
    ring_phase = r_warped * np.float32(spec.ring_count)
    ring_sin = np.sin(2.0 * np.pi * ring_phase)
    # Sharp narrow dark latewood lines, wide lighter earlywood bands
    rings = np.power(np.clip(0.5 + 0.5 * ring_sin, 0.0, 1.0), 0.58).astype(np.float32)
    fine_rings = 0.5 + 0.5 * np.sin(2.0 * np.pi * ring_phase * np.float32(3.0))
    ring_signal = np.clip(rings * 0.80 + fine_rings * 0.20, 0.0, 1.0)

    # Radial medullary rays & natural drying cracks radiating from center pith
    ray_noise = np.sin(angle * np.float32(28.0) + (warp1 - 0.5) * np.float32(5.0)) * 0.5 + 0.5
    ray_fine = np.sin(angle * np.float32(64.0) + (warp2 - 0.5) * np.float32(7.0)) * 0.5 + 0.5
    rays = (0.55 * ray_noise + 0.45 * ray_fine) * edge_fade

    # 3-5 organic radial heartwood checks (cracks) tapering out before bark collar
    rng = np.random.default_rng(seed + 419)
    cracks = np.zeros((size, size), dtype=np.float32)
    n_cracks = 4 if spec.bark_style != "fungus" else 5
    for _ in range(n_cracks):
        c_ang = float(rng.uniform(-np.pi, np.pi))
        c_len = float(rng.uniform(0.38, 0.72))
        da = np.abs(np.arctan2(np.sin(angle - c_ang), np.cos(angle - c_ang)))
        da_w = np.abs(da + (warp2 - 0.5) * np.float32(0.06))
        width = np.float32(0.018) / np.maximum(r_euclid, np.float32(0.18))
        c_line = (1.0 - noise.smoothstep(0.0, 1.0, da_w / np.clip(width, 0.008, 0.06)))
        c_len_mask = noise.smoothstep(0.03, 0.14, r_euclid) * (1.0 - noise.smoothstep(c_len * 0.75, c_len, r_euclid))
        cracks = np.maximum(cracks, c_line * c_len_mask)

    # Central dark pith knot
    pith = 1.0 - noise.smoothstep(0.02, 0.09, r_warped)

    # Heartwood -> Sapwood transition
    sap_t = noise.smoothstep(0.42, 0.76, r_warped)
    wood_tone = np.clip(
        0.52
        + (ring_signal - 0.5) * np.float32(spec.ring_contrast * 1.45)
        + (fine_grain - 0.5) * 0.18
        + (rays - 0.5) * 0.10
        - cracks * 0.52
        - pith * 0.34,
        0.0, 1.0,
    )
    hw_rgb = pbr.color_ramp(wood_tone, spec.heartwood_stops, smooth=True).astype(np.float32)
    sw_rgb = pbr.color_ramp(wood_tone, spec.sapwood_stops, smooth=True).astype(np.float32)
    wood_rgb = hw_rgb * (1.0 - sap_t[..., None]) + sw_rgb * sap_t[..., None]

    wood_height = np.clip(
        0.55
        + (ring_signal - 0.5) * 0.22
        + (rays - 0.5) * 0.08
        + (fine_grain - 0.5) * 0.12
        - cracks * 0.44
        - pith * 0.18,
        0.0, 1.0,
    )

    r_lo, r_hi = spec.stripped_roughness
    wood_rough = np.clip(r_lo + (r_hi - r_lo) * (1.0 - ring_signal * 0.65) + cracks * 0.20, 0.50, 0.94).astype(np.float32)

    emissive = np.zeros((size, size), dtype=np.float32)
    if spec.emissive_strength > 0.0:
        # Subtle bioluminescent glowing fungal hyphae veins on Crimson & Warped stems!
        hyphae_n = noise.ridged_fbm(size, period=(10, 10), octaves=4, seed=seed + 613)
        vein_mask = np.clip(
            noise.smoothstep(0.76, 0.90, hyphae_n) * (0.4 + 0.6 * (1.0 - ring_signal))
            + cracks * 0.65,
            0.0, 1.0,
        ) * (1.0 - noise.smoothstep(0.78, 0.92, r_cheb) if not stripped else 0.75)
        em_scale = spec.emissive_strength * (0.55 if stripped else 1.0)
        emissive = np.clip(vein_mask * np.float32(em_scale), 0.0, 0.85).astype(np.float32)
        em_col = np.array(spec.emissive_rgb, dtype=np.float32)[None, None, :]
        wood_rgb = wood_rgb * (1.0 - vein_mask[..., None] * 0.55) + em_col * (vein_mask[..., None] * 0.55)

    if not stripped:
        # Outer sculpted bark ring around the square perimeter (exact ~1.5/16 = 0.095 margin, periodic along edges!)
        bark_field = noise.ridged_fbm(size, period=(12, 12), octaves=4, seed=seed + 307)
        bark_detail = noise.fbm(size, period=(24, 24), octaves=4, seed=seed + 353)
        bark_thresh = 0.825 + (warp2 - 0.5) * 0.045 * (1.0 - noise.smoothstep(0.90, 0.98, r_cheb))
        bark_mask = noise.smoothstep(-0.025, 0.025, r_cheb - bark_thresh)

        # Cambium thin transition dark line right between sapwood & bark
        cambium = np.exp(-((r_cheb - bark_thresh) / 0.018) ** 2).astype(np.float32)

        bark_tone = np.clip(0.55 * bark_field + 0.45 * bark_detail, 0.0, 1.0)
        if spec.bark_style == "birch":
            # Birch bark collar: crisp dark-and-white papery rim
            bark_rgb = pbr.color_ramp(bark_tone, [
                (0.0, (44, 42, 38)),
                (0.32, (148, 140, 128)),
                (0.62, (226, 224, 218)),
                (1.0, (246, 244, 238)),
            ], smooth=True).astype(np.float32)
        else:
            bark_rgb = pbr.color_ramp(bark_tone, spec.bark_stops, smooth=True).astype(np.float32)

        rgb = wood_rgb * (1.0 - bark_mask[..., None]) + bark_rgb * bark_mask[..., None]
        rgb *= (1.0 - 0.22 * cambium)[..., None]

        bark_h = np.clip(0.52 + 0.36 * bark_field + 0.12 * bark_detail, 0.0, 1.0)
        height = wood_height * (1.0 - bark_mask) + bark_h * bark_mask - 0.14 * cambium
        height = noise.normalize01(height)

        br_lo, br_hi = spec.bark_roughness
        bark_rough = np.clip(br_hi - (br_hi - br_lo) * bark_field, 0.55, 0.95)
        rough = (wood_rough * (1.0 - bark_mask) + bark_rough * bark_mask).astype(np.float32)
    else:
        # Stripped log top: blend subtly to uniform periodic sapwood ring right at extreme border so edges tile cleanly
        border_blend = noise.smoothstep(0.90, 0.99, r_cheb)
        per_ring = noise.fbm(size, period=(16, 16), octaves=4, seed=seed + 379)
        per_rgb = pbr.color_ramp(np.clip(0.4 + 0.45 * per_ring, 0.0, 1.0), spec.sapwood_stops, smooth=True).astype(np.float32)
        rgb = wood_rgb * (1.0 - border_blend[..., None] * 0.55) + per_rgb * (border_blend[..., None] * 0.55)
        height = noise.normalize01(wood_height * (1.0 - border_blend * 0.35) + (0.5 + 0.2 * per_ring) * (border_blend * 0.35))
        rough = wood_rough

    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.28, warm_shadow_shift=(spec.name not in ("pale_oak", "warped")))
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.13)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.028, brush_amp=0.020,
        brush_direction="horizontal", height_amp=0.02, seed=seed + 461,
    )
    if spec.name not in ("pale_oak",):
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.10, contrast=1.05, warmth=0.02)

    return pbr.PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=emissive,
        roughness=rough,
        normal_strength=2.8 if stripped else 3.2,
        periodic=True,
    )


# ==============================================================================
# 3. STRIPPED LOG SIDES (PLANED DIRECTIONAL WOOD GRAIN + KNOTS)
# ==============================================================================

def make_stripped_wood(species: str, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """Clean vertical directional anisotropic wood grain for stripped logs & stems."""
    spec = WOOD_SPECS[species]
    is_fungus = spec.bark_style == "fungus"

    grain = noise.anisotropic_grain(
        size, direction="vertical",
        freq_along=3 if not is_fungus else 4,
        freq_across=34 if not is_fungus else 26,
        warp_amp=0.032 if not is_fungus else 0.065,
        octaves=5, persistence=0.54, seed=seed + 13,
        ring_freq=5 if not is_fungus else 4,
        ring_amp=0.38 if not is_fungus else 0.30,
    )
    pores = noise.anisotropic_grain(
        size, direction="vertical", freq_along=8, freq_across=76,
        warp_amp=0.014, octaves=3, seed=seed + 47,
    )
    macro = noise.fbm(size, period=(6, 3), octaves=3, seed=seed + 83)

    height = np.clip(0.62 * grain + 0.24 * pores + 0.14 * macro, 0.0, 1.0)
    if not is_fungus:
        grain, height, knot_dark = _add_wood_knots(grain, height, size, seed + 127, direction="vertical", count=2, strength=0.45)
    else:
        knot_dark = np.zeros((size, size), dtype=np.float32)

    tone = np.clip(0.68 * grain + 0.18 * macro + 0.14 * pores - 0.32 * knot_dark, 0.0, 1.0)
    albedo = pbr.color_ramp(tone, spec.stripped_stops, smooth=True)

    emissive = np.zeros((size, size), dtype=np.float32)
    if spec.emissive_strength > 0.0:
        # Subtle pulsing vertical fungal filaments in stripped crimson/warped stems
        vein_field = noise.domain_warp_fbm(
            size, period=(16, 4), octaves=4, warp_period=(4, 4), warp_amp=0.06,
            seed=seed + 577, mode="ridged",
        )
        vein = noise.smoothstep(0.80, 0.93, vein_field)
        emissive = (vein * np.float32(spec.emissive_strength * 0.45)).astype(np.float32)
        em_col = np.array(spec.emissive_rgb, dtype=np.float32)[None, None, :]
        rgb = albedo.astype(np.float32) * (1.0 - vein[..., None] * 0.42) + em_col * (vein[..., None] * 0.42)
        albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.20, warm_shadow_shift=(spec.name not in ("pale_oak", "warped")))
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.11)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.022, brush_amp=0.026,
        brush_direction="vertical", height_amp=0.020, seed=seed + 223,
    )
    if spec.name != "pale_oak":
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.10, contrast=1.05, warmth=0.02)

    r_lo, r_hi = spec.stripped_roughness
    rough = np.clip(r_hi - (r_hi - r_lo) * grain + 0.06 * knot_dark, 0.48, 0.86).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=emissive,
        roughness=rough,
        normal_strength=2.3,
        periodic=True,
    )


# ==============================================================================
# 4. WOOD PLANKS (4 HORIZONTAL BOARDS, BEVELS, STAGGERED END-JOINTS, PEGS)
# ==============================================================================

def make_planks(species: str, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """
    4 horizontal wooden planks with unique per-board grain phase, natural warm/cool
    plank variation, beveled tongue-and-groove seams, staggered butt joints & pegs.
    """
    spec = WOOD_SPECS[species]
    is_bamboo = species == "bamboo"
    is_fungus = spec.bark_style == "fungus"

    # 4 horizontal plank courses matching classic Minecraft plank proportions
    grid = noise.masonry_grid(
        size,
        rows=4,
        cols=2,
        stagger=0.5,
        mortar_width=0.042,
        bevel_width=0.075,
        jitter=0.0,
        warp_amp=0.0025,
        warp_period=(8, 8),
        seed=seed + 7,
    )

    # Generate 2 independent periodic horizontal grain sheets and blend/shift per board ID!
    g_a = noise.anisotropic_grain(
        size, direction="horizontal",
        freq_along=3 if not is_bamboo else 5,
        freq_across=36 if not is_bamboo else 52,
        warp_amp=0.028 if not is_fungus else 0.055,
        octaves=5, persistence=0.54, seed=seed + 31,
        ring_freq=6 if not is_bamboo else 0,
        ring_amp=0.35,
    )
    g_b = noise.anisotropic_grain(
        size, direction="horizontal",
        freq_along=4 if not is_bamboo else 6,
        freq_across=42 if not is_bamboo else 60,
        warp_amp=0.024 if not is_fungus else 0.050,
        octaves=5, persistence=0.52, seed=seed + 97,
        ring_freq=5 if not is_bamboo else 0,
        ring_amp=0.32,
        phase=(0.37, 0.61),
    ) if False else noise.anisotropic_grain(
        size, direction="horizontal",
        freq_along=4 if not is_bamboo else 6,
        freq_across=42 if not is_bamboo else 60,
        warp_amp=0.024 if not is_fungus else 0.050,
        octaves=5, persistence=0.52, seed=seed + 97,
        ring_freq=5 if not is_bamboo else 0,
        ring_amp=0.32,
    )

    # Shift grain smoothly per board so no grain lines jump continuously across seams
    board_mix = np.clip(grid.brick_id, 0.0, 1.0)
    grain = g_a * board_mix + g_b * (1.0 - board_mix)

    fine = noise.anisotropic_grain(size, direction="horizontal", freq_along=8, freq_across=80, warp_amp=0.012, octaves=3, seed=seed + 157)
    knot_h = np.clip(0.65 * grain + 0.35 * fine, 0.0, 1.0)
    if not is_bamboo and not is_fungus:
        grain, knot_h, knot_dark = _add_wood_knots(grain, knot_h, size, seed + 211, direction="horizontal", count=2, strength=0.42)
    else:
        knot_dark = np.zeros((size, size), dtype=np.float32)

    # Subtle carpenter dowel pegs near both ends of each plank (in local_u, local_v)
    peg_mask = np.zeros((size, size), dtype=np.float32)
    if not is_bamboo:
        for pu in (0.045, 0.955):
            for pv in (0.28, 0.72):
                d_peg = np.sqrt(((grid.local_u - pu) * 2.0) ** 2 + (grid.local_v - pv) ** 2)
                peg_mask = np.maximum(peg_mask, 1.0 - noise.smoothstep(0.032, 0.055, d_peg))
        peg_mask *= (1.0 - grid.mortar_mask)

    # Combine plank bevel geometry + grain relief + subtle per-board elevation jitter
    board_z = (grid.brick_id - 0.5) * 0.055
    height = (
        grid.height * (0.76 + 0.18 * knot_h + board_z)
        - peg_mask * 0.16
        - grid.mortar_mask * 0.12
    )
    height = np.clip(height, 0.0, 1.0).astype(np.float32)

    # Per-plank tonal warmth/lightness variation
    board_tone_shift = (grid.brick_id - 0.5) * 0.20
    tone = np.clip(
        0.54 + (grain - 0.5) * 0.62 + (fine - 0.5) * 0.14 + board_tone_shift - knot_dark * 0.32 - peg_mask * 0.30,
        0.0, 1.0,
    )
    wood_rgb = pbr.color_ramp(tone, spec.plank_stops, smooth=True).astype(np.float32)

    # Dark crisp recessed seams + subtle bevel highlight
    mortar_col = np.array(spec.plank_mortar_rgb, dtype=np.float32)[None, None, :]
    m_mix = np.clip(grid.mortar_mask * 0.92, 0.0, 1.0)[..., None]
    rgb = wood_rgb * (1.0 - m_mix) + mortar_col * m_mix
    # Subtle warm bevel catchlight along plank edges
    rgb = rgb + (255.0 - rgb) * (grid.bevel_mask * 0.06)[..., None]
    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.28, warm_shadow_shift=(spec.name not in ("pale_oak", "warped")))
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.12)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.022, brush_amp=0.024,
        brush_direction="horizontal", height_amp=0.018, seed=seed + 313,
    )
    if spec.name != "pale_oak":
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.10, contrast=1.05, warmth=0.02)

    r_lo, r_hi = spec.plank_roughness
    rough = np.clip(
        r_hi - (r_hi - r_lo) * grain + 0.16 * grid.mortar_mask + 0.08 * knot_dark + 0.08 * peg_mask,
        0.42, 0.92,
    ).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=rough,
        normal_strength=2.8,
        periodic=True,
    )


# ==============================================================================
# 5. BAMBOO BLOCK, STRIPPED BAMBOO, TOPS & BAMBOO MOSAIC PARQUET
# ==============================================================================

def make_bamboo_block(stripped: bool, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """4 vertical cylindrical bamboo culms bundled side-by-side with staggered raised nodes."""
    spec = WOOD_SPECS["bamboo"]
    u, v = _coord_grid(size)

    # 4 vertical culms across X
    n_culms = 4
    cu = u * n_culms
    culm_idx = np.floor(cu).astype(np.int32) % n_culms
    lu = cu - np.floor(cu)  # [0, 1) across each cylindrical culm

    # Cylindrical height cross-section (0 at crevice between culms, 1 at culm crown)
    cyl = np.sqrt(np.clip(1.0 - (2.0 * lu - 1.0) ** 2, 0.0, 1.0)).astype(np.float32)
    seam = 1.0 - noise.smoothstep(0.02, 0.10, np.minimum(lu, 1.0 - lu))

    # Staggered horizontal bamboo node rings per culm
    node_offsets = np.array([0.16, 0.58, 0.34, 0.78], dtype=np.float32)
    nv = np.mod(v + node_offsets[culm_idx], 1.0)
    # Double-ridge bamboo nodal ring (protruding collar + fine dark crease)
    d_node = np.minimum(nv, 1.0 - nv)
    node_ridge = np.exp(-((d_node - 0.022) / 0.016) ** 2).astype(np.float32)
    node_crease = np.exp(-(d_node / 0.008) ** 2).astype(np.float32)
    node_band = np.exp(-(d_node / 0.048) ** 2).astype(np.float32)

    fibers = noise.anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=56, warp_amp=0.012, octaves=4, seed=seed + 23)
    macro = noise.fbm(size, period=(8, 4), octaves=3, seed=seed + 61)

    # Per-culm subtle tone offset
    culm_shifts = np.array([-0.06, 0.05, -0.02, 0.07], dtype=np.float32)[culm_idx]

    height = np.clip(
        0.16 + 0.62 * cyl + 0.14 * node_ridge - 0.16 * node_crease - 0.22 * seam + 0.08 * fibers,
        0.0, 1.0,
    ).astype(np.float32)

    tone = np.clip(
        0.38 + 0.36 * cyl + 0.16 * fibers + 0.10 * macro + culm_shifts
        + 0.16 * node_ridge - 0.28 * node_crease - 0.36 * seam,
        0.0, 1.0,
    )
    stops = spec.stripped_stops if stripped else spec.bark_stops
    rgb = pbr.color_ramp(tone, stops, smooth=True).astype(np.float32)

    # Pale golden-buff collar tint on bamboo nodes
    node_tint = np.array([216, 198, 124] if not stripped else [190, 160, 74], dtype=np.float32)[None, None, :]
    rgb = rgb * (1.0 - node_band[..., None] * 0.38) + node_tint * (node_band[..., None] * 0.38)
    # Dark nodal groove & inter-culm shadow
    rgb *= (1.0 - 0.38 * node_crease - 0.48 * seam)[..., None]

    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.24, warm_shadow_shift=True)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.020, brush_amp=0.024,
        brush_direction="vertical", height_amp=0.015, seed=seed + 199,
    )
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.12, contrast=1.06, warmth=0.02)

    r_lo, r_hi = spec.stripped_roughness if stripped else spec.bark_roughness
    rough = np.clip(r_lo + (r_hi - r_lo) * (1.0 - cyl * 0.7) + 0.20 * seam + 0.16 * node_crease, 0.30, 0.88).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, normal_strength=3.0, periodic=True,
    )


def make_bamboo_block_top(stripped: bool, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """4x4 periodic bundle of cut hollow cylindrical bamboo culm cross-sections."""
    spec = WOOD_SPECS["bamboo"]
    u, v = _coord_grid(size)
    n = 4
    gu, gv = u * n, v * n
    ix = np.floor(gu).astype(np.int32) % n
    iy = np.floor(gv).astype(np.int32) % n
    lu = gu - np.floor(gu) - 0.5
    lv = gv - np.floor(gv) - 0.5

    # Per-culm deterministic slight center jitter & tone shift
    cell_hash = ((ix * 73856093) ^ (iy * 19349663) ^ (seed * 83492791)) & 0xFFFF
    tone_off = ((cell_hash % 100) / 100.0 - 0.5) * 0.14

    r = np.sqrt(lu * lu + lv * lv) * 2.0  # 0 center -> 1 edge of cell
    ang = np.arctan2(lv, lu)

    fibers = noise.fbm(size, period=(24, 24), octaves=4, seed=seed + 43)
    radial = 0.5 + 0.5 * np.sin(ang * 18.0 + fibers * 4.0)

    # Outer dark void between cylinders (r > 0.94), outer rind (0.80..0.94), fibrous wall (0.42..0.80), hollow pith (r < 0.42)
    outer_void = noise.smoothstep(0.88, 0.99, r)
    rind = noise.smoothstep(0.76, 0.84, r) * (1.0 - outer_void)
    pith_hole = 1.0 - noise.smoothstep(0.36, 0.48, r)
    wall = (1.0 - outer_void) * (1.0 - pith_hole)

    # Rounded wall rim height
    wall_arch = np.sin(np.clip((r - 0.38) / 0.56, 0.0, 1.0) * np.pi)
    height = np.clip(
        0.18 + 0.68 * wall_arch * wall + 0.10 * fibers + 0.06 * radial * wall - 0.25 * pith_hole - 0.20 * outer_void,
        0.0, 1.0,
    ).astype(np.float32)

    wall_tone = np.clip(0.45 + 0.35 * wall_arch + 0.15 * fibers + 0.08 * radial + tone_off, 0.0, 1.0)
    wall_rgb = pbr.color_ramp(wall_tone, spec.stripped_stops, smooth=True).astype(np.float32)
    rind_rgb = pbr.color_ramp(np.clip(0.35 + 0.5 * fibers + tone_off, 0.0, 1.0), spec.bark_stops if not stripped else spec.stripped_stops, smooth=True).astype(np.float32)
    hole_rgb = np.array([62, 54, 22] if not stripped else [92, 76, 30], dtype=np.float32)[None, None, :]
    void_rgb = np.array([46, 52, 18] if not stripped else [82, 68, 28], dtype=np.float32)[None, None, :]

    rgb = wall_rgb * (1.0 - rind[..., None]) + rind_rgb * rind[..., None]
    rgb = rgb * (1.0 - pith_hole[..., None] * 0.88) + hole_rgb * (pith_hole[..., None] * 0.88)
    rgb = rgb * (1.0 - outer_void[..., None] * 0.85) + void_rgb * (outer_void[..., None] * 0.85)

    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=True)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = pbr.add_micro_detail(albedo, height, speckle_amp=0.028, brush_amp=0.02, height_amp=0.018, seed=seed + 241)
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.10, contrast=1.06)

    rough = np.clip(0.46 + 0.30 * pith_hole + 0.24 * outer_void + 0.08 * (1.0 - wall_arch), 0.36, 0.90).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, normal_strength=3.0, periodic=True,
    )


def make_bamboo_mosaic(size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """2x2 parquet weave of alternating vertical & horizontal narrow golden bamboo slats."""
    spec = WOOD_SPECS["bamboo"]
    u, v = _coord_grid(size)

    # 2x2 quadrants
    qx = (u >= 0.5).astype(np.int32)
    qy = (v >= 0.5).astype(np.int32)
    is_vert = ((qx + qy) & 1) == 0

    lu = (u * 2.0) % 1.0
    lv = (v * 2.0) % 1.0

    # 4 narrow slats per quadrant
    n_slats = 4
    slat_coord = np.where(is_vert, lu * n_slats, lv * n_slats)
    slat_along = np.where(is_vert, lv, lu)
    slat_idx = np.floor(slat_coord).astype(np.int32) % n_slats
    slat_frac = slat_coord - np.floor(slat_coord)

    # Crisp bevel edges around each slat & quadrant border
    d_slat = np.minimum(slat_frac, 1.0 - slat_frac)
    d_quad = np.minimum(np.minimum(lu, 1.0 - lu), np.minimum(lv, 1.0 - lv))
    d_edge = np.minimum(d_slat / n_slats, d_quad)

    groove = 1.0 - noise.smoothstep(0.004, 0.014, d_edge)
    bevel = noise.smoothstep(0.008, 0.036, d_edge)
    slat_arch = np.sqrt(np.clip(bevel, 0.0, 1.0)).astype(np.float32)

    # Directional bamboo fibers matching each quadrant's orientation!
    g_v = noise.anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=56, warp_amp=0.015, seed=seed + 17)
    g_h = noise.anisotropic_grain(size, direction="horizontal", freq_along=4, freq_across=56, warp_amp=0.015, seed=seed + 53)
    grain = np.where(is_vert, g_v, g_h)

    # Deterministic per-slat tonal offset
    sh = ((qx * 31 + qy * 97 + slat_idx * 17 + seed) * 2654435761) & 0xFFFF
    slat_tone = ((sh % 100) / 100.0 - 0.5) * 0.22
    # Subtle bamboo node lines across slats
    node = np.exp(-((slat_along - ((sh % 60) / 100.0 + 0.2)) / 0.018) ** 2).astype(np.float32)

    height = np.clip(0.14 + 0.72 * slat_arch + 0.10 * grain + 0.05 * node - 0.15 * groove, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.50 + (grain - 0.5) * 0.52 + slat_tone + 0.08 * node - 0.35 * groove, 0.0, 1.0)
    rgb = pbr.color_ramp(tone, spec.plank_stops, smooth=True).astype(np.float32)
    mortar_col = np.array(spec.plank_mortar_rgb, dtype=np.float32)[None, None, :]
    rgb = rgb * (1.0 - groove[..., None] * 0.88) + mortar_col * (groove[..., None] * 0.88)

    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.28, warm_shadow_shift=True)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14)
    albedo, height = pbr.add_micro_detail(albedo, height, speckle_amp=0.020, brush_amp=0.022, height_amp=0.016, seed=seed + 271)
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.12, contrast=1.06)

    rough = np.clip(0.42 + 0.18 * (1.0 - grain) + 0.26 * groove, 0.34, 0.86).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, normal_strength=2.9, periodic=True,
    )


# ==============================================================================
# 6. ARCHITECTURAL DOORS & TRAPDOORS (VANILLA SILHOUETTE + METALLIC HARDWARE)
# ==============================================================================

def _detect_door_hardware_mask(
    v_rgb: np.ndarray,
    v_alpha: np.ndarray,
    spec: WoodSpec,
) -> np.ndarray:
    """
    Identify wrought-iron / metallic hinge, handle, latch, and bracket pixels
    in a 16x16 vanilla door or trapdoor texture.
    """
    op = v_alpha > 10
    rgb = v_rgb.astype(np.float32)
    # Estimate dominant wood RGB from opaque median
    if not np.any(op):
        return np.zeros(v_alpha.shape, dtype=bool)
    med = np.median(rgb[op], axis=0)
    med_sat = float(med.max() - med.min())
    pix_sat = rgb.max(axis=-1) - rgb.min(axis=-1)
    pix_lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    med_lum = 0.299 * med[0] + 0.587 * med[1] + 0.114 * med[2]

    # Color distance from wood median (normalized)
    dist = np.linalg.norm(rgb - med[None, None, :], axis=-1)

    # Neutral gray / iron hardware stands out on saturated woods (oak, spruce, jungle, acacia, dark_oak, mangrove, cherry, bamboo, crimson, warped)
    is_neutral_iron = (
        op
        & (pix_sat < max(16.0, med_sat * 0.34))
        & (pix_lum > 34.0)
        & (pix_lum < 185.0)
        & (dist > 28.0)
    )
    # Dark forged iron hinges on light/pale woods (birch, pale_oak, cherry)
    is_dark_iron = (
        op
        & (pix_sat < 22.0)
        & (pix_lum < min(115.0, med_lum * 0.62))
        & (dist > 45.0)
    )
    # Golden/brass latches on dark/crimson/warped woods (warm yellow-gold vs red/teal/brown wood)
    is_brass = (
        op
        & (rgb[..., 0] > 145.0)
        & (rgb[..., 1] > 115.0)
        & (rgb[..., 2] < 95.0)
        & (rgb[..., 0] - rgb[..., 2] > 55.0)
        & (dist > 55.0)
        & (spec.name in ("dark_oak", "mangrove", "crimson", "warped", "spruce"))
    )

    hw = is_neutral_iron | is_dark_iron | is_brass

    # Keep hardware compact: hardware in Minecraft doors/trapdoors never covers > 18% of the texture
    if float(hw.mean()) > 0.20:
        # Tighten to highest-contrast pixels (classic hinges/handles are tiny 1x2 or 2x2 clusters)
        hw = op & (pix_sat < 14.0) & (dist > 58.0) & (pix_lum < 150.0)

    # Ensure pale_oak/birch shoji white paper panels are NOT misclassified as iron!
    if spec.name in ("birch", "pale_oak"):
        hw = hw & (pix_lum < 125.0)

    return hw


def make_door_or_trapdoor(
    species: str,
    vanilla_path: Path,
    size: int = 1028,
    seed: int = 0,
    is_trapdoor: bool = False,
) -> pbr.PBRMaterial:
    """
    Synthesize 1028x1028 beveled wooden joinery doors & trapdoors guided by the
    exact vanilla Bedrock silhouette, preserving every window cutout, panel recess,
    birch/cherry parchment panel, and forged metallic hinge/handle!
    """
    spec = WOOD_SPECS[species]
    vref = atlas.load_vanilla_ref(vanilla_path)
    guide = atlas.upscale_vanilla_guide(vref, target_size=size, alpha_mode="binary", guide_blur_sigma=0.0)

    # Crisp vanilla RGB & luminance maps at 16x16 and upscaled to 1028x1028
    v_rgb = vref.rgba[..., :3]
    v_a = vref.rgba[..., 3]
    hw_16 = _detect_door_hardware_mask(v_rgb, v_a, spec)

    # Detect birch/cherry light paper-shoji inset panels (high brightness, low sat)
    v_lum = 0.299 * v_rgb[..., 0] + 0.587 * v_rgb[..., 1] + 0.114 * v_rgb[..., 2]
    v_sat = v_rgb.max(axis=-1).astype(np.float32) - v_rgb.min(axis=-1).astype(np.float32)
    is_paper_16 = np.zeros((16, 16), dtype=bool)
    if species == "birch":
        is_paper_16 = (v_a > 10) & (v_lum > 218.0) & (v_sat < 36.0) & (~hw_16)

    # Upscale structural masks cleanly (nearest keeps razor-sharp architectural lines!)
    hw_mask = guide.map_region_mask(hw_16, smooth_px=0.0)
    hw_bool = hw_mask > 0.5
    paper_mask = guide.map_region_mask(is_paper_16, smooth_px=0.0)

    # Build architectural relief heightmap from vanilla luminance + crisp 16x16 joinery bevels
    # Smoothly filter nearest_rgb luminance to derive panel recesses & frame moldings
    near_f = guide.nearest_rgb.astype(np.float32)
    near_lum = (0.299 * near_f[..., 0] + 0.587 * near_f[..., 1] + 0.114 * near_f[..., 2]) / 255.0

    # Quantize local luminance structure smoothly with small chamfer blur (~10px at 1028 = clean architectural bevel!)
    chamfer_sigma = max(2.0, size * 0.0085)
    struct_h = ndimage.gaussian_filter(near_lum, sigma=chamfer_sigma)
    # Normalize structural height inside opaque area
    inside = guide.island_mask
    if np.any(inside):
        lo_p = float(np.percentile(struct_h[inside], 8))
        hi_p = float(np.percentile(struct_h[inside], 94))
        struct_h = np.clip((struct_h - lo_p) / max(hi_p - lo_p, 0.08), 0.0, 1.0)
    else:
        struct_h = np.full((size, size), 0.5, dtype=np.float32)

    # Chamfered outer frame + crisp bevel around every window cutout!
    edge_bevel = np.zeros((size, size), dtype=np.float32)
    if np.any(~inside):
        d_in = ndimage.distance_transform_edt(inside).astype(np.float32)
        edge_bevel = noise.smoothstep(0.0, max(10.0, size * 0.018), d_in)
    else:
        u, v = _coord_grid(size)
        d_border = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
        edge_bevel = noise.smoothstep(0.0, 0.018, d_border)

    # Detect local grain orientation: vertical grain on vertical stiles (|dLum/dx| > |dLum/dy|), horizontal on rails
    gy_s = np.abs(ndimage.sobel(struct_h, axis=0))
    gx_s = np.abs(ndimage.sobel(struct_h, axis=1))
    # Smooth orientation preference across each architectural member
    orient_raw = ndimage.gaussian_filter((gy_s - gx_s), sigma=max(8.0, size * 0.025))
    horiz_weight = noise.smoothstep(-0.08, 0.08, orient_raw)

    # Synthesize crisp directional 1028x1028 wood grain (both vertical and horizontal)
    grain_v = noise.anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=44, warp_amp=0.022, octaves=5, seed=seed + 17, ring_freq=5, ring_amp=0.28)
    grain_h = noise.anisotropic_grain(size, direction="horizontal", freq_along=4, freq_across=44, warp_amp=0.022, octaves=5, seed=seed + 61, ring_freq=5, ring_amp=0.28)
    grain = grain_v * (1.0 - horiz_weight) + grain_h * horiz_weight
    fine_grain = noise.fbm(size, period=(48, 48), octaves=3, seed=seed + 109)

    # Color synthesis: anchor hue/value faithfully to the vanilla door design while replacing
    # pixelated blocks with razor-sharp illustrated wood grain!
    smooth_guide = ndimage.gaussian_filter(guide.guide_rgb.astype(np.float32), sigma=(max(2.0, size * 0.006), max(2.0, size * 0.006), 0.0))
    # Blend crisp nearest structural tones (for dark panel grooves) with smooth guide
    base_rgb = 0.62 * smooth_guide + 0.38 * near_f

    # Modulate with crisp wood grain + species palette richness
    wood_detail = (grain - 0.5) * 0.30 + (fine_grain - 0.5) * 0.08
    wood_palette_rgb = pbr.color_ramp(np.clip(0.5 + (grain - 0.5) * 0.72 + (struct_h - 0.5) * 0.36, 0.0, 1.0), spec.plank_stops, smooth=True).astype(np.float32)

    # Mix 70% vanilla-guided luminance/color with 30% species grain palette, then inject wood fiber contrast
    rgb = base_rgb * (1.0 + wood_detail[..., None]) * 0.72 + wood_palette_rgb * 0.28
    # Subtle bevel catchlight near cutout openings & edges
    rgb = rgb * (0.86 + 0.14 * edge_bevel[..., None])

    # Crisp architectural dark line along sharp structural luminance drops (joinery grooves!)
    grad_mag = np.sqrt(gx_s * gx_s + gy_s * gy_s)
    groove = noise.smoothstep(0.16, 0.58, grad_mag) * (1.0 - hw_mask)
    rgb *= (1.0 - 0.22 * groove)[..., None]

    # Wood heightmap: architectural bevels + panel recesses + wood grain micro-relief
    height = np.clip(
        0.22 + 0.52 * struct_h * edge_bevel + 0.18 * grain + 0.06 * fine_grain - 0.16 * groove,
        0.0, 1.0,
    ).astype(np.float32)

    r_lo, r_hi = spec.plank_roughness
    rough = np.clip(r_hi - (r_hi - r_lo) * grain + 0.14 * groove, 0.45, 0.88).astype(np.float32)
    metallic = np.zeros((size, size), dtype=np.float32)

    # Birch shoji parchment panels: warm woven cream paper texture!
    if np.any(is_paper_16):
        paper_tex, _, _ = noise.weave_pattern(size, threads_x=48, threads_y=48, seed=seed + 313)
        paper_rgb = pbr.color_ramp(np.clip(0.42 + 0.48 * paper_tex, 0.0, 1.0), [
            (0.0, (218, 210, 186)),
            (0.5, (238, 232, 212)),
            (1.0, (252, 248, 234)),
        ], smooth=True).astype(np.float32)
        pm = paper_mask[..., None]
        rgb = rgb * (1.0 - pm) + paper_rgb * pm
        height = height * (1.0 - paper_mask) + (0.38 + 0.14 * paper_tex) * paper_mask
        rough = rough * (1.0 - paper_mask) + (0.72 + 0.10 * (1.0 - paper_tex)) * paper_mask

    # Forged metallic iron / antique brass hinges, handles, rings & latches!
    if np.any(hw_bool):
        hw_dist = ndimage.distance_transform_edt(hw_bool).astype(np.float32)
        hw_dome = noise.smoothstep(0.0, max(6.0, size * 0.015), hw_dist)
        hammered = noise.voronoi(size, cells=(24, 24), jitter=0.85, seed=seed + 409, need_f2=False, need_edge=False).f1
        metal_grain = noise.fbm(size, period=(32, 32), octaves=3, seed=seed + 443)

        hw_t = np.clip(0.32 + 0.48 * hw_dome + 0.14 * (1.0 - hammered) + 0.06 * metal_grain, 0.0, 1.0)
        hw_col = pbr.color_ramp(hw_t, [
            (0.0, spec.hardware_dark_rgb),
            (0.55, spec.hardware_rgb),
            (1.0, tuple(min(255, int(c * 1.38)) for c in spec.hardware_rgb)),
        ], smooth=True).astype(np.float32)

        # Slightly soften hardware boundary (2px) so metallic transitions feel cast-in
        hw_blend = np.clip(ndimage.gaussian_filter(hw_mask, sigma=1.2), 0.0, 1.0)
        rgb = rgb * (1.0 - hw_blend[..., None]) + hw_col * hw_blend[..., None]
        # Raised forged hardware profile above wood frame
        hw_h = np.clip(0.74 + 0.24 * hw_dome - 0.06 * hammered, 0.0, 1.0)
        height = height * (1.0 - hw_blend) + hw_h * hw_blend
        metallic = np.where(hw_blend > 0.35, np.float32(spec.hardware_metallic), metallic)
        rough = np.where(
            hw_blend > 0.35,
            np.clip(spec.hardware_roughness + 0.12 * hammered + 0.08 * (1.0 - hw_dome), 0.18, 0.48),
            rough,
        ).astype(np.float32)

    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.26, warm_shadow_shift=(species not in ("pale_oak", "warped")), periodic=False)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14, periodic=False)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.020, brush_amp=0.020,
        brush_direction="vertical" if not is_trapdoor else "horizontal",
        height_amp=0.014, seed=seed + 523,
    )
    if species != "pale_oak":
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.08, contrast=1.05)

    mat = pbr.PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=metallic,
        emissive=0.0,
        roughness=rough,
        normal_strength=3.0,
        periodic=False,
    )

    # Always output RGBA for doors/trapdoors (cutout alpha_mode), preserving exact vanilla window alpha & bleeding RGB!
    return atlas.apply_uv_mask(
        mat,
        guide.alpha_u8,
        bleed_rgb=True,
        flatten_outside_normals=True,
        zero_outside_emissive_metallic=True,
    )


# ==============================================================================
# 7. MANGROVE ROOTS (GNARLED CYLINDRICAL CUTOUT WOOD LATTICE)
# ==============================================================================

def make_mangrove_roots(vanilla_path: Path, size: int = 1028, seed: int = 0, is_top: bool = False) -> pbr.PBRMaterial:
    """Gnarled cylindrical wetland mangrove roots following exact vanilla cutout silhouette."""
    spec = WOOD_SPECS["mangrove"]
    vref = atlas.load_vanilla_ref(vanilla_path)

    # Smooth organic contour refinement of the 16x16 root lattice (eliminating blocky stairs while preserving every bridge!)
    a_smooth = np.asarray(
        Image.fromarray(vref.rgba[..., 3], mode="L").resize((size, size), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    a_smooth = ndimage.gaussian_filter(a_smooth, sigma=max(2.0, size * 0.008))
    wobble = (noise.fbm(size, period=(16, 16), octaves=3, seed=seed + 13) - 0.5) * 0.14
    # Lock extreme border rows/cols to vanilla so stacked/adjacent mangrove roots connect seamlessly!
    u, v = _coord_grid(size)
    border_lock = np.maximum(
        1.0 - noise.smoothstep(0.0, 0.025, np.minimum(u, 1.0 - u)),
        1.0 - noise.smoothstep(0.0, 0.025, np.minimum(v, 1.0 - v)),
    )
    a_field = a_smooth + wobble * (1.0 - border_lock)
    mask = a_field >= 0.46
    alpha_u8 = np.where(mask, np.uint8(255), np.uint8(0))

    # Distance from root edge -> 3D cylindrical root cross-section!
    d_in = ndimage.distance_transform_edt(mask).astype(np.float32)
    max_r = max(12.0, float(np.percentile(d_in[mask], 95)) if np.any(mask) else 24.0)
    cyl = np.sqrt(np.clip(d_in / max_r, 0.0, 1.0)).astype(np.float32)

    bark_fibers = noise.anisotropic_grain(
        size, direction="horizontal" if is_top else "vertical",
        freq_along=4, freq_across=36, warp_amp=0.06, octaves=4, seed=seed + 41,
    )
    gnarl = noise.ridged_fbm(size, period=(12, 12), octaves=4, seed=seed + 79)

    height = np.clip(0.15 + 0.62 * cyl + 0.14 * bark_fibers + 0.09 * gnarl, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.24 + 0.48 * cyl + 0.18 * bark_fibers + 0.10 * gnarl, 0.0, 1.0)
    albedo = pbr.color_ramp(tone, spec.bark_stops, smooth=True)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.28, warm_shadow_shift=True, periodic=False)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14, periodic=False)
    albedo, height = pbr.add_micro_detail(
        albedo, height, speckle_amp=0.032, brush_amp=0.026,
        brush_direction="vertical" if not is_top else "horizontal",
        height_amp=0.024, seed=seed + 131,
    )
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.10, contrast=1.06)

    rough = np.clip(0.84 - 0.24 * cyl + 0.08 * (bark_fibers - 0.5), 0.52, 0.92).astype(np.float32)

    mat = pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, normal_strength=3.2, periodic=False,
    )
    return atlas.apply_uv_mask(mat, alpha_u8, bleed_rgb=True, flatten_outside_normals=True)
