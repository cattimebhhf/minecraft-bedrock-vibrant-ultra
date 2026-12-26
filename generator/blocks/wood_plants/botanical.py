"""
botanical.py - Full-cube organic produce & giant mushrooms PLUS vanilla-guided
illustrated-HD botanical sprite synthesis for ALL flowers, crops, saplings,
grasses, ferns, vines, reeds, lily pads, cave vines, glow lichen, hanging moss,
pink petals, spore blossom, and small mushrooms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

from generator.core import atlas, noise, pbr


def _coord_grid(size: int) -> Tuple[np.ndarray, np.ndarray]:
    lin = np.arange(size, dtype=np.float32) / np.float32(size)
    return np.broadcast_to(lin[None, :], (size, size)), np.broadcast_to(lin[:, None], (size, size))


def _rgb_to_hsv_np(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0..255] -> H [0..360], S [0..1], V [0..1] float32."""
    f = rgb.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax, dtype=np.float32)
    nz = delta > 1e-5
    rm = nz & (cmax == r)
    gm = nz & (cmax == g) & (~rm)
    bm = nz & (~rm) & (~gm)
    h[rm] = (60.0 * (((g[rm] - b[rm]) / delta[rm]) % 6.0))
    h[gm] = (60.0 * (((b[gm] - r[gm]) / delta[gm]) + 2.0))
    h[bm] = (60.0 * (((r[bm] - g[bm]) / delta[bm]) + 4.0))

    s = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0).astype(np.float32)
    return h, s, cmax


# ==============================================================================
# 1. PUMPKIN & JACK-O'-LANTERN (SIDE, TOP, CARVED OFF, CARVED LIT EMISSIVE)
# ==============================================================================

def _build_pumpkin_rind(size: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build seamless 8-rib sculpted pumpkin side rind: (rgb_f32, height, rough, sub)."""
    u, v = _coord_grid(size)
    warp = (noise.fbm(size, period=(6, 4), octaves=4, seed=seed + 11) - 0.5) * 0.032
    # 8 plump vertical lobes wrapping seamlessly across X
    rib_phase = (u + warp) * 8.0
    rib_frac = rib_phase - np.floor(rib_phase)
    # Plump rounded arch per rib, crisp shadowed vertical crease
    rib_arch = np.sin(rib_frac * np.pi) ** 0.58
    crease = np.exp(-((np.minimum(rib_frac, 1.0 - rib_frac) / 0.075) ** 2)).astype(np.float32)

    # Organic waxy pumpkin skin dimples & vertical striations
    striations = noise.anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=40, warp_amp=0.02, seed=seed + 37)
    speckle = noise.fbm(size, period=(24, 24), octaves=4, seed=seed + 71)
    mottle = noise.fbm(size, period=(6, 6), octaves=3, seed=seed + 109)

    height = np.clip(0.24 + 0.56 * rib_arch - 0.24 * crease + 0.10 * striations + 0.08 * speckle, 0.0, 1.0).astype(np.float32)
    # Slightly darker near top/bottom poles
    pole_shade = 0.86 + 0.14 * np.sin(v * np.pi) ** 0.45

    tone = np.clip((0.36 + 0.44 * rib_arch + 0.12 * striations + 0.10 * mottle - 0.34 * crease) * pole_shade, 0.0, 1.0)
    rgb = pbr.color_ramp(tone, [
        (0.00, (112, 52, 8)),
        (0.28, (168, 86, 14)),
        (0.62, (214, 124, 24)),
        (0.88, (238, 152, 42)),
        (1.00, (252, 182, 68)),
    ], smooth=True).astype(np.float32)

    rough = np.clip(0.38 + 0.24 * crease + 0.10 * (1.0 - rib_arch) + 0.06 * speckle, 0.32, 0.78).astype(np.float32)
    sub = np.clip(0.26 + 0.16 * rib_arch - 0.12 * crease, 0.12, 0.46).astype(np.float32)
    return rgb, height, rough, sub


def make_pumpkin(variant: str, vanilla_path: Path, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """Synthesize pumpkin_side, pumpkin_top, pumpkin_face_off, and glowing pumpkin_face_on."""
    if variant == "top":
        u, v = _coord_grid(size)
        dx, dy = u - 0.5, v - 0.5
        r = np.sqrt(dx * dx + dy * dy) * 2.0
        r_cheb = np.maximum(np.abs(dx), np.abs(dy)) * 2.0
        ang = np.arctan2(dy, dx)

        warp = (noise.fbm(size, period=(6, 6), octaves=4, seed=seed + 19) - 0.5) * 0.22
        edge_fade = 1.0 - noise.smoothstep(0.82, 0.98, r_cheb)
        # 12 radial pumpkin ribs converging smoothly to central woody stem scar
        rib_val = np.abs(np.sin((ang + warp * 0.5 * edge_fade) * 6.0))
        rib_arch = np.power(rib_val, 0.55).astype(np.float32)
        crease = (1.0 - noise.smoothstep(0.0, 0.24, rib_val)) * edge_fade

        skin = noise.fbm(size, period=(20, 20), octaves=4, seed=seed + 53)
        # Central woody green-brown stem peduncle (squarish star shape)
        stem_r = 0.17 + 0.045 * np.cos(ang * 5.0 + 0.4)
        stem_mask = 1.0 - noise.smoothstep(-0.025, 0.025, r - stem_r)
        stem_ring = np.exp(-((r - stem_r) / 0.03) ** 2).astype(np.float32)

        height = np.clip(0.32 + 0.44 * rib_arch * edge_fade + 0.18 * (1.0 - edge_fade) - 0.20 * crease + 0.08 * skin, 0.0, 1.0)
        # Raised gnarled stem
        stem_h = np.clip(0.76 + 0.20 * skin - 0.12 * (r / max(stem_r.max(), 0.2)), 0.0, 1.0)
        height = np.clip(height * (1.0 - stem_mask) + stem_h * stem_mask - 0.14 * stem_ring, 0.0, 1.0).astype(np.float32)

        tone = np.clip(0.42 + 0.38 * rib_arch * edge_fade + 0.16 * (1.0 - edge_fade) + 0.12 * skin - 0.28 * crease - 0.22 * stem_ring, 0.0, 1.0)
        rgb = pbr.color_ramp(tone, [
            (0.00, (112, 54, 10)),
            (0.32, (172, 92, 16)),
            (0.68, (216, 126, 26)),
            (1.00, (244, 164, 48)),
        ], smooth=True).astype(np.float32)

        stem_rgb = pbr.color_ramp(skin, [
            (0.00, (66, 74, 24)),
            (0.45, (104, 114, 38)),
            (1.00, (138, 142, 54)),
        ], smooth=True).astype(np.float32)
        rgb = rgb * (1.0 - stem_mask[..., None]) + stem_rgb * stem_mask[..., None]

        albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        albedo = pbr.apply_cavity_ao(albedo, height, strength=0.26, warm_shadow_shift=True, periodic=True)
        albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14, periodic=True)
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.10, contrast=1.05)

        rough = np.clip((0.40 + 0.22 * crease) * (1.0 - stem_mask) + 0.80 * stem_mask, 0.34, 0.88).astype(np.float32)
        sub = np.clip((0.28 + 0.14 * rib_arch) * (1.0 - stem_mask) + 0.10 * stem_mask, 0.08, 0.46).astype(np.float32)
        return pbr.PBRMaterial(albedo=albedo, height=height, metallic=0.0, emissive=0.0, roughness=rough, subsurface=sub, normal_strength=2.9, periodic=True)

    rgb, height, rough, sub = _build_pumpkin_rind(size, seed)
    emissive = np.zeros((size, size), dtype=np.float32)

    if variant in ("face_off", "face_on"):
        # Always extract the exact razor-sharp carved eyes, nose & jagged mouth silhouette
        # from pumpkin_face_off.png (where carved holes are pure dark against bright rind!)
        face_off_path = vanilla_path.parent / "pumpkin_face_off.png"
        vref = atlas.load_vanilla_ref(face_off_path if face_off_path.exists() else vanilla_path)
        v_rgb = vref.rgba[..., :3].astype(np.float32)
        v_lum = 0.299 * v_rgb[..., 0] + 0.587 * v_rgb[..., 1] + 0.114 * v_rgb[..., 2]
        carved_16 = v_lum < 78.0

        # Smoothly upscale carved mask with crisp beveled edges (eliminates jagged stairs while matching exact vanilla face!)
        c_up = np.asarray(
            Image.fromarray((carved_16.astype(np.uint8) * 255), mode="L").resize((size, size), Image.Resampling.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        c_smooth = ndimage.gaussian_filter(c_up, sigma=max(2.0, size * 0.0045))
        carved_mask = c_smooth >= 0.48
        # Compute bevel distance into carved opening -> exposed cut pumpkin wall + deep interior!
        d_carve = ndimage.distance_transform_edt(carved_mask).astype(np.float32)
        bevel_px = max(8.0, size * 0.015)
        cut_wall = carved_mask.astype(np.float32) * (1.0 - noise.smoothstep(0.0, bevel_px, d_carve))
        deep_hole = carved_mask.astype(np.float32) * noise.smoothstep(bevel_px * 0.45, bevel_px * 1.35, d_carve)
        outer_rim = (1.0 - carved_mask.astype(np.float32)) * np.exp(-((ndimage.distance_transform_edt(~carved_mask) / (bevel_px * 0.85)) ** 2))

        flesh_n = noise.fbm(size, period=(24, 24), octaves=3, seed=seed + 251)

        if variant == "face_off":
            # Exposed cut orange pumpkin flesh wall + deep shadowed hollow interior
            flesh_rgb = np.array([152, 86, 18], dtype=np.float32)[None, None, :] * (0.85 + 0.30 * flesh_n[..., None])
            hole_rgb = np.array([34, 16, 5], dtype=np.float32)[None, None, :] * (0.8 + 0.4 * flesh_n[..., None])
            rgb = rgb * (1.0 - cut_wall[..., None]) + flesh_rgb * cut_wall[..., None]
            rgb = rgb * (1.0 - deep_hole[..., None]) + hole_rgb * deep_hole[..., None]
            height = np.clip(height * (1.0 - carved_mask * 0.85) + 0.12 * cut_wall, 0.0, 1.0).astype(np.float32)
            rough = np.clip(rough * (1.0 - carved_mask) + 0.82 * cut_wall + 0.95 * deep_hole, 0.32, 0.96).astype(np.float32)
            sub = np.clip(sub * (1.0 - deep_hole) + 0.15 * cut_wall, 0.05, 0.46).astype(np.float32)
        else:
            # Blazing glowing Jack-o'-Lantern! Warm incandescent yellow-white core + fiery amber beveled walls!
            flame = noise.fbm(size, period=(10, 10), octaves=4, seed=seed + 317)
            core_t = np.clip(deep_hole * (0.65 + 0.35 * flame), 0.0, 1.0)
            glow_rgb = pbr.color_ramp(core_t, [
                (0.00, (238, 124, 18)),
                (0.42, (255, 186, 42)),
                (0.78, (255, 232, 112)),
                (1.00, (255, 252, 198)),
            ], smooth=True).astype(np.float32)
            wall_rgb = np.array([248, 162, 36], dtype=np.float32)[None, None, :] * (0.9 + 0.2 * flesh_n[..., None])

            rgb = rgb * (1.0 - cut_wall[..., None]) + wall_rgb * cut_wall[..., None]
            rgb = rgb * (1.0 - deep_hole[..., None]) + glow_rgb * deep_hole[..., None]
            # Warm bounce light spilling subtly onto the rind rim right around the glowing face!
            rgb = np.clip(rgb + np.array([58, 32, 6], dtype=np.float32)[None, None, :] * outer_rim[..., None], 0, 255)

            height = np.clip(height * (1.0 - carved_mask * 0.80) + 0.16 * cut_wall, 0.0, 1.0).astype(np.float32)
            emissive = np.clip(deep_hole * (0.86 + 0.14 * flame) + cut_wall * 0.58 + outer_rim * 0.14, 0.0, 1.0).astype(np.float32)
            rough = np.clip(rough * (1.0 - carved_mask) + 0.58 * cut_wall + 0.35 * deep_hole, 0.30, 0.85).astype(np.float32)
            sub = np.clip(sub + 0.25 * outer_rim + 0.20 * cut_wall, 0.12, 0.65).astype(np.float32)

    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    is_per = variant == "side"
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.22 if variant != "face_on" else 0.14, warm_shadow_shift=True, periodic=is_per)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.12, periodic=is_per)
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.12, contrast=1.05)

    return pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=emissive,
        roughness=rough, subsurface=sub, normal_strength=2.8, periodic=is_per,
    )


# ==============================================================================
# 2. MELON (TOP & SIDE)
# ==============================================================================

def make_melon(is_top: bool, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """Glossy emerald & lime wavy striped watermelon rind."""
    u, v = _coord_grid(size)
    warp = noise.domain_warp_fbm(size, period=(6, 6), octaves=4, warp_period=(4, 4), warp_amp=0.07, seed=seed + 13)
    mottle = noise.fbm(size, period=(24, 24), octaves=4, seed=seed + 53)

    if is_top:
        dx, dy = u - 0.5, v - 0.5
        r = np.sqrt(dx * dx + dy * dy) * 2.0
        r_cheb = np.maximum(np.abs(dx), np.abs(dy)) * 2.0
        ang = np.arctan2(dy, dx)
        edge_fade = 1.0 - noise.smoothstep(0.82, 0.98, r_cheb)
        stripe_s = np.sin((ang + (warp - 0.5) * 0.45 * edge_fade) * 8.0)
        stripe = noise.smoothstep(-0.15, 0.45, stripe_s) * edge_fade + 0.5 * (1.0 - edge_fade)
        stem = 1.0 - noise.smoothstep(0.06, 0.11, r)
    else:
        stripe_s = np.sin((u * 6.0 + (warp - 0.5) * 0.55) * np.pi * 2.0)
        stripe = noise.smoothstep(-0.18, 0.42, stripe_s)
        stem = np.zeros((size, size), dtype=np.float32)

    # Dark emerald mottled veins vs vibrant lime-chartreuse bands
    tone = np.clip(0.18 + 0.62 * stripe + 0.20 * (mottle - 0.5) + 0.10 * warp, 0.0, 1.0)
    rgb = pbr.color_ramp(tone, [
        (0.00, (36, 76, 14)),
        (0.32, (64, 114, 22)),
        (0.68, (132, 168, 36)),
        (1.00, (176, 206, 62)),
    ], smooth=True).astype(np.float32)

    height = np.clip(0.45 + 0.24 * stripe + 0.18 * mottle + 0.10 * warp, 0.0, 1.0).astype(np.float32)
    if is_top:
        stem_rgb = np.array([96, 82, 34], dtype=np.float32)[None, None, :]
        rgb = rgb * (1.0 - stem[..., None]) + stem_rgb * stem[..., None]
        height = np.clip(height * (1.0 - stem) + 0.85 * stem, 0.0, 1.0).astype(np.float32)

    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.18, warm_shadow_shift=True, periodic=True)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.12, periodic=True)
    albedo, height = pbr.add_micro_detail(albedo, height, speckle_amp=0.024, brush_amp=0.015, height_amp=0.015, seed=seed + 191)
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.12, contrast=1.05)

    rough = np.clip(0.34 + 0.14 * (1.0 - stripe) + 0.08 * mottle + 0.42 * stem, 0.28, 0.84).astype(np.float32)
    sub = np.clip(0.28 + 0.12 * stripe - 0.20 * stem, 0.08, 0.44).astype(np.float32)
    return pbr.PBRMaterial(albedo=albedo, height=height, metallic=0.0, emissive=0.0, roughness=rough, subsurface=sub, normal_strength=2.2, periodic=True)


# ==============================================================================
# 3. HAY BALE (SIDE WITH RED TWINE BANDS & TOP CUT STRAW BUNDLE)
# ==============================================================================

def make_hay_block(is_top: bool, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """Bundled golden wheat straw bale with woven crimson binding twine on sides."""
    u, v = _coord_grid(size)
    if is_top:
        # Packed cross-section ends of golden wheat stalks (dense Voronoi rings + crisscross stems)
        vor = noise.voronoi(size, cells=(24, 24), jitter=0.92, seed=seed + 17, warp_amp=0.025, warp_period=(8, 8), need_f2=False)
        straw_h = noise.anisotropic_grain(size, direction="horizontal", freq_along=6, freq_across=52, warp_amp=0.04, seed=seed + 41)
        straw_v = noise.anisotropic_grain(size, direction="vertical", freq_along=6, freq_across=52, warp_amp=0.04, seed=seed + 79)
        ring = np.sin(np.clip(vor.f1 * 2.2, 0.0, 1.0) * np.pi)
        gap = 1.0 - noise.smoothstep(0.02, 0.18, vor.edge)
        height = noise.normalize01(0.45 * ring + 0.25 * straw_h + 0.20 * straw_v - 0.25 * gap + 0.10 * vor.cell_id)
        tone = np.clip(0.22 + 0.48 * height + 0.18 * vor.cell_id + 0.12 * straw_h - 0.24 * gap, 0.0, 1.0)
        albedo = pbr.color_ramp(tone, [
            (0.00, (98, 72, 10)),
            (0.32, (148, 118, 16)),
            (0.68, (194, 162, 28)),
            (1.00, (232, 202, 58)),
        ], smooth=True)
        albedo = pbr.apply_cavity_ao(albedo, height, strength=0.32, warm_shadow_shift=True, periodic=True)
        albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14, periodic=True)
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.12, contrast=1.06)
        rough = np.clip(0.84 - 0.18 * height, 0.62, 0.92).astype(np.float32)
        sub = np.clip(0.22 + 0.18 * height, 0.14, 0.44).astype(np.float32)
        return pbr.PBRMaterial(albedo=albedo, height=height, metallic=0.0, emissive=0.0, roughness=rough, subsurface=sub, normal_strength=1.75, periodic=True)

    # Hay bale side: dense vertical golden straw stalks + 2 crisp crimson woven twine bands at y=3.5/16 and y=12.5/16
    straw1 = noise.anisotropic_grain(size, direction="vertical", freq_along=5, freq_across=68, warp_amp=0.032, octaves=5, seed=seed + 23)
    straw2 = noise.anisotropic_grain(size, direction="vertical", freq_along=9, freq_across=96, warp_amp=0.018, octaves=3, seed=seed + 59)
    vor_stalk = noise.voronoi(size, cells=(32, 6), jitter=0.85, seed=seed + 83, warp_amp=0.015, warp_period=(6, 4), need_f2=False)
    stalk_seam = 1.0 - noise.smoothstep(0.02, 0.16, vor_stalk.edge)
    macro = noise.fbm(size, period=(6, 6), octaves=3, seed=seed + 113)

    straw_h = noise.normalize01(0.45 * straw1 + 0.25 * straw2 + 0.30 * (1.0 - stalk_seam * 0.7) + 0.10 * vor_stalk.cell_id)
    straw_tone = np.clip(0.22 + 0.46 * straw_h + 0.18 * vor_stalk.cell_id + 0.14 * macro - 0.22 * stalk_seam, 0.0, 1.0)
    rgb = pbr.color_ramp(straw_tone, [
        (0.00, (98, 72, 10)),
        (0.32, (152, 120, 18)),
        (0.68, (198, 166, 30)),
        (1.00, (236, 206, 64)),
    ], smooth=True).astype(np.float32)

    # Two horizontal crimson twine bands (exact vanilla rows y ~ 3.5/16 and 12.5/16)
    d_band = np.minimum(np.abs(v - np.float32(3.5 / 16.0)), np.abs(v - np.float32(12.5 / 16.0)))
    band_w = np.float32(0.034)
    band_mask = 1.0 - noise.smoothstep(band_w * 0.72, band_w * 1.15, d_band)
    band_arch = np.sqrt(np.clip(1.0 - (d_band / (band_w * 1.15)) ** 2, 0.0, 1.0)).astype(np.float32)
    # Twisted braided rope diagonal texture along twine band
    twist = 0.5 + 0.5 * np.sin((u * 42.0 + v * 18.0) * np.pi * 2.0)
    band_h = np.clip(0.72 + 0.22 * band_arch + 0.08 * twist, 0.0, 1.0)
    band_rgb = pbr.color_ramp(np.clip(0.28 + 0.48 * band_arch + 0.24 * twist, 0.0, 1.0), [
        (0.00, (98, 22, 18)),
        (0.45, (158, 36, 28)),
        (0.85, (198, 56, 42)),
        (1.00, (224, 82, 62)),
    ], smooth=True).astype(np.float32)

    # Slight indentation shadow directly above/below tight twine band
    pinch = np.exp(-((d_band - band_w * 1.35) / 0.015) ** 2).astype(np.float32)
    rgb *= (1.0 - 0.22 * pinch)[..., None]
    rgb = rgb * (1.0 - band_mask[..., None]) + band_rgb * band_mask[..., None]
    height = np.clip(straw_h * (1.0 - band_mask) + band_h * band_mask - 0.14 * pinch, 0.0, 1.0).astype(np.float32)

    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=True, periodic=True)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14, periodic=True)
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.14, contrast=1.06)

    rough = np.clip(0.82 - 0.16 * straw_h + 0.12 * band_mask, 0.62, 0.94).astype(np.float32)
    sub = np.clip((0.24 + 0.16 * straw_h) * (1.0 - band_mask) + 0.10 * band_mask, 0.08, 0.44).astype(np.float32)
    return pbr.PBRMaterial(albedo=albedo, height=height, metallic=0.0, emissive=0.0, roughness=rough, subsurface=sub, normal_strength=3.0, periodic=True)


# ==============================================================================
# 4. CACTUS (SIDE, TOP, BOTTOM)
# ==============================================================================

def make_cactus(variant: str, vanilla_path: Path, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """Deeply pleated waxy desert cactus with sharp pale spines matching vanilla cutouts."""
    u, v = _coord_grid(size)
    skin_n = noise.fbm(size, period=(24, 24), octaves=4, seed=seed + 19)

    if variant == "bottom":
        # Opaque full-tile cactus base (radial pale succulent flesh centered in 14x14 region + seamless outer rind!)
        dx, dy = u - 0.5, v - 0.5
        r = np.sqrt(dx * dx + dy * dy) * 2.0
        r_cheb = np.maximum(np.abs(dx), np.abs(dy)) * 2.0
        ang = np.arctan2(dy, dx)
        edge_fade = 1.0 - noise.smoothstep(0.80, 0.96, r_cheb)
        ribs = 0.5 + 0.5 * np.cos(ang * 8.0)
        rings = 0.5 + 0.5 * np.sin(r * 16.0 + skin_n * 3.0)
        rind_m = noise.smoothstep(0.72, 0.88, r_cheb)

        height = np.clip(0.46 + 0.24 * ribs * edge_fade + 0.14 * rings * edge_fade + 0.14 * skin_n, 0.0, 1.0).astype(np.float32)
        pulp_rgb = pbr.color_ramp(np.clip(0.32 + 0.38 * rings + 0.20 * skin_n + 0.12 * ribs, 0.0, 1.0), [
            (0.00, (98, 126, 52)),
            (0.45, (148, 174, 88)),
            (0.85, (186, 206, 118)),
            (1.00, (212, 224, 144)),
        ], smooth=True).astype(np.float32)
        rind_rgb = pbr.color_ramp(skin_n, [(0.0, (54, 88, 28)), (0.5, (84, 124, 42)), (1.0, (112, 152, 58))], smooth=True).astype(np.float32)
        rgb = pulp_rgb * (1.0 - rind_m[..., None]) + rind_rgb * rind_m[..., None]
        albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        albedo = pbr.apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=True, periodic=True)
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.08, contrast=1.04)
        rough = np.clip(0.62 - 0.12 * height, 0.44, 0.78).astype(np.float32)
        sub = np.clip(0.40 - 0.12 * rind_m, 0.20, 0.52).astype(np.float32)
        return pbr.PBRMaterial(albedo=albedo, height=height, metallic=0.0, emissive=0.0, roughness=rough, subsurface=sub, normal_strength=2.3, periodic=True)

    # cactus_side & cactus_top: preserve EXACT vanilla cutout silhouette (14x14 body + protruding 1px spines!)
    vref = atlas.load_vanilla_ref(vanilla_path)
    guide = atlas.upscale_vanilla_guide(vref, target_size=size, alpha_mode="binary")
    mask = guide.island_mask

    if variant == "top":
        dx, dy = u - 0.5, v - 0.5
        r = np.sqrt(dx * dx + dy * dy) * 2.0
        ang = np.arctan2(dy, dx)
        # 8 pleated succulent ridges radiating from central spine crown
        pleat = (0.5 + 0.5 * np.cos(ang * 8.0)) ** 0.7
        crown = np.exp(-((r / 0.14) ** 2)).astype(np.float32)
        # Areole spine tufts spaced along ridges
        areole = (np.maximum(0.0, np.cos(ang * 8.0)) ** 8.0) * (np.maximum(0.0, np.sin(r * np.pi * 3.5)) ** 10.0)
        height = np.clip(0.30 + 0.46 * pleat + 0.16 * crown + 0.18 * areole + 0.08 * skin_n, 0.0, 1.0).astype(np.float32)
        tone = np.clip(0.24 + 0.48 * pleat + 0.14 * skin_n - 0.12 * (1.0 - r), 0.0, 1.0)
        spine_m = np.clip(areole * 1.4 + crown * 0.75, 0.0, 1.0)
    else:
        # cactus_side: 4 deep vertical fluted ribs across 14/16 width + ivory spine clusters + sharp protruding border spines!
        in_body = (u >= 1.0 / 16.0) & (u <= 15.0 / 16.0)
        u_body = np.clip((u - 1.0 / 16.0) / (14.0 / 16.0), 0.0, 1.0)
        rib = (0.5 + 0.5 * np.sin(u_body * 4.0 * np.pi * 2.0 - np.pi * 0.5)) ** 0.65
        crevice = 1.0 - noise.smoothstep(0.0, 0.25, rib)
        # Periodic areole spine clusters along rib crests (4 vertical intervals)
        crest = np.maximum(0.0, rib - 0.78) / 0.22
        v_tuft = np.maximum(0.0, np.sin(v * 4.0 * np.pi * 2.0)) ** 12.0
        areole = crest * v_tuft
        protruding_spine = mask & (~in_body)
        spine_m = np.clip(np.maximum(areole * 1.3, protruding_spine.astype(np.float32)), 0.0, 1.0)

        height = np.clip(0.26 + 0.50 * rib - 0.18 * crevice + 0.18 * spine_m + 0.08 * skin_n, 0.0, 1.0).astype(np.float32)
        tone = np.clip(0.22 + 0.54 * rib + 0.14 * skin_n - 0.22 * crevice, 0.0, 1.0)

    rgb = pbr.color_ramp(tone, [
        (0.00, (34, 68, 18)),
        (0.32, (62, 102, 30)),
        (0.68, (94, 140, 46)),
        (1.00, (132, 174, 72)),
    ], smooth=True).astype(np.float32)

    spine_rgb = np.array([218, 214, 168], dtype=np.float32)[None, None, :]
    rgb = rgb * (1.0 - spine_m[..., None] * 0.85) + spine_rgb * (spine_m[..., None] * 0.85)
    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.24, warm_shadow_shift=True, periodic=False)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14, periodic=False)
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.10, contrast=1.06)

    rough = np.clip(0.40 + 0.18 * (1.0 - height) + 0.26 * spine_m, 0.32, 0.82).astype(np.float32)
    sub = np.clip(0.42 * (1.0 - spine_m * 0.7) + 0.12 * height, 0.14, 0.58).astype(np.float32)

    mat = pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, subsurface=sub, normal_strength=2.8, periodic=False,
    )
    return atlas.apply_uv_mask(mat, guide.alpha_u8, bleed_rgb=True, flatten_outside_normals=True)


# ==============================================================================
# 5. GIANT MUSHROOM BLOCKS (RED CAP, BROWN CAP, STEM, POROUS INSIDE)
# ==============================================================================

def make_mushroom_block(variant: str, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """Procedural giant mushroom blocks with lush organic fungal skin & subsurface scattering."""
    if variant == "skin_red":
        # Glossy scarlet Amanita cap studded with plump raised creamy-ivory spots!
        mottle = noise.fbm(size, period=(8, 8), octaves=4, seed=seed + 11)
        pores = noise.fbm(size, period=(36, 36), octaves=3, seed=seed + 37)
        vor = noise.voronoi(size, cells=(5, 5), jitter=0.78, seed=seed + 71, warp_amp=0.035, warp_period=(5, 5), need_f2=False, need_edge=False)
        # Organic varied spot radii per cell (some cells have large spots, some medium)
        spot_rad = 0.20 + 0.16 * vor.cell_id
        spot_mask = 1.0 - noise.smoothstep(0.72, 1.12, vor.f1 / np.maximum(spot_rad, np.float32(0.05)))
        spot_dome = np.clip(1.0 - (vor.f1 / np.maximum(spot_rad, 0.05)) ** 2, 0.0, 1.0) * spot_mask
        spot_rim = np.exp(-(((vor.f1 - spot_rad * 1.05) / 0.04) ** 2)).astype(np.float32)

        height = np.clip(0.42 + 0.14 * mottle + 0.06 * pores + 0.36 * spot_dome - 0.10 * spot_rim, 0.0, 1.0).astype(np.float32)
        cap_rgb = pbr.color_ramp(np.clip(0.35 + 0.45 * mottle + 0.20 * pores - 0.22 * spot_rim, 0.0, 1.0), [
            (0.00, (124, 18, 22)),
            (0.35, (176, 30, 32)),
            (0.75, (216, 48, 44)),
            (1.00, (240, 76, 62)),
        ], smooth=True).astype(np.float32)
        wart_rgb = pbr.color_ramp(np.clip(0.30 + 0.50 * spot_dome + 0.20 * pores, 0.0, 1.0), [
            (0.00, (186, 174, 154)),
            (0.50, (226, 218, 202)),
            (1.00, (250, 246, 236)),
        ], smooth=True).astype(np.float32)
        rgb = cap_rgb * (1.0 - spot_mask[..., None]) + wart_rgb * spot_mask[..., None]
        albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        albedo = pbr.apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=True, periodic=True)
        albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14, periodic=True)
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.12, contrast=1.05)
        rough = np.clip(0.38 + 0.14 * (1.0 - mottle) + 0.34 * spot_mask, 0.32, 0.82).astype(np.float32)
        sub = np.clip(0.48 - 0.10 * spot_mask + 0.12 * mottle, 0.28, 0.64).astype(np.float32)
        return pbr.PBRMaterial(albedo=albedo, height=height, metallic=0.0, emissive=0.0, roughness=rough, subsurface=sub, normal_strength=2.6, periodic=True)

    if variant == "skin_brown":
        # Warm velvety chestnut-brown mushroom cap with organic mottled dimples
        mottle = noise.domain_warp_fbm(size, period=(6, 6), octaves=5, warp_period=(4, 4), warp_amp=0.06, seed=seed + 17)
        dimples = noise.voronoi(size, cells=(10, 10), jitter=0.85, seed=seed + 53, need_f2=False, need_edge=False).f1
        velvet = noise.fbm(size, period=(40, 40), octaves=3, seed=seed + 89)
        height = noise.normalize01(0.52 * mottle + 0.28 * dimples + 0.20 * velvet)
        tone = np.clip(0.25 + 0.50 * mottle + 0.15 * dimples + 0.12 * velvet, 0.0, 1.0)
        albedo = pbr.color_ramp(tone, [
            (0.00, (92, 64, 42)),
            (0.35, (132, 96, 66)),
            (0.72, (164, 124, 88)),
            (1.00, (192, 152, 114)),
        ], smooth=True)
        albedo = pbr.apply_cavity_ao(albedo, height, strength=0.24, warm_shadow_shift=True, periodic=True)
        albedo = pbr.apply_edge_highlight(albedo, height, strength=0.10, periodic=True)
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.08, contrast=1.05)
        rough = np.clip(0.62 + 0.16 * (1.0 - height), 0.50, 0.84).astype(np.float32)
        sub = np.clip(0.42 + 0.14 * mottle, 0.28, 0.58).astype(np.float32)
        return pbr.PBRMaterial(albedo=albedo, height=height, metallic=0.0, emissive=0.0, roughness=rough, subsurface=sub, normal_strength=2.2, periodic=True)

    if variant == "skin_stem":
        # Silky vertical fibrous pale-ivory mushroom stalk
        fibers = noise.anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=38, warp_amp=0.035, octaves=5, seed=seed + 29)
        macro = noise.fbm(size, period=(6, 4), octaves=3, seed=seed + 67)
        height = noise.normalize01(0.68 * fibers + 0.32 * macro)
        tone = np.clip(0.30 + 0.48 * fibers + 0.22 * macro, 0.0, 1.0)
        albedo = pbr.color_ramp(tone, [
            (0.00, (158, 148, 134)),
            (0.38, (192, 184, 170)),
            (0.76, (218, 212, 200)),
            (1.00, (238, 234, 224)),
        ], smooth=True)
        albedo = pbr.apply_cavity_ao(albedo, height, strength=0.18, warm_shadow_shift=False, periodic=True)
        albedo = pbr.apply_edge_highlight(albedo, height, strength=0.10, periodic=True)
        rough = np.clip(0.66 - 0.14 * fibers, 0.48, 0.78).astype(np.float32)
        sub = np.clip(0.48 + 0.12 * fibers, 0.34, 0.64).astype(np.float32)
        return pbr.PBRMaterial(albedo=albedo, height=height, metallic=0.0, emissive=0.0, roughness=rough, subsurface=sub, normal_strength=2.1, periodic=True)

    # mushroom_block_inside: spongy porous creamy-tan fungal interior pores
    vor1 = noise.voronoi(size, cells=(16, 16), jitter=0.90, seed=seed + 31, warp_amp=0.025, warp_period=(6, 6), need_f2=False)
    vor2 = noise.voronoi(size, cells=(30, 30), jitter=0.88, seed=seed + 79, need_f2=False, need_edge=False)
    pore_wall = noise.smoothstep(0.18, 0.56, vor1.f1)
    micro_pore = noise.smoothstep(0.20, 0.58, vor2.f1)
    spongy = noise.fbm(size, period=(10, 10), octaves=4, seed=seed + 113)
    height = noise.normalize01(0.52 * pore_wall + 0.28 * micro_pore + 0.20 * spongy)
    tone = np.clip(0.24 + 0.50 * height + 0.16 * spongy + 0.10 * vor1.cell_id, 0.0, 1.0)
    albedo = pbr.color_ramp(tone, [
        (0.00, (132, 102, 62)),
        (0.35, (176, 144, 96)),
        (0.72, (212, 182, 128)),
        (1.00, (236, 212, 160)),
    ], smooth=True)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=True, periodic=True)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.12, periodic=True)
    rough = np.clip(0.84 - 0.18 * height, 0.60, 0.92).astype(np.float32)
    sub = np.clip(0.46 + 0.16 * height, 0.30, 0.66).astype(np.float32)
    return pbr.PBRMaterial(albedo=albedo, height=height, metallic=0.0, emissive=0.0, roughness=rough, subsurface=sub, normal_strength=2.9, periodic=True)


# ==============================================================================
# 6. VANILLA-GUIDED ILLUSTRATED-HD BOTANICAL SPRITE ENGINE
#    (ALL FLOWERS, CROPS, SAPLINGS, GRASS, FERNS, VINES, REEDS, LILY PAD, ETC.)
# ==============================================================================

def _classify_botanical_archetype(asset_id: str, category: str) -> str:
    """Assign each cutout botanical sprite to its specialized anatomical texture profile."""
    if asset_id.startswith("cocoa_stage"):
        return "cocoa_uv"
    if "waterlily" in asset_id:
        return "lily_pad"
    if asset_id == "reeds":
        return "reeds"
    if "wheat_stage" in asset_id:
        return "wheat"
    if "nether_wart" in asset_id:
        return "nether_wart"
    if "sweet_berry_bush" in asset_id:
        return "berry_bush"
    if "cave_vines" in asset_id:
        return "cave_vine"
    if asset_id == "glow_lichen":
        return "glow_lichen"
    if asset_id in ("deadbush", "hanging_roots", "pale_hanging_moss_middle", "pale_hanging_moss_tip"):
        return "twigs_moss"
    if any(k in asset_id for k in ("grass", "fern")):
        return "grass_blade"
    if "vine" in asset_id:
        return "vine"
    if "bamboo" in asset_id:
        return "bamboo_leaf"
    if "sapling" in asset_id or "propagule" in asset_id:
        return "sapling"
    if "mushroom_" in asset_id:
        return "small_mushroom"
    if category == "flowers" or asset_id in ("spore_blossom", "pink_petals"):
        return "flower"
    if category == "crops":
        return "crop_leaf"
    return "flower"


def _needs_vertical_edge_lock(asset_id: str) -> bool:
    """True for stacked / double-tall plants whose top or bottom border must align seamlessly."""
    return any(k in asset_id for k in (
        "double_plant_", "cave_vines_", "pale_hanging_moss_", "reeds", "vine", "hanging_roots",
    ))


def make_botanical_sprite(
    asset_id: str,
    category: str,
    vanilla_path: Path,
    size: int = 1028,
    seed: int = 0,
    grayscale_biome: bool = False,
    is_emissive: bool = False,
) -> pbr.PBRMaterial:
    """
    Upgrade any 16x16 vanilla cutout botanical sprite into a razor-sharp,
    illustrated-HD 1028x1028 botanical PBR texture + DirectX normal + MERS
    subsurface scattering + selective bioluminescence!

    Preserves 100% alignment with Bedrock's cross/crop/UV models while
    eliminating blocky 64px stair-stepping and synthesizing real leaf veins,
    curved silky petals, fibrous stems, and 3D rounded curvature.
    """
    archetype = _classify_botanical_archetype(asset_id, category)
    vref = atlas.load_vanilla_ref(vanilla_path)
    u, v = _coord_grid(size)

    # 1. Silhouette refinement (strict UV boxes for 3D cocoa pod; smooth organic botanical curves for cross/plane sprites!)
    if archetype == "cocoa_uv":
        guide = atlas.upscale_vanilla_guide(vref, target_size=size, alpha_mode="binary", guide_blur_sigma=max(1.5, size * 0.005))
        mask = guide.island_mask
        alpha_u8 = guide.alpha_u8
    else:
        guide = atlas.upscale_vanilla_guide(vref, target_size=size, alpha_mode="cutout", guide_blur_sigma=max(1.5, size * 0.004))
        a_bic = np.asarray(
            Image.fromarray(vref.rgba[..., 3], mode="L").resize((size, size), Image.Resampling.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        # Crisp organic silhouette (tight enough to preserve sharp blades/petals without melted rounded drips!)
        sigma_s = max(1.8, size * (0.0055 if archetype in ("flower", "lily_pad", "small_mushroom") else 0.0045))
        a_smooth = ndimage.gaussian_filter(a_bic, sigma=sigma_s)

        # Botanical margin detail (fine leaf teeth / grass tips / petal curves)
        edge_freq = (28, 28) if archetype in ("flower", "sapling", "vine") else (36, 16)
        edge_wob = (noise.fbm(size, period=edge_freq, octaves=3, seed=seed + 17) - 0.5) * (0.09 if archetype != "reeds" else 0.04)

        # Lock vertical seam edges on stacked / double-tall plants so top & bottom halves align with ZERO gap!
        lock = np.zeros((size, size), dtype=np.float32)
        if _needs_vertical_edge_lock(asset_id):
            lock = np.maximum(1.0 - noise.smoothstep(0.0, 0.035, v), 1.0 - noise.smoothstep(0.0, 0.035, 1.0 - v))
        # Also lock exact bottom ground line (v > 0.96) so plants stay planted on dirt/farmland!
        lock = np.maximum(lock, 1.0 - noise.smoothstep(0.0, 0.03, 1.0 - v))

        a_ref = a_smooth + edge_wob * (1.0 - lock)
        # Adaptive threshold calibrated so refined silhouette preserves vanilla visual mass cleanly
        mask = a_ref >= 0.45
        if not np.any(mask):
            mask = guide.island_mask
        alpha_u8 = np.where(mask, np.uint8(255), np.uint8(0))

    # 2. 3D anatomical curvature from Euclidean interior distance transform
    d_in = ndimage.distance_transform_edt(mask).astype(np.float32)
    ref_radius = max(10.0, float(np.percentile(d_in[mask], 90)) if np.any(mask) else 20.0)
    d_norm = np.clip(d_in / ref_radius, 0.0, 1.0)
    # Smooth convex 3D dome across every stem, petal, berry, and leaf blade!
    dome = np.sqrt(np.clip(1.0 - (1.0 - d_norm) ** 2, 0.0, 1.0)).astype(np.float32)

    # 3. Color guide & automatic semantic zone decomposition (stem vs foliage vs petal/fruit vs glowing core)
    # Tight crisp color smoothing so petals, sepals, stems, and berries stay vivid & distinct!
    smooth_rgb = ndimage.gaussian_filter(guide.guide_rgb.astype(np.float32), sigma=(max(1.5, size * 0.0045), max(1.5, size * 0.0045), 0.0))
    base_rgb = 0.72 * smooth_rgb + 0.28 * guide.nearest_rgb.astype(np.float32)
    hue, sat, val = _rgb_to_hsv_np(base_rgb)

    # Semantic botanical masks (continuous float32 weights in [0, 1])
    is_green = noise.smoothstep(52.0, 74.0, hue) * (1.0 - noise.smoothstep(155.0, 178.0, hue)) * noise.smoothstep(0.14, 0.30, sat)
    is_brown = noise.smoothstep(10.0, 22.0, hue) * (1.0 - noise.smoothstep(48.0, 62.0, hue)) * (1.0 - noise.smoothstep(0.45, 0.68, val))
    is_petal = np.clip((1.0 - is_green) * (1.0 - is_brown) * noise.smoothstep(0.28, 0.48, val), 0.0, 1.0)
    if archetype in ("grass_blade", "reeds", "vine", "lily_pad", "bamboo_leaf"):
        is_green = np.ones((size, size), dtype=np.float32)
        is_petal = np.zeros((size, size), dtype=np.float32)
    elif archetype == "twigs_moss":
        is_brown = np.ones((size, size), dtype=np.float32)
        is_petal = np.zeros((size, size), dtype=np.float32)

    # 4. Synthesize archetype-specific high-resolution botanical venation & texture!
    vein_v = noise.anisotropic_grain(size, direction="vertical", freq_along=5, freq_across=72, warp_amp=0.022, octaves=5, seed=seed + 31)
    vein_h = noise.anisotropic_grain(size, direction="horizontal", freq_along=5, freq_across=56, warp_amp=0.026, octaves=4, seed=seed + 67)
    org_fbm = noise.domain_warp_fbm(size, period=(16, 16), octaves=4, warp_period=(6, 6), warp_amp=0.05, seed=seed + 101)
    fine_cells = noise.voronoi(size, cells=(28, 28), jitter=0.88, seed=seed + 149, need_f2=False, need_edge=False).f1
    leaf_vein_ridge = noise.ridged_fbm(size, period=(22, 22), octaves=4, seed=seed + 179)

    if archetype == "lily_pad":
        # Radiating lily pad veins from center notch + smooth waxy surface
        dx, dy = u - 0.5, v - 0.5
        ang = np.arctan2(dy, dx)
        rad = np.sqrt(dx * dx + dy * dy)
        center_fade = noise.smoothstep(0.05, 0.14, rad)
        rad_veins = (np.maximum(0.0, np.sin(ang * 14.0 + org_fbm * 1.4)) ** 5.0) * center_fade * (1.0 - noise.smoothstep(0.35, 0.52, rad))
        detail = np.clip(0.46 + 0.30 * rad_veins + 0.16 * org_fbm + 0.10 * dome, 0.0, 1.0)
        rough_base = np.clip(0.32 + 0.18 * (1.0 - dome) + 0.12 * rad_veins, 0.24, 0.58)
        sub_base = np.clip(0.66 - 0.24 * rad_veins, 0.30, 0.76)
    elif archetype == "reeds":
        # Crisp segmented bamboo-like sugar cane stalks with horizontal nodes & parallel vertical fibers!
        node_y = np.abs(np.sin(v * np.pi * 4.0))
        node_ring = 1.0 - noise.smoothstep(0.0, 0.06, node_y)
        detail = np.clip(0.38 + 0.42 * vein_v + 0.24 * node_ring, 0.0, 1.0)
        rough_base = np.clip(0.42 + 0.16 * (1.0 - dome) + 0.14 * node_ring, 0.32, 0.68)
        sub_base = np.clip(0.62 - 0.18 * node_ring, 0.30, 0.72)
    elif archetype in ("grass_blade", "bamboo_leaf"):
        # Fine parallel botanical blade striations + bright central blade keel
        keel = np.exp(-(((1.0 - d_norm) / 0.24) ** 2)).astype(np.float32)
        detail = np.clip(0.30 + 0.44 * vein_v + 0.22 * keel + 0.08 * leaf_vein_ridge, 0.0, 1.0)
        rough_base = np.clip(0.46 + 0.16 * (1.0 - dome), 0.36, 0.70)
        sub_base = np.clip(0.70 - 0.16 * keel, 0.40, 0.78)
    elif archetype == "wheat":
        # Crisp golden chaff kernels on warm yellow ears + parallel vertical stalks on green stems!
        is_gold = noise.smoothstep(24.0, 42.0, hue) * (1.0 - noise.smoothstep(58.0, 74.0, hue)) * noise.smoothstep(0.35, 0.60, val)
        chaff = np.clip(1.0 - fine_cells * 1.25, 0.0, 1.0)
        detail = np.clip(0.28 + 0.46 * (vein_v * (1.0 - is_gold) + chaff * is_gold) + 0.18 * dome + 0.10 * leaf_vein_ridge, 0.0, 1.0)
        rough_base = np.clip(0.58 + 0.18 * is_gold - 0.12 * dome, 0.42, 0.82)
        sub_base = np.clip(0.58 - 0.18 * is_gold, 0.28, 0.68)
    elif archetype in ("nether_wart", "berry_bush", "cocoa_uv"):
        # Glossy plump berries/pods + leafy/fibrous stalks
        is_fruit = is_petal if archetype != "cocoa_uv" else np.ones((size, size), dtype=np.float32)
        pod_rib = 0.5 + 0.5 * np.sin((u * 18.0 + org_fbm * 1.6) * np.pi)
        fruit_tex = 0.52 * dome + 0.30 * (1.0 - fine_cells * 0.75) + 0.18 * pod_rib
        leaf_tex = 0.42 * leaf_vein_ridge + 0.36 * vein_v + 0.22 * dome
        detail = np.clip(leaf_tex * (1.0 - is_fruit) + fruit_tex * is_fruit, 0.0, 1.0)
        rough_base = np.clip(0.54 * (1.0 - is_fruit) + (0.24 + 0.16 * (1.0 - dome)) * is_fruit, 0.22, 0.78)
        sub_base = np.clip(0.62 * (1.0 - is_fruit) + 0.44 * is_fruit, 0.25, 0.72)
    elif archetype == "flower":
        # Pinch-free silky curved petal micro-striations + botanical leaf veining + fibrous stem!
        silky_petal = 0.55 * vein_v + 0.25 * org_fbm + 0.20 * leaf_vein_ridge
        leaf_v = 0.48 * vein_v + 0.32 * leaf_vein_ridge + 0.20 * org_fbm
        detail = np.clip(
            is_petal * (0.38 * dome + 0.42 * silky_petal + 0.20 * vein_h)
            + (1.0 - is_petal) * (0.36 * dome + 0.46 * leaf_v + 0.18 * vein_h),
            0.0, 1.0,
        )
        rough_base = np.clip(
            is_petal * (0.38 + 0.18 * (1.0 - dome))
            + (1.0 - is_petal) * (0.54 + 0.16 * (1.0 - dome)),
            0.28, 0.80,
        )
        sub_base = np.clip(
            is_petal * (0.72 + 0.12 * dome)
            + is_green * (0.60 + 0.10 * dome)
            + (1.0 - np.maximum(is_petal, is_green)) * 0.30,
            0.20, 0.84,
        )
    elif archetype == "small_mushroom":
        # Glossy red/brown domed cap + fibrous pale stem
        is_cap = is_petal
        detail = np.clip(is_cap * (0.50 * dome + 0.28 * org_fbm + 0.22 * (1.0 - fine_cells * 0.6)) + (1.0 - is_cap) * (0.48 * dome + 0.52 * vein_v), 0.0, 1.0)
        rough_base = np.clip(is_cap * (0.36 + 0.18 * (1.0 - dome)) + (1.0 - is_cap) * 0.68, 0.30, 0.82)
        sub_base = np.clip(0.56 * dome + 0.18, 0.22, 0.72)
    elif archetype in ("sapling", "vine", "crop_leaf", "cave_vine", "glow_lichen"):
        # Multi-leaf organic canopy texture + veined foliage + fibrous woody/herbaceous stems
        leaf_clusters = np.clip(1.0 - fine_cells * 0.95, 0.0, 1.0)
        detail = np.clip(
            is_brown * (0.42 * dome + 0.48 * vein_v + 0.10 * org_fbm)
            + (1.0 - is_brown) * (0.28 * dome + 0.32 * leaf_clusters + 0.24 * leaf_vein_ridge + 0.16 * vein_v),
            0.0, 1.0,
        )
        rough_base = np.clip(is_brown * 0.78 + (1.0 - is_brown) * (0.46 + 0.16 * (1.0 - dome)), 0.34, 0.86)
        sub_base = np.clip(is_brown * 0.20 + (1.0 - is_brown) * (0.62 + 0.12 * dome), 0.16, 0.78)
    else:
        # Twigs, deadbush, hanging roots, pale hanging moss
        detail = np.clip(0.38 * dome + 0.44 * vein_v + 0.18 * leaf_vein_ridge, 0.0, 1.0)
        rough_base = np.clip(0.76 + 0.12 * (1.0 - dome), 0.60, 0.92)
        sub_base = np.clip(0.32 + 0.22 * dome, 0.18, 0.58)

    # 5. Heightmap combining 3D botanical dome curvature + vein/petal micro-relief
    height = np.clip(0.18 + 0.54 * dome + 0.28 * detail, 0.0, 1.0).astype(np.float32)

    # 6. Albedo synthesis: strict grayscale for biome-tinted plants vs lush illustrated color!
    if grayscale_biome:
        # Derive base luminance from vanilla grayscale texture so relative dark/light patterns stay authentic!
        v_luma = (0.299 * base_rgb[..., 0] + 0.587 * base_rgb[..., 1] + 0.114 * base_rgb[..., 2]) / 255.0
        # Calibrate mean luminance to lush ~145–168 (matching vanilla tallgrass/fern/vine/waterlily/reeds!)
        target_mean = 0.60 if asset_id != "reeds" else 0.66
        if np.any(mask):
            cur_mean = float(v_luma[mask].mean())
            luma_cal = v_luma * (target_mean / max(cur_mean, 0.15))
        else:
            luma_cal = np.full((size, size), target_mean, dtype=np.float32)
        # Modulate cleanly with botanical blade/vein detail + 3D dome depth!
        mod_luma = np.clip(luma_cal * (0.76 + 0.44 * detail) * (0.86 + 0.20 * dome), 0.22, 0.90)
        g_u8 = np.clip(np.rint(mod_luma * 255.0), 42, 232).astype(np.uint8)
        albedo = np.stack([g_u8, g_u8, g_u8], axis=-1)
        albedo = pbr.apply_cavity_ao(albedo, height, strength=0.18, warm_shadow_shift=False, periodic=False)
        albedo = pbr.apply_edge_highlight(albedo, height, strength=0.10, periodic=False)
        # Re-enforce exact R == G == B neutrality (spread == 0.0)!
        g_final = np.clip(np.rint(albedo.mean(axis=-1)), 0, 255).astype(np.uint8)
        albedo = np.stack([g_final, g_final, g_final], axis=-1)
    else:
        # Illustrated HD color upgrade: modulate vanilla color with crisp botanical venation & 3D shading!
        mod = (0.76 + 0.44 * detail) * (0.86 + 0.22 * dome)
        rgb = base_rgb * mod[..., None]
        # Subtle warm sunlit highlight on upper convex tips of petals & leaves
        tip_lift = np.clip((detail - 0.62) * 0.42 * dome, 0.0, 0.24)
        rgb = rgb + (255.0 - rgb) * tip_lift[..., None]
        albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        albedo = pbr.apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=True, periodic=False)
        albedo = pbr.apply_edge_highlight(albedo, height, strength=0.12, periodic=False)
        albedo, height = pbr.add_micro_detail(
            albedo, height, speckle_amp=0.022, brush_amp=0.018,
            brush_direction="vertical", height_amp=0.016, seed=seed + 311,
        )
        # Vibrant natural color harmony (keep pale/withered/dormant plants tasteful!)
        if any(k in asset_id for k in ("pale_", "wither", "dormant", "deadbush")):
            albedo = pbr.vibrant_harmonize(albedo, saturation=1.04, contrast=1.06)
        else:
            albedo = pbr.vibrant_harmonize(albedo, saturation=1.15, contrast=1.06)

    # 7. Selective Bioluminescent Emissive Maps (ONLY on glowing berries/petals/lichen/eye core!)
    emissive = np.zeros((size, size), dtype=np.float32)
    rough = rough_base.astype(np.float32)
    sub = sub_base.astype(np.float32)

    if is_emissive:
        if "cave_vines" in asset_id:
            # Glowing golden-amber glow berries: warm orange/yellow pixels (R > 145, R > G * 0.92, R - B > 75)
            berry_w = (
                noise.smoothstep(130.0, 195.0, base_rgb[..., 0])
                * noise.smoothstep(65.0, 125.0, base_rgb[..., 0] - base_rgb[..., 2])
                * (1.0 - noise.smoothstep(68.0, 92.0, hue))
            )
            emissive = np.clip(berry_w * (0.72 + 0.28 * dome), 0.0, 0.98).astype(np.float32)
            # Glossy juicy glow berries
            rough = np.clip(rough * (1.0 - berry_w) + 0.22 * berry_w, 0.18, 0.85).astype(np.float32)
            # Enrich berry glow color slightly
            glow_boost = np.array([255, 206, 86], dtype=np.float32)[None, None, :]
            a_f = albedo.astype(np.float32)
            albedo = np.clip(np.rint(a_f * (1.0 - berry_w[..., None] * 0.35) + glow_boost * (berry_w[..., None] * 0.35)), 0, 255).astype(np.uint8)
        elif asset_id == "glow_lichen":
            # Soft bioluminescent teal-pale-green lichen filaments glowing along vein centers!
            lichen_glow = np.clip((0.45 + 0.55 * dome) * (0.55 + 0.45 * org_fbm), 0.0, 1.0)
            emissive = np.clip(lichen_glow * 0.78, 0.0, 0.85).astype(np.float32)
            rough = np.clip(0.44 + 0.16 * (1.0 - dome), 0.32, 0.72).astype(np.float32)
        elif asset_id == "torchflower":
            # Radiant fiery orange-gold flame petals (warm hue < 56 deg and bright), cool blue-green stem stays 0!
            flame_w = (
                noise.smoothstep(140.0, 215.0, base_rgb[..., 0])
                * (1.0 - noise.smoothstep(48.0, 72.0, hue))
                * noise.smoothstep(0.30, 0.55, sat)
            )
            emissive = np.clip(flame_w * (0.68 + 0.30 * dome), 0.0, 0.96).astype(np.float32)
            rough = np.clip(rough * (1.0 - flame_w) + 0.32 * flame_w, 0.26, 0.82).astype(np.float32)
        elif asset_id == "eyeblossom_blooming":
            # Eerie glowing molten-orange/white iris eye center!
            eye_w = np.clip(
                noise.smoothstep(155.0, 225.0, base_rgb[..., 0])
                * (1.0 - noise.smoothstep(52.0, 78.0, hue))
                + noise.smoothstep(215.0, 248.0, base_rgb.mean(axis=-1)) * (1.0 - v),
                0.0, 1.0,
            )
            emissive = np.clip(eye_w * (0.76 + 0.24 * dome), 0.0, 0.98).astype(np.float32)
            rough = np.clip(rough * (1.0 - eye_w) + 0.24 * eye_w, 0.20, 0.84).astype(np.float32)

    mat = pbr.PBRMaterial(
        albedo=albedo,
        height=height,
        metallic=0.0,
        emissive=emissive,
        roughness=rough,
        subsurface=sub,
        normal_strength=2.5,
        periodic=False,
    )
    return atlas.apply_uv_mask(
        mat,
        alpha_u8,
        bleed_rgb=True,
        flatten_outside_normals=True,
        zero_outside_emissive_metallic=True,
    )
