"""
botanical_leaves_v36.py — Photorealistic Sculpted 1024x1024 Botanical Leaves & Cherry Blossoms (v3.6):

Replaces flat polygon leaves with true species-accurate, shaded botanical foliage across ALL 35 leaf
textures (cutout transparent, _opaque, and _carried variants):
  - Pre-rendered high-resolution shaded botanical leaf sprites (longitudinal sunlit-to-shaded
    gradients, concave midrib + branching veins, serrated/lobed natural botanical silhouettes,
    organic leaf curvature heightmaps, and soft ambient contact shadows cast onto deeper layers!)
  - Woody branching twigs peeking naturally inside the shadowed canopy core
  - True 5-petal sakura cherry blossoms (deep rose center, blush-white curved petals, golden
    stamens, dark cherry branches!) for cherry_leaves
  - Distinct silhouettes per tree family: lobed oak/dark_oak, serrated ovate birch, radiating
    conifer pine-needle boughs for spruce, broad tropical pointed jungle/mangrove leaves, feathery
    compound acacia leaflets, flowering magenta azalea, weeping silver-sage pale oak, and crisp
    heart-shaped autumn red/orange/yellow poplar leaves!
  - Strict neutral grayscale (R == G == B) preserved on all biome-tinted leaf textures!
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from generator.core.noise import fbm, normalize01, smoothstep
from generator.core.pbr import height_to_normal, pack_mer


def _save_png(arr: np.ndarray, dst: Path, compress_level: int = 6) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if arr.ndim == 2 else ("RGBA" if arr.shape[2] == 4 else "RGB")
    Image.fromarray(arr, mode=mode).save(dst, format="PNG", compress_level=compress_level)


def _write_ts(folder: Path, stem: str) -> None:
    (folder / f"{stem}.texture_set.json").write_text(
        json.dumps(
            {
                "format_version": "1.21.30",
                "minecraft:texture_set": {
                    "color": stem,
                    "metalness_emissive_roughness_subsurface": f"{stem}_mers",
                    "normal": f"{stem}_normal",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 1. Shaded Botanical Leaf & Blossom Sprite Factories (True Organic Shading!)
# ---------------------------------------------------------------------------

def _make_leaf_sprite(
    style: str,  # "oak" | "birch" | "spruce" | "jungle" | "acacia" | "poplar" | "azalea" | "cherry_blossom"
    spr_sz: int = 96,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Analytically render a crisp, organically shaded single botanical leaf (or 5-petal sakura
    blossom / spruce needle sprig) sprite:
      Returns (shade_01 [H, W], height_01 [H, W], alpha_01 [H, W]) — plus for blossoms,
      color-channel weights handled by caller!
    Every sprite has smooth leaf curvature, midrib groove, lateral feather veins, serrated/lobed
    margins, and dark base -> bright sunlit tip shading!
    """
    yy, xx = np.mgrid[0:spr_sz, 0:spr_sz].astype(np.float32)
    u = ((xx + 0.5) / spr_sz) * 2.0 - 1.0   # -1 (base) -> +1 (tip) along length
    v = ((yy + 0.5) / spr_sz) * 2.0 - 1.0   # -1 -> +1 across width
    av = np.abs(v)

    if style == "cherry_blossom":
        # True 5-petal sakura blossom with notched heart-shaped petal tips & radial depth!
        r = np.sqrt(u * u + v * v)
        ang = np.arctan2(v, u)
        petal_wave = 0.5 + 0.5 * np.cos(ang * 5.0)
        # Subtle sakura notch right at the outer tip of each petal!
        tip_notch = np.power(np.maximum(0.0, np.cos(ang * 5.0)), 14.0) * 0.13
        boundary = 0.34 + 0.56 * np.power(petal_wave, 0.72) - tip_notch
        alpha = smoothstep(0.04, -0.04, r - boundary)
        # Cupped 3D blossom height: deep crimson center rising gracefully to curved outer petals!
        cup = smoothstep(0.05, 0.45, r) * smoothstep(0.02, -0.35, r - boundary)
        vein_rad = np.power(np.maximum(0.0, np.cos(ang * 25.0)), 6.0) * 0.08 * r
        height = np.clip(0.32 + 0.54 * cup + 0.14 * petal_wave - vein_rad, 0.0, 1.0) * alpha
        # shade encodes radial petal factor: 0.15 at deep rose heart -> 1.0 at blush-white tips!
        shade = np.clip(0.20 + 0.80 * smoothstep(0.10, 0.72, r) + 0.08 * petal_wave, 0.0, 1.0)
        return shade.astype(np.float32), height.astype(np.float32), alpha.astype(np.float32)

    if style == "spruce":
        # Crisp radiating pine-needle bough spray along a central woody stem!
        t = (u + 1.0) * 0.5  # 0 (base) -> 1 (tip)
        # Central stem
        stem = smoothstep(0.085, 0.045, av) * smoothstep(-0.92, -0.78, u) * smoothstep(0.95, 0.80, u)
        # Chevron angled fine conifer needles radiating forward at 42 deg!
        needle_coord = (u * 1.15 - av * 0.92) * 14.0
        needle_rib = np.power(0.5 + 0.5 * np.cos(needle_coord * math.pi), 3.6)
        env_w = 0.84 * np.sin(np.clip(t, 0.0, 1.0) * math.pi) ** 0.55 * (1.0 - 0.22 * t)
        in_bough = smoothstep(0.06, -0.06, av - env_w) * smoothstep(-0.92, -0.75, u) * smoothstep(0.96, 0.78, u)
        alpha = np.clip(np.maximum(stem, in_bough * smoothstep(0.28, 0.62, needle_rib)), 0.0, 1.0)
        shade = np.clip(0.36 + 0.42 * needle_rib + 0.24 * t - 0.18 * stem, 0.0, 1.0)
        height = np.clip(0.25 + 0.55 * needle_rib + 0.20 * (1.0 - av / np.maximum(env_w, 0.1)), 0.0, 1.0) * alpha
        return shade.astype(np.float32), height.astype(np.float32), alpha.astype(np.float32)

    if style == "acacia":
        # Feathery compound acacia frond with paired oval leaflets!
        t = (u + 1.0) * 0.5
        stem = smoothstep(0.055, 0.025, av) * smoothstep(-0.92, -0.82, u) * smoothstep(0.92, 0.82, u)
        # 7 pairs of rounded leaflets along spine
        l_u = ((t * 6.5) % 1.0) * 2.0 - 1.0
        env_w = 0.82 * np.sin(np.clip(t, 0.0, 1.0) * math.pi) ** 0.5
        l_v = (av - env_w * 0.48) / np.maximum(env_w * 0.46, 0.08)
        leaflet_r = np.sqrt(l_u * l_u * 1.15 + l_v * l_v)
        leaflets = smoothstep(0.98, 0.76, leaflet_r) * smoothstep(0.06, 0.14, t) * smoothstep(0.96, 0.86, t) * (av > 0.06)
        alpha = np.clip(np.maximum(stem, leaflets), 0.0, 1.0)
        dome = np.clip(1.0 - leaflet_r * leaflet_r, 0.0, 1.0)
        shade = np.clip(0.42 + 0.38 * dome + 0.20 * t, 0.0, 1.0)
        height = np.clip(0.30 + 0.60 * dome + 0.10 * t, 0.0, 1.0) * alpha
        return shade.astype(np.float32), height.astype(np.float32), alpha.astype(np.float32)

    # Broadleaf botanical shapes: oak, birch, jungle, poplar, azalea
    t = np.clip((u + 1.0) * 0.5, 0.0, 1.0)  # 0 (stem base) -> 1 (pointed tip)
    if style == "oak":
        # Classic lobed oak silhouette!
        base_w = 0.62 * (np.sin(t * math.pi) ** 0.68) * (0.76 + 0.36 * t)
        lobes = 1.0 + 0.24 * np.sin(t * 7.0 * math.pi - 0.5) * smoothstep(0.12, 0.30, t) * smoothstep(0.94, 0.78, t)
        half_w = base_w * lobes
    elif style == "birch":
        # Crisp serrated diamond-ovate birch leaf!
        base_w = 0.66 * np.power(t, 0.55) * np.power(1.0 - t, 0.82) * 2.55
        serr = 1.0 + 0.085 * np.sin(t * 16.0 * math.pi) * smoothstep(0.15, 0.35, t)
        half_w = base_w * serr
    elif style == "jungle":
        # Long sleek pointed rainforest leaf with drip-tip!
        half_w = 0.50 * (np.sin(t * math.pi) ** 0.62) * (1.0 - 0.18 * (t ** 2))
    elif style == "poplar":
        # Classic deltoid/heart-shaped serrated autumn poplar leaf!
        base_w = 0.82 * np.power(t, 0.36) * np.power(1.0 - t, 0.95) * 2.25
        serr = 1.0 + 0.065 * np.sin(t * 18.0 * math.pi)
        half_w = base_w * serr
    else:  # azalea
        # Plump glossy rounded oval bush leaf
        half_w = 0.64 * (np.sin(t * math.pi) ** 0.58)

    in_len = smoothstep(-0.92, -0.84, u) * smoothstep(0.96, 0.86, u)
    alpha = smoothstep(0.045, -0.045, av - half_w) * in_len

    # Realistic 3D botanical leaf surface:
    # 1) Concave central midrib + curved blade halves
    rel_v = np.clip(av / np.maximum(half_w, 0.05), 0.0, 1.0)
    midrib = np.exp(-((av / 0.055) ** 2)) * smoothstep(0.95, 0.15, t)
    # 2) Branching lateral chevron veins angling toward leaf tip!
    vein_p = (t * 8.5 - rel_v * 1.35) * math.pi
    lat_vein = np.power(np.maximum(0.0, np.cos(vein_p)), 10.0) * smoothstep(0.92, 0.15, rel_v) * smoothstep(0.08, 0.25, t)
    # 3) Natural curved pillow relief (raised between veins, gently curled edges, bright on upper half!)
    cup_h = np.sin(rel_v * math.pi * 0.88) * 0.42 + (1.0 - rel_v) * 0.22
    long_arch = np.sin(t * math.pi) * 0.24
    height = np.clip(0.24 + cup_h + long_arch + 0.16 * midrib + 0.10 * lat_vein, 0.0, 1.0) * alpha

    # Photorealistic botanical shading: darker base & one angled half-blade -> luminous sunlit upper half & veins!
    side_light = 0.90 + 0.16 * np.tanh(v * 2.6)
    shade = np.clip(
        (0.46 + 0.36 * np.power(t, 0.72) + 0.14 * (1.0 - rel_v * 0.65) + 0.14 * midrib + 0.08 * lat_vein) * side_light,
        0.18,
        1.0,
    )
    return shade.astype(np.float32), height.astype(np.float32), alpha.astype(np.float32)


def _rotate_sprite_pack(
    shade: np.ndarray, height: np.ndarray, alpha: np.ndarray, angle_deg: float, scale: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate & scale a botanical sprite cleanly using bicubic PIL resampling."""
    out_sz = max(20, int(round(shade.shape[0] * scale)))
    def _xform(a_f: np.ndarray) -> np.ndarray:
        im = Image.fromarray(np.clip(a_f * 255.0, 0, 255).astype(np.uint8), mode="L")
        im = im.resize((out_sz, out_sz), Image.Resampling.BICUBIC)
        im = im.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=0)
        return np.asarray(im, dtype=np.float32) / 255.0
    return _xform(shade), _xform(height), _xform(alpha)


# ---------------------------------------------------------------------------
# 2. Full 1024x1024 Botanical Canopy Synthesizer (Toroidally Seamless!)
# ---------------------------------------------------------------------------

def synthesize_botanical_leaves_1024(
    species: str,
    is_grayscale_biome: bool,
    is_opaque: bool,
    seed: int,
    size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize a rich, layered, toroidally seamless 1024x1024 botanical leaf canopy with:
      - Recessed woody branching twigs inside the canopy depth
      - 3 overlapping depth strata of individually shaded botanical leaf sprites (each leaf casts
        a soft dark AO shadow onto the leaves beneath it for unmistakable 3D volume!)
      - Species-true sakura cherry blossoms / flowering azalea blooms / autumn poplar palettes
      - ~16-22% organic sky holes for cutout leaves (solid deep shaded interior for _opaque!)
      - Deep sculpted 3D DirectX -Y Normal Map + waxy cuticle & morning dew MERS + backlit SSS!
    """
    rng = np.random.default_rng(seed)
    scale_fac = size / 1024.0

    # Species configuration: (sprite_style, dark_rgb, mid_rgb, hi_rgb, twig_rgb, blossom_style_or_None)
    species_cfg = {
        "oak":            ("oak",    (90, 90, 90),    (168, 168, 168), (236, 236, 236), (76, 76, 76),    None),
        "big_oak":        ("oak",    (76, 76, 76),    (150, 150, 150), (224, 224, 224), (66, 66, 66),    None),
        "birch":          ("birch",  (104, 104, 104), (178, 178, 178), (242, 242, 242), (96, 96, 96),    None),
        "spruce":         ("spruce", (82, 82, 82),    (158, 158, 158), (228, 228, 228), (72, 72, 72),    None),
        "jungle":         ("jungle", (84, 84, 84),    (168, 168, 168), (238, 238, 238), (70, 70, 70),    None),
        "mangrove":       ("jungle", (80, 80, 80),    (162, 162, 162), (234, 234, 234), (68, 68, 68),    None),
        "acacia":         ("acacia", (92, 92, 92),    (172, 172, 172), (238, 238, 238), (78, 78, 78),    None),
        "cherry":         ("azalea", (152, 74, 108),  (234, 152, 192), (255, 224, 238), (74, 42, 52),    "cherry_blossom"),
        "azalea":         ("azalea", (44, 88, 32),    (88, 148, 52),   (142, 196, 82),  (58, 44, 30),    None),
        "azalea_flowers": ("azalea", (44, 88, 32),    (88, 148, 52),   (142, 196, 82),  (58, 44, 30),    "azalea_bloom"),
        "pale_oak":       ("oak",    (88, 96, 92),    (138, 148, 142), (186, 196, 188), (82, 84, 86),    None),
        "red_poplar":     ("poplar", (118, 22, 16),   (196, 46, 26),   (242, 104, 44),  (64, 34, 24),    None),
        "orange_poplar":  ("poplar", (134, 52, 12),   (222, 108, 24),  (255, 176, 56),  (68, 38, 22),    None),
        "yellow_poplar":  ("poplar", (138, 98, 14),   (224, 178, 34),  (255, 230, 88),  (74, 52, 24),    None),
    }
    spr_style, dark_rgb, mid_rgb, hi_rgb, twig_rgb, bloom_kind = species_cfg.get(species, species_cfg["oak"])
    if is_grayscale_biome:
        dark_rgb = (dark_rgb[0], dark_rgb[0], dark_rgb[0])
        mid_rgb = (mid_rgb[0], mid_rgb[0], mid_rgb[0])
        hi_rgb = (hi_rgb[0], hi_rgb[0], hi_rgb[0])
        twig_rgb = (twig_rgb[0], twig_rgb[0], twig_rgb[0])

    # Base canvas (for opaque leaves, initialize with deep shaded canopy interior; for cutout, alpha=0)
    if is_opaque:
        bg_n = normalize01(fbm((size, size), period=14, octaves=3, seed=seed + 5))
        c_rgb = np.stack([
            dark_rgb[k] * (0.48 + 0.32 * bg_n) for k in range(3)
        ], axis=-1).astype(np.float32)
        c_a = np.ones((size, size), dtype=np.float32)
        c_h = (0.10 + 0.14 * bg_n).astype(np.float32)
    else:
        c_rgb = np.zeros((size, size, 3), dtype=np.float32)
        c_a = np.zeros((size, size), dtype=np.float32)
        c_h = np.zeros((size, size), dtype=np.float32)

    # Organic canopy sky-gap field (leaves ~16-20% realistic airy sunlight gaps on cutout leaves!)
    gap_field = normalize01(fbm((size, size), period=6, octaves=3, seed=seed + 11))

    # Draw subtle dark woody twigs peeking through interior canopy depth!
    twig_img = Image.new("L", (size, size), 0)
    dt = ImageDraw.Draw(twig_img)
    for _ in range(18):
        x0 = float(rng.uniform(0, size))
        y0 = float(rng.uniform(0, size))
        ang = float(rng.uniform(0, 2.0 * math.pi))
        L = float(rng.uniform(110, 240) * scale_fac)
        x1 = x0 + math.cos(ang) * L
        y1 = y0 + math.sin(ang) * L
        tw = max(3, int(round(rng.uniform(5.0, 9.5) * scale_fac)))
        for ox in (-size, 0, size):
            for oy in (-size, 0, size):
                if -20 <= x0 + ox <= size + 20 or -20 <= x1 + ox <= size + 20:
                    if -20 <= y0 + oy <= size + 20 or -20 <= y1 + oy <= size + 20:
                        dt.line([(x0 + ox, y0 + oy), (x1 + ox, y1 + oy)], fill=255, width=tw)
    tw_m = (np.asarray(twig_img, dtype=np.float32) / 255.0) * (1.0 if is_opaque else smoothstep(0.18, 0.34, gap_field))
    for k in range(3):
        c_rgb[..., k] = c_rgb[..., k] * (1.0 - tw_m) + twig_rgb[k] * tw_m
    c_a = np.maximum(c_a, tw_m)
    c_h = np.maximum(c_h, tw_m * 0.22)

    # Pre-bake 18 rotated shaded leaf sprites (fast vectorized stamping with toroidal wrap!)
    base_sh, base_h, base_a = _make_leaf_sprite(spr_style, spr_sz=104)
    sprite_bank: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(18):
        ang = k * (360.0 / 18.0) + float(rng.uniform(-7.0, 7.0))
        sc = float(rng.uniform(0.84, 1.18)) * scale_fac * (1.18 if spr_style in ("spruce", "acacia") else 1.0)
        sprite_bank.append(_rotate_sprite_pack(base_sh, base_h, base_a, ang, sc))

    def _stamp_wrapped(
        sh_s: np.ndarray,
        h_s: np.ndarray,
        a_s: np.ndarray,
        cx: int,
        cy: int,
        col_dark: Tuple[float, float, float],
        col_hi: Tuple[float, float, float],
        h_lo: float,
        h_hi: float,
        ao_strength: float = 0.28,
    ) -> None:
        sh_h, sh_w = a_s.shape
        y0 = cy - sh_h // 2
        x0 = cx - sh_w // 2
        ys = (np.arange(y0, y0 + sh_h) % size)
        xs = (np.arange(x0, x0 + sh_w) % size)
        # Soft ambient shadow dropped slightly below-right onto deeper leaves!
        if ao_strength > 0.0:
            ys_s = (ys + max(2, int(4 * scale_fac))) % size
            xs_s = (xs + max(2, int(4 * scale_fac))) % size
            idx_s = np.ix_(ys_s, xs_s)
            shadow_f = 1.0 - ao_strength * a_s * c_a[idx_s]
            c_rgb[idx_s] *= shadow_f[..., None]

        idx = np.ix_(ys, xs)
        # Shaded color per leaf pixel
        lr = col_dark[0] + (col_hi[0] - col_dark[0]) * sh_s
        lg = col_dark[1] + (col_hi[1] - col_dark[1]) * sh_s
        lb = col_dark[2] + (col_hi[2] - col_dark[2]) * sh_s
        leaf_h = h_lo + (h_hi - h_lo) * h_s

        # Alpha-over composite cleanly
        c_rgb[idx] = c_rgb[idx] * (1.0 - a_s[..., None]) + np.stack([lr, lg, lb], axis=-1) * a_s[..., None]
        c_h[idx] = np.where(a_s > 0.35, np.maximum(c_h[idx], leaf_h), c_h[idx])
        c_a[idx] = np.maximum(c_a[idx], a_s)

    # Stamp 3 rich canopy depth strata (deep shadowed interior -> lush mid clusters -> sunlit outer crown!)
    strata = [
        # (count, shade_lo_mul, shade_hi_mul, h_lo, h_hi, gap_thresh, ao)
        (260, 0.56, 0.92, 0.14, 0.48, 0.21, 0.16),  # Deep interior shadowed leaves
        (310, 0.78, 1.10, 0.40, 0.74, 0.25, 0.24),  # Lush middle bushy foliage clusters
        (240, 0.98, 1.24, 0.66, 0.98, 0.28, 0.30),  # Bright sunlit protruding crown leaves
    ]
    for count, slo, shi, h_lo, h_hi, g_th, ao_s in strata:
        for _ in range(count):
            cx = int(rng.integers(0, size))
            cy = int(rng.integers(0, size))
            if not is_opaque and gap_field[cy, cx] < g_th:
                continue
            sh_s, h_s, a_s = sprite_bank[int(rng.integers(0, len(sprite_bank)))]
            # Organic leaf-to-leaf brightness & subtle hue jitter (strict grayscale when biome-tinted!)
            if is_grayscale_biome:
                j = float(rng.uniform(0.90, 1.10))
                cd = tuple(min(246.0, dark_rgb[c] * slo * j) for c in range(3))
                ch = tuple(min(248.0, hi_rgb[c] * shi * j * 0.88) for c in range(3))
            else:
                j = rng.uniform(0.90, 1.12, 3)
                cd = tuple(min(252.0, dark_rgb[c] * slo * float(j[c])) for c in range(3))
                ch = tuple(min(255.0, (mid_rgb[c] * 0.35 + hi_rgb[c] * 0.65) * shi * float(j[c])) for c in range(3))
            _stamp_wrapped(sh_s, h_s, a_s, cx, cy, cd, ch, h_lo, h_hi, ao_strength=ao_s)

    # Special floral crown layer: True 5-petal Sakura Cherry Blossoms & Azalea Flowers!
    if bloom_kind is not None:
        b_sh, b_h, b_a = _make_leaf_sprite("cherry_blossom", spr_sz=96)
        b_bank = [_rotate_sprite_pack(b_sh, b_h, b_a, k * 30.0, float(rng.uniform(0.68, 1.06)) * scale_fac) for k in range(12)]
        if bloom_kind == "cherry_blossom":
            # Dense blooming pink-and-blush sakura flowers covering cherry trees!
            n_blooms = 230
            c_heart = (212.0, 74.0, 132.0)
            c_petal = (255.0, 212.0, 232.0)
        else:
            # Vivid magenta-violet flowering azalea blooms nestled across emerald leaves!
            n_blooms = 78
            c_heart = (158.0, 32.0, 148.0)
            c_petal = (242.0, 126.0, 232.0)
        for _ in range(n_blooms):
            cx = int(rng.integers(0, size))
            cy = int(rng.integers(0, size))
            if not is_opaque and gap_field[cy, cx] < 0.24:
                continue
            sh_s, h_s, a_s = b_bank[int(rng.integers(0, len(b_bank)))]
            jj = rng.uniform(0.92, 1.06, 3)
            cd = tuple(min(255.0, c_heart[c] * float(jj[c])) for c in range(3))
            ch = tuple(min(255.0, c_petal[c] * float(jj[c])) for c in range(3))
            _stamp_wrapped(sh_s, h_s, a_s, cx, cy, cd, ch, 0.72, 1.00, ao_strength=0.22)

    # Organic biological micro-surface texture across all leaves (zero plastic smoothness!)
    micro = normalize01(fbm((size, size), period=48, octaves=3, seed=seed + 77))
    c_rgb = np.clip(c_rgb * (0.90 + 0.18 * micro[..., None]), 12.0, 250.0)

    # Strict neutral grayscale lock for biome-tinted leaves (R == G == B guaranteed!)
    if is_grayscale_biome:
        g_avg = np.clip(np.round(c_rgb[..., 0]), 38, 246).astype(np.float32)
        c_rgb[..., 0] = g_avg
        c_rgb[..., 1] = g_avg
        c_rgb[..., 2] = g_avg

    opaque = np.ones((size, size), dtype=bool) if is_opaque else (c_a >= 0.48)
    # Clean RGB bleed into transparent sky-holes (zero dark black mipmap fringes!)
    mean_c = c_rgb[opaque].mean(axis=0) if np.any(opaque) else np.array(mid_rgb, dtype=np.float32)
    rgb_final = np.where(opaque[..., None], c_rgb, mean_c[None, None, :]).astype(np.uint8)
    if is_grayscale_biome:
        gg = rgb_final[..., 0]
        rgb_final[..., 1] = gg
        rgb_final[..., 2] = gg

    if is_opaque:
        albedo = rgb_final
    else:
        albedo = np.concatenate([rgb_final, np.where(opaque, 255, 0).astype(np.uint8)[..., None]], axis=-1)

    # Deep sculpted 3D DirectX -Y Normal Map + Waxy Cuticle & Dewdrop MERS + Strong Sunlit SSS!
    h_sm = np.asarray(
        Image.fromarray(np.clip(c_h * 255.0, 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=0.9 * scale_fac)),
        dtype=np.float32,
    ) / 255.0
    normal = height_to_normal(h_sm, strength=7.2, periodic=True)

    # Type-5 Botanical Waxy Cuticle + Sparkling Morning Dewdrops on sunlit leaf crowns!
    dew_n = normalize01(fbm((size, size), period=36, octaves=3, seed=seed + 99))
    dew = smoothstep(0.78, 0.94, dew_n) * smoothstep(0.55, 0.92, h_sm)
    rough = np.clip(0.32 + 0.34 * (1.0 - h_sm) - 0.24 * dew, 0.14, 0.72).astype(np.float32)
    sss = np.where(opaque, np.clip(0.55 + 0.35 * h_sm, 0.55, 0.90), 0.50).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, sss)
    return albedo, mers, normal


# ---------------------------------------------------------------------------
# 3. Complete Installer Covering ALL 35 Minecraft Tree Leaf Textures
# ---------------------------------------------------------------------------

def install_botanical_leaves_v36(stage_root: Path) -> Dict[str, int]:
    """
    Replaces ALL 35 tree leaf textures in root (1024x1024 cutout, _opaque, and _carried)
    with sculpted photorealistic botanical foliage + 5-petal cherry blossoms + 3D normals + MERS!
    (Multi-res subpacks 512/256/128/64 automatically inherit cleanly downscaled versions!)
    """
    blk = stage_root / "textures/blocks"
    blk.mkdir(parents=True, exist_ok=True)

    # (stem, species, is_grayscale_biome, is_opaque, seed)
    leaf_catalog: List[Tuple[str, str, bool, bool, int]] = [
        # Biome-tinted grayscale families (cutout, opaque, carried)
        ("leaves_oak",                 "oak",            True,  False, 6101),
        ("leaves_oak_opaque",          "oak",            True,  True,  6101),
        ("leaves_oak_carried",         "oak",            True,  False, 6101),
        ("leaves_big_oak",             "big_oak",        True,  False, 6102),
        ("leaves_big_oak_opaque",      "big_oak",        True,  True,  6102),
        ("leaves_big_oak_carried",     "big_oak",        True,  False, 6102),
        ("leaves_birch",               "birch",          True,  False, 6103),
        ("leaves_birch_opaque",        "birch",          True,  True,  6103),
        ("leaves_birch_carried",       "birch",          True,  False, 6103),
        ("leaves_spruce",              "spruce",         True,  False, 6104),
        ("leaves_spruce_opaque",       "spruce",         True,  True,  6104),
        ("leaves_spruce_carried",      "spruce",         True,  False, 6104),
        ("leaves_jungle",              "jungle",         True,  False, 6105),
        ("leaves_jungle_opaque",       "jungle",         True,  True,  6105),
        ("leaves_jungle_carried",      "jungle",         True,  False, 6105),
        ("leaves_acacia",              "acacia",         True,  False, 6106),
        ("leaves_acacia_opaque",       "acacia",         True,  True,  6106),
        ("leaves_acacia_carried",      "acacia",         True,  False, 6106),
        ("mangrove_leaves",            "mangrove",       True,  False, 6107),
        ("mangrove_leaves_opaque",     "mangrove",       True,  True,  6107),
        ("mangrove_leaves_carried",    "mangrove",       True,  False, 6107),
        # Pre-colored botanical & flowering tree families
        ("cherry_leaves",              "cherry",         False, False, 6108),
        ("cherry_leaves_opaque",       "cherry",         False, True,  6108),
        ("azalea_leaves",              "azalea",         False, False, 6109),
        ("azalea_leaves_opaque",       "azalea",         False, True,  6109),
        ("azalea_leaves_flowers",      "azalea_flowers", False, False, 6110),
        ("azalea_leaves_flowers_opaque","azalea_flowers",False, True,  6110),
        ("pale_oak_leaves",            "pale_oak",       False, False, 6111),
        ("pale_oak_leaves_opaque",     "pale_oak",       False, True,  6111),
        ("red_poplar_leaves",          "red_poplar",     False, False, 6112),
        ("red_poplar_leaves_opaque",   "red_poplar",     False, True,  6112),
        ("orange_poplar_leaves",       "orange_poplar",  False, False, 6113),
        ("orange_poplar_leaves_opaque","orange_poplar",  False, True,  6113),
        ("yellow_poplar_leaves",       "yellow_poplar",  False, False, 6114),
        ("yellow_poplar_leaves_opaque","yellow_poplar",  False, True,  6114),
    ]

    # Build each unique (species, is_opaque) once and reuse identically for _carried (faster + exact match!)
    unique_jobs = {}
    for stem, sp, gray, opq, sd in leaf_catalog:
        key = (sp, gray, opq, sd)
        unique_jobs.setdefault(key, []).append(stem)

    def _run_job(item):
        (sp, gray, opq, sd), stems = item
        alb, mers, norm = synthesize_botanical_leaves_1024(sp, is_grayscale_biome=gray, is_opaque=opq, seed=sd, size=1024)
        for st in stems:
            _save_png(alb, blk / f"{st}.png")
            _save_png(mers, blk / f"{st}_mers.png")
            _save_png(norm, blk / f"{st}_normal.png")
            _write_ts(blk, st)
        return len(stems)

    with ThreadPoolExecutor(max_workers=6) as ex:
        total = sum(ex.map(_run_job, unique_jobs.items()))

    return {"botanical_leaves_1024": total}
