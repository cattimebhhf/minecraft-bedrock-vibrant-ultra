"""
foliage.py - Procedural botanical leaf-cluster canopy engine & lush foliage
generators for Vibrant Ultra PBR (1028x1028 master + MERS subsurface scattering).

Handles:
- ALL canopy leaves (Oak, Spruce, Birch, Jungle, Acacia, Dark Oak, Mangrove in
  biome-tinted grayscale cutout, pre-colored carried, and opaque variants;
  plus Cherry blossoms, Pale Oak, Azalea, and Flowering Azalea leaves)
- Moss Block & Pale Moss Block
- Azalea & Flowering Azalea bush tops/sides
- Bamboo Stem (UV-aligned stalk atlas)
- Big Dripleaf (top & stem)
- Cobweb silk
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

from generator.core import atlas, noise, pbr
from .palettes import WOOD_SPECS, ColorStop


@dataclass
class LeafSprite:
    mask: np.ndarray      # (S, S) bool
    height: np.ndarray    # (S, S) float32 in [0, 1] (3D cup + vein relief)
    tone: np.ndarray      # (S, S) float32 in [0, 1] (leaf shading + bright midrib/tips)
    sub: np.ndarray       # (S, S) float32 in [0, 1] (per-pixel subsurface multiplier)
    is_flower: bool = False
    flower_center: Optional[np.ndarray] = None  # (S, S) float32 golden stamen center mask


# Cache pre-rendered botanical leaf sprite banks per (style, size_bucket) within process
_SPRITE_CACHE: Dict[Tuple[str, int], List[LeafSprite]] = {}


def _make_single_leaf_sprite(style: str, s: int, angle_rad: float, variant: int) -> LeafSprite:
    """Analytically synthesize a crisp, veined botanical leaf or blossom sprite."""
    lin = np.linspace(-1.0, 1.0, s, dtype=np.float32)
    gx, gy = np.meshgrid(lin, lin)
    ca = np.float32(np.cos(angle_rad))
    sa = np.float32(np.sin(angle_rad))
    # Local leaf coordinates: u = across width [-1,1], v = along length [-1 stem -> +1 tip]
    u = gx * ca + gy * sa
    v = -gx * sa + gy * ca
    au = np.abs(u)

    if style == "spruce":
        # Radiating evergreen conifer needle spray along central twig
        twig_w = 0.065 * (1.0 - 0.35 * np.clip((v + 1.0) * 0.5, 0.0, 1.0))
        twig = (au < twig_w) & (v > -0.92) & (v < 0.86)
        # 7 pairs of crisp angled conifer needles fanning forward
        n_pairs = 7 + (variant % 2)
        mask = twig.copy()
        h = np.where(twig, 0.45, 0.0).astype(np.float32)
        tone = np.where(twig, 0.25, 0.0).astype(np.float32)
        sub = np.where(twig, 0.22, 0.0).astype(np.float32)

        for i in range(n_pairs):
            t_pos = -0.78 + (1.52 * i / max(1, n_pairs - 1))
            n_len = (0.76 - 0.42 * max(0.0, t_pos)) * (0.85 + 0.15 * ((i + variant) % 2))
            for side in (-1.0, 1.0):
                # Needle sweeps outward and forward at ~38 deg
                ang_n = side * (0.68 + 0.08 * ((i + variant) % 3))
                cn, sn = np.float32(np.cos(ang_n)), np.float32(np.sin(ang_n))
                du = u
                dv = v - np.float32(t_pos)
                # Along needle axis (na) and perpendicular (np_)
                na = du * sn + dv * cn
                np_ = np.abs(du * cn - dv * sn)
                # Pointed needle profile
                t_n = na / np.float32(max(n_len, 0.1))
                w_n = np.float32(0.068) * (np.maximum(np.sin(np.clip(t_n, 0.0, 1.0) * np.pi), np.float32(0.0)) ** 0.55)
                in_n = (na >= -0.02) & (na <= n_len) & (np_ <= w_n)
                ridge = np.clip(1.0 - np_ / np.maximum(w_n, 1e-4), 0.0, 1.0)
                nh = 0.42 + 0.55 * ridge * (0.6 + 0.4 * np.clip(t_n, 0.0, 1.0))
                nt = 0.34 + 0.42 * np.clip(t_n, 0.0, 1.0) + 0.24 * ridge
                ns = 0.55 + 0.35 * np.clip(t_n, 0.0, 1.0)
                better = in_n & (nh >= h)
                mask |= in_n
                h = np.where(better, nh, h)
                tone = np.where(better, nt, tone)
                sub = np.where(better, ns, sub)

        # Terminal tip needle
        in_tip = (v >= 0.45) & (v <= 0.96) & (au <= 0.075 * (1.0 - np.clip((v - 0.45) / 0.51, 0.0, 1.0)) ** 0.6)
        mask |= in_tip
        h = np.where(in_tip, np.maximum(h, 0.80), h)
        tone = np.where(in_tip, np.maximum(tone, 0.78), tone)
        sub = np.where(in_tip, np.maximum(sub, 0.85), sub)
        return LeafSprite(mask=mask, height=h, tone=tone, sub=sub)

    if style == "acacia":
        # Airy compound pinnate savanna frond (central rachis + 5 pairs of fine rounded leaflets)
        rachis = (au < 0.036) & (v > -0.90) & (v < 0.84)
        mask = rachis.copy()
        h = np.where(rachis, 0.40, 0.0).astype(np.float32)
        tone = np.where(rachis, 0.32, 0.0).astype(np.float32)
        sub = np.where(rachis, 0.30, 0.0).astype(np.float32)

        n_pairs = 5
        for i in range(n_pairs):
            t_pos = -0.68 + (1.36 * i / (n_pairs - 1))
            env = np.sin(np.clip((t_pos + 0.95) / 1.9, 0.0, 1.0) * np.pi)
            rx = 0.25 + 0.16 * env
            ry = 0.11 + 0.03 * env
            for side in (-1.0, 1.0):
                cx = side * (rx * 0.88 + 0.04)
                cy = t_pos + 0.06
                du = (u - cx) / rx
                dv = (v - cy - side * 0.16 * (u - cx)) / ry
                d2 = du * du + dv * dv
                in_l = d2 <= 1.0
                cup = np.sqrt(np.clip(1.0 - d2, 0.0, 1.0))
                mid = np.exp(-((dv * 3.8) ** 2))
                nh = 0.42 + 0.48 * cup + 0.10 * mid
                nt = 0.38 + 0.38 * cup + 0.16 * (0.5 + 0.5 * (t_pos + 0.7) / 1.4) + 0.10 * mid
                ns = 0.72 + 0.24 * (1.0 - mid * 0.5)
                better = in_l & (nh >= h)
                mask |= in_l
                h = np.where(better, nh, h)
                tone = np.where(better, nt, tone)
                sub = np.where(better, ns, sub)
        # Terminal leaflet
        du = u / 0.16
        dv = (v - 0.82) / 0.15
        d2 = du * du + dv * dv
        in_t = d2 <= 1.0
        cup = np.sqrt(np.clip(1.0 - d2, 0.0, 1.0))
        mask |= in_t
        h = np.where(in_t, np.maximum(h, 0.50 + 0.46 * cup), h)
        tone = np.where(in_t, np.maximum(tone, 0.58 + 0.36 * cup), tone)
        sub = np.where(in_t, np.maximum(sub, 0.86), sub)
        return LeafSprite(mask=mask, height=h, tone=tone, sub=sub)

    if style in ("cherry_blossom", "azalea_blossom"):
        # Iconic 5-petal blossom with notched petal tips, silky radial veins & golden stamen heart!
        r = np.sqrt(u * u + v * v)
        ang = np.arctan2(v, u) + np.float32(variant * 0.35)
        # 5 petals with subtle cherry notch at tip of each petal
        p5 = np.cos(5.0 * ang)
        notch = 0.09 * np.maximum(0.0, np.cos(10.0 * ang)) if style == "cherry_blossom" else 0.03 * np.cos(10.0 * ang)
        petal_r = 0.56 + 0.34 * (0.5 + 0.5 * p5) ** 0.75 - notch
        mask = r <= petal_r
        # Cupped blossom geometry + delicate radial petal striations
        rn = np.clip(r / np.maximum(petal_r, 0.05), 0.0, 1.0)
        striation = 0.5 + 0.5 * np.sin(ang * 35.0 + rn * 4.0)
        petal_seam = 1.0 - noise.smoothstep(0.0, 0.32, np.abs(np.cos(2.5 * ang + np.pi * 0.5)))
        center = np.exp(-((r / 0.21) ** 2)).astype(np.float32)

        h = np.clip(0.32 + 0.54 * np.sin(rn * np.pi * 0.85) + 0.08 * striation - 0.18 * petal_seam + 0.22 * center, 0.0, 1.0)
        # Deeper rich rose near heart, pale translucent blush toward petal tips
        tone = np.clip(0.28 + 0.58 * rn + 0.12 * striation - 0.14 * petal_seam, 0.0, 1.0)
        sub = np.clip(0.75 + 0.24 * rn - 0.35 * center, 0.25, 1.0)
        return LeafSprite(mask=mask, height=h * mask, tone=tone * mask, sub=sub * mask, is_flower=True, flower_center=center * mask)

    # Broadleaf silhouettes: oak, dark_oak, birch, jungle, mangrove, cherry_leaf, pale_oak, azalea
    t = (v + 0.90) / 1.80  # 0 base -> 1 tip
    in_len = (t >= 0.0) & (t <= 1.0)
    tc = np.clip(t, 0.0, 1.0)
    sin_t = np.maximum(np.sin(tc * np.pi), np.float32(0.0))

    if style in ("oak", "dark_oak"):
        # Classic lobed oak silhouette (5-7 rounded lobes)
        base_w = 0.54 * (sin_t ** 0.72) * (0.72 + 0.40 * tc)
        lobes = 0.14 * np.sin(tc * np.pi * (5.0 if variant % 2 == 0 else 7.0)) * sin_t
        max_w = np.maximum(0.02, base_w + lobes)
    elif style == "birch":
        # Crisp serrated ovate/diamond birch leaf
        base_w = 0.58 * (sin_t ** 0.88) * (1.18 - 0.52 * tc)
        serr = 0.045 * np.sin(tc * np.pi * 16.0) * sin_t
        max_w = np.maximum(0.015, base_w + serr)
    elif style == "jungle":
        # Lush broad elongated tropical leaf with sharp curving drip-tip
        u_curve = u - 0.08 * sin_t * (1.0 if variant % 2 == 0 else -1.0)
        au = np.abs(u_curve)
        max_w = 0.64 * (sin_t ** 0.65) * (1.10 - 0.35 * tc * tc)
    elif style == "mangrove":
        # Thick glossy elliptical mangrove leaf
        max_w = 0.54 * (sin_t ** 0.62)
    elif style == "pale_oak":
        # Drooping wispy lanceolate pale oak leaf
        u_curve = u - 0.12 * (tc ** 2) * (1.0 if variant % 2 == 0 else -1.0)
        au = np.abs(u_curve)
        max_w = 0.36 * (sin_t ** 0.75) * (1.15 - 0.45 * tc)
    elif style in ("azalea", "cherry_leaf"):
        # Plump rounded glossy shrub / cherry leaf
        max_w = 0.52 * (sin_t ** 0.66) * (1.04 - 0.18 * tc)
    else:
        max_w = 0.52 * (sin_t ** 0.75)

    # Small petiole stem at base
    stem = (v >= -0.98) & (v <= -0.78) & (au <= 0.055)
    blade = in_len & (au <= max_w)
    mask = blade | stem

    # Normalized lateral coordinate across leaf blade [0 midrib -> 1 margin]
    un = np.clip(au / np.maximum(max_w, 0.03), 0.0, 1.0)

    # Raised central midrib + arched pinnate lateral veins!
    midrib = np.exp(-((au / 0.042) ** 2)) * (1.0 - 0.55 * tc)
    # Pinnate lateral veins angled forward from midrib toward leaf edges
    vein_freq = 7.5 if style in ("jungle", "birch") else 5.5
    vein_phase = (tc * vein_freq - un * 1.45) * np.pi * 2.0
    lat_veins = (np.maximum(0.0, np.cos(vein_phase)) ** 5.0) * (1.0 - un * 0.65) * sin_t

    # 3D curved leaf cross-section (slightly V-folded toward midrib + soft convex lobe pillowing)
    blade_arch = 0.32 + 0.42 * np.sqrt(np.clip(1.0 - un * un * 0.82, 0.0, 1.0)) * (sin_t ** 0.35)
    h = np.clip(blade_arch + 0.18 * midrib + 0.09 * lat_veins, 0.0, 1.0)
    h = np.where(stem & (~blade), 0.35, h)

    # Natural shading: bright leaf crown/tip + crisp light midrib + subtle vein contrast
    tone = np.clip(
        0.34 + 0.34 * tc + 0.18 * (1.0 - un * 0.85) + 0.16 * midrib + 0.08 * lat_veins,
        0.0, 1.0,
    )
    tone = np.where(stem & (~blade), 0.22, tone)

    # Subsurface scattering: thin translucent edges/blades glow brightly; thick midrib/stem darker
    sub = np.clip(0.88 - 0.52 * midrib - 0.14 * lat_veins + 0.12 * un, 0.25, 1.0)
    sub = np.where(stem & (~blade), 0.20, sub)

    return LeafSprite(mask=mask, height=(h * mask).astype(np.float32), tone=(tone * mask).astype(np.float32), sub=(sub * mask).astype(np.float32))


def _get_sprite_bank(style: str, sprite_px: int, count: int = 12) -> List[LeafSprite]:
    key = (style, sprite_px)
    if key not in _SPRITE_CACHE:
        bank = []
        for i in range(count):
            ang = (2.0 * np.pi * i) / count + (0.17 if i % 2 else -0.11)
            bank.append(_make_single_leaf_sprite(style, sprite_px, ang, i))
        _SPRITE_CACHE[key] = bank
    return _SPRITE_CACHE[key]


def _stamp_periodic(
    canvas_h: np.ndarray,
    canvas_tone: np.ndarray,
    canvas_sub: np.ndarray,
    canvas_mask: np.ndarray,
    canvas_blossom: Optional[np.ndarray],
    canvas_stamen: Optional[np.ndarray],
    sprite: LeafSprite,
    cx: int,
    cy: int,
    layer_z: float,
    tone_gain: float,
    tone_bias: float,
) -> None:
    """Fast toroidal periodic stamping of a botanical leaf sprite onto a (H, W) canvas."""
    H, W = canvas_h.shape
    sh, sw = sprite.mask.shape
    y0 = (cy - sh // 2) % H
    x0 = (cx - sw // 2) % W

    # Split into at most 2 vertical x 2 horizontal contiguous slices for blazing-fast periodic wrap!
    y_slices = (
        [(slice(y0, y0 + sh), slice(0, sh))]
        if y0 + sh <= H
        else [(slice(y0, H), slice(0, H - y0)), (slice(0, sh - (H - y0)), slice(H - y0, sh))]
    )
    x_slices = (
        [(slice(x0, x0 + sw), slice(0, sw))]
        if x0 + sw <= W
        else [(slice(x0, W), slice(0, W - x0)), (slice(0, sw - (W - x0)), slice(W - x0, sw))]
    )

    s_h_all = layer_z + sprite.height * np.float32(0.28)
    s_t_all = np.clip(sprite.tone * np.float32(tone_gain) + np.float32(tone_bias), 0.0, 1.0)

    for dy_c, dy_s in y_slices:
        for dx_c, dx_s in x_slices:
            m = sprite.mask[dy_s, dx_s]
            if not np.any(m):
                continue
            sh_p = s_h_all[dy_s, dx_s]
            dst_h = canvas_h[dy_c, dx_c]
            # Depth-buffer composite (front layers naturally overlap back layers!)
            win = m & (sh_p >= dst_h - np.float32(0.02))
            if not np.any(win):
                continue
            dst_h[win] = sh_p[win]
            canvas_tone[dy_c, dx_c][win] = s_t_all[dy_s, dx_s][win]
            canvas_sub[dy_c, dx_c][win] = sprite.sub[dy_s, dx_s][win]
            canvas_mask[dy_c, dx_c][win] = True
            if canvas_blossom is not None:
                canvas_blossom[dy_c, dx_c][win] = 1.0 if sprite.is_flower else 0.0
            if canvas_stamen is not None:
                if sprite.is_flower and sprite.flower_center is not None:
                    canvas_stamen[dy_c, dx_c][win] = sprite.flower_center[dy_s, dx_s][win]
                else:
                    canvas_stamen[dy_c, dx_c][win] = 0.0


def make_leaves(
    species: str,
    size: int = 1028,
    seed: int = 0,
    grayscale_biome: bool = True,
    opaque: bool = False,
    flowering: bool = False,
) -> pbr.PBRMaterial:
    """
    Generate dense, overlapping, seamlessly tileable illustrated-HD foliage canopies
    with crisp individual leaf silhouettes, midribs, venation, twigs, and MERS
    subsurface scattering!

    - grayscale_biome=True: strictly neutral grayscale (R == G == B) calibrated
      to vanilla Bedrock biome colormap luminance (mean ~145 cutout / ~132 opaque).
    - grayscale_biome=False: rich curated color palettes (for *_carried, cherry,
      pale_oak, azalea, azalea_flowers).
    - opaque=False: razor-sharp cutout alpha with RGB edge bleeding.
    - opaque=True: 100% opaque RGB with deep shadowed interior foliage filling gaps.
    """
    is_azalea = species == "azalea"
    spec = WOOD_SPECS["oak"] if is_azalea else WOOD_SPECS[species]
    leaf_style = "azalea" if is_azalea else spec.leaf_style

    # Species-tuned leaf size & canopy density
    scale_map = {
        "oak": (0.145, 220),
        "dark_oak": (0.155, 235),
        "spruce": (0.155, 250),
        "birch": (0.132, 235),
        "jungle": (0.170, 210),
        "acacia": (0.155, 240),
        "mangrove": (0.155, 255),
        "cherry": (0.135, 270),
        "pale_oak": (0.150, 285),
        "azalea": (0.140, 265),
    }
    rel_sz, n_base = scale_map.get(leaf_style, (0.145, 230))
    if opaque:
        n_base = int(n_base * 1.45)

    # Sprite banks (2 scales: big base leaves + smaller crisp foreground leaves)
    s_big = max(32, int(round(size * rel_sz)))
    s_sml = max(24, int(round(size * rel_sz * 0.76)))

    if leaf_style == "cherry":
        bank_leaf_big = _get_sprite_bank("cherry_leaf", s_big, 10)
        bank_blossom_big = _get_sprite_bank("cherry_blossom", s_big, 10)
        bank_blossom_sml = _get_sprite_bank("cherry_blossom", s_sml, 10)
        has_blossoms = True
    elif is_azalea and flowering:
        bank_leaf_big = _get_sprite_bank("azalea", s_big, 10)
        bank_leaf_sml = _get_sprite_bank("azalea", s_sml, 10)
        bank_blossom_sml = _get_sprite_bank("azalea_blossom", max(28, int(round(size * 0.118))), 10)
        has_blossoms = True
    else:
        bank_leaf_big = _get_sprite_bank(leaf_style, s_big, 12)
        bank_leaf_sml = _get_sprite_bank(leaf_style, s_sml, 12)
        has_blossoms = False

    canvas_h = np.zeros((size, size), dtype=np.float32)
    canvas_tone = np.zeros((size, size), dtype=np.float32)
    canvas_sub = np.zeros((size, size), dtype=np.float32)
    canvas_mask = np.zeros((size, size), dtype=bool)
    canvas_blossom = np.zeros((size, size), dtype=np.float32) if has_blossoms else None
    canvas_stamen = np.zeros((size, size), dtype=np.float32) if has_blossoms else None

    rng = np.random.default_rng(seed + 1031)

    # Subtle periodic interior canopy backdrop when opaque=True (ensures 0% uncovered pixels)
    if opaque:
        bg_n = noise.fbm(size, period=(12, 12), octaves=4, seed=seed + 17)
        canvas_h[:] = 0.06 + 0.12 * bg_n
        canvas_tone[:] = 0.14 + 0.18 * bg_n
        canvas_sub[:] = 0.25 + 0.15 * bg_n
        canvas_mask[:] = True

    # Stratified jittered grid placement so canopy density is evenly balanced without bare patches
    # Layer 0: Deep shadow canopy leaves; Layer 1: Mid canopy; Layer 2: Sunlit foreground leaves!
    layers = [
        (0.18, int(n_base * 0.36), 0.62, 0.06, True),
        (0.42, int(n_base * 0.36), 0.78, 0.14, True),
        (0.66, int(n_base * 0.28), 0.88, 0.22, False),
    ]

    for layer_idx, (base_z, count, t_gain, t_bias, use_big) in enumerate(layers):
        grid_n = max(4, int(np.sqrt(count)))
        cell_px = size / float(grid_n)
        for gy_i in range(grid_n):
            for gx_i in range(grid_n):
                cx = int((gx_i + rng.uniform(0.05, 0.95)) * cell_px) % size
                cy = int((gy_i + rng.uniform(0.05, 0.95)) * cell_px) % size
                z_val = base_z + float(rng.uniform(-0.04, 0.06))
                t_jit = float(rng.uniform(-0.07, 0.07))

                if leaf_style == "cherry":
                    # Cherry canopy: lush blush leaves underneath, abundant 5-petal sakura blossoms above!
                    if layer_idx == 0 and rng.random() < 0.45:
                        sp = bank_leaf_big[int(rng.integers(0, len(bank_leaf_big)))]
                    else:
                        b_bank = bank_blossom_big if use_big else bank_blossom_sml
                        sp = b_bank[int(rng.integers(0, len(b_bank)))]
                else:
                    bank = bank_leaf_big if use_big else bank_leaf_sml
                    sp = bank[int(rng.integers(0, len(bank)))]

                _stamp_periodic(
                    canvas_h, canvas_tone, canvas_sub, canvas_mask,
                    canvas_blossom, canvas_stamen,
                    sp, cx, cy, z_val, t_gain, t_bias + t_jit,
                )

    # Extra vibrant magenta blossom clusters on Flowering Azalea Leaves
    if is_azalea and flowering:
        n_fl = 34 if not opaque else 42
        fg_n = max(4, int(np.sqrt(n_fl)))
        f_cell = size / float(fg_n)
        for gy_i in range(fg_n):
            for gx_i in range(fg_n):
                if rng.random() < 0.32:
                    continue
                cx = int((gx_i + rng.uniform(0.10, 0.90)) * f_cell) % size
                cy = int((gy_i + rng.uniform(0.10, 0.90)) * f_cell) % size
                sp = bank_blossom_sml[int(rng.integers(0, len(bank_blossom_sml)))]
                _stamp_periodic(
                    canvas_h, canvas_tone, canvas_sub, canvas_mask,
                    canvas_blossom, canvas_stamen,
                    sp, cx, cy, 0.74 + float(rng.uniform(0.0, 0.06)),
                    0.85, 0.16,
                )

    # Guarantee lush target coverage for cutout leaves (never too sparse, never 100% solid!)
    if not opaque:
        cov = float(canvas_mask.mean())
        target_cov = 0.76 if is_azalea else spec.leaf_opacity_target
        guard = 0
        while cov < target_cov - 0.05 and guard < 80:
            cx = int(rng.integers(0, size))
            cy = int(rng.integers(0, size))
            sp = bank_leaf_big[int(rng.integers(0, len(bank_leaf_big)))]
            _stamp_periodic(
                canvas_h, canvas_tone, canvas_sub, canvas_mask,
                canvas_blossom, canvas_stamen,
                sp, cx, cy, float(rng.uniform(0.32, 0.70)), 0.80, 0.15,
            )
            guard += 1
            if guard % 12 == 0:
                cov = float(canvas_mask.mean())

    # Inject fine botanical micro-variation (periodic!)
    micro_n = noise.fbm(size, period=(24, 24), octaves=3, seed=seed + 2011)
    height = np.clip(canvas_h + (micro_n - 0.5) * 0.06, 0.0, 1.0).astype(np.float32)
    tone = np.clip(canvas_tone + (micro_n - 0.5) * 0.12, 0.0, 1.0).astype(np.float32)

    # Color mapping: strict grayscale for biome-tinted leaves vs curated rich palettes for carried/fixed!
    if grayscale_biome:
        # Calibrated neutral luminance matching vanilla Bedrock colormaps (mean ~146 cutout / ~132 opaque)
        lo_lum = 82.0 if not opaque else 64.0
        hi_lum = 212.0 if not opaque else 198.0
        lum = np.clip(np.rint(lo_lum + tone * (hi_lum - lo_lum)), 48, 232).astype(np.uint8)
        albedo = np.stack([lum, lum, lum], axis=-1)
        albedo = pbr.apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=False, periodic=True)
        albedo = pbr.apply_edge_highlight(albedo, height, strength=0.10, periodic=True)
        # Re-enforce exact neutral grayscale (R == G == B, spread == 0.0) after shading!
        g_ch = np.clip(np.rint(albedo.mean(axis=-1)), 0, 255).astype(np.uint8)
        albedo = np.stack([g_ch, g_ch, g_ch], axis=-1)
    else:
        if is_azalea:
            leaf_stops: Tuple[ColorStop, ...] = (
                (0.00, (36, 56, 20)),
                (0.35, (64, 92, 32)),
                (0.72, (98, 128, 46)),
                (1.00, (134, 166, 66)),
            )
        else:
            leaf_stops = spec.leaf_carried_stops

        rgb = pbr.color_ramp(tone, leaf_stops, smooth=True).astype(np.float32)

        if has_blossoms and canvas_blossom is not None and canvas_stamen is not None:
            if leaf_style == "cherry":
                # Vivid glowing sakura petals with warm rose-gold heart
                fl_rgb = pbr.color_ramp(tone, [
                    (0.00, (206, 122, 160)),
                    (0.35, (238, 166, 198)),
                    (0.72, (252, 206, 224)),
                    (1.00, (255, 238, 245)),
                ], smooth=True).astype(np.float32)
                stamen_col = np.array([252, 208, 138], dtype=np.float32)[None, None, :]
            else:
                # Vivid magenta-lavender azalea flowers with golden pollen center!
                fl_rgb = pbr.color_ramp(tone, [
                    (0.00, (138, 48, 138)),
                    (0.40, (192, 78, 184)),
                    (0.76, (232, 128, 224)),
                    (1.00, (250, 184, 244)),
                ], smooth=True).astype(np.float32)
                stamen_col = np.array([255, 226, 118], dtype=np.float32)[None, None, :]

            bm = canvas_blossom[..., None]
            rgb = rgb * (1.0 - bm) + fl_rgb * bm
            sm = np.clip(canvas_stamen * 0.85, 0.0, 1.0)[..., None]
            rgb = rgb * (1.0 - sm) + stamen_col * sm

        albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        albedo = pbr.apply_cavity_ao(albedo, height, strength=0.24, warm_shadow_shift=(leaf_style != "pale_oak"), periodic=True)
        albedo = pbr.apply_edge_highlight(albedo, height, strength=0.12, periodic=True)
        if leaf_style != "pale_oak":
            albedo = pbr.vibrant_harmonize(albedo, saturation=1.12, contrast=1.05)

    r_lo, r_hi = (0.44, 0.68) if is_azalea else spec.leaf_roughness
    rough = np.clip(r_hi - (r_hi - r_lo) * height + 0.06 * (micro_n - 0.5), 0.36, 0.86).astype(np.float32)
    base_sub = 0.68 if is_azalea else spec.leaf_subsurface
    sub = np.clip(canvas_sub * np.float32(base_sub) * (0.75 + 0.35 * height), 0.18, 0.82).astype(np.float32)

    if opaque:
        return pbr.PBRMaterial(
            albedo=albedo,
            height=height,
            metallic=0.0,
            emissive=0.0,
            roughness=rough,
            subsurface=sub,
            normal_strength=2.4,
            periodic=True,
        )

    # Cutout leaves: crisp binary alpha, RGB bled into transparent holes (NO dark mipmap fringes!),
    # periodic normals on leaves + neutral normals in sky gaps!
    alpha_u8 = np.where(canvas_mask, np.uint8(255), np.uint8(0))
    norm = pbr.height_to_normal(height, strength=2.4, periodic=True)
    norm[~canvas_mask] = np.array([128, 128, 255], dtype=np.uint8)

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = albedo
    rgba[..., 3] = alpha_u8
    rgba = atlas.bleed_rgb_into_transparent(rgba, alpha_threshold=0)

    sub_masked = np.where(canvas_mask, sub, np.float32(0.0)).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=rgba,
        height=height,
        metallic=0.0,
        emissive=0.0,
        roughness=rough,
        subsurface=sub_masked,
        normal=norm,
        normal_strength=2.4,
        periodic=True,
    )


# ==============================================================================
# MOSS BLOCK & PALE MOSS BLOCK
# ==============================================================================

def make_moss_block(pale: bool = False, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """Plush velvety multi-layer carpet of organic moss cushions and fine mossy sprigs."""
    hummocks = noise.domain_warp_fbm(size, period=(5, 5), octaves=5, persistence=0.55, warp_period=(4, 4), warp_amp=0.10, seed=seed + 11, warp_levels=2)
    cushions = noise.domain_warp_fbm(size, period=(14, 14), octaves=4, persistence=0.58, warp_period=(6, 6), warp_amp=0.05, seed=seed + 47, mode="turbulence")
    sprigs = noise.ridged_fbm(size, period=(36, 36), octaves=4, persistence=0.55, seed=seed + 89)
    micro_fuzz = noise.fbm(size, period=(72, 72), octaves=3, seed=seed + 131)

    height = noise.normalize01(0.42 * hummocks + 0.28 * cushions + 0.18 * sprigs + 0.12 * micro_fuzz)
    tone = np.clip(0.38 * hummocks + 0.26 * cushions + 0.22 * sprigs + 0.14 * micro_fuzz, 0.0, 1.0)
    if pale:
        stops = [
            (0.00, (54, 60, 54)),
            (0.32, (86, 94, 86)),
            (0.68, (118, 126, 118)),
            (1.00, (152, 158, 150)),
        ]
    else:
        stops = [
            (0.00, (38, 62, 18)),
            (0.30, (72, 102, 30)),
            (0.66, (108, 142, 46)),
            (1.00, (148, 182, 68)),
        ]
    albedo = pbr.color_ramp(tone, stops, smooth=True)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.30, warm_shadow_shift=(not pale), periodic=True)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14, periodic=True)
    albedo, height = pbr.add_micro_detail(albedo, height, speckle_amp=0.045, brush_amp=0.025, height_amp=0.030, seed=seed + 173)
    if not pale:
        albedo = pbr.vibrant_harmonize(albedo, saturation=1.14, contrast=1.06)

    rough = np.clip(0.90 - 0.16 * height, 0.68, 0.94).astype(np.float32)
    sub = np.clip(0.34 + 0.26 * height, 0.25, 0.62).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, subsurface=sub, normal_strength=2.6, periodic=True,
    )


# ==============================================================================
# AZALEA BUSH TOP & SIDE (REGULAR & FLOWERING)
# ==============================================================================

def make_azalea_bush(
    flowering: bool,
    is_side: bool,
    vanilla_path: Path,
    size: int = 1028,
    seed: int = 0,
) -> pbr.PBRMaterial:
    """Lush azalea shrub crown (opaque top, vanilla-silhouette cutout side with woody base)."""
    canopy = make_leaves("azalea", size=size, seed=seed, grayscale_biome=False, opaque=True, flowering=flowering)
    if not is_side:
        return canopy

    # Azalea side: upper ~12/16 bushy leaf crown + central lower woody trunk per vanilla silhouette!
    vref = atlas.load_vanilla_ref(vanilla_path)
    guide = atlas.upscale_vanilla_guide(vref, target_size=size, alpha_mode="binary")
    # Refine bush silhouette smoothly while keeping clean edges
    a_smooth = np.asarray(
        Image.fromarray(vref.rgba[..., 3], mode="L").resize((size, size), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    a_smooth = ndimage.gaussian_filter(a_smooth, sigma=max(2.0, size * 0.006))
    leaf_edge = (noise.fbm(size, period=(20, 20), octaves=3, seed=seed + 61) - 0.5) * 0.14
    # Keep top edge locked so top face joins side cleanly
    v_lin = (np.arange(size, dtype=np.float32) / size)[:, None]
    top_lock = 1.0 - noise.smoothstep(0.0, 0.05, v_lin)
    mask = (a_smooth + leaf_edge * (1.0 - top_lock)) >= 0.45
    alpha_u8 = np.where(mask, np.uint8(255), np.uint8(0))

    # Detect brown woody stem region at bottom of azalea_side if present
    v_rgb = guide.nearest_rgb.astype(np.float32)
    is_stem = mask & (v_lin > 0.68) & (v_rgb[..., 0] > v_rgb[..., 1] * 0.85) & (v_rgb[..., 1] < 95.0)
    rgb = canopy.albedo[..., :3].astype(np.float32)
    h = canopy.height.copy()
    rgh = canopy.roughness.copy()
    sub = canopy.subsurface.copy()

    if np.any(is_stem):
        bark = noise.anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=36, seed=seed + 97)
        stem_rgb = pbr.color_ramp(bark, [(0.0, (54, 38, 22)), (0.5, (86, 62, 36)), (1.0, (118, 86, 52))], smooth=True).astype(np.float32)
        sm = ndimage.gaussian_filter(is_stem.astype(np.float32), sigma=2.0)
        rgb = rgb * (1.0 - sm[..., None]) + stem_rgb * sm[..., None]
        h = h * (1.0 - sm) + (0.45 + 0.35 * bark) * sm
        rgh = rgh * (1.0 - sm) + 0.82 * sm
        sub = sub * (1.0 - sm) + 0.12 * sm

    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    mat = pbr.PBRMaterial(
        albedo=albedo, height=h, metallic=0.0, emissive=0.0,
        roughness=rgh, subsurface=sub, normal_strength=2.5, periodic=False,
    )
    return atlas.apply_uv_mask(mat, alpha_u8, bleed_rgb=True, flatten_outside_normals=True)


# ==============================================================================
# BAMBOO STEM (UV-ALIGNED STALK ATLAS)
# ==============================================================================

def make_bamboo_stem(vanilla_path: Path, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """
    UV-aligned glossy bamboo stalk atlas with crisp vertical culm fibers,
    raised golden-green nodal rings, and waxy botanical sheen.
    """
    vref = atlas.load_vanilla_ref(vanilla_path)
    guide = atlas.upscale_vanilla_guide(vref, target_size=size, alpha_mode="binary", guide_blur_sigma=max(1.5, size * 0.004))

    near_f = guide.nearest_rgb.astype(np.float32)
    smooth_f = guide.guide_rgb.astype(np.float32)
    base_rgb = 0.65 * smooth_f + 0.35 * near_f
    lum = (0.299 * near_f[..., 0] + 0.587 * near_f[..., 1] + 0.114 * near_f[..., 2]) / 255.0

    # Detect bright horizontal bamboo nodes & dark crease bands directly from vanilla atlas
    node_bright = noise.smoothstep(0.56, 0.72, ndimage.gaussian_filter(lum, sigma=max(2.0, size * 0.004)))
    node_dark = 1.0 - noise.smoothstep(0.32, 0.44, ndimage.gaussian_filter(lum, sigma=max(2.0, size * 0.004)))

    fibers = noise.anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=56, warp_amp=0.012, octaves=4, seed=seed + 37)
    fine = noise.fbm(size, period=(32, 32), octaves=3, seed=seed + 71)

    height = np.clip(0.46 + 0.20 * fibers + 0.24 * node_bright - 0.22 * node_dark + 0.06 * fine, 0.0, 1.0).astype(np.float32)

    # Enhance rich tropical bamboo green & warm golden nodes while keeping exact UV map
    rgb = base_rgb * (0.86 + 0.26 * fibers[..., None] + 0.08 * fine[..., None])
    # Gentle edge wrap harmonization over extreme 10px border so opaque edge check stays completely clean
    u = np.arange(size, dtype=np.float32) / size
    edge_x = 1.0 - noise.smoothstep(0.0, 0.012, np.minimum(u, 1.0 - u))
    edge_y = 1.0 - noise.smoothstep(0.0, 0.012, np.minimum(u, 1.0 - u))
    mid_green = np.array([96, 146, 26], dtype=np.float32)
    ex = edge_x[None, :, None]
    ey = edge_y[:, None, None]
    edge_m = np.maximum(ex, ey) * 0.72
    rgb = rgb * (1.0 - edge_m) + (mid_green[None, None, :] * (0.88 + 0.24 * fibers[..., None])) * edge_m

    albedo = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.20, warm_shadow_shift=True, periodic=True)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.12, periodic=True)
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.10, contrast=1.05)

    rough = np.clip(0.36 + 0.14 * (1.0 - fibers) + 0.22 * node_dark + 0.12 * node_bright, 0.28, 0.72).astype(np.float32)
    sub = np.clip(0.48 - 0.16 * node_dark + 0.10 * fibers, 0.24, 0.62).astype(np.float32)

    return pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, subsurface=sub, normal_strength=2.4, periodic=True,
    )


# ==============================================================================
# BIG DRIPLEAF (TOP & STEM)
# ==============================================================================

def make_big_dripleaf(is_top: bool, vanilla_path: Path, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """Lush waxy tropical dripleaf with arching veins & subsurface glow."""
    vref = atlas.load_vanilla_ref(vanilla_path)
    a_smooth = np.asarray(
        Image.fromarray(vref.rgba[..., 3], mode="L").resize((size, size), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    a_smooth = ndimage.gaussian_filter(a_smooth, sigma=max(2.0, size * 0.007))
    mask = a_smooth >= 0.45
    alpha_u8 = np.where(mask, np.uint8(255), np.uint8(0))

    lin = np.arange(size, dtype=np.float32) / size
    u = np.broadcast_to(lin[None, :], (size, size))
    v = np.broadcast_to(lin[:, None], (size, size))

    d_in = ndimage.distance_transform_edt(mask).astype(np.float32)
    d_norm = np.clip(d_in / max(16.0, float(np.percentile(d_in[mask], 92)) if np.any(mask) else 32.0), 0.0, 1.0)

    if is_top:
        # Broad cupped tropical leaf with strong central midrib & curved parallel lateral veins
        dx = u - 0.5
        midrib = np.exp(-((dx / 0.032) ** 2)).astype(np.float32)
        vein_wave = np.sin((v * 9.0 - np.abs(dx) * 3.8) * np.pi * 2.0)
        veins = (np.maximum(0.0, vein_wave) ** 4.0) * (1.0 - midrib * 0.5)
        micro = noise.fbm(size, period=(24, 24), octaves=4, seed=seed + 19)
        height = np.clip(0.28 + 0.46 * np.sqrt(d_norm) + 0.16 * midrib + 0.10 * veins + 0.06 * micro, 0.0, 1.0).astype(np.float32)
        tone = np.clip(0.32 + 0.34 * d_norm + 0.22 * midrib + 0.14 * veins + 0.10 * micro, 0.0, 1.0)
        stops = [
            (0.00, (54, 82, 24)),
            (0.35, (86, 122, 38)),
            (0.72, (124, 162, 56)),
            (1.00, (166, 202, 82)),
        ]
        rough = np.clip(0.34 + 0.18 * (1.0 - d_norm) + 0.10 * midrib, 0.28, 0.62).astype(np.float32)
        sub = np.clip(0.68 - 0.28 * midrib, 0.30, 0.78).astype(np.float32)
    else:
        # Sturdy vertical fibrous green stem
        fibers = noise.anisotropic_grain(size, direction="vertical", freq_along=4, freq_across=42, seed=seed + 53)
        height = np.clip(0.20 + 0.64 * np.sqrt(d_norm) + 0.16 * fibers, 0.0, 1.0).astype(np.float32)
        tone = np.clip(0.28 + 0.44 * d_norm + 0.26 * fibers, 0.0, 1.0)
        stops = [
            (0.00, (48, 72, 24)),
            (0.45, (82, 110, 40)),
            (0.85, (118, 148, 56)),
            (1.00, (146, 178, 74)),
        ]
        rough = np.clip(0.56 - 0.14 * d_norm, 0.42, 0.74).astype(np.float32)
        sub = np.clip(0.44 * np.sqrt(d_norm) + 0.14, 0.18, 0.56).astype(np.float32)

    albedo = pbr.color_ramp(tone, stops, smooth=True)
    albedo = pbr.apply_cavity_ao(albedo, height, strength=0.22, warm_shadow_shift=True, periodic=False)
    albedo = pbr.apply_edge_highlight(albedo, height, strength=0.14, periodic=False)
    albedo = pbr.vibrant_harmonize(albedo, saturation=1.12, contrast=1.06)

    mat = pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, subsurface=sub, normal_strength=2.4, periodic=False,
    )
    return atlas.apply_uv_mask(mat, alpha_u8, bleed_rgb=True, flatten_outside_normals=True)


# ==============================================================================
# COBWEB (SILKY MULTI-STRAND RADIAL & SPIRAL WEB)
# ==============================================================================

def make_web(vanilla_path: Path, size: int = 1028, seed: int = 0) -> pbr.PBRMaterial:
    """Delicate glistening spiderweb silk strands aligned to vanilla cobweb geometry."""
    vref = atlas.load_vanilla_ref(vanilla_path)
    # Build smooth silky web combining vanilla web topology with crisp radial & catenary silk threads!
    lin = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    gx, gy = np.meshgrid(lin, lin)
    r = np.sqrt(gx * gx + gy * gy)
    ang = np.arctan2(gy, gx)

    wobble = (noise.fbm(size, period=(8, 8), octaves=3, seed=seed + 29) - 0.5) * 0.04
    # 8 main radial anchor spokes (matching Minecraft's iconic corner-to-corner + cardinal cobweb)
    spoke_d = np.abs(np.sin(ang * 4.0 + wobble * 2.5)) * np.maximum(r, 0.12)
    spokes = 1.0 - noise.smoothstep(0.008, 0.024, spoke_d)

    # Catenary sagging spiral rings between spokes
    sag = 0.045 * np.abs(np.sin(ang * 4.0))
    r_sag = r + sag + wobble
    ring_phase = np.abs(np.sin(r_sag * np.pi * 5.2))
    rings = (1.0 - noise.smoothstep(0.0, 0.11, ring_phase)) * noise.smoothstep(0.08, 0.16, r) * (1.0 - noise.smoothstep(1.18, 1.32, r))

    # Fine wispy secondary silk filaments guided by vanilla alpha
    va = np.asarray(Image.fromarray(vref.rgba[..., 3], mode="L").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    wisps = noise.ridged_fbm(size, period=(16, 16), octaves=4, seed=seed + 71)
    wisp_strands = noise.smoothstep(0.76, 0.90, wisps) * noise.smoothstep(0.25, 0.65, va)

    strand_strength = np.clip(np.maximum(np.maximum(spokes, rings * 0.92), wisp_strands * 0.85), 0.0, 1.0)
    mask = strand_strength >= 0.36
    alpha_u8 = np.where(mask, np.uint8(255), np.uint8(0))

    silk_shimmer = noise.fbm(size, period=(32, 32), octaves=3, seed=seed + 131)
    height = np.clip(0.25 + 0.65 * strand_strength + 0.10 * silk_shimmer, 0.0, 1.0).astype(np.float32)
    tone = np.clip(0.35 + 0.52 * strand_strength + 0.15 * silk_shimmer, 0.0, 1.0)
    albedo = pbr.color_ramp(tone, [
        (0.00, (176, 184, 190)),
        (0.45, (218, 224, 228)),
        (0.85, (242, 246, 248)),
        (1.00, (255, 255, 255)),
    ], smooth=True)
    rough = np.clip(0.38 - 0.10 * strand_strength, 0.24, 0.52).astype(np.float32)
    sub = np.clip(0.58 * strand_strength + 0.15, 0.0, 0.72).astype(np.float32)

    mat = pbr.PBRMaterial(
        albedo=albedo, height=height, metallic=0.0, emissive=0.0,
        roughness=rough, subsurface=sub, normal_strength=2.2, periodic=False,
    )
    return atlas.apply_uv_mask(mat, alpha_u8, bleed_rgb=True, flatten_outside_normals=True)
