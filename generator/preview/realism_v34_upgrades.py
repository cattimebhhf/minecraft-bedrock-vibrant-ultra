"""
realism_v34_upgrades.py - v3.4 Major Visual Overhaul Module for Vibrant Ultra 1024x 3D Realism:
  1. Complete Photorealistic Grass Overhaul:
     - Velvety wind-swept 1024x1024 grass_top (strict neutral grayscale, zero noisy white speckles!)
     - Natural draping 1024x1024 grass_side (exact Bedrock RGBA tint-mask alpha: A=255 grass overhang, A=0 loamy soil)
     - Razor-sharp 1024x1024 arching botanical blade grass plants (tallgrass, seamless 2-block
       double_plant_grass_bottom/top, feathery pinnate fern & double_plant_fern, golden short/tall_dry_grass)
       replacing all blobby 16px-upscaled grass silhouettes!
  2. Non-Repetitive Natural Multi-Scale Optical Underwater Caustics (256x8192, 32 seamless frames):
     - 3-scale chaotic wave-lens refraction (macro sweeping ocean ribbons + asymmetric medium veins +
       fine dancing glints) modulated by a slow-drifting organic sun-patch field + subtle optical
       chromatic dispersion so paired with caustics.scale=0.17 (~6x6 blocks per tile!) NO two areas
       of the seabed ever look like a repeating stamp!
  3. 5 Distinct Physically Realistic PBR Reflection Types (Vibrant Visuals SSR + IBL + Sun Specular):
     - Type 1: Mirror & Brushed Colored Metallic Reflections (Metals, Gold, Iron, Copper, Netherite, Lanterns)
     - Type 2: Crisp Fresnel Crystal, Glass & Glacial Ice Reflections (Glass, Ice, Brittle Ice, Amethyst, Crystals)
     - Type 3: Mirror Rippling Water + Spatially Varied Wet-Puddle Shore/Cave Reflections (Water, Sand, Mud, Mossy/Wet Stone, Obsidian, Prismarine)
     - Type 4: Honed Architectural Stone, Ceramic Glaze & Satin Wood-Grain Reflections (Polished Stones, Quartz, Calcite, Glazed Terracotta, Resin, Planks)
     - Type 5: Botanical Waxy Cuticle & Morning Dewdrop Reflections (Leaves, Grass Blades, Moss, Bamboo, Ferns)
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from generator.core.noise import domain_warp_fbm, fbm, normalize01, smoothstep
from generator.core.pbr import _resize_array, height_to_normal, pack_mer, renormalize_normal


def _save_png(arr: np.ndarray, dst: Path, compress: int = 6) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if arr.ndim == 2 else ("RGBA" if arr.shape[2] == 4 else "RGB")
    Image.fromarray(arr, mode=mode).save(dst, format="PNG", compress_level=compress)


def _bleed_rgb(rgba: np.ndarray, passes: int = 5) -> np.ndarray:
    """Bleed opaque RGB into alpha=0 pixels to prevent dark mipmap fringes."""
    out = rgba.copy()
    rgb = out[..., :3].astype(np.float32)
    mask = out[..., 3] > 0
    for _ in range(passes):
        if mask.all():
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            s_m = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            s_c = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
            acc += s_c * s_m[..., None]
            cnt += s_m.astype(np.float32)
        fill = (~mask) & (cnt > 0)
        if not np.any(fill):
            break
        rgb[fill] = acc[fill] / cnt[fill, None]
        mask = mask | fill
    out[..., :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# 1. PHOTOREALISTIC GRASS OVERHAUL (Terrain + ALL Standing Grass & Ferns!)
# ---------------------------------------------------------------------------

def generate_velvety_grass_top(size: int = 1024) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Lush, velvety, wind-swept 1024x1024 meadow grass_top (STRICT neutral grayscale R==G==B!).
    Zero noisy white speckles: layered directional grass clumps with fine curved tapering blades,
    rich ambient occlusion at roots, luminous blade crests, and Type-5 waxy cuticle/dew specular!
    """
    rng = np.random.default_rng(3401)
    # Soft rolling meadow clump shadows (seamless tileable)
    macro = normalize01(domain_warp_fbm((size, size), period=5, octaves=4, warp_period=4, warp_amp=0.07, seed=3402))
    clump = normalize01(domain_warp_fbm((size, size), period=14, octaves=4, warp_period=7, warp_amp=0.05, seed=3403))
    soil = normalize01(fbm((size, size), period=36, octaves=3, seed=3404))

    # Rich velvety shadowed turf bed (mid-dark neutral gray so blades pop organically!)
    lum = (94.0 + 36.0 * macro + 26.0 * clump + 12.0 * (soil - 0.5)).astype(np.float32)
    height = (0.16 + 0.16 * macro + 0.12 * clump).astype(np.float32)
    sheen = np.full((size, size), 0.18, dtype=np.float32)

    # Flowing wind direction field across tile (seamless!)
    wind_ang = (domain_warp_fbm((size, size), period=3, octaves=3, warp_period=3, warp_amp=0.08, seed=3409) * 1.15 - 0.35)

    # Draw 4 layered depth passes of slender, curved, pointed grass blades (seamless toroidal wrap!)
    # Using vectorized PIL polygon stamps on an oversampled buffer for ultra-crisp anti-aliased blades!
    lum_im = Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8), mode="L")
    h_im = Image.fromarray(np.clip(height * 255.0, 0, 255).astype(np.uint8), mode="L")
    s_im = Image.fromarray(np.clip(sheen * 255.0, 0, 255).astype(np.uint8), mode="L")
    dl, dh, ds = ImageDraw.Draw(lum_im), ImageDraw.Draw(h_im), ImageDraw.Draw(s_im)

    layer_cfg = [
        # (count, len_min, len_max, w_min, w_max, lum_lo, lum_hi, h_val, sheen_val)
        (4200, 18, 36, 2.2, 4.0, 106, 146, 118, 65),
        (4600, 22, 44, 2.0, 3.6, 128, 174, 162, 110),
        (3800, 20, 42, 1.6, 3.0, 152, 202, 206, 168),
        (2200, 16, 34, 1.3, 2.4, 178, 222, 242, 224),
    ]
    for cnt, l0, l1, w0, w1, g0, g1, hv, sv in layer_cfg:
        xs = rng.uniform(0, size, cnt)
        ys = rng.uniform(0, size, cnt)
        lens = rng.uniform(l0, l1, cnt)
        widths = rng.uniform(w0, w1, cnt)
        curves = rng.uniform(-0.42, 0.42, cnt)
        jitters = rng.uniform(-0.62, 0.62, cnt)
        gvals = rng.integers(g0, g1 + 1, cnt)

        for i in range(cnt):
            x0, y0 = float(xs[i]), float(ys[i])
            ang = float(wind_ang[int(y0) % size, int(x0) % size]) + float(jitters[i])
            L = float(lens[i])
            W = float(widths[i])
            crv = float(curves[i])
            ca, sa = math.cos(ang), math.sin(ang)
            px, py = -sa, ca

            # 3-segment gracefully arching tapered grass blade
            xm = x0 + ca * L * 0.54 + px * crv * L * 0.22
            ym = y0 + sa * L * 0.54 + py * crv * L * 0.22
            xt = x0 + ca * L + px * crv * L * 0.62
            yt = y0 + sa * L + py * crv * L * 0.62

            poly = [
                (x0 - px * W * 0.55, y0 - py * W * 0.55),
                (xm - px * W * 0.30, ym - py * W * 0.30),
                (xt, yt),
                (xm + px * W * 0.30, ym + py * W * 0.30),
                (x0 + px * W * 0.55, y0 + py * W * 0.55),
            ]
            gv = int(gvals[i])
            # Tile seamlessly across edges
            shifts = [(0, 0)]
            if x0 < L + 8:
                shifts.append((size, 0))
            elif x0 > size - L - 8:
                shifts.append((-size, 0))
            if y0 < L + 8:
                shifts.append((0, size))
            elif y0 > size - L - 8:
                shifts.append((0, -size))
            if len(shifts) == 3:
                shifts.append((shifts[1][0], shifts[2][1]))
            for sx, sy in shifts:
                p_s = [(p[0] + sx, p[1] + sy) for p in poly]
                dl.polygon(p_s, fill=gv)
                dh.polygon(p_s, fill=hv)
                ds.polygon(p_s, fill=sv)

    lum_arr = np.asarray(lum_im.filter(ImageFilter.GaussianBlur(radius=0.35)), dtype=np.float32)
    h_arr = np.asarray(h_im.filter(ImageFilter.GaussianBlur(radius=0.55)), dtype=np.float32) / 255.0
    s_arr = np.asarray(s_im, dtype=np.float32) / 255.0

    # Gentle organic blade micro-shading (keep smooth & velvety, zero harsh noise!)
    micro = normalize01(fbm((size, size), period=48, octaves=3, seed=3419))
    lum_arr = np.clip(lum_arr * (0.93 + 0.14 * micro), 68.0, 228.0)
    g_u8 = np.round(lum_arr).astype(np.uint8)
    # Strict neutral grayscale RGB (R == G == B!)
    albedo = np.stack([g_u8, g_u8, g_u8], axis=-1)

    normal = height_to_normal(np.clip(h_arr, 0.0, 1.0), strength=4.8)
    # Type 5 Botanical Cuticle + Dew Sheen: glossy sunlit blade tips (R~0.26..0.42), matte roots (R~0.76)
    dew = smoothstep(0.86, 0.96, normalize01(fbm((size, size), period=64, octaves=3, seed=3425))) * s_arr
    rough = np.clip(0.76 - 0.34 * s_arr - 0.24 * dew, 0.18, 0.84).astype(np.float32)
    sss = np.clip(0.68 + 0.22 * s_arr, 0.55, 0.90).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, sss)
    return albedo, mers, normal


def generate_natural_grass_side(
    dirt_rgb: np.ndarray,
    dirt_mers: np.ndarray,
    dirt_norm: np.ndarray,
    gt_alb: np.ndarray,
    gt_mers: np.ndarray,
    gt_norm: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    1024x1024 natural draping grass_side (exact Bedrock RGBA biome-tint alpha: A=255 grass overhang,
    A=0 rich loamy soil + pebbles + roots!) + pre-tinted grass_side_carried (RGB).
    Replaces jagged spikes with hundreds of gracefully hanging individual grass blades!
    """
    size = gt_alb.shape[0]
    rng = np.random.default_rng(3440)

    # Ensure dirt inputs match 1024x1024
    if dirt_rgb.shape[:2] != (size, size):
        dirt_rgb = _resize_array(dirt_rgb[..., :3], size, size)
        dirt_mers = _resize_array(dirt_mers, size, size, is_mer=True)
        dirt_norm = renormalize_normal(_resize_array(dirt_norm, size, size, is_normal=True))
    else:
        dirt_rgb = dirt_rgb[..., :3].copy()

    # Build smooth organic draping turf cap + hundreds of hanging tapering grass blades!
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    # Seamless organic scalloped cap line (~18%..30% down from top)
    wave = (
        0.215
        + 0.042 * np.sin(2.0 * math.pi * u * 2.0 + 0.4)
        + 0.026 * np.sin(2.0 * math.pi * u * 5.0 + 1.9)
        + 0.015 * np.sin(2.0 * math.pi * u * 9.0 + 0.7)
    )
    cap_mask = (yy < wave * size).astype(np.uint8) * 255
    mask_im = Image.fromarray(cap_mask, mode="L")
    blade_l = Image.fromarray(gt_alb[..., 0].copy(), mode="L")
    blade_h = Image.fromarray(np.full((size, size), 150, dtype=np.uint8), mode="L")
    dm, dl, dh = ImageDraw.Draw(mask_im), ImageDraw.Draw(blade_l), ImageDraw.Draw(blade_h)

    # Hang ~520 crisp tapering individual grass blades gracefully down over the soil edge!
    for i in range(520):
        x0 = float(rng.uniform(0, size))
        ui = x0 / float(size)
        base_y = float(
            (0.145
             + 0.042 * math.sin(2.0 * math.pi * ui * 2.0 + 0.4)
             + 0.026 * math.sin(2.0 * math.pi * ui * 5.0 + 1.9)
             + 0.015 * math.sin(2.0 * math.pi * ui * 9.0 + 0.7)) * size
        ) + float(rng.uniform(-45.0, 22.0))
        L = float(rng.uniform(55.0, 155.0))
        W = float(rng.uniform(4.0, 10.5))
        sway = float(rng.uniform(-22.0, 22.0))
        gv = int(rng.integers(126, 212))
        hv = int(rng.integers(175, 245))
        poly = [
            (x0 - W * 0.65, max(0.0, base_y - 12.0)),
            (x0 - W * 0.38 + sway * 0.35, base_y + L * 0.55),
            (x0 + sway, base_y + L),
            (x0 + W * 0.38 + sway * 0.35, base_y + L * 0.55),
            (x0 + W * 0.65, max(0.0, base_y - 12.0)),
        ]
        for sx in (0, -size, size):
            if sx != 0 and not (x0 < 80 or x0 > size - 80):
                continue
            ps = [(p[0] + sx, p[1]) for p in poly]
            dm.polygon(ps, fill=255)
            dl.polygon(ps, fill=gv)
            dh.polygon(ps, fill=hv)

    over_mask = np.asarray(mask_im, dtype=np.uint8) > 127
    # Soft contact shadow right below the hanging grass blades on the soil!
    shadow_blur = np.asarray(mask_im.filter(ImageFilter.GaussianBlur(radius=14.0)), dtype=np.float32) / 255.0
    soil_ao = np.clip(1.0 - 0.36 * shadow_blur * (~over_mask), 0.64, 1.0)
    soil_rgb = np.clip(dirt_rgb.astype(np.float32) * soil_ao[..., None], 0, 255).astype(np.uint8)

    g_lum = np.asarray(blade_l.filter(ImageFilter.GaussianBlur(radius=0.35)), dtype=np.uint8)
    g_gray = np.stack([g_lum, g_lum, g_lum], axis=-1)

    # Bedrock grass_side.png convention: A=255 on grayscale grass (tinted by biome), A=0 on dirt (untinted!)
    rgb_side = np.where(over_mask[..., None], g_gray, soil_rgb)
    a_side = np.where(over_mask, 255, 0).astype(np.uint8)
    rgba_side = np.concatenate([rgb_side, a_side[..., None]], axis=-1)

    # Pre-tinted lush emerald grass_side_carried (opaque RGB for inventory icon!)
    g_tinted = np.stack([
        np.clip(g_lum.astype(np.float32) * 0.54, 0, 255),
        np.clip(g_lum.astype(np.float32) * 0.94, 0, 255),
        np.clip(g_lum.astype(np.float32) * 0.36, 0, 255),
    ], axis=-1).astype(np.uint8)
    carried_rgb = np.where(over_mask[..., None], g_tinted, soil_rgb)

    # Combine MERS & 3D Normal seamlessly (with raised overhanging grass ledge!)
    if dirt_mers.ndim == 3 and dirt_mers.shape[2] == 3:
        d_mers4 = np.concatenate([dirt_mers, np.zeros((size, size, 1), dtype=np.uint8)], axis=-1)
    else:
        d_mers4 = dirt_mers
    mers_side = np.where(over_mask[..., None], gt_mers, d_mers4).astype(np.uint8)

    bh_f = np.asarray(blade_h.filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.float32) / 255.0
    ledge_h = np.where(over_mask, 0.72 + 0.28 * bh_f, 0.20)
    ledge_n = height_to_normal(ledge_h.astype(np.float32), strength=5.0)
    norm_side = np.where(over_mask[..., None], gt_norm, dirt_norm).astype(np.float32)
    # Blend strong 3D drop-ledge normal right along the overhanging grass edge
    edge_zone = (shadow_blur > 0.08) & (shadow_blur < 0.92)
    norm_side = np.where(edge_zone[..., None], 0.55 * norm_side + 0.45 * ledge_n.astype(np.float32), norm_side)
    norm_side = renormalize_normal(np.clip(norm_side, 0, 255).astype(np.uint8))

    return rgba_side, mers_side, norm_side, carried_rgb


def _render_arching_grass_tuft(
    w: int,
    h: int,
    n_blades: int,
    h_range: Tuple[float, float],
    w_range: Tuple[float, float],
    seed: int,
    palette: Optional[List[Tuple[int, int, int]]] = None,
    seed_heads: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Render photorealistic, gracefully arching, razor-sharp tapering grass blades radiating upward
    from a rooted meadow tuft! If palette is None -> strict neutral grayscale (R==G==B) for biome tinting!
    """
    rng = np.random.default_rng(seed)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    alpha = np.zeros((h, w), dtype=np.float32)
    height = np.zeros((h, w), dtype=np.float32)
    sheen = np.zeros((h, w), dtype=np.float32)

    # Sort blades back-to-front so foreground lit blades overlap darker rear blades cleanly!
    blades = []
    for i in range(n_blades):
        depth = i / float(max(1, n_blades - 1))
        # Root cluster across bottom 14%..86% of width
        rx = float(rng.uniform(w * 0.14, w * 0.86))
        rel_x = (rx - w * 0.5) / (w * 0.5)
        bh = float(rng.uniform(h * h_range[0], h * h_range[1]))
        bw = float(rng.uniform(w * w_range[0], w * w_range[1]))
        # Natural graceful outward arch away from tuft center + subtle breeze drift
        arch = rel_x * float(rng.uniform(0.24, 0.52)) * bh + float(rng.uniform(-0.16, 0.22)) * bh
        blades.append((depth, rx, bh, bw, arch))

    # Draw each blade onto a supersampled 2x-clean polygon mask with smooth midrib ridge + root-to-tip gradient!
    for depth, rx, bh, bw, arch in blades:
        n_seg = 14
        ts = np.linspace(0.0, 1.0, n_seg)
        # Quadratic Bezier spine arching gracefully upward from bottom edge (y = h - 1)
        p0x, p0y = rx, float(h - 1)
        p1x, p1y = rx + arch * 0.28, float(h - 1) - bh * 0.58
        p2x, p2y = rx + arch, float(h - 1) - bh

        cx = (1 - ts) ** 2 * p0x + 2 * (1 - ts) * ts * p1x + ts ** 2 * p2x
        cy = (1 - ts) ** 2 * p0y + 2 * (1 - ts) * ts * p1y + ts ** 2 * p2y
        dx = np.gradient(cx)
        dy = np.gradient(cy)
        ln = np.maximum(np.hypot(dx, dy), 1e-4)
        nx, ny = -dy / ln, dx / ln

        # Taper smoothly from strong stem base to razor-sharp pointed tip!
        half_w = bw * 0.5 * np.power(1.0 - ts, 0.78) * (0.85 + 0.25 * np.sin(ts * math.pi))
        half_w[-1] = 0.0

        left_pts = [(float(cx[k] + nx[k] * half_w[k]), float(cy[k] + ny[k] * half_w[k])) for k in range(n_seg)]
        right_pts = [(float(cx[k] - nx[k] * half_w[k]), float(cy[k] - ny[k] * half_w[k])) for k in range(n_seg - 1, -1, -1)]
        poly = left_pts + right_pts

        # Bounding box rasterization for fast high-res synthesis
        xs_p = [p[0] for p in poly]
        ys_p = [p[1] for p in poly]
        x0 = max(0, int(math.floor(min(xs_p))) - 2)
        x1 = min(w, int(math.ceil(max(xs_p))) + 3)
        y0 = max(0, int(math.floor(min(ys_p))) - 2)
        y1 = min(h, int(math.ceil(max(ys_p))) + 3)
        if x1 <= x0 or y1 <= y0:
            continue

        bw_box, bh_box = x1 - x0, y1 - y0
        m_im = Image.new("L", (bw_box, bh_box), 0)
        ImageDraw.Draw(m_im).polygon([(p[0] - x0, p[1] - y0) for p in poly], fill=255)
        m_arr = np.asarray(m_im, dtype=np.float32) / 255.0
        w_m = m_arr > 0.5
        if not np.any(w_m):
            continue

        # Compute per-pixel height along blade (t_prog: 0 at root -> 1 at tip) & midrib distance!
        yy_b, xx_b = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        t_prog = np.clip((float(h - 1) - yy_b) / max(1.0, bh), 0.0, 1.0)
        # Approximate spine X at this Y to sculpt central midrib highlight & 3D V-groove!
        spine_x = (1 - t_prog) ** 2 * p0x + 2 * (1 - t_prog) * t_prog * p1x + t_prog ** 2 * p2x
        loc_hw = np.maximum(bw * 0.5 * np.power(1.0 - t_prog, 0.78), 1.5)
        u_dist = np.clip(np.abs(xx_b - spine_x) / loc_hw, 0.0, 1.0)
        midrib = np.exp(-((u_dist / 0.24) ** 2))
        cross_dome = np.clip(1.0 - u_dist * u_dist, 0.0, 1.0)

        # Realistic botanical shading: darker AO near roots, vibrant luminous sunlit tips + midrib!
        shade = (0.48 + 0.52 * np.power(t_prog, 0.65)) * (0.72 + 0.34 * depth) * (0.86 + 0.16 * cross_dome + 0.12 * midrib)
        shade = np.clip(shade, 0.28, 1.24)

        if palette is None:
            base_g = float(rng.uniform(158.0, 212.0))
            col = np.array([base_g, base_g, base_g], dtype=np.float32)
        else:
            c_pick = palette[int(rng.integers(0, len(palette)))]
            col = np.array(c_pick, dtype=np.float32) * float(rng.uniform(0.90, 1.12))

        patch = rgb[y0:y1, x0:x1]
        patch[w_m] = np.clip(col[None, :] * shade[w_m, None], 22.0, 246.0)
        rgb[y0:y1, x0:x1] = patch

        pa = alpha[y0:y1, x0:x1]
        pa[w_m] = 1.0
        alpha[y0:y1, x0:x1] = pa

        ph = height[y0:y1, x0:x1]
        ph[w_m] = np.clip(0.22 + 0.52 * depth + 0.18 * cross_dome + 0.08 * midrib, 0.0, 1.0)[w_m]
        height[y0:y1, x0:x1] = ph

        ps = sheen[y0:y1, x0:x1]
        ps[w_m] = np.clip(0.32 + 0.56 * t_prog + 0.12 * midrib, 0.0, 1.0)[w_m]
        sheen[y0:y1, x0:x1] = ps

        # Optional delicate golden seed heads on dry grass tips!
        if seed_heads and rng.random() < 0.35 and palette is not None:
            for sk in range(4):
                sx = int(p2x - dx[-1] * sk * 1.4 + rng.uniform(-3, 3))
                sy = int(p2y - dy[-1] * sk * 1.4 + rng.uniform(-2, 2))
                sr = max(2, int(w * 0.008))
                if 2 <= sx < w - 2 and 2 <= sy < h - 2:
                    yy_s, xx_s = np.mgrid[max(0, sy - sr):min(h, sy + sr + 1), max(0, sx - sr):min(w, sx + sr + 1)]
                    sm = ((xx_s - sx) ** 2 + (yy_s - sy) ** 2) <= sr * sr
                    sc = np.array([232.0, 206.0, 134.0], dtype=np.float32)
                    rgb[yy_s[sm], xx_s[sm]] = sc
                    alpha[yy_s[sm], xx_s[sm]] = 1.0
                    height[yy_s[sm], xx_s[sm]] = 0.88

    a_u8 = np.where(alpha > 0.5, 255, 0).astype(np.uint8)
    rgba = np.concatenate([np.clip(np.round(rgb), 0, 255).astype(np.uint8), a_u8[..., None]], axis=-1)
    rgba = _bleed_rgb(rgba, passes=5)
    if palette is None:
        g_fin = rgba[..., 0]
        rgba[..., 1] = g_fin
        rgba[..., 2] = g_fin

    normal = height_to_normal(height, strength=4.8)
    # Type 5 Botanical Cuticle Specular + SSS
    rough = np.clip(0.68 - 0.36 * sheen, 0.24, 0.78).astype(np.float32)
    sss = np.where(a_u8 > 128, 0.88, 0.0).astype(np.float32)
    mers = pack_mer(np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32), rough, sss)
    return rgba, mers, normal


def _render_pinnate_fern(w: int, h: int, n_fronds: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Render real botanical pinnate woodland fern fronds (central stem + dozens of crisp paired
    leaflets fanning outward, strict neutral grayscale R==G==B + crisp alpha)!
    """
    rng = np.random.default_rng(seed)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    alpha = np.zeros((h, w), dtype=np.float32)
    height = np.zeros((h, w), dtype=np.float32)

    # Pre-bake a crisp elliptical leaflet stamp
    lsz = max(24, int(w * 0.09))
    yy, xx = np.mgrid[0:lsz, 0:lsz].astype(np.float32)
    u = (xx / (lsz - 1)) * 2.0 - 1.0
    v = (yy / (lsz - 1)) * 2.0 - 1.0
    env = np.clip((1.0 - v * v) * (0.88 + 0.20 * v), 0.0, 1.2)
    edge = np.abs(u) / np.maximum(env * 0.42, 1e-4)
    l_mask = smoothstep(1.02, 0.80, edge) * smoothstep(-1.0, -0.84, v) * smoothstep(1.0, 0.82, v)
    l_dome = (0.40 + 0.60 * np.clip(1.0 - edge * edge, 0.0, 1.0)) * l_mask

    angles = np.linspace(-0.78, 0.78, n_fronds)
    for idx, base_ang in enumerate(angles):
        depth = 0.25 + 0.75 * (1.0 - abs(base_ang) / 0.85)
        ang = float(base_ang + rng.uniform(-0.07, 0.07))
        flen = float(h * (0.86 - 0.18 * abs(base_ang)) * rng.uniform(0.92, 1.02))
        rx = w * 0.5 + math.sin(ang) * w * 0.06
        p0x, p0y = rx, float(h - 1)
        p1x, p1y = rx + math.sin(ang) * flen * 0.48, float(h - 1) - math.cos(ang) * flen * 0.62
        p2x, p2y = rx + math.sin(ang) * flen * 1.05, float(h - 1) - math.cos(ang) * flen

        # Draw central frond rachis stem
        stem_im = Image.new("L", (w, h), 0)
        sd = ImageDraw.Draw(stem_im)
        pts = []
        for s in np.linspace(0.0, 0.96, 16):
            sx = (1 - s) ** 2 * p0x + 2 * (1 - s) * s * p1x + s ** 2 * p2x
            sy = (1 - s) ** 2 * p0y + 2 * (1 - s) * s * p1y + s ** 2 * p2y
            pts.append((sx, sy))
        sd.line(pts, fill=255, width=max(3, int(w * 0.012)))
        sm = np.asarray(stem_im) > 128
        stem_g = 112.0 + 38.0 * depth
        rgb[sm] = stem_g
        alpha[sm] = 1.0
        height[sm] = 0.35 + 0.30 * depth

        # Place paired pinnae leaflets along both sides of the frond!
        n_pairs = 11
        for k in range(n_pairs):
            t = 0.14 + 0.80 * (k / float(n_pairs - 1))
            sx = (1 - t) ** 2 * p0x + 2 * (1 - t) * t * p1x + t ** 2 * p2x
            sy = (1 - t) ** 2 * p0y + 2 * (1 - t) * t * p1y + t ** 2 * p2y
            tx = 2 * (1 - t) * (p1x - p0x) + 2 * t * (p2x - p1x)
            ty = 2 * (1 - t) * (p1y - p0y) + 2 * t * (p2y - p1y)
            tang = math.degrees(math.atan2(tx, -ty))
            # Taper leaflet size toward tip & very bottom
            sc = (1.15 - 0.80 * t) * (0.65 + 0.45 * min(1.0, t * 4.0)) * (w / 512.0) * 1.85
            nsz = max(14, int(lsz * sc))
            for side in (-1, 1):
                lang = -(tang + side * (58.0 - 16.0 * t))
                m_rot = np.asarray(Image.fromarray((l_mask * 255).astype(np.uint8)).resize((nsz, nsz), Image.Resampling.BILINEAR).rotate(lang, expand=True, resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                h_rot = np.asarray(Image.fromarray((l_dome * 255).astype(np.uint8)).resize((nsz, nsz), Image.Resampling.BILINEAR).rotate(lang, expand=True, resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                bh_r, bw_r = m_rot.shape
                off_rad = math.radians(tang + side * 66.0)
                lx = int(sx + math.sin(off_rad) * nsz * 0.44)
                ly = int(sy - math.cos(off_rad) * nsz * 0.44)
                y0, x0 = ly - bh_r // 2, lx - bw_r // 2
                sy0, sy1 = max(0, y0), min(h, y0 + bh_r)
                sx0, sx1 = max(0, x0), min(w, x0 + bw_r)
                if sy1 <= sy0 or sx1 <= sx0:
                    continue
                ms = m_rot[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] > 0.44
                if not np.any(ms):
                    continue
                hs = h_rot[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
                g_val = np.clip((118.0 + 78.0 * t) * (0.72 + 0.34 * depth) * (0.82 + 0.28 * hs), 68.0, 238.0)
                patch = rgb[sy0:sy1, sx0:sx1]
                patch[ms] = g_val[ms, None]
                rgb[sy0:sy1, sx0:sx1] = patch
                pa = alpha[sy0:sy1, sx0:sx1]
                pa[ms] = 1.0
                alpha[sy0:sy1, sx0:sx1] = pa
                ph = height[sy0:sy1, sx0:sx1]
                ph[ms] = np.clip(0.32 + 0.42 * depth + 0.26 * hs[ms], 0.0, 1.0)
                height[sy0:sy1, sx0:sx1] = ph

    a_u8 = np.where(alpha > 0.5, 255, 0).astype(np.uint8)
    rgba = np.concatenate([np.clip(np.round(rgb), 0, 255).astype(np.uint8), a_u8[..., None]], axis=-1)
    rgba = _bleed_rgb(rgba, passes=5)
    g_fin = rgba[..., 0]
    rgba[..., 1] = g_fin
    rgba[..., 2] = g_fin

    normal = height_to_normal(height, strength=4.6)
    rough = np.clip(0.62 - 0.26 * height, 0.28, 0.76).astype(np.float32)
    sss = np.where(a_u8 > 128, 0.86, 0.0).astype(np.float32)
    mers = pack_mer(np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32), rough, sss)
    return rgba, mers, normal


def _tint_carried_rgba(gray_rgba: np.ndarray, rgb_mul: Tuple[float, float, float]) -> np.ndarray:
    out = gray_rgba.copy()
    for ch, m in enumerate(rgb_mul):
        out[..., ch] = np.clip(out[..., ch].astype(np.float32) * m, 0, 255).astype(np.uint8)
    return out


def install_photorealistic_grass_suite(stage_root: Path, smooth_sub: Optional[Path] = None) -> None:
    """Install ALL v3.4 photorealistic grass terrain & standing grass/fern PBR sets into root + smooth_64x."""
    blk = stage_root / "textures/blocks"
    sm_blk = (smooth_sub / "textures/blocks") if (smooth_sub and smooth_sub.exists()) else None

    def _put(stem: str, alb: np.ndarray, mers: np.ndarray, norm: np.ndarray, sm_sz: int = 64) -> None:
        _save_png(alb, blk / f"{stem}.png")
        _save_png(mers, blk / f"{stem}_mers.png")
        _save_png(norm, blk / f"{stem}_normal.png")
        if sm_blk is not None:
            is_gray = (alb.ndim == 3 and alb.shape[2] >= 3 and int(np.max(alb[..., :3].max(axis=2) - alb[..., :3].min(axis=2))) == 0)
            sm_a = _resize_array(alb, sm_sz, sm_sz, unsharp=(0.7, 90, 2)).copy()
            if is_gray:
                sm_a[..., 1] = sm_a[..., 0]
                sm_a[..., 2] = sm_a[..., 0]
            _save_png(sm_a, sm_blk / f"{stem}.png")
            _save_png(_resize_array(mers, sm_sz, sm_sz, is_mer=True), sm_blk / f"{stem}_mers.png")
            _save_png(renormalize_normal(_resize_array(norm, sm_sz, sm_sz, is_normal=True)), sm_blk / f"{stem}_normal.png")

    # 1. Velvety 1024x1024 grass_top + grass_carried
    gt_alb, gt_mers, gt_norm = generate_velvety_grass_top(1024)
    _put("grass_top", gt_alb, gt_mers, gt_norm)
    gc_rgb = np.stack([
        np.clip(gt_alb[..., 0].astype(np.float32) * 0.54, 0, 255),
        np.clip(gt_alb[..., 0].astype(np.float32) * 0.94, 0, 255),
        np.clip(gt_alb[..., 0].astype(np.float32) * 0.36, 0, 255),
    ], axis=-1).astype(np.uint8)
    _put("grass_carried", gc_rgb, gt_mers, gt_norm)

    # 2. Natural draping 1024x1024 grass_side + grass_side_carried
    dirt_rgb = np.asarray(Image.open(blk / "dirt.png").convert("RGB"))
    dirt_mer_path = (blk / "dirt_mer.png") if (blk / "dirt_mer.png").exists() else (blk / "dirt_mers.png")
    dirt_mers = np.asarray(Image.open(dirt_mer_path))
    dirt_norm = np.asarray(Image.open(blk / "dirt_normal.png"))
    gs_rgba, gs_mers, gs_norm, gs_carried = generate_natural_grass_side(
        dirt_rgb, dirt_mers, dirt_norm, gt_alb, gt_mers, gt_norm
    )
    _put("grass_side", gs_rgba, gs_mers, gs_norm)
    _put("grass_side_carried", gs_carried, gs_mers, gs_norm)

    # 3. Standing Grass Plants (1024x1024 razor-sharp arching botanical blades!)
    tg_alb, tg_mers, tg_norm = _render_arching_grass_tuft(
        1024, 1024, n_blades=42, h_range=(0.36, 0.88), w_range=(0.022, 0.046), seed=3451, palette=None
    )
    _put("tallgrass", tg_alb, tg_mers, tg_norm)
    _put("tallgrass_carried", _tint_carried_rgba(tg_alb, (0.55, 0.94, 0.36)), tg_mers, tg_norm)

    # Seamless 2-block tall double grass (synthesized on continuous 1024x2048 canvas -> split bottom & top!)
    dg_alb, dg_mers, dg_norm = _render_arching_grass_tuft(
        1024, 2048, n_blades=48, h_range=(0.56, 0.94), w_range=(0.020, 0.044), seed=3455, palette=None
    )
    _put("double_plant_grass_top", dg_alb[:1024], dg_mers[:1024], dg_norm[:1024])
    _put("double_plant_grass_bottom", dg_alb[1024:], dg_mers[1024:], dg_norm[1024:])
    _put("double_plant_grass_carried", _tint_carried_rgba(tg_alb, (0.52, 0.92, 0.34)), tg_mers, tg_norm)

    # 4. Feathery Pinnate Ferns (512x512 single + seamless 2-block tall fern!)
    fn_alb, fn_mers, fn_norm = _render_pinnate_fern(512, 512, n_fronds=7, seed=3461)
    _put("fern", fn_alb, fn_mers, fn_norm)
    _put("fern_carried", _tint_carried_rgba(fn_alb, (0.48, 0.88, 0.36)), fn_mers, fn_norm)

    dfn_alb, dfn_mers, dfn_norm = _render_pinnate_fern(512, 1024, n_fronds=9, seed=3465)
    _put("double_plant_fern_top", dfn_alb[:512], dfn_mers[:512], dfn_norm[:512])
    _put("double_plant_fern_bottom", dfn_alb[512:], dfn_mers[512:], dfn_norm[512:])
    _put("double_plant_fern_carried", _tint_carried_rgba(fn_alb, (0.48, 0.88, 0.36)), fn_mers, fn_norm)

    # 5. Spring to Life Dry Grass (512x512 golden-wheat / autumn straw arching stalks!)
    dry_pal = [(204, 166, 86), (186, 144, 68), (220, 186, 104), (168, 126, 58), (212, 174, 92)]
    sdg_alb, sdg_mers, sdg_norm = _render_arching_grass_tuft(
        512, 512, n_blades=30, h_range=(0.24, 0.56), w_range=(0.018, 0.036), seed=3471, palette=dry_pal, seed_heads=True
    )
    tdg_alb, tdg_mers, tdg_norm = _render_arching_grass_tuft(
        512, 512, n_blades=36, h_range=(0.48, 0.90), w_range=(0.018, 0.038), seed=3475, palette=dry_pal, seed_heads=True
    )
    _put("short_dry_grass", sdg_alb, sdg_mers, sdg_norm)
    _put("tall_dry_grass", tdg_alb, tdg_mers, tdg_norm)


# ---------------------------------------------------------------------------
# 2. NON-REPETITIVE MULTI-SCALE OPTICAL UNDERWATER CAUSTICS (256x8192, 32f)
# ---------------------------------------------------------------------------

def generate_organic_multiscale_caustics(frame_w: int = 256, n_frames: int = 32) -> Image.Image:
    """
    Non-repetitive, natural, multi-scale optical sunlight caustics with soft filmic peak roll-off
    (ZERO repeating bright X-knots!) and subtle RGB chromatic dispersion.
    Designed to pair with caustics.scale = 0.14 (~7x7 blocks = 49 sq blocks per tile!) so
    underwater sunlight across riverbeds and ocean floors looks completely organic and never tiled!
    """
    u = np.linspace(0.0, 2.0 * math.pi, frame_w, endpoint=False, dtype=np.float32)
    U, V = np.meshgrid(u, u)

    # 18 balanced, non-collinear wave vectors across 3 distinct spatial octaves (k=2..10).
    # Omitting any single giant k=1 hotspot prevents a repeating bright star-knot when tiled!
    wave_bank = [
        # Broad ocean swell pools (varied angles, non-orthogonal!)
        (2,  1,  1, 0.35, 0.30),
        (-1, 2, -1, 1.92, 0.29),
        (2, -2,  1, 3.48, 0.24),
        (3,  0, -1, 5.10, 0.23),
        (0,  3,  1, 2.65, 0.22),
        # Asymmetric medium water-lens veins (irregular pool sizes!)
        (3,  2,  1, 0.88, 0.19),
        (-2, 3, -1, 4.15, 0.19),
        (4, -1,  2, 2.05, 0.16),
        (-1,-4, -2, 5.55, 0.16),
        (4,  2, -2, 1.25, 0.14),
        (-3,-3,  1, 3.72, 0.15),
        (2, -4,  2, 0.44, 0.14),
        # Delicate shimmering surface-ripple lace
        (5,  1,  2, 2.95, 0.10),
        (-2, 5, -2, 4.78, 0.10),
        (5, -3,  3, 1.62, 0.085),
        (-4,-5, -3, 3.22, 0.085),
        (6,  3,  3, 0.18, 0.068),
        (-5, 6, -3, 5.85, 0.062),
    ]
    phase_xy = [kx * U + ky * V + ph for kx, ky, _, ph, _ in wave_bank]

    # Gentle organic multi-frequency brightness cloud (0.45..1.18) so pools vary naturally without a dark grid
    cloud_waves = [
        (1,  2,  1, 0.70, 0.22),
        (-2, 1, -1, 2.85, 0.20),
        (2, -1,  1, 4.55, 0.16),
        (3,  1, -1, 1.40, 0.12),
    ]
    cloud_xy = [kx * U + ky * V + ph for kx, ky, _, ph, _ in cloud_waves]

    yy_i = np.arange(frame_w, dtype=np.float32)
    xx_i = np.arange(frame_w, dtype=np.float32)
    XX, YY = np.meshgrid(xx_i, yy_i)

    strip = np.zeros((frame_w * n_frames, frame_w, 3), dtype=np.uint8)

    for f in range(n_frames):
        tau = 2.0 * math.pi * (f / float(n_frames))
        gx = np.zeros((frame_w, frame_w), dtype=np.float32)
        gy = np.zeros((frame_w, frame_w), dtype=np.float32)
        for (kx, ky, wt, _, amp), pxy in zip(wave_bank, phase_xy):
            c = np.cos(pxy + wt * tau) * amp
            gx += -kx * c
            gy += -ky * c

        env = np.zeros((frame_w, frame_w), dtype=np.float32)
        for (_, _, wt, _, amp), pxy in zip(cloud_waves, cloud_xy):
            env += np.sin(pxy + wt * tau) * amp
        env_mod = np.clip(0.86 + 0.34 * env, 0.42, 1.22)

        # Trace 3 slightly dispersed refractive wavelengths (warm gold R, aqua G, cyan B)
        ch_out = []
        for focal in (2.55, 2.75, 2.98):
            sx = (XX + gx * focal) % frame_w
            sy = (YY + gy * focal) % frame_w
            x0 = np.floor(sx).astype(np.int32)
            y0 = np.floor(sy).astype(np.int32)
            fx = sx - x0
            fy = sy - y0
            x1 = (x0 + 1) % frame_w
            y1 = (y0 + 1) % frame_w

            acc = np.zeros((frame_w, frame_w), dtype=np.float32)
            np.add.at(acc, (y0, x0), (1.0 - fx) * (1.0 - fy))
            np.add.at(acc, (y0, x1), fx * (1.0 - fy))
            np.add.at(acc, (y1, x0), (1.0 - fx) * fy)
            np.add.at(acc, (y1, x1), fx * fy)

            # Silky optical blur (radius=1.2 removes micro-stepping!) + soft Reinhard peak roll-off
            acc_s = np.asarray(
                Image.fromarray(np.clip(acc * 46.0, 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=1.2)),
                dtype=np.float32,
            ) / 46.0
            # Keep soft sunlit water fill (base ~0.04) + smooth luminous refracted ribbons!
            raw_v = np.maximum(0.0, acc_s - 0.80) * 1.25
            soft_v = (raw_v / (1.0 + 0.90 * raw_v)) * 1.66
            val = np.clip((0.03 + np.power(soft_v, 1.15)) * env_mod, 0.0, 1.0)
            ch_out.append(val)

        r = np.clip(ch_out[0] * 248.0, 0, 255)
        g = np.clip(ch_out[1] * 255.0, 0, 255)
        b = np.clip(ch_out[2] * 246.0, 0, 255)
        strip[f * frame_w : (f + 1) * frame_w] = np.stack([r, g, b], axis=-1).astype(np.uint8)

    return Image.fromarray(strip, mode="RGB")


# ---------------------------------------------------------------------------
# 3. 5-TYPE REALISTIC PBR REFLECTION ENGINE (Vibrant Visuals SSR + IBL!)
# ---------------------------------------------------------------------------

# Material classification patterns for 5 unmistakable real-world reflection behaviors:
_TYPE1_MIRROR_METAL = (
    "gold_block", "iron_block", "copper_block", "exposed_copper", "cut_copper",
    "diamond_block", "emerald_block", "netherite_block", "raw_gold_block", "raw_iron_block",
    "raw_copper_block", "anvil", "bell", "iron_bars", "iron_door", "iron_trapdoor",
    "chain", "cauldron", "hopper", "rail", "activator_rail", "detector_rail", "golden_rail",
    "lightning_rod", "heavy_weighted_pressure_plate", "light_weighted_pressure_plate",
    "blast_furnace", "copper_bulb", "copper_grate", "copper_door", "copper_trapdoor",
    "chiseled_copper", "lantern", "soul_lantern", "smithing_table", "stonecutter",
)

_TYPE2_CRYSTAL_GLASS_ICE = (
    "glass", "ice", "amethyst", "beacon", "sea_lantern", "prismarine_bricks",
    "diamond_ore", "emerald_ore", "lapis_ore", "quartz_ore", "gold_ore", "redstone_ore",
    "crystal", "icicle", "glow_lichen", "end_rod", "conduit",
)

_TYPE3_WET_PUDDLE_SHORE = (
    "sand", "gravel", "clay", "mud", "mossy", "prismarine", "obsidian", "crying_obsidian",
    "deepslate", "dripstone", "basalt", "blackstone", "cobblestone", "stonebrick",
    "mangrove_roots", "soul_sand", "soul_soil", "wet_sponge",
)

_TYPE4_HONED_STONE_GLAZE_WOOD = (
    "polished", "glazed_terracotta", "quartz_block", "quartz_pillar", "quartz_bricks",
    "smooth_stone", "smooth_quartz", "smooth_sandstone", "smooth_red_sandstone",
    "calcite", "resin_", "purpur", "planks", "stripped_", "bamboo_mosaic", "bookshelf",
    "barrel", "lectern", "loom", "cartography_table", "fletching_table", "chiseled_",
    "copper_golem", "terracotta", "concrete",
)

_TYPE5_BOTANICAL_DEW_CUTICLE = (
    "leaves", "grass", "fern", "moss", "lily_pad", "vine", "bamboo", "azalea",
    "leaf_litter", "shrub", "bush", "sapling", "kelp", "seagrass", "cactus", "sugar_cane",
)


def _classify_reflection_type(stem: str) -> int:
    s = stem.lower()
    if any(k in s for k in ("water_still", "water_flow", "cauldron_water")):
        return 30  # Ultra-mirror dynamic water!
    if any(k in s for k in _TYPE2_CRYSTAL_GLASS_ICE):
        return 2
    if any(k in s for k in _TYPE1_MIRROR_METAL):
        return 1
    if any(k in s for k in _TYPE4_HONED_STONE_GLAZE_WOOD):
        return 4
    if any(k in s for k in _TYPE3_WET_PUDDLE_SHORE):
        return 3
    if any(k in s for k in _TYPE5_BOTANICAL_DEW_CUTICLE):
        return 5
    return 0


def _enhance_mers_for_reflection_type(
    mers_arr: np.ndarray,
    alb_arr: np.ndarray,
    rtype: int,
    stem: str,
    seed: int,
) -> np.ndarray:
    """
    Apply physically calibrated, spatially-varied PBR Metalness & Roughness maps for each of the
    5 realistic reflection types — PRESERVING existing emissive (G) and SSS (A) channels!
    """
    h, w = mers_arr.shape[:2]
    has_a = mers_arr.ndim == 3 and mers_arr.shape[2] == 4
    metal = mers_arr[..., 0].astype(np.float32) / 255.0
    emis = mers_arr[..., 1].astype(np.float32) / 255.0
    rough = mers_arr[..., 2].astype(np.float32) / 255.0
    sss = (mers_arr[..., 3].astype(np.float32) / 255.0) if has_a else np.zeros((h, w), dtype=np.float32)

    # Luminance from albedo (matching size if needed)
    if alb_arr.shape[:2] != (h, w):
        alb_r = np.asarray(Image.fromarray(alb_arr[..., :3]).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    else:
        alb_r = alb_arr[..., :3].astype(np.float32)
    lum = (0.299 * alb_r[..., 0] + 0.587 * alb_r[..., 1] + 0.114 * alb_r[..., 2]) / 255.0
    is_ore = "_ore" in stem.lower()

    # Fast spatial micro-variation (period scaled cleanly for flipbooks & squares!)
    per_x = min(max(4, w // 32), 16)
    per_y = min(max(4, h // 32), 16)
    if rtype == 30:
        # Ultra-mirror water (SSR + sky/sun specular ribbons!)
        rough = np.clip(rough * 0.55, 0.015, 0.045)
        metal = np.zeros_like(metal)

    elif rtype == 1:
        # TYPE 1: Mirror & Brushed Colored Metallic Reflections (Gold, Iron, Copper, Netherite, Lanterns)
        brush = normalize01(fbm((h, w), period=(per_x * 2, max(2, per_y // 2)), octaves=3, seed=seed))
        # Preserve dark recessed seams/grooves as rougher, flat metal faces as mirror-polished!
        face_mask = smoothstep(0.18, 0.42, lum)
        is_weathered = any(k in stem.lower() for k in ("oxidized", "weathered", "raw_", "anvil", "cauldron"))
        if is_weathered:
            metal = np.maximum(metal, 0.72 + 0.22 * face_mask)
            rough = np.clip(0.20 + 0.24 * (1.0 - face_mask) + 0.10 * (brush - 0.5), 0.14, 0.62)
        else:
            metal = np.maximum(metal, 0.88 + 0.12 * face_mask)
            rough = np.clip(0.06 + 0.16 * (1.0 - face_mask) + 0.08 * (brush - 0.5), 0.04, 0.36)

    elif rtype == 2:
        # TYPE 2: Crystal, Glass & Glacial Ice Crisp Fresnel Reflections
        if is_ore:
            # ONLY make the shiny gem/metal crystal veins ultra-reflective — keep surrounding stone matte!
            sat = (alb_r.max(axis=2) - alb_r.min(axis=2)) / 255.0
            gem_mask = smoothstep(0.16, 0.38, sat) * smoothstep(0.28, 0.55, lum)
            if "gold_ore" in stem.lower() or "iron_ore" in stem.lower() or "copper_ore" in stem.lower():
                metal = np.maximum(metal, gem_mask * 0.92)
            rough = np.where(gem_mask > 0.25, np.clip(0.06 + 0.12 * (1.0 - gem_mask), 0.04, 0.22), np.clip(rough, 0.55, 0.88))
        else:
            # Glass, Ice, Packed Ice, Blue Ice, Brittle Ice, Amethyst, Ice Crystal
            frost = normalize01(fbm((h, w), period=(per_x, per_y), octaves=3, seed=seed))
            rough = np.clip(0.03 + 0.09 * frost + 0.14 * np.maximum(0.0, rough - 0.35), 0.025, 0.28)
            sss = np.maximum(sss, 0.62)

    elif rtype == 3:
        # TYPE 3: Spatially Varied Wet-Puddle Shoreline & Damp Cave Stone Reflections!
        # Organic large damp patches (R=0.07..0.16 mirror wet sheen!) next to natural dry matte rock/sand (R=0.68..0.86)!
        puddle_field = normalize01(domain_warp_fbm((h, w), period=(max(3, per_x // 2), max(3, per_y // 2)), octaves=4, warp_period=max(3, per_x // 2), warp_amp=0.07, seed=seed))
        if any(k in stem.lower() for k in ("obsidian", "prismarine", "mud", "wet_sponge")):
            wet_mask = smoothstep(0.32, 0.62, puddle_field)
            dry_r = np.clip(rough, 0.42, 0.72)
            wet_r = 0.06 + 0.06 * (1.0 - lum)
        elif any(k in stem.lower() for k in ("sand", "gravel", "clay")):
            # Subtle damp coastal sand sheen pockets (keeps desert sand natural while reflecting grazing sun!)
            wet_mask = smoothstep(0.54, 0.78, puddle_field) * 0.78
            dry_r = np.clip(rough, 0.68, 0.88)
            wet_r = 0.12 + 0.08 * (1.0 - lum)
        else:
            # Damp mossy stone, deepslate, basalt, blackstone, dripstone, cobblestone!
            wet_mask = smoothstep(0.44, 0.72, puddle_field)
            dry_r = np.clip(rough, 0.58, 0.86)
            wet_r = 0.08 + 0.07 * (1.0 - lum)
        rough = np.clip(dry_r * (1.0 - wet_mask) + wet_r * wet_mask, 0.05, 0.90)

    elif rtype == 4:
        # TYPE 4: Honed Architectural Stone, Ceramic Glaze & Satin Wood-Grain Reflections!
        is_wood = any(k in stem.lower() for k in ("planks", "stripped_", "bamboo_mosaic", "bookshelf", "barrel", "lectern", "loom", "table"))
        is_glaze = any(k in stem.lower() for k in ("glazed", "quartz", "polished", "resin_", "calcite", "smooth_"))
        face_mask = smoothstep(0.20, 0.45, lum)
        if is_glaze:
            # Glossy ceramic glaze / honed marble floors (vivid soft SSR reflections, matte mortar grooves!)
            micro = normalize01(fbm((h, w), period=(per_x * 2, per_y * 2), octaves=3, seed=seed))
            rough = np.clip(0.11 + 0.10 * micro + 0.52 * (1.0 - face_mask), 0.09, 0.76)
        elif is_wood:
            # Satin lacquered wood grain sheen (warm specular along raised fibers, matte in plank gaps!)
            grain = normalize01(fbm((h, w), period=(per_x * 3, max(2, per_y // 2)), octaves=3, seed=seed))
            rough = np.clip(0.30 + 0.22 * grain + 0.36 * (1.0 - face_mask), 0.24, 0.86)
        else:
            # Subtle architectural concrete / terracotta satin polish
            micro = normalize01(fbm((h, w), period=(per_x, per_y), octaves=3, seed=seed))
            rough = np.clip(0.28 + 0.18 * micro + 0.34 * (1.0 - face_mask), 0.22, 0.82)

    elif rtype == 5:
        # TYPE 5: Botanical Waxy Leaf Cuticle & Morning Dewdrop Specular Sheen!
        dew = smoothstep(0.84, 0.95, normalize01(fbm((h, w), period=(max(6, per_x * 3), max(6, per_y * 3)), octaves=3, seed=seed)))
        crest = smoothstep(0.35, 0.75, lum)
        rough = np.clip(0.68 - 0.30 * crest - 0.26 * dew, 0.16, 0.82)
        sss = np.maximum(sss, 0.65)

    out = pack_mer(metal, emis, rough, sss)
    return out if has_a else out[..., :3]


def apply_5type_reflections_pass(stage_root: Path, smooth_sub: Optional[Path] = None) -> Dict[str, int]:
    """
    Upgrade MERS maps across ALL matching block textures in root (and smooth_64x!) with our
    5 physically distinct realistic reflection types so Vibrant Visuals SSR + IBL + Sun Specular
    shines realistically on metals, crystals/ice, water/wet-puddles, honed stone/wood, and foliage!
    """
    stats = {
        "type1_mirror_metal": 0,
        "type2_crystal_glass_ice": 0,
        "type3_water_and_wet_puddle": 0,
        "type4_honed_stone_glaze_wood": 0,
        "type5_botanical_dew_cuticle": 0,
    }
    key_by_rt = {
        1: "type1_mirror_metal",
        2: "type2_crystal_glass_ice",
        3: "type3_water_and_wet_puddle",
        30: "type3_water_and_wet_puddle",
        4: "type4_honed_stone_glaze_wood",
        5: "type5_botanical_dew_cuticle",
    }

    blk = stage_root / "textures/blocks"
    sm_blk = (smooth_sub / "textures/blocks") if (smooth_sub and smooth_sub.exists()) else None
    import json

    jobs: List[Tuple[int, Path, Path, Optional[Path], int, str]] = []
    for idx, ts_p in enumerate(sorted(blk.glob("*.texture_set.json"))):
        stem = ts_p.name.replace(".texture_set.json", "")
        rt = _classify_reflection_type(stem)
        if rt == 0:
            continue
        ts = json.loads(ts_p.read_text(encoding="utf-8")).get("minecraft:texture_set", {})
        c_name = ts.get("color")
        m_name = ts.get("metalness_emissive_roughness_subsurface") or ts.get("metalness_emissive_roughness")
        if not isinstance(c_name, str) or not isinstance(m_name, str):
            continue
        alb_p = blk / f"{c_name}.png"
        mer_p = blk / f"{m_name}.png"
        if not (alb_p.exists() and mer_p.exists()):
            continue
        sm_mer_p = (sm_blk / f"{m_name}.png") if (sm_blk is not None and (sm_blk / f"{m_name}.png").exists()) else None
        jobs.append((idx, alb_p, mer_p, sm_mer_p, rt, stem))
        stats[key_by_rt[rt]] += 1

    def _run(job: Tuple[int, Path, Path, Optional[Path], int, str]) -> None:
        idx, alb_p, mer_p, sm_mer_p, rt, stem = job
        alb_arr = np.asarray(Image.open(alb_p))
        mer_arr = np.asarray(Image.open(mer_p))
        new_mer = _enhance_mers_for_reflection_type(mer_arr, alb_arr, rt, stem, seed=34000 + idx * 7)
        _save_png(new_mer, mer_p)
        if sm_mer_p is not None:
            sm_h, sm_w = Image.open(sm_mer_p).size[1], Image.open(sm_mer_p).size[0]
            is_fb = sm_h > sm_w and (sm_h % sm_w == 0)
            n_f = (sm_h // sm_w) if is_fb else 1
            sm_new = _resize_array(new_mer, sm_h, sm_w, is_flipbook=is_fb, n_frames=n_f, is_mer=True)
            _save_png(sm_new, sm_mer_p)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_run, jobs))

    return stats
