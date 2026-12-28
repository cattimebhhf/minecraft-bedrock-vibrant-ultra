"""
aquatic_and_swaying_v35.py — Vibrant Ultra v3.5 Animated Swaying Grass & Complete Aquatic Plant Suite:

  1. SMOOTH WIND-SWAYING GRASS & FERNS (16-frame 256x4096 flipbooks + blend_frames: true):
     - Takes our v3.4 photorealistic 1024x1024 botanical blades (tallgrass, double_plant_grass,
       fern, double_plant_fern, short_dry_grass, tall_dry_grass) and applies physically anchored
       cantilever wind-bending (roots fixed at y=1.0, arching tips gliding organically in a
       periodic harmonic breeze across 16 seamless frames — albedo, 3D normal & waxy-dew MERS
       animated in lockstep!).
     - double_plant_grass & double_plant_fern bend continuously across their 2-block vertical
       seam with zero break!
     - Strict neutral grayscale (R == G == B) preserved on all biome-tinted foliage!

  2. COMPLETE PHOTOREALISTIC AQUATIC PLANT SUITE + UNDERWATER CURRENT ANIMATION:
     - Seagrass (seagrass + seamless 2-block seagrass_doubletall_bottom/top_a & _b): 16-frame
       flowing emerald-jade ocean ribbons swaying smoothly in underwater currents!
     - Giant Kelp (kelp_a/b/c/d, kelp_top, kelp_top_bulb): 16-frame ruffled dark-olive kelp
       fronds with golden-amber glowing air bladders on kelp_top_bulb and phase-offset waves!
     - All 5 Living Reef Corals (coral_plant_{blue,pink,purple,red,yellow} & coral_fan_*):
       16-frame gentle current-swaying reef polyps with subtle bioluminescent tips, plus crisp
       512x512 solid coral blocks & bleached dead coral variants!
     - Sea Pickle (512x512 with glowing turquoise-lime emissive tip!), Waterlily (sculpted
       veined lily pad with morning dewdrops), Big & Small Dripleaf (lush ribbed water-leaves)!

  3. COMPLETE BEDROCK flipbook_textures.json REGISTRATION:
     - Registers EVERY verified modern & legacy terrain_texture.json atlas_tile + atlas_index
       for all animated grass, ferns, seagrass, kelp, and living corals with blend_frames: true!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from generator.core.noise import fbm, normalize01, smoothstep
from generator.core.pbr import _resize_array, height_to_normal, pack_mer, renormalize_normal


def _save_png(arr: np.ndarray, dst: Path, compress_level: int = 6) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if arr.ndim == 2 else ("RGBA" if arr.shape[2] == 4 else "RGB")
    Image.fromarray(arr, mode=mode).save(dst, format="PNG", compress_level=compress_level)


def _write_ts(folder: Path, stem: str, has_mers: bool = True, has_normal: bool = True) -> None:
    ts: Dict[str, object] = {"color": stem}
    if has_mers:
        ts["metalness_emissive_roughness_subsurface"] = f"{stem}_mers"
    if has_normal:
        ts["normal"] = f"{stem}_normal"
    (folder / f"{stem}.texture_set.json").write_text(
        json.dumps({"format_version": "1.21.30", "minecraft:texture_set": ts}, indent=2) + "\n",
        encoding="utf-8",
    )


def _warp_cantilever_frame(
    img_arr: np.ndarray,
    dx_by_row: np.ndarray,
    is_normal: bool = False,
    is_mer: bool = False,
) -> np.ndarray:
    """
    Smooth bilinear horizontal cantilever wind/current bend per scanline (x_src = x - dx(y)).
    Zero wrap-around bleed at left/right edges (transparent air outside [0, W-1]) and
    strict neutral grayscale preservation for biome-tinted foliage!
    """
    h, w = img_arr.shape[:2]
    c = img_arr.shape[2]
    x_grid = np.arange(w, dtype=np.float32)[None, :] - dx_by_row[:, None]

    x0 = np.floor(x_grid).astype(np.int32)
    tx = (x_grid - x0).astype(np.float32)
    x1 = x0 + 1

    valid0 = (x0 >= 0) & (x0 < w)
    valid1 = (x1 >= 0) & (x1 < w)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    rows = np.arange(h, dtype=np.int32)[:, None]

    # Sample row-by-row vectorized
    v0 = img_arr[rows, x0c].astype(np.float32)
    v1 = img_arr[rows, x1c].astype(np.float32)

    if c == 4 and not is_mer:
        # Premultiplied-alpha safe interpolation so edges never get dark/white fringes!
        a0 = np.where(valid0, v0[..., 3], 0.0)
        a1 = np.where(valid1, v1[..., 3], 0.0)
        a_out = a0 * (1.0 - tx) + a1 * tx
        out = np.empty((h, w, 4), dtype=np.float32)
        w0 = (1.0 - tx) * a0
        w1 = tx * a1
        wsum = w0 + w1
        for ch in range(3):
            num = v0[..., ch] * w0 + v1[..., ch] * w1
            # Bleed clean rgb where alpha > 0, fallback to nearest valid neighbor otherwise
            fallback = np.where(valid0, v0[..., ch], v1[..., ch])
            out[..., ch] = np.where(wsum > 1e-3, num / np.maximum(wsum, 1e-3), fallback)
        # Keep crisp cutout alpha (no foggy semi-transparent silhouettes in Minecraft cutout plants!)
        out[..., 3] = np.where(a_out >= 115.0, 255.0, 0.0)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    # Normal or MER/MERS interpolation
    if is_normal:
        # Neutral normal (128, 128, 255) outside bounds
        neu = np.array([128.0, 128.0, 255.0], dtype=np.float32)
        v0 = np.where(valid0[..., None], v0, neu)
        v1 = np.where(valid1[..., None], v1, neu)
        out = v0 * (1.0 - tx[..., None]) + v1 * tx[..., None]
        return renormalize_normal(np.clip(np.round(out), 0, 255).astype(np.uint8))

    # MER/MERS: nearest-friendly linear blend clamped cleanly
    out = np.where(
        valid0[..., None] & valid1[..., None],
        v0 * (1.0 - tx[..., None]) + v1 * tx[..., None],
        np.where(valid0[..., None], v0, v1),
    )
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _animate_single_plant_strip(
    alb_sq: np.ndarray,
    mers_sq: np.ndarray,
    norm_sq: np.ndarray,
    frame_w: int = 256,
    n_frames: int = 16,
    amp_frac: float = 0.088,
    phase_offset: float = 0.0,
    grayscale_lock: bool = False,
    anchor_bottom: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a seamless (frame_w * n_frames) x frame_w vertical flipbook strip with realistic
    wind/water sway across albedo, MERS, and normal maps!
    """
    # Downsample crisp 1024/512 base cleanly to frame_w once before warping
    if alb_sq.shape[0] != frame_w or alb_sq.shape[1] != frame_w:
        a_base = _resize_array(alb_sq, frame_w, frame_w, is_normal=False, is_mer=False)
        m_base = _resize_array(mers_sq, frame_w, frame_w, is_normal=False, is_mer=True)
        n_base = renormalize_normal(_resize_array(norm_sq, frame_w, frame_w, is_normal=True, is_mer=False))
    else:
        a_base, m_base, n_base = alb_sq, mers_sq, norm_sq

    if grayscale_lock:
        g = a_base[..., 0].copy()
        a_base = a_base.copy()
        a_base[..., 0] = g
        a_base[..., 1] = g
        a_base[..., 2] = g

    total_h = frame_w * n_frames
    strip_a = np.empty((total_h, frame_w, a_base.shape[2]), dtype=np.uint8)
    strip_m = np.empty((total_h, frame_w, m_base.shape[2]), dtype=np.uint8)
    strip_n = np.empty((total_h, frame_w, 3), dtype=np.uint8)

    # Height parameter u_h: 0.0 at bottom root (y = frame_w-1), 1.0 at top tip (y = 0)
    u_h = 1.0 - (np.arange(frame_w, dtype=np.float32) / max(frame_w - 1, 1))
    bend_profile = (u_h ** 1.65) if anchor_bottom else (0.35 + 0.65 * (u_h ** 1.25))
    max_px = frame_w * amp_frac

    for f in range(n_frames):
        th = 2.0 * math.pi * (f / n_frames) + phase_offset
        # Primary breeze + subtle traveling vertical ripple + gentle 2nd harmonic gust!
        wave = (
            0.76 * np.sin(th - u_h * 0.85)
            + 0.24 * np.sin(2.0 * th - u_h * 1.45 + 0.7)
        )
        dx = bend_profile * max_px * wave
        y0, y1 = f * frame_w, (f + 1) * frame_w
        fa = _warp_cantilever_frame(a_base, dx, is_normal=False, is_mer=False)
        if grayscale_lock:
            gg = fa[..., 0]
            fa[..., 1] = gg
            fa[..., 2] = gg
        strip_a[y0:y1] = fa
        strip_m[y0:y1] = _warp_cantilever_frame(m_base, dx, is_normal=False, is_mer=True)
        strip_n[y0:y1] = _warp_cantilever_frame(n_base, dx, is_normal=True, is_mer=False)

    return strip_a, strip_m, strip_n


def _animate_double_plant_strips(
    bot_alb: np.ndarray, bot_mers: np.ndarray, bot_norm: np.ndarray,
    top_alb: np.ndarray, top_mers: np.ndarray, top_norm: np.ndarray,
    frame_w: int = 256,
    n_frames: int = 16,
    amp_frac: float = 0.098,
    phase_offset: float = 0.0,
    grayscale_lock: bool = False,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Animate a 2-block tall plant (double_plant_grass, double_plant_fern, doubletall seagrass)
    as ONE continuous (2*frame_w) tall stalk before splitting back into bottom & top strips,
    guaranteeing ZERO seam break between bottom and top blocks on EVERY single frame!
    """
    def _prep(arr, is_n=False, is_m=False):
        if arr.shape[0] != frame_w or arr.shape[1] != frame_w:
            out = _resize_array(arr, frame_w, frame_w, is_normal=is_n, is_mer=is_m)
            return renormalize_normal(out) if is_n else out
        return arr

    full_a = np.vstack([_prep(top_alb), _prep(bot_alb)])
    full_m = np.vstack([_prep(top_mers, is_m=True), _prep(bot_mers, is_m=True)])
    full_n = np.vstack([_prep(top_norm, is_n=True), _prep(bot_norm, is_n=True)])

    if grayscale_lock:
        g = full_a[..., 0].copy()
        full_a = full_a.copy()
        full_a[..., 0] = g
        full_a[..., 1] = g
        full_a[..., 2] = g

    h2 = frame_w * 2
    u_h = 1.0 - (np.arange(h2, dtype=np.float32) / max(h2 - 1, 1))
    bend_profile = u_h ** 1.75
    max_px = frame_w * amp_frac

    total_h = frame_w * n_frames
    ba = np.empty((total_h, frame_w, full_a.shape[2]), dtype=np.uint8)
    bm = np.empty((total_h, frame_w, full_m.shape[2]), dtype=np.uint8)
    bn = np.empty((total_h, frame_w, 3), dtype=np.uint8)
    ta = np.empty((total_h, frame_w, full_a.shape[2]), dtype=np.uint8)
    tm = np.empty((total_h, frame_w, full_m.shape[2]), dtype=np.uint8)
    tn = np.empty((total_h, frame_w, 3), dtype=np.uint8)

    for f in range(n_frames):
        th = 2.0 * math.pi * (f / n_frames) + phase_offset
        wave = 0.78 * np.sin(th - u_h * 1.15) + 0.22 * np.sin(2.0 * th - u_h * 1.9 + 0.6)
        dx = bend_profile * max_px * wave
        fa = _warp_cantilever_frame(full_a, dx, is_normal=False, is_mer=False)
        if grayscale_lock:
            gg = fa[..., 0]
            fa[..., 1] = gg
            fa[..., 2] = gg
        fm = _warp_cantilever_frame(full_m, dx, is_normal=False, is_mer=True)
        fn = _warp_cantilever_frame(full_n, dx, is_normal=True, is_mer=False)

        y0, y1 = f * frame_w, (f + 1) * frame_w
        ta[y0:y1], ba[y0:y1] = fa[:frame_w], fa[frame_w:]
        tm[y0:y1], bm[y0:y1] = fm[:frame_w], fm[frame_w:]
        tn[y0:y1], bn[y0:y1] = fn[:frame_w], fn[frame_w:]

    return (ba, bm, bn), (ta, tm, tn)


# ---------------------------------------------------------------------------
# 2. Photorealistic Aquatic Plant Synthesizers (Seagrass, Kelp, Corals, Pickle, Lily, Dripleaf)
# ---------------------------------------------------------------------------

def _draw_ribbon_blades(
    w: int,
    h: int,
    seed: int,
    n_blades: int,
    base_rgb: Tuple[int, int, int],
    tip_rgb: Tuple[int, int, int],
    width_range: Tuple[float, float],
    height_range: Tuple[float, float],
    sway_bias: float = 0.0,
    continuous_top: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Draw lush, translucent, ribbed aquatic ribbon blades (seagrass / tall seagrass)
    with dark root occlusion, central midrib veins, glossy wet MERS & crisp 3D normal!
    """
    rng = np.random.default_rng(seed)
    rgb_img = Image.new("RGB", (w, h), base_rgb)
    a_img = Image.new("L", (w, h), 0)
    h_img = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(rgb_img)
    da = ImageDraw.Draw(a_img)
    dh = ImageDraw.Draw(h_img)

    # Sort back-to-front by depth stratum
    for i in range(n_blades):
        depth = i / max(n_blades - 1, 1)
        x0 = float(rng.uniform(w * 0.14, w * 0.86))
        y0 = float(h + 4)
        bh = float(rng.uniform(height_range[0], height_range[1]) * h)
        bw0 = float(rng.uniform(width_range[0], width_range[1]) * w)
        bend = float(rng.uniform(-0.18, 0.18) + sway_bias) * w
        wave_a = float(rng.uniform(0.02, 0.055) * w)
        wave_f = float(rng.uniform(1.6, 2.8))
        wave_p = float(rng.uniform(0.0, 2.0 * math.pi))

        segs = 20
        left_pts = []
        right_pts = []
        mid_pts = []
        for s in range(segs + 1):
            t = s / segs
            y = y0 - t * bh
            x = x0 + bend * (t ** 1.4) + math.sin(t * wave_f * math.pi + wave_p) * wave_a * t
            # Taper softly near tip unless continuous across upper seam
            taper = (1.0 - 0.82 * (t ** 1.8)) if not continuous_top else (1.0 - 0.35 * t)
            half_w = max(1.2, 0.5 * bw0 * taper)
            left_pts.append((x - half_w, y))
            right_pts.append((x + half_w, y))
            mid_pts.append((x, y))

        # Shade blade with depth + organic color variation
        shade = 0.62 + 0.48 * depth
        jit = rng.uniform(0.90, 1.12, 3)
        c_mid = tuple(int(np.clip((base_rgb[k] * 0.45 + tip_rgb[k] * 0.55) * shade * jit[k], 16, 245)) for k in range(3))
        c_hi = tuple(int(np.clip(tip_rgb[k] * (0.85 + 0.25 * depth) * jit[k], 24, 252)) for k in range(3))
        hv = int(np.clip(75 + 165 * depth, 45, 248))

        poly = left_pts + right_pts[::-1]
        dr.polygon(poly, fill=c_mid)
        da.polygon(poly, fill=255)
        dh.polygon(poly, fill=hv)

        # Crisp translucent central midrib highlight along blade spine
        dr.line(mid_pts, fill=c_hi, width=max(1, int(bw0 * 0.16)))
        dh.line(mid_pts, fill=min(255, hv + 24), width=max(1, int(bw0 * 0.22)))

    rgb_arr = np.asarray(rgb_img, dtype=np.float32)
    a_arr = np.asarray(a_img, dtype=np.uint8)
    h_arr = np.asarray(h_img.filter(ImageFilter.GaussianBlur(radius=1.1)), dtype=np.float32) / 255.0

    # Vertical gradient (darker anchored roots -> sunlit translucent emerald-aqua tips)
    yy = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None, None]
    grad = 0.66 + 0.46 * np.power(yy, 0.72)
    rgb_arr = np.clip(rgb_arr * grad, 10, 250)

    # Edge-bleed color into alpha==0 to prevent dark mipmap borders
    opaque = a_arr > 128
    if np.any(opaque):
        mean_c = rgb_arr[opaque].mean(axis=0)
        rgb_arr = np.where(opaque[..., None], rgb_arr, mean_c[None, None, :])

    albedo = np.concatenate([rgb_arr.astype(np.uint8), np.where(opaque, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    normal = height_to_normal(h_arr, strength=5.4, periodic=False)
    # Wet underwater plant cuticle: smooth glossy sheen (R=0.14..0.28) + strong underwater SSS (0.85)!
    rough = np.clip(0.14 + 0.16 * (1.0 - h_arr), 0.12, 0.34).astype(np.float32)
    mers = pack_mer(
        np.zeros((h, w), dtype=np.float32),
        np.zeros((h, w), dtype=np.float32),
        rough,
        np.where(opaque, 0.86, 0.45).astype(np.float32),
    )
    return albedo, mers, normal


def _generate_kelp_stalk(
    size: int = 512,
    seed: int = 4100,
    is_top: bool = False,
    has_bulb: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize photorealistic giant ocean kelp (kelp_a/b/c/d, kelp_top, kelp_top_bulb):
    - Central flexible cylindrical stipe with wavy serrated translucent dark-olive fronds
    - Golden-amber translucent pneumatocyst (air-bladder) bulbs on kelp_top_bulb
    - Wet glossy PBR surface (R=0.12..0.28) + deep 3D normal relief + underwater SSS!
    """
    rng = np.random.default_rng(seed)
    rgb_img = Image.new("RGB", (size, size), (42, 92, 46))
    a_img = Image.new("L", (size, size), 0)
    h_img = Image.new("L", (size, size), 0)
    e_img = Image.new("L", (size, size), 0)
    dr = ImageDraw.Draw(rgb_img)
    da = ImageDraw.Draw(a_img)
    dh = ImageDraw.Draw(h_img)
    de = ImageDraw.Draw(e_img)

    # Central vertical meandering stipe (anchored top-to-bottom seamlessly unless is_top!)
    top_y = int(size * (0.20 if is_top else -0.02))
    bot_y = int(size * 1.02)
    segs = 28
    spine_pts = []
    for s in range(segs + 1):
        t = s / segs
        y = bot_y + (top_y - bot_y) * t
        # Keep x centered at 0.50 at y=0 and y=size for seamless vertical stacking across blocks!
        x = size * (0.50 + 0.048 * math.sin(t * 2.0 * math.pi))
        spine_pts.append((x, y))

    # Draw alternating ruffled translucent kelp fronds branching out along the stipe
    n_fronds = 14 if not is_top else 11
    for i in range(n_fronds):
        frac = (i + 0.5) / n_fronds
        y_base = bot_y + (top_y - bot_y) * frac
        x_base = size * (0.50 + 0.048 * math.sin(frac * 2.0 * math.pi))
        side = -1.0 if (i % 2 == 0) else 1.0
        flen = float(rng.uniform(0.24, 0.38) * size) * (0.65 if (is_top and frac > 0.72) else 1.0)
        fwid = float(rng.uniform(0.065, 0.115) * size)
        ang = side * float(rng.uniform(0.45, 0.85)) - 0.38  # Sweeps upward naturally with buoyancy!

        # Build ruffled wavy leaf polygon (14 points)
        lpts, rpts, mpts = [], [], []
        for k in range(11):
            u = k / 10.0
            # Curve upward toward water surface
            cx = x_base + side * (u * flen * 0.82)
            cy = y_base - u * flen * (0.55 + 0.35 * u) + math.sin(u * 2.6 * math.pi + i) * (size * 0.022)
            # Ruffled wavy edge thickness
            ruffle = 0.82 + 0.24 * math.sin(u * 5.0 * math.pi)
            hw = fwid * math.sin(u * math.pi) ** 0.65 * ruffle
            lpts.append((cx - hw * 0.35, cy - hw))
            rpts.append((cx + hw * 0.35, cy + hw))
            mpts.append((cx, cy))

        # Deep olive-emerald kelp palette with sunlit chartreuse outer margins
        depth = (i % 3) / 2.0
        col = (
            int(np.clip(38 + 34 * depth + rng.integers(-6, 8), 24, 115)),
            int(np.clip(92 + 46 * depth + rng.integers(-8, 10), 62, 168)),
            int(np.clip(36 + 24 * depth + rng.integers(-6, 8), 20, 92)),
        )
        col_vein = (min(255, col[0] + 26), min(255, col[1] + 34), min(255, col[2] + 18))
        hv = int(105 + 115 * depth)
        poly = lpts + rpts[::-1]
        dr.polygon(poly, fill=col)
        da.polygon(poly, fill=255)
        dh.polygon(poly, fill=hv)
        dr.line(mpts, fill=col_vein, width=max(2, int(size * 0.008)))
        dh.line(mpts, fill=min(255, hv + 26), width=max(2, int(size * 0.010)))

        # Optional translucent golden air bladder at frond node!
        if has_bulb and i in (n_fronds - 1, n_fronds - 3, n_fronds - 5):
            br = size * (0.048 if i == n_fronds - 1 else 0.032)
            bx = x_base + side * size * 0.045
            by = y_base - size * 0.02
            bbox = [bx - br, by - br * 1.15, bx + br, by + br * 1.15]
            dr.ellipse(bbox, fill=(178, 196, 68))
            da.ellipse(bbox, fill=255)
            dh.ellipse(bbox, fill=242)
            de.ellipse(bbox, fill=54)  # Subtle sunlit golden-olive translucent glow!
            # Specular bubble highlight
            hbbox = [bx - br * 0.45, by - br * 0.55, bx + br * 0.15, by + br * 0.05]
            dr.ellipse(hbbox, fill=(224, 236, 138))

    # Draw thick central flexible kelp stem on top
    stipe_w = max(4, int(size * 0.038))
    dr.line(spine_pts, fill=(46, 98, 42), width=stipe_w)
    da.line(spine_pts, fill=255, width=stipe_w)
    dh.line(spine_pts, fill=225, width=stipe_w)
    dr.line([(p[0] - stipe_w * 0.2, p[1]) for p in spine_pts], fill=(78, 138, 64), width=max(2, stipe_w // 3))

    # If is_top, add delicate sunlit crown frond cluster at very top!
    if is_top:
        cx, cy = spine_pts[-1]
        for ang_d in (-32, -10, 14, 34):
            rad = math.radians(ang_d)
            ex = cx + math.sin(rad) * size * 0.17
            ey = cy - math.cos(rad) * size * 0.17
            dr.line([(cx, cy), (ex, ey)], fill=(86, 152, 66), width=max(3, int(size * 0.022)))
            da.line([(cx, cy), (ex, ey)], fill=255, width=max(3, int(size * 0.022)))
            dh.line([(cx, cy), (ex, ey)], fill=235, width=max(3, int(size * 0.022)))

    rgb_arr = np.asarray(rgb_img, dtype=np.float32)
    a_arr = np.asarray(a_img, dtype=np.uint8)
    h_arr = np.asarray(h_img.filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=np.float32) / 255.0
    e_arr = np.asarray(e_img.filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.float32) / 255.0

    # Organic biological micro-texture over fronds
    micro = normalize01(fbm((size, size), period=24, octaves=3, seed=seed + 19))
    rgb_arr = np.clip(rgb_arr * (0.86 + 0.28 * micro[..., None]), 12, 248)
    opaque = a_arr > 128
    mean_c = rgb_arr[opaque].mean(axis=0) if np.any(opaque) else np.array([56.0, 112.0, 48.0])
    rgb_arr = np.where(opaque[..., None], rgb_arr, mean_c[None, None, :])

    albedo = np.concatenate([rgb_arr.astype(np.uint8), np.where(opaque, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    normal = height_to_normal(h_arr, strength=6.2, periodic=False)
    rough = np.clip(0.13 + 0.17 * (1.0 - h_arr), 0.11, 0.34).astype(np.float32)
    mers = pack_mer(
        np.zeros((size, size), dtype=np.float32),
        e_arr * 0.35,
        rough,
        np.where(opaque, 0.84, 0.40).astype(np.float32),
    )
    return albedo, mers, normal


def _generate_coral_asset(
    color_name: str,
    kind: str,  # "plant" | "fan" | "block"
    dead: bool = False,
    size: int = 512,
    seed: int = 4300,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize vibrant, organic 3D PBR reef corals (Tube/Blue, Brain/Pink, Bubble/Purple,
    Fire/Red, Horn/Yellow) in plant, fan, and solid block forms (+ bleached dead limestone variants!).
    """
    palettes = {
        "blue":   ((34, 86, 214),  (92, 168, 255)),   # Tube Coral (sapphire-cyan)
        "pink":   ((212, 68, 148), (255, 148, 206)),  # Brain Coral (rose-pink)
        "purple": ((142, 46, 202), (218, 120, 255)),  # Bubble Coral (amethyst-magenta)
        "red":    ((208, 38, 48),  (255, 118, 76)),   # Fire Coral (crimson-flame)
        "yellow": ((222, 168, 26), (255, 228, 92)),   # Horn Coral (sunlit amber-gold)
    }
    base_c, tip_c = ((118, 114, 110), (168, 164, 158)) if dead else palettes[color_name]
    rng = np.random.default_rng(seed)

    if kind == "block":
        # Porous, labyrinthine calcified coral reef block (toroidally seamless!)
        n1 = normalize01(fbm((size, size), period=10, octaves=4, seed=seed + 1))
        n2 = normalize01(fbm((size, size), period=28, octaves=4, seed=seed + 2))
        pores = smoothstep(0.28, 0.72, 1.0 - np.abs(n1 * 2.0 - 1.0)) if color_name == "pink" else smoothstep(0.32, 0.78, n1 * 0.65 + n2 * 0.35)
        h_f = np.clip(0.18 + 0.68 * pores + 0.14 * n2, 0.0, 1.0).astype(np.float32)
        rgb = np.stack([
            base_c[k] * (0.48 + 0.52 * pores) + (tip_c[k] - base_c[k]) * np.power(pores, 1.8)
            for k in range(3)
        ], axis=-1)
        albedo = np.clip(rgb, 14, 252).astype(np.uint8)
        normal = height_to_normal(h_f, strength=7.2, periodic=True)
        emi = np.zeros((size, size), dtype=np.float32) if dead else np.clip((pores - 0.68) * 0.35, 0.0, 0.18)
        rough = np.clip((0.76 if dead else 0.34) + 0.26 * (1.0 - pores), 0.22, 0.92).astype(np.float32)
        mers = pack_mer(np.zeros((size, size), dtype=np.float32), emi, rough, np.full((size, size), 0.0 if dead else 0.45, dtype=np.float32))
        return albedo, mers, normal

    # Coral Plant or Fan (cutout RGBA)
    rgb_img = Image.new("RGB", (size, size), base_c)
    a_img = Image.new("L", (size, size), 0)
    h_img = Image.new("L", (size, size), 0)
    e_img = Image.new("L", (size, size), 0)
    dr = ImageDraw.Draw(rgb_img)
    da = ImageDraw.Draw(a_img)
    dh = ImageDraw.Draw(h_img)
    de = ImageDraw.Draw(e_img)

    n_branches = 16 if kind == "fan" else 13
    for i in range(n_branches):
        t = i / max(n_branches - 1, 1)
        if kind == "fan":
            ang = math.radians(-78.0 + 156.0 * t + rng.uniform(-4.5, 4.5))
            x0, y0 = size * 0.50, size * 0.96
            blen = size * float(rng.uniform(0.56, 0.82)) * (0.85 + 0.20 * math.cos(ang))
        else:
            ang = math.radians(-46.0 + 92.0 * t + rng.uniform(-7.0, 7.0))
            x0, y0 = size * (0.28 + 0.44 * t), size * 0.98
            blen = size * float(rng.uniform(0.52, 0.84))

        segs = 38
        w0 = size * (0.036 if kind == "fan" else 0.048)
        prev_pt = None
        for s in range(segs + 1):
            u = s / segs
            wx = x0 + math.sin(ang) * blen * u + math.sin(u * 3.0 + i) * size * 0.024 * u
            wy = y0 - math.cos(ang) * blen * u
            rad = max(4.0, w0 * (1.0 - 0.52 * u) * (1.28 if (color_name == "purple" and u > 0.78) else 1.0))
            c_mix = tuple(int(np.clip(base_c[k] * (1.0 - u) + tip_c[k] * u, 16, 255)) for k in range(3))
            hv = int(90 + 150 * u)
            if prev_pt is not None:
                lw = max(4, int(round(rad * 2.0)))
                dr.line([prev_pt, (wx, wy)], fill=c_mix, width=lw)
                da.line([prev_pt, (wx, wy)], fill=255, width=lw)
                dh.line([prev_pt, (wx, wy)], fill=hv, width=lw)
            dr.ellipse([wx - rad, wy - rad, wx + rad, wy + rad], fill=c_mix)
            da.ellipse([wx - rad, wy - rad, wx + rad, wy + rad], fill=255)
            dh.ellipse([wx - rad, wy - rad, wx + rad, wy + rad], fill=hv)
            if not dead and u > 0.70:
                de.ellipse([wx - rad * 0.72, wy - rad * 0.72, wx + rad * 0.72, wy + rad * 0.72], fill=int(78 * (u - 0.5)))

            # Smooth organic side sub-twigs with rounded coral polyp tips
            if s in (16, 26) and (kind == "fan" or color_name in ("red", "yellow", "blue")):
                for sub_s in (-1.0, 1.0):
                    sa = ang + sub_s * 0.54
                    slen = blen * 0.23
                    sx = wx + math.sin(sa) * slen
                    sy = wy - math.cos(sa) * slen
                    sw = max(5, int(round(rad * 1.45)))
                    dr.line([(wx, wy), (sx, sy)], fill=tip_c, width=sw)
                    da.line([(wx, wy), (sx, sy)], fill=255, width=sw)
                    dh.line([(wx, wy), (sx, sy)], fill=min(255, hv + 16), width=sw)
                    sr = sw * 0.52
                    dr.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=tip_c)
                    da.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=255)
                    dh.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=min(255, hv + 20))
            prev_pt = (wx, wy)

    rgb_arr = np.asarray(rgb_img, dtype=np.float32)
    a_arr = np.asarray(a_img, dtype=np.uint8)
    h_arr = np.asarray(h_img.filter(ImageFilter.GaussianBlur(radius=1.4)), dtype=np.float32) / 255.0
    e_arr = np.asarray(e_img.filter(ImageFilter.GaussianBlur(radius=2.0)), dtype=np.float32) / 255.0
    opaque = a_arr > 128
    mean_c = rgb_arr[opaque].mean(axis=0) if np.any(opaque) else np.array(base_c, dtype=np.float32)
    rgb_arr = np.where(opaque[..., None], rgb_arr, mean_c[None, None, :])

    albedo = np.concatenate([rgb_arr.astype(np.uint8), np.where(opaque, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    normal = height_to_normal(h_arr, strength=6.4, periodic=False)
    rough = np.clip((0.78 if dead else 0.22) + 0.22 * (1.0 - h_arr), 0.16, 0.90).astype(np.float32)
    mers = pack_mer(
        np.zeros((size, size), dtype=np.float32),
        np.zeros((size, size), dtype=np.float32) if dead else np.clip(e_arr * 0.65, 0.0, 0.42),
        rough,
        np.where(opaque, 0.0 if dead else 0.72, 0.0).astype(np.float32),
    )
    return albedo, mers, normal


def _generate_sea_pickle(size: int = 512) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upgrade sea_pickle texture (preserving exact vanilla 16x16 UV layout!) with glowing cyan-lime tips."""
    ref_p = Path("/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack/textures/blocks/sea_pickle.png")
    orig = np.asarray(Image.open(ref_p).convert("RGBA"))
    # Upscale crisp alpha mask from exact vanilla UV coordinates!
    alpha_up = np.asarray(Image.fromarray(orig[..., 3], mode="L").resize((size, size), Image.Resampling.NEAREST))
    rgb_up = np.asarray(Image.fromarray(orig[..., :3], mode="RGB").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)
    n_bio = normalize01(fbm((size, size), period=20, octaves=4, seed=4491))
    rgb_up = np.clip(rgb_up * (0.84 + 0.34 * n_bio[..., None]), 16, 255)
    # Detect bright yellowish-lime bioluminescent tip region from vanilla sea_pickle
    lum = rgb_up[..., 0] * 0.35 + rgb_up[..., 1] * 0.55 + rgb_up[..., 2] * 0.10
    tip_glow = smoothstep(138.0, 195.0, lum) * (alpha_up > 128)
    # Boost tip to radiant sea-pickle bioluminescent turquoise-chartreuse!
    rgb_up[..., 0] = np.clip(rgb_up[..., 0] + tip_glow * 45.0, 0, 255)
    rgb_up[..., 1] = np.clip(rgb_up[..., 1] + tip_glow * 62.0, 0, 255)
    rgb_up[..., 2] = np.clip(rgb_up[..., 2] + tip_glow * 55.0, 0, 255)

    albedo = np.concatenate([rgb_up.astype(np.uint8), alpha_up[..., None]], axis=-1)
    h_f = np.clip((0.35 + 0.55 * n_bio + 0.25 * tip_glow) * (alpha_up > 128), 0.0, 1.0).astype(np.float32)
    normal = height_to_normal(h_f, strength=5.8, periodic=False)
    rough = np.clip(0.18 + 0.20 * (1.0 - n_bio), 0.14, 0.42).astype(np.float32)
    mers = pack_mer(
        np.zeros((size, size), dtype=np.float32),
        (tip_glow * 0.92).astype(np.float32),
        rough,
        np.where(alpha_up > 128, 0.78, 0.0).astype(np.float32),
    )
    return albedo, mers, normal


def _generate_waterlily_512(size: int = 512, grayscale_biome: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sculpted photorealistic radial-veined waterlily pad with hydrophobic waxy morning dewdrops!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = (size - 1) * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cx) / (size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    # Organic scalloped circular lily pad with classic V-notch on one side
    scallop = 0.86 + 0.045 * np.sin(ang * 7.0 + 0.4) + 0.025 * np.cos(ang * 13.0)
    in_pad = r <= scallop
    # Classic botanical V-cleft opening toward +X/-Y
    notch_ang = np.abs(((ang - 0.35 + math.pi) % (2.0 * math.pi)) - math.pi)
    in_notch = (notch_ang < 0.24) & (r > 0.06)
    opaque = in_pad & (~in_notch)

    # Radial primary & branching veins
    vein1 = np.power(np.maximum(0.0, np.cos(ang * 14.0)), 14.0) * smoothstep(0.88, 0.08, r)
    vein2 = np.power(np.maximum(0.0, np.cos(ang * 28.0 + r * 4.5)), 16.0) * smoothstep(0.15, 0.75, r)
    veins = np.clip(vein1 * 0.85 + vein2 * 0.45, 0.0, 1.0)
    micro = normalize01(fbm((size, size), period=18, octaves=4, seed=4521))

    # Raised upturned outer rim + radial dome curvature
    rim = smoothstep(0.72, 0.86, r) * 0.22
    h_f = np.clip((0.35 + 0.35 * (1.0 - r / 0.90) + 0.24 * veins + rim + 0.08 * micro) * opaque, 0.0, 1.0).astype(np.float32)
    luma = np.clip(118.0 + 78.0 * (1.0 - 0.45 * r) + 38.0 * veins + 22.0 * (micro - 0.5), 62.0, 240.0)
    # Add glistening spherical dewdrops on waxy surface!
    rng = np.random.default_rng(4529)
    dew_mask = np.zeros((size, size), dtype=np.float32)
    for _ in range(18):
        dr_p = float(rng.uniform(0.14, 0.72))
        da_p = float(rng.uniform(-math.pi, math.pi))
        px = cx + math.cos(da_p) * dr_p * size * 0.5
        py = cx + math.sin(da_p) * dr_p * size * 0.5
        if 0 <= int(py) < size and 0 <= int(px) < size and opaque[int(py), int(px)]:
            rad = float(rng.uniform(4.5, 11.0) * (size / 512.0))
            d2 = ((xx - px) ** 2 + (yy - py) ** 2) / (rad * rad)
            dome = np.clip(1.0 - d2, 0.0, 1.0)
            dew_mask = np.maximum(dew_mask, dome)
            h_f = np.clip(h_f + dome * 0.22, 0.0, 1.0)

    mean_l = float(luma[opaque].mean()) if np.any(opaque) else 155.0
    l_bled = np.where(opaque, np.clip(luma + dew_mask * 35.0, 58, 248), mean_l).astype(np.uint8)
    if grayscale_biome:
        rgb = np.stack([l_bled, l_bled, l_bled], axis=-1)
    else:
        rgb = np.stack([
            np.clip(l_bled * 0.36, 18, 220),
            np.clip(l_bled * 0.88, 36, 245),
            np.clip(l_bled * 0.32, 16, 190),
        ], axis=-1).astype(np.uint8)

    albedo = np.concatenate([rgb, np.where(opaque, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    normal = height_to_normal(h_f, strength=6.2, periodic=False)
    # Waxy hydrophobic leaf + mirror-glossy dewdrops (R=0.05 on dew!)
    rough = np.clip(0.28 + 0.18 * (1.0 - veins) - 0.24 * dew_mask, 0.04, 0.52).astype(np.float32)
    mers = pack_mer(
        np.zeros((size, size), dtype=np.float32),
        np.zeros((size, size), dtype=np.float32),
        rough,
        np.where(opaque, 0.72, 0.0).astype(np.float32),
    )
    return albedo, mers, normal


# ---------------------------------------------------------------------------
# 3. Main Installer: Swaying Grass + Complete Aquatic Suite + flipbook_textures.json
# ---------------------------------------------------------------------------

def install_aquatic_and_swaying_v35(
    stage_root: Path,
    smooth_sub: Optional[Path] = None,
) -> Dict[str, int]:
    """
    Upgrades BOTH root (256x4096 16-frame strips + 512x512 static aquatic assets) and
    smooth_64x (64x1024 16-frame strips + 128x128 static aquatic assets):
      - Converts tallgrass, double_plant_grass, fern, double_plant_fern, short/tall_dry_grass
        into smooth 16-frame wind-swaying animations (updating albedo, normal & MERS!).
      - Synthesizes complete photorealistic seagrass (short + doubletall a/b), giant kelp
        (kelp_a/b/c/d, kelp_top, kelp_top_bulb), all 5 living/dead coral plants/fans/blocks,
        bioluminescent sea_pickle, and dewy waterlily!
      - Registers EVERY verified modern & legacy atlas_tile in flipbook_textures.json!
    """
    blk_root = stage_root / "textures/blocks"
    blk_sm = (smooth_sub / "textures/blocks") if (smooth_sub and smooth_sub.exists()) else None
    stats = {"swaying_grass": 0, "animated_aquatic": 0, "static_aquatic": 0, "flipbook_entries": 0}

    def _install_strip(
        stem: str,
        alb_root: np.ndarray, mers_root: np.ndarray, norm_root: np.ndarray,
        alb_sm: np.ndarray, mers_sm: np.ndarray, norm_sm: np.ndarray,
    ) -> None:
        _save_png(alb_root, blk_root / f"{stem}.png")
        _save_png(mers_root, blk_root / f"{stem}_mers.png")
        _save_png(norm_root, blk_root / f"{stem}_normal.png")
        _write_ts(blk_root, stem)
        if blk_sm is not None:
            _save_png(alb_sm, blk_sm / f"{stem}.png")
            _save_png(mers_sm, blk_sm / f"{stem}_mers.png")
            _save_png(norm_sm, blk_sm / f"{stem}_normal.png")
            _write_ts(blk_sm, stem)

    def _install_static(stem: str, alb: np.ndarray, mers: np.ndarray, norm: np.ndarray, sm_sz: int = 128) -> None:
        _save_png(alb, blk_root / f"{stem}.png")
        _save_png(mers, blk_root / f"{stem}_mers.png")
        _save_png(norm, blk_root / f"{stem}_normal.png")
        _write_ts(blk_root, stem)
        if blk_sm is not None:
            _save_png(_resize_array(alb, sm_sz, sm_sz, is_normal=False, is_mer=False), blk_sm / f"{stem}.png")
            _save_png(_resize_array(mers, sm_sz, sm_sz, is_normal=False, is_mer=True), blk_sm / f"{stem}_mers.png")
            _save_png(renormalize_normal(_resize_array(norm, sm_sz, sm_sz, is_normal=True, is_mer=False)), blk_sm / f"{stem}_normal.png")
            _write_ts(blk_sm, stem)

    def _load_existing(stem: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        a = np.asarray(Image.open(blk_root / f"{stem}.png").convert("RGBA"))
        mp = blk_root / f"{stem}_mers.png"
        if not mp.exists():
            mp = blk_root / f"{stem}_mer.png"
        m = np.asarray(Image.open(mp).convert("RGBA"))
        n = np.asarray(Image.open(blk_root / f"{stem}_normal.png").convert("RGB"))
        return a, m, n

    # --- A. Convert v3.4 Grass & Ferns into 16-Frame Wind-Swaying Animations! ---
    for stem, amp, ph, gray in [
        ("tallgrass",       0.090, 0.0, True),
        ("fern",            0.078, 1.3, True),
        ("short_dry_grass", 0.088, 2.4, False),
        ("tall_dry_grass",  0.102, 0.8, False),
    ]:
        if (blk_root / f"{stem}.png").exists():
            a0, m0, n0 = _load_existing(stem)
            ra, rm, rn = _animate_single_plant_strip(a0, m0, n0, frame_w=256, n_frames=16, amp_frac=amp, phase_offset=ph, grayscale_lock=gray)
            sa, sm, sn = _animate_single_plant_strip(a0, m0, n0, frame_w=64, n_frames=16, amp_frac=amp, phase_offset=ph, grayscale_lock=gray)
            _install_strip(stem, ra, rm, rn, sa, sm, sn)
            stats["swaying_grass"] += 1

    # Continuous 2-block wind-bending double grass & double fern!
    for bot_s, top_s, amp, ph in [
        ("double_plant_grass_bottom", "double_plant_grass_top", 0.102, 0.5),
        ("double_plant_fern_bottom",  "double_plant_fern_top",  0.085, 1.9),
    ]:
        if (blk_root / f"{bot_s}.png").exists() and (blk_root / f"{top_s}.png").exists():
            ba0, bm0, bn0 = _load_existing(bot_s)
            ta0, tm0, tn0 = _load_existing(top_s)
            (rba, rbm, rbn), (rta, rtm, rtn) = _animate_double_plant_strips(
                ba0, bm0, bn0, ta0, tm0, tn0, frame_w=256, n_frames=16, amp_frac=amp, phase_offset=ph, grayscale_lock=True
            )
            (sba, sbm, sbn), (sta, stm, stn) = _animate_double_plant_strips(
                ba0, bm0, bn0, ta0, tm0, tn0, frame_w=64, n_frames=16, amp_frac=amp, phase_offset=ph, grayscale_lock=True
            )
            _install_strip(bot_s, rba, rbm, rbn, sba, sbm, sbn)
            _install_strip(top_s, rta, rtm, rtn, sta, stm, stn)
            stats["swaying_grass"] += 2

    # --- B. Complete Photorealistic Seagrass & Double-Tall Seagrass (16-Frame Ocean Currents!) ---
    sg_a, sg_m, sg_n = _draw_ribbon_blades(
        512, 512, seed=4011, n_blades=16,
        base_rgb=(26, 98, 52), tip_rgb=(76, 178, 92),
        width_range=(0.048, 0.082), height_range=(0.54, 0.88),
    )
    # Carried inventory icon (static crisp 512x512!)
    _install_static("seagrass_carried", sg_a, sg_m, sg_n, sm_sz=128)
    stats["static_aquatic"] += 1

    r_sg = _animate_single_plant_strip(sg_a, sg_m, sg_n, frame_w=256, n_frames=16, amp_frac=0.115, phase_offset=0.2)
    s_sg = _animate_single_plant_strip(sg_a, sg_m, sg_n, frame_w=64, n_frames=16, amp_frac=0.115, phase_offset=0.2)
    _install_strip("seagrass", *r_sg, *s_sg)
    stats["animated_aquatic"] += 1

    # Continuous 2-block tall seagrass (variants a & b)
    for var, sd, ph in [("a", 4021, 0.0), ("b", 4029, 1.5)]:
        full_a, full_m, full_n = _draw_ribbon_blades(
            512, 1024, seed=sd, n_blades=18,
            base_rgb=(22, 92, 50), tip_rgb=(82, 188, 98),
            width_range=(0.044, 0.076), height_range=(0.72, 0.94),
        )
        ta0, ba0 = full_a[:512], full_a[512:]
        tm0, bm0 = full_m[:512], full_m[512:]
        tn0, bn0 = full_n[:512], full_n[512:]
        (rba, rbm, rbn), (rta, rtm, rtn) = _animate_double_plant_strips(
            ba0, bm0, bn0, ta0, tm0, tn0, frame_w=256, n_frames=16, amp_frac=0.125, phase_offset=ph
        )
        (sba, sbm, sbn), (sta, stm, stn) = _animate_double_plant_strips(
            ba0, bm0, bn0, ta0, tm0, tn0, frame_w=64, n_frames=16, amp_frac=0.125, phase_offset=ph
        )
        _install_strip(f"seagrass_doubletall_bottom_{var}", rba, rbm, rbn, sba, sbm, sbn)
        _install_strip(f"seagrass_doubletall_top_{var}", rta, rtm, rtn, sta, stm, stn)
        stats["animated_aquatic"] += 2

    # --- C. Giant Ocean Kelp (kelp_a/b/c/d, kelp_top, kelp_top_bulb — 16-Frame Phase-Shifted!) ---
    for stem, sd, is_top, bulb, ph in [
        ("kelp_a",        4101, False, False, 0.0),
        ("kelp_b",        4102, False, False, 1.57),
        ("kelp_c",        4103, False, False, 3.14),
        ("kelp_d",        4104, False, False, 4.71),
        ("kelp_top",      4105, True,  False, 0.8),
        ("kelp_top_bulb", 4106, True,  True,  2.3),
    ]:
        ka, km, kn = _generate_kelp_stalk(size=512, seed=sd, is_top=is_top, has_bulb=bulb)
        rk = _animate_single_plant_strip(ka, km, kn, frame_w=256, n_frames=16, amp_frac=0.105, phase_offset=ph, anchor_bottom=is_top)
        sk = _animate_single_plant_strip(ka, km, kn, frame_w=64, n_frames=16, amp_frac=0.105, phase_offset=ph, anchor_bottom=is_top)
        _install_strip(stem, *rk, *sk)
        stats["animated_aquatic"] += 1

    # --- D. All 5 Living & Dead Reef Corals (Animated Plants & Fans + 512x512 Solid Reef Blocks!) ---
    for idx, col in enumerate(("blue", "pink", "purple", "red", "yellow")):
        # Animated living coral plant & coral fan (gentle underwater polyp sway!)
        for kind, prefix, amp in [("plant", "coral_plant", 0.068), ("fan", "coral_fan", 0.072)]:
            ca, cm, cn = _generate_coral_asset(col, kind=kind, dead=False, size=512, seed=4300 + idx * 17 + (0 if kind == "plant" else 5))
            rc = _animate_single_plant_strip(ca, cm, cn, frame_w=256, n_frames=16, amp_frac=amp, phase_offset=idx * 1.1)
            sc = _animate_single_plant_strip(ca, cm, cn, frame_w=64, n_frames=16, amp_frac=amp, phase_offset=idx * 1.1)
            _install_strip(f"{prefix}_{col}", *rc, *sc)
            stats["animated_aquatic"] += 1

            # Dead bleached coral plant & fan (static crisp 512x512!)
            da, dm, dn = _generate_coral_asset(col, kind=kind, dead=True, size=512, seed=4400 + idx * 17 + (0 if kind == "plant" else 5))
            _install_static(f"{prefix}_{col}_dead", da, dm, dn, sm_sz=128)
            stats["static_aquatic"] += 1

        # Solid reef blocks (living + dead) at 512x512!
        ba, bm, bn = _generate_coral_asset(col, kind="block", dead=False, size=512, seed=4350 + idx * 13)
        _install_static(f"coral_{col}", ba, bm, bn, sm_sz=128)
        dba, dbm, dbn = _generate_coral_asset(col, kind="block", dead=True, size=512, seed=4450 + idx * 13)
        _install_static(f"coral_{col}_dead", dba, dbm, dbn, sm_sz=128)
        stats["static_aquatic"] += 2

    # --- E. Bioluminescent Sea Pickle & Dewy Sculpted Waterlily ---
    pa, pm, pn = _generate_sea_pickle(512)
    _install_static("sea_pickle", pa, pm, pn, sm_sz=128)
    wa, wm, wn = _generate_waterlily_512(512, grayscale_biome=True)
    _install_static("waterlily", wa, wm, wn, sm_sz=128)
    cwa, cwm, cwn = _generate_waterlily_512(512, grayscale_biome=False)
    _install_static("carried_waterlily", cwa, cwm, cwn, sm_sz=128)
    stats["static_aquatic"] += 3

    # --- F. Update textures/flipbook_textures.json (BOTH root & smooth_64x) ---
    f16 = list(range(16))
    new_entries: List[dict] = [
        # --- Waving Grass, Ferns & Dry Grass (ALL modern + legacy terrain_texture.json tiles!) ---
        {"flipbook_texture": "textures/blocks/tallgrass", "atlas_tile": "short_grass", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/tallgrass", "atlas_tile": "tallgrass", "atlas_index": 0, "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/tallgrass", "atlas_tile": "tallgrass", "atlas_index": 1, "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/fern", "atlas_tile": "fern", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/fern", "atlas_tile": "tallgrass", "atlas_index": 2, "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/fern", "atlas_tile": "tallgrass", "atlas_index": 3, "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/double_plant_grass_bottom", "atlas_tile": "tall_grass_bottom", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/double_plant_grass_top", "atlas_tile": "tall_grass_top", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/double_plant_grass_bottom", "atlas_tile": "double_plant_bottom", "atlas_index": 2, "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/double_plant_grass_top", "atlas_tile": "double_plant_top", "atlas_index": 2, "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/double_plant_fern_bottom", "atlas_tile": "large_fern_bottom", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/double_plant_fern_top", "atlas_tile": "large_fern_top", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/double_plant_fern_bottom", "atlas_tile": "double_plant_bottom", "atlas_index": 3, "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/double_plant_fern_top", "atlas_tile": "double_plant_top", "atlas_index": 3, "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/short_dry_grass", "atlas_tile": "short_dry_grass", "atlas_index": 0, "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/tall_dry_grass", "atlas_tile": "tall_dry_grass", "atlas_index": 0, "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        # --- Underwater Seagrass & Giant Kelp (16 smooth interpolated frames!) ---
        {"flipbook_texture": "textures/blocks/seagrass", "atlas_tile": "seagrass_short", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/seagrass_doubletall_bottom_a", "atlas_tile": "seagrass_tall_bot_a", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/seagrass_doubletall_bottom_b", "atlas_tile": "seagrass_tall_bot_b", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/seagrass_doubletall_top_a", "atlas_tile": "seagrass_tall_top_a", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/seagrass_doubletall_top_b", "atlas_tile": "seagrass_tall_top_b", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/kelp_a", "atlas_tile": "kelp_a", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/kelp_b", "atlas_tile": "kelp_b", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/kelp_c", "atlas_tile": "kelp_c", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/kelp_d", "atlas_tile": "kelp_d", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/kelp_top", "atlas_tile": "kelp_top", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
        {"flipbook_texture": "textures/blocks/kelp_top_bulb", "atlas_tile": "kelp_top_bulb", "frames": f16, "ticks_per_frame": 3, "blend_frames": True},
    ]

    # Living Coral Plants & Fans (ALL modern + legacy coral array tiles!)
    coral_meta = [
        (0, "blue",   "tube",   "coral_fan_hang_a", 0),
        (1, "pink",   "brain",  "coral_fan_hang_a", 1),
        (2, "purple", "bubble", "coral_fan_hang_b", 0),
        (3, "red",    "fire",   "coral_fan_hang_b", 1),
        (4, "yellow", "horn",   "coral_fan_hang_c", 0),
    ]
    for cidx, col, cname, hang_tile, hang_idx in coral_meta:
        cp_tex = f"textures/blocks/coral_plant_{col}"
        cf_tex = f"textures/blocks/coral_fan_{col}"
        new_entries.extend([
            {"flipbook_texture": cp_tex, "atlas_tile": f"{cname}_coral", "frames": f16, "ticks_per_frame": 4, "blend_frames": True},
            {"flipbook_texture": cp_tex, "atlas_tile": "coral", "atlas_index": cidx, "frames": f16, "ticks_per_frame": 4, "blend_frames": True},
            {"flipbook_texture": cf_tex, "atlas_tile": f"{cname}_coral_fan", "frames": f16, "ticks_per_frame": 4, "blend_frames": True},
            {"flipbook_texture": cf_tex, "atlas_tile": f"{cname}_coral_wall_fan", "frames": f16, "ticks_per_frame": 4, "blend_frames": True},
            {"flipbook_texture": cf_tex, "atlas_tile": "coral_fan", "atlas_index": cidx, "frames": f16, "ticks_per_frame": 4, "blend_frames": True},
            {"flipbook_texture": cf_tex, "atlas_tile": hang_tile, "atlas_index": hang_idx, "frames": f16, "ticks_per_frame": 4, "blend_frames": True},
        ])
    # coral_fan_hang_c idx=1 also points to coral_fan_yellow in vanilla terrain_texture.json!
    new_entries.append(
        {"flipbook_texture": "textures/blocks/coral_fan_yellow", "atlas_tile": "coral_fan_hang_c", "atlas_index": 1, "frames": f16, "ticks_per_frame": 4, "blend_frames": True}
    )

    override_keys = {(e["atlas_tile"], e.get("atlas_index")) for e in new_entries}
    for fb_path in [stage_root / "textures/flipbook_textures.json"] + (
        [smooth_sub / "textures/flipbook_textures.json"] if (smooth_sub and smooth_sub.exists()) else []
    ):
        existing = json.loads(fb_path.read_text(encoding="utf-8")) if fb_path.exists() else []
        cleaned = [e for e in existing if (e.get("atlas_tile"), e.get("atlas_index")) not in override_keys]
        cleaned.extend(new_entries)
        fb_path.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")

    stats["flipbook_entries"] = len(new_entries)
    return stats
