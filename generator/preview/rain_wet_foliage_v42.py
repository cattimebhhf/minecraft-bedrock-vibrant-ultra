"""
rain_wet_foliage_v42.py — v4.2 Realistic Overcast Rain, Dynamic Sky-Exposed Wet Puddles/Ripples & Wet Ground/Bark PBR:

Combines ALL native Bedrock 1.21.120+ / 26.x Vibrant Visuals rain realism systems together:
  1. PHOTOREALISTIC 512x512 RGBA `textures/environment/weather.png`:
     - 100% UV-faithful to Mojang's 32x32 weather sheet (rows 0..3 snow, 4..19 rain, 20..31 swatches):
       * Rows 0..2: Delicate crisp 6-point hexagonal crystal snowflakes.
       * Rows 4..19 (seamlessly wrapping 256px rain band): 24 sleek, multi-depth translucent
         silver-crystal rain streaks with glistening teardrop heads and soft motion-blur tails
         (zero chunky vanilla blue blocks!).
       * Rows 20..31: Exact Mojang weather reference swatches preserved 100% verbatim.
  2. 100% DYNAMIC RAIN-ONLY SKY-EXPOSED WET PUDDLES, EXPANDING WATER RIPPLES & SPLASH CROWNS:
     - `particles/rain_splash.json` (`minecraft:rain_splash_particle`) + `textures/particle/rain_splash_crown.png`
       (4-frame 128x512 translucent crystal droplet splash crown, `particles_blend`)!
     - Chains via `minecraft:particle_lifetime_events` (`timeline: {"0.0": "spawn_puddle"}`) to:
       `particles/rain_wet_puddle.json` (`vibrant_ultra:rain_wet_puddle`) + `textures/particle/rain_puddle_ripple.png`
       (8-frame 128x1024 flat horizontal `emitter_transform_xz` glossy wet puddle + expanding concentric
       crystal water ripples that spawn EXCLUSIVELY while raining and ONLY on sky-exposed horizontal
       surfaces — ground, paths, stone, roofs, AND top of exposed tree canopies — NEVER indoors!).
  3. PHYSICALLY BALANCED PBR WET-SHEEN MICRO-PUDDLES ON GROUND & RAIN-RUNOFF GLOSS ON TREE BARK:
     - Sculpted hollow-aligned micro-puddles (~30..44% coverage) on outdoor ground, grass, dirt, mud,
       paths, gravel, sand, cobblestone, stone, stonebrick, deepslate, tuff, brick & wood planks:
       mirror-gloss wet roughness (R=6..16) + 52% flattened meniscus normal inside puddles while keeping
       raised dry grains/stones naturally crisp (R=48..96) & preserving 100% exact grayscale albedos!
     - Exposed tree trunks (`log_*`, `stripped_*_log*`, `cherry_log*`, `mangrove_log*`, `pale_oak_log*`,
       `poplar_log*`): anisotropic vertical rainwater runoff streams (R=12..28 glossy wet bark sheen)
       contrasting against deep dry bark crevices (R=96..152), plus pooled glossy wet sheen on `*_top` ends!
"""

from __future__ import annotations

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from generator.core.pbr import renormalize_normal

REF_WEATHER_PNG = Path(
    "/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack/textures/environment/weather.png"
)


# ---------------------------------------------------------------------------
# Fast Deterministic Periodic FBM Helpers (Seamless Tiling)
# ---------------------------------------------------------------------------

def _hash_seed(name: str) -> int:
    return int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16)


def _periodic_value_noise_2d(
    h: int, w: int, px: int, py: int, seed: int
) -> np.ndarray:
    """Fast seamless periodic 2D value noise with Hermite smoothing on an (h, w) grid."""
    rng = np.random.default_rng(seed)
    grid = rng.random((py, px), dtype=np.float32)

    x = (np.arange(w, dtype=np.float32) / float(w)) * px
    y = (np.arange(h, dtype=np.float32) / float(h)) * py

    x0 = np.floor(x).astype(np.int32) % px
    x1 = (x0 + 1) % px
    tx = (x - np.floor(x)).astype(np.float32)
    sx = tx * tx * (3.0 - 2.0 * tx)

    y0 = np.floor(y).astype(np.int32) % py
    y1 = (y0 + 1) % py
    ty = (y - np.floor(y)).astype(np.float32)
    sy = ty * ty * (3.0 - 2.0 * ty)

    g00 = grid[y0[:, None], x0[None, :]]
    g10 = grid[y0[:, None], x1[None, :]]
    g01 = grid[y1[:, None], x0[None, :]]
    g11 = grid[y1[:, None], x1[None, :]]

    top = g00 * (1.0 - sx[None, :]) + g10 * sx[None, :]
    bot = g01 * (1.0 - sx[None, :]) + g11 * sx[None, :]
    return top * (1.0 - sy[:, None]) + bot * sy[:, None]


def _periodic_fbm(
    h: int,
    w: int,
    base_px: int,
    base_py: int,
    octaves: int,
    seed: int,
) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    px, py = base_px, base_py
    for i in range(octaves):
        acc += amp * _periodic_value_noise_2d(h, w, px, py, seed + i * 9973)
        norm += amp
        amp *= 0.52
        px = min(w, px * 2)
        py = min(h, py * 2)
    return acc / max(norm, 1e-6)


# ---------------------------------------------------------------------------
# 1. PHOTOREALISTIC 512x512 RGBA `textures/environment/weather.png`
# ---------------------------------------------------------------------------

def _draw_snowflake_crystal(
    rgba: np.ndarray, cx: float, cy: float, radius: float, rot: float, alpha_scale: float
) -> None:
    """Render a crisp 6-point hexagonal crystal snowflake into rgba (y in [0, 60])."""
    h, w, _ = rgba.shape
    x0 = max(0, int(cx - radius - 4))
    x1 = min(w, int(cx + radius + 5))
    y0 = max(0, int(cy - radius - 4))
    y1 = min(min(h, 60), int(cy + radius + 5))
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx) - rot

    # 6-fold angular symmetry: fold angle into [-pi/6, pi/6]
    sector = math.pi / 3.0
    ang_f = np.abs(((ang + sector * 0.5) % sector) - sector * 0.5)

    # Distance from nearest main crystal arm & radial distance along arm
    d_arm = rr * np.sin(ang_f)
    r_along = rr * np.cos(ang_f)

    arm_w = np.clip(1.65 - 0.85 * (r_along / max(radius, 1.0)), 0.65, 1.8)
    main_arm = np.clip(1.0 - d_arm / arm_w, 0.0, 1.0) * np.clip(1.0 - (rr / radius) ** 4.0, 0.0, 1.0)

    # Delicate side dendrites at 45% and 74% radius angled at 60 deg
    dend = np.zeros_like(main_arm)
    for frac, b_len in ((0.44, 0.34), (0.72, 0.24)):
        bx = r_along - radius * frac
        by = d_arm
        # Project along 60-degree dendrite vector (cos60=0.5, sin60=0.866)
        proj = bx * 0.5 + by * 0.8660254
        perp = np.abs(-bx * 0.8660254 + by * 0.5)
        seg = (proj >= 0.0) & (proj <= radius * b_len)
        dend = np.maximum(dend, np.where(seg, np.clip(1.0 - perp / 1.15, 0.0, 1.0), 0.0))

    # Crisp luminous hexagonal crystal core
    core = np.exp(-((rr / max(radius * 0.26, 1.0)) ** 2.0)) * 0.95
    halo = np.exp(-((rr / max(radius * 0.92, 1.0)) ** 2.0)) * 0.22

    cov = np.clip(np.maximum(np.maximum(main_arm, dend * 0.82), core) + halo, 0.0, 1.0)
    a_new = np.clip(cov * alpha_scale, 0.0, 1.0)

    # Alpha-over composition in icy silver-white
    dst = rgba[y0:y1, x0:x1]
    a_old = dst[..., 3]
    out_a = a_new + a_old * (1.0 - a_new)
    safe_a = np.maximum(out_a, 1e-6)
    src_r = 0.96 + 0.04 * core
    src_g = 0.985 + 0.015 * core
    src_b = 1.00
    dst[..., 0] = (src_r * a_new + dst[..., 0] * a_old * (1.0 - a_new)) / safe_a
    dst[..., 1] = (src_g * a_new + dst[..., 1] * a_old * (1.0 - a_new)) / safe_a
    dst[..., 2] = (src_b * a_new + dst[..., 2] * a_old * (1.0 - a_new)) / safe_a
    dst[..., 3] = out_a


def generate_photorealistic_weather_png_v42(size: int = 512) -> Image.Image:
    """
    Build a 512x512 RGBA `textures/environment/weather.png` strictly UV-faithful to Mojang's
    32x32 sheet:
      - Rows 0..3   (y in [0, 64)):    Crisp 6-point crystal snowflakes
      - Rows 4..19  (y in [64, 320)):  24 multi-depth sleek translucent crystal rain streaks
                                       (seamlessly wrapping modulo 256px vertically!)
      - Rows 20..31 (y in [320, 512)): Exact Mojang reference swatches (16x NEAREST)
    """
    scale = size // 32
    rgba = np.zeros((size, size, 4), dtype=np.float32)

    # --- A. Rows 0..2: Crisp 6-point hexagonal crystal snowflakes ---
    snow_specs = [
        (1.5, 1.5, 17.5, 0.12, 0.96),
        (5.5, 1.4, 15.5, 0.52, 0.92),
        (9.5, 1.6, 10.5, 0.25, 0.85),
        (13.5, 1.5, 18.0, 0.40, 0.96),
        (17.5, 1.4, 15.0, 0.08, 0.92),
        (21.5, 1.6, 10.5, 0.68, 0.85),
        (25.5, 1.5, 17.5, 0.30, 0.96),
        (29.5, 1.4, 15.5, 0.55, 0.92),
    ]
    for vx, vy, rad, rot, ascale in snow_specs:
        _draw_snowflake_crystal(rgba, vx * scale, vy * scale, rad * (size / 512.0), rot, ascale)

    # Strictly clear row 3 seam so snow never leaks into rain band
    rgba[int(3.75 * scale) : 4 * scale, :, :] = 0.0

    # --- B. Rows 4..19 (256px tall seamless rain band): 32 sleek realistic translucent rain streaks ---
    rain_y0 = 4 * scale
    rain_h = 16 * scale  # 256px at 512
    yy_r = np.arange(rain_h, dtype=np.float32)[:, None]
    xx_r = np.arange(size, dtype=np.float32)[None, :]
    rain_buf = np.zeros((rain_h, size, 4), dtype=np.float32)

    rng = np.random.default_rng(42026)
    # 10 foreground sleek rain filaments + 22 fine layered background drizzle threads (zero meteor dots!)
    hero_cols = [1.4, 4.6, 7.8, 11.0, 14.2, 17.4, 20.6, 23.8, 27.0, 30.2]
    streaks: List[Tuple[float, float, float, float, float, float]] = []
    # (cx, y_head, length, half_width, peak_alpha, brightness)
    for hc in hero_cols:
        cx = (hc + float(rng.uniform(-0.35, 0.35))) * scale
        y_head = float(rng.uniform(0.0, rain_h))
        length = float(rng.uniform(96.0, 152.0)) * (size / 512.0)
        hw = float(rng.uniform(1.65, 2.35)) * (size / 512.0)
        pa = float(rng.uniform(0.56, 0.72))
        br = float(rng.uniform(0.90, 0.99))
        streaks.append((cx, y_head, length, hw, pa, br))

    for j in range(22):
        cx = (((j + 0.5) / 22.0) * size + float(rng.uniform(-6.0, 6.0))) % size
        y_head = float(rng.uniform(0.0, rain_h))
        length = float(rng.uniform(54.0, 118.0)) * (size / 512.0)
        hw = float(rng.uniform(0.95, 1.55)) * (size / 512.0)
        pa = float(rng.uniform(0.28, 0.48))
        br = float(rng.uniform(0.78, 0.91))
        streaks.append((cx, y_head, length, hw, pa, br))

    for cx, y_head, length, hw, pa, br in streaks:
        # Distance UPWARD behind the falling lower edge (wrapping seamlessly mod rain_h!)
        dist_up = (y_head - yy_r) % rain_h
        in_streak = dist_up <= length
        t = np.clip(dist_up / max(length, 1.0), 0.0, 1.0)  # 0 at lower falling end, 1 at upper tail

        # Subtle aerodynamic storm wind-slant (2.2px over streak length, wrapping seamlessly in X)
        x_curve = cx - 2.2 * t * (size / 512.0)
        dx = ((xx_r - x_curve + size * 0.5) % size) - size * 0.5

        # Uniform sleek liquid filament (gently rounded ends — NO big glowing comet head!)
        width_t = hw * (1.02 - 0.35 * t)
        cross = np.exp(-((dx / np.maximum(width_t, 0.55)) ** 2.0))

        # Smooth natural motion-blur envelope: soft fade-in at bottom (0..0.14), silky linear fade upward (0.14..1.0)
        lead_soft = np.clip(t / 0.12, 0.0, 1.0) ** 0.75
        tail_fade = (1.0 - t) ** 1.15
        vert_env = np.where(in_streak, lead_soft * tail_fade * 1.18, 0.0)
        # Subtle delicate shimmer along the lower-mid body (natural overcast refraction!)
        mid_glint = np.where(in_streak, np.exp(-(((t - 0.22) / 0.18) ** 2.0)) * cross * 0.22, 0.0)

        alpha_s = np.clip(cross * vert_env * pa + mid_glint * pa, 0.0, 0.78)
        # Natural cool silvery overcast rain color (blends cleanly with moody storm sky!)
        core_w = np.clip(cross * (1.0 - t * 0.55) * 0.55 + mid_glint * 0.8, 0.0, 1.0)
        sr = np.clip((0.70 + 0.24 * core_w) * br, 0.0, 1.0)
        sg = np.clip((0.78 + 0.18 * core_w) * br, 0.0, 1.0)
        sb = np.clip((0.88 + 0.11 * core_w) * br, 0.0, 1.0)

        a_old = rain_buf[..., 3]
        out_a = alpha_s + a_old * (1.0 - alpha_s)
        safe_a = np.maximum(out_a, 1e-6)
        rain_buf[..., 0] = (sr * alpha_s + rain_buf[..., 0] * a_old * (1.0 - alpha_s)) / safe_a
        rain_buf[..., 1] = (sg * alpha_s + rain_buf[..., 1] * a_old * (1.0 - alpha_s)) / safe_a
        rain_buf[..., 2] = (sb * alpha_s + rain_buf[..., 2] * a_old * (1.0 - alpha_s)) / safe_a
        rain_buf[..., 3] = out_a

    rgba[rain_y0 : rain_y0 + rain_h, :, :] = rain_buf

    out_u8 = np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8)

    # --- C. Rows 20..31: Preserve exact Mojang vanilla reference swatches verbatim (16x NEAREST) ---
    if REF_WEATHER_PNG.exists():
        ref_im = Image.open(REF_WEATHER_PNG).convert("RGBA")
        ref_up = np.asarray(ref_im.resize((size, size), Image.Resampling.NEAREST))
        out_u8[20 * scale :, :, :] = ref_up[20 * scale :, :, :]

    return Image.fromarray(out_u8, mode="RGBA")


# ---------------------------------------------------------------------------
# 2. DYNAMIC RAIN-ONLY WET PUDDLE RIPPLES & SPLASH CROWN PARTICLES
# ---------------------------------------------------------------------------

def generate_rain_puddle_ripple_strip_v42(frame_w: int = 128, n_frames: int = 8) -> Image.Image:
    """
    8-frame (128x1024 RGBA) flat horizontal glossy wet-puddle & expanding concentric water ripple strip.
    Laid flat (`emitter_transform_xz`) on sky-exposed ground, stone, grass, wood & tree leaves ONLY while raining:
      - Organic glossy wet sheen puddle base with overcast sky specular reflection crescent
      - Delicate translucent expanding concentric water ripple rings with 3D meniscus contrast
      - Strict zero alpha along outer margin (r >= 0.94) so zero square edges ever appear!
    """
    u = (np.arange(frame_w, dtype=np.float32) + 0.5) / frame_w * 2.0 - 1.0
    uu, vv = np.meshgrid(u, u)
    rr = np.sqrt(uu * uu + vv * vv)
    ang = np.arctan2(vv, uu)

    # Organic slightly irregular puddle silhouette (never a stiff geometric disk!)
    wobble = (
        1.0
        + 0.095 * np.sin(ang * 3.0 + 0.7)
        + 0.060 * np.cos(ang * 5.0 - 1.3)
        + 0.035 * np.sin(ang * 7.0 + 2.4)
    )
    r_org = rr / wobble

    # Soft circular mask strictly clamping outer edges to 0
    edge_kill = np.clip((0.95 - rr) / 0.16, 0.0, 1.0) ** 1.6

    # Directional overcast sky sheen highlight (upper-left glossy wet reflection gradient)
    sky_dir = np.clip(0.58 - 0.42 * uu - 0.38 * vv, 0.0, 1.0) ** 1.35

    strip = np.zeros((frame_w * n_frames, frame_w, 4), dtype=np.uint8)
    for f in range(n_frames):
        t = f / float(max(n_frames - 1, 1))

        # Smooth wet-puddle sheen lifecycle: appears cleanly on raindrop hit, glistens wide, dries softly
        sheen_env = math.sin(min(1.0, t / 0.16) * math.pi * 0.5) * (1.0 - max(0.0, (t - 0.62) / 0.38) ** 1.35)
        puddle_r = 0.60 + 0.24 * (t ** 0.50)
        puddle_body = np.clip(1.0 - (r_org / puddle_r) ** 2.4, 0.0, 1.0) ** 1.2
        # Glossy wet sheen reflection film across puddle interior (makes ground & leaves visibly shine wet!)
        sheen_alpha = puddle_body * (0.24 + 0.28 * sky_dir) * sheen_env

        # Primary expanding water ripple ring (delicate translucent specular crest + subtle dark inner trough)
        r1 = 0.10 + 0.74 * (t ** 0.74)
        w1 = 0.038 + 0.018 * t
        ring1_crest = np.exp(-(((rr - r1) / w1) ** 2.0)) * (1.0 - 0.76 * t)
        ring1_trough = np.exp(-(((rr - (r1 - w1 * 1.15)) / (w1 * 0.9)) ** 2.0)) * (1.0 - 0.78 * t)

        # Secondary echo ripple ring emerging cleanly from center at t > 0.18
        if t > 0.18:
            t2 = (t - 0.18) / 0.82
            r2 = 0.06 + 0.56 * (t2 ** 0.78)
            w2 = 0.032 + 0.015 * t2
            ring2_crest = np.exp(-(((rr - r2) / w2) ** 2.0)) * (1.0 - t2) * 0.64
        else:
            ring2_crest = np.zeros_like(rr)

        # Crisp center raindrop impact glint on frames 0..1
        impact_glint = np.exp(-((rr / 0.11) ** 2.0)) * max(0.0, 1.0 - t * 3.8) * 0.72

        crest_total = np.clip(ring1_crest * 0.74 + ring2_crest * 0.64 + impact_glint, 0.0, 1.0)
        total_alpha = np.clip((sheen_alpha + crest_total * 0.66 + ring1_trough * 0.14) * edge_kill, 0.0, 0.78)

        # Color: glossy wet-mirror sky reflection (cool silver-slate puddle sheen + delicate crystal ripple crests!)
        base_r = 0.58 + 0.28 * sky_dir - 0.18 * ring1_trough
        base_g = 0.66 + 0.25 * sky_dir - 0.16 * ring1_trough
        base_b = 0.78 + 0.20 * sky_dir - 0.14 * ring1_trough

        mix_c = np.clip(crest_total / np.maximum(crest_total + sheen_alpha + 1e-4, 1e-4), 0.0, 1.0)
        fr = np.clip(base_r * (1.0 - mix_c) + 0.93 * mix_c, 0.0, 1.0)
        fg = np.clip(base_g * (1.0 - mix_c) + 0.96 * mix_c, 0.0, 1.0)
        fb = np.clip(base_b * (1.0 - mix_c) + 1.00 * mix_c, 0.0, 1.0)

        y0, y1 = f * frame_w, (f + 1) * frame_w
        strip[y0:y1, :, 0] = np.clip(np.round(fr * 255.0), 0, 255).astype(np.uint8)
        strip[y0:y1, :, 1] = np.clip(np.round(fg * 255.0), 0, 255).astype(np.uint8)
        strip[y0:y1, :, 2] = np.clip(np.round(fb * 255.0), 0, 255).astype(np.uint8)
        strip[y0:y1, :, 3] = np.clip(np.round(total_alpha * 255.0), 0, 255).astype(np.uint8)

    return Image.fromarray(strip, mode="RGBA")


def generate_rain_splash_crown_strip_v42(frame_w: int = 128, n_frames: int = 4) -> Image.Image:
    """
    4-frame (128x512 RGBA) delicate upward-spraying crystal water splash crown droplets
    replacing vanilla's chunky blue 8x8 rain splash square!
    """
    u = (np.arange(frame_w, dtype=np.float32) + 0.5) / frame_w * 2.0 - 1.0
    v = (np.arange(frame_w, dtype=np.float32) + 0.5) / frame_w * 2.0 - 1.0  # -1 top, +1 bottom
    uu, vv = np.meshgrid(u, v)

    # 7 parabolic droplet arcs (vx, vy_init, drop_rad, brightness)
    drops = [
        (-0.52, -0.78, 0.068, 0.96),
        (-0.30, -1.06, 0.076, 1.00),
        (-0.08, -1.20, 0.064, 0.98),
        ( 0.14, -1.12, 0.074, 1.00),
        ( 0.36, -0.96, 0.070, 0.96),
        ( 0.56, -0.74, 0.062, 0.92),
        ( 0.02, -0.82, 0.058, 0.94),
    ]

    strip = np.zeros((frame_w * n_frames, frame_w, 4), dtype=np.uint8)
    for f in range(n_frames):
        t = (f + 0.35) / float(n_frames + 0.2)
        fade = 1.0 - (f / float(n_frames)) ** 1.35

        cov = np.zeros_like(uu)
        glint = np.zeros_like(uu)

        # Delicate mist crown base on frames 0..1
        if f <= 1:
            base_d = ((uu / (0.28 + 0.18 * t)) ** 2.0) + (((vv - 0.62) / (0.14 + 0.06 * t)) ** 2.0)
            cov = np.maximum(cov, np.exp(-base_d * 1.4) * (0.68 - 0.25 * f))

        # Parabolic flying water droplets
        for vx, vy0, rad, br in drops:
            px = vx * t * 1.25
            py = 0.68 + vy0 * t + 0.92 * (t * t)
            r_cur = rad * (1.0 - 0.25 * t)
            d2 = ((uu - px) / r_cur) ** 2.0 + ((vv - py) / (r_cur * 1.28)) ** 2.0
            bead = np.exp(-d2 * 1.35) * fade * br
            cov = np.maximum(cov, bead)
            # Specular highlight dot on top-left of each water bead
            g2 = ((uu - (px - r_cur * 0.28)) / (r_cur * 0.45)) ** 2.0 + (
                (vv - (py - r_cur * 0.32)) / (r_cur * 0.45)
            ) ** 2.0
            glint = np.maximum(glint, np.exp(-g2 * 1.8) * fade)

        # Strict soft border kill
        border = np.clip((0.94 - np.maximum(np.abs(uu), np.abs(vv))) / 0.10, 0.0, 1.0)
        alpha = np.clip(cov * 0.88 * border, 0.0, 0.92)
        fr = np.clip(0.78 + 0.22 * glint, 0.0, 1.0)
        fg = np.clip(0.88 + 0.12 * glint, 0.0, 1.0)
        fb = np.clip(0.96 + 0.04 * glint, 0.0, 1.0)

        y0, y1 = f * frame_w, (f + 1) * frame_w
        strip[y0:y1, :, 0] = np.clip(np.round(fr * 255.0), 0, 255).astype(np.uint8)
        strip[y0:y1, :, 1] = np.clip(np.round(fg * 255.0), 0, 255).astype(np.uint8)
        strip[y0:y1, :, 2] = np.clip(np.round(fb * 255.0), 0, 255).astype(np.uint8)
        strip[y0:y1, :, 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)

    return Image.fromarray(strip, mode="RGBA")


def _build_rain_splash_particle_json() -> dict:
    """
    Native Bedrock override for `minecraft:rain_splash_particle`:
    - Spawns EXCLUSIVELY during rain and ONLY on sky-exposed block top surfaces (ground, stone,
      grass, paths, roofs, AND exposed tree canopies — NEVER indoors or under roofs!).
    - Renders our crisp 4-frame crystal splash crown (`particles_blend`) AND triggers
      `vibrant_ultra:rain_wet_puddle` at t=0.0 directly on the raindrop impact point!
    """
    return {
        "format_version": "1.10.0",
        "particle_effect": {
            "description": {
                "identifier": "minecraft:rain_splash_particle",
                "basic_render_parameters": {
                    "material": "particles_blend",
                    "texture": "textures/particle/rain_splash_crown",
                },
            },
            "events": {
                "spawn_puddle": {
                    "particle_effect": {
                        "effect": "vibrant_ultra:rain_wet_puddle",
                        "type": "particle",
                    }
                }
            },
            "components": {
                "minecraft:emitter_lifetime_expression": {},
                "minecraft:emitter_rate_manual": {"max_particles": 420},
                "minecraft:emitter_shape_point": {},
                "minecraft:particle_initial_speed": -6,
                "minecraft:particle_lifetime_expression": {
                    "max_lifetime": "Math.random(0.18, 0.24)"
                },
                "minecraft:particle_lifetime_events": {
                    "timeline": {
                        "0.0": "spawn_puddle"
                    }
                },
                "minecraft:particle_motion_collision": {
                    "collision_drag": 10,
                    "coefficient_of_restitution": 0.1,
                    "collision_radius": 0.01,
                    "events": [],
                },
                "minecraft:particle_motion_dynamic": {
                    "linear_acceleration": [
                        0,
                        "30.0 + variable.particle_random_2 * 60.0 - variable.particle_age * 480.0",
                        0,
                    ],
                    "linear_drag_coefficient": 20,
                },
                "minecraft:particle_appearance_billboard": {
                    "size": [
                        "0.15 + variable.particle_random_1 * 0.08",
                        "0.15 + variable.particle_random_1 * 0.08",
                    ],
                    "facing_camera_mode": "lookat_xyz",
                    "uv": {
                        "texture_width": 128,
                        "texture_height": 512,
                        "flipbook": {
                            "base_UV": [0, 0],
                            "size_UV": [128, 128],
                            "step_UV": [0, 128],
                            "frames_per_second": 18,
                            "max_frame": 4,
                            "stretch_to_lifetime": True,
                        },
                    },
                },
                "minecraft:particle_appearance_lighting": {},
                "minecraft:particle_appearance_tinting": {
                    "color": [0.92, 0.96, 1.0, 0.92]
                },
            },
        },
    }


def _build_rain_wet_puddle_particle_json() -> dict:
    """
    Custom flat horizontal (`emitter_transform_xz`) glossy wet puddle + expanding concentric
    water ripple particle spawned ONLY when rain hits sky-exposed ground or tree canopies!
    """
    return {
        "format_version": "1.10.0",
        "particle_effect": {
            "description": {
                "identifier": "vibrant_ultra:rain_wet_puddle",
                "basic_render_parameters": {
                    "material": "particles_blend",
                    "texture": "textures/particle/rain_puddle_ripple",
                },
            },
            "components": {
                "minecraft:emitter_lifetime_once": {"active_time": 0.05},
                "minecraft:emitter_rate_instant": {"num_particles": 1},
                "minecraft:emitter_shape_point": {"offset": [0.0, 0.025, 0.0]},
                "minecraft:particle_initial_speed": 0,
                "minecraft:particle_initial_spin": {
                    "rotation": "Math.random(0, 360)"
                },
                "minecraft:particle_lifetime_expression": {
                    "max_lifetime": "Math.random(1.15, 1.75)"
                },
                "minecraft:particle_appearance_billboard": {
                    "size": [
                        "(0.30 + variable.particle_random_1 * 0.24) * (0.72 + 0.28 * Math.min(1.0, variable.particle_age * 4.0))",
                        "(0.30 + variable.particle_random_1 * 0.24) * (0.72 + 0.28 * Math.min(1.0, variable.particle_age * 4.0))",
                    ],
                    "facing_camera_mode": "emitter_transform_xz",
                    "uv": {
                        "texture_width": 128,
                        "texture_height": 1024,
                        "flipbook": {
                            "base_UV": [0, 0],
                            "size_UV": [128, 128],
                            "step_UV": [0, 128],
                            "frames_per_second": 6,
                            "max_frame": 8,
                            "stretch_to_lifetime": True,
                        },
                    },
                },
                "minecraft:particle_appearance_lighting": {},
                "minecraft:particle_appearance_tinting": {
                    "color": {
                        "interpolant": "variable.particle_age / variable.particle_lifetime",
                        "gradient": {
                            "0.0": [0.90, 0.95, 1.0, 0.0],
                            "0.08": [0.92, 0.96, 1.0, 0.88],
                            "0.68": [0.88, 0.93, 0.98, 0.74],
                            "1.0": [0.85, 0.90, 0.96, 0.0],
                        },
                    }
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# 3. PHYSICALLY BALANCED PBR WET-SHEEN MICRO-PUDDLES (GROUND) & WET TREE BARK
# ---------------------------------------------------------------------------

_GROUND_STONE_EXACT = {
    "stone", "cobblestone", "cobblestone_mossy",
    "stonebrick", "stonebrick_mossy", "stonebrick_cracked",
    "stone_andesite", "stone_granite", "stone_diorite", "tuff",
    "brick", "mud_bricks", "deepslate", "deepslate_top", "cobbled_deepslate",
    "grass_path_top", "mud", "packed_mud", "farmland_wet",
}

_HONED_WET_STONE_EXACT = {
    "stonebrick_carved", "stone_andesite_smooth", "stone_granite_smooth", "stone_diorite_smooth",
    "tuff_bricks", "polished_tuff",
    "deepslate_bricks", "cracked_deepslate_bricks", "deepslate_tiles", "cracked_deepslate_tiles",
    "polished_deepslate",
}

_GROUND_EARTH_EXACT = {
    "grass_top", "grass_carried", "dirt", "coarse_dirt", "dirt_podzol_top",
    "moss_block", "pale_moss_block", "mycelium_top", "gravel", "sand", "red_sand",
    "clay", "rooted_dirt",
}


def _classify_wet_pbr_block(rel_no_ext: str, stem: str) -> Optional[str]:
    """Return 'ground_stone', 'honed_wet_stone', 'ground_earth', 'bark_side', 'bark_top', or None."""
    low = stem.lower()
    if any(k in low for k in ("lava", "magma", "netherrack", "crimson", "warped", "end_", "purpur", "obsidian", "ore", "glass", "water", "ice")):
        return None
    if low in _HONED_WET_STONE_EXACT:
        return "honed_wet_stone"
    if low in _GROUND_STONE_EXACT or low.startswith("planks_"):
        return "ground_stone"
    if low in _GROUND_EARTH_EXACT:
        return "ground_earth"
    # Exposed Overworld tree bark & stripped logs (vertical rain runoff vs pooled wet top!)
    is_log = (
        low.startswith("log_")
        or low.startswith("stripped_") and ("log" in low or "wood" in low)
        or low.endswith("_log")
        or low.endswith("_log_side")
        or low.endswith("_log_top")
        or low in ("cherry_log_side", "cherry_log_top", "mangrove_log_side", "mangrove_log_top",
                   "pale_oak_log_side", "pale_oak_log_top", "poplar_log", "poplar_log_top")
    )
    if is_log:
        return "bark_top" if low.endswith("_top") else "bark_side"
    return None


def _apply_wet_pbr_to_texture_set(ts_path: Path, blocks_root: Path) -> Optional[str]:
    """
    Sculpt HIGH-CONTRAST physically realistic PBR wet micro-puddles (ground/stone/paths/planks)
    and vertical rainwater runoff streaks (tree bark) onto MERS + Normal maps WITHOUT altering
    albedos:
      - Dry raised stone/brick/soil/bark ridges stay genuinely MATTE (R=136..204) so sunny days
        never look plastic-coated!
      - Honed architectural tiles (deepslate_bricks, polished_deepslate, smooth stones) preserve
        RTX honed satin (R=66..90) outside puddles!
      - Sculpted pooled hollows & vertical rain streams (~28..38% coverage) drop cleanly to
        mirror-gloss water (R=6..18) + flattened meniscus normal so Vibrant Visuals renders razor-crisp
        sky/cloud/tree reflections right inside the wet puddles & rain-slick bark channels!
    """
    rel_no_ext = ts_path.relative_to(blocks_root).as_posix().replace(".texture_set.json", "")
    stem = ts_path.name.replace(".texture_set.json", "")
    kind = _classify_wet_pbr_block(rel_no_ext, stem)
    if kind is None:
        return None

    try:
        ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    ts = ts_data.get("minecraft:texture_set", {})
    col_ref = ts.get("color")
    mer_key = "metalness_emissive_roughness_subsurface" if "metalness_emissive_roughness_subsurface" in ts else "metalness_emissive_roughness"
    mer_ref = ts.get(mer_key)
    nrm_ref = ts.get("normal")
    if not (isinstance(col_ref, str) and isinstance(mer_ref, str)):
        return None

    parent = ts_path.parent
    col_p = parent / f"{col_ref}.png"
    mer_p = parent / f"{mer_ref}.png"
    nrm_p = (parent / f"{nrm_ref}.png") if isinstance(nrm_ref, str) else None
    if not (col_p.exists() and mer_p.exists()):
        return None

    col_arr = np.asarray(Image.open(col_p).convert("RGBA"), dtype=np.float32) / 255.0
    mer_im = Image.open(mer_p)
    mer_mode = mer_im.mode
    mer_arr = np.asarray(mer_im, dtype=np.float32).copy()
    if mer_arr.ndim != 3 or mer_arr.shape[2] < 3:
        return None

    h, w = mer_arr.shape[:2]
    if h != w:
        return None

    if col_arr.shape[:2] != (h, w):
        col_im_r = Image.open(col_p).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        col_rgb = np.asarray(col_im_r, dtype=np.float32) / 255.0
    else:
        col_rgb = col_arr[..., :3]

    luma = 0.299 * col_rgb[..., 0] + 0.587 * col_rgb[..., 1] + 0.114 * col_rgb[..., 2]
    l_lo = float(np.percentile(luma, 8))
    l_hi = float(np.percentile(luma, 92))
    l_norm = np.clip((luma - l_lo) / max(l_hi - l_lo, 0.06), 0.0, 1.0)
    seed = _hash_seed("v42_wet_" + rel_no_ext)

    normal_flatten = None

    if kind == "honed_wet_stone":
        # Honed architectural stone (deepslate_bricks, polished_deepslate): RTX satin (R=64..90) + 34% mirror puddles (R=6..13)!
        fbm = _periodic_fbm(h, w, 3, 3, 4, seed)
        basin = fbm * 0.78 + (1.0 - l_norm) * 0.22
        q_lo = float(np.quantile(basin, 0.62))
        q_hi = float(np.quantile(basin, 0.74))
        puddle = np.clip((basin - q_lo) / max(q_hi - q_lo, 0.04), 0.0, 1.0)
        puddle = puddle * puddle * (3.0 - 2.0 * puddle)

        dry_r = 64.0 + 26.0 * l_norm
        puddle_r = 6.0 + 7.0 * (1.0 - puddle)
        new_r = dry_r * (1.0 - puddle) + puddle_r * puddle
        normal_flatten = puddle * 0.58

    elif kind == "ground_stone":
        # Distinct organic pooled puddles in stone hollows & mortar basins (~34% mirror-wet vs 66% crisp matte stone!)
        fbm = _periodic_fbm(h, w, 3, 3, 4, seed)
        basin = fbm * 0.78 + (1.0 - l_norm) * 0.22
        q_lo = float(np.quantile(basin, 0.62))
        q_hi = float(np.quantile(basin, 0.74))
        puddle = np.clip((basin - q_lo) / max(q_hi - q_lo, 0.04), 0.0, 1.0)
        puddle = puddle * puddle * (3.0 - 2.0 * puddle)

        # Crisp dry matte stone (R=136..184) contrasting dramatically with mirror-gloss puddles (R=7..15)!
        dry_r = 136.0 + 48.0 * l_norm
        puddle_r = 7.0 + 8.0 * (1.0 - puddle)
        new_r = dry_r * (1.0 - puddle) + puddle_r * puddle
        normal_flatten = puddle * 0.62

    elif kind == "ground_earth":
        # Organic wet ground puddles (~28% mirror-gloss pools) resting on natural matte grass/soil (R=148..202)!
        fbm = _periodic_fbm(h, w, 3, 3, 4, seed)
        basin = fbm * 0.76 + (1.0 - l_norm) * 0.24
        q_lo = float(np.quantile(basin, 0.68))
        q_hi = float(np.quantile(basin, 0.79))
        puddle = np.clip((basin - q_lo) / max(q_hi - q_lo, 0.04), 0.0, 1.0)
        puddle = puddle * puddle * (3.0 - 2.0 * puddle)

        dry_r = 148.0 + 54.0 * l_norm
        puddle_r = 9.0 + 10.0 * (1.0 - puddle)
        new_r = dry_r * (1.0 - puddle) + puddle_r * puddle
        normal_flatten = puddle * 0.54

    elif kind == "bark_side":
        # Realistic narrow vertical rainwater runoff channels (~32% wet streams) down matte rough bark (R=156..206)!
        runoff = _periodic_fbm(h, w, 10, 2, 4, seed)
        stream_field = runoff * 0.68 + l_norm * 0.32
        q_lo = float(np.quantile(stream_field, 0.64))
        q_hi = float(np.quantile(stream_field, 0.76))
        wet_stream = np.clip((stream_field - q_lo) / max(q_hi - q_lo, 0.04), 0.0, 1.0)
        wet_stream = wet_stream * wet_stream * (3.0 - 2.0 * wet_stream)

        dry_bark_r = 156.0 + 50.0 * (1.0 - l_norm)
        wet_r = 14.0 + 12.0 * (1.0 - wet_stream)
        new_r = dry_bark_r * (1.0 - wet_stream) + wet_r * wet_stream
        normal_flatten = wet_stream * 0.34

    else:  # bark_top
        # Exposed horizontal cut log top: ~36% pooled wet sheen over natural matte wood rings!
        fbm = _periodic_fbm(h, w, 3, 3, 4, seed)
        basin = fbm * 0.75 + (1.0 - l_norm) * 0.25
        q_lo = float(np.quantile(basin, 0.60))
        q_hi = float(np.quantile(basin, 0.72))
        puddle = np.clip((basin - q_lo) / max(q_hi - q_lo, 0.04), 0.0, 1.0)
        puddle = puddle * puddle * (3.0 - 2.0 * puddle)

        dry_r = 142.0 + 48.0 * l_norm
        wet_r = 10.0 + 10.0 * (1.0 - puddle)
        new_r = dry_r * (1.0 - puddle) + wet_r * puddle
        normal_flatten = puddle * 0.48

    # Preserve M=0 non-metal mutex, E emissive, and SSS subsurface channels intact!
    mer_arr[..., 0] = 0.0
    mer_arr[..., 2] = np.clip(np.round(new_r), 6.0, 255.0)
    out_mer = np.clip(np.round(mer_arr), 0, 255).astype(np.uint8)
    Image.fromarray(out_mer, mode=mer_mode).save(mer_p, format="PNG", compress_level=5)

    # Smooth water-meniscus flattening on normal map inside wet puddles (keeps dry stones/bark 100% 3D!)
    if normal_flatten is not None and nrm_p is not None and nrm_p.exists():
        n_im = Image.open(nrm_p).convert("RGB")
        n_arr = np.asarray(n_im, dtype=np.float32)
        if n_arr.shape[:2] == (h, w):
            flat = np.array([128.0, 128.0, 255.0], dtype=np.float32)[None, None, :]
            k = normal_flatten[..., None]
            blended = n_arr * (1.0 - k) + flat * k
            renorm = renormalize_normal(np.clip(np.round(blended), 0, 255).astype(np.uint8))
            Image.fromarray(renorm, mode="RGB").save(nrm_p, format="PNG", compress_level=5)

    return kind


def install_rain_wet_foliage_v42(stage_root: Path) -> Dict[str, int]:
    """
    Install the complete v4.2 Wet Leaves, Overcast Rain, Dynamic Puddles & Wet Ground/Bark PBR suite:
      1. 512x512 RGBA photorealistic `textures/environment/weather.png`
      2. Dynamic rain-only sky-exposed wet puddle ripples + splash crowns (`particles/` + `textures/particle/`)
      3. Physically balanced PBR wet micro-puddles on ground/stone/paths/planks & rain-slick tree bark
    """
    env_dir = stage_root / "textures/environment"
    ptex_dir = stage_root / "textures/particle"
    part_dir = stage_root / "particles"
    env_dir.mkdir(parents=True, exist_ok=True)
    ptex_dir.mkdir(parents=True, exist_ok=True)
    part_dir.mkdir(parents=True, exist_ok=True)

    # 1. Photorealistic 512x512 weather.png
    weather_im = generate_photorealistic_weather_png_v42(size=512)
    weather_im.save(env_dir / "weather.png", format="PNG", compress_level=6)

    # 2. Dynamic rain-only particle sprites & JSONs
    puddle_strip = generate_rain_puddle_ripple_strip_v42(frame_w=128, n_frames=8)
    puddle_strip.save(ptex_dir / "rain_puddle_ripple.png", format="PNG", compress_level=6)

    splash_strip = generate_rain_splash_crown_strip_v42(frame_w=128, n_frames=4)
    splash_strip.save(ptex_dir / "rain_splash_crown.png", format="PNG", compress_level=6)

    (part_dir / "rain_splash.json").write_text(
        json.dumps(_build_rain_splash_particle_json(), indent=2) + "\n", encoding="utf-8"
    )
    (part_dir / "rain_wet_puddle.json").write_text(
        json.dumps(_build_rain_wet_puddle_particle_json(), indent=2) + "\n", encoding="utf-8"
    )

    # 3. Parallel PBR wet-sheen micro-puddles on outdoor ground & rain-slick tree bark
    blocks_root = stage_root / "textures/blocks"
    all_ts = sorted(blocks_root.rglob("*.texture_set.json")) if blocks_root.exists() else []
    counts = {"ground_stone": 0, "honed_wet_stone": 0, "ground_earth": 0, "bark_side": 0, "bark_top": 0}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(lambda p: _apply_wet_pbr_to_texture_set(p, blocks_root), all_ts):
            if res is not None:
                counts[res] += 1

    return {
        "weather_png_px": 512,
        "particle_jsons": 2,
        "particle_textures": 2,
        "wet_ground_stone": counts["ground_stone"],
        "wet_honed_stone": counts["honed_wet_stone"],
        "wet_ground_earth": counts["ground_earth"],
        "wet_bark_side": counts["bark_side"],
        "wet_bark_top": counts["bark_top"],
        "wet_pbr_total": sum(counts.values()),
    }
