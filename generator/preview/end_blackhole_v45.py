"""
end_blackhole_v45.py — ONE SINGLE GIANT, COLORFUL, ANIMATED Java-IterationT Black Hole
& Orbiting Ringed Saturn Exoplanet for Minecraft Bedrock 1.21.130+ / 26.x Vibrant Visuals!

Why v4.5 solves the 16x16 repeating-blue-grid issue permanently (100% Native Pure Resource Pack!):
  - In Minecraft Bedrock 26.x Vibrant Visuals, `textures/environment/end_sky.png` is hardcoded-tiled
    16x16 per skybox cube face AND multiplied by a deep cobalt blue tint, while `cubemaps/` only
    overrides the Overworld sky.
  - Since Bedrock 1.21.130 (non-experimental, stable in 1.21.130–26.x!), Mojang added the official
    client-side Resource Pack Molang queries `query.entity_biome_has_any_tags('the_end')` and
    `query.entity_biome_has_any_identifier('minecraft:the_end')`.
  - Attaching 5 world-space sky particle emitters (`emitter_local_space: position=true, rotation=false`,
    `max_particles: 1` for each celestial hero!) directly to `minecraft:player` via an animation
    controller gated by:
      `query.is_local_player && !variable.is_paperdoll && !variable.map_face_icon &&
       (query.entity_biome_has_any_tags('the_end') || query.entity_biome_has_any_identifier('minecraft:the_end'))`
    renders:
      1. EXACTLY ONE (1) SINGLE colossal (~51 deg sky width) ray-traced IterationT Gargantua Black Hole
         (`512x8192` 16-frame @ 12 FPS seamless Keplerian swirling plasma flipbook, `particles_blend`)
         with pitch-black opaque event horizon shadow, incandescent photon ring, gravitationally lensed
         upper/lower Einstein arches, and full cinema spectrum colors (diamond-white, electric cyan,
         molten solar gold, fiery orange, ruby-crimson, radiant magenta & royal ultraviolet)!
      2. Synchronized 16-frame HDR Additive Relativistic Bloom Corona & Polar Energy Jets
         (`512x8192` @ 12 FPS, `particles_add`) that triggers real Vibrant Visuals HDR bloom!
      3. Wide slowly rotating Colorful Cosmic Galaxy Nebula backdrop (`1024x1024`, `particles_add`,
         60 FPS continuous sub-pixel rotation via `particle_initial_spin` + gentle scale breathing)!
      4. IterationT's iconic Giant Ringed Exoplanet (Saturn-like gas giant with glowing golden-cyan
         backlit atmospheric crescent, multi-band translucent icy rings with Cassini division, real
         planet shadow on rear rings, 8-frame ring-glint animation & smooth orbital motion via
         `particle_motion_parametric`)!
      5. Delicate animated drifting colorful cosmic stardust floating lazily overhead!
  - Works in BOTH First-Person and Third-Person, stays world-compass locked (`rotation: false`) while
    tracking player position (`position: true`, zero parallax drift, never clips obsidian pillars,
    always within 60.5 blocks so never culled even at 4-chunk mobile render distance), NEVER appears in
    Overworld or Nether, requires ZERO Behavior Packs / ZERO MB Loader / ZERO experimental toggles,
    and keeps Achievements 100% safe!
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from generator.core.noise import domain_warp_fbm, fbm, normalize01, smoothstep

REF_PLAYER_ENTITY = Path(
    "/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack/entity/player.entity.json"
)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _premultiply_and_zero_border(rgb: np.ndarray, alpha: np.ndarray, border_px: int = 6) -> np.ndarray:
    """
    Strictly premultiply/zero RGB wherever alpha == 0 and cleanly zero outermost border pixels
    so bilinear filtering on particle billboard edges NEVER leaks a square border artifact!
    """
    a = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    h, w = a.shape
    if border_px > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d_edge = np.minimum(np.minimum(xx, (w - 1) - xx), np.minimum(yy, (h - 1) - yy))
        a *= smoothstep(1.5, float(border_px + 2), d_edge)
    a_u8 = np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)
    rgb_c = np.clip(rgb, 0.0, 1.0)
    # Zero RGB wherever alpha is 0 so linear sampling near edge never bleeds color
    rgb_u8 = np.clip(np.round(rgb_c * 255.0), 0, 255).astype(np.uint8)
    rgb_u8[a_u8 == 0] = 0
    return np.concatenate([rgb_u8, a_u8[..., None]], axis=-1)


def _periodic_polar_swirl(
    r: np.ndarray,
    ang: np.ndarray,
    phase: float,
    inner_speed: int = 3,
    mid_speed: int = 2,
    outer_speed: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    100% mathematically seamless 2*pi periodic Keplerian plasma turbulence!
    Strict integer harmonic speeds (1, 2, 3 full cycles per 16-frame loop) guarantee
    frame 15 -> 0 wraps with ZERO jump while f0 vs f8 shows dramatic swirling motion!
    Returns (filament_density, hot_knots, color_shift) all in [0, 1].
    """
    log_r = np.log(np.maximum(r, 0.08))
    th_in = ang - phase * inner_speed
    th_mid = ang - phase * mid_speed
    th_out = ang - phase * outer_speed

    # High-contrast sheared logarithmic spiral plasma streams (alternating bright fire & dark dust lanes!)
    s1 = np.sin(1.0 * th_out + 6.5 * log_r + 0.65 * np.sin(2.0 * th_mid - 4.2 * log_r))
    s2 = np.sin(2.0 * th_mid + 11.5 * log_r + 0.60 * np.cos(1.0 * th_out + 5.0 * log_r))
    s3 = np.sin(3.0 * th_in + 16.5 * log_r - 0.55 * np.sin(2.0 * th_mid + 8.5 * log_r))
    s4 = np.cos(1.0 * th_in + 9.2 * log_r + 0.50 * s1)
    s5 = np.sin(5.0 * th_out + 22.0 * log_r + 0.45 * s2)

    raw = 0.46 + 0.26 * s1 + 0.22 * s2 + 0.18 * s3 + 0.14 * s4 + 0.09 * s5
    # High-contrast fiery tendrils (dark lanes ~0.12, blazing ribbons ~1.0!)
    filaments = np.clip(raw, 0.0, 1.0) ** 1.35

    # Distinct orbiting bright relativistic plasma flares / incandescent clumps
    k1 = np.maximum(0.0, np.sin(1.0 * th_out + 5.8 * log_r + 0.4) * np.cos(2.0 * th_mid - 4.8 * log_r))
    k2 = np.maximum(0.0, np.cos(3.0 * th_in + 12.0 * log_r) * np.sin(1.0 * th_out + 4.4 * log_r))
    hot_knots = np.clip((k1 ** 1.65) * 1.55 + (k2 ** 1.85) * 1.35, 0.0, 1.0)

    # Iridescent plasma color modulation (sweeps cyan <-> gold <-> magenta as plasma orbits!)
    cshift = np.clip(0.5 + 0.34 * np.sin(1.0 * th_out + 4.6 * log_r) + 0.22 * s2, 0.0, 1.0)
    return filaments.astype(np.float32), hot_knots.astype(np.float32), cshift.astype(np.float32)


def _accretion_palette(
    temp: np.ndarray,
    doppler: np.ndarray,
    cshift: np.ndarray,
) -> np.ndarray:
    """
    Vibrant Java-IterationT Cinema Spectrum (rich, ultra-saturated, NEVER washed-out white!):
      - Outer cosmic veil: deep sapphire-violet -> glowing orchid-magenta
      - Outer/receding disk: fiery ruby-crimson -> luminous sunset tangerine-orange
      - Mid blazing disk: rich molten amber-gold -> glowing solar gold
      - Approaching Doppler inner core: electric aquamarine-cyan -> crisp diamond-white highlight
    """
    t = np.clip(temp, 0.0, 1.0)
    d = np.clip(doppler, 0.0, 1.0)

    stops_t = np.array([0.00, 0.18, 0.38, 0.60, 0.80, 0.94, 1.00], dtype=np.float32)
    stops_c = np.array([
        [0.18, 0.06, 0.56],  # deep royal ultraviolet
        [0.64, 0.10, 0.68],  # electric orchid-magenta
        [0.95, 0.18, 0.26],  # fiery ruby-crimson
        [1.00, 0.44, 0.08],  # blazing molten tangerine-orange
        [1.00, 0.78, 0.22],  # rich solar amber-gold
        [1.00, 0.94, 0.68],  # hot champagne-gold
        [1.00, 0.99, 0.97],  # razor diamond-white core ONLY at t >= 0.96!
    ], dtype=np.float32)

    rgb = np.zeros(t.shape + (3,), dtype=np.float32)
    for ch in range(3):
        rgb[..., ch] = np.interp(t, stops_t, stops_c[:, ch])

    # Vibrant Relativistic Doppler Color Dispersion:
    # Approaching left limb gleams electric turquoise-cyan & ice-blue; receding right deepens crimson-violet!
    cyan_col = np.array([0.16, 0.86, 1.00], dtype=np.float32)
    magenta_col = np.array([0.86, 0.16, 0.74], dtype=np.float32)
    blue_w = (d ** 1.3) * smoothstep(0.20, 0.85, t) * (1.0 - 0.65 * smoothstep(0.88, 1.0, t)) * (0.34 + 0.30 * cshift)
    red_w = ((1.0 - d) ** 1.2) * smoothstep(0.05, 0.64, t) * (1.0 - 0.75 * smoothstep(0.76, 1.0, t)) * 0.42
    rgb = rgb * (1.0 - blue_w[..., None] * 0.62) + cyan_col * (blue_w[..., None] * 0.95)
    rgb = rgb * (1.0 - red_w[..., None] * 0.38) + magenta_col * (red_w[..., None] * 0.62)
    return rgb


def generate_black_hole_animated_pair(
    frame_size: int = 512,
    n_frames: int = 16,
    seed: int = 4501,
) -> Tuple[Image.Image, Image.Image]:
    """
    Synthesizes TWO phase-locked 16-frame 512x8192 animated flipbooks in parallel:
      1. `vu_end_bh_main.png` (`particles_blend`):
         - Opaque jet-black circular event horizon shadow (`RGBA = [0, 0, 0, 255]`)
         - Razor-sharp shimmering Einstein photon ring
         - Wide, high-contrast, ultra-colorful gravitationally-lensed upper & lower Einstein arches
         - Colossal sweeping tilted (-17 deg) vibrant multi-color relativistic accretion disk passing
           IN FRONT of the black hole with fiery swirling plasma ribbons, dark interstellar dust lanes,
           bright orbiting knots & electric-cyan vs ruby-magenta Doppler beaming!
      2. `vu_end_bh_bloom.png` (`particles_add`):
         - Delicate, non-clipping HDR relativistic bloom corona, shimmering orbiting plasma glints,
           soft cyan-gold anamorphic glare, and ethereal violet-cyan polar jets!
    """
    yy, xx = np.mgrid[0:frame_size, 0:frame_size].astype(np.float32)
    u = (xx / (frame_size - 1) - 0.5) * 2.0
    v = (yy / (frame_size - 1) - 0.5) * 2.0

    # Majestic -17 deg IterationT Gargantua tilt
    tilt = math.radians(-17.0)
    ca, sa = math.cos(tilt), math.sin(tilt)
    xr = u * ca - v * sa
    yr = u * sa + v * ca
    r = np.sqrt(xr * xr + yr * yr + 1e-6)
    ang = np.arctan2(yr, xr)

    # Event horizon shadow radius (balanced so sweeping accretion disk & tall arches look HUGE!)
    r_bh = 0.185
    outer_clip = smoothstep(0.97, 0.72, r)

    fine_grain = normalize01(fbm((frame_size, frame_size), period=12, octaves=4, seed=seed))

    # Relativistic Doppler beaming (left approaching side xr < 0 is hotter & cyan-gold!)
    doppler_01 = smoothstep(0.62, -0.58, xr)
    doppler_gain = 0.74 + 0.44 * doppler_01

    # --- GEOMETRY MASKS ---
    # 1. Jet-black Event Horizon shadow sphere
    bh_shadow = smoothstep(r_bh + 0.010, r_bh - 0.007, r)

    # 2. Razor-sharp thin Einstein photon ring hugging the shadow rim
    photon_ring = np.exp(-(((r - (r_bh + 0.008)) / 0.010) ** 2))
    photon_halo = np.exp(-(((r - (r_bh + 0.032)) / 0.048) ** 2)) * 0.42

    # 3. Tall, Graceful Gravitationally-Lensed UPPER & LOWER Einstein Arches (rich filament detail!)
    arch_y_top = (yr + 0.055) * 0.94
    arch_r_top = np.sqrt((xr * 0.88) ** 2 + arch_y_top ** 2)
    upper_arch_env = (
        smoothstep(r_bh - 0.006, r_bh + 0.024, r)
        * smoothstep(0.64, 0.24, arch_r_top)
        * np.exp(-(((arch_r_top - 0.315) / 0.135) ** 2))
        * smoothstep(0.08, -0.06, yr)
    )
    # Concentric lensed plasma ring bands inside the upper & lower arches
    arch_bands = 0.52 + 0.48 * np.sin((r - r_bh) * 44.0) ** 2

    arch_y_bot = (yr - 0.046) * 1.04
    arch_r_bot = np.sqrt((xr * 0.92) ** 2 + arch_y_bot ** 2)
    lower_arch_env = (
        smoothstep(r_bh - 0.006, r_bh + 0.022, r)
        * smoothstep(0.55, 0.23, arch_r_bot)
        * np.exp(-(((arch_r_bot - 0.285) / 0.105) ** 2))
        * smoothstep(-0.06, 0.10, yr)
    )

    # 4. Wide Sweeping Tilted Equatorial Accretion Disk (classic IterationT wide horizontal expanse!)
    disk_z = yr * 3.85
    r_disk = np.sqrt(xr * xr + disk_z * disk_z + 1e-6)
    ang_disk = np.arctan2(disk_z, xr)
    disk_thick = 0.054 + 0.088 * smoothstep(0.20, 0.92, np.abs(xr))
    disk_plane = np.exp(-((yr / disk_thick) ** 2))
    disk_radial = smoothstep(0.10, 0.20, r_disk) * smoothstep(0.96, 0.36, r_disk)

    # Broad translucent colorful cosmic plasma wings (magenta-violet-orange outer spiral skirt!)
    wing_thick = 0.125 + 0.165 * smoothstep(0.22, 0.92, np.abs(xr))
    disk_wings = np.exp(-((yr / wing_thick) ** 2)) * smoothstep(0.16, 0.32, r_disk) * smoothstep(0.97, 0.44, r_disk)

    # Multi-layered Foreground Equatorial Plasma Bridge curving smoothly IN FRONT of the pitch-black shadow!
    front_y = yr - 0.024 * np.cos(np.clip(xr / (r_bh * 1.35), -1.0, 1.0) * (math.pi * 0.5))
    front_outer_band = np.exp(-((front_y / 0.044) ** 2)) * smoothstep(0.95, 0.22, np.abs(xr))
    front_mid_band = np.exp(-((front_y / 0.024) ** 2)) * smoothstep(0.88, 0.18, np.abs(xr))
    front_hot_core = np.exp(-((front_y / 0.009) ** 2)) * smoothstep(0.76, 0.14, np.abs(xr))

    # 5. Ethereal Relativistic Polar Energy Jets (perpendicular to disk)
    jet_width = 0.042 + 0.15 * np.abs(yr)
    polar_jets = (
        np.exp(-((xr / jet_width) ** 2))
        * smoothstep(r_bh + 0.05, r_bh + 0.24, np.abs(yr))
        * smoothstep(0.94, 0.34, np.abs(yr))
    )

    # 6. Delicate Cinema Anamorphic Glare Streak (subtle cyan-gold horizontal glint!)
    anamorphic = (
        np.exp(-((yr / 0.020) ** 2))
        * np.exp(-(((xr + 0.14) / 0.62) ** 2))
        * outer_clip
    )

    def _render_frame(k: int) -> Tuple[int, np.ndarray, np.ndarray]:
        phase = 2.0 * math.pi * (k / float(n_frames))

        fil_d, knots_d, cshift_d = _periodic_polar_swirl(r_disk, ang_disk, phase, inner_speed=3, mid_speed=2, outer_speed=1)
        fil_a, knots_a, cshift_a = _periodic_polar_swirl(r, ang, phase, inner_speed=3, mid_speed=2, outer_speed=1)

        # High-contrast flowing plasma streams rushing across the front bridge!
        s_flow1 = 0.50 + 0.50 * np.sin(xr * 10.5 - phase * 1.0 + 2.0 * np.sin(xr * 4.5 - phase * 2.0))
        s_flow2 = 0.50 + 0.50 * np.sin(xr * 18.0 - phase * 2.0 + 1.4 * np.cos(front_y * 42.0 - phase))
        bridge_flow = (0.28 + 0.44 * s_flow1 + 0.36 * s_flow2) ** 1.15
        bridge_knots = np.maximum(0.0, np.sin(xr * 7.5 - phase * 1.0 + 0.3) * np.cos(xr * 13.0 - phase * 2.0)) ** 1.8

        pulse = 0.95 + 0.05 * math.sin(phase)

        # === BUILD `vu_end_bh_main` (`particles_blend` — RICH SATURATED COLOR, ZERO WHITE BLOWOUT!) ===
        # Step A: Gravitationally lensed upper & lower Einstein arches
        arch_mod = (0.24 + 0.88 * fil_a + 0.62 * knots_a) * (0.65 + 0.35 * arch_bands)
        arch_intensity = (upper_arch_env * 0.96 + lower_arch_env * 0.78) * arch_mod * doppler_gain
        arch_temp = np.clip(
            0.12
            + 0.48 * smoothstep(0.58, 0.21, r)
            + 0.24 * fil_a
            + 0.24 * knots_a
            + 0.10 * doppler_01,
            0.0,
            0.94,
        )
        arch_col = _accretion_palette(arch_temp, doppler_01, cshift_a)

        # Sweeping cosmic magenta-violet-amber outer plasma skirt
        wing_intensity = disk_wings * (0.26 + 0.78 * fil_d + 0.42 * knots_d) * (0.76 + 0.40 * doppler_01)
        wing_temp = np.clip(
            0.04
            + 0.42 * smoothstep(0.94, 0.24, r_disk)
            + 0.22 * fil_d
            + 0.14 * doppler_01,
            0.0,
            0.84,
        )
        wing_col = _accretion_palette(wing_temp, doppler_01, cshift_d)

        # Wide blazing equatorial accretion disk (rich fiery orange, gold, crimson, cyan Doppler!)
        disk_intensity = disk_plane * disk_radial * (0.28 + 0.84 * fil_d + 0.68 * knots_d) * doppler_gain * (0.88 + 0.12 * fine_grain)
        disk_temp = np.clip(
            0.20
            + 0.52 * smoothstep(0.92, 0.20, r_disk)
            + 0.20 * fil_d
            + 0.26 * knots_d
            + 0.12 * doppler_01,
            0.0,
            0.96,
        )
        disk_col = _accretion_palette(disk_temp, doppler_01, cshift_d)

        # Compose rear layers cleanly with color-preserving weighted accumulation (NO additive white clipping!)
        w_wing = np.clip(wing_intensity * 0.58, 0.0, 0.85)
        w_arch = np.clip(arch_intensity * 0.88, 0.0, 0.96)
        w_disk = np.clip(disk_intensity * 0.94, 0.0, 0.98)

        bg_rgb = wing_col * w_wing[..., None]
        bg_alpha = w_wing.copy()
        # Layer arches smoothly over wings
        bg_rgb = bg_rgb * (1.0 - w_arch[..., None] * 0.68) + arch_col * w_arch[..., None]
        bg_alpha = np.clip(bg_alpha + w_arch * (1.0 - bg_alpha * 0.65), 0.0, 1.0)
        # Layer wide equatorial disk over arches
        bg_rgb = bg_rgb * (1.0 - w_disk[..., None] * 0.72) + disk_col * w_disk[..., None]
        bg_alpha = np.clip(bg_alpha + w_disk * (1.0 - bg_alpha * 0.60), 0.0, 1.0)

        # Step B: Stamp the 100% PITCH-BLACK OPAQUE EVENT HORIZON SHADOW over the rear arches!
        main_rgb = bg_rgb * (1.0 - bh_shadow[..., None])
        main_alpha = np.maximum(bg_alpha, bh_shadow)

        # Step C: Stamp the razor-sharp incandescent Einstein Photon Ring right around the shadow rim!
        ring_shimmer = 0.72 + 0.30 * np.sin(2.0 * ang - phase * 2.0) + 0.22 * knots_a
        ring_temp = np.clip(0.76 + 0.20 * doppler_01 + 0.14 * knots_a, 0.0, 1.0)
        ring_col = _accretion_palette(ring_temp, doppler_01, cshift_a)
        r_cov = np.clip(photon_ring * 0.96 * ring_shimmer, 0.0, 1.0)
        main_rgb = main_rgb * (1.0 - r_cov[..., None] * 0.75) + ring_col * (r_cov[..., None] * 1.12 + photon_halo[..., None] * 0.28)
        main_alpha = np.clip(main_alpha + r_cov + photon_halo * 0.26, 0.0, 1.0)

        # Step D: Stamp the multi-layered FOREGROUND ACCRETION DISK BRIDGE cleanly IN FRONT of the black hole!
        # Outer warm fiery band -> bright molten gold/cyan mid-band -> razor-thin diamond-gold filament core!
        fb_outer_t = np.clip(0.24 + 0.36 * smoothstep(0.85, 0.15, np.abs(xr)) + 0.24 * bridge_flow, 0.0, 0.86)
        fb_mid_t = np.clip(0.48 + 0.32 * smoothstep(0.75, 0.10, np.abs(xr)) + 0.22 * bridge_flow + 0.24 * bridge_knots, 0.0, 0.96)
        fb_core_t = np.clip(0.80 + 0.18 * doppler_01 + 0.14 * bridge_knots, 0.0, 1.0)

        fb_outer_c = _accretion_palette(fb_outer_t, doppler_01, cshift_d)
        fb_mid_c = _accretion_palette(fb_mid_t, doppler_01, cshift_d)
        fb_core_c = _accretion_palette(fb_core_t, doppler_01, cshift_d)

        cov_o = np.clip(front_outer_band * (0.45 + 0.65 * bridge_flow) * doppler_gain * 0.82, 0.0, 0.92)
        cov_m = np.clip(front_mid_band * (0.50 + 0.68 * bridge_flow + 0.45 * bridge_knots) * doppler_gain * 0.92, 0.0, 0.96)
        cov_c = np.clip(front_hot_core * (0.62 + 0.55 * bridge_flow + 0.55 * bridge_knots) * doppler_gain, 0.0, 0.98)

        main_rgb = main_rgb * (1.0 - cov_o[..., None] * 0.80) + fb_outer_c * cov_o[..., None]
        main_rgb = main_rgb * (1.0 - cov_m[..., None] * 0.84) + fb_mid_c * cov_m[..., None]
        main_rgb = main_rgb * (1.0 - cov_c[..., None] * 0.88) + fb_core_c * (cov_c[..., None] * 1.15)
        main_alpha = np.clip(main_alpha + cov_o * 0.85 + cov_m * 0.92 + cov_c, 0.0, 1.0)

        # Gentle contrast-preserving saturation curve (keeps vibrant reds/oranges/cyans/violets intact!)
        main_rgb = np.clip(main_rgb * pulse, 0.0, 1.0)
        main_alpha *= outer_clip
        main_rgba = _premultiply_and_zero_border(main_rgb, main_alpha, border_px=8)

        # === BUILD `vu_end_bh_bloom` (`particles_add` — DELICATE HDR BLOOM, NEVER WASHES OUT COLORS!) ===
        bloom_rgb = np.zeros((frame_size, frame_size, 3), dtype=np.float32)

        # 1. Soft colored halo around the photon ring (subtle golden-cyan HDR glow!)
        p_bloom = (photon_ring * 0.42 * ring_shimmer + photon_halo * 0.24) * (0.60 + 0.50 * doppler_01) * pulse
        bloom_rgb += ring_col * p_bloom[..., None]

        # 2. Orbiting sparkling relativistic hot-spot glints along the disk & upper arch
        hot_flares = (
            disk_plane * disk_radial * (knots_d ** 1.6) * 0.52
            + (upper_arch_env + lower_arch_env * 0.65) * (knots_a ** 1.6) * 0.42
            + front_hot_core * (bridge_knots ** 1.4) * 0.55
        ) * doppler_gain
        flare_col = _accretion_palette(np.clip(0.68 + 0.24 * doppler_01, 0.0, 0.96), doppler_01, cshift_d)
        bloom_rgb += flare_col * hot_flares[..., None]

        # 3. Smooth multi-color outer atmospheric halo (subtle rose-violet-cyan-amber radiance!)
        wide_aura = np.exp(-((r / 0.54) ** 2)) * (1.0 - bh_shadow * 0.98) * outer_clip
        aura_col = (
            np.array([0.48, 0.14, 0.88], dtype=np.float32) * (0.50 + 0.50 * np.cos(ang - phase))[..., None]
            + np.array([0.14, 0.78, 1.00], dtype=np.float32) * (0.45 + 0.55 * doppler_01)[..., None]
            + np.array([1.00, 0.46, 0.14], dtype=np.float32) * (0.60 * np.exp(-((yr / 0.24) ** 2)))[..., None]
        ) * 0.15
        bloom_rgb += aura_col * wide_aura[..., None] * pulse

        # 4. Ethereal animated violet-cyan relativistic polar plasma jets
        jet_flow = 0.45 + 0.55 * np.sin(np.abs(yr) * 16.0 - phase * 2.0)
        jet_col = np.array([0.36, 0.74, 1.00], dtype=np.float32) * 0.55 + np.array([0.78, 0.22, 0.96], dtype=np.float32) * 0.55
        bloom_rgb += jet_col * (polar_jets * jet_flow * 0.24 * outer_clip)[..., None]

        # 5. Subtle cinema anamorphic cyan-gold flare streak
        glare_col = np.array([1.00, 0.76, 0.36], dtype=np.float32) * 0.55 + np.array([0.28, 0.88, 1.00], dtype=np.float32) * 0.55
        bloom_rgb += glare_col * (anamorphic * 0.26 * pulse)[..., None]

        # Strictly keep bloom_rgb = 0 inside the pitch-black shadow void!
        bloom_rgb *= (1.0 - bh_shadow[..., None] * (1.0 - np.clip(front_hot_core * 1.1, 0.0, 1.0)[..., None]))
        bloom_rgb = np.clip(bloom_rgb, 0.0, 1.0) * outer_clip[..., None]
        bloom_a = np.clip(bloom_rgb.max(axis=-1) * 1.15, 0.0, 1.0) * outer_clip
        bloom_rgba = _premultiply_and_zero_border(bloom_rgb, bloom_a, border_px=10)
        return k, main_rgba, bloom_rgba

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = sorted(ex.map(_render_frame, range(n_frames)), key=lambda x: x[0])

    main_strip = np.concatenate([r[1] for r in results], axis=0)
    bloom_strip = np.concatenate([r[2] for r in results], axis=0)
    return Image.fromarray(main_strip, mode="RGBA"), Image.fromarray(bloom_strip, mode="RGBA")


def generate_cosmic_nebula_1024(size: int = 1024, seed: int = 4519) -> Image.Image:
    """
    1024x1024 RGBA Wide, Airy, ZERO-CIRCLE-EDGE Colorful Galaxy Nebula (`particles_add`).
    Uses a wide soft Gaussian exponential envelope stretched along a diagonal Milky Way spiral
    so its glowing violet-magenta, turquoise-cyan & warm rose-gold stardust clouds melt seamlessly
    into the infinite End starfield with ZERO visible circular cutoff boundary!
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1) - 0.5) * 2.0
    v = (yy / (size - 1) - 0.5) * 2.0
    r = np.sqrt(u * u + v * v + 1e-6)
    ang = np.arctan2(v, u)

    # Silky Gaussian exponential envelope (fades to <0.005 well before r=0.90 -> ZERO circular rim!)
    tilt = math.radians(-17.0)
    xu = u * math.cos(tilt) - v * math.sin(tilt)
    yv = u * math.sin(tilt) + v * math.cos(tilt)
    ellip_r = np.sqrt((xu * 0.86) ** 2 + (yv * 1.18) ** 2)
    gauss_env = np.exp(-((ellip_r / 0.44) ** 2)) * smoothstep(0.95, 0.52, r)
    center_dip = smoothstep(0.12, 0.30, r)

    n1 = normalize01(domain_warp_fbm((size, size), period=3, octaves=5, warp_amp=0.34, seed=seed))
    n2 = normalize01(domain_warp_fbm((size, size), period=4, octaves=5, warp_amp=0.30, seed=seed + 17))
    n3 = normalize01(fbm((size, size), period=6, octaves=4, seed=seed + 37))

    # Organic wispy galaxy spiral arms
    spiral_arm = 0.50 + 0.50 * np.cos(2.0 * ang + 3.4 * np.log(np.maximum(r, 0.14)) + (n1 - 0.5) * 2.6)
    spiral_arm = spiral_arm ** 1.45

    rgb = np.zeros((size, size, 3), dtype=np.float32)
    # Silky C-infinity continuous nebula clouds (ZERO hard noise contour rim!)
    violet_w = (n1 ** 1.45) * (0.40 + 0.60 * spiral_arm)
    rgb += violet_w[..., None] * np.array([0.42, 0.14, 0.90], dtype=np.float32) * 0.42
    magenta_w = (n2 ** 1.65) * (0.35 + 0.65 * (1.0 - spiral_arm))
    rgb += magenta_w[..., None] * np.array([0.92, 0.18, 0.64], dtype=np.float32) * 0.36
    cyan_w = ((n3 * (0.50 + 0.50 * n2)) ** 1.75) * spiral_arm
    rgb += cyan_w[..., None] * np.array([0.12, 0.84, 1.00], dtype=np.float32) * 0.34
    gold_w = np.exp(-((r / 0.36) ** 2)) * (0.45 + 0.55 * n1)
    rgb += gold_w[..., None] * np.array([1.00, 0.58, 0.22], dtype=np.float32) * 0.26

    # Delicate colorful star cluster sparkling through the nebula (attenuated by gauss_env so NO sharp ring!)
    rng = np.random.default_rng(seed + 88)
    star_colors = [
        (1.00, 0.96, 0.88),
        (0.48, 0.92, 1.00),
        (1.00, 0.78, 0.42),
        (0.96, 0.56, 1.00),
        (0.46, 1.00, 0.86),
    ]
    for _ in range(750):
        sr = float(rng.uniform(0.24, 0.78))
        sa = float(rng.uniform(0.0, 2.0 * math.pi))
        sx = int(round((0.5 + 0.5 * sr * math.cos(sa)) * (size - 1)))
        sy = int(round((0.5 + 0.5 * sr * math.sin(sa)) * (size - 1)))
        if 14 <= sx < size - 14 and 14 <= sy < size - 14:
            sc = np.array(star_colors[int(rng.integers(0, len(star_colors)))], dtype=np.float32)
            sb = float(rng.uniform(0.30, 1.05)) * math.exp(-((sr / 0.52) ** 2))
            rad_s = 1 if sb < 0.55 else 2
            for dy in range(-rad_s, rad_s + 1):
                for dx in range(-rad_s, rad_s + 1):
                    w_s = math.exp(-(dx * dx + dy * dy) / (0.95 + 0.5 * sb))
                    rgb[sy + dy, sx + dx] += sc * (sb * w_s)

    mask = gauss_env * (0.20 + 0.80 * center_dip)
    rgb = np.clip(rgb * mask[..., None], 0.0, 1.0)
    alpha = np.clip(rgb.max(axis=-1) * 1.15, 0.0, 1.0) * smoothstep(0.94, 0.50, r)
    return Image.fromarray(_premultiply_and_zero_border(rgb, alpha, border_px=12), mode="RGBA")


def generate_saturn_exoplanet_strip(
    frame_size: int = 512,
    n_frames: int = 8,
    seed: int = 4533,
) -> Image.Image:
    """
    512x4096 RGBA (8 seamless frames @ 6 FPS) IterationT Giant Ringed Exoplanet (Saturn)!
      - Swirled iridescent teal-gold-amber-indigo gas-giant cloud bands with subtle animated drift
      - Dramatic golden-cyan backlit atmospheric crescent facing the Black Hole (lower-left!)
      - Wide tilted translucent crystalline rings (champagne-gold, lavender-rose, aqua dust bands)
        with crisp Cassini division, real geometric planet shadow across rear rings, and shimmering
        orbiting ice-crystal glints across all 8 frames!
    """
    yy, xx = np.mgrid[0:frame_size, 0:frame_size].astype(np.float32)
    u = (xx / (frame_size - 1) - 0.5) * 2.0
    v = (yy / (frame_size - 1) - 0.5) * 2.0

    # Tilt planet + rings +23 deg toward the Black Hole
    tilt = math.radians(23.0)
    ct, st = math.cos(tilt), math.sin(tilt)
    xr = u * ct - v * st
    yr = u * st + v * ct

    r_body = np.sqrt(u * u + v * v + 1e-6)
    r_p = 0.285
    in_planet = smoothstep(r_p + 0.008, r_p - 0.006, r_body)

    # 3D unit sphere normal for photorealistic lighting + atmospheric Fresnel limb!
    nx = np.clip(u / r_p, -1.0, 1.0)
    ny = np.clip(v / r_p, -1.0, 1.0)
    nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))

    # Light direction coming from the blazing Black Hole to the lower-left!
    lx, ly, lz = -0.78, 0.42, 0.46
    ndotl = nx * lx + ny * ly + nz * lz
    lit = smoothstep(-0.18, 0.72, ndotl)
    terminator = np.exp(-(((ndotl - 0.06) / 0.22) ** 2))
    fresnel = ((1.0 - nz) ** 2.6) * smoothstep(-0.32, 0.55, ndotl)

    # Outer atmospheric halo around the backlit limb of the planet
    atmo_halo = (
        smoothstep(r_p - 0.015, r_p + 0.005, r_body)
        * np.exp(-(((r_body - r_p) / 0.055) ** 2))
        * smoothstep(-0.30, 0.65, (u / np.maximum(r_body, 1e-4)) * lx + (v / np.maximum(r_body, 1e-4)) * ly)
    )

    # Ring plane in tilted coordinates (perspective ellipse)
    ring_y = yr * 3.55
    ring_r = np.sqrt(xr * xr + ring_y * ring_y + 1e-6)
    ring_ang = np.arctan2(ring_y, xr)

    # Multi-zone icy ring envelope with crisp Cassini division gap
    inner_ring = smoothstep(0.365, 0.395, ring_r) * smoothstep(0.605, 0.585, ring_r)
    outer_ring = smoothstep(0.635, 0.655, ring_r) * smoothstep(0.915, 0.845, ring_r)
    cassini_fine = 1.0 - 0.55 * np.exp(-(((ring_r - 0.775) / 0.012) ** 2))
    ring_base = (inner_ring * 0.92 + outer_ring * 0.86) * cassini_fine
    ring_stripes = 0.70 + 0.30 * np.sin(ring_r * 135.0) * (0.6 + 0.4 * np.cos(ring_r * 52.0))

    # Real geometric shadow cast by the planet onto the upper-right rear side of the rings!
    # Shadow ray runs opposite to light direction (-lx, -ly) = (+0.78, -0.42)
    proj_along = xr * 0.84 - yr * 0.54
    proj_perp = np.abs(xr * 0.54 + yr * 0.84)
    in_ring_shadow = smoothstep(0.02, 0.14, proj_along) * smoothstep(r_p + 0.025, r_p - 0.020, proj_perp)
    ring_lit = 1.0 - 0.78 * in_ring_shadow

    # Split rings cleanly into REAR (behind planet, yr < 0) and FRONT (in front of planet, yr >= 0)!
    ring_front_mask = smoothstep(-0.012, 0.016, yr)
    ring_back_mask = 1.0 - ring_front_mask

    # Static gas-giant noise seed for storm eddies
    turbulence = normalize01(domain_warp_fbm((frame_size, frame_size), period=4, octaves=4, warp_amp=0.22, seed=seed))

    # Planetary band longitude & latitude in tilted coordinates
    lat = np.arcsin(np.clip(yr / r_p, -1.0, 1.0))
    lon = np.arctan2(xr, np.maximum(nz * r_p, 1e-4))

    def _render_saturn_frame(k: int) -> Tuple[int, np.ndarray]:
        phase = 2.0 * math.pi * (k / float(n_frames))

        # Subtle swirling cloud bands (gold-cream, turquoise-aqua, coral-amber, deep violet)
        band_wave = np.sin(lat * 11.0 + 0.65 * np.sin(lon * 2.0 + phase) + (turbulence - 0.5) * 1.6)
        band_fine = np.cos(lat * 23.0 - 0.45 * np.cos(lon * 3.0 + phase))
        b01 = np.clip(0.5 + 0.34 * band_wave + 0.16 * band_fine, 0.0, 1.0)

        # Palette blend across bands
        col_cream = np.array([0.96, 0.84, 0.64], dtype=np.float32)
        col_teal = np.array([0.32, 0.76, 0.86], dtype=np.float32)
        col_amber = np.array([0.94, 0.58, 0.34], dtype=np.float32)
        col_violet = np.array([0.46, 0.34, 0.72], dtype=np.float32)

        surf = (
            col_cream * (smoothstep(0.45, 0.92, b01))[..., None]
            + col_amber * (np.exp(-(((b01 - 0.48) / 0.24) ** 2)))[..., None]
            + col_teal * (smoothstep(0.52, 0.12, b01) * 0.85)[..., None]
            + col_violet * (smoothstep(0.32, 0.0, b01) * 0.55)[..., None]
        )

        # Lit sphere + warm sunset terminator + electric cyan-gold atmospheric rim
        p_rgb = (
            surf * (0.09 + 0.98 * lit[..., None])
            + np.array([1.00, 0.48, 0.22], dtype=np.float32) * (terminator * 0.34)[..., None]
            + np.array([0.52, 0.92, 1.00], dtype=np.float32) * (fresnel * 0.82)[..., None]
        )

        # Shimmering icy ring particles orbiting seamlessly!
        glint = 0.86 + 0.24 * np.sin(3.0 * ring_ang - phase + ring_r * 22.0) + 0.14 * np.cos(6.0 * ring_ang - phase * 2.0)
        # Multi-color icy rings: warm champagne-gold inner, rose-lavender mid, ice-cyan outer rim!
        ring_t = np.clip((ring_r - 0.36) / 0.54, 0.0, 1.0)
        r_col = (
            np.array([1.00, 0.86, 0.62], dtype=np.float32) * (1.0 - smoothstep(0.25, 0.72, ring_t))[..., None]
            + np.array([0.92, 0.66, 0.86], dtype=np.float32) * (np.exp(-(((ring_t - 0.55) / 0.28) ** 2)))[..., None]
            + np.array([0.58, 0.88, 1.00], dtype=np.float32) * (smoothstep(0.52, 0.98, ring_t))[..., None]
        )
        # Stronger forward glow on the Black-Hole-facing left side of rings
        r_col = r_col * (0.70 + 0.42 * smoothstep(0.55, -0.55, xr))[..., None] * ring_lit[..., None] * glint[..., None]
        r_alpha = np.clip(ring_base * ring_stripes * 0.88, 0.0, 0.94)

        # Compose back-to-front:
        # 1) Back rings -> 2) Atmospheric glow -> 3) Planet sphere -> 4) Front rings
        rb_a = r_alpha * ring_back_mask
        rf_a = r_alpha * ring_front_mask

        out_rgb = r_col * rb_a[..., None]
        out_a = rb_a.copy()

        # Atmospheric halo around backlit edge
        halo_col = np.array([0.98, 0.78, 0.48], dtype=np.float32) * 0.65 + np.array([0.46, 0.88, 1.00], dtype=np.float32) * 0.55
        out_rgb = out_rgb + halo_col * (atmo_halo * 0.72)[..., None]
        out_a = np.clip(out_a + atmo_halo * 0.55, 0.0, 1.0)

        # Planet sphere (opaque over rear rings!)
        out_rgb = out_rgb * (1.0 - in_planet[..., None]) + p_rgb * in_planet[..., None]
        out_a = np.clip(out_a * (1.0 - in_planet) + in_planet, 0.0, 1.0)

        # Front rings crossing cleanly IN FRONT of the planet!
        out_rgb = out_rgb * (1.0 - rf_a[..., None]) + r_col * rf_a[..., None]
        out_a = np.clip(out_a + rf_a * (1.0 - out_a), 0.0, 1.0)

        return k, _premultiply_and_zero_border(out_rgb, out_a, border_px=8)

    with ThreadPoolExecutor(max_workers=4) as ex:
        frames = sorted(ex.map(_render_saturn_frame, range(n_frames)), key=lambda x: x[0])

    strip = np.concatenate([f[1] for f in frames], axis=0)
    return Image.fromarray(strip, mode="RGBA")


def generate_cosmic_stardust_sprite_256(size: int = 256) -> Image.Image:
    """
    256x256 RGBA 4-point glowing diamond cosmic starlight mote for ambient End sky stardust (`particles_add`).
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1) - 0.5) * 2.0
    v = (yy / (size - 1) - 0.5) * 2.0
    r = np.sqrt(u * u + v * v + 1e-6)

    core = np.exp(-((r / 0.16) ** 2))
    halo = np.exp(-((r / 0.42) ** 2)) * 0.45
    spike_h = np.exp(-((v / 0.055) ** 2)) * np.exp(-((u / 0.62) ** 2)) * 0.72
    spike_v = np.exp(-((u / 0.055) ** 2)) * np.exp(-((v / 0.62) ** 2)) * 0.72
    lum = np.clip(core + halo + spike_h + spike_v, 0.0, 1.0) * smoothstep(0.92, 0.55, r)

    rgb = np.stack([lum, lum * 0.96, lum * 0.98], axis=-1)
    return Image.fromarray(_premultiply_and_zero_border(rgb, lum, border_px=6), mode="RGBA")


def _build_particle_defs() -> Dict[str, dict]:
    """
    All 5 Mojang 1.10.0-schema world-space sky particle effects:
      - `emitter_local_space: {position: true, rotation: false}` keeps the giant Black Hole + Saturn
        permanently locked overhead in world compass directions (never spins with player head,
        never drifts when walking/flying with Elytra, always within 60.5 blocks so never culled!).
      - `max_particles: 1` on all 4 celestial hero layers -> STRICTLY ONE SINGLE BLACK HOLE & SATURN!
      - NO `particle_appearance_lighting` -> 100% self-luminous vivid cinema color (immune to End darkness!).
      - Normalized flipbook UVs (`texture_width: 1, texture_height: N`) -> resolution-independent!
    """
    # Common unit ray for the Black Hole: elevation ~60.8 deg (high above all obsidian pillars!)
    # Layer distances (back -> front): Nebula 60.5 -> Main BH 58.2 -> HDR Bloom 57.5
    p_nebula = {
        "format_version": "1.10.0",
        "particle_effect": {
            "description": {
                "identifier": "vibrant_ultra:end_bh_nebula",
                "basic_render_parameters": {
                    "material": "particles_add",
                    "texture": "textures/particle/vu_end_bh_nebula",
                },
            },
            "components": {
                "minecraft:emitter_local_space": {"position": True, "rotation": False},
                "minecraft:emitter_lifetime_expression": {
                    "activation_expression": 1,
                    "expiration_expression": 0,
                },
                "minecraft:emitter_rate_steady": {
                    "spawn_rate": 20,
                    "max_particles": 1,
                },
                "minecraft:emitter_shape_point": {
                    "offset": [0.0, 52.8, -29.5],
                },
                "minecraft:particle_lifetime_expression": {
                    "max_lifetime": 3600.0,
                },
                "minecraft:particle_initial_speed": 0.0,
                "minecraft:particle_initial_spin": {
                    "rotation": 0.0,
                    "rotation_rate": -2.4,
                },
                "minecraft:particle_appearance_billboard": {
                    "size": [
                        "35.0 + 1.5 * math.sin(variable.particle_age * 24.0)",
                        "35.0 + 1.5 * math.sin(variable.particle_age * 24.0)",
                    ],
                    "facing_camera_mode": "lookat_xyz",
                    "uv": {
                        "texture_width": 1,
                        "texture_height": 1,
                        "uv": [0, 0],
                        "uv_size": [1, 1],
                    },
                },
            },
        },
    }

    p_main = {
        "format_version": "1.10.0",
        "particle_effect": {
            "description": {
                "identifier": "vibrant_ultra:end_bh_main",
                "basic_render_parameters": {
                    "material": "particles_blend",
                    "texture": "textures/particle/vu_end_bh_main",
                },
            },
            "components": {
                "minecraft:emitter_local_space": {"position": True, "rotation": False},
                "minecraft:emitter_lifetime_expression": {
                    "activation_expression": 1,
                    "expiration_expression": 0,
                },
                "minecraft:emitter_rate_steady": {
                    "spawn_rate": 20,
                    "max_particles": 1,
                },
                "minecraft:emitter_shape_point": {
                    "offset": [0.0, 50.8, -28.4],
                },
                "minecraft:particle_lifetime_expression": {
                    "max_lifetime": 3600.0,
                },
                "minecraft:particle_initial_speed": 0.0,
                "minecraft:particle_appearance_billboard": {
                    "size": [27.5, 27.5],
                    "facing_camera_mode": "lookat_xyz",
                    "uv": {
                        "texture_width": 1,
                        "texture_height": 16,
                        "flipbook": {
                            "base_UV": [0, 0],
                            "size_UV": [1, 1],
                            "step_UV": [0, 1],
                            "frames_per_second": 12,
                            "max_frame": 16,
                            "loop": True,
                        },
                    },
                },
            },
        },
    }

    p_bloom = {
        "format_version": "1.10.0",
        "particle_effect": {
            "description": {
                "identifier": "vibrant_ultra:end_bh_bloom",
                "basic_render_parameters": {
                    "material": "particles_add",
                    "texture": "textures/particle/vu_end_bh_bloom",
                },
            },
            "components": {
                "minecraft:emitter_local_space": {"position": True, "rotation": False},
                "minecraft:emitter_lifetime_expression": {
                    "activation_expression": 1,
                    "expiration_expression": 0,
                },
                "minecraft:emitter_rate_steady": {
                    "spawn_rate": 20,
                    "max_particles": 1,
                },
                "minecraft:emitter_shape_point": {
                    "offset": [0.0, 50.2, -28.05],
                },
                "minecraft:particle_lifetime_expression": {
                    "max_lifetime": 3600.0,
                },
                "minecraft:particle_initial_speed": 0.0,
                "minecraft:particle_appearance_billboard": {
                    "size": [
                        "30.5 + 0.9 * math.sin(variable.particle_age * 48.0)",
                        "30.5 + 0.9 * math.sin(variable.particle_age * 48.0)",
                    ],
                    "facing_camera_mode": "lookat_xyz",
                    "uv": {
                        "texture_width": 1,
                        "texture_height": 16,
                        "flipbook": {
                            "base_UV": [0, 0],
                            "size_UV": [1, 1],
                            "step_UV": [0, 1],
                            "frames_per_second": 12,
                            "max_frame": 16,
                            "loop": True,
                        },
                    },
                },
            },
        },
    }

    # Orbiting Giant Ringed Saturn Exoplanet (upper-right of Black Hole, graceful 150s orbit!)
    p_saturn = {
        "format_version": "1.10.0",
        "particle_effect": {
            "description": {
                "identifier": "vibrant_ultra:end_bh_saturn",
                "basic_render_parameters": {
                    "material": "particles_blend",
                    "texture": "textures/particle/vu_end_bh_saturn",
                },
            },
            "components": {
                "minecraft:emitter_local_space": {"position": True, "rotation": False},
                "minecraft:emitter_lifetime_expression": {
                    "activation_expression": 1,
                    "expiration_expression": 0,
                },
                "minecraft:emitter_rate_steady": {
                    "spawn_rate": 20,
                    "max_particles": 1,
                },
                "minecraft:emitter_shape_point": {
                    "offset": [0.0, 0.0, 0.0],
                },
                "minecraft:particle_lifetime_expression": {
                    "max_lifetime": 3600.0,
                },
                "minecraft:particle_motion_parametric": {
                    "relative_position": [
                        "26.5 + 3.8 * math.cos(variable.particle_age * 2.4)",
                        "43.5 + 2.0 * math.sin(variable.particle_age * 2.4)",
                        "-27.0 + 2.0 * math.sin(variable.particle_age * 2.4)",
                    ],
                },
                "minecraft:particle_appearance_billboard": {
                    "size": [13.5, 13.5],
                    "facing_camera_mode": "lookat_xyz",
                    "uv": {
                        "texture_width": 1,
                        "texture_height": 8,
                        "flipbook": {
                            "base_UV": [0, 0],
                            "size_UV": [1, 1],
                            "step_UV": [0, 1],
                            "frames_per_second": 6,
                            "max_frame": 8,
                            "loop": True,
                        },
                    },
                },
            },
        },
    }

    # Subtle animated drifting colorful cosmic stardust floating overhead in The End sky
    p_stardust = {
        "format_version": "1.10.0",
        "particle_effect": {
            "description": {
                "identifier": "vibrant_ultra:end_bh_stardust",
                "basic_render_parameters": {
                    "material": "particles_add",
                    "texture": "textures/particle/vu_end_bh_stardust",
                },
            },
            "components": {
                "minecraft:emitter_local_space": {"position": True, "rotation": False},
                "minecraft:emitter_lifetime_expression": {
                    "activation_expression": 1,
                    "expiration_expression": 0,
                },
                "minecraft:emitter_rate_steady": {
                    "spawn_rate": 5,
                    "max_particles": 30,
                },
                "minecraft:emitter_shape_sphere": {
                    "offset": [0.0, 34.0, -18.0],
                    "radius": 32.0,
                    "surface_only": False,
                    "direction": [0.0, 0.35, -0.25],
                },
                "minecraft:particle_lifetime_expression": {
                    "max_lifetime": "math.random(4.5, 7.5)",
                },
                "minecraft:particle_initial_speed": "math.random(0.3, 0.9)",
                "minecraft:particle_motion_dynamic": {
                    "linear_acceleration": [0.0, 0.12, -0.08],
                    "linear_drag_coefficient": 0.3,
                },
                "minecraft:particle_appearance_billboard": {
                    "size": [
                        "(0.28 + 0.34 * variable.particle_random_1) * math.sin((variable.particle_age / variable.particle_lifetime) * 180.0)",
                        "(0.28 + 0.34 * variable.particle_random_1) * math.sin((variable.particle_age / variable.particle_lifetime) * 180.0)",
                    ],
                    "facing_camera_mode": "lookat_xyz",
                    "uv": {
                        "texture_width": 1,
                        "texture_height": 1,
                        "uv": [0, 0],
                        "uv_size": [1, 1],
                    },
                },
                "minecraft:particle_appearance_tinting": {
                    "color": [
                        "0.55 + 0.45 * variable.particle_random_2",
                        "0.55 + 0.40 * variable.particle_random_3",
                        "0.72 + 0.28 * variable.particle_random_4",
                        "0.85 * math.sin((variable.particle_age / variable.particle_lifetime) * 180.0)",
                    ],
                },
            },
        },
    }

    return {
        "vu_end_bh_nebula.json": p_nebula,
        "vu_end_bh_main.json": p_main,
        "vu_end_bh_bloom.json": p_bloom,
        "vu_end_bh_saturn.json": p_saturn,
        "vu_end_bh_stardust.json": p_stardust,
    }


def _install_player_entity_and_controller(stage_root: Path) -> None:
    """
    Clones Mojang's exact official 1.26.70 `entity/player.entity.json` (preserving 100% of skins,
    capes, armor, swimming, crawling, spears, first-person & third-person controllers!) and cleanly
    adds our End-only animation controller gated by Mojang's official 1.21.130+ client-side biome query:
      `query.entity_biome_has_any_tags('the_end') || query.entity_biome_has_any_identifier('minecraft:the_end')`
    """
    player_data = json.loads(REF_PLAYER_ENTITY.read_text(encoding="utf-8"))
    # Set format_version to 1.21.130 (strictly >= 1.21.130 required for query.entity_biome_has_any_tags,
    # and 100% forward-compatible across 1.21.130 AND all 26.x releases!)
    player_data["format_version"] = "1.21.130"
    desc = player_data["minecraft:client_entity"]["description"]

    # Register our 5 End Black Hole particle effects
    pe = dict(desc.get("particle_effects", {}))
    pe.update({
        "vu_end_bh_nebula": "vibrant_ultra:end_bh_nebula",
        "vu_end_bh_main": "vibrant_ultra:end_bh_main",
        "vu_end_bh_bloom": "vibrant_ultra:end_bh_bloom",
        "vu_end_bh_saturn": "vibrant_ultra:end_bh_saturn",
        "vu_end_bh_stardust": "vibrant_ultra:end_bh_stardust",
    })
    desc["particle_effects"] = pe

    # Register our End Black Hole animation controller
    anims = dict(desc.get("animations", {}))
    anims["vu_end_blackhole_ctrl"] = "controller.animation.vu.end_blackhole"
    desc["animations"] = anims

    scripts = desc["scripts"]
    scripts["should_update_effects_offscreen"] = "1.0"
    init_list = list(scripts.get("initialize", []))
    if not any("vu_in_the_end" in s for s in init_list):
        init_list.append("v.vu_in_the_end = 0.0;")
    scripts["initialize"] = init_list

    pre_list = list(scripts.get("pre_animation", []))
    if not any("vu_in_the_end" in s for s in pre_list):
        pre_list.append(
            "v.vu_in_the_end = (query.is_local_player && !variable.is_paperdoll && !variable.map_face_icon && "
            "(query.entity_biome_has_any_tags('the_end') || query.entity_biome_has_any_identifier('minecraft:the_end'))) ? 1.0 : 0.0;"
        )
    scripts["pre_animation"] = pre_list

    anim_list = list(scripts.get("animate", []))
    if "vu_end_blackhole_ctrl" not in anim_list:
        anim_list.append("vu_end_blackhole_ctrl")
    scripts["animate"] = anim_list

    _write_json(stage_root / "entity/player.entity.json", player_data)

    # Write clean 1.10.0 animation controller (identical format_version to all 74 Mojang vanilla ACs!)
    ac_data = {
        "format_version": "1.10.0",
        "animation_controllers": {
            "controller.animation.vu.end_blackhole": {
                "initial_state": "inactive",
                "states": {
                    "inactive": {
                        "transitions": [
                            {"active": "v.vu_in_the_end > 0.5"}
                        ]
                    },
                    "active": {
                        "particle_effects": [
                            {"effect": "vu_end_bh_nebula"},
                            {"effect": "vu_end_bh_main"},
                            {"effect": "vu_end_bh_bloom"},
                            {"effect": "vu_end_bh_saturn"},
                            {"effect": "vu_end_bh_stardust"},
                        ],
                        "transitions": [
                            {"inactive": "v.vu_in_the_end < 0.5"}
                        ]
                    },
                },
            }
        },
    }
    _write_json(stage_root / "animation_controllers/vu_end_blackhole.animation_controllers.json", ac_data)


def install_end_blackhole_v45(stage_root: Path) -> Dict[str, int]:
    """
    Installs the complete v4.5 ONE SINGLE GIANT COLORFUL ANIMATED IterationT Black Hole +
    Orbiting Ringed Saturn Exoplanet sky system into `stage_root`:
      - `textures/particle/vu_end_bh_main.png`     (512x8192 RGBA, 16 frames @ 12 FPS, particles_blend)
      - `textures/particle/vu_end_bh_bloom.png`    (512x8192 RGBA, 16 frames @ 12 FPS, particles_add)
      - `textures/particle/vu_end_bh_nebula.png`   (1024x1024 RGBA, continuous spin,   particles_add)
      - `textures/particle/vu_end_bh_saturn.png`   (512x4096 RGBA, 8 frames @ 6 FPS,   particles_blend)
      - `textures/particle/vu_end_bh_stardust.png` (256x256 RGBA, ambient sparkles,    particles_add)
      - 5 particle definitions in `particles/`
      - `animation_controllers/vu_end_blackhole.animation_controllers.json`
      - `entity/player.entity.json` (official 1.26.70 base + End-only Molang trigger)
    """
    p_tex_dir = stage_root / "textures/particle"
    p_json_dir = stage_root / "particles"
    p_tex_dir.mkdir(parents=True, exist_ok=True)
    p_json_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthesize all 5 high-resolution animated cosmic textures
    main_strip, bloom_strip = generate_black_hole_animated_pair(frame_size=512, n_frames=16, seed=4501)
    nebula_img = generate_cosmic_nebula_1024(size=1024, seed=4519)
    saturn_strip = generate_saturn_exoplanet_strip(frame_size=512, n_frames=8, seed=4533)
    stardust_img = generate_cosmic_stardust_sprite_256(size=256)

    main_strip.save(p_tex_dir / "vu_end_bh_main.png", format="PNG", compress_level=6)
    bloom_strip.save(p_tex_dir / "vu_end_bh_bloom.png", format="PNG", compress_level=6)
    nebula_img.save(p_tex_dir / "vu_end_bh_nebula.png", format="PNG", compress_level=6)
    saturn_strip.save(p_tex_dir / "vu_end_bh_saturn.png", format="PNG", compress_level=6)
    stardust_img.save(p_tex_dir / "vu_end_bh_stardust.png", format="PNG", compress_level=6)

    # 2. Write all 5 Bedrock particle JSONs
    p_defs = _build_particle_defs()
    for fname, pdata in p_defs.items():
        _write_json(p_json_dir / fname, pdata)

    # 3. Install player.entity.json + End-only animation controller
    _install_player_entity_and_controller(stage_root)

    return {
        "v45_end_bh_textures": 5,
        "v45_end_bh_main_frames": 16,
        "v45_end_bh_saturn_frames": 8,
        "v45_end_bh_particles": len(p_defs),
    }
