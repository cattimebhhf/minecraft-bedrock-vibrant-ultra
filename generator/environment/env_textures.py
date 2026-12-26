"""
env_textures.py - Generates ALL 36 environment, sky, moon, clouds, weather,
colormap, particle, end, enchantment glint, destroy crack, and custom
water_caustics textures listed in ref/vanilla_inventory.json["workers"]["environment_and_biomes"].

Strictly respects exact target_sizes across root Ultra, subpacks/vibrant, and
subpacks/performance, preserves all vanilla UV layouts & alpha channels, and
writes full PBR texture_sets (.texture_set.json 1.21.30) for the 6 PBR-enabled
environment/particle assets (omitting normal in performance subpack).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

from generator.core import (
    PBRMaterial,
    add_micro_detail,
    apply_cavity_ao,
    bleed_rgb_into_transparent,
    color_ramp,
    domain_warp_fbm,
    fbm,
    fbm_3d_loop,
    height_to_normal,
    load_vanilla_ref,
    pack_mer,
    ridged_fbm,
    smoothstep,
    turbulence,
    upscale_vanilla_guide,
    value_fbm,
    vibrant_harmonize,
    voronoi,
    worley_3d_loop,
)
from generator.core.pbr import _build_texture_set_json, _resize_array, _save_png

PACK_ROOT = Path("/home/antigravity/vibrant_ultra_pack/pack")
VANILLA_RP = Path("/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack")
INVENTORY_PATH = Path("/home/antigravity/vibrant_ultra_pack/ref/vanilla_inventory.json")


def _export_simple_texture(
    item: Dict[str, Any],
    ultra_arr: np.ndarray,
    pack_root: Path,
    pool: ThreadPoolExecutor,
    is_strip_frames: int = 1,
    unsharp: bool = True,
) -> None:
    """Export a non-PBR texture across Ultra (root), Vibrant, and Performance at exact target_sizes."""
    rel_stem = Path(item["pack_path"])
    uw, uh = item["target_sizes"]["ultra"]
    vw, vh = item["target_sizes"]["vibrant"]
    pw, ph = item["target_sizes"]["performance"]

    assert ultra_arr.shape[:2] == (uh, uw), f"{item['id']}: ultra {ultra_arr.shape[:2]} != {(uh, uw)}"

    u_path = pack_root / f"{rel_stem}.png"
    v_path = pack_root / "subpacks" / "vibrant" / f"{rel_stem}.png"
    p_path = pack_root / "subpacks" / "performance" / f"{rel_stem}.png"

    us_v = (0.8, 55, 3) if unsharp else None
    us_p = (0.7, 40, 3) if unsharp else None

    arr_v = _resize_array(ultra_arr, vh, vw, is_flipbook=(is_strip_frames > 1), n_frames=is_strip_frames, unsharp=us_v)
    arr_p = _resize_array(ultra_arr, ph, pw, is_flipbook=(is_strip_frames > 1), n_frames=is_strip_frames, unsharp=us_p)

    futs = [
        pool.submit(_save_png, ultra_arr, u_path, 6),
        pool.submit(_save_png, arr_v, v_path, 6),
        pool.submit(_save_png, arr_p, p_path, 6),
    ]
    for f in futs:
        f.result()


def _export_pbr_env_texture(
    item: Dict[str, Any],
    mat: PBRMaterial,
    pack_root: Path,
    pool: ThreadPoolExecutor,
    is_strip_frames: int = 1,
) -> None:
    """Export a PBR-enabled environment/particle texture with exact target_sizes per subpack."""
    rel_stem = Path(item["pack_path"])
    base_name = rel_stem.name
    rel_dir = rel_stem.parent

    uw, uh = item["target_sizes"]["ultra"]
    vw, vh = item["target_sizes"]["vibrant"]
    pw, ph = item["target_sizes"]["performance"]

    assert mat.shape == (uh, uw), f"{item['id']}: ultra {mat.shape} != {(uh, uw)}"

    is_mers = mat.has_subsurface
    mer_suffix = "_mers" if is_mers else "_mer"
    mer_key = "metalness_emissive_roughness_subsurface" if is_mers else "metalness_emissive_roughness"
    mer_stem = f"{base_name}{mer_suffix}"
    nrm_stem = f"{base_name}_normal"

    alb_u = mat.albedo
    mer_u = mat.pack_mer(enforce_mers_mutex=True)
    nrm_u = mat.resolve_normal(convention="directx")
    assert nrm_u is not None

    is_fb = is_strip_frames > 1
    alb_v = _resize_array(alb_u, vh, vw, is_flipbook=is_fb, n_frames=is_strip_frames, unsharp=(0.9, 60, 3))
    mer_v = _resize_array(mer_u, vh, vw, is_flipbook=is_fb, n_frames=is_strip_frames, is_mer=True)
    nrm_v = _resize_array(nrm_u, vh, vw, is_flipbook=is_fb, n_frames=is_strip_frames, is_normal=True)

    alb_p = _resize_array(alb_u, ph, pw, is_flipbook=is_fb, n_frames=is_strip_frames, unsharp=(0.7, 45, 3))
    mer_p = _resize_array(mer_u, ph, pw, is_flipbook=is_fb, n_frames=is_strip_frames, is_mer=True)

    u_dir = pack_root / rel_dir
    v_dir = pack_root / "subpacks" / "vibrant" / rel_dir
    p_dir = pack_root / "subpacks" / "performance" / rel_dir
    for d in (u_dir, v_dir, p_dir):
        d.mkdir(parents=True, exist_ok=True)

    futs = [
        pool.submit(_save_png, alb_u, u_dir / f"{base_name}.png", 6),
        pool.submit(_save_png, mer_u, u_dir / f"{mer_stem}.png", 6),
        pool.submit(_save_png, nrm_u, u_dir / f"{nrm_stem}.png", 6),
        pool.submit(_save_png, alb_v, v_dir / f"{base_name}.png", 6),
        pool.submit(_save_png, mer_v, v_dir / f"{mer_stem}.png", 6),
        pool.submit(_save_png, nrm_v, v_dir / f"{nrm_stem}.png", 6),
        pool.submit(_save_png, alb_p, p_dir / f"{base_name}.png", 6),
        pool.submit(_save_png, mer_p, p_dir / f"{mer_stem}.png", 6),
    ]

    ts_u = _build_texture_set_json(base_name, "1.21.30", mer_key, mer_stem, nrm_stem)
    ts_p = _build_texture_set_json(base_name, "1.21.30", mer_key, mer_stem, None)
    (u_dir / f"{base_name}.texture_set.json").write_text(json.dumps(ts_u, indent=2) + "\n", encoding="utf-8")
    (v_dir / f"{base_name}.texture_set.json").write_text(json.dumps(ts_u, indent=2) + "\n", encoding="utf-8")
    (p_dir / f"{base_name}.texture_set.json").write_text(json.dumps(ts_p, indent=2) + "\n", encoding="utf-8")

    for f in futs:
        f.result()


# ---------- 1. Sky, Sun, Moon, Clouds, Weather, End Sky ----------

def _synth_sun(w: int, h: int, vv_alpha: bool = False) -> np.ndarray:
    """Radiant golden solar disc with soft corona & subtle photosphere granulation."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - (w - 1) * 0.5) / (w * 0.5)
    dy = (yy - (h - 1) * 0.5) / (h * 0.5)
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    gran = fbm((h, w), period=14, octaves=4, seed=11 if not vv_alpha else 19)
    # Crisp solar orb (radius ~0.26) + soft warm bloom corona + gentle 8-ray glint
    disc = 1.0 - smoothstep(0.22, 0.28, r)
    corona = np.exp(-np.power(r / 0.38, 1.85)) * 0.72
    outer_glow = np.exp(-np.power(r / 0.72, 2.2)) * 0.25
    rays = (0.5 + 0.5 * np.cos(ang * 8.0 + 0.35)) * np.exp(-r * 3.6) * 0.14
    edge_fade = 1.0 - smoothstep(0.82, 0.99, r)

    intensity = np.clip((disc * (0.94 + 0.08 * gran) + corona + outer_glow + rays) * edge_fade, 0.0, 1.0).astype(np.float32)
    rgb = color_ramp(
        intensity,
        [
            (0.00, "#000000"),
            (0.12, "#381202"),
            (0.32, "#c8560c"),
            (0.58, "#ffaa32"),
            (0.80, "#ffe488"),
            (0.95, "#fffbe0"),
            (1.00, "#ffffff"),
        ],
        smooth=True,
    )
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    if vv_alpha:
        # Vibrant Visuals sun uses alpha transparency around the glowing orb
        rgba[..., :3] = color_ramp(
            np.clip(0.35 + 0.65 * intensity, 0.0, 1.0),
            [(0.0, "#ff9e2c"), (0.45, "#ffd468"), (0.8, "#fff4c6"), (1.0, "#ffffff")],
            smooth=True,
        )
        rgba[..., 3] = np.clip(np.rint(np.power(intensity, 0.85) * 255.0), 0, 255).astype(np.uint8)
    else:
        # Classic/Fancy additive blend on pure black with full alpha=255
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
    return rgba


def _synth_moon_phases(w: int, h: int) -> np.ndarray:
    """
    Crisp cratered lunar surface across the EXACT verified 4x2 Bedrock phase grid:
      Row 0: Full, Waning Gibbous (left lit), Last Quarter (left lit), Waning Crescent (left lit)
      Row 1: New (subtle earthshine), Waxing Crescent (right lit), First Quarter (right lit), Waxing Gibbous (right lit)
    """
    cell_w = w // 4
    cell_h = h // 2
    out = np.zeros((h, w, 3), dtype=np.uint8)

    # Pre-synthesize shared high-detail cratered lunar hemisphere surface
    yy, xx = np.mgrid[0:cell_h, 0:cell_w].astype(np.float32)
    nx = (xx - (cell_w - 1) * 0.5) / (cell_w * 0.30)
    ny = (yy - (cell_h - 1) * 0.5) / (cell_h * 0.30)
    r2 = nx * nx + ny * ny
    r = np.sqrt(r2)
    nz = np.sqrt(np.maximum(1.0 - r2, 0.0))

    mare = domain_warp_fbm((cell_h, cell_w), period=4, octaves=5, warp_amp=0.14, seed=401)
    craters_lg = voronoi((cell_h, cell_w), cells=7, jitter=0.90, seed=402)
    craters_sm = voronoi((cell_h, cell_w), cells=18, jitter=0.88, seed=403)
    rim_lg = smoothstep(0.18, 0.34, craters_lg.f1) * (1.0 - smoothstep(0.34, 0.50, craters_lg.f1))
    bowl_lg = 1.0 - smoothstep(0.0, 0.32, craters_lg.f1)
    bowl_sm = 1.0 - smoothstep(0.0, 0.28, craters_sm.f1)
    albedo_val = np.clip(0.56 + 0.26 * mare + 0.16 * rim_lg - 0.18 * bowl_lg - 0.10 * bowl_sm, 0.12, 1.0).astype(np.float32)
    moon_rgb = color_ramp(
        albedo_val,
        [(0.0, "#4c5464"), (0.38, "#8c96a8"), (0.72, "#cfd8e8"), (1.0, "#f5f8ff")],
        smooth=True,
    ).astype(np.float32)

    disk_mask = 1.0 - smoothstep(0.95, 1.03, r)
    # Soft atmospheric moonlight halo around full/gibbous moon
    halo_base = np.exp(-np.power(r / 1.48, 2.2)) * (1.0 - smoothstep(2.4, 3.1, r))

    # Sun direction (sx, sy, sz) for all 8 Bedrock phases (row, col)
    # Row 0: Full -> Waning (left lit => sx < 0); Row 1: New -> Waxing (right lit => sx > 0)
    phase_angles = [
        # Row 0: Full, Waning Gibbous, Last Quarter, Waning Crescent
        (0, 0, 0.00),
        (0, 1, -0.78),
        (0, 2, -1.57),
        (0, 3, -2.35),
        # Row 1: New, Waxing Crescent, First Quarter, Waxing Gibbous
        (1, 0, 3.14),
        (1, 1, 2.35),
        (1, 2, 1.57),
        (1, 3, 0.78),
    ]

    for row_i, col_i, phi in phase_angles:
        sx = float(np.sin(phi))
        sz = float(np.cos(phi))
        sy = -0.15
        slen = np.sqrt(sx * sx + sy * sy + sz * sz)
        sx, sy, sz = sx / slen, sy / slen, sz / slen

        # Smooth Lambertian + Oren-Nayar lunar terminator (moon dust is retro-reflective!)
        ndotl = nx * sx + ny * sy + nz * sz
        lit = smoothstep(-0.08, 0.28, ndotl) * (0.72 + 0.28 * np.clip(ndotl, 0.0, 1.0))
        # Subtle bluish earthshine on the dark side so new/crescent phases look realistic
        earthshine = 0.085
        illum = np.clip(earthshine + (1.0 - earthshine) * lit, 0.0, 1.0)
        lit_frac = 0.5 * (1.0 + sz)

        cell_f = moon_rgb * (illum * disk_mask)[..., None]
        # Subtle silver-blue lunar halo scaled by phase illumination
        halo_rgb = np.array([150.0, 182.0, 245.0], dtype=np.float32) * (0.28 * lit_frac + 0.04) * halo_base[..., None]
        cell_f = np.clip(cell_f + halo_rgb * (1.0 - disk_mask * 0.65)[..., None], 0.0, 255.0)
        out[row_i * cell_h : (row_i + 1) * cell_h, col_i * cell_w : (col_i + 1) * cell_w] = np.rint(cell_f).astype(np.uint8)

    return out


def _synth_clouds(w: int, h: int) -> np.ndarray:
    """100% seamless billowing volumetric-style cumulus cloud sheet (RGBA)."""
    macro = domain_warp_fbm((h, w), period=6, octaves=5, warp_period=3, warp_amp=0.14, seed=501, warp_levels=2)
    wisps = fbm((h, w), period=14, octaves=4, persistence=0.55, seed=502)
    puffs = turbulence((h, w), period=10, octaves=4, seed=503)

    cloud = np.clip(0.62 * macro + 0.24 * wisps + 0.14 * (1.0 - puffs), 0.0, 1.0).astype(np.float32)
    alpha = smoothstep(0.46, 0.72, cloud)
    # Sunlit warm-white cloud peaks & gentle cool-blue cloud thickness shading
    shade = np.clip((cloud - 0.45) / 0.55, 0.0, 1.0).astype(np.float32)
    rgb = color_ramp(shade, [(0.0, "#d8e6f7"), (0.45, "#eef4fc"), (1.0, "#ffffff")], smooth=True)

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = np.clip(np.rint(alpha * 245.0), 0, 255).astype(np.uint8)
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)
    return rgba


def _synth_weather(w: int, h: int) -> np.ndarray:
    """
    512x512 weather atlas strictly aligned to vanilla 32x32 weather.png UV layout:
      - rows 0..3/32: crisp crystalline snowflakes
      - rows 4..19/32: sleek rain streaks with delicate specular highlight
      - rows 20..31/32: crisp raindrop impact splashes
    """
    ref = load_vanilla_ref(VANILLA_RP / "textures/environment/weather.png")
    guide = upscale_vanilla_guide(ref, target_size=(h, w), alpha_mode="smooth", bleed_rgb=True)

    # Enhance texture crispness & icy sheen strictly inside vanilla's alpha layout
    sparkle = fbm((h, w), period=(16, 32), octaves=3, seed=511)
    a_f = guide.alpha_u8.astype(np.float32) / 255.0

    yy = (np.arange(h, dtype=np.float32) / float(h))[:, None]
    snow_zone = yy < (4.0 / 32.0)
    rain_zone = (yy >= (4.0 / 32.0)) & (yy < (20.0 / 32.0))

    rgb = np.empty((h, w, 3), dtype=np.float32)
    # Snowflakes: crisp bright icy white; Rain: cool shimmering silver-cyan; Splashes: pale misty blue-white
    rgb[..., 0] = np.where(snow_zone, 245.0, np.where(rain_zone, 198.0 + 38.0 * sparkle, 214.0 + 28.0 * sparkle))
    rgb[..., 1] = np.where(snow_zone, 250.0, np.where(rain_zone, 224.0 + 26.0 * sparkle, 232.0 + 20.0 * sparkle))
    rgb[..., 2] = np.where(snow_zone, 255.0, 255.0)

    # Slightly sharpen rain/snow alpha contrast so streaks look crisp & refined
    a_sharp = np.clip(np.power(a_f, 0.85) * 1.05, 0.0, 1.0)
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(np.rint(a_sharp * 255.0), 0, 255).astype(np.uint8)
    return bleed_rgb_into_transparent(rgba, alpha_threshold=0)


def _synth_end_sky(w: int, h: int, portal_starfield: bool = False) -> np.ndarray:
    """Breathtaking seamless cosmic purple-indigo End nebula & twinkling starfield."""
    neb1 = domain_warp_fbm((h, w), period=4, octaves=5, warp_period=3, warp_amp=0.18, seed=601 if not portal_starfield else 621, warp_levels=2)
    neb2 = domain_warp_fbm((h, w), period=6, octaves=4, warp_period=4, warp_amp=0.14, seed=602 if not portal_starfield else 622, mode="ridged")
    dust = fbm((h, w), period=10, octaves=4, seed=603)

    if portal_starfield:
        base_rgb = color_ramp(
            np.clip(0.60 * neb1 + 0.40 * neb2, 0.0, 1.0),
            [(0.0, "#02050a"), (0.35, "#071828"), (0.65, "#14385c"), (0.88, "#3e5cb0"), (1.0, "#90d8ff")],
            smooth=True,
        ).astype(np.float32)
    else:
        # Calibrated luminance so Bedrock's End sky tint renders a vivid cosmic nebula (not pure black)
        base_rgb = color_ramp(
            np.clip(0.55 * neb1 + 0.30 * neb2 + 0.15 * dust, 0.0, 1.0),
            [(0.0, "#120a24"), (0.30, "#241446"), (0.58, "#4c267c"), (0.80, "#8646b8"), (1.0, "#d296ff")],
            smooth=True,
        ).astype(np.float32)

    # Crisp multi-scale pinpoint stars (periodic Voronoi centers -> zero seams!)
    rng = np.random.default_rng(609 if not portal_starfield else 629)
    n_stars = 750 if not portal_starfield else 1100
    xs = rng.integers(0, w, size=n_stars)
    ys = rng.integers(0, h, size=n_stars)
    brights = np.power(rng.random(n_stars), 2.4)
    star_colors = np.array([
        [255, 250, 255], [220, 235, 255], [248, 200, 255], [180, 245, 255], [255, 232, 196]
    ], dtype=np.float32)
    star_layer = np.zeros((h, w, 3), dtype=np.float32)
    for sx, sy, br, ci in zip(xs, ys, brights, rng.integers(0, len(star_colors), size=n_stars)):
        col = star_colors[ci] * (0.45 + 0.55 * br)
        star_layer[sy, sx] = np.maximum(star_layer[sy, sx], col)
        if br > 0.65:
            # Tiny 1-pixel periodic cross glint on brightest stars
            for oy, ox in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                star_layer[(sy + oy) % h, (sx + ox) % w] = np.maximum(
                    star_layer[(sy + oy) % h, (sx + ox) % w], col * 0.45
                )
    # Soft pinpoint glow
    star_glow = ndimage.gaussian_filter(star_layer, sigma=(1.2, 1.2, 0.0), mode="wrap")
    rgb = np.clip(np.rint(base_rgb + star_layer * 0.95 + star_glow * 0.85), 0, 255).astype(np.uint8)

    if portal_starfield:
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        return rgba
    return rgb


def _synth_end_flash(w: int, h: int) -> np.ndarray:
    """Radiant Vibrant Visuals End cosmic amethyst/magenta supernova flash on black."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - (w - 1) * 0.5) / (w * 0.5)
    dy = (yy - (h - 1) * 0.5) / (h * 0.5)
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    fil = fbm((h, w), period=10, octaves=4, seed=640)
    rays = (0.5 + 0.5 * np.cos(ang * 6.0 + (fil - 0.5) * 1.4)) * np.exp(-r * 2.4)
    core = np.exp(-np.power(r / 0.24, 1.7))
    halo = np.exp(-np.power(r / 0.56, 2.0)) * 0.55
    fade = 1.0 - smoothstep(0.75, 0.98, r)
    val = np.clip((core + halo + rays * 0.35) * fade, 0.0, 1.0).astype(np.float32)
    return color_ramp(
        val,
        [(0.0, "#000000"), (0.18, "#340a54"), (0.45, "#9424d6"), (0.74, "#e67aff"), (0.92, "#ffe0ff"), (1.0, "#ffffff")],
        smooth=True,
    )


def _synth_end_portal_colors(w: int, h: int) -> np.ndarray:
    """16x16 End portal parallax color tint palette (enhanced from vanilla 4x4)."""
    van = Image.open(VANILLA_RP / "textures/environment/end_portal_colors.png").convert("RGBA")
    arr = np.asarray(van.resize((w, h), Image.Resampling.NEAREST), dtype=np.uint8)
    arr = vibrant_harmonize(arr, saturation=1.18, contrast=1.06)
    arr[..., 3] = 255
    return arr


# ---------- 2. Biome Colormaps (Exact 256x256 LUTs) ----------

def _synth_colormap(item: Dict[str, Any]) -> np.ndarray:
    """
    Enhance vanilla 256x256 biome tint colormap with Complementary/BSL vibrancy:
    richer emerald forests/jungles, sun-kissed warm plains/savanna, crisp evergreens,
    preserving exact triangular biome temperature/humidity LUT coordinates!
    """
    van_p = VANILLA_RP / item["vanilla_file"]
    im = Image.open(van_p)
    has_a = (item["vanilla_mode"] == "RGBA")
    arr = np.asarray(im.convert("RGBA" if has_a else "RGB"), dtype=np.uint8)
    cid = item["id"]

    if "swamp" in cid:
        # Keep moody atmospheric swamp feel while lifting muddy dullness slightly
        out = vibrant_harmonize(arr, saturation=1.10, contrast=1.04, brightness=1.02, warmth=0.02)
    elif "dry_foliage" in cid:
        out = vibrant_harmonize(arr, saturation=1.16, contrast=1.05, brightness=1.02, warmth=0.06)
    elif "evergreen" in cid:
        out = vibrant_harmonize(arr, saturation=1.14, contrast=1.05, brightness=1.03, warmth=-0.03)
    elif "birch" in cid:
        out = vibrant_harmonize(arr, saturation=1.18, contrast=1.04, brightness=1.04, warmth=0.05)
    else:
        # grass.png & foliage.png: vibrant lush emerald greens & warm golden meadows
        out = vibrant_harmonize(arr, saturation=1.20, contrast=1.05, brightness=1.03, warmth=0.02)

    if has_a:
        out[..., 3] = 255
    return out


# ---------- 3. UV-Aligned PBR Entities & Particles ----------

def _synth_endercrystal(item: Dict[str, Any]) -> PBRMaterial:
    uw, uh = item["target_sizes"]["ultra"]
    ref = load_vanilla_ref(VANILLA_RP / item["vanilla_file"])
    guide = upscale_vanilla_guide(ref, target_size=(uh, uw), alpha_mode="cutout", bleed_rgb=True)
    inside = guide.island_mask

    facets = voronoi((uh, uw), cells=(16, 8), jitter=0.75, seed=701, metric="manhattan")
    detail = fbm((uh, uw), period=(16, 8), octaves=4, seed=702)
    base_f = guide.guide_rgb.astype(np.float32) * 0.65 + guide.nearest_rgb.astype(np.float32) * 0.35
    r_c, g_c, b_c = base_f[..., 0] / 255.0, base_f[..., 1] / 255.0, base_f[..., 2] / 255.0
    luma = 0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c

    # Magenta/purple crystal core vs glass frame vs dark metallic base
    magenta = smoothstep(0.14, 0.36, (r_c + b_c) * 0.5 - g_c) * inside
    glass_frame = smoothstep(0.55, 0.80, luma) * (1.0 - magenta) * inside
    base_rock = (1.0 - magenta) * (1.0 - glass_frame) * inside

    mod = (facets.cell_id - 0.5) * 0.18 * magenta + (detail - 0.5) * 0.18 * base_rock
    rgb = np.clip(np.rint(base_f * (1.0 + mod[..., None])), 0, 255).astype(np.uint8)
    rgb = vibrant_harmonize(rgb, saturation=1.18, contrast=1.06)

    h_f = np.clip(0.35 + 0.35 * (1.0 - facets.f1) * magenta + 0.25 * glass_frame + 0.20 * detail * base_rock, 0.0, 1.0).astype(np.float32)
    emi = np.clip(magenta * (0.78 + 0.22 * (1.0 - facets.f1)), 0.0, 1.0).astype(np.float32)
    met = np.clip(0.65 * base_rock, 0.0, 0.85).astype(np.float32)
    rgh = np.clip(0.10 * (magenta + glass_frame) + 0.42 * base_rock + 0.12 * detail, 0.06, 0.75).astype(np.float32)
    nrm = height_to_normal(h_f, strength=3.0, periodic=False)
    nrm[~inside] = np.array([128, 128, 255], dtype=np.uint8)

    rgba = np.empty((uh, uw, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = guide.alpha_u8
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)
    return PBRMaterial(albedo=rgba, height=h_f, metallic=met, emissive=emi, roughness=rgh, normal=nrm, periodic=False)


def _synth_endercrystal_beam(item: Dict[str, Any]) -> PBRMaterial:
    uw, uh = item["target_sizes"]["ultra"]
    ref = load_vanilla_ref(VANILLA_RP / item["vanilla_file"])
    guide = upscale_vanilla_guide(ref, target_size=(uh, uw), alpha_mode="smooth", bleed_rgb=True)
    inside = guide.alpha_u8 > 0

    energy = domain_warp_fbm((uh, uw), period=(4, 32), octaves=4, warp_amp=0.06, seed=710, mode="ridged")
    base_f = guide.guide_rgb.astype(np.float32)
    tint = color_ramp(energy, [(0.0, "#c896ff"), (0.5, "#f0dcff"), (1.0, "#ffffff")], smooth=True).astype(np.float32)
    rgb = np.clip(np.rint(base_f * 0.55 + tint * 0.45), 0, 255).astype(np.uint8)

    rgba = np.empty((uh, uw, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = guide.alpha_u8
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)

    a_f = guide.alpha_u8.astype(np.float32) / 255.0
    emi = np.clip(a_f * (0.75 + 0.25 * energy), 0.0, 1.0).astype(np.float32)
    nrm = height_to_normal(energy, strength=1.8, periodic=True)
    nrm[~inside] = np.array([128, 128, 255], dtype=np.uint8)
    return PBRMaterial(albedo=rgba, height=energy, metallic=0.0, emissive=emi, roughness=0.20, normal=nrm, periodic=False)


def _synth_particle_sheet(item: Dict[str, Any], seed: int = 750) -> Tuple[PBRMaterial, int]:
    """
    UV-aligned illustrated-HD particle sheets (particles.png 16x16 grid,
    campfire_smoke 12f, soul 11f, sculk_soul 11f) with selective emissive & PBR.
    """
    pid = item["id"]
    uw, uh = item["target_sizes"]["ultra"]
    ref = load_vanilla_ref(VANILLA_RP / item["vanilla_file"])

    is_smoke = "smoke" in pid
    is_soul = "soul" in pid
    n_frames = (uh // uw) if (uh > uw and uh % uw == 0) else 1

    # Preserve crisp sprite outlines while smoothing organic wispy particles
    a_mode = "smooth" if is_smoke else "cutout"
    guide = upscale_vanilla_guide(ref, target_size=(uh, uw), alpha_mode=a_mode, bleed_rgb=True)
    inside = guide.alpha_u8 > 0
    a_f = guide.alpha_u8.astype(np.float32) / 255.0

    # Procedural fine grain scaled cleanly to sprite size
    px = max(8, uw // 16)
    py = max(8, uh // 16)
    wisp = domain_warp_fbm((uh, uw), period=(px, py), octaves=4, warp_amp=0.04, seed=seed)
    base_f = guide.guide_rgb.astype(np.float32) * 0.65 + guide.nearest_rgb.astype(np.float32) * 0.35

    r_c, g_c, b_c = base_f[..., 0] / 255.0, base_f[..., 1] / 255.0, base_f[..., 2] / 255.0
    luma = 0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c
    sat = (np.maximum(np.maximum(r_c, g_c), b_c) - np.minimum(np.minimum(r_c, g_c), b_c)) / np.maximum(np.maximum(r_c, g_c), np.maximum(b_c, 1e-4))

    if is_smoke:
        rgb = np.clip(np.rint(base_f * (0.88 + 0.24 * wisp[..., None])), 0, 255).astype(np.uint8)
        h_f = np.clip((0.35 + 0.55 * wisp) * a_f, 0.0, 1.0).astype(np.float32)
        emi = np.zeros((uh, uw), dtype=np.float32)
        rgh = np.full((uh, uw), 0.92, dtype=np.float32)
        sub = np.where(inside, 0.35 * a_f, 0.0).astype(np.float32)
    elif is_soul:
        # Ethereal glowing cyan/turquoise soul spirits
        tint = color_ramp(wisp, [(0.0, "#24a8c8"), (0.5, "#68ecff"), (1.0, "#e6ffff")], smooth=True).astype(np.float32)
        mix = 0.35 if "sculk" in pid else 0.22
        rgb = np.clip(np.rint(base_f * (1.0 - mix) + tint * mix), 0, 255).astype(np.uint8)
        h_f = np.clip((0.40 + 0.50 * wisp) * a_f, 0.0, 1.0).astype(np.float32)
        emi = np.clip(a_f * (0.65 + 0.35 * luma), 0.0, 1.0).astype(np.float32)
        rgh = np.full((uh, uw), 0.45, dtype=np.float32)
        sub = None
    else:
        # Main 16x16 particle sprite sheet: flames, bubbles, hearts, sparkles, runes, rain, explosions!
        rgb = np.clip(np.rint(base_f * (0.90 + 0.20 * wisp[..., None])), 0, 255).astype(np.uint8)
        rgb = vibrant_harmonize(rgb, saturation=1.14, contrast=1.06)
        h_f = np.clip((0.35 + 0.45 * guide.edge_distance + 0.20 * wisp) * a_f, 0.0, 1.0).astype(np.float32)
        # Selective emissive on bright warm flames / glowing magic / redstone / glint sprites
        warm_or_magic = smoothstep(0.32, 0.60, sat) * smoothstep(0.45, 0.78, luma)
        emi = np.clip(a_f * warm_or_magic * 0.85, 0.0, 0.92).astype(np.float32)
        rgh = np.clip(0.75 - 0.35 * warm_or_magic, 0.25, 0.88).astype(np.float32)
        sub = None

    rgba = np.empty((uh, uw, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = guide.alpha_u8
    rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)

    nrm = height_to_normal(h_f, strength=2.0, periodic=False)
    nrm[~inside] = np.array([128, 128, 255], dtype=np.uint8)
    mat = PBRMaterial(albedo=rgba, height=h_f, metallic=0.0, emissive=emi, roughness=rgh, subsurface=sub, normal=nrm, periodic=False)
    return mat, n_frames


# ---------- 4. Enchantment Glint, Destroy Stages, and Custom Water Caustics ----------

def _synth_enchanted_glint(w: int, h: int, rgba_out: bool = False, seed: int = 810) -> np.ndarray:
    """Seamless diagonal iridescent amethyst-violet enchantment shimmer."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / float(w)
    warp = fbm((h, w), period=4, octaves=4, seed=seed)
    # Periodic diagonal ribbons (integer frequencies 3*x + 2*y wrap seamlessly!)
    band1 = 0.5 + 0.5 * np.sin(2.0 * np.pi * (xx * 3.0 + yy * 2.0) + (warp - 0.5) * 4.5)
    band2 = 0.5 + 0.5 * np.sin(2.0 * np.pi * (xx * 5.0 - yy * 3.0) + (warp - 0.5) * 3.0)
    shimmer = np.clip(np.power(band1, 2.2) * 0.72 + np.power(band2, 3.0) * 0.38, 0.0, 1.0).astype(np.float32)
    rgb = color_ramp(
        shimmer,
        [(0.0, "#080212"), (0.28, "#3e1278"), (0.60, "#8f3ce6"), (0.85, "#d89eff"), (1.0, "#ffffff")],
        smooth=True,
    )
    if rgba_out:
        out = np.empty((h, w, 4), dtype=np.uint8)
        out[..., :3] = rgb
        out[..., 3] = np.clip(np.rint((0.25 + 0.75 * shimmer) * 255.0), 0, 255).astype(np.uint8)
        return out
    return rgb


def _synth_destroy_stages(w: int, h: int) -> List[np.ndarray]:
    """Progressive fractured rock crack overlays (stages 0..9, 512x512 RGBA)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / float(h)
    r_center = np.hypot(xx - 0.5, yy - 0.5) * 1.42
    v1 = voronoi((h, w), cells=6, jitter=0.92, seed=851, warp_amp=0.045, warp_period=6)
    v2 = voronoi((h, w), cells=12, jitter=0.90, seed=852, warp_amp=0.030, warp_period=8)
    jagged = ridged_fbm((h, w), period=16, octaves=4, seed=853)

    # Primary & secondary crack distance fields
    c1 = v1.edge
    c2 = v2.edge
    stages: List[np.ndarray] = []
    for st in range(10):
        t = (st + 1) / 10.0  # 0.1 -> 1.0
        radius_limit = 0.24 + 0.82 * t
        radial_env = 1.0 - smoothstep(radius_limit - 0.12, radius_limit + 0.04, r_center + (jagged - 0.5) * 0.18)

        w_primary = 0.008 + 0.048 * (t ** 1.35)
        w_secondary = max(0.0, (t - 0.25) * 0.034)
        crack1 = (1.0 - smoothstep(w_primary * 0.45, w_primary, c1)) * radial_env
        crack2 = (1.0 - smoothstep(w_secondary * 0.45, max(w_secondary, 1e-4), c2)) * radial_env * (0.85 if t > 0.25 else 0.0)
        mask = np.clip(np.maximum(crack1, crack2), 0.0, 1.0).astype(np.float32)

        # Deep charcoal-black core with subtle dark-gray fractured edge rim
        core = smoothstep(0.45, 0.85, mask)
        val = np.clip(np.rint(68.0 * (1.0 - core) + 10.0 * core), 0, 255).astype(np.uint8)
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = val
        rgba[..., 1] = val
        rgba[..., 2] = val
        rgba[..., 3] = np.clip(np.rint(mask * (165.0 + 85.0 * t)), 0, 255).astype(np.uint8)
        stages.append(rgba)
    return stages


def _synth_water_caustics(frame_w: int, n_frames: int) -> np.ndarray:
    """
    Custom 16-frame 3D-periodic optical refractive water caustics vertical strip
    (`256x4096` Ultra -> `128x2048` Vibrant -> `64x1024` Performance).
    Bright sharp refractive light webs on deep dark background, 100% seamless in X, Y, and time Z!
    """
    frames = []
    for fi in range(n_frames):
        z = fi / float(n_frames)
        v_a = worley_3d_loop(frame_w, z, cells=(5, 5, 3), jitter=0.92, seed=901, need_f1=False, need_f2=False, need_edge=True, need_cell_id=False)
        v_b = worley_3d_loop(frame_w, z, cells=(7, 7, 3), jitter=0.90, seed=917, need_f1=False, need_f2=False, need_edge=True, need_cell_id=False)
        # Sharp bright caustic filaments right along Voronoi ridges (edge -> 0)
        web_a = np.exp(-np.power(v_a.edge / 0.11, 1.65))
        web_b = np.exp(-np.power(v_b.edge / 0.13, 1.65))
        # Subtle RGB chromatic dispersion shift (periodic integer roll by 1-2 px) for realistic prism caustics!
        caustic = np.clip(web_a * 0.78 + web_b * 0.48 + web_a * web_b * 0.55, 0.0, 1.0).astype(np.float32)
        c_r = np.roll(caustic, 1, axis=1)
        c_g = caustic
        c_b = np.roll(caustic, -1, axis=1)
        rgb = np.empty((frame_w, frame_w, 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(np.rint(c_r * 235.0), 0, 255).astype(np.uint8)
        rgb[..., 1] = np.clip(np.rint(c_g * 250.0), 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip(np.rint(c_b * 255.0), 0, 255).astype(np.uint8)
        frames.append(rgb)
    return np.concatenate(frames, axis=0)


# ---------- Master Environment Generator ----------

def generate_all_env_textures(pack_root: Path = PACK_ROOT) -> int:
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    eb = inv["workers"]["environment_and_biomes"]
    textures: List[Dict[str, Any]] = eb["textures"]
    custom_vv: List[Dict[str, Any]] = eb["custom_vv_textures"]

    t0 = time.perf_counter()
    destroy_cache: Optional[List[np.ndarray]] = None
    count = 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        for item in textures:
            tid = item["id"]
            uw, uh = item["target_sizes"]["ultra"]
            t_it = time.perf_counter()

            if tid == "environment/sun":
                _export_simple_texture(item, _synth_sun(uw, uh, vv_alpha=False), pack_root, pool, unsharp=False)
            elif tid == "environment/sun_vv":
                _export_simple_texture(item, _synth_sun(uw, uh, vv_alpha=True), pack_root, pool, unsharp=False)
            elif tid == "environment/moon_phases":
                _export_simple_texture(item, _synth_moon_phases(uw, uh), pack_root, pool, unsharp=True)
            elif tid == "environment/clouds":
                _export_simple_texture(item, _synth_clouds(uw, uh), pack_root, pool, unsharp=False)
            elif tid == "environment/weather":
                _export_simple_texture(item, _synth_weather(uw, uh), pack_root, pool, unsharp=False)
            elif tid == "environment/end_sky":
                _export_simple_texture(item, _synth_end_sky(uw, uh, portal_starfield=False), pack_root, pool, unsharp=False)
            elif tid == "environment/end_flash":
                _export_simple_texture(item, _synth_end_flash(uw, uh), pack_root, pool, unsharp=False)
            elif tid == "environment/end_portal_colors":
                _export_simple_texture(item, _synth_end_portal_colors(uw, uh), pack_root, pool, unsharp=False)
            elif tid == "entity/end_portal":
                _export_simple_texture(item, _synth_end_sky(uw, uh, portal_starfield=True), pack_root, pool, unsharp=False)
            elif tid == "entity/endercrystal/endercrystal":
                _export_pbr_env_texture(item, _synth_endercrystal(item), pack_root, pool)
            elif tid == "entity/endercrystal/endercrystal_beam":
                _export_pbr_env_texture(item, _synth_endercrystal_beam(item), pack_root, pool)
            elif item["category"] == "colormap":
                _export_simple_texture(item, _synth_colormap(item), pack_root, pool, unsharp=False)
            elif item["category"] == "particles":
                mat, nf = _synth_particle_sheet(item, seed=750 + count * 17)
                _export_pbr_env_texture(item, mat, pack_root, pool, is_strip_frames=nf)
            elif tid == "misc/enchanted_item_glint":
                _export_simple_texture(item, _synth_enchanted_glint(uw, uh, rgba_out=False, seed=810), pack_root, pool, unsharp=False)
            elif tid == "misc/enchanted_actor_glint":
                _export_simple_texture(item, _synth_enchanted_glint(uw, uh, rgba_out=True, seed=820), pack_root, pool, unsharp=False)
            elif tid.startswith("environment/destroy_stage_"):
                if destroy_cache is None:
                    destroy_cache = _synth_destroy_stages(uw, uh)
                st_idx = int(tid.rsplit("_", 1)[1])
                _export_simple_texture(item, destroy_cache[st_idx], pack_root, pool, unsharp=False)
            else:
                raise KeyError(f"Unhandled environment texture id: {tid}")

            count += 1
            print(f"[env_textures {count:2d}/{len(textures) + len(custom_vv)}] {tid:36s} {uw}x{uh} ({time.perf_counter()-t_it:.2f}s)", flush=True)

        # Custom Vibrant Visuals water caustics animated strip
        for item in custom_vv:
            uw, uh = item["target_sizes"]["ultra"]
            n_f = int(item["frames"])
            t_it = time.perf_counter()
            caustics = _synth_water_caustics(uw, n_f)
            _export_simple_texture(item, caustics, pack_root, pool, is_strip_frames=n_f, unsharp=False)
            count += 1
            print(f"[env_textures {count:2d}/{len(textures) + len(custom_vv)}] {item['id']:36s} {uw}x{uh} ({n_f}f) ({time.perf_counter()-t_it:.2f}s)", flush=True)

    print(f"[env_textures] Completed all {count} environment/sky/colormap/particle/caustics textures in {time.perf_counter()-t0:.1f}s")
    return count


if __name__ == "__main__":
    generate_all_env_textures()
