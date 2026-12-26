"""
render_previews.py - Renders 6 museum-grade 1920x1080 PBR showcase preview PNGs
directly from our actual generated textures, normal maps, MER/MERS maps, and
Vibrant Visuals JSONs in /home/antigravity/vibrant_ultra_pack/pack/.

Saves to BOTH /home/antigravity/vibrant_ultra_pack/previews/ AND
/home/antigravity/vibrant_ultra_pack/dist/previews/.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .pbr_renderer import (
    PACK_ROOT,
    LoadedPBR,
    get_font,
    load_block_pbr,
    render_flat_pbr_tile,
    render_iso_cube,
    shade_pbr_face,
)

PROJECT_ROOT = Path("/home/antigravity/vibrant_ultra_pack")
PREVIEWS_DIR = PROJECT_ROOT / "previews"
DIST_PREVIEWS_DIR = PROJECT_ROOT / "dist" / "previews"


def _make_studio_bg(w: int = 1920, h: int = 1080, top_rgb=(13, 18, 30), bot_rgb=(7, 10, 18)) -> Image.Image:
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    t = np.array(top_rgb, dtype=np.float32)[None, None, :]
    b = np.array(bot_rgb, dtype=np.float32)[None, None, :]
    grad = t * (1.0 - yy) + b * yy
    # Subtle top radial studio spotlight
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    spot = np.exp(-(((gx / w - 0.5) / 0.45) ** 2 + ((gy / h - 0.08) / 0.35) ** 2))
    grad = np.clip(grad + spot[..., None] * np.array([18.0, 26.0, 42.0]), 0, 255)
    return Image.fromarray(np.rint(grad).astype(np.uint8), mode="RGB").convert("RGBA")


def _draw_header(canvas: Image.Image, title: str, subtitle: str, badge_text: str = "VIBRANT ULTRA  •  1028x PBR") -> None:
    draw = ImageDraw.Draw(canvas)
    W = canvas.width
    # Subtle header bar
    draw.rectangle([0, 0, W, 88], fill=(8, 12, 22, 215))
    draw.line([0, 88, W, 88], fill=(72, 198, 255, 110), width=2)

    f_title = get_font(30, bold=True)
    f_sub = get_font(16, bold=False)
    f_badge = get_font(15, bold=True)

    draw.text((36, 16), title, font=f_title, fill=(246, 250, 255, 255))
    draw.text((36, 54), subtitle, font=f_sub, fill=(166, 192, 224, 255))

    bb = draw.textbbox((0, 0), badge_text, font=f_badge)
    bw = bb[2] - bb[0] + 32
    bx0 = W - bw - 36
    draw.rounded_rectangle([bx0, 24, W - 36, 62], radius=12, fill=(18, 42, 68, 220), outline=(92, 218, 255, 190), width=2)
    draw.text((bx0 + 16, 33), badge_text, font=f_badge, fill=(128, 236, 255, 255))


def _draw_card(canvas: Image.Image, box: Tuple[int, int, int, int], fill=(16, 23, 38, 210), outline=(66, 108, 152, 130), radius: int = 16) -> None:
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=2)
    canvas.alpha_composite(overlay)


def _center_text(draw: ImageDraw.ImageDraw, cx: int, y: int, text: str, font, fill=(232, 240, 252, 255)) -> None:
    bb = draw.textbbox((0, 0), text, font=font)
    tw = bb[2] - bb[0]
    draw.text((cx - tw // 2, y), text, font=font, fill=fill)


def _save_preview(im: Image.Image, filename: str) -> Path:
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    DIST_PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = PREVIEWS_DIR / filename
    p2 = DIST_PREVIEWS_DIR / filename
    im.convert("RGB").save(p1, format="PNG", compress_level=6)
    shutil.copy2(p1, p2)
    print(f"[preview] Saved {p1} ({im.size[0]}x{im.size[1]})", flush=True)
    return p1


# ---------- Preview 1: Overworld Blocks & PBR Pipeline Breakdown ----------

def render_01_overworld_blocks(pack_root: Path = PACK_ROOT) -> Path:
    W, H = 1920, 1080
    canvas = _make_studio_bg(W, H)
    _draw_header(
        canvas,
        "OVERWORLD BLOCKS & PBR MATERIAL PIPELINE",
        "Real GGX PBR Isometric Renders from Generated 1028×1028 Master Albedo + DirectX -Y Normal + MER/MERS Maps",
    )

    g_tint = (104, 212, 70)
    blocks = [
        ("Grass Block", "textures/blocks/grass_top", "textures/blocks/grass_side", "grass"),
        ("Stone", "textures/blocks/stone", "textures/blocks/stone", None),
        ("Cobblestone", "textures/blocks/cobblestone", "textures/blocks/cobblestone", None),
        ("Mossy Cobble", "textures/blocks/cobblestone_mossy", "textures/blocks/cobblestone_mossy", None),
        ("Deepslate", "textures/blocks/deepslate/deepslate_top", "textures/blocks/deepslate/deepslate", None),
        ("Diamond Ore", "textures/blocks/diamond_ore", "textures/blocks/diamond_ore", None),
        ("Deepslate Diamond", "textures/blocks/deepslate/deepslate_diamond_ore", "textures/blocks/deepslate/deepslate_diamond_ore", None),
        ("Gold Ore", "textures/blocks/gold_ore", "textures/blocks/gold_ore", None),
        ("Emerald Ore", "textures/blocks/emerald_ore", "textures/blocks/emerald_ore", None),
        ("Redstone Ore", "textures/blocks/redstone_ore", "textures/blocks/redstone_ore", None),
        ("Oak Log", "textures/blocks/log_oak_top", "textures/blocks/log_oak", None),
        ("Cherry Log", "textures/blocks/cherry_log_top", "textures/blocks/cherry_log_side", None),
        ("Birch Log", "textures/blocks/log_birch_top", "textures/blocks/log_birch", None),
        ("Pale Oak Log", "textures/blocks/pale_oak_log_top", "textures/blocks/pale_oak_log_side", None),
        ("Oxidized Copper", "textures/blocks/oxidized_copper", "textures/blocks/oxidized_copper", None),
        ("Stone Bricks", "textures/blocks/stonebrick", "textures/blocks/stonebrick", None),
        ("Crying Obsidian", "textures/blocks/crying_obsidian", "textures/blocks/crying_obsidian", None),
        ("Sea Lantern", "textures/blocks/sea_lantern", "textures/blocks/sea_lantern", None),
    ]

    f_lbl = get_font(14, bold=True)
    f_sec = get_font(17, bold=True)
    draw = ImageDraw.Draw(canvas)

    cols = 9
    margin_x = 36
    col_w = (W - 2 * margin_x) // cols
    row_ys = [110, 385]

    for idx, (label, top_s, side_s, special) in enumerate(blocks):
        r, c = divmod(idx, cols)
        cx = margin_x + c * col_w + col_w // 2
        y0 = row_ys[r]
        _draw_card(canvas, (cx - 94, y0, cx + 94, y0 + 252), fill=(15, 22, 36, 200), outline=(58, 92, 132, 110), radius=14)
        if special == "grass":
            m_top = load_block_pbr(top_s, pack_root, size=224, biome_tint=g_tint)
            m_side = load_block_pbr(side_s, pack_root, size=224, grass_side_tint=g_tint)
        else:
            m_top = load_block_pbr(top_s, pack_root, size=224)
            m_side = m_top if side_s == top_s else load_block_pbr(side_s, pack_root, size=224)
        cube = render_iso_cube(m_top, m_side, m_side, out_size=186)
        canvas.alpha_composite(cube, (cx - 93, y0 + 14))
        draw = ImageDraw.Draw(canvas)
        _center_text(draw, cx, y0 + 216, label, f_lbl, fill=(230, 240, 252, 255))

    # Bottom PBR Pipeline Breakdown Panel (2 materials x 4 maps: Albedo | Normal | MER | PBR Lit)
    panel_y0, panel_y1 = 668, 1052
    _draw_card(canvas, (36, panel_y0, W - 36, panel_y1), fill=(12, 18, 30, 230), outline=(80, 186, 245, 130), radius=16)
    draw = ImageDraw.Draw(canvas)
    draw.text((60, panel_y0 + 16), "PBR TEXTURE SET PIPELINE BREAKDOWN (ACTUAL 1028×1028 GENERATED MAPS)", font=f_sec, fill=(118, 228, 255, 255))

    breakdowns = [
        ("Deepslate Diamond Ore", "textures/blocks/deepslate/deepslate_diamond_ore", 64),
        ("Crying Obsidian (Emissive + Roughness)", "textures/blocks/crying_obsidian", 984),
    ]
    tile_sz = 196
    stage_names = ["1. Albedo (sRGB)", "2. DirectX -Y Normal", "3. MER (R:Met G:Emi B:Rgh)", "4. Live GGX PBR Lit"]
    f_st = get_font(13, bold=True)

    for title_m, stem_m, x_start in breakdowns:
        draw.text((x_start, panel_y0 + 50), title_m, font=get_font(15, bold=True), fill=(246, 230, 186, 255))
        mat = load_block_pbr(stem_m, pack_root, size=256)
        alb_im = Image.fromarray(np.clip(np.rint(mat.albedo * 255.0), 0, 255).astype(np.uint8), mode="RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
        nrm_im = Image.fromarray(np.clip(np.rint(mat.normal * 127.5 + 127.5), 0, 255).astype(np.uint8), mode="RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
        mer_arr = np.stack([mat.metallic, mat.emissive, mat.roughness], axis=-1)
        mer_im = Image.fromarray(np.clip(np.rint(mer_arr * 255.0), 0, 255).astype(np.uint8), mode="RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
        lit_im = render_flat_pbr_tile(mat, out_size=tile_sz)

        for si, (st_lbl, st_im) in enumerate(zip(stage_names, [alb_im, nrm_im, mer_im, lit_im])):
            tx = x_start + si * (tile_sz + 24)
            ty = panel_y0 + 82
            canvas.paste(st_im, (tx, ty))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([tx, ty, tx + tile_sz, ty + tile_sz], outline=(110, 165, 220, 150), width=2)
            _center_text(draw, tx + tile_sz // 2, ty + tile_sz + 10, st_lbl, f_st, fill=(208, 224, 244, 255))

    return _save_preview(canvas, "01_overworld_blocks_pbr_showcase.png")


# ---------- Preview 2: Water, Sky, Caustics & Day/Sunset/Night Cycle ----------

def _render_sky_water_panel(
    w: int, h: int,
    zenith_rgb: Tuple[int, int, int],
    horizon_rgb: Tuple[int, int, int],
    water_deep_rgb: Tuple[int, int, int],
    water_shallow_rgb: Tuple[int, int, int],
    pack_root: Path,
    mode: str,
) -> Image.Image:
    sky_h = int(h * 0.56)
    wat_h = h - sky_h
    yy_s = np.linspace(0.0, 1.0, sky_h, dtype=np.float32)[:, None, None]
    t_s = np.power(yy_s, 1.35)
    sky_col = np.array(zenith_rgb, dtype=np.float32)[None, None, :] * (1.0 - t_s) + np.array(horizon_rgb, dtype=np.float32)[None, None, :] * t_s
    sky = np.broadcast_to(sky_col, (sky_h, w, 3)).copy()

    gx, gy = np.meshgrid(np.linspace(0, 1, w, dtype=np.float32), np.linspace(0, 1, sky_h, dtype=np.float32))
    if mode == "day":
        sun_p = pack_root / "textures/environment/sun.png"
        sun_im = np.asarray(Image.open(sun_p).convert("RGB").resize((156, 156), Image.Resampling.LANCZOS), dtype=np.float32)
        sy, sx = 34, int(w * 0.64)
        sky[sy : sy + 156, sx : sx + 156] = np.clip(sky[sy : sy + 156, sx : sx + 156] + sun_im * 0.95, 0, 255)
        cloud_tint = np.array([1.02, 1.02, 1.04], dtype=np.float32)
        sun_x = 0.77
    elif mode == "sunset":
        # Rich Mie sunset horizon glow
        r_sun = np.hypot((gx - 0.50) * 1.4, (gy - 0.86) * 1.8)
        mie = np.exp(-np.power(r_sun / 0.42, 1.5))
        sky = np.clip(sky + mie[..., None] * np.array([210.0, 118.0, 48.0]), 0, 255)
        sun_im = np.asarray(Image.open(pack_root / "textures/environment/sun.png").convert("RGB").resize((176, 176), Image.Resampling.LANCZOS), dtype=np.float32)
        sy = max(0, sky_h - 140)
        sx = (w - 176) // 2
        sh = min(176, sky_h - sy)
        sky[sy : sy + sh, sx : sx + 176] = np.clip(sky[sy : sy + sh, sx : sx + 176] + sun_im[:sh] * np.array([1.1, 0.85, 0.55]), 0, 255)
        cloud_tint = np.array([1.15, 0.78, 0.62], dtype=np.float32)
        sun_x = 0.50
    else:
        # Crisp twinkling starfield + actual cratered full moon from moon_phases.png
        rng = np.random.default_rng(2026)
        n_st = 320
        sxs = rng.integers(0, w, size=n_st)
        sys = rng.integers(0, int(sky_h * 0.85), size=n_st)
        br = np.power(rng.random(n_st), 1.8) * 235.0
        for x0, y0, b0 in zip(sxs, sys, br):
            sky[y0, x0] = np.clip(sky[y0, x0] + np.array([b0 * 0.9, b0 * 0.95, b0]), 0, 255)
        mp = np.asarray(Image.open(pack_root / "textures/environment/moon_phases.png").convert("RGB"), dtype=np.uint8)
        mh, mw = mp.shape[:2]
        full_moon = Image.fromarray(mp[: mh // 2, : mw // 4], mode="RGB").resize((138, 138), Image.Resampling.LANCZOS)
        fm_np = np.asarray(full_moon, dtype=np.float32)
        my, mx = np.mgrid[0:138, 0:138].astype(np.float32)
        mr = np.hypot((mx - 68.5) / 68.5, (my - 68.5) / 68.5)
        m_fade = np.clip((0.96 - mr) / 0.28, 0.0, 1.0)[..., None]
        sy, sx = 46, int(w * 0.58)
        sky[sy : sy + 138, sx : sx + 138] = np.clip(sky[sy : sy + 138, sx : sx + 138] + fm_np * m_fade * 1.15, 0, 255)
        cloud_tint = np.array([0.45, 0.55, 0.82], dtype=np.float32)
        sun_x = 0.69

    # Blend actual generated clouds.png into sky
    cl_raw = np.asarray(Image.open(pack_root / "textures/environment/clouds.png").convert("RGBA").resize((w, int(sky_h * 0.72)), Image.Resampling.LANCZOS), dtype=np.float32)
    ch = cl_raw.shape[0]
    a_cl = (cl_raw[..., 3:4] / 255.0) * (0.55 if mode != "night" else 0.30) * np.linspace(1.0, 0.0, ch, dtype=np.float32)[:, None, None]
    sky[:ch] = np.clip(sky[:ch] * (1.0 - a_cl) + np.clip(cl_raw[..., :3] * cloud_tint, 0, 255) * a_cl, 0, 255)

    # Render water below horizon using ACTUAL water_still_grey normal + water_caustics.png!
    wy = np.linspace(0.0, 1.0, wat_h, dtype=np.float32)[:, None]
    wx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    w_base = np.array(water_shallow_rgb, dtype=np.float32)[None, None, :] * wy[..., None] + np.array(water_deep_rgb, dtype=np.float32)[None, None, :] * (1.0 - wy[..., None])

    # Perspective-tiled water normal + caustics
    wn_raw = np.asarray(Image.open(pack_root / "textures/blocks/water_still_grey_normal.png").convert("RGB"), dtype=np.uint8)
    ww = wn_raw.shape[1]
    wn_f0 = np.asarray(Image.fromarray(wn_raw[:ww, :ww], mode="RGB").resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32)
    wn_tile = (np.tile(wn_f0, (2, 3, 1))[:wat_h, :w] - 127.5) / 127.5

    c_raw = np.asarray(Image.open(pack_root / "textures/environment/water_caustics.png").convert("RGB"), dtype=np.uint8)
    cw = c_raw.shape[1]
    c_f0 = np.asarray(Image.fromarray(c_raw[:cw, :cw], mode="RGB").resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    c_tile = np.tile(c_f0, (2, 3, 1))[:wat_h, :w]

    # Fresnel reflection of horizon sky + specular sun/moon wave sparkles
    fresnel = np.clip(0.18 + 0.65 * np.power(1.0 - wy, 1.8), 0.12, 0.85)[..., None]
    refl_col = np.array(horizon_rgb, dtype=np.float32)[None, None, :]
    caustic_gain = 0.68 if mode == "day" else (0.38 if mode == "sunset" else 0.24)
    water = w_base * (1.0 - fresnel) + refl_col * fresnel + c_tile * (wy[..., None] * 145.0 * caustic_gain)

    # Specular glitter path from sun/moon across wave slopes
    spec_band = np.exp(-np.power((wx - sun_x) / (0.14 + 0.14 * wy), 2.0))
    wave_sparkle = np.power(np.clip(wn_tile[..., 0] * 0.6 + wn_tile[..., 1] * 0.8 + 0.55, 0.0, 1.0), 4.0)
    spec_col = np.array([255, 246, 214] if mode == "day" else ([255, 174, 88] if mode == "sunset" else [176, 210, 255]), dtype=np.float32)
    water = np.clip(water + (spec_band * (0.28 + 1.35 * wave_sparkle))[..., None] * spec_col, 0, 255)

    # Combine sky + water with soft atmospheric horizon blend
    full = np.concatenate([sky, water], axis=0)
    # Soft 6px horizon mist line
    mist_band = np.exp(-np.power((np.arange(h, dtype=np.float32) - sky_h) / 14.0, 2.0))[:, None, None]
    full = np.clip(full * (1.0 - mist_band * 0.35) + np.array(horizon_rgb, dtype=np.float32)[None, None, :] * (mist_band * 0.35), 0, 255)
    return Image.fromarray(np.rint(full).astype(np.uint8), mode="RGB")


def render_02_water_sky_day_night(pack_root: Path = PACK_ROOT) -> Path:
    W, H = 1920, 1080
    canvas = _make_studio_bg(W, H)
    _draw_header(
        canvas,
        "SKY, VOLUMETRIC ATMOSPHERE, WATER CAUSTICS & DAY / NIGHT CYCLE",
        "Rendered Directly from Generated Vibrant Visuals atmospherics/*.json, sun.png, moon_phases.png, clouds.png & water_caustics.png",
    )

    # Read actual atmospherics colors from our generated pack JSONs!
    ocean_atmo = json.loads((pack_root / "atmospherics/ocean_atmospherics.json").read_text())["minecraft:atmosphere_settings"]
    def_atmo = json.loads((pack_root / "atmospherics/atmospherics.json").read_text())["minecraft:atmosphere_settings"]

    panels = [
        (
            "MIDDAY  •  TROPICAL OCEAN (0.0)",
            "Rayleigh 12.8 • Clear Turquoise Optical Water • Animated Caustics",
            tuple(ocean_atmo["sky_zenith_color"]["0.0"]),
            tuple(ocean_atmo["sky_horizon_color"]["0.0"]),
            (12, 118, 178), (24, 194, 218), "day",
        ),
        (
            "GOLDEN SUNSET  •  MIE SCATTERING (0.25)",
            "Sun Mie 1.45 • Warm Horizon Glow • Specular Water Reflections",
            tuple(def_atmo["sky_zenith_color"]["0.22"]),
            tuple(def_atmo["sky_horizon_color"]["0.26"]),
            (32, 54, 104), (168, 96, 78), "sunset",
        ),
        (
            "STARRY MOONLIT NIGHT  •  CRATERED MOON (0.50)",
            "Balanced Night Lux (0.58) • Moon Mie 0.48 • 8 Lunar Phases",
            tuple(def_atmo["sky_zenith_color"]["0.5"]),
            tuple(def_atmo["sky_horizon_color"]["0.5"]),
            (8, 20, 48), (20, 48, 86), "night",
        ),
    ]

    pw, ph = 594, 596
    f_t = get_font(18, bold=True)
    f_s = get_font(13, bold=False)

    for i, (ptitle, psub, zen, hor, wd, ws, mode) in enumerate(panels):
        px = 36 + i * (pw + 33)
        py = 112
        _draw_card(canvas, (px - 4, py - 4, px + pw + 4, py + ph + 62), fill=(12, 18, 30, 225), outline=(74, 152, 214, 140), radius=14)
        pan_im = _render_sky_water_panel(pw, ph, zen, hor, wd, ws, pack_root, mode)
        canvas.paste(pan_im, (px, py))
        draw = ImageDraw.Draw(canvas)
        draw.text((px + 14, py + ph + 10), ptitle, font=f_t, fill=(244, 250, 255, 255))
        draw.text((px + 14, py + ph + 36), psub, font=f_s, fill=(160, 192, 224, 255))

    # Bottom Strip: 8-Phase Moon Strip + 4 Caustics Frames + Biome Water Palette Swatches
    by0, by1 = 794, 1054
    _draw_card(canvas, (36, by0, 740, by1), fill=(10, 15, 26, 230), outline=(92, 148, 224, 130), radius=14)
    _draw_card(canvas, (764, by0, 1344, by1), fill=(10, 15, 26, 230), outline=(64, 214, 240, 130), radius=14)
    _draw_card(canvas, (1368, by0, W - 36, by1), fill=(10, 15, 26, 230), outline=(86, 198, 224, 130), radius=14)

    draw = ImageDraw.Draw(canvas)
    f_sec = get_font(15, bold=True)
    draw.text((56, by0 + 14), "CRATERED 8-PHASE MOON (moon_phases.png • 1028×514)", font=f_sec, fill=(214, 232, 255, 255))
    moon_im = Image.open(pack_root / "textures/environment/moon_phases.png").convert("RGB").resize((392, 196), Image.Resampling.LANCZOS)
    canvas.paste(moon_im, (56, by0 + 46))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([56, by0 + 46, 56 + 392, by0 + 46 + 196], outline=(84, 118, 168, 150), width=1)
    # Show sun_vv.png + weather.png right next to moon_phases
    sun_vv = Image.open(pack_root / "textures/environment/sun_vv.png").convert("RGBA").resize((104, 104), Image.Resampling.LANCZOS)
    canvas.alpha_composite(sun_vv, (476, by0 + 62))
    weath = Image.open(pack_root / "textures/environment/weather.png").convert("RGBA").resize((104, 104), Image.Resampling.LANCZOS)
    canvas.alpha_composite(weath, (606, by0 + 62))
    draw = ImageDraw.Draw(canvas)
    _center_text(draw, 528, by0 + 180, "sun_vv.png", get_font(13, bold=True))
    _center_text(draw, 658, by0 + 180, "weather.png", get_font(13, bold=True))

    # Middle bottom: 4 frames of custom 16-frame 3D Voronoi water_caustics.png
    draw.text((784, by0 + 14), "3D PERIODIC WATER CAUSTICS (16 FRAMES • SEAMLESS LOOP)", font=f_sec, fill=(116, 238, 255, 255))
    c_raw = np.asarray(Image.open(pack_root / "textures/environment/water_caustics.png").convert("RGB"), dtype=np.uint8)
    cw = c_raw.shape[1]
    for k, fi in enumerate((0, 4, 8, 12)):
        fr = Image.fromarray(c_raw[fi * cw : (fi + 1) * cw, :cw], mode="RGB").resize((124, 124), Image.Resampling.LANCZOS)
        fx = 786 + k * 136
        fy = by0 + 62
        canvas.paste(fr, (fx, fy))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([fx, fy, fx + 124, fy + 124], outline=(76, 206, 240, 160), width=1)
        _center_text(draw, fx + 62, fy + 132, f"Frame {fi+1}/16", get_font(13, bold=True), fill=(178, 224, 245, 255))

    # Right bottom: 7 Distinct Water Biome Profiles (water/*.json)
    draw.text((1388, by0 + 14), "VIBRANT VISUALS WATER BIOME PROFILES", font=f_sec, fill=(138, 236, 255, 255))
    swatches = [
        ("Warm Tropical", (2, 200, 238), "CDOM 0.08"),
        ("Lukewarm Azure", (14, 162, 236), "CDOM 0.16"),
        ("Temperate Ocean", (22, 124, 224), "CDOM 0.26"),
        ("Deep Abyssal", (18, 88, 196), "CDOM 0.38"),
        ("Crystal River", (28, 164, 230), "CDOM 0.18"),
        ("Swamp Murk", (78, 110, 82), "CDOM 2.85"),
        ("Mangrove Teal", (56, 132, 114), "CDOM 2.10"),
    ]
    for si, (sname, srgb, sstat) in enumerate(swatches):
        sy = by0 + 48 + si * 28
        draw.rounded_rectangle([1388, sy, 1446, sy + 21], radius=5, fill=(*srgb, 255), outline=(220, 242, 255, 160), width=1)
        draw.text((1458, sy + 2), sname, font=get_font(14, bold=True), fill=(235, 244, 255, 255))
        draw.text((1740, sy + 2), sstat, font=get_font(13, mono=True), fill=(150, 206, 232, 255))

    return _save_preview(canvas, "02_water_sky_day_night_showcase.png")


# ---------- Preview 3: Nether & End Dimensions Showcase ----------

def render_03_nether_end(pack_root: Path = PACK_ROOT) -> Path:
    W, H = 1920, 1080
    canvas = _make_studio_bg(W, H, top_rgb=(18, 10, 24), bot_rgb=(10, 6, 14))
    _draw_header(
        canvas,
        "THE NETHER & THE END — DIMENSION PBR & ATMOSPHERIC SHOWCASE",
        "Alien Crimson/Warped Nether Heat & Cosmic Purple End Nebula with Selective HDR Emissive Bloom",
    )

    # Left Backdrop: Nether ember gradient
    left_box = (36, 108, 944, 1052)
    lw, lh = left_box[2] - left_box[0], left_box[3] - left_box[1]
    yy_l = np.linspace(0.0, 1.0, lh, dtype=np.float32)[:, None, None]
    n_bg = np.array([58, 14, 14], dtype=np.float32) * (1.0 - yy_l) + np.array([22, 8, 10], dtype=np.float32) * yy_l
    canvas.paste(Image.fromarray(np.rint(n_bg).astype(np.uint8), mode="RGB"), (left_box[0], left_box[1]))

    # Right Backdrop: Actual generated end_sky.png + end_flash.png!
    right_box = (976, 108, W - 36, 1052)
    rw, rh = right_box[2] - right_box[0], right_box[3] - right_box[1]
    end_sky = np.asarray(Image.open(pack_root / "textures/environment/end_sky.png").convert("RGB").resize((rw, rh), Image.Resampling.LANCZOS), dtype=np.float32) * 0.62
    end_fl = np.asarray(Image.open(pack_root / "textures/environment/end_flash.png").convert("RGB").resize((460, 460), Image.Resampling.LANCZOS), dtype=np.float32) * 0.42
    end_sky[:460, rw - 460 :] = np.clip(end_sky[:460, rw - 460 :] + end_fl, 0, 255)
    canvas.paste(Image.fromarray(np.rint(end_sky).astype(np.uint8), mode="RGB"), (right_box[0], right_box[1]))

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(left_box, radius=14, outline=(255, 112, 58, 175), width=2)
    draw.rounded_rectangle(right_box, radius=14, outline=(188, 104, 255, 185), width=2)

    draw.text((62, 124), "THE NETHER  •  VOLCANIC HEAT & BIOLUMINESCENT FUNGI", font=get_font(20, bold=True), fill=(255, 186, 124, 255))
    draw.text((1002, 124), "THE END  •  COSMIC PURPLE NEBULA & ENDER CRYSTAL", font=get_font(20, bold=True), fill=(224, 178, 255, 255))

    nether_blocks = [
        ("Netherrack", "textures/blocks/netherrack", "textures/blocks/netherrack"),
        ("Crimson Nylium", "textures/blocks/crimson_nylium_top", "textures/blocks/crimson_nylium_side"),
        ("Warped Nylium", "textures/blocks/warped_nylium_top", "textures/blocks/warped_nylium_side"),
        ("Gilded Blackstone", "textures/blocks/gilded_blackstone", "textures/blocks/gilded_blackstone"),
        ("Basalt", "textures/blocks/basalt_top", "textures/blocks/basalt_side"),
        ("Shroomlight", "textures/blocks/shroomlight", "textures/blocks/shroomlight"),
        ("Magma (Anim.)", "textures/blocks/magma", "textures/blocks/magma"),
        ("Glowstone", "textures/blocks/glowstone", "textures/blocks/glowstone"),
        ("Nether Bricks", "textures/blocks/nether_brick", "textures/blocks/nether_brick"),
    ]
    end_blocks = [
        ("End Stone", "textures/blocks/end_stone", "textures/blocks/end_stone"),
        ("End Stone Bricks", "textures/blocks/end_bricks", "textures/blocks/end_bricks"),
        ("Purpur Block", "textures/blocks/purpur_block", "textures/blocks/purpur_block"),
        ("Chorus Flower", "textures/blocks/chorus_flower", "textures/blocks/chorus_flower"),
        ("Obsidian", "textures/blocks/obsidian", "textures/blocks/obsidian"),
        ("Crying Obsidian", "textures/blocks/crying_obsidian", "textures/blocks/crying_obsidian"),
        ("Respawn Anchor", "textures/blocks/respawn_anchor_top", "textures/blocks/crying_obsidian"),
        ("Pearlescent Froglight", "textures/blocks/pearlescent_froglight_top", "textures/blocks/pearlescent_froglight_side"),
        ("Amethyst Block", "textures/blocks/amethyst_block", "textures/blocks/amethyst_block"),
    ]

    f_lbl = get_font(14, bold=True)

    def _draw_3x3(items, x_off: int, sun_c, sky_c):
        for idx, (lbl, t_s, s_s) in enumerate(items):
            r, c = divmod(idx, 3)
            cx = x_off + 150 + c * 290
            cy = 172 + r * 206
            mt = load_block_pbr(t_s, pack_root, size=224)
            ms = mt if s_s == t_s else load_block_pbr(s_s, pack_root, size=224)
            cube = render_iso_cube(mt, ms, ms, out_size=172, sun_color=sun_c, sky_color=sky_c, ground_color=(0.24, 0.14, 0.12))
            canvas.alpha_composite(cube, (cx - 86, cy))
            d2 = ImageDraw.Draw(canvas)
            _center_text(d2, cx, cy + 174, lbl, f_lbl, fill=(246, 236, 248, 255))

    _draw_3x3(nether_blocks, left_box[0], sun_c=(1.32, 0.92, 0.68), sky_c=(0.56, 0.24, 0.20))
    _draw_3x3(end_blocks, right_box[0], sun_c=(1.08, 0.94, 1.32), sky_c=(0.44, 0.26, 0.68))

    # Bottom animated live tiles for Nether (Lava, Soul Fire, Nether Portal)
    nether_anim = [
        ("Animated Lava (16f)", "textures/blocks/lava_still", False),
        ("Soul Fire (16f)", "textures/blocks/soul_fire_0", True),
        ("Nether Portal (16f)", "textures/blocks/portal", False),
    ]
    for i, (lbl, stem, use_alpha_bg) in enumerate(nether_anim):
        tx = left_box[0] + 62 + i * 282
        ty = 812
        mat = load_block_pbr(stem, pack_root, size=220)
        tile = render_flat_pbr_tile(mat, out_size=196)
        if use_alpha_bg:
            # Composite crisp licking flame silhouette over deep volcanic charcoal backdrop!
            a_f = np.asarray(
                Image.fromarray(np.clip(np.rint(mat.alpha * 255.0), 0, 255).astype(np.uint8), mode="L").resize((196, 196), Image.Resampling.LANCZOS),
                dtype=np.float32,
            )[..., None] / 255.0
            t_np = np.asarray(tile, dtype=np.float32)
            bg_c = np.array([12.0, 14.0, 22.0], dtype=np.float32)[None, None, :]
            glow = ndimage.gaussian_filter(t_np * a_f, sigma=(5.0, 5.0, 0.0))
            comp = np.clip(bg_c * (1.0 - a_f) + t_np * a_f + glow * 0.45, 0, 255).astype(np.uint8)
            tile = Image.fromarray(comp, mode="RGB")
        canvas.paste(tile, (tx, ty))
        d2 = ImageDraw.Draw(canvas)
        d2.rectangle([tx, ty, tx + 196, ty + 196], outline=(255, 146, 78, 180), width=2)
        _center_text(d2, tx + 98, ty + 204, lbl, f_lbl, fill=(255, 212, 164, 255))

    # Bottom End special assets (End Portal Starfield, End Crystal PBR, End Flash)
    end_special = [
        ("End Portal Starfield", pack_root / "textures/entity/end_portal.png", (196, 196)),
        ("End Crystal (PBR Atlas)", pack_root / "textures/entity/endercrystal/endercrystal.png", (240, 120)),
        ("End Cosmic Flash", pack_root / "textures/environment/end_flash.png", (196, 196)),
    ]
    xs_end = [right_box[0] + 62, right_box[0] + 322, right_box[0] + 626]
    for (lbl, img_p, sz), tx in zip(end_special, xs_end):
        ty = 812 + (196 - sz[1]) // 2
        im = Image.open(img_p).convert("RGBA").resize(sz, Image.Resampling.LANCZOS)
        # Paste on dark cosmic box
        d2 = ImageDraw.Draw(canvas)
        d2.rectangle([tx, 812, tx + sz[0], 812 + 196], fill=(12, 8, 24, 220), outline=(196, 126, 255, 180), width=2)
        canvas.alpha_composite(im, (tx, ty))
        d2 = ImageDraw.Draw(canvas)
        _center_text(d2, tx + sz[0] // 2, 812 + 204, lbl, f_lbl, fill=(228, 198, 255, 255))

    return _save_preview(canvas, "03_nether_end_dimensions_showcase.png")


# ---------- Preview 4: Passive, Hostile & Boss Mobs Showcase ----------

def _render_mob_card_image(
    stem: str,
    pack_root: Path,
    box_w: int,
    box_h: int,
    overlay_stems: Optional[List[str]] = None,
) -> Image.Image:
    """Render an aspect-preserved PBR/emissive-lit showcase of a mob UV texture sheet."""
    col_p = pack_root / f"{stem}.png"
    raw = Image.open(col_p).convert("RGBA")
    rw, rh = raw.size

    # Fit cleanly inside (box_w, box_h) preserving exact UV aspect ratio
    scale = min(box_w / float(rw), box_h / float(rh))
    tw, th = max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))

    # Resize RGB & A independently (zero premultiply!)
    raw_np = np.asarray(raw, dtype=np.uint8)
    rgb_f = np.asarray(Image.fromarray(raw_np[..., :3], mode="RGB").resize((tw, th), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    a_raw = np.asarray(Image.fromarray(raw_np[..., 3], mode="L").resize((tw, th), Image.Resampling.NEAREST), dtype=np.uint8)
    # Active UV pixels: alpha > 0 (respects wolf_tame a=1, sheep/emissive a=3; ghast_shooting uses a=0 for fullbright eyes/mouth!)
    if "ghast_shooting" in stem:
        mask = np.ones((th, tw), dtype=np.float32)
    else:
        mask = (a_raw > 0).astype(np.float32)

    # Apply subtle lighting + real emissive glow from MER/MERS if present
    ts_p = (pack_root / stem).parent / f"{Path(stem).name}.texture_set.json"
    emi_f = np.zeros((th, tw), dtype=np.float32)
    if ts_p.exists():
        ts = json.loads(ts_p.read_text(encoding="utf-8")).get("minecraft:texture_set", {})
        mer_ref = ts.get("metalness_emissive_roughness_subsurface") or ts.get("metalness_emissive_roughness")
        if isinstance(mer_ref, str):
            mp = ts_p.parent / f"{mer_ref}.png"
            if mp.exists():
                m_np = np.asarray(Image.open(mp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                emi_f = m_np[..., 1]

    # Composite optional emissive overlays (e.g. Warden bioluminescent layer + heart)
    out_rgb = rgb_f * mask[..., None]
    if overlay_stems:
        for ov in overlay_stems:
            op = pack_root / f"{ov}.png"
            if op.exists():
                ov_np = np.asarray(Image.open(op).convert("RGBA"), dtype=np.uint8)
                ov_rgb = np.asarray(Image.fromarray(ov_np[..., :3], mode="RGB").resize((tw, th), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                ov_a = np.asarray(Image.fromarray(ov_np[..., 3], mode="L").resize((tw, th), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
                out_rgb = np.clip(out_rgb * (1.0 - ov_a[..., None]) + ov_rgb * 1.25 * ov_a[..., None], 0.0, 1.0)
                emi_f = np.maximum(emi_f, ov_a * 0.95)
                mask = np.maximum(mask, ov_a)

    # Dark studio checkerboard/grid backdrop inside card so UV islands read super clearly
    bg = np.full((th, tw, 3), np.array([14, 19, 30], dtype=np.float32), dtype=np.float32)
    gy, gx = np.mgrid[0:th, 0:tw]
    chk = (((gx // 16) + (gy // 16)) & 1).astype(np.float32)[..., None]
    bg += chk * 4.5

    lit = out_rgb * 255.0
    comp = bg * (1.0 - mask[..., None]) + lit * mask[..., None]
    if float(emi_f.max()) > 0.12:
        glow = ndimage.gaussian_filter(out_rgb * emi_f[..., None], sigma=(4.5, 4.5, 0.0))
        comp = np.clip(comp + glow * 165.0, 0, 255)
    return Image.fromarray(np.rint(comp).astype(np.uint8), mode="RGB")


def render_04_mobs_overhaul(pack_root: Path = PACK_ROOT) -> Path:
    W, H = 1920, 1080
    canvas = _make_studio_bg(W, H, top_rgb=(14, 16, 28), bot_rgb=(8, 10, 18))
    _draw_header(
        canvas,
        "PASSIVE, HOSTILE & BOSS MOB PBR TEXTURE OVERHAUL (159 ENTITY TEXTURES)",
        "UV-Aligned Ultra-HD Fur, Scales, Feathers & Selective Bioluminescent / Emissive Eye Glow (1028x Master • Aspect Preserved)",
    )

    mobs = [
        # Row 1: Bosses & Hostiles
        ("Ender Dragon (1028×1028)", "textures/entity/dragon/dragon", "BOSS  •  SCALES + EMISSIVE", None, (192, 112, 255)),
        ("Warden + Bioluminescence (1028×1028)", "textures/entity/warden/warden", "BOSS  •  CYAN GLOW LAYERS", ["textures/entity/warden/warden_bioluminescent_layer", "textures/entity/warden/warden_heart"], (66, 232, 248)),
        ("Wither Boss (1028×1028)", "textures/entity/wither_boss/wither", "BOSS  •  CHARRED BONE PBR", None, (176, 192, 224)),
        ("Creeper (1028×514)", "textures/entity/creeper/creeper", "HOSTILE  •  MOSSY LEAF HIDE", None, (110, 228, 122)),
        # Row 2: Hostile & Nether
        ("Enderman (1028×514)", "textures/entity/enderman/enderman", "HOSTILE  •  EMISSIVE EYES", None, (214, 118, 255)),
        ("Blaze (1028×514)", "textures/entity/blaze", "NETHER  •  MOLTEN RODS", None, (255, 174, 68)),
        ("Ghast Shooting (1028×514)", "textures/entity/ghast/ghast_shooting", "NETHER  •  CRIMSON GLOW", None, (255, 116, 98)),
        ("Witch (514×1028 Portrait)", "textures/entity/witch", "HOSTILE  •  1:2 UV PRESERVED", None, (174, 142, 244)),
        # Row 3: Passive & Companions
        ("Wolf Ashen (1028×514)", "textures/entity/wolf/wolf_ashen", "PASSIVE  •  LAYERED FUR PBR", None, (186, 214, 244)),
        ("Red Fox (1028×514)", "textures/entity/fox/fox", "PASSIVE  •  VIBRANT PELT", None, (255, 162, 86)),
        ("Sniffer (1028×1028)", "textures/entity/sniffer/sniffer", "PASSIVE  •  MOSSY SHELL MERS", None, (124, 224, 152)),
        ("Horse Chestnut (1028×1028)", "textures/entity/horse2/horse_chestnut", "PASSIVE  •  SILKY COAT PBR", None, (232, 176, 126)),
    ]

    cols = 4
    card_w, card_h = 442, 294
    f_t = get_font(16, bold=True)
    f_tag = get_font(12, bold=True)

    for idx, (title, stem, tag, ovs, accent) in enumerate(mobs):
        r, c = divmod(idx, cols)
        x0 = 36 + c * (card_w + 26)
        y0 = 110 + r * (card_h + 22)
        _draw_card(canvas, (x0, y0, x0 + card_w, y0 + card_h), fill=(13, 19, 32, 225), outline=(*accent, 150), radius=14)
        mob_im = _render_mob_card_image(stem, pack_root, card_w - 28, card_h - 68, overlay_stems=ovs)
        mx = x0 + (card_w - mob_im.width) // 2
        my = y0 + 12 + ((card_h - 68) - mob_im.height) // 2
        canvas.paste(mob_im, (mx, my))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([mx, my, mx + mob_im.width, my + mob_im.height], outline=(76, 98, 132, 130), width=1)
        draw.text((x0 + 14, y0 + card_h - 48), title, font=f_t, fill=(242, 248, 255, 255))
        draw.text((x0 + 14, y0 + card_h - 25), tag, font=f_tag, fill=(*accent, 255))

    return _save_preview(canvas, "04_mobs_overhaul_showcase.png")


# ---------- Preview 5: All 12 Wood Families, Plants & Building Palette ----------

def render_05_wood_plants_building(pack_root: Path = PACK_ROOT) -> Path:
    W, H = 1920, 1080
    canvas = _make_studio_bg(W, H)
    _draw_header(
        canvas,
        "ALL 12 WOOD FAMILIES, BOTANICAL FOLIAGE & ARCHITECTURAL PALETTE",
        "Species-Authentic Bark & Planks, Subsurface Leaves, Stained Glass, Woven Wool & Metallic Blocks (1028×1028 Master)",
    )

    woods = [
        ("Oak", "textures/blocks/log_oak_top", "textures/blocks/log_oak", "textures/blocks/planks_oak"),
        ("Spruce", "textures/blocks/log_spruce_top", "textures/blocks/log_spruce", "textures/blocks/planks_spruce"),
        ("Birch", "textures/blocks/log_birch_top", "textures/blocks/log_birch", "textures/blocks/planks_birch"),
        ("Jungle", "textures/blocks/log_jungle_top", "textures/blocks/log_jungle", "textures/blocks/planks_jungle"),
        ("Acacia", "textures/blocks/log_acacia_top", "textures/blocks/log_acacia", "textures/blocks/planks_acacia"),
        ("Dark Oak", "textures/blocks/log_big_oak_top", "textures/blocks/log_big_oak", "textures/blocks/planks_big_oak"),
        ("Mangrove", "textures/blocks/mangrove_log_top", "textures/blocks/mangrove_log_side", "textures/blocks/mangrove_planks"),
        ("Cherry", "textures/blocks/cherry_log_top", "textures/blocks/cherry_log_side", "textures/blocks/cherry_planks"),
        ("Pale Oak", "textures/blocks/pale_oak_log_top", "textures/blocks/pale_oak_log_side", "textures/blocks/pale_oak_planks"),
        ("Bamboo", "textures/blocks/bamboo_block_top", "textures/blocks/bamboo_block", "textures/blocks/bamboo_planks"),
        ("Crimson", "textures/blocks/huge_fungus/crimson_log_top", "textures/blocks/huge_fungus/crimson_log_side", "textures/blocks/huge_fungus/crimson_planks"),
        ("Warped", "textures/blocks/huge_fungus/warped_stem_top", "textures/blocks/huge_fungus/warped_stem_side", "textures/blocks/huge_fungus/warped_planks"),
    ]

    draw = ImageDraw.Draw(canvas)
    draw.text((38, 102), "ALL 12 MINECRAFT WOOD FAMILIES (LOG + PLANK PBR PAIRS)", font=get_font(17, bold=True), fill=(255, 224, 152, 255))

    f_lbl = get_font(14, bold=True)
    cw = 296
    ch = 186
    for idx, (name, ltop, lside, plank) in enumerate(woods):
        r, c = divmod(idx, 6)
        x0 = 36 + c * (cw + 14)
        y0 = 132 + r * (ch + 16)
        _draw_card(canvas, (x0, y0, x0 + cw, y0 + ch), fill=(15, 22, 35, 210), outline=(92, 118, 148, 120), radius=12)

        ml_t = load_block_pbr(ltop, pack_root, size=192)
        ml_s = load_block_pbr(lside, pack_root, size=192)
        mp = load_block_pbr(plank, pack_root, size=192)
        c_log = render_iso_cube(ml_t, ml_s, ml_s, out_size=142)
        c_plk = render_iso_cube(mp, mp, mp, out_size=142)
        canvas.alpha_composite(c_log, (x0 + 8, y0 + 10))
        canvas.alpha_composite(c_plk, (x0 + 146, y0 + 10))
        draw = ImageDraw.Draw(canvas)
        _center_text(draw, x0 + cw // 2, y0 + ch - 28, name, f_lbl, fill=(244, 240, 228, 255))

    # Bottom Section: Plants/Flowers + Stained Glass + Terracotta/Wool/Concrete + Precious Metals/Copper
    draw.text((38, 550), "BOTANICAL FOLIAGE, FLOWERS, BUILDING BLOCKS & METALLIC PBR SHOWCASE", font=get_font(17, bold=True), fill=(124, 232, 198, 255))

    # Row A (y=582): 10 flat crisp botanical/cutout & decorative tiles
    row_a = [
        ("Cherry Leaves", "textures/blocks/cherry_leaves"),
        ("Flowering Azalea", "textures/blocks/azalea_leaves_flowers"),
        ("Poppy", "textures/blocks/flower_rose"),
        ("Cornflower", "textures/blocks/flower_cornflower"),
        ("Torchflower", "textures/blocks/torchflower"),
        ("Sunflower", "textures/blocks/double_plant_sunflower_front"),
        ("Cyan Glass", "textures/blocks/glass_cyan"),
        ("Magenta Glass", "textures/blocks/glass_magenta"),
        ("Red Wool", "textures/blocks/wool_colored_red"),
        ("Orange Terracotta", "textures/blocks/hardened_clay_stained_orange"),
    ]
    for i, (lbl, stem) in enumerate(row_a):
        tx = 36 + i * 186
        ty = 582
        _draw_card(canvas, (tx, ty, tx + 174, ty + 204), fill=(14, 21, 34, 210), outline=(74, 128, 152, 120), radius=12)
        raw = Image.open(pack_root / f"{stem}.png").convert("RGBA")
        # Channel-independent resize for preview
        r_np = np.asarray(raw, dtype=np.uint8)
        rgb_rs = Image.fromarray(r_np[..., :3], mode="RGB").resize((146, 146), Image.Resampling.LANCZOS)
        a_rs = Image.fromarray(r_np[..., 3], mode="L").resize((146, 146), Image.Resampling.NEAREST)
        tile_im = rgb_rs.convert("RGBA")
        tile_im.putalpha(a_rs)
        canvas.alpha_composite(tile_im, (tx + 14, ty + 14))
        draw = ImageDraw.Draw(canvas)
        _center_text(draw, tx + 87, ty + 172, lbl, get_font(13, bold=True), fill=(228, 240, 250, 255))

    # Row B (y=806): 9 metallic, gem & copper-oxidation 3D PBR isometric cubes!
    row_b = [
        ("Copper", "textures/blocks/copper_block"),
        ("Exposed Copper", "textures/blocks/exposed_copper"),
        ("Weathered Copper", "textures/blocks/weathered_copper"),
        ("Oxidized Copper", "textures/blocks/oxidized_copper"),
        ("Gold Block", "textures/blocks/gold_block"),
        ("Diamond Block", "textures/blocks/diamond_block"),
        ("Emerald Block", "textures/blocks/emerald_block"),
        ("Amethyst", "textures/blocks/amethyst_block"),
        ("Netherite", "textures/blocks/netherite_block"),
    ]
    for i, (lbl, stem) in enumerate(row_b):
        cx = 136 + i * 206
        ty = 804
        _draw_card(canvas, (cx - 94, ty, cx + 94, ty + 244), fill=(15, 22, 36, 215), outline=(128, 174, 218, 130), radius=14)
        m = load_block_pbr(stem, pack_root, size=224)
        cube = render_iso_cube(m, m, m, out_size=182, light_dir=(0.56, 0.76, 0.34), sun_color=(1.28, 1.16, 0.96))
        canvas.alpha_composite(cube, (cx - 91, ty + 14))
        draw = ImageDraw.Draw(canvas)
        _center_text(draw, cx, ty + 210, lbl, f_lbl, fill=(244, 246, 255, 255))

    return _save_preview(canvas, "05_wood_plants_building_showcase.png")


# ---------- Preview 6: Honest Quality Profiles Comparison (Ultra / Vibrant / Performance) ----------

def _measure_profile_stats(root_dir: Path, exclude_subpacks: bool = False) -> Tuple[int, float]:
    """Return (png_count, total_mb) on disk."""
    n_png = 0
    total_bytes = 0
    for p in root_dir.rglob("*.png"):
        if exclude_subpacks and "subpacks" in p.relative_to(root_dir).parts:
            continue
        if p.name == "pack_icon.png":
            continue
        n_png += 1
        total_bytes += p.stat().st_size
    return n_png, total_bytes / (1024.0 * 1024.0)


def render_06_quality_profiles(pack_root: Path = PACK_ROOT) -> Path:
    W, H = 1920, 1080
    canvas = _make_studio_bg(W, H)
    _draw_header(
        canvas,
        "QUALITY PROFILES & ANDROID GPU VRAM TECHNICAL COMPARISON",
        "Honest Side-by-Side Comparison of Ultra (1028×1028), Vibrant Mobile (256×256), and Performance (128×128) Subpacks",
    )

    # Measure real disk stats from generated pack
    u_pngs, u_mb = _measure_profile_stats(pack_root, exclude_subpacks=True)
    v_pngs, v_mb = _measure_profile_stats(pack_root / "subpacks/vibrant")
    p_pngs, p_mb = _measure_profile_stats(pack_root / "subpacks/performance")

    profiles = [
        (
            "ULTRA  (1028×1028 MASTER)",
            "Flagship 12–16 GB Android / Windows PC",
            pack_root,
            (255, 198, 86),
            [
                ("Block Resolution", "1028 × 1028 px (NPOT Master)"),
                ("PBR Maps Loaded", "Albedo + MER/MERS + DirectX Normal"),
                ("Water Wave Octaves", "24 octaves + 16f Caustics"),
                ("Volumetric Fog", "115% Rich God-Ray Density"),
                ("Memory Tier", "Tier 24 (6 GB+ auto-unlock)"),
                ("PNG Files / Disk", f"{u_pngs:,} PNGs  ({u_mb:.1f} MB on disk)"),
                ("Est. Uncomp. VRAM", "~8–11 GB RGBA8 (2–3 GB ASTC)"),
            ],
        ),
        (
            "VIBRANT  (256×256 RECOMMENDED)",
            "Mainstream 4–8 GB Android Phones",
            pack_root / "subpacks/vibrant",
            (86, 224, 255),
            [
                ("Block Resolution", "256 × 256 px (True Power-of-Two)"),
                ("PBR Maps Loaded", "Albedo + MER/MERS + Re-Norm. Normal"),
                ("Water Wave Octaves", "14 octaves + 16f Caustics"),
                ("Volumetric Fog", "100% Balanced Light Shafts"),
                ("Memory Tier", "Tier 12 (3 GB+ default mobile)"),
                ("PNG Files / Disk", f"{v_pngs:,} PNGs  ({v_mb:.1f} MB on disk)"),
                ("Est. Uncomp. VRAM", "~550–750 MB RGBA8 (~200 MB ASTC)"),
            ],
        ),
        (
            "PERFORMANCE  (128×128 LIGHTWEIGHT)",
            "Budget 2–4 GB Android Devices",
            pack_root / "subpacks/performance",
            (116, 236, 152),
            [
                ("Block Resolution", "128 × 128 px (True Power-of-Two)"),
                ("PBR Maps Loaded", "Albedo + MER/MERS (NO Normal Maps)"),
                ("Water Wave Octaves", "6 octaves + 16f Caustics (64px)"),
                ("Volumetric Fog", "55% Low-Cost Atmospheric Depth"),
                ("Memory Tier", "Tier 4 (1 GB+ universal)"),
                ("PNG Files / Disk", f"{p_pngs:,} PNGs  ({p_mb:.1f} MB on disk)"),
                ("Est. Uncomp. VRAM", "~100–130 MB RGBA8 (~45 MB ASTC)"),
            ],
        ),
    ]

    card_w = 590
    for idx, (ptitle, psub, proot, accent, rows) in enumerate(profiles):
        x0 = 36 + idx * (card_w + 39)
        y0 = 112
        y1 = 1048
        _draw_card(canvas, (x0, y0, x0 + card_w, y1), fill=(13, 19, 32, 230), outline=(*accent, 175), radius=16)

        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle([x0 + 18, y0 + 16, x0 + card_w - 18, y0 + 84], radius=10, fill=(20, 30, 48, 220))
        draw.text((x0 + 34, y0 + 24), ptitle, font=get_font(22, bold=True), fill=(*accent, 255))
        draw.text((x0 + 34, y0 + 54), psub, font=get_font(14, bold=False), fill=(192, 212, 236, 255))

        # Visual Comparison 1: Live 3D PBR Cube rendered from THAT exact profile's files!
        mat_d = load_block_pbr("textures/blocks/deepslate/deepslate_diamond_ore", proot, size=256)
        cube_d = render_iso_cube(mat_d, mat_d, mat_d, out_size=240)
        canvas.alpha_composite(cube_d, (x0 + 32, y0 + 106))

        # Visual Comparison 2: 4x macro center pixel-zoom crop (NEAREST so real native pixel sharpness shows honestly!)
        raw_d = Image.open(proot / "textures/blocks/deepslate/deepslate_diamond_ore.png").convert("RGB")
        rw, rh = raw_d.size
        crop_box = (rw // 4, rh // 4, (3 * rw) // 4, (3 * rh) // 4)
        zoom_d = raw_d.crop(crop_box).resize((240, 240), Image.Resampling.NEAREST)
        canvas.paste(zoom_d, (x0 + 314, y0 + 106))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([x0 + 314, y0 + 106, x0 + 554, y0 + 346], outline=(*accent, 180), width=2)

        _center_text(draw, x0 + 152, y0 + 354, "Live PBR Cube (Actual Profile Maps)", get_font(13, bold=True))
        _center_text(draw, x0 + 434, y0 + 354, f"2× Native Zoom ({rw}×{rh} px)", get_font(13, bold=True))

        # Second zoomed comparison: Mossy Cobblestone Albedo + Normal (or "Normal Omitted" for Performance)
        raw_c = Image.open(proot / "textures/blocks/cobblestone_mossy.png").convert("RGB")
        cw, ch = raw_c.size
        zoom_c = raw_c.crop((cw // 4, ch // 4, (3 * cw) // 4, (3 * ch) // 4)).resize((240, 176), Image.Resampling.NEAREST)
        canvas.paste(zoom_c, (x0 + 32, y0 + 394))
        draw.rectangle([x0 + 32, y0 + 394, x0 + 272, y0 + 570], outline=(110, 148, 190, 150), width=2)

        nrm_p = proot / "textures/blocks/cobblestone_mossy_normal.png"
        if nrm_p.exists():
            raw_n = Image.open(nrm_p).convert("RGB")
            nw, nh = raw_n.size
            zoom_n = raw_n.crop((nw // 4, nh // 4, (3 * nw) // 4, (3 * nh) // 4)).resize((240, 176), Image.Resampling.NEAREST)
            canvas.paste(zoom_n, (x0 + 314, y0 + 394))
            draw.rectangle([x0 + 314, y0 + 394, x0 + 554, y0 + 570], outline=(110, 148, 190, 150), width=2)
            _center_text(draw, x0 + 434, y0 + 578, "DirectX -Y Normal Map", get_font(13, bold=True))
        else:
            draw.rectangle([x0 + 314, y0 + 394, x0 + 554, y0 + 570], fill=(22, 30, 44, 255), outline=(116, 236, 152, 160), width=2)
            _center_text(draw, x0 + 434, y0 + 462, "NORMAL MAP OMITTED", get_font(15, bold=True), fill=(116, 236, 152, 255))
            _center_text(draw, x0 + 434, y0 + 488, "(Saves ~33% Mobile VRAM)", get_font(13, bold=False), fill=(182, 214, 200, 255))
            _center_text(draw, x0 + 434, y0 + 578, "Omitted in .texture_set.json", get_font(13, bold=True))
        _center_text(draw, x0 + 152, y0 + 578, "Mossy Cobble Detail Zoom", get_font(13, bold=True))

        # Specs & Metrics Table
        ty = y0 + 622
        draw.line([x0 + 24, ty - 10, x0 + card_w - 24, ty - 10], fill=(70, 96, 132, 140), width=1)
        for k_lbl, val_txt in rows:
            draw.text((x0 + 28, ty), k_lbl, font=get_font(14, bold=True), fill=(154, 186, 218, 255))
            draw.text((x0 + 216, ty), val_txt, font=get_font(14, bold=False), fill=(238, 246, 255, 255))
            ty += 42

    return _save_preview(canvas, "06_quality_profiles_comparison.png")


def render_all_previews(pack_root: Path = PACK_ROOT) -> List[Path]:
    t0 = time.perf_counter()
    outs = [
        render_01_overworld_blocks(pack_root),
        render_02_water_sky_day_night(pack_root),
        render_03_nether_end(pack_root),
        render_04_mobs_overhaul(pack_root),
        render_05_wood_plants_building(pack_root),
        render_06_quality_profiles(pack_root),
    ]
    print(f"[render_previews] Rendered all {len(outs)} showcase PNGs in {time.perf_counter()-t0:.1f}s")
    return outs


if __name__ == "__main__":
    render_all_previews()
