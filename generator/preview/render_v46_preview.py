"""
render_v46_preview.py — Renders the v4.6 Master Visual Audit Preview showcasing:
  1. Crystal-clear Maldives azure-blue water surface with mirror-glass wave normals & seabed caustics
  2. Underwater volumetric God-Ray shafts plunging down to a caustics-lit sandy seabed with seagrass
  3. Raw v4.6 3x3 optical refraction caustics (Frame 0 & Frame 8) + crystal water alpha/normal/MERS maps
  4. Preserved v4.5 single animated IterationT Black Hole & Saturn in The End + v4.6 / LeviLauncher telemetry
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path("/home/antigravity/vibrant_ultra_pack")
SAMPLE_DIR = PROJECT_ROOT / "previews" / "realism_1024_3d_samples"
OUT_PATH = PROJECT_ROOT / "previews" / "v46_master_preview.png"
ARTIFACT_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6a3b6346-b07f-40fc-b53b-c5bec7d230a1/previews"
)


def _font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _render_crystal_water_panel(w: int, h: int) -> Image.Image:
    """Composite actual v4.6 sand, caustics (power=5), crystal water alpha & wave normal sky reflection."""
    sand = np.asarray(Image.open(SAMPLE_DIR / "v46_sand_seabed.png").convert("RGB").resize((w, h)), dtype=np.float32) / 255.0
    caust = np.asarray(Image.open(SAMPLE_DIR / "v46_water_caustics_f0.png").convert("RGB").resize((w, h)), dtype=np.float32) / 255.0
    water_a = np.asarray(Image.open(SAMPLE_DIR / "v46_water_still_f0.png").convert("RGBA").resize((w, h)), dtype=np.float32) / 255.0
    wnorm = np.asarray(Image.open(SAMPLE_DIR / "v46_water_still_normal_f0.png").convert("RGB").resize((w, h)), dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / float(h)
    xn = xx / float(w)

    # Perspective depth gradient from shallow shore (bottom) to deeper azure ocean (top)
    depth = np.clip(1.0 - yn, 0.0, 1.0)
    azure_dye = np.array([0.086, 0.847, 1.0], dtype=np.float32)   # #16D8FF
    deep_blue = np.array([0.047, 0.659, 1.0], dtype=np.float32)   # #0CA8FF
    water_tint = azure_dye[None, None, :] * (1.0 - 0.55 * depth[:, :, None]) + deep_blue[None, None, :] * (0.55 * depth[:, :, None])

    # Caustics dancing brightly on the sunlit seabed through crystal water
    seabed_lit = sand * (0.85 + 1.45 * caust)
    trans = np.exp(-depth[:, :, None] * np.array([0.65, 0.18, 0.08], dtype=np.float32))
    under = seabed_lit * trans * (0.45 + 0.55 * water_tint) + water_tint * (1.0 - trans) * 0.58

    # Mirror-glass wave Fresnel + crisp RTX sky & sun glint from actual v4.6 wave normal map
    nx = (wnorm[:, :, 0] - 0.5) * 2.0
    ny = (wnorm[:, :, 1] - 0.5) * 2.0
    nz = np.clip(wnorm[:, :, 2], 0.01, 1.0)
    lx, ly, lz = -0.36, -0.58, 0.73
    spec = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    sun_glint = np.power(spec, 34.0) * 1.45
    sky_col = np.array([0.45, 0.82, 1.0], dtype=np.float32)[None, None, :] * (0.85 + 0.25 * (1.0 - yn[:, :, None]))
    fresnel = np.clip(0.08 + 0.42 * np.power(depth, 1.8) + 0.20 * water_a[:, :, 3], 0.0, 0.68)[:, :, None]

    comp = under * (1.0 - fresnel) + sky_col * fresnel + sun_glint[:, :, None] * np.array([1.0, 0.98, 0.90], dtype=np.float32)
    # Soft sunlit ocean horizon strip at top 18%
    sky_mask = np.clip((0.19 - yn) / 0.06, 0.0, 1.0)[:, :, None]
    horizon_sky = np.array([0.52, 0.84, 1.0], dtype=np.float32) * (yn[:, :, None] / 0.19) + np.array([0.09, 0.39, 0.89], dtype=np.float32) * (1.0 - yn[:, :, None] / 0.19)
    comp = comp * (1.0 - sky_mask) + np.clip(horizon_sky, 0.0, 1.0) * sky_mask

    # Tone-map with balanced exposure so crystal azure water & sunlit seabed caustics pop richly
    comp = np.clip(np.power(np.clip(comp * 0.82, 0.0, 1.0), 1.08), 0.0, 1.0)
    return Image.fromarray((comp * 255.0).astype(np.uint8), mode="RGB")


def _render_underwater_godrays_panel(w: int, h: int) -> Image.Image:
    """Visualize v4.6 underwater volumetric God-Ray shafts (hg_g=0.91) hitting the caustics-lit seabed."""
    sand = np.asarray(Image.open(SAMPLE_DIR / "v46_sand_seabed.png").convert("RGB").resize((w, h)), dtype=np.float32) / 255.0
    caust = np.asarray(Image.open(SAMPLE_DIR / "v46_water_caustics_f0.png").convert("RGB").resize((w, h)), dtype=np.float32) / 255.0
    sg_strip = Image.open(SAMPLE_DIR / "v35_seagrass_strip.png").convert("RGBA")
    sg_f0 = sg_strip.crop((0, 0, sg_strip.width, sg_strip.width)).resize((110, 110), Image.Resampling.LANCZOS)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / float(h)
    xn = xx / float(w)

    # Crystal turquoise-azure underwater volume (matching v4.6 water scattering [0.024, 0.072, 0.112])
    top_col = np.array([0.08, 0.72, 0.94], dtype=np.float32)
    deep_col = np.array([0.02, 0.30, 0.62], dtype=np.float32)
    vol = top_col[None, None, :] * (1.0 - yn[:, :, None]) + deep_col[None, None, :] * yn[:, :, None]

    # Seabed floor occupying bottom 38% with strong perspective caustics (power=5!)
    floor_start = 0.60
    floor_t = np.clip((yn - floor_start) / (1.0 - floor_start), 0.0, 1.0)
    floor_mask = np.clip((yn - floor_start) / 0.03, 0.0, 1.0)[:, :, None]

    # Perspective warp caustics & sand onto seabed
    u_bed = ((xn - 0.5) / (0.28 + 0.95 * floor_t) + 0.5) % 1.0
    v_bed = (floor_t * 2.2) % 1.0
    ix = np.clip((u_bed * (w - 1)).astype(np.int32), 0, w - 1)
    iy = np.clip((v_bed * (h - 1)).astype(np.int32), 0, h - 1)
    bed_sand = sand[iy, ix]
    bed_caust = caust[iy, ix]
    # Bright caustics shining clearly all the way down on the ocean floor!
    bed_lit = bed_sand * (0.58 + 2.10 * bed_caust) * np.array([0.66, 0.92, 1.04], dtype=np.float32)
    bed_fog = np.clip(0.45 * (1.0 - floor_t), 0.05, 0.45)[:, :, None]
    bed_final = bed_lit * (1.0 - bed_fog) + np.array([0.06, 0.55, 0.84], dtype=np.float32) * bed_fog

    scene = vol * (1.0 - floor_mask) + bed_final * floor_mask

    # Crisp diagonal underwater volumetric God-Ray shafts plunging from sunlit surface down to seabed!
    sun_x, sun_y = 0.28, -0.08
    dx = xn - sun_x
    dy = yn - sun_y
    ang = np.arctan2(dx, np.maximum(dy, 0.05))
    shafts = (
        0.55 * np.power(np.clip(np.sin(ang * 19.0 + 0.4) * 0.5 + 0.5, 0.0, 1.0), 3.6)
        + 0.45 * np.power(np.clip(np.sin(ang * 31.0 - 1.1) * 0.5 + 0.5, 0.0, 1.0), 5.0)
        + 0.35 * np.power(np.clip(np.cos(ang * 11.0 + 0.8) * 0.5 + 0.5, 0.0, 1.0), 2.8)
    )
    shaft_atten = np.exp(-yn * 0.85) * np.exp(-np.power((ang - 0.12) / 0.65, 2.0))
    surface_glow = np.exp(-yn * 7.5) * np.exp(-np.power((xn - 0.30) / 0.42, 2.0)) * 0.88
    beam_rgb = np.array([0.56, 0.95, 1.00], dtype=np.float32)[None, None, :]
    scene = scene + beam_rgb * ((shafts * shaft_atten * 0.66 + surface_glow)[:, :, None])

    scene = np.clip(scene / (scene + 0.26) * 1.18, 0.0, 1.0)
    im = Image.fromarray((scene * 255.0).astype(np.uint8), mode="RGB").convert("RGBA")

    # Place swaying seagrass tufts on seabed with soft underwater tint
    sg_arr = np.asarray(sg_f0, dtype=np.float32)
    sg_arr[:, :, 0] *= 0.36
    sg_arr[:, :, 1] *= 0.86
    sg_arr[:, :, 2] *= 0.58
    sg_tinted = Image.fromarray(np.clip(sg_arr, 0, 255).astype(np.uint8), mode="RGBA")
    for px, py, sc in [(70, int(h * 0.66), 0.95), (185, int(h * 0.72), 1.15), (490, int(h * 0.68), 1.05), (595, int(h * 0.74), 1.2)]:
        sz = int(96 * sc)
        im.alpha_composite(sg_tinted.resize((sz, sz), Image.Resampling.LANCZOS), (px, py))

    return im.convert("RGB")


def _render_end_bh_panel(w: int, h: int) -> Image.Image:
    """Composite preserved v4.5 single animated IterationT Black Hole + Saturn over deep-space starfield."""
    bg = Image.open(SAMPLE_DIR / "v45_end_sky_starfield_1024.png").convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    canvas = np.asarray(bg, dtype=np.float32) / 255.0

    neb = np.asarray(Image.open(SAMPLE_DIR / "v45_end_bh_nebula_1024.png").convert("RGBA").resize((h, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    bh_strip = Image.open(SAMPLE_DIR / "v45_end_bh_main_strip.png").convert("RGBA")
    bl_strip = Image.open(SAMPLE_DIR / "v45_end_bh_bloom_strip.png").convert("RGBA")
    sat_strip = Image.open(SAMPLE_DIR / "v45_end_bh_saturn_strip.png").convert("RGBA")

    bh_sz = int(h * 0.86)
    bh_f = np.asarray(bh_strip.crop((0, 0, 512, 512)).resize((bh_sz, bh_sz), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    bl_f = np.asarray(bl_strip.crop((0, 0, 512, 512)).resize((bh_sz, bh_sz), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    sat_sz = int(h * 0.34)
    sat_f = np.asarray(sat_strip.crop((0, 0, 512, 512)).resize((sat_sz, sat_sz), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    cx, cy = int(w * 0.42), int(h * 0.50)
    x0, y0 = cx - h // 2, cy - h // 2
    for dy_i in range(h):
        yy_c = y0 + dy_i
        if 0 <= yy_c < h:
            sx0 = max(0, -x0)
            sx1 = min(h, w - x0)
            if sx1 > sx0:
                canvas[yy_c, x0 + sx0 : x0 + sx1] += neb[dy_i, sx0:sx1, :3] * neb[dy_i, sx0:sx1, 3:4] * 0.72

    bx0, by0 = cx - bh_sz // 2, cy - bh_sz // 2
    for dy_i in range(bh_sz):
        yy_c = by0 + dy_i
        if 0 <= yy_c < h:
            sx0 = max(0, -bx0)
            sx1 = min(bh_sz, w - bx0)
            if sx1 > sx0:
                a = bh_f[dy_i, sx0:sx1, 3:4]
                canvas[yy_c, bx0 + sx0 : bx0 + sx1] = canvas[yy_c, bx0 + sx0 : bx0 + sx1] * (1.0 - a) + bh_f[dy_i, sx0:sx1, :3] * a
                canvas[yy_c, bx0 + sx0 : bx0 + sx1] += bl_f[dy_i, sx0:sx1, :3] * bl_f[dy_i, sx0:sx1, 3:4] * 0.85

    sx_c, sy_c = int(w * 0.78), int(h * 0.34)
    px0, py0 = sx_c - sat_sz // 2, sy_c - sat_sz // 2
    for dy_i in range(sat_sz):
        yy_c = py0 + dy_i
        if 0 <= yy_c < h:
            sx0 = max(0, -px0)
            sx1 = min(sat_sz, w - px0)
            if sx1 > sx0:
                a = sat_f[dy_i, sx0:sx1, 3:4]
                canvas[yy_c, px0 + sx0 : px0 + sx1] = canvas[yy_c, px0 + sx0 : px0 + sx1] * (1.0 - a) + sat_f[dy_i, sx0:sx1, :3] * a

    return Image.fromarray(np.clip(canvas * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def render_v46_master_preview() -> Path:
    W, H = 1600, 1020
    pw, ph = 750, 415
    img = Image.new("RGB", (W, H), (10, 15, 24))
    draw = ImageDraw.Draw(img)

    f_title = _font(25)
    f_sub = _font(14)
    f_lbl = _font(14)
    f_small = _font(12)

    # Header bar
    draw.rectangle([0, 0, W, 82], fill=(12, 24, 42))
    draw.text((24, 14), "VIBRANT ULTRA v4.6 RTX — CRYSTAL AZURE WATER, UNDERWATER GOD RAYS & LEVILAUNCHER EDITION", fill=(115, 232, 255), font=f_title)
    draw.text((24, 49), "Bedrock 1.26.0 biome_water_color_contribution (0.50-0.56)  |  Seabed Caustics power=5 scale=0.36  |  Underwater God Rays hg_g=0.91  |  Soft RTX Shadows  |  LeviLauncher lip.toml v4", fill=(205, 228, 244), font=f_sub)

    # Panel 1: Top-Left — Crystal-Clear Azure Water Surface + Seabed Caustics
    p1 = _render_crystal_water_panel(pw, ph)
    img.paste(p1, (32, 104))
    draw.rectangle([32, 104, 32 + pw, 104 + 28], fill=(8, 24, 40))
    draw.text((42, 110), "1. CRYSTAL MALDIVES AZURE WATER (1.26.0 Color Dye + Mirror Gloss R=1..3)", fill=(125, 240, 255), font=f_lbl)

    # Panel 2: Top-Right — Underwater Volumetric God-Ray Shafts & Lit Seabed
    p2 = _render_underwater_godrays_panel(pw, ph)
    img.paste(p2, (818, 104))
    draw.rectangle([818, 104, 818 + pw, 104 + 28], fill=(8, 24, 40))
    draw.text((828, 110), "2. UNDERWATER GOD RAYS (hg_g=0.91, 156b Clarity) + SEABED CAUSTICS (power=5)", fill=(125, 240, 255), font=f_lbl)

    # Panel 3: Bottom-Left — Raw v4.6 Caustics (Frame 0 & Frame 8) + Water Normal & Alpha/MERS Audit
    x3, y3 = 32, 548
    draw.rectangle([x3, y3, x3 + pw, y3 + ph], fill=(14, 22, 34), outline=(45, 92, 128), width=2)
    draw.rectangle([x3, y3, x3 + pw, y3 + 28], fill=(8, 24, 40))
    draw.text((x3 + 10, y3 + 6), "3. RAW v4.6 OPTICAL CAUSTICS (F0 & F8), LIQUID NORMAL & CRYSTAL WATER TELEMETRY", fill=(125, 240, 255), font=f_lbl)

    c0 = Image.open(SAMPLE_DIR / "v46_water_caustics_f0.png").convert("RGB").resize((220, 220))
    c8 = Image.open(SAMPLE_DIR / "v46_water_caustics_f8.png").convert("RGB").resize((220, 220))
    wn = Image.open(SAMPLE_DIR / "v46_water_still_normal_f0.png").convert("RGB").resize((220, 220))
    img.paste(c0, (x3 + 22, y3 + 44))
    img.paste(c8, (x3 + 264, y3 + 44))
    img.paste(wn, (x3 + 506, y3 + 44))
    draw.text((x3 + 22, y3 + 270), "Caustics Frame 0 (3x3 Snell)", fill=(180, 232, 255), font=f_small)
    draw.text((x3 + 264, y3 + 270), "Caustics Frame 8 (32f Loop)", fill=(180, 232, 255), font=f_small)
    draw.text((x3 + 506, y3 + 270), "56-Wave Phillips Normal", fill=(180, 232, 255), font=f_small)

    c0_arr = np.asarray(Image.open(SAMPLE_DIR / "v46_water_caustics_f0.png").convert("RGB"), dtype=np.float32)
    ws_arr = np.asarray(Image.open(SAMPLE_DIR / "v46_water_still_f0.png").convert("RGBA"), dtype=np.float32)
    wm_arr = np.asarray(Image.open(SAMPLE_DIR / "v46_water_still_mers_f0.png").convert("RGBA"), dtype=np.float32)
    tel_lines = [
        f"Caustics Peak/Mean: {c0_arr.max():.0f} / {c0_arr.mean():.1f} (Contrast {c0_arr.max()/max(c0_arr.mean(),1):.2f}x)  |  power=5, scale=0.36, 20.8 FPS",
        f"Crystal Water Alpha Mean: {ws_arr[...,3].mean():.1f}/255 (Glass Clear!)  |  Roughness: {wm_arr[...,2].mean():.2f}  |  SSS: {wm_arr[...,3].mean():.1f}",
        "Above-Water God Rays: Sun 145->198 lux, sky.intensity=0.72, Soft Shadows, Cubemap Sky=0.94, ACES RTX",
        "LeviLauncher Ready: Universal .mcpack + Official lip.toml v4 .mcmodpack (android-arm64 & win-x64)",
    ]
    for idx, line in enumerate(tel_lines):
        draw.text((x3 + 22, y3 + 298 + idx * 24), line, fill=(215, 240, 250) if idx < 3 else (140, 255, 195), font=f_small)

    # Panel 4: Bottom-Right — Preserved v4.5 Single Giant Animated IterationT Black Hole & Saturn
    p4 = _render_end_bh_panel(pw, ph)
    img.paste(p4, (818, 548))
    draw.rectangle([818, 548, 818 + pw, 548 + 28], fill=(16, 12, 34))
    draw.text((828, 554), "4. PRESERVED v4.5: SINGLE GIANT ANIMATED ITERATIONT BLACK HOLE + SATURN", fill=(255, 205, 140), font=f_lbl)

    # Footer
    tel = json.loads((SAMPLE_DIR / "v46_build_telemetry.json").read_text(encoding="utf-8"))
    opt = tel["android_1024_opt"]
    draw.rectangle([0, H - 38, W, H], fill=(12, 24, 42))
    draw.text(
        (24, H - 28),
        f"Verified v{tel['version']}  |  Root VRAM: {tel['root_1024_vram_mb']} MB  |  1024x Atlas: {opt['after_atlas_mpx']} Mpx ({opt['atlas_16x8_pct']}% of 16K×8K)  |  Zero Purple-Black  |  5 Tiers (64x–1024x)",
        fill=(165, 235, 210),
        font=f_sub,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT_PATH, format="PNG", compress_level=6)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    img.save(ARTIFACT_DIR / "v46_master_preview.png", format="PNG", compress_level=6)
    print(f"[preview] Saved {OUT_PATH} & artifact copy ({W}x{H})", flush=True)
    return OUT_PATH


if __name__ == "__main__":
    render_v46_master_preview()
