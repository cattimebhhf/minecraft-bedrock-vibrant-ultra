"""
make_icon.py - Generates the flagship 512x512 pack_icon.png for Vibrant Ultra
inside /home/antigravity/vibrant_ultra_pack/pack/pack_icon.png.

Renders an atmospheric Vibrant Visuals sky & golden sun backdrop, sparkling
turquoise caustic water reflection pool, and a 3-cube isometric floating PBR
showcase diorama (Grass Block + Glowing Deepslate Diamond Ore + Sea Lantern)
using the pack's ACTUAL generated textures, normals, and MER/MERS maps!
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .pbr_renderer import (
    PACK_ROOT,
    get_font,
    load_block_pbr,
    render_iso_cube,
)


def make_pack_icon(pack_root: Path = PACK_ROOT) -> Path:
    W = H = 512
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) / float(H)

    # 1. Vibrant golden-hour / azure Vibrant Visuals sky backdrop
    sky = np.zeros((H, W, 3), dtype=np.float32)
    # Rich sapphire zenith -> sunlit turquoise mid -> golden amber horizon -> deep ocean base
    for c, (z_c, m_c, h_c, b_c) in enumerate([
        (22.0, 64.0, 248.0, 14.0),   # R
        (78.0, 158.0, 174.0, 74.0),  # G
        (178.0, 232.0, 108.0, 134.0), # B
    ]):
        t1 = np.clip(yy / 0.42, 0.0, 1.0)
        t2 = np.clip((yy - 0.42) / 0.24, 0.0, 1.0)
        t3 = np.clip((yy - 0.66) / 0.34, 0.0, 1.0)
        col = z_c * (1.0 - t1) + m_c * t1
        col = np.where(yy > 0.42, m_c * (1.0 - t2) + h_c * t2, col)
        col = np.where(yy > 0.66, h_c * (1.0 - t3) + b_c * t3, col)
        sky[..., c] = col

    # Soft golden solar radial flare in upper right
    sun_r = np.hypot((xx - 0.77), (yy - 0.22))
    sun_glow = np.exp(-np.power(sun_r / 0.28, 1.6))
    sky[..., 0] = np.clip(sky[..., 0] + sun_glow * 195.0, 0, 255)
    sky[..., 1] = np.clip(sky[..., 1] + sun_glow * 135.0, 0, 255)
    sky[..., 2] = np.clip(sky[..., 2] + sun_glow * 45.0, 0, 255)

    # Blend actual generated sun.png (additive) & wispy clouds.png
    sun_p = pack_root / "textures/environment/sun.png"
    if sun_p.exists():
        sun_im = np.asarray(Image.open(sun_p).convert("RGB").resize((172, 172), Image.Resampling.LANCZOS), dtype=np.float32)
        sy0, sx0 = 26, 308
        sy1, sx1 = min(H, sy0 + 172), min(W, sx0 + 172)
        sun_warm = sun_im[: sy1 - sy0, : sx1 - sx0] * np.array([1.05, 0.88, 0.56], dtype=np.float32)
        sky[sy0:sy1, sx0:sx1] = np.clip(sky[sy0:sy1, sx0:sx1] + sun_warm * 0.92, 0, 255)

    clouds_p = pack_root / "textures/environment/clouds.png"
    if clouds_p.exists():
        cl = np.asarray(Image.open(clouds_p).convert("RGBA").resize((512, 220), Image.Resampling.LANCZOS), dtype=np.float32)
        a_c = (cl[..., 3:4] / 255.0) * 0.44 * np.clip(1.0 - (yy[:220, :, None] / 0.44), 0.0, 1.0)
        sky[:220] = sky[:220] * (1.0 - a_c) + (cl[..., :3] * np.array([1.06, 0.98, 0.92])) * a_c

    # 2. Sparkling turquoise water & actual water_caustics horizon below y=0.66
    water_y = int(H * 0.66)
    caust_p = pack_root / "textures/environment/water_caustics.png"
    if caust_p.exists():
        c_raw = np.asarray(Image.open(caust_p).convert("RGB"), dtype=np.uint8)
        cw = c_raw.shape[1]
        c_f0 = Image.fromarray(c_raw[:cw, :cw], mode="RGB").resize((W, H - water_y), Image.Resampling.LANCZOS)
        c_np = np.asarray(c_f0, dtype=np.float32)
        depth_fade = np.linspace(0.75, 0.25, H - water_y, dtype=np.float32)[:, None, None]
        # Rich deep Caribbean turquoise water base with crisp shimmering caustics
        w_tint = np.array([10.0, 112.0, 152.0], dtype=np.float32)[None, None, :]
        sky[water_y:] = np.clip(sky[water_y:] * 0.32 + w_tint * 0.78 + c_np * depth_fade * 0.68, 0, 255)
        # Golden sunset specular shimmer path on water
        shimmer_x = np.exp(-np.power((xx[water_y:] - 0.75) / 0.16, 2.0))
        sky[water_y:, :, 0] = np.clip(sky[water_y:, :, 0] + shimmer_x * 110.0, 0, 255)
        sky[water_y:, :, 1] = np.clip(sky[water_y:, :, 1] + shimmer_x * 80.0, 0, 255)

    # Subtle vignette for studio icon depth
    vig = 1.0 - 0.28 * np.clip(np.hypot(xx - 0.5, yy - 0.5) * 1.35, 0.0, 1.0) ** 2
    bg = Image.fromarray(np.clip(np.rint(sky * vig[..., None]), 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # 3. Render 3 iconic 3D PBR-lit isometric showcase cubes from ACTUAL generated assets!
    l_dir = (0.58, 0.72, 0.36)
    sun_c = (1.28, 1.10, 0.88)
    sky_c = (0.40, 0.62, 0.90)

    # Hero Center Block: Grass Block (with emerald biome tint on grass_top & grass_side overlay!)
    g_tint = (106, 214, 72)
    grass_top = load_block_pbr("textures/blocks/grass_top", pack_root, size=256, biome_tint=g_tint)
    grass_side = load_block_pbr("textures/blocks/grass_side", pack_root, size=256, grass_side_tint=g_tint)
    hero_grass = render_iso_cube(grass_top, grass_side, grass_side, out_size=268, light_dir=l_dir, sun_color=sun_c, sky_color=sky_c)

    # Left-lower companion: Glowing Deepslate Diamond Ore
    d_ore = load_block_pbr("textures/blocks/deepslate/deepslate_diamond_ore", pack_root, size=256)
    cube_diamond = render_iso_cube(d_ore, d_ore, d_ore, out_size=186, light_dir=l_dir, sun_color=sun_c, sky_color=sky_c)

    # Right-lower companion: Radiant Sea Lantern (emissive aquamarine glow!)
    s_lan = load_block_pbr("textures/blocks/sea_lantern", pack_root, size=256)
    cube_lantern = render_iso_cube(s_lan, s_lan, s_lan, out_size=186, light_dir=l_dir, sun_color=sun_c, sky_color=sky_c)

    # Soft grounded shadow under floating diorama
    shadow = np.zeros((H, W, 4), dtype=np.float32)
    s_ell = np.exp(-(((xx - 0.50) / 0.32) ** 2 + ((yy - 0.80) / 0.08) ** 2) * 2.2)
    shadow[..., 3] = s_ell * 145.0
    bg.alpha_composite(Image.fromarray(np.rint(shadow).astype(np.uint8), mode="RGBA"))

    # Compose diorama: back/flanking cubes then hero grass cube cleanly in foreground-top
    bg.alpha_composite(cube_diamond, (34, 212))
    bg.alpha_composite(cube_lantern, (292, 212))
    bg.alpha_composite(hero_grass, (122, 86))

    # 4. Crisp Marketplace-style emblem framing + clean title ribbon
    draw = ImageDraw.Draw(bg)
    # Subtle outer frame border
    draw.rounded_rectangle([8, 8, W - 9, H - 9], radius=26, outline=(255, 224, 148, 175), width=4)
    draw.rounded_rectangle([14, 14, W - 15, H - 15], radius=22, outline=(98, 228, 255, 110), width=2)

    # Bottom translucent glass badge ("VIBRANT ULTRA" / "1028x PBR")
    badge = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(badge)
    bdraw.rounded_rectangle([38, 408, W - 38, 488], radius=18, fill=(8, 16, 30, 198), outline=(120, 226, 255, 160), width=2)
    bg.alpha_composite(badge)

    draw = ImageDraw.Draw(bg)
    f_title = get_font(34, bold=True)
    f_sub = get_font(17, bold=True)
    title = "VIBRANT ULTRA"
    tb = draw.textbbox((0, 0), title, font=f_title)
    tw = tb[2] - tb[0]
    draw.text(((W - tw) // 2 + 2, 417), title, font=f_title, fill=(0, 0, 0, 180))
    draw.text(((W - tw) // 2, 415), title, font=f_title, fill=(255, 246, 220, 255))

    sub = "1028x PBR  •  VIBRANT VISUALS"
    sb = draw.textbbox((0, 0), sub, font=f_sub)
    sw = sb[2] - sb[0]
    draw.text(((W - sw) // 2, 458), sub, font=f_sub, fill=(108, 234, 255, 255))

    out_path = pack_root / "pack_icon.png"
    bg.convert("RGB").save(out_path, format="PNG", compress_level=6)
    print(f"[make_icon] Saved {out_path} ({bg.size[0]}x{bg.size[1]})")
    return out_path


if __name__ == "__main__":
    make_pack_icon()
