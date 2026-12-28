"""
new_biomes_pbr.py - Photorealistic 3D PBR Texture Synthesis for ALL 2025-2026 Minecraft Bedrock Biomes:
  - Dappled Forest (26.50 Wilderness Bound):
      1024x1024 3-layer bushy red/orange/yellow poplar leaves (+ opaque), 1024x1024 poplar bark/rings/
      stripped/planks, 1024x1024 neutral-grayscale curled autumn leaf_litter, 256x256 red_shrub,
      UV-preserved shelf_mushroom_small/large, poplar door/trapdoor/sapling/shelf, straw_bed.
  - Spring to Life & Overworld Flora (1.21.70+):
      bush (grayscale), wildflowers + wildflowers_stem (grayscale), firefly_bush + 10f emissive
      firefly_bush_firefly, cactus_flower, golden_dandelion, azalea opaque/plant, 18f seagrass,
      pink_petals_stem, spore_blossom_base.
  - Complete Pale Garden (1.21.50+):
      creaking_heart active (glowing fiery emissive resin core!), dormant, inactive (side/top),
      eyeblossom_eyes_blooming (glowing emissive!) + stem, 1024x1024 pale_moss + carpet sides,
      glossy amber resin_block / resin_bricks / chiseled_resin_bricks / resin_clump, pale_oak_shelf.
  - Sulfur Caves (26.30 Chaos Cubed):
      512x512 volcanic sulfur, emissive potent_sulfur, polished/chiseled/bricks sulfur,
      crystalline cinnabar + polished/chiseled/bricks cinnabar, all 10 sulfur_spike up/down pieces.
  - Ice Caves (26.70 The Deep Freeze):
      512x512 translucent glossy brittle_ice_0..3 with progressive fracture cracks, glowing
      ice_crystal, all 7 glossy crystal icicle_* pieces, packed_ice_bricks, chiseled_packed_ice,
      snow_bricks, veined alabaster calcite_pillar / polished_calcite / calcite_bricks / slab.
  - New 2025-2026 Mobs (256x256 UV-preserved PBR):
      frostbite, sulfur_cube (glowing inner core), happy_ghast, copper_golem (metallic + glowing eyes),
      nautilus & zombie_nautilus.

All normal maps strictly follow DirectX -Y convention (green points down) and all biome-tinted
grayscale textures maintain strict R == G == B neutrality.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from generator.core.noise import domain_warp_fbm, fbm, normalize01, smoothstep
from generator.core.pbr import _resize_array, height_to_normal, pack_mer, renormalize_normal

REF_BLOCKS = Path("/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack/textures/blocks")
REF_ENTITY = Path("/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack/textures/entity")


def _write_ts(folder: Path, stem: str, has_sss: bool = True) -> None:
    mers_key = "metalness_emissive_roughness_subsurface" if has_sss else "metalness_emissive_roughness"
    ts = {
        "format_version": "1.21.30",
        "minecraft:texture_set": {
            "color": stem,
            mers_key: f"{stem}_mers",
            "normal": f"{stem}_normal",
        },
    }
    (folder / f"{stem}.texture_set.json").write_text(json.dumps(ts, indent=2) + "\n", encoding="utf-8")


def _save_png(arr: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if arr.ndim == 2 else ("RGBA" if arr.shape[2] == 4 else "RGB")
    Image.fromarray(arr, mode=mode).save(dst, format="PNG", compress_level=6)


def _save_pbr_set(
    folder: Path,
    stem: str,
    albedo: np.ndarray,
    mers: np.ndarray,
    normal: np.ndarray,
    smooth_folder: Optional[Path] = None,
    smooth_size: int = 64,
    is_flipbook: bool = False,
    n_frames: int = 1,
) -> None:
    has_sss = (mers.ndim == 3 and mers.shape[2] == 4)
    _save_png(albedo, folder / f"{stem}.png")
    _save_png(mers, folder / f"{stem}_mers.png")
    _save_png(normal, folder / f"{stem}_normal.png")
    _write_ts(folder, stem, has_sss=has_sss)

    if smooth_folder is not None:
        sm_w = smooth_size
        sm_h = smooth_size * n_frames if is_flipbook else smooth_size
        sm_alb = _resize_array(albedo, sm_h, sm_w, is_flipbook=is_flipbook, n_frames=n_frames, is_normal=False, is_mer=False)
        sm_mers = _resize_array(mers, sm_h, sm_w, is_flipbook=is_flipbook, n_frames=n_frames, is_normal=False, is_mer=True)
        sm_norm = renormalize_normal(
            _resize_array(normal, sm_h, sm_w, is_flipbook=is_flipbook, n_frames=n_frames, is_normal=True, is_mer=False)
        )
        _save_png(sm_alb, smooth_folder / f"{stem}.png")
        _save_png(sm_mers, smooth_folder / f"{stem}_mers.png")
        _save_png(sm_norm, smooth_folder / f"{stem}_normal.png")
        _write_ts(smooth_folder, stem, has_sss=has_sss)


def _bleed_transparent_rgb(rgba: np.ndarray, passes: int = 4) -> np.ndarray:
    """Bleed opaque RGB into alpha==0 pixels so GPU mipmaps never develop dark outlines."""
    out = rgba.copy()
    mask = out[..., 3] > 8
    if not np.any(mask) or np.all(mask):
        return out
    rgb = out[..., :3].astype(np.float32)
    valid = mask.astype(np.float32)
    for _ in range(passes):
        acc = np.zeros_like(rgb)
        cnt = np.zeros_like(valid)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            sr = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
            acc += sr * sv[..., None]
            cnt += sv
        fill = (valid < 0.5) & (cnt > 0.5)
        if not np.any(fill):
            break
        rgb[fill] = acc[fill] / np.maximum(cnt[fill, None], 1e-6)
        valid[fill] = 1.0
    out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# 1. DAPPLED FOREST HERO 1024x1024 GENERATORS
# ---------------------------------------------------------------------------

def _gen_poplar_leaves(
    palette: List[Tuple[int, int, int]],
    seed: int,
    size: int = 1024,
    opaque: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    3-layer bushy 1024x1024 autumn poplar/maple foliage with overlapping serrated ovate leaves,
    central veins, rich seasonal color variation, sky gaps (unless opaque), deep 3D normals & SSS!
    """
    rng = np.random.default_rng(seed)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.zeros((size, size), dtype=np.float32)

    if opaque:
        # Deep shadowed autumn canopy core behind leaves for Fast/Opaque graphics
        bg_n = normalize01(fbm((size, size), period=10, octaves=4, seed=seed + 11))
        base_col = np.array(palette[0], dtype=np.float32) * 0.42
        rgb[:] = base_col[None, None, :] * (0.72 + 0.50 * bg_n[..., None])
        alpha[:] = 1.0
        height[:] = 0.14 + 0.10 * bg_n

    # Subtle woody twig skeleton across canopy
    twig_im = Image.new("L", (size, size), 0)
    td = ImageDraw.Draw(twig_im)
    for _ in range(18):
        x0, y0 = float(rng.uniform(0, size)), float(rng.uniform(0, size))
        ang = float(rng.uniform(0, 2 * math.pi))
        ln = float(rng.uniform(size * 0.14, size * 0.30))
        x1, y1 = x0 + math.cos(ang) * ln, y0 + math.sin(ang) * ln
        w_px = max(3, int(size * 0.008))
        for ox in (-size, 0, size):
            for oy in (-size, 0, size):
                td.line([(x0 + ox, y0 + oy), (x1 + ox, y1 + oy)], fill=255, width=w_px)
    twig_m = np.asarray(twig_im, dtype=np.float32) / 255.0
    tw_vis = twig_m > 0.25
    rgb[tw_vis] = np.array([62.0, 44.0, 32.0], dtype=np.float32)
    alpha[tw_vis] = np.maximum(alpha[tw_vis], 1.0)
    height[tw_vis] = np.maximum(height[tw_vis], 0.28)

    # Pre-bake 6 crisp botanical poplar leaf stamps (ovate pointed shape + midrib + lateral veins!)
    stamps: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for s_idx in range(6):
        l_sz = int(size * (0.095 + 0.022 * (s_idx % 3)))
        yy, xx = np.mgrid[0:l_sz, 0:l_sz].astype(np.float32)
        u = (xx / (l_sz - 1)) * 2.0 - 1.0  # width
        v = (yy / (l_sz - 1)) * 2.0 - 1.0  # -1=tip, +1=stem
        # Ovate pointed poplar leaf contour with gentle serrated margins
        width_env = np.clip((1.0 - v * v) * (0.82 + 0.28 * v), 0.0, 1.2)
        serr = 1.0 + 0.07 * np.sin((v + 1.0) * 18.0 + s_idx)
        edge = np.abs(u) / np.maximum(width_env * 0.68 * serr, 1e-4)
        mask = smoothstep(1.02, 0.86, edge) * smoothstep(-1.0, -0.88, v) * smoothstep(1.0, 0.85, v)
        # Central midrib + chevron side veins
        midrib = np.exp(-((u / 0.045) ** 2)) * mask
        vein_coord = np.sin((v - np.abs(u) * 0.72) * 16.0)
        veins = np.clip((vein_coord - 0.72) / 0.28, 0.0, 1.0) * mask * (1.0 - 0.5 * edge)
        dome = np.clip(1.0 - edge * edge, 0.0, 1.0)
        l_h = (0.35 + 0.45 * dome + 0.14 * midrib + 0.08 * veins) * mask
        l_shade = np.clip(0.84 + 0.24 * dome + 0.12 * midrib - 0.06 * veins, 0.65, 1.18)
        stamps.append((mask.astype(np.float32), l_h.astype(np.float32), l_shade.astype(np.float32)))

    # 3 lush depth strata (deep shadow -> mid foliage -> sunlit crown!)
    layers = [
        (165, 0.52, 0.42, 0.58),
        (185, 0.78, 0.62, 0.80),
        (160, 1.06, 0.82, 1.00),
    ]
    for count, bright_mul, h_lo, h_hi in layers:
        for _ in range(count):
            sm, sh, ss = stamps[int(rng.integers(0, len(stamps)))]
            ang = float(rng.uniform(0, 360))
            sc = float(rng.uniform(0.76, 1.26))
            new_sz = max(24, int(sm.shape[0] * sc))
            # Rotate via PIL (fast & crisp!)
            m_im = Image.fromarray((sm * 255).astype(np.uint8)).resize((new_sz, new_sz), Image.Resampling.BILINEAR).rotate(ang, expand=True, resample=Image.Resampling.BILINEAR)
            h_im = Image.fromarray((sh * 255).astype(np.uint8)).resize((new_sz, new_sz), Image.Resampling.BILINEAR).rotate(ang, expand=True, resample=Image.Resampling.BILINEAR)
            s_im = Image.fromarray((np.clip(ss / 1.25, 0, 1) * 255).astype(np.uint8)).resize((new_sz, new_sz), Image.Resampling.BILINEAR).rotate(ang, expand=True, resample=Image.Resampling.BILINEAR)

            m_arr = np.asarray(m_im, dtype=np.float32) / 255.0
            h_arr = h_lo + (h_hi - h_lo) * (np.asarray(h_im, dtype=np.float32) / 255.0)
            s_arr = (np.asarray(s_im, dtype=np.float32) / 255.0) * 1.25

            bh, bw = m_arr.shape
            px = int(rng.integers(0, size))
            py = int(rng.integers(0, size))

            col = np.array(palette[int(rng.integers(0, len(palette)))], dtype=np.float32)
            col *= bright_mul * float(rng.uniform(0.88, 1.14))

            # Periodic wrap stamping
            ys = (np.arange(bh) + py) % size
            xs = (np.arange(bw) + px) % size
            ix = np.ix_(ys, xs)
            w = m_arr > 0.36
            if not np.any(w):
                continue
            cur_r = rgb[ix]
            new_c = np.clip(col[None, None, :] * s_arr[..., None], 0.0, 255.0)
            cur_r[w] = new_c[w]
            rgb[ix] = cur_r

            cur_a = alpha[ix]
            cur_a[w] = 1.0
            alpha[ix] = cur_a

            cur_h = height[ix]
            cur_h[w] = np.maximum(cur_h[w], h_arr[w])
            height[ix] = cur_h

    # Subtle micro-leaf organic variation
    micro = normalize01(fbm((size, size), period=32, octaves=3, seed=seed + 99))
    rgb = np.clip(rgb * (0.94 + 0.12 * micro[..., None]), 0, 255)
    height = np.clip(height + 0.04 * (micro - 0.5) * alpha, 0.0, 1.0)

    a_u8 = np.where(alpha > 0.5, 255, 0).astype(np.uint8) if not opaque else np.full((size, size), 255, dtype=np.uint8)
    rgba = np.concatenate([rgb.astype(np.uint8), a_u8[..., None]], axis=-1)
    if not opaque:
        rgba = _bleed_transparent_rgb(rgba, passes=6)
        albedo = rgba
    else:
        albedo = rgba[..., :3]

    normal = height_to_normal(height, strength=4.2)
    rough = np.clip(0.54 + 0.18 * (1.0 - height) + 0.08 * (micro - 0.5), 0.38, 0.80).astype(np.float32)
    sss = np.where(a_u8 > 128, 0.85, 0.65).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, sss)
    return albedo, mers, normal


def _gen_poplar_log_side(size: int = 1024) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1024x1024 deep chocolate-brown furrowed poplar bark with vertical fissures & moss flecks."""
    bark_macro = normalize01(domain_warp_fbm((size, size), period=(16, 4), octaves=5, warp_period=6, warp_amp=0.05, seed=9101))
    fissures = normalize01(domain_warp_fbm((size, size), period=(36, 6), octaves=4, warp_period=8, warp_amp=0.035, seed=9102))
    ridges = np.power(np.abs(fissures * 2.0 - 1.0), 0.72)
    micro = normalize01(fbm((size, size), period=(64, 24), octaves=3, seed=9103))
    moss = smoothstep(0.73, 0.88, normalize01(fbm((size, size), period=10, octaves=4, seed=9104))) * (1.0 - ridges) * 0.45

    h = np.clip(0.20 + 0.56 * ridges + 0.16 * bark_macro + 0.08 * micro, 0.0, 1.0).astype(np.float32)
    # Dark chocolate-brown bark matching vanilla poplar_log_side rgb=(79,60,42) with rich highlights
    r = 46.0 + 62.0 * h + 14.0 * micro - 18.0 * moss
    g = 34.0 + 48.0 * h + 10.0 * micro + 14.0 * moss
    b = 24.0 + 34.0 * h + 8.0 * micro - 6.0 * moss
    albedo = np.clip(np.stack([r, g, b], axis=-1), 16, 175).astype(np.uint8)
    normal = height_to_normal(h, strength=5.6)
    rough = np.clip(0.84 - 0.14 * h + 0.06 * moss, 0.64, 0.96).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, np.full((size, size), 0.04, dtype=np.float32))
    return albedo, mers, normal


def _gen_poplar_log_top(size: int = 1024, stripped: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1024x1024 warm taupe-ash concentric poplar growth rings + bark collar (unless stripped)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = (size - 1) * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cx) / (size * 0.5)
    r_dist = np.sqrt(dx * dx + dy * dy)
    warp = normalize01(fbm((size, size), period=6, octaves=4, seed=9111)) - 0.5
    ring_f = r_dist * 14.0 + warp * 1.35
    rings = 0.5 + 0.5 * np.sin(ring_f * 2.0 * math.pi)
    grain = normalize01(fbm((size, size), period=36, octaves=3, seed=9112))

    # Radial drying checks
    ang = np.arctan2(dy, dx)
    cracks = smoothstep(0.965, 0.995, np.abs(np.cos(ang * 5.0 + warp * 2.5))) * smoothstep(0.15, 0.72, r_dist) * 0.55

    # Warm taupe heartwood rgb=(151,139,129)
    heart_h = np.clip(0.55 + 0.22 * rings + 0.10 * grain - 0.45 * cracks, 0.05, 1.0)
    hr = 128.0 + 42.0 * rings + 16.0 * (grain - 0.5) - 55.0 * cracks
    hg = 116.0 + 40.0 * rings + 14.0 * (grain - 0.5) - 52.0 * cracks
    hb = 106.0 + 36.0 * rings + 12.0 * (grain - 0.5) - 48.0 * cracks

    if not stripped:
        sq = np.maximum(np.abs(dx), np.abs(dy))
        bark_m = smoothstep(0.84, 0.90, sq + warp * 0.04)
        hr = hr * (1.0 - bark_m) + (56.0 + 28.0 * grain) * bark_m
        hg = hg * (1.0 - bark_m) + (42.0 + 22.0 * grain) * bark_m
        hb = hb * (1.0 - bark_m) + (30.0 + 16.0 * grain) * bark_m
        heart_h = heart_h * (1.0 - bark_m) + (0.30 + 0.40 * grain) * bark_m

    albedo = np.clip(np.stack([hr, hg, hb], axis=-1), 18, 225).astype(np.uint8)
    normal = height_to_normal(heart_h.astype(np.float32), strength=3.8)
    rough = np.clip(0.76 - 0.14 * heart_h, 0.54, 0.92).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, np.full((size, size), 0.04, dtype=np.float32))
    return albedo, mers, normal


def _gen_stripped_poplar_side(size: int = 1024, seed: int = 9121) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1024x1024 silky warm ash-taupe stripped poplar timber grain."""
    grain = normalize01(domain_warp_fbm((size, size), period=(28, 4), octaves=5, warp_period=6, warp_amp=0.04, seed=seed))
    fine = normalize01(fbm((size, size), period=(80, 12), octaves=3, seed=seed + 1))
    h = np.clip(0.35 + 0.45 * grain + 0.20 * fine, 0.0, 1.0).astype(np.float32)
    r = 142.0 + 38.0 * grain + 14.0 * (fine - 0.5)
    g = 131.0 + 36.0 * grain + 13.0 * (fine - 0.5)
    b = 119.0 + 34.0 * grain + 12.0 * (fine - 0.5)
    albedo = np.clip(np.stack([r, g, b], axis=-1), 60, 225).astype(np.uint8)
    normal = height_to_normal(h, strength=2.6)
    rough = np.clip(0.66 - 0.12 * grain, 0.48, 0.80).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, np.full((size, size), 0.05, dtype=np.float32))
    return albedo, mers, normal


def _gen_poplar_planks(size: int = 1024) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1024x1024 beveled warm ash-taupe poplar planks with realistic grain, joints & 3D seams."""
    grain = normalize01(domain_warp_fbm((size, size), period=(4, 28), octaves=5, warp_period=6, warp_amp=0.04, seed=9131))
    fine = normalize01(fbm((size, size), period=(12, 84), octaves=3, seed=9132))
    yy, xx = np.mgrid[0:size, 0:size]
    rows = 4
    row_h = size // rows
    row_id = yy // row_h
    ry = (yy % row_h) / float(row_h)

    # Staggered vertical plank seams per row
    seams_x = [int(size * 0.48), int(size * 0.22), int(size * 0.74), int(size * 0.36)]
    bevel_y = np.minimum(smoothstep(0.0, 0.055, ry), smoothstep(1.0, 0.945, ry))
    bevel_x = np.ones((size, size), dtype=np.float32)
    plank_tint = np.ones((size, size), dtype=np.float32)
    tints = [(0.96, 1.03), (1.02, 0.95), (0.94, 1.01), (1.04, 0.97)]
    for ri in range(rows):
        m = row_id == ri
        sx = seams_x[ri]
        dx = np.minimum(np.abs(xx - sx), size - np.abs(xx - sx)) / float(size)
        bevel_x[m] = smoothstep(0.002, 0.014, dx[m])
        plank_tint[m] = np.where(xx[m] < sx, tints[ri][0], tints[ri][1])

    bevel = bevel_y * bevel_x
    h = np.clip((0.52 + 0.32 * grain + 0.14 * fine) * (0.28 + 0.72 * bevel), 0.0, 1.0).astype(np.float32)
    shade = (0.58 + 0.42 * bevel) * plank_tint
    r = (132.0 + 36.0 * grain + 12.0 * (fine - 0.5)) * shade
    g = (121.0 + 34.0 * grain + 11.0 * (fine - 0.5)) * shade
    b = (111.0 + 31.0 * grain + 10.0 * (fine - 0.5)) * shade
    albedo = np.clip(np.stack([r, g, b], axis=-1), 32, 222).astype(np.uint8)
    normal = height_to_normal(h, strength=4.4)
    rough = np.clip(0.68 - 0.14 * grain + 0.18 * (1.0 - bevel), 0.44, 0.90).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, np.full((size, size), 0.04, dtype=np.float32))
    return albedo, mers, normal


def _gen_leaf_litter_grayscale(size: int = 1024) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    1024x1024 photorealistic scattered fallen autumn leaf litter (STRICT neutral grayscale RGBA!)
    so Bedrock's dry_foliage_color (#8c3a04 in Dappled Forest, warm gold/russet elsewhere) tints
    every curled individual fallen leaf cleanly with deep 3D normals & crisp sky/soil gaps!
    """
    rng = np.random.default_rng(9155)
    lum = np.full((size, size), 178.0, dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.zeros((size, size), dtype=np.float32)

    # Pre-bake 5 curled fallen autumn leaf stamps (veined, slightly cupped, natural pointed tip!)
    stamps = []
    for k in range(5):
        lsz = int(size * (0.095 + 0.025 * (k % 3)))
        yy, xx = np.mgrid[0:lsz, 0:lsz].astype(np.float32)
        u = (xx / (lsz - 1)) * 2.0 - 1.0
        v = (yy / (lsz - 1)) * 2.0 - 1.0
        # Slight curled asymmetric curve along v
        u_c = u + 0.16 * (v * v - 0.3) * (1 if k % 2 == 0 else -1)
        env = np.clip((1.0 - v * v) * (0.80 + 0.30 * v), 0.0, 1.2)
        serr = 1.0 + 0.08 * np.sin((v + 1.0) * 14.0 + k)
        edge = np.abs(u_c) / np.maximum(env * 0.64 * serr, 1e-4)
        mask = smoothstep(1.02, 0.85, edge) * smoothstep(-1.0, -0.88, v) * smoothstep(1.0, 0.84, v)
        midrib = np.exp(-((u_c / 0.05) ** 2)) * mask
        veins = np.clip((np.sin((v - np.abs(u_c) * 0.75) * 14.0) - 0.70) / 0.30, 0.0, 1.0) * mask
        cup = (0.35 + 0.45 * np.clip(1.0 - edge * edge, 0.0, 1.0) + 0.15 * midrib + 0.08 * veins) * mask
        shade = np.clip(0.76 + 0.32 * cup + 0.10 * midrib, 0.58, 1.18)
        stamps.append((mask.astype(np.float32), cup.astype(np.float32), shade.astype(np.float32)))

    # Scatter ~115 fallen curled leaves (~46% coverage matching vanilla's organic forest-floor carpet!)
    for idx in range(115):
        sm, sh, ss = stamps[int(rng.integers(0, len(stamps)))]
        ang = float(rng.uniform(0, 360))
        sc = float(rng.uniform(0.72, 1.28))
        nsz = max(24, int(sm.shape[0] * sc))
        m_arr = np.asarray(Image.fromarray((sm * 255).astype(np.uint8)).resize((nsz, nsz), Image.Resampling.BILINEAR).rotate(ang, expand=True, resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        h_arr = np.asarray(Image.fromarray((sh * 255).astype(np.uint8)).resize((nsz, nsz), Image.Resampling.BILINEAR).rotate(ang, expand=True, resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        s_arr = (np.asarray(Image.fromarray((np.clip(ss / 1.25, 0, 1) * 255).astype(np.uint8)).resize((nsz, nsz), Image.Resampling.BILINEAR).rotate(ang, expand=True, resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0) * 1.25

        bh, bw = m_arr.shape
        px, py = int(rng.integers(0, size)), int(rng.integers(0, size))
        base_g = float(rng.uniform(132.0, 218.0)) * (0.82 + 0.24 * (idx / 115.0))
        h_base = 0.20 + 0.65 * (idx / 115.0)

        ys = (np.arange(bh) + py) % size
        xs = (np.arange(bw) + px) % size
        ix = np.ix_(ys, xs)
        w = m_arr > 0.42
        if not np.any(w):
            continue
        cur_l = lum[ix]
        cur_l[w] = np.clip(base_g * s_arr[w], 70.0, 244.0)
        lum[ix] = cur_l

        cur_a = alpha[ix]
        cur_a[w] = 1.0
        alpha[ix] = cur_a

        cur_h = height[ix]
        cur_h[w] = np.clip(h_base * 0.45 + h_arr[w] * 0.55, 0.0, 1.0)
        height[ix] = cur_h

    g_u8 = np.clip(lum, 64, 246).astype(np.uint8)
    a_u8 = np.where(alpha > 0.5, 255, 0).astype(np.uint8)
    # STRICT neutral grayscale (R == G == B) + edge-bled!
    rgba = np.stack([g_u8, g_u8, g_u8, a_u8], axis=-1)
    rgba = _bleed_transparent_rgb(rgba, passes=5)
    # Enforce exact R == G == B after bleed
    g_fin = rgba[..., 0]
    rgba[..., 1] = g_fin
    rgba[..., 2] = g_fin

    normal = height_to_normal(height, strength=4.5)
    rough = np.clip(0.76 - 0.14 * height, 0.55, 0.88).astype(np.float32)
    sss = np.where(a_u8 > 128, 0.62, 0.0).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, sss)
    return rgba, mers, normal


# ---------------------------------------------------------------------------
# 2. PALE GARDEN, SULFUR CAVES & ICE CAVES PROCEDURAL 512-1024px PBR GENERATORS
# ---------------------------------------------------------------------------

def _gen_pale_moss(size: int = 1024) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1024x1024 velvety silver-sage pale moss carpet."""
    macro = normalize01(domain_warp_fbm((size, size), period=8, octaves=4, warp_period=6, warp_amp=0.06, seed=9201))
    tufts = normalize01(fbm((size, size), period=28, octaves=4, seed=9202))
    fibers = normalize01(fbm((size, size), period=72, octaves=3, seed=9203))
    h = np.clip(0.25 + 0.35 * macro + 0.25 * tufts + 0.15 * fibers, 0.0, 1.0).astype(np.float32)
    r = 76.0 + 54.0 * h + 10.0 * (fibers - 0.5)
    g = 82.0 + 56.0 * h + 12.0 * (fibers - 0.5)
    b = 75.0 + 52.0 * h + 10.0 * (fibers - 0.5)
    albedo = np.clip(np.stack([r, g, b], axis=-1), 38, 175).astype(np.uint8)
    normal = height_to_normal(h, strength=4.6)
    rough = np.clip(0.84 - 0.12 * tufts, 0.68, 0.94).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, np.full((size, size), 0.64, dtype=np.float32))
    return albedo, mers, normal


def _gen_resin_material(size: int = 512, mode: str = "block") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """512x512 glossy translucent amber-honey crystalline resin (block / bricks / chiseled) with crisp bevels."""
    cells = normalize01(domain_warp_fbm((size, size), period=10, octaves=5, warp_period=6, warp_amp=0.07, seed=9221))
    glint = normalize01(fbm((size, size), period=36, octaves=4, seed=9222))
    micro = normalize01(fbm((size, size), period=80, octaves=3, seed=9225))
    h = np.clip(0.34 + 0.40 * cells + 0.16 * glint + 0.10 * micro, 0.0, 1.0).astype(np.float32)
    brick_var = np.ones((size, size), dtype=np.float32)

    if mode in ("bricks", "chiseled"):
        yy, xx = np.mgrid[0:size, 0:size]
        if mode == "bricks":
            row_i = yy // (size // 4)
            row = row_i % 2
            bx_px = (xx + row * (size // 4)) % (size // 2)
            col_i = ((xx + row * (size // 4)) // (size // 2)) % 2
            bx = bx_px / float(size // 2)
            by = (yy % (size // 4)) / float(size // 4)
            # Crisp narrow recessed mortar seams + sharp glossy chamfer!
            bev = np.minimum(np.minimum(smoothstep(0.012, 0.042, bx), smoothstep(0.988, 0.958, bx)),
                             np.minimum(smoothstep(0.022, 0.068, by), smoothstep(0.978, 0.932, by)))
            var_lut = np.array([[0.95, 1.06], [1.04, 0.92], [1.08, 0.96], [0.94, 1.05]], dtype=np.float32)
            brick_var = var_lut[row_i % 4, col_i]
        else:
            u = np.abs((xx / (size - 1)) * 2.0 - 1.0)
            v = np.abs((yy / (size - 1)) * 2.0 - 1.0)
            d = np.maximum(u, v)
            ring1 = smoothstep(0.022, 0.042, np.abs(d - 0.86))
            ring2 = smoothstep(0.022, 0.042, np.abs(d - 0.56))
            ring3 = smoothstep(0.022, 0.042, np.abs(d - 0.28))
            bev = np.clip(0.22 + 0.78 * np.minimum(np.minimum(ring1, ring2), ring3), 0.22, 1.0).astype(np.float32)
        h = np.clip(h * (0.20 + 0.80 * bev), 0.0, 1.0).astype(np.float32)
    else:
        bev = np.ones((size, size), dtype=np.float32)

    r = (176.0 + 74.0 * h) * (0.50 + 0.50 * bev) * brick_var
    g = (60.0 + 82.0 * h) * (0.44 + 0.56 * bev) * brick_var
    b = (10.0 + 28.0 * h) * (0.44 + 0.56 * bev)
    albedo = np.clip(np.stack([r, g, b], axis=-1), 14, 255).astype(np.uint8)
    normal = height_to_normal(h, strength=5.0)
    rough = np.clip(0.16 + 0.14 * (1.0 - h) + 0.30 * (1.0 - bev), 0.10, 0.68).astype(np.float32)
    sss = np.clip(0.74 * bev, 0.12, 0.84).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, sss)
    return albedo, mers, normal


def _gen_sulfur_rock(size: int = 512, variant: str = "sulfur") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """512x512 volcanic brimstone sulfur rock, glowing potent_sulfur, polished, chiseled & bricks."""
    n1 = normalize01(domain_warp_fbm((size, size), period=7, octaves=5, warp_period=5, warp_amp=0.06, seed=9301 + len(variant)))
    n2 = normalize01(fbm((size, size), period=24, octaves=4, seed=9302))
    pores = smoothstep(0.66, 0.84, normalize01(fbm((size, size), period=18, octaves=3, seed=9303)))
    h = np.clip(0.32 + 0.44 * n1 + 0.24 * n2 - 0.22 * pores, 0.0, 1.0).astype(np.float32)

    bev = np.ones((size, size), dtype=np.float32)
    if variant in ("bricks", "chiseled", "polished"):
        yy, xx = np.mgrid[0:size, 0:size]
        if variant == "bricks":
            row = (yy // (size // 4)) % 2
            bx = ((xx + row * (size // 4)) % (size // 2)) / float(size // 2)
            by = (yy % (size // 4)) / float(size // 4)
            bev = np.minimum(np.minimum(smoothstep(0.0, 0.06, bx), smoothstep(1.0, 0.94, bx)),
                             np.minimum(smoothstep(0.0, 0.10, by), smoothstep(1.0, 0.90, by)))
        elif variant == "polished":
            u = np.minimum(xx, size - 1 - xx) / float(size)
            v = np.minimum(yy, size - 1 - yy) / float(size)
            bev = smoothstep(0.0, 0.045, np.minimum(u, v))
            h = 0.50 + 0.24 * (n1 - 0.5) + 0.10 * (n2 - 0.5)
        else:
            u = np.abs((xx / (size - 1)) * 2.0 - 1.0)
            v = np.abs((yy / (size - 1)) * 2.0 - 1.0)
            d = np.maximum(u, v)
            bev = np.where((np.abs(d - 0.84) < 0.04) | (np.abs(d - 0.52) < 0.04), 0.22, 1.0).astype(np.float32)
        h = np.clip(h * (0.28 + 0.72 * bev), 0.0, 1.0).astype(np.float32)

    emissive = np.zeros((size, size), dtype=np.float32)
    if variant == "potent":
        veins = smoothstep(0.58, 0.84, normalize01(domain_warp_fbm((size, size), period=10, octaves=4, warp_period=6, warp_amp=0.09, seed=9311)))
        emissive = (veins * 0.85).astype(np.float32)
        r = 175.0 + 68.0 * h + 28.0 * veins
        g = 170.0 + 72.0 * h + 32.0 * veins
        b = 62.0 + 46.0 * h + 18.0 * veins
    else:
        r = (148.0 + 68.0 * h) * (0.64 + 0.36 * bev)
        g = (134.0 + 64.0 * h) * (0.64 + 0.36 * bev)
        b = (64.0 + 48.0 * h) * (0.64 + 0.36 * bev)

    albedo = np.clip(np.stack([r, g, b], axis=-1), 28, 255).astype(np.uint8)
    normal = height_to_normal(h, strength=4.4 if variant != "polished" else 2.8)
    rough = np.clip((0.74 if variant != "polished" else 0.42) - 0.16 * h + 0.18 * (1.0 - bev), 0.26, 0.92).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), emissive, rough, np.full((size, size), 0.12 if variant == "potent" else 0.04, dtype=np.float32))
    return albedo, mers, normal


def _gen_cinnabar_rock(size: int = 512, variant: str = "cinnabar") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """512x512 volcanic crimson-vermilion cinnabar stone with crystalline metallic glints."""
    n1 = normalize01(domain_warp_fbm((size, size), period=7, octaves=5, warp_period=5, warp_amp=0.06, seed=9351 + len(variant)))
    n2 = normalize01(fbm((size, size), period=28, octaves=4, seed=9352))
    cryst = smoothstep(0.68, 0.88, normalize01(fbm((size, size), period=20, octaves=3, seed=9353)))
    h = np.clip(0.30 + 0.46 * n1 + 0.24 * n2, 0.0, 1.0).astype(np.float32)

    bev = np.ones((size, size), dtype=np.float32)
    if variant in ("bricks", "chiseled", "polished"):
        yy, xx = np.mgrid[0:size, 0:size]
        if variant == "bricks":
            row = (yy // (size // 4)) % 2
            bx = ((xx + row * (size // 4)) % (size // 2)) / float(size // 2)
            by = (yy % (size // 4)) / float(size // 4)
            bev = np.minimum(np.minimum(smoothstep(0.0, 0.06, bx), smoothstep(1.0, 0.94, bx)),
                             np.minimum(smoothstep(0.0, 0.10, by), smoothstep(1.0, 0.90, by)))
        elif variant == "polished":
            u = np.minimum(xx, size - 1 - xx) / float(size)
            v = np.minimum(yy, size - 1 - yy) / float(size)
            bev = smoothstep(0.0, 0.045, np.minimum(u, v))
            h = 0.50 + 0.22 * (n1 - 0.5) + 0.08 * (n2 - 0.5)
        else:
            u = np.abs((xx / (size - 1)) * 2.0 - 1.0)
            v = np.abs((yy / (size - 1)) * 2.0 - 1.0)
            d = np.maximum(u, v)
            bev = np.where((np.abs(d - 0.84) < 0.04) | (np.abs(d - 0.50) < 0.04), 0.22, 1.0).astype(np.float32)
        h = np.clip(h * (0.28 + 0.72 * bev), 0.0, 1.0).astype(np.float32)

    r = (118.0 + 74.0 * h + 28.0 * cryst) * (0.62 + 0.38 * bev)
    g = (38.0 + 46.0 * h + 10.0 * cryst) * (0.60 + 0.40 * bev)
    b = (38.0 + 44.0 * h + 10.0 * cryst) * (0.60 + 0.40 * bev)
    albedo = np.clip(np.stack([r, g, b], axis=-1), 22, 238).astype(np.uint8)
    normal = height_to_normal(h, strength=4.5 if variant != "polished" else 2.6)
    metal = np.clip(cryst * 0.36, 0.0, 0.40).astype(np.float32)
    rough = np.clip((0.58 if variant != "polished" else 0.30) - 0.24 * cryst + 0.20 * (1.0 - bev), 0.16, 0.86).astype(np.float32)
    mers = pack_mer(metal, np.zeros((size, size), dtype=np.float32), rough, np.full((size, size), 0.06, dtype=np.float32))
    return albedo, mers, normal


def _gen_brittle_ice(stage: int, size: int = 512) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """512x512 ultra-glossy translucent glacial brittle ice with progressive crystal fractures (0..3)."""
    n1 = normalize01(domain_warp_fbm((size, size), period=6, octaves=4, warp_period=5, warp_amp=0.07, seed=9401 + stage))
    frost = normalize01(fbm((size, size), period=24, octaves=4, seed=9402))
    # Sharp ridge fracture network
    c_field = normalize01(domain_warp_fbm((size, size), period=5 + stage * 2, octaves=4, warp_period=6, warp_amp=0.10, seed=9410))
    crack_line = 1.0 - smoothstep(0.0, 0.025 + stage * 0.015, np.abs(c_field - 0.5))
    c_field2 = normalize01(domain_warp_fbm((size, size), period=9 + stage * 3, octaves=3, warp_period=8, warp_amp=0.08, seed=9411))
    crack_line2 = (1.0 - smoothstep(0.0, 0.018 + stage * 0.012, np.abs(c_field2 - 0.5))) * (stage / 3.0)
    cracks = np.clip(crack_line * (stage / 3.0) + crack_line2 * 0.85, 0.0, 1.0)

    h = np.clip(0.58 + 0.22 * n1 + 0.10 * frost - 0.52 * cracks, 0.05, 1.0).astype(np.float32)
    r = 122.0 + 48.0 * n1 + 82.0 * cracks
    g = 164.0 + 46.0 * n1 + 66.0 * cracks
    b = 236.0 + 18.0 * n1 + 16.0 * cracks
    a = np.clip(182.0 + 36.0 * frost + 58.0 * cracks, 165, 250)
    albedo = np.clip(np.stack([r, g, b, a], axis=-1), 0, 255).astype(np.uint8)
    normal = height_to_normal(h, strength=3.4 + stage * 1.4)
    rough = np.clip(0.06 + 0.08 * frost + 0.36 * cracks, 0.04, 0.55).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, np.full((size, size), 0.72, dtype=np.float32))
    return albedo, mers, normal


def _gen_ice_or_snow_bricks(size: int = 512, kind: str = "packed_ice_bricks") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """512x512 glossy packed_ice_bricks / chiseled_packed_ice / sparkling snow_bricks."""
    n1 = normalize01(domain_warp_fbm((size, size), period=8, octaves=4, warp_period=6, warp_amp=0.05, seed=9431 + len(kind)))
    spark = normalize01(fbm((size, size), period=42, octaves=3, seed=9432))
    yy, xx = np.mgrid[0:size, 0:size]
    if kind == "chiseled_packed_ice":
        u = np.abs((xx / (size - 1)) * 2.0 - 1.0)
        v = np.abs((yy / (size - 1)) * 2.0 - 1.0)
        d = np.maximum(u, v)
        bev = np.where((np.abs(d - 0.85) < 0.04) | (np.abs(d - 0.52) < 0.04), 0.22, 1.0).astype(np.float32)
    else:
        rows = 2 if kind == "packed_ice_bricks" else 4
        row_h = size // rows
        row = (yy // row_h) % 2
        bx = ((xx + row * (size // 2)) % size) / float(size) if rows == 2 else ((xx + row * (size // 4)) % (size // 2)) / float(size // 2)
        by = (yy % row_h) / float(row_h)
        bev = np.minimum(np.minimum(smoothstep(0.0, 0.05, bx), smoothstep(1.0, 0.95, bx)),
                         np.minimum(smoothstep(0.0, 0.08, by), smoothstep(1.0, 0.92, by)))

    h = np.clip((0.46 + 0.34 * n1 + 0.16 * spark) * (0.28 + 0.72 * bev), 0.0, 1.0).astype(np.float32)
    if kind == "snow_bricks":
        r = (224.0 + 28.0 * h) * (0.84 + 0.16 * bev)
        g = (236.0 + 18.0 * h) * (0.86 + 0.14 * bev)
        b = (242.0 + 13.0 * h) * (0.88 + 0.12 * bev)
        rough = np.clip(0.58 - 0.22 * smoothstep(0.75, 0.95, spark) + 0.18 * (1.0 - bev), 0.26, 0.84).astype(np.float32)
        sss = np.full((size, size), 0.78, dtype=np.float32)
    else:
        r = (114.0 + 54.0 * h) * (0.68 + 0.32 * bev)
        g = (150.0 + 52.0 * h) * (0.70 + 0.30 * bev)
        b = (222.0 + 32.0 * h) * (0.76 + 0.24 * bev)
        rough = np.clip(0.10 + 0.10 * (1.0 - n1) + 0.26 * (1.0 - bev), 0.08, 0.50).astype(np.float32)
        sss = np.full((size, size), 0.65, dtype=np.float32)

    albedo = np.clip(np.stack([r, g, b], axis=-1), 30, 255).astype(np.uint8)
    normal = height_to_normal(h, strength=4.2)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, sss)
    return albedo, mers, normal


def _gen_calcite_set(size: int = 512, variant: str = "polished_calcite") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """512x512 honed alabaster-marble calcite blocks (pillar, polished, bricks, slab)."""
    vein = normalize01(domain_warp_fbm((size, size), period=6, octaves=5, warp_period=5, warp_amp=0.10, seed=9461 + len(variant)))
    vein_line = 1.0 - smoothstep(0.0, 0.16, np.abs(vein - 0.5))
    micro = normalize01(fbm((size, size), period=32, octaves=3, seed=9462))
    yy, xx = np.mgrid[0:size, 0:size]
    bev = np.ones((size, size), dtype=np.float32)

    if variant == "calcite_pillar_side":
        flutes = 0.5 + 0.5 * np.cos((xx / float(size)) * 8.0 * 2.0 * math.pi)
        cap = np.minimum(smoothstep(0.0, 0.06, yy / float(size)), smoothstep(1.0, 0.94, yy / float(size)))
        bev = (0.45 + 0.55 * flutes) * (0.55 + 0.45 * cap)
    elif variant == "calcite_pillar_top":
        cx = (size - 1) * 0.5
        r_d = np.sqrt(((xx - cx) / (size * 0.5)) ** 2 + ((yy - cx) / (size * 0.5)) ** 2)
        bev = np.where((np.abs(r_d - 0.80) < 0.045) | (np.abs(r_d - 0.46) < 0.04), 0.35, 1.0).astype(np.float32)
    elif variant == "polished_calcite_bricks":
        row = (yy // (size // 4)) % 2
        bx = ((xx + row * (size // 4)) % (size // 2)) / float(size // 2)
        by = (yy % (size // 4)) / float(size // 4)
        bev = np.minimum(np.minimum(smoothstep(0.0, 0.05, bx), smoothstep(1.0, 0.95, bx)),
                         np.minimum(smoothstep(0.0, 0.09, by), smoothstep(1.0, 0.91, by)))
    elif variant == "polished_calcite_slab_side":
        mid = smoothstep(0.015, 0.045, np.abs(yy / float(size) - 0.5))
        cap = np.minimum(smoothstep(0.0, 0.04, yy / float(size)), smoothstep(1.0, 0.96, yy / float(size)))
        bev = mid * cap
    else:
        u = np.minimum(xx, size - 1 - xx) / float(size)
        v = np.minimum(yy, size - 1 - yy) / float(size)
        bev = smoothstep(0.0, 0.035, np.minimum(u, v))

    h = np.clip((0.56 + 0.16 * micro - 0.10 * vein_line) * (0.35 + 0.65 * bev), 0.0, 1.0).astype(np.float32)
    base = (224.0 - 30.0 * vein_line + 12.0 * (micro - 0.5)) * (0.76 + 0.24 * bev)
    albedo = np.clip(np.stack([base, base * 1.00, base * 0.985], axis=-1), 120, 248).astype(np.uint8)
    normal = height_to_normal(h, strength=3.6)
    rough = np.clip(0.32 + 0.14 * vein_line + 0.22 * (1.0 - bev), 0.22, 0.72).astype(np.float32)
    mers = pack_mer(np.zeros((size, size), dtype=np.float32), np.zeros((size, size), dtype=np.float32), rough, np.full((size, size), 0.16, dtype=np.float32))
    return albedo, mers, normal


# ---------------------------------------------------------------------------
# 3. VANILLA-SILHOUETTE-GUIDED HIGH-RES PBR ENGINE (Flora, Spikes, Icicles, UV Blocks, Mobs!)
# ---------------------------------------------------------------------------

def _synthesize_crisp_botanical_plant(
    up_rgb: np.ndarray,
    up_a: np.ndarray,
    seed: int = 9600,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Replace soft 16x16 upscaled shrub/bush blobs (red_shrub, firefly_bush, bush, wildflowers,
    poplar_sapling, etc.) with hundreds of razor-sharp individual pointed botanical leaves & fine
    woody stems guided by Mojang's exact color layout & silhouette!
    """
    th, tw = up_a.shape
    rng = np.random.default_rng(seed)

    # Pre-build 3 crisp veined micro-leaf stamps
    stamps = []
    for k in range(3):
        lsz = max(18, int(tw * (0.095 + 0.025 * k)))
        yy, xx = np.mgrid[0:lsz, 0:lsz].astype(np.float32)
        u = (xx / (lsz - 1)) * 2.0 - 1.0
        v = (yy / (lsz - 1)) * 2.0 - 1.0
        env = np.clip((1.0 - v * v) * (0.85 + 0.22 * v), 0.0, 1.2)
        edge = np.abs(u) / np.maximum(env * (0.50 + 0.08 * (k % 2)), 1e-4)
        mask = smoothstep(1.02, 0.80, edge) * smoothstep(-1.0, -0.84, v) * smoothstep(1.0, 0.82, v)
        midrib = np.exp(-((u / 0.07) ** 2)) * mask
        veins = np.clip((np.sin((v - np.abs(u) * 0.8) * 14.0) - 0.65) / 0.35, 0.0, 1.0) * mask
        dome = (0.35 + 0.45 * np.clip(1.0 - edge * edge, 0.0, 1.0) + 0.18 * midrib + 0.06 * veins) * mask
        shade = np.clip(0.70 + 0.42 * dome + 0.14 * midrib - 0.12 * v, 0.48, 1.24)
        stamps.append((mask.astype(np.float32), dome.astype(np.float32), shade.astype(np.float32)))

    # Collect valid interior anchor coordinates from vanilla silhouette
    ys_valid, xs_valid = np.where(up_a > 0.32)
    if len(ys_valid) < 20:
        return up_rgb.copy(), np.where(up_a > 0.44, 255, 0).astype(np.uint8), (up_a * 0.6).astype(np.float32)

    out_rgb = np.zeros((th, tw, 3), dtype=np.float32)
    out_a = np.zeros((th, tw), dtype=np.float32)
    out_h = np.zeros((th, tw), dtype=np.float32)

    # Subtle crisp woody stems inside lower core so stems/branches anchor the leaf clusters
    core = up_a > 0.62
    stem_n = normalize01(domain_warp_fbm((th, tw), period=(14, 6), octaves=4, warp_period=6, warp_amp=0.05, seed=seed + 3))
    out_rgb[core] = np.clip(up_rgb[core] * (0.58 + 0.30 * stem_n[core, None]), 0.0, 255.0)
    out_a[core] = 1.0
    out_h[core] = 0.22 + 0.18 * stem_n[core]

    # Stamp 240 layered razor-sharp individual leaves back-to-front inside the silhouette!
    n_leaves = min(280, max(160, int(len(ys_valid) * 0.011)))
    for i in range(n_leaves):
        pick = int(rng.integers(0, len(ys_valid)))
        cy, cx = int(ys_valid[pick]), int(xs_valid[pick])
        # Bias leaves outward/upward relative to bottom-center stem root
        dx_c = (cx - tw * 0.5) / max(1.0, tw * 0.5)
        dy_c = (cy - th * 0.92) / max(1.0, th * 0.92)
        base_ang = math.degrees(math.atan2(dx_c, -dy_c))
        ang = base_ang + float(rng.uniform(-42.0, 42.0))

        sm, sh, ss = stamps[int(rng.integers(0, len(stamps)))]
        sc = float(rng.uniform(0.75, 1.32))
        nsz = max(14, int(sm.shape[0] * sc))
        m_arr = np.asarray(Image.fromarray((sm * 255).astype(np.uint8)).resize((nsz, nsz), Image.Resampling.BILINEAR).rotate(ang, expand=True, resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        h_arr = np.asarray(Image.fromarray((sh * 255).astype(np.uint8)).resize((nsz, nsz), Image.Resampling.BILINEAR).rotate(ang, expand=True, resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        s_arr = (np.asarray(Image.fromarray((np.clip(ss / 1.25, 0, 1) * 255).astype(np.uint8)).resize((nsz, nsz), Image.Resampling.BILINEAR).rotate(ang, expand=True, resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0) * 1.25

        bh, bw = m_arr.shape
        y0 = cy - bh // 2
        x0 = cx - bw // 2
        sy0, sy1 = max(0, y0), min(th, y0 + bh)
        sx0, sx1 = max(0, x0), min(tw, x0 + bw)
        if sy1 <= sy0 or sx1 <= sx0:
            continue
        my0, my1 = sy0 - y0, sy1 - y0
        mx0, mx1 = sx0 - x0, sx1 - x0

        m_sub = m_arr[my0:my1, mx0:mx1]
        # Keep leaves tight around Mojang's silhouette (allow slight organic leaf tips poking out!)
        w = (m_sub > 0.44) & (up_a[sy0:sy1, sx0:sx1] > 0.08)
        if not np.any(w):
            continue

        # Back-to-front depth lift + rich organic color variation sampled from vanilla RGB!
        layer_t = i / float(n_leaves)
        col_samp = up_rgb[cy, cx] * float(rng.uniform(0.84, 1.16)) * (0.76 + 0.32 * layer_t)
        s_sub = s_arr[my0:my1, mx0:mx1]
        h_sub = h_arr[my0:my1, mx0:mx1]

        patch = out_rgb[sy0:sy1, sx0:sx1]
        patch[w] = np.clip(col_samp[None, :] * s_sub[w, None], 0.0, 255.0)
        out_rgb[sy0:sy1, sx0:sx1] = patch

        pa = out_a[sy0:sy1, sx0:sx1]
        pa[w] = 1.0
        out_a[sy0:sy1, sx0:sx1] = pa

        ph = out_h[sy0:sy1, sx0:sx1]
        ph[w] = np.clip(0.28 + 0.44 * layer_t + 0.28 * h_sub[w], 0.0, 1.0)
        out_h[sy0:sy1, sx0:sx1] = ph

    return out_rgb, np.where(out_a > 0.5, 255, 0).astype(np.uint8), out_h


def _synthesize_crisp_creaking_heart(
    up_rgb: np.ndarray,
    emissive_mode: str,
    seed: int = 9700,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Razor-sharp 512x512 Creaking Heart: deep grooved charcoal-ash pale-oak bark carved open
    with crisp molten-amber glowing fissures (using vanilla layout as the exact structural guide!).
    """
    th, tw = up_rgb.shape[:2]
    # Crisp vertical grooved pale-oak bark texture
    bark_f = normalize01(domain_warp_fbm((th, tw), period=(26, 6), octaves=5, warp_period=7, warp_amp=0.055, seed=seed))
    bark_r = np.power(np.abs(bark_f * 2.0 - 1.0), 0.72)
    bark_grain = normalize01(fbm((th, tw), period=(64, 16), octaves=4, seed=seed + 1))
    bark_h = np.clip(0.24 + 0.54 * bark_r + 0.22 * bark_grain, 0.0, 1.0).astype(np.float32)

    # Detect warm glowing orange resin zones from vanilla reference
    warm_raw = smoothstep(44.0, 118.0, up_rgb[..., 0] - up_rgb[..., 2]) * smoothstep(118.0, 188.0, up_rgb[..., 0])
    # Carve sharp crystalline fissures inside the warm mask so glow edges look razor-crisp!
    crack_warp = normalize01(domain_warp_fbm((th, tw), period=(18, 14), octaves=5, warp_period=6, warp_amp=0.09, seed=seed + 2))
    vein_tex = normalize01(fbm((th, tw), period=(32, 24), octaves=4, seed=seed + 5))
    warm_sharp = smoothstep(0.32, 0.56, warm_raw + (crack_warp - 0.5) * 0.34)
    core_hot = smoothstep(0.55, 0.92, warm_raw * 0.72 + crack_warp * 0.32 + vein_tex * 0.16)
    char_rim = np.clip(smoothstep(0.10, 0.36, warm_raw) * (1.0 - warm_sharp), 0.0, 1.0)

    # Crisp dark ash pale-oak bark modulated by vanilla brightness
    v_lum = (0.299 * up_rgb[..., 0] + 0.587 * up_rgb[..., 1] + 0.114 * up_rgb[..., 2]) / 255.0
    bark_val = (36.0 + 76.0 * bark_h) * (0.68 + 0.60 * np.clip(v_lum * 1.35, 0.35, 1.12)) * (1.0 - 0.48 * char_rim)
    bark_rgb = np.stack([bark_val * 1.02, bark_val * 1.00, bark_val * 0.96], axis=-1)

    if emissive_mode == "orange_core":
        # Fiery glowing molten amber-orange core with hot gold inner veins!
        molten_r = 186.0 + 69.0 * core_hot
        molten_g = 54.0 + 116.0 * core_hot + 22.0 * vein_tex
        molten_b = 8.0 + 36.0 * np.power(core_hot, 2.0)
        molten_rgb = np.stack([molten_r, molten_g, molten_b], axis=-1)
        rgb_out = bark_rgb * (1.0 - warm_sharp[..., None]) + molten_rgb * warm_sharp[..., None]
        emis = np.clip(warm_sharp * (0.68 + 0.30 * core_hot), 0.0, 0.98).astype(np.float32)
        h_out = np.clip(bark_h * (1.0 - 0.55 * warm_sharp) + 0.22 * core_hot, 0.0, 1.0).astype(np.float32)
    elif emissive_mode == "orange_dormant":
        molten_r = 162.0 + 48.0 * core_hot
        molten_g = 62.0 + 46.0 * core_hot
        molten_b = 14.0 + 18.0 * core_hot
        molten_rgb = np.stack([molten_r, molten_g, molten_b], axis=-1)
        rgb_out = bark_rgb * (1.0 - warm_sharp[..., None]) + molten_rgb * warm_sharp[..., None]
        emis = np.clip(warm_sharp * 0.36, 0.0, 0.40).astype(np.float32)
        h_out = np.clip(bark_h * (1.0 - 0.50 * warm_sharp), 0.0, 1.0).astype(np.float32)
    else:
        rgb_out = bark_rgb
        emis = np.zeros((th, tw), dtype=np.float32)
        h_out = bark_h

    return np.clip(rgb_out, 0.0, 255.0), h_out, emis


def _enhance_vanilla_pbr(
    src_path: Path,
    target_w: int = 256,
    material: str = "plant",
    grayscale_tint: bool = False,
    emissive_mode: str = "none",
    seed: int = 9500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
    """
    Transform a vanilla 16x16/32x32/flipbook texture into a crisp high-resolution 3D PBR set
    preserving exact UV layouts, alpha silhouettes & frame counts while injecting procedural
    botanical micro-leaves (for shrubs/flowers), razor-sharp grooved bark + molten resin cracks
    (for Creaking Heart), fine high-frequency grain, DirectX -Y normals, and physically tuned MERS!
    """
    im = Image.open(src_path).convert("RGBA")
    w0, h0 = im.size
    is_fb = h0 > w0 and (h0 % w0 == 0) and (h0 // w0) >= 2 and ("entity" not in src_path.parts)
    n_frames = (h0 // w0) if is_fb else 1
    tw = target_w
    while is_fb and tw * n_frames > 8192 and tw > 32:
        tw //= 2
    th = tw * n_frames if is_fb else max(16, int(round(tw * (h0 / float(w0)))))
    # Ensure strict POT for non-flipbook entity/UV sheets
    if not is_fb:
        pots = [16, 32, 64, 128, 256, 512, 1024]
        tw = min(pots, key=lambda p: abs(p - tw))
        th = min(pots, key=lambda p: abs(p - th))

    arr0 = np.asarray(im, dtype=np.uint8)
    has_alpha = bool(arr0[..., 3].min() < 250)

    # Upscale RGB smoothly (pre-bleeding transparent edges so zero dark fringes!)
    arr_b = _bleed_transparent_rgb(arr0, passes=4) if has_alpha else arr0
    if is_fb:
        up_rgb = np.empty((th, tw, 3), dtype=np.float32)
        up_a = np.empty((th, tw), dtype=np.float32)
        for fi in range(n_frames):
            f_rgb = Image.fromarray(arr_b[fi * w0 : (fi + 1) * w0, :, :3], mode="RGB").resize((tw, tw), Image.Resampling.BICUBIC)
            f_a = Image.fromarray(arr0[fi * w0 : (fi + 1) * w0, :, 3], mode="L").resize((tw, tw), Image.Resampling.BILINEAR)
            up_rgb[fi * tw : (fi + 1) * tw] = np.asarray(f_rgb, dtype=np.float32)
            up_a[fi * tw : (fi + 1) * tw] = np.asarray(f_a, dtype=np.float32) / 255.0
    else:
        up_rgb = np.asarray(Image.fromarray(arr_b[..., :3], mode="RGB").resize((tw, th), Image.Resampling.BICUBIC), dtype=np.float32)
        up_a = np.asarray(Image.fromarray(arr0[..., 3], mode="L").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    # --- SPECIALIZED RAZOR-SHARP PROCEDURAL SYNTHESIS FOR HERO NEW-BIOME ASSETS ---
    custom_h: Optional[np.ndarray] = None
    custom_emis: Optional[np.ndarray] = None

    if material in ("creaking", "bark") and not is_fb and not has_alpha:
        rgb_out, custom_h, custom_emis = _synthesize_crisp_creaking_heart(up_rgb, emissive_mode, seed=seed)
        a_u8 = np.full((th, tw), 255, dtype=np.uint8)
        n_tex = custom_h
    elif material == "plant" and not is_fb and has_alpha and tw >= 256 and emissive_mode == "none":
        rgb_out, a_u8, custom_h = _synthesize_crisp_botanical_plant(up_rgb, up_a, seed=seed)
        n_tex = custom_h
    else:
        # Organic high-frequency micro-detail aligned to material class!
        if material in ("wood", "bark", "creaking"):
            n_tex = normalize01(domain_warp_fbm((th, tw), period=(max(6, tw // 8), max(4, th // 24)), octaves=5, warp_period=6, warp_amp=0.04, seed=seed))
            detail_amp = 24.0
        elif material in ("ice", "crystal"):
            n_tex = normalize01(domain_warp_fbm((th, tw), period=(12, max(12, 12 * n_frames)), octaves=5, warp_period=6, warp_amp=0.07, seed=seed))
            detail_amp = 20.0
        elif material in ("stone", "sulfur", "mushroom", "resin"):
            n_tex = normalize01(domain_warp_fbm((th, tw), period=(18, max(18, 18 * n_frames)), octaves=5, warp_period=6, warp_amp=0.05, seed=seed))
            detail_amp = 22.0
        elif material == "metal":
            n_tex = normalize01(fbm((th, tw), period=(24, max(24, 24 * n_frames)), octaves=4, seed=seed))
            detail_amp = 15.0
        else:
            n_tex = normalize01(fbm((th, tw), period=(22, max(22, 22 * n_frames)), octaves=4, seed=seed))
            detail_amp = 18.0

        # Gently perturb cutout edge organically on plants/spikes/icicles (removes stair-stepping!)
        if has_alpha and material in ("plant", "spike", "ice", "crystal", "resin"):
            a_soft = np.clip(up_a + (n_tex - 0.5) * 0.18, 0.0, 1.0)
            if material == "ice":
                a_u8 = np.where(a_soft > 0.15, np.clip(a_soft * 225.0, 95, 235), 0).astype(np.uint8)
            else:
                a_u8 = np.where(a_soft > 0.44, 255, 0).astype(np.uint8)
        elif has_alpha:
            a_u8 = np.where(up_a > 0.45, 255, 0).astype(np.uint8)
        else:
            a_u8 = np.full((th, tw), 255, dtype=np.uint8)

        # Unsharp crispness boost on non-flipbook detail blocks (shelf mushrooms, wood doors, spikes, crystals)
        if not is_fb and material in ("mushroom", "wood", "spike", "crystal", "resin", "stone"):
            sharp_im = Image.fromarray(np.clip(up_rgb, 0, 255).astype(np.uint8), mode="RGB").filter(
                ImageFilter.UnsharpMask(radius=2.0, percent=135, threshold=2)
            )
            up_rgb = np.asarray(sharp_im, dtype=np.float32)

        rgb_out = np.clip(up_rgb + (n_tex[..., None] - 0.5) * detail_amp, 0.0, 255.0)

    if grayscale_tint:
        lum_g = np.clip(0.299 * rgb_out[..., 0] + 0.587 * rgb_out[..., 1] + 0.114 * rgb_out[..., 2], 0, 255)
        rgb_out = np.stack([lum_g, lum_g, lum_g], axis=-1)

    if has_alpha:
        albedo = np.concatenate([rgb_out.astype(np.uint8), a_u8[..., None]], axis=-1)
        albedo = _bleed_transparent_rgb(albedo, passes=5)
        if grayscale_tint:
            albedo[..., 1] = albedo[..., 0]
            albedo[..., 2] = albedo[..., 0]
    else:
        albedo = rgb_out.astype(np.uint8)

    # Derive sculpted 3D heightmap from procedural height or luminance + micro-relief
    lum01 = (0.299 * rgb_out[..., 0] + 0.587 * rgb_out[..., 1] + 0.114 * rgb_out[..., 2]) / 255.0
    if custom_h is not None:
        h = custom_h
    else:
        h = np.clip(0.55 * lum01 + 0.30 * n_tex + 0.15 * up_a, 0.0, 1.0).astype(np.float32)

    if is_fb:
        normal = np.empty((th, tw, 3), dtype=np.uint8)
        for fi in range(n_frames):
            normal[fi * tw : (fi + 1) * tw] = height_to_normal(h[fi * tw : (fi + 1) * tw], strength=3.4)
    else:
        n_str = 4.6 if material in ("creaking", "bark", "plant") else (3.8 if material not in ("mob", "metal") else 2.6)
        normal = height_to_normal(h, strength=n_str)

    # Physically accurate MERS channels
    metal = np.zeros((th, tw), dtype=np.float32)
    emis = custom_emis if custom_emis is not None else np.zeros((th, tw), dtype=np.float32)
    sss = np.full((th, tw), 0.04, dtype=np.float32)

    if material == "ice":
        rough = np.clip(0.08 + 0.10 * (1.0 - h), 0.05, 0.24).astype(np.float32)
        sss[:] = 0.72
    elif material == "crystal":
        rough = np.clip(0.10 + 0.12 * (1.0 - h), 0.06, 0.28).astype(np.float32)
        sss[:] = 0.80
    elif material == "resin":
        rough = np.clip(0.18 + 0.16 * (1.0 - h), 0.12, 0.42).astype(np.float32)
        sss[:] = 0.74
    elif material == "plant":
        rough = np.clip(0.56 + 0.18 * (1.0 - h), 0.40, 0.82).astype(np.float32)
        sss[:] = np.where(a_u8 > 128, 0.80, 0.0)
    elif material == "mushroom":
        rough = np.clip(0.62 + 0.18 * (1.0 - h), 0.45, 0.86).astype(np.float32)
        sss[:] = 0.42
    elif material == "metal":
        metal[:] = 0.78
        rough = np.clip(0.28 + 0.20 * (1.0 - h), 0.18, 0.56).astype(np.float32)
    elif material in ("wood", "creaking", "bark"):
        rough = np.clip(0.70 + 0.18 * (1.0 - h), 0.48, 0.90).astype(np.float32)
        if custom_emis is not None:
            rough = np.where(custom_emis > 0.25, 0.18, rough).astype(np.float32)
    else:
        rough = np.clip(0.70 + 0.16 * (1.0 - h), 0.48, 0.90).astype(np.float32)

    # Glowing emissive detection for active glowing biome features (when not already set by custom_emis)
    if custom_emis is None:
        if emissive_mode == "full":
            emis = np.where(a_u8 > 64, 0.98, 0.0).astype(np.float32)
        elif emissive_mode == "firefly":
            emis = np.where((a_u8 > 64) & (lum01 > 0.35), 0.98, 0.0).astype(np.float32)
        elif emissive_mode == "orange_core":
            warm = smoothstep(55.0, 125.0, rgb_out[..., 0] - rgb_out[..., 2]) * smoothstep(120.0, 195.0, rgb_out[..., 0])
            emis = (warm * 0.94).astype(np.float32)
            rough = np.where(warm > 0.3, 0.20, rough).astype(np.float32)
        elif emissive_mode == "orange_dormant":
            warm = smoothstep(50.0, 115.0, rgb_out[..., 0] - rgb_out[..., 2]) * smoothstep(100.0, 175.0, rgb_out[..., 0])
            emis = (warm * 0.34).astype(np.float32)
        elif emissive_mode == "ice_crystal":
            emis = np.where(a_u8 > 64, np.clip(0.45 + 0.42 * lum01, 0.0, 0.88), 0.0).astype(np.float32)
        elif emissive_mode == "sulfur_glow":
            emis = np.where(a_u8 > 64, np.clip(0.30 + 0.55 * lum01, 0.0, 0.85), 0.0).astype(np.float32)

    mers = pack_mer(metal, emis, rough, sss)
    return albedo, mers, normal, is_fb, n_frames


# ---------------------------------------------------------------------------
# 4. MASTER INSTALLER CALLED BY build_1024_3d_realism.py
# ---------------------------------------------------------------------------

def install_new_2025_2026_biome_textures(
    stage_root: Path,
    smooth_sub: Optional[Path] = None,
) -> Dict[str, int]:
    """
    Generate and install FULL 3D PBR texture sets for ALL 2025-2026 Minecraft Bedrock biomes:
      - Dappled Forest (1024x1024 poplar leaves/logs/planks/leaf_litter + 256x256 flora/mushrooms)
      - Spring to Life flora (bush, wildflowers, emissive firefly_bush, cactus_flower, seagrass, etc.)
      - Pale Garden remaining blocks (glowing creaking_heart, eyeblossom, pale_moss, glossy resin)
      - Sulfur Caves (512x512 volcanic sulfur, emissive potent_sulfur, cinnabar, 10 spikes)
      - Ice Caves (512x512 brittle_ice_0..3, glowing ice_crystal, 7 icicles, ice/snow/calcite sets)
      - New 2025-2026 biome mobs (frostbite, sulfur_cube, happy_ghast, copper_golem, nautilus)
    """
    blk = stage_root / "textures/blocks"
    ent = stage_root / "textures/entity"
    sm_blk = (smooth_sub / "textures/blocks") if (smooth_sub and smooth_sub.exists()) else None
    sm_ent = (smooth_sub / "textures/entity") if (smooth_sub and smooth_sub.exists()) else None

    counts = {"hero_1024": 0, "mid_512": 0, "detail_256": 0, "mobs_256": 0}

    # --- A. HERO 1024x1024 DAPPLED FOREST & PALE MOSS ---
    poplar_palettes = {
        "red_poplar_leaves":    [(168, 34, 30), (196, 46, 36), (138, 24, 24), (214, 68, 42), (120, 22, 20)],
        "orange_poplar_leaves": [(208, 86, 20), (228, 108, 24), (176, 62, 16), (240, 134, 34), (154, 48, 14)],
        "yellow_poplar_leaves": [(228, 152, 34), (244, 178, 44), (198, 118, 26), (250, 198, 62), (182, 98, 22)],
    }

    hero_jobs = []
    for idx, (stem, pal) in enumerate(poplar_palettes.items()):
        hero_jobs.append((stem, lambda p=pal, s=9010 + idx * 17: _gen_poplar_leaves(p, s, size=1024, opaque=False)))
        hero_jobs.append((f"{stem}_opaque", lambda p=pal, s=9010 + idx * 17: _gen_poplar_leaves(p, s, size=1024, opaque=True)))

    hero_jobs.extend([
        ("poplar_log_side", lambda: _gen_poplar_log_side(1024)),
        ("poplar_log_top", lambda: _gen_poplar_log_top(1024, stripped=False)),
        ("stripped_poplar_log_side", lambda: _gen_stripped_poplar_side(1024, seed=9121)),
        ("stripped_poplar_side_log", lambda: _gen_stripped_poplar_side(1024, seed=9125)),
        ("stripped_poplar_log_top", lambda: _gen_poplar_log_top(1024, stripped=True)),
        ("poplar_planks", lambda: _gen_poplar_planks(1024)),
        ("leaf_litter", lambda: _gen_leaf_litter_grayscale(1024)),
        ("pale_moss", lambda: _gen_pale_moss(1024)),
    ])

    def _run_hero(job):
        stem, fn = job
        alb, mers, norm = fn()
        _save_pbr_set(blk, stem, alb, mers, norm, smooth_folder=sm_blk, smooth_size=64)

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_run_hero, hero_jobs))
    counts["hero_1024"] = len(hero_jobs)

    # --- B. 512x512 SULFUR CAVES, ICE CAVES & RESIN TERRAIN/BUILDING SETS ---
    mid_jobs = [
        ("resin_block", lambda: _gen_resin_material(512, "block")),
        ("resin_bricks", lambda: _gen_resin_material(512, "bricks")),
        ("chiseled_resin_bricks", lambda: _gen_resin_material(512, "chiseled")),
        ("sulfur", lambda: _gen_sulfur_rock(512, "sulfur")),
        ("potent_sulfur", lambda: _gen_sulfur_rock(512, "potent")),
        ("polished_sulfur", lambda: _gen_sulfur_rock(512, "polished")),
        ("chiseled_sulfur", lambda: _gen_sulfur_rock(512, "chiseled")),
        ("sulfur_bricks", lambda: _gen_sulfur_rock(512, "bricks")),
        ("cinnabar", lambda: _gen_cinnabar_rock(512, "cinnabar")),
        ("polished_cinnabar", lambda: _gen_cinnabar_rock(512, "polished")),
        ("chiseled_cinnabar", lambda: _gen_cinnabar_rock(512, "chiseled")),
        ("cinnabar_bricks", lambda: _gen_cinnabar_rock(512, "bricks")),
        ("brittle_ice_0", lambda: _gen_brittle_ice(0, 512)),
        ("brittle_ice_1", lambda: _gen_brittle_ice(1, 512)),
        ("brittle_ice_2", lambda: _gen_brittle_ice(2, 512)),
        ("brittle_ice_3", lambda: _gen_brittle_ice(3, 512)),
        ("packed_ice_bricks", lambda: _gen_ice_or_snow_bricks(512, "packed_ice_bricks")),
        ("chiseled_packed_ice", lambda: _gen_ice_or_snow_bricks(512, "chiseled_packed_ice")),
        ("snow_bricks", lambda: _gen_ice_or_snow_bricks(512, "snow_bricks")),
        ("calcite_pillar_side", lambda: _gen_calcite_set(512, "calcite_pillar_side")),
        ("calcite_pillar_top", lambda: _gen_calcite_set(512, "calcite_pillar_top")),
        ("polished_calcite", lambda: _gen_calcite_set(512, "polished_calcite")),
        ("polished_calcite_bricks", lambda: _gen_calcite_set(512, "polished_calcite_bricks")),
        ("polished_calcite_slab_side", lambda: _gen_calcite_set(512, "polished_calcite_slab_side")),
    ]

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_run_hero, mid_jobs))
    counts["mid_512"] = len(mid_jobs)

    # --- C. 256x256 SILHOUETTE/UV-PRESERVED NEW BIOME FLORA, SPIKES, ICICLES, HEART & FUNGI ---
    # Tuple: (stem, target_w, material, grayscale_tint, emissive_mode)
    detail_specs = [
        # Dappled Forest flora, mushrooms & wood props
        ("red_shrub", 256, "plant", False, "none"),
        ("shelf_mushroom_small", 256, "mushroom", False, "none"),
        ("shelf_mushroom_large", 256, "mushroom", False, "none"),
        ("poplar_sapling", 256, "plant", False, "none"),
        ("poplar_door_bottom", 256, "wood", False, "none"),
        ("poplar_door_top", 256, "wood", False, "none"),
        ("poplar_trapdoor", 256, "wood", False, "none"),
        ("poplar_shelf", 256, "wood", False, "none"),
        ("straw_bed", 256, "plant", False, "none"),
        # Spring to Life & lush Overworld flora
        ("bush", 256, "plant", True, "none"),
        ("wildflowers", 256, "plant", False, "none"),
        ("wildflowers_stem", 256, "plant", True, "none"),
        ("firefly_bush", 256, "plant", False, "none"),
        ("firefly_bush_firefly", 128, "plant", False, "firefly"),
        ("cactus_flower", 256, "plant", False, "none"),
        ("golden_dandelion", 256, "plant", False, "none"),
        ("azalea_leaves_opaque", 256, "plant", False, "none"),
        ("azalea_leaves_flowers_opaque", 256, "plant", False, "none"),
        ("azalea_plant", 256, "plant", False, "none"),
        ("seagrass", 128, "plant", False, "none"),
        ("seagrass_carried", 256, "plant", False, "none"),
        ("pink_petals_stem", 256, "plant", False, "none"),
        ("spore_blossom_base", 256, "plant", False, "none"),
        # Pale Garden remaining pieces
        ("creaking_heart_side_active", 512, "creaking", False, "orange_core"),
        ("creaking_heart_top_active", 512, "creaking", False, "orange_core"),
        ("creaking_heart_side_dormant", 512, "creaking", False, "orange_dormant"),
        ("creaking_heart_top_dormant", 512, "creaking", False, "orange_dormant"),
        ("creaking_heart_side_inactive", 512, "bark", False, "none"),
        ("creaking_heart_top_inactive", 512, "bark", False, "none"),
        ("eyeblossom_eyes_blooming", 256, "plant", False, "full"),
        ("eyeblossom_stem_blooming", 256, "plant", False, "none"),
        ("pale_moss_carpet_side_base", 256, "plant", False, "none"),
        ("pale_moss_carpet_side_tip", 256, "plant", False, "none"),
        ("pale_oak_shelf", 256, "wood", False, "none"),
        ("resin_clump", 256, "resin", False, "none"),
        # Sulfur Caves spikes (all 10)
        ("sulfur_spike_down_base", 256, "spike", False, "none"),
        ("sulfur_spike_down_frustum", 256, "spike", False, "none"),
        ("sulfur_spike_down_middle", 256, "spike", False, "none"),
        ("sulfur_spike_down_tip", 256, "spike", False, "none"),
        ("sulfur_spike_down_tip_merge", 256, "spike", False, "none"),
        ("sulfur_spike_up_base", 256, "spike", False, "none"),
        ("sulfur_spike_up_frustum", 256, "spike", False, "none"),
        ("sulfur_spike_up_middle", 256, "spike", False, "none"),
        ("sulfur_spike_up_tip", 256, "spike", False, "none"),
        ("sulfur_spike_up_tip_merge", 256, "spike", False, "none"),
        # Ice Caves crystals & icicles (all 8)
        ("ice_crystal", 256, "crystal", False, "ice_crystal"),
        ("icicle_base", 256, "ice", False, "none"),
        ("icicle_frustrum", 256, "ice", False, "none"),
        ("icicle_middle", 256, "ice", False, "none"),
        ("icicle_side", 256, "ice", False, "none"),
        ("icicle_tip", 256, "ice", False, "none"),
        ("icicle_tip_merge", 256, "ice", False, "none"),
        ("icicle_top", 256, "ice", False, "none"),
    ]

    def _run_detail(pair):
        idx, (stem, tw, mat, g_tint, em) = pair
        src = REF_BLOCKS / f"{stem}.png"
        if not src.exists():
            return 0
        alb, mers, norm, is_fb, n_f = _enhance_vanilla_pbr(
            src, target_w=tw, material=mat, grayscale_tint=g_tint, emissive_mode=em, seed=9600 + idx * 13
        )
        _save_pbr_set(
            blk, stem, alb, mers, norm,
            smooth_folder=sm_blk, smooth_size=64, is_flipbook=is_fb, n_frames=n_f,
        )
        return 1

    with ThreadPoolExecutor(max_workers=6) as ex:
        counts["detail_256"] = sum(ex.map(_run_detail, enumerate(detail_specs)))

    # --- D. NEW 2025-2026 BIOME MOBS (Frostbite, Sulfur Cube, Happy Ghast, Copper Golem, Nautilus!) ---
    mob_specs = [
        ("frostbite/frostbite.png", "ice", "none"),
        ("frostbite/frostbite_baby.png", "ice", "none"),
        ("sulfur_cube/sulfur_cube_inner.png", "sulfur", "sulfur_glow"),
        ("sulfur_cube/sulfur_cube_inner_small.png", "sulfur", "sulfur_glow"),
        ("sulfur_cube/sulfur_cube_outer.png", "resin", "none"),
        ("sulfur_cube/sulfur_cube_outer_small.png", "resin", "none"),
        ("sulfur_cube/sulfur_cube_tnt.png", "sulfur", "none"),
        ("happy_ghast/happy_ghast.png", "mob", "none"),
        ("happy_ghast/ghastling.png", "mob", "none"),
        ("happy_ghast/happy_ghast_ropes.png", "wood", "none"),
        ("copper_golem/copper_golem.png", "metal", "none"),
        ("copper_golem/copper_golem_exposed.png", "metal", "none"),
        ("copper_golem/copper_golem_weathered.png", "metal", "none"),
        ("copper_golem/copper_golem_oxidized.png", "metal", "none"),
        ("copper_golem/copper_golem_eyes.png", "crystal", "full"),
        ("copper_golem/copper_golem_eyes_exposed.png", "crystal", "full"),
        ("copper_golem/copper_golem_eyes_weathered.png", "crystal", "full"),
        ("copper_golem/copper_golem_eyes_oxidized.png", "crystal", "full"),
        ("copper_golem/copper_golem_flower.png", "plant", "none"),
        ("nautilus/nautilus.png", "stone", "none"),
        ("nautilus/nautilus_baby.png", "stone", "none"),
        ("nautilus/zombie_nautilus.png", "stone", "none"),
        ("nautilus/zombie_nautilus_coral.png", "plant", "none"),
    ]

    def _run_mob(pair):
        idx, (rel_p, mat, em) = pair
        src = REF_ENTITY / rel_p
        if not src.exists():
            return 0
        alb, mers, norm, _, _ = _enhance_vanilla_pbr(
            src, target_w=256, material=mat, grayscale_tint=False, emissive_mode=em, seed=9800 + idx * 17
        )
        sub_dir = ent / Path(rel_p).parent
        sm_sub_dir = (sm_ent / Path(rel_p).parent) if sm_ent is not None else None
        stem = Path(rel_p).stem
        _save_pbr_set(sub_dir, stem, alb, mers, norm, smooth_folder=sm_sub_dir, smooth_size=64)
        return 1

    with ThreadPoolExecutor(max_workers=6) as ex:
        counts["mobs_256"] = sum(ex.map(_run_mob, enumerate(mob_specs)))

    return counts
