"""
realistic_trees_v44.py — Photorealistic Real-Life 3D Tree Bark & Concentric Growth-Ring Suite (v4.4):

Replaces blocky / legacy tree trunks with genuine real-world botanical 3D PBR bark across ALL 10
Minecraft Bedrock 1.26.70 tree families (20 textures: 10 side trunks @ 1024x1024 + 10 cut-log tops
with concentric annual growth rings @ 512x512):
  1. Oak & Dark Oak (log_oak, log_big_oak): Deeply furrowed interlacing vertical hardwood ridges,
     weathered bark plates, subtle mossy lichen flecks, dark shadowed fissures & realistic knots.
  2. Birch (log_birch): Authentic silvery-white papery peeling bark with horizontal charcoal lenticels
     and warm tan-amber exposed inner bark scars.
  3. Spruce (log_spruce): Scaly reddish-chocolate flaky conifer bark plates with resinous crevices.
  4. Jungle (log_jungle): Deeply ribbed warm olive-brown rainforest bark laced with clinging moss.
  5. Acacia (log_acacia): Weathered silvery-ash coarse dry savanna bark plates.
  6. Cherry / Sakura (cherry_log_side): Smooth satin mahogany-plum cherry bark with horizontal pale
     peach-silver lenticel bands.
  7. Mangrove (mangrove_log_side): Fibrous twisted swamp-weathered reddish-brown bark.
  8. Pale Oak (pale_oak_log_side): Deeply fissured ghostly ash-silver bark with deep obsidian cracks.
  9. Poplar (poplar_log_side): Smooth pale olive-gray bark splitting into dark diamond fissures.
 10. All 10 *_top cut-log faces: Concentric annual growth rings, darker heartwood pith, pale sapwood,
     fine radial medullary rays, natural seasoning splits & thick outer bark collar!

PBR & Android Safety Guarantees:
  - Smooth anti-aliased DirectX -Y 3D Normal Maps (strength=5.4, zero high-frequency Fresnel static!).
  - Clean RGB albedo + RGB MERS (matte weathered bark R=148..208 + natural vertical rain-slick sheen
    channels R=18..34 on exposed outer bark ridges so trees glisten realistically in Vibrant Visuals!).
  - Deletes any stale legacy `*_mer.png` / `*.tga` before writing clean `*_mers.png` + `.texture_set.json`.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter

from generator.core.noise import domain_warp_fbm, fbm, normalize01, smoothstep, voronoi
from generator.core.pbr import height_to_normal, pack_mer


def _save_png(arr: np.ndarray, dst: Path, compress_level: int = 5) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if arr.ndim == 2 else ("RGBA" if arr.shape[2] == 4 else "RGB")
    Image.fromarray(arr, mode=mode).save(dst, format="PNG", compress_level=compress_level)


def _cleanup_and_write_ts(folder: Path, stem: str) -> None:
    for suf in ("_mer.png", ".tga", "_mer.tga", "_mers.tga", "_normal.tga", "_heightmap.png"):
        (folder / f"{stem}{suf}").unlink(missing_ok=True)
    ts = {
        "format_version": "1.21.30",
        "minecraft:texture_set": {
            "color": stem,
            "metalness_emissive_roughness": f"{stem}_mers",
            "normal": f"{stem}_normal",
        },
    }
    (folder / f"{stem}.texture_set.json").write_text(json.dumps(ts, indent=2) + "\n", encoding="utf-8")


def _blur_f(arr: np.ndarray, radius: float) -> np.ndarray:
    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return (
        np.asarray(Image.fromarray(u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)
        / 255.0
    )


def _cavity_ao(height: np.ndarray, radius: float = 6.0, strength: float = 0.52) -> np.ndarray:
    b1 = _blur_f(height, radius * 0.45)
    b2 = _blur_f(height, radius * 1.45)
    cav = np.clip((b1 - height) * 1.55 + (b2 - height) * 1.15, 0.0, 1.0)
    return np.clip(1.0 - cav * strength, 0.34, 1.0)


def _u8_rgb(arr_f: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr_f * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. PHOTOREALISTIC REAL-LIFE 3D TREE BARK SYNTHESIZERS (1024x1024 SEAMLESS!)
# ---------------------------------------------------------------------------

def _make_furrowed_hardwood_bark(
    size: int,
    c_fissure: Tuple[float, float, float],
    c_mid: Tuple[float, float, float],
    c_ridge: Tuple[float, float, float],
    c_lichen: Tuple[float, float, float],
    lichen_amt: float,
    ridge_freq_x: int,
    fissure_depth: float,
    plate_break: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deeply furrowed realistic hardwood/conifer bark (Oak, Dark Oak, Spruce, Jungle, Acacia, Mangrove, Pale Oak, Poplar)."""
    scale = size / 1024.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = yy / float(size)

    # Organic vertical interlacing bark ridges (warped sine-ridge + anisotropic vertical FBM!)
    warp_x = (fbm((size, size), period=(4, 2), octaves=4, seed=seed + 3) - 0.5) * 0.16
    warp_fine = (fbm((size, size), period=(12, 4), octaves=3, seed=seed + 11) - 0.5) * 0.055
    phase1 = (u + warp_x + warp_fine) * ridge_freq_x * 2.0 * math.pi
    phase2 = (u * 1.0 - warp_x * 0.8 + 0.37) * (ridge_freq_x * 2) * 2.0 * math.pi

    # Interlacing braided hardwood ridges (real oak bark forms diamond-like branching furrows!)
    braid_a = 0.5 + 0.5 * np.cos(phase1 + np.sin(v * 2.0 * math.pi * 2.0) * 1.2)
    braid_b = 0.5 + 0.5 * np.cos(phase2 - np.sin(v * 2.0 * math.pi * 3.0) * 0.9)
    ridges = np.maximum(braid_a ** 0.72, braid_b ** 0.95 * 0.84)

    # Vertical fibrous bark grain, fine layered wood-splinter striations & irregular bark flake scales
    vert_fib = normalize01(fbm((size, size), period=(36, 6), octaves=4, seed=seed + 23))
    fine_str = normalize01(fbm((size, size), period=(72, 10), octaves=3, seed=seed + 29))
    plate_vr = voronoi((size, size), cells=(max(5, ridge_freq_x), 5), jitter=0.88, warp_amp=0.12, warp_period=(6, 3), seed=seed + 37)
    cross_crack = smoothstep(0.075, 0.014, plate_vr.edge + (vert_fib - 0.5) * 0.025) * plate_break
    plate_hash = (plate_vr.cell_id * 0.61803398875) % 1.0
    fine_grain = normalize01(fbm((size, size), period=(48, 16), octaves=3, seed=seed + 53))
    broad_var = normalize01(fbm((size, size), period=(5, 4), octaves=3, seed=seed + 71))

    # Organic primary & secondary bark furrows (varied natural depth, zero uniform zebra stripes!)
    fissure = smoothstep(0.40, 0.12, ridges) * fissure_depth * (0.72 + 0.42 * broad_var)
    sub_furrow = smoothstep(0.32, 0.10, vert_fib) * 0.22
    plate_top = smoothstep(0.24, 0.74, ridges)

    # Subtle natural bark knothole (1 organic weathered knot per tile!)
    rng = np.random.default_rng(seed + 101)
    kx = float(rng.uniform(0.24, 0.76))
    ky = float(rng.uniform(0.24, 0.76))
    dxk = ((u - kx + 0.5) % 1.0) - 0.5
    dyk = ((v - ky + 0.5) % 1.0) - 0.5
    rk = np.sqrt((dxk * 1.15) ** 2 + (dyk * 0.78) ** 2)
    knot_rim = np.exp(-(((rk - 0.075) / 0.026) ** 2)) * 0.24
    knot_pit = smoothstep(0.055, 0.018, rk) * 0.42

    height = np.clip(
        0.50
        + 0.26 * plate_top
        + 0.08 * plate_hash
        + 0.13 * vert_fib
        + 0.07 * fine_str
        + 0.04 * fine_grain
        + knot_rim
        - 0.44 * fissure
        - sub_furrow
        - 0.22 * cross_crack
        - knot_pit,
        0.0,
        1.0,
    )
    # Silky anti-aliased smoothing on height so normal map has ZERO frosty micro-static!
    h_sm = _blur_f(height, radius=1.05 * scale)
    ao = _cavity_ao(h_sm, radius=max(4.0, size / 110.0), strength=0.60)

    cf = np.array(c_fissure, dtype=np.float32)
    cm = np.array(c_mid, dtype=np.float32)
    cr = np.array(c_ridge, dtype=np.float32)
    cl = np.array(c_lichen, dtype=np.float32)

    t1 = smoothstep(0.14, 0.50, h_sm)[..., None]
    t2 = smoothstep(0.54, 0.88, h_sm)[..., None]
    rgb = cf * (1.0 - t1) + cm * t1
    rgb = rgb * (1.0 - t2) + cr * t2
    # Rich natural fibrous wood-bark micro-contrast & weathered silvery-tan plate highlights!
    plate_shade = (0.78 + 0.24 * vert_fib + 0.14 * fine_str + 0.12 * plate_hash + 0.10 * broad_var)[..., None]
    rgb = np.clip(rgb * plate_shade * ao[..., None], 0.0, 1.0)
    rgb *= (1.0 - 0.48 * knot_pit[..., None])

    # Authentic subtle moss/lichen patches clinging to vertical crevices & weathered plates
    if lichen_amt > 0.0:
        lich_n = normalize01(domain_warp_fbm((size, size), period=(6, 4), octaves=4, warp_amp=0.16, seed=seed + 131))
        lich_m = smoothstep(0.62 - lichen_amt * 0.16, 0.84, lich_n) * smoothstep(0.20, 0.68, h_sm) * lichen_amt
        rgb = rgb * (1.0 - lich_m[..., None]) + cl * (0.80 + 0.30 * fine_grain[..., None]) * lich_m[..., None]

    norm = height_to_normal(h_sm, strength=5.4, periodic=True)

    # Natural weathered matte bark (R=150..212) + vertical rainwater-runoff wet sheen channels (R=16..34)
    # on exposed outer ridges so trunks look genuinely damp & three-dimensional in rain AND vibrant in sun!
    wet_stream = normalize01(fbm((size, size), period=(10, 2), octaves=3, seed=seed + 173))
    wet_mask = smoothstep(0.52, 0.78, wet_stream * 0.62 + plate_top * 0.46) * (1.0 - fissure * 0.85)
    dry_r = np.clip(154.0 + 56.0 * (1.0 - h_sm) + 18.0 * fissure, 146.0, 218.0)
    wet_r = np.clip(16.0 + 18.0 * (1.0 - plate_top), 14.0, 36.0)
    rough = (dry_r * (1.0 - wet_mask * 0.88) + wet_r * (wet_mask * 0.88)) / 255.0
    mers = pack_mer(0.0, 0.0, rough, shape=(size, size))
    return _u8_rgb(np.clip(rgb, 0.0, 1.0)), mers, norm


def _make_birch_or_cherry_bark(
    size: int,
    is_cherry: bool,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Authentic real-life papery Birch bark (silvery-white peeling sheets + crisp dark charcoal lenticels
    + warm tan exposed bark knots) OR smooth satin Sakura Cherry bark (deep mahogany-plum + pale horizontal lenticels)!
    """
    scale = size / 1024.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = yy / float(size)

    horiz_grain = normalize01(fbm((size, size), period=(4, 24), octaves=4, seed=seed + 7))
    peel_n = normalize01(domain_warp_fbm((size, size), period=(3, 12), octaves=4, warp_amp=0.14, seed=seed + 19))
    fine = normalize01(fbm((size, size), period=(18, 36), octaves=3, seed=seed + 31))

    # Crisp organic horizontal lenticels (natural gas-exchange slits unique to Birch & Cherry!)
    lent_mask = np.zeros((size, size), dtype=np.float32)
    scar_mask = np.zeros((size, size), dtype=np.float32)
    rng = np.random.default_rng(seed + 41)

    n_lent = 120 if not is_cherry else 95
    for _ in range(n_lent):
        cx = float(rng.uniform(0.0, 1.0))
        cy = float(rng.uniform(0.0, 1.0))
        lx = float(rng.uniform(0.032, 0.135))
        ly = float(rng.uniform(0.0045, 0.0115))
        dx = ((u - cx + 0.5) % 1.0) - 0.5
        dy = ((v - cy + 0.5) % 1.0) - 0.5
        # Subtle organic bow
        dy_c = dy + 0.004 * np.sin(dx * 28.0)
        d = np.sqrt((dx / lx) ** 2 + (dy_c / ly) ** 2)
        m = smoothstep(1.05, 0.42, d)
        lent_mask = np.maximum(lent_mask, m)

    # Larger weathered dark bark diamond scars / peeling knots on Birch
    if not is_cherry:
        for _ in range(14):
            cx = float(rng.uniform(0.0, 1.0))
            cy = float(rng.uniform(0.0, 1.0))
            lx = float(rng.uniform(0.055, 0.16))
            ly = float(rng.uniform(0.018, 0.044))
            dx = ((u - cx + 0.5) % 1.0) - 0.5
            dy = ((v - cy + 0.5) % 1.0) - 0.5
            d = np.sqrt((dx / lx) ** 2 + (dy / ly) ** 2) + (fine - 0.5) * 0.25
            scar_mask = np.maximum(scar_mask, smoothstep(1.0, 0.48, d))

    peel_lip = smoothstep(0.68, 0.78, peel_n) * (1.0 - smoothstep(0.79, 0.90, peel_n))

    if not is_cherry:
        # Real Birch: creamy-white paper bark, warm pearl-gray shadows, dark charcoal lenticels & tan-brown knots!
        height = np.clip(
            0.66 + 0.12 * horiz_grain + 0.12 * peel_lip + 0.05 * fine - 0.26 * lent_mask - 0.36 * scar_mask,
            0.0,
            1.0,
        )
        h_sm = _blur_f(height, radius=1.05 * scale)
        ao = _cavity_ao(h_sm, radius=max(4.0, size / 120.0), strength=0.45)

        c_white = np.array([0.86, 0.85, 0.81], dtype=np.float32)
        c_cream = np.array([0.74, 0.71, 0.65], dtype=np.float32)
        c_tan = np.array([0.52, 0.39, 0.26], dtype=np.float32)
        c_char = np.array([0.13, 0.12, 0.12], dtype=np.float32)

        t_paper = smoothstep(0.28, 0.78, horiz_grain * 0.6 + peel_n * 0.4)[..., None]
        rgb = c_cream * (1.0 - t_paper) + c_white * t_paper
        # Warm inner papery tan peeking along peel lips & scar rims
        tan_ring = np.clip(peel_lip * 0.65 + scar_mask * (1.0 - smoothstep(0.45, 0.85, scar_mask)) * 0.9, 0.0, 1.0)
        rgb = rgb * (1.0 - tan_ring[..., None]) + c_tan * tan_ring[..., None]
        dark_mark = np.clip(np.maximum(lent_mask * 0.88, smoothstep(0.35, 0.78, scar_mask) * 0.95), 0.0, 1.0)
        rgb = rgb * (1.0 - dark_mark[..., None]) + c_char * dark_mark[..., None]
        rgb *= (0.90 + 0.14 * fine[..., None]) * ao[..., None]
    else:
        # Real Sakura Cherry: silky dark mahogany-plum bark with pale rosy-cinnamon horizontal lenticels!
        height = np.clip(
            0.62 + 0.14 * horiz_grain + 0.10 * peel_lip + 0.06 * fine + 0.12 * lent_mask,
            0.0,
            1.0,
        )
        h_sm = _blur_f(height, radius=1.05 * scale)
        ao = _cavity_ao(h_sm, radius=max(4.0, size / 120.0), strength=0.48)

        c_deep = np.array([0.16, 0.10, 0.12], dtype=np.float32)
        c_mid = np.array([0.28, 0.18, 0.21], dtype=np.float32)
        c_lent = np.array([0.56, 0.38, 0.40], dtype=np.float32)

        t_b = smoothstep(0.25, 0.80, horiz_grain * 0.55 + peel_n * 0.45)[..., None]
        rgb = c_deep * (1.0 - t_b) + c_mid * t_b
        rgb = rgb * (1.0 - lent_mask[..., None] * 0.75) + c_lent * (lent_mask[..., None] * 0.75)
        rgb *= (0.88 + 0.18 * fine[..., None]) * ao[..., None]

    norm = height_to_normal(h_sm, strength=4.8, periodic=True)

    # Smooth satin papery bark (R=118..178) + subtle vertical wet rain-gloss channels (R=16..30)
    wet_stream = normalize01(fbm((size, size), period=(10, 2), octaves=3, seed=seed + 199))
    wet_mask = smoothstep(0.50, 0.78, wet_stream) * (1.0 - scar_mask * 0.7)
    dry_r = np.clip((118.0 if is_cherry else 134.0) + 52.0 * (1.0 - h_sm) + 32.0 * scar_mask, 110.0, 204.0)
    wet_r = np.clip(16.0 + 16.0 * (1.0 - h_sm), 14.0, 34.0)
    rough = (dry_r * (1.0 - wet_mask * 0.86) + wet_r * (wet_mask * 0.86)) / 255.0
    mers = pack_mer(0.0, 0.0, rough, shape=(size, size))
    return _u8_rgb(np.clip(rgb, 0.0, 1.0)), mers, norm


# ---------------------------------------------------------------------------
# 2. CONCENTRIC ANNUAL GROWTH-RING CUT-LOG TOPS (512x512!)
# ---------------------------------------------------------------------------

def _make_log_top_rings(
    size: int,
    c_heart: Tuple[float, float, float],
    c_sap: Tuple[float, float, float],
    c_bark: Tuple[float, float, float],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Authentic cut tree-stump cross section with annual growth rings, radial rays, seasoning checks & bark collar!"""
    scale = size / 512.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = (xx / float(size - 1) - 0.5) * 2.0
    dy = (yy / float(size - 1) - 0.5) * 2.0
    ang = np.arctan2(dy, dx)
    r_raw = np.sqrt(dx * dx + dy * dy)
    # Match square Minecraft log block silhouette smoothly near outer bark collar
    r_sq = np.maximum(np.abs(dx), np.abs(dy))

    wobble = (fbm((size, size), period=4, octaves=4, seed=seed + 5) - 0.5) * 0.14
    fine = normalize01(fbm((size, size), period=20, octaves=3, seed=seed + 17))
    r_org = r_raw + wobble

    # Concentric annual growth rings (sharp spring/winter wood contrast!)
    ring_ph = r_org * 11.5 * 2.0 * math.pi
    ring_val = 0.5 + 0.5 * np.sin(ring_ph)
    ring_dark = smoothstep(0.65, 0.95, ring_val)

    # Subtle radial medullary rays & 3 natural drying cracks radiating from pith
    rays = 0.5 + 0.5 * np.sin(ang * 42.0 + wobble * 12.0)
    crack_mask = np.zeros_like(r_raw)
    rng = np.random.default_rng(seed + 43)
    for _ in range(3):
        a0 = float(rng.uniform(-math.pi, math.pi))
        da = np.abs(((ang - a0 + math.pi) % (2.0 * math.pi)) - math.pi)
        crack_l = float(rng.uniform(0.32, 0.68))
        cm = smoothstep(0.032, 0.008, da * (r_raw + 0.15)) * smoothstep(crack_l, 0.08, r_raw)
        crack_mask = np.maximum(crack_mask, cm)

    # Outer rough bark collar along the square block perimeter
    bark_collar = smoothstep(0.76, 0.85, r_sq + wobble * 0.35)
    heart_to_sap = smoothstep(0.24, 0.64, r_org)

    height = np.clip(
        (1.0 - bark_collar) * (0.62 - 0.12 * ring_dark + 0.06 * rays + 0.05 * fine - 0.36 * crack_mask)
        + bark_collar * (0.50 + 0.30 * fine - 0.20 * (1.0 - rays)),
        0.0,
        1.0,
    )
    h_sm = _blur_f(height, radius=0.95 * scale)
    ao = _cavity_ao(h_sm, radius=max(3.5, size / 96.0), strength=0.48)

    ch = np.array(c_heart, dtype=np.float32)
    cs = np.array(c_sap, dtype=np.float32)
    cb = np.array(c_bark, dtype=np.float32)

    wood_col = ch * (1.0 - heart_to_sap[..., None]) + cs * heart_to_sap[..., None]
    wood_col *= (1.0 - 0.28 * ring_dark[..., None]) * (0.92 + 0.14 * rays[..., None])
    wood_col *= (1.0 - 0.58 * crack_mask[..., None])
    bark_col = cb * (0.76 + 0.38 * fine[..., None])
    rgb = (wood_col * (1.0 - bark_collar[..., None]) + bark_col * bark_collar[..., None]) * ao[..., None]

    norm = height_to_normal(h_sm, strength=4.8, periodic=True)
    # Slightly glossy damp cut wood surface + pooled rainwater sheen (R=16..38 on damp center vs R=135..195 bark)
    wet_pool = smoothstep(0.45, 0.75, fine * 0.55 + (1.0 - bark_collar) * 0.55) * (1.0 - crack_mask)
    dry_r = np.clip(124.0 * (1.0 - bark_collar) + 178.0 * bark_collar + 28.0 * crack_mask, 110.0, 214.0)
    wet_r = np.clip(14.0 + 18.0 * bark_collar, 12.0, 36.0)
    rough = (dry_r * (1.0 - wet_pool * 0.78) + wet_r * (wet_pool * 0.78)) / 255.0
    mers = pack_mer(0.0, 0.0, rough, shape=(size, size))
    return _u8_rgb(np.clip(rgb, 0.0, 1.0)), mers, norm


# ---------------------------------------------------------------------------
# 3. MASTER v4.4 REAL-LIFE TREE BARK INSTALLER
# ---------------------------------------------------------------------------

def install_realistic_trees_v44(stage_root: Path) -> Dict[str, int]:
    """
    Synthesize and install ALL 10 real-life 3D PBR tree bark families (10 sides @ 1024x1024 +
    10 concentric growth-ring tops @ 512x512 = 20 full PBR texture sets!) into `stage_root/textures/blocks/`.
    """
    blk = stage_root / "textures/blocks"
    blk.mkdir(parents=True, exist_ok=True)

    # Side bark jobs: (stem, generator_fn)
    jobs: List[Tuple[str, object]] = [
        ("log_oak", lambda: _make_furrowed_hardwood_bark(
            1024, (0.14, 0.10, 0.07), (0.31, 0.23, 0.15), (0.47, 0.37, 0.26), (0.34, 0.38, 0.25),
            lichen_amt=0.22, ridge_freq_x=11, fissure_depth=0.92, plate_break=0.55, seed=4411)),
        ("log_big_oak", lambda: _make_furrowed_hardwood_bark(
            1024, (0.09, 0.06, 0.045), (0.20, 0.14, 0.095), (0.32, 0.23, 0.16), (0.22, 0.26, 0.16),
            lichen_amt=0.18, ridge_freq_x=12, fissure_depth=0.98, plate_break=0.65, seed=4412)),
        ("log_birch", lambda: _make_birch_or_cherry_bark(1024, is_cherry=False, seed=4413)),
        ("log_spruce", lambda: _make_furrowed_hardwood_bark(
            1024, (0.10, 0.06, 0.045), (0.24, 0.14, 0.095), (0.38, 0.22, 0.14), (0.26, 0.30, 0.20),
            lichen_amt=0.14, ridge_freq_x=13, fissure_depth=0.82, plate_break=0.92, seed=4414)),
        ("log_jungle", lambda: _make_furrowed_hardwood_bark(
            1024, (0.13, 0.11, 0.075), (0.29, 0.24, 0.16), (0.44, 0.37, 0.24), (0.22, 0.42, 0.15),
            lichen_amt=0.52, ridge_freq_x=10, fissure_depth=0.85, plate_break=0.45, seed=4415)),
        ("log_acacia", lambda: _make_furrowed_hardwood_bark(
            1024, (0.17, 0.16, 0.15), (0.37, 0.35, 0.32), (0.54, 0.52, 0.47), (0.44, 0.42, 0.34),
            lichen_amt=0.12, ridge_freq_x=9, fissure_depth=0.88, plate_break=0.72, seed=4416)),
        ("cherry_log_side", lambda: _make_birch_or_cherry_bark(1024, is_cherry=True, seed=4417)),
        ("mangrove_log_side", lambda: _make_furrowed_hardwood_bark(
            1024, (0.14, 0.08, 0.06), (0.30, 0.19, 0.14), (0.43, 0.29, 0.22), (0.24, 0.36, 0.18),
            lichen_amt=0.30, ridge_freq_x=14, fissure_depth=0.90, plate_break=0.58, seed=4418)),
        ("pale_oak_log_side", lambda: _make_furrowed_hardwood_bark(
            1024, (0.14, 0.14, 0.16), (0.36, 0.36, 0.38), (0.56, 0.56, 0.58), (0.46, 0.48, 0.47),
            lichen_amt=0.15, ridge_freq_x=11, fissure_depth=0.96, plate_break=0.68, seed=4419)),
        ("poplar_log_side", lambda: _make_furrowed_hardwood_bark(
            1024, (0.15, 0.14, 0.12), (0.38, 0.37, 0.33), (0.58, 0.56, 0.50), (0.36, 0.40, 0.28),
            lichen_amt=0.20, ridge_freq_x=10, fissure_depth=0.80, plate_break=0.62, seed=4420)),
        # Concentric growth-ring cut-log tops (512x512!)
        ("log_oak_top",       lambda: _make_log_top_rings(512, (0.52, 0.39, 0.23), (0.76, 0.62, 0.41), (0.28, 0.20, 0.13), 4431)),
        ("log_big_oak_top",   lambda: _make_log_top_rings(512, (0.32, 0.21, 0.13), (0.52, 0.36, 0.22), (0.18, 0.12, 0.08), 4432)),
        ("log_birch_top",     lambda: _make_log_top_rings(512, (0.64, 0.54, 0.38), (0.86, 0.79, 0.62), (0.80, 0.79, 0.75), 4433)),
        ("log_spruce_top",    lambda: _make_log_top_rings(512, (0.42, 0.27, 0.15), (0.66, 0.48, 0.30), (0.22, 0.13, 0.08), 4434)),
        ("log_jungle_top",    lambda: _make_log_top_rings(512, (0.56, 0.39, 0.24), (0.78, 0.59, 0.40), (0.26, 0.22, 0.14), 4435)),
        ("log_acacia_top",    lambda: _make_log_top_rings(512, (0.62, 0.32, 0.18), (0.80, 0.48, 0.28), (0.36, 0.34, 0.31), 4436)),
        ("cherry_log_top",    lambda: _make_log_top_rings(512, (0.68, 0.42, 0.44), (0.90, 0.70, 0.70), (0.24, 0.15, 0.18), 4437)),
        ("mangrove_log_top",  lambda: _make_log_top_rings(512, (0.48, 0.18, 0.16), (0.68, 0.30, 0.26), (0.28, 0.18, 0.13), 4438)),
        ("pale_oak_log_top",  lambda: _make_log_top_rings(512, (0.68, 0.66, 0.64), (0.86, 0.84, 0.82), (0.34, 0.34, 0.36), 4439)),
        ("poplar_log_top",    lambda: _make_log_top_rings(512, (0.62, 0.52, 0.34), (0.84, 0.75, 0.54), (0.36, 0.35, 0.31), 4440)),
    ]

    def _run(item: Tuple[str, object]) -> int:
        stem, fn = item
        alb, mers, norm = fn()
        _save_png(alb, blk / f"{stem}.png")
        _save_png(mers[..., :3], blk / f"{stem}_mers.png")
        _save_png(norm, blk / f"{stem}_normal.png")
        _cleanup_and_write_ts(blk, stem)
        return 1

    with ThreadPoolExecutor(max_workers=6) as ex:
        done = sum(ex.map(_run, jobs))

    return {
        "realistic_tree_logs_installed": done,
        "side_trunks_1024": 10,
        "growth_ring_tops_512": 10,
    }
