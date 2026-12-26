"""
hostile.py - Illustrated-HD PBR Texture Synthesizer for ALL 50 Hostile & Boss Mob
Texture Sets in the Minecraft Bedrock "Vibrant Ultra" Resource Pack.

Covers all 30 hostile & boss mob families (50 textures total, verified against
ref/vanilla_inventory.json["workers"]["mobs_hostile"]):
  - Overworld Undead & Classic: Zombie, Husk, Drowned, Skeleton, Stray (+overlay),
    Bogged (+clothes), Creeper (+armor), Spider, Cave Spider, Enderman, Witch
    (64x128 -> 514x1028), Slime (translucent gel), Phantom.
  - Illagers, Ocean & Deep Dark: Pillager, Vindicator, Evoker, Ravager, Guardian,
    Elder Guardian, Guardian Beam, Warden (+ all 6 bioluminescent/heart/tendril/
    ears/pulsating_spots layers), Breeze (+eyes), Creaking (+eyes).
  - Nether Hostiles: Blaze, Ghast & Ghast Shooting (128x64 -> 1028x514, exact
    alpha=0 fullbright eyes/mouth), Magma Cube v2 & v1, Piglin, Piglin Brute,
    Zombified Piglin, Hoglin, Zoglin, Wither Skeleton.
  - Bosses (Crown Jewels): Ender Dragon (+ dragon_exploding dissolve), Wither
    (+ wither_invulnerable + wither_armor_blue).

Engine-safety guarantees (Bedrock 1.21.120+ / Vibrant Visuals):
  - 100% UV-preserving alignment guided by read-only Mojang vanilla PNG/TGA +
    official Mojang vanilla *_mers semantic maps.
  - Channel-independent RGBA & MERS subpack resizing (NEVER uses Pillow RGBA
    premultiplied resize which wipes MERS RGB when S=0 or corrupts low-alpha
    emissive eyes like alpha=3 spider/enderman or alpha=0 ghast_shooting).
  - DirectX (-Y green-down) unit-normalized tangent-space normals with EDT height
    bleeding across UV island edges so cube borders never show dark normal seams.
  - Strict Metalness vs Subsurface mutual exclusion enforced at Ultra, Vibrant,
    and Performance resolutions.
  - Exact target dimensions from ref/vanilla_inventory.json across root Ultra,
    subpacks/vibrant/, and subpacks/performance/ (omitting normal maps in
    subpacks/performance/).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from generator.core import noise as ngen
from generator.core import pbr


PACK_ROOT = Path("/home/antigravity/vibrant_ultra_pack/pack")
REF_ROOT = Path("/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack")
INVENTORY_PATH = Path("/home/antigravity/vibrant_ultra_pack/ref/vanilla_inventory.json")


# ---------------------------------------------------------------------------
# Deterministic Seed & Safe Channel / Mask Utilities
# ---------------------------------------------------------------------------

def stable_seed(name: str) -> int:
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def rgb_to_hsv_f32(rgb_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0, 255] -> (H in [0, 1), S in [0, 1], V in [0, 1])."""
    r = rgb_f[..., 0] / 255.0
    g = rgb_f[..., 1] / 255.0
    b = rgb_f[..., 2] / 255.0
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax, dtype=np.float32)
    nz = delta > 1e-5
    rm = nz & (cmax == r)
    gm = nz & (cmax == g) & (~rm)
    bm = nz & (~rm) & (~gm)
    h[rm] = ((g[rm] - b[rm]) / delta[rm]) % 6.0
    h[gm] = ((b[gm] - r[gm]) / delta[gm]) + 2.0
    h[bm] = ((r[bm] - g[bm]) / delta[bm]) + 4.0
    h = (h / 6.0).astype(np.float32)

    s = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0).astype(np.float32)
    v = cmax.astype(np.float32)
    return h, s, v


def rgb_luma(rgb_f: np.ndarray) -> np.ndarray:
    """Relative luminance in [0, 1] from float32 RGB in [0, 255]."""
    return (
        0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]
    ).astype(np.float32) / 255.0


def bleed_rgb_outside_mask(rgb: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Fill RGB outside `valid_mask` from nearest valid pixel (EDT, zero halos)."""
    empty = ~valid_mask
    if not np.any(empty) or np.all(empty):
        return rgb.copy()
    _, idx = ndimage.distance_transform_edt(empty, return_indices=True)
    out = rgb.copy()
    out[empty] = rgb[idx[0][empty], idx[1][empty]]
    return out


def bleed_scalar_outside_mask(field: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Fill scalar float32 outside `valid_mask` from nearest valid pixel (prevents UV seam cliffs)."""
    empty = ~valid_mask
    if not np.any(empty) or np.all(empty):
        return field.copy()
    _, idx = ndimage.distance_transform_edt(empty, return_indices=True)
    out = field.copy()
    out[empty] = field[idx[0][empty], idx[1][empty]]
    return out


def resize_u8_channel(arr: np.ndarray, tw: int, th: int, resample: Image.Resampling) -> np.ndarray:
    """Resize a single 2D uint8 channel cleanly."""
    if arr.shape == (th, tw):
        return arr.copy()
    return np.asarray(Image.fromarray(arr, mode="L").resize((tw, th), resample), dtype=np.uint8)


def resize_f32_mask(mask: np.ndarray, tw: int, th: int, smooth_sigma: float = 0.0) -> np.ndarray:
    """Resize a [0, 1] float32 or bool vanilla mask to (th, tw) float32."""
    u8 = np.clip(np.rint(np.asarray(mask, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    resample = Image.Resampling.BILINEAR if smooth_sigma > 0.0 else Image.Resampling.NEAREST
    up = np.asarray(Image.fromarray(u8, mode="L").resize((tw, th), resample), dtype=np.float32) / 255.0
    if smooth_sigma > 0.0:
        up = ndimage.gaussian_filter(up, sigma=smooth_sigma)
    return np.clip(up, 0.0, 1.0).astype(np.float32)


def detect_border_white_margin(rgba: np.ndarray) -> np.ndarray:
    """
    Detect unused solid-white (255,255,255,255) TGA background blocks (>=8 vanilla
    pixels) used by vanilla spider, cave_spider, phantom, and drowned.
    Never touches small 1-4px teeth/eye highlights inside active UV islands.
    """
    is_white = (
        (rgba[..., 3] >= 250)
        & (rgba[..., 0] >= 254)
        & (rgba[..., 1] >= 254)
        & (rgba[..., 2] >= 254)
    )
    if not np.any(is_white):
        return np.zeros(rgba.shape[:2], dtype=bool)
    lbl, n = ndimage.label(is_white)
    if n == 0:
        return np.zeros(rgba.shape[:2], dtype=bool)
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    keep = np.where(counts >= 8)[0]
    if keep.size == 0:
        return np.zeros(rgba.shape[:2], dtype=bool)
    return np.isin(lbl, keep)


# ---------------------------------------------------------------------------
# Vanilla Guide & Semantic Context Loader
# ---------------------------------------------------------------------------

@dataclass
class MobContext:
    """All read-only vanilla UV, color, alpha, and Mojang MERS semantic guides for one mob."""

    entry: dict
    mob_id: str
    family: str
    variant: str
    pbr_mode: str              # "mer" or "mers"
    alpha_semantics: str
    th: int                    # Ultra target height
    tw: int                    # Ultra target width
    vh: int                    # Vanilla height
    vw: int                    # Vanilla width
    seed: int

    # Vanilla grid arrays (vh, vw)
    van_rgba: np.ndarray       # uint8 (vh, vw, 4)
    van_rgb: np.ndarray        # uint8 (vh, vw, 3)
    van_alpha: np.ndarray      # uint8 (vh, vw)
    van_active: np.ndarray     # bool  (vh, vw) — pixels belonging to valid UV content
    van_margin: np.ndarray     # bool  (vh, vw) — unused white TGA margins (if any)
    van_mers: np.ndarray       # uint8 (vh, vw, 4) — official Mojang vanilla MERS guide

    # HD grid arrays (th, tw)
    base_rgb: np.ndarray       # float32 (th, tw, 3) in [0, 255] edge-preserving illustrated base
    nearest_rgb: np.ndarray    # float32 (th, tw, 3) in [0, 255] crisp vanilla boxes
    alpha_u8: np.ndarray       # uint8 (th, tw) exact UV-safe alpha
    active_hd: np.ndarray      # bool  (th, tw) valid UV pixels at Ultra res
    margin_hd: np.ndarray      # bool  (th, tw) unused white TGA margin at Ultra res
    edge_dist: np.ndarray      # float32 (th, tw) normalized distance inside UV islands
    smooth_alpha: bool         # True for dragon_exploding & warden_bioluminescent_layer
    preserve_zero_alpha_rgb: bool  # True for ghast_shooting (alpha=0 is glowing red eyes/mouth!)

    # Upscaled Mojang MERS semantic channels in [0, 1] float32 (th, tw)
    van_met_hd: np.ndarray
    van_emi_hd: np.ndarray
    van_rgh_hd: np.ndarray
    van_sub_hd: np.ndarray

    # Convenience HD color decompositions of nearest_rgb (exact vanilla semantic regions!)
    h_van: np.ndarray
    s_van: np.ndarray
    v_van: np.ndarray
    luma_hd: np.ndarray

    def period(self, base_cells: int) -> Tuple[int, int]:
        """Return aspect-ratio-correct periodic noise counts (px, py) for (th, tw)."""
        if self.tw >= self.th:
            px = max(2, int(round(base_cells)))
            py = max(2, int(round(base_cells * (self.th / float(self.tw)))))
        else:
            py = max(2, int(round(base_cells)))
            px = max(2, int(round(base_cells * (self.tw / float(self.th)))))
        return (px, py)

    def map_van_mask(self, van_mask: np.ndarray, smooth_px: float = 0.0) -> np.ndarray:
        """Map a vanilla boolean/float mask to HD (th, tw) clipped cleanly to active_hd."""
        m = resize_f32_mask(van_mask, self.tw, self.th, smooth_sigma=smooth_px)
        return (m * self.active_hd.astype(np.float32)).astype(np.float32)

    def uv_box(self, x0: int, y0: int, x1: int, y1: int, smooth_px: float = 0.0) -> np.ndarray:
        """Create an HD mask for vanilla pixel box [x0:x1, y0:y1] (exclusive end)."""
        m = np.zeros((self.vh, self.vw), dtype=np.float32)
        m[max(0, y0):min(self.vh, y1), max(0, x0):min(self.vw, x1)] = 1.0
        return self.map_van_mask(m, smooth_px=smooth_px)


def _load_vanilla_mers(entry: dict, vh: int, vw: int) -> np.ndarray:
    """Load official Mojang *_mers.{tga,png} reference if available, else neutral default."""
    pack_rel = entry["pack_path"]
    ts_path = REF_ROOT / f"{pack_rel}.texture_set.json"
    if ts_path.exists():
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        mts = ts.get("minecraft:texture_set", {})
        mers_ref = mts.get("metalness_emissive_roughness_subsurface") or mts.get("metalness_emissive_roughness")
        if isinstance(mers_ref, str):
            for ext in (".tga", ".png"):
                cand = ts_path.parent / f"{mers_ref}{ext}"
                if cand.exists():
                    arr = np.asarray(Image.open(cand).convert("RGBA"), dtype=np.uint8)
                    if arr.shape[:2] != (vh, vw):
                        # Channel-independent nearest resize
                        ch = [resize_u8_channel(arr[..., c], vw, vh, Image.Resampling.NEAREST) for c in range(4)]
                        arr = np.stack(ch, axis=-1)
                    return arr
    out = np.zeros((vh, vw, 4), dtype=np.uint8)
    out[..., 2] = 200
    return out


def _build_edge_preserving_base(
    van_rgb: np.ndarray,
    valid_van: np.ndarray,
    th: int,
    tw: int,
    sharpness_gain: float = 0.80,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Upscale vanilla RGB to (th, tw) preserving razor-sharp eyes/mouths/buckles while
    keeping continuous skin/cloth/bone/scale surfaces silky smooth with zero blocky pixels.
    """
    bled = bleed_rgb_outside_mask(van_rgb, valid_van)
    img_rgb = Image.fromarray(bled, mode="RGB")
    nearest = np.asarray(img_rgb.resize((tw, th), Image.Resampling.NEAREST), dtype=np.float32)
    bicubic = np.asarray(img_rgb.resize((tw, th), Image.Resampling.BICUBIC), dtype=np.float32)

    # Compute max RGB step to adjacent active vanilla pixels
    rf = bled.astype(np.float32) / 255.0
    grad = np.zeros(rf.shape[:2], dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.roll(np.roll(rf, dy, axis=0), dx, axis=1)
        valid_nb = np.roll(np.roll(valid_van, dy, axis=0), dx, axis=1)
        # Zero out wrap-around border comparisons
        if dy == -1:
            valid_nb[-1, :] = False
        elif dy == 1:
            valid_nb[0, :] = False
        if dx == -1:
            valid_nb[:, -1] = False
        elif dx == 1:
            valid_nb[:, 0] = False
        diff = np.linalg.norm(rf - shifted, axis=-1)
        grad = np.where(valid_nb, np.maximum(grad, diff), grad)

    sharp_van = ngen.smoothstep(0.18, 0.38, grad)
    # Dilate sharp boundary 1px on vanilla grid only lightly via bilinear upscale
    sharp_hd = resize_f32_mask(sharp_van, tw, th, smooth_sigma=max(0.8, min(th, tw) / 512.0))
    w_sharp = np.clip(sharp_hd * sharpness_gain, 0.0, 0.90)[..., None]

    base = bicubic * (1.0 - w_sharp) + nearest * w_sharp
    return np.clip(base, 0.0, 255.0).astype(np.float32), nearest


def load_mob_context(entry: dict) -> MobContext:
    mob_id = entry["id"]
    family = entry["mob_family"]
    variant = entry["variant"]
    pbr_mode = entry["pbr_mode"]
    alpha_sem = entry["alpha_semantics"]

    uw, uh = entry["target_sizes"]["ultra"]
    tw, th = int(uw), int(uh)

    van_path = REF_ROOT / entry["vanilla_file"]
    van_rgba = np.asarray(Image.open(van_path).convert("RGBA"), dtype=np.uint8)
    vh, vw = van_rgba.shape[:2]
    van_rgb = van_rgba[..., :3].copy()
    van_alpha = van_rgba[..., 3].copy()

    # Special Bedrock engine alpha semantics:
    # 1) ghast_shooting: alpha == 0 IS the 38 glowing crimson eyes & roaring mouth!
    preserve_zero_alpha_rgb = (mob_id == "ghast/ghast_shooting")
    # 2) dragon_exploding & warden_bioluminescent_layer: smooth multi-level translucent alpha
    smooth_alpha = mob_id in ("dragon/dragon_exploding", "warden/warden_bioluminescent_layer")

    # Detect unused solid-white TGA background margins on spider/cave_spider/phantom/drowned
    tga_white_margin_mobs = {"spider/spider", "spider/cave_spider", "phantom", "zombie/drowned"}
    if mob_id in tga_white_margin_mobs:
        van_margin = detect_border_white_margin(van_rgba)
    else:
        van_margin = np.zeros((vh, vw), dtype=bool)

    if preserve_zero_alpha_rgb:
        van_active = np.ones((vh, vw), dtype=bool)
    else:
        van_active = (van_alpha > 0) & (~van_margin)

    van_mers = _load_vanilla_mers(entry, vh, vw)

    # Edge-preserving illustrated base RGB
    base_rgb, nearest_rgb = _build_edge_preserving_base(
        van_rgb,
        valid_van=van_active if np.any(van_active) else (van_alpha > 0),
        th=th,
        tw=tw,
        sharpness_gain=0.82,
    )

    # Upscale alpha safely
    if smooth_alpha:
        if mob_id == "warden/warden_bioluminescent_layer":
            # Smooth inside vanilla active silhouette, strict 0 outside
            a_smooth = resize_u8_channel(van_alpha, tw, th, Image.Resampling.LANCZOS)
            a_near_mask = resize_u8_channel((van_alpha > 0).astype(np.uint8) * 255, tw, th, Image.Resampling.NEAREST) > 0
            alpha_u8 = np.where(a_near_mask, np.maximum(a_smooth, 36), 0).astype(np.uint8)
        else:
            # dragon_exploding: smooth 256-level dissolve alpha
            alpha_u8 = resize_u8_channel(van_alpha, tw, th, Image.Resampling.LANCZOS)
    else:
        # Exact NEAREST preserves Bedrock sentinel alpha values (0, 3, 18, 29, 90, 126, 180, 191, 208, 255)
        alpha_u8 = resize_u8_channel(van_alpha, tw, th, Image.Resampling.NEAREST)

    margin_hd = resize_u8_channel(van_margin.astype(np.uint8) * 255, tw, th, Image.Resampling.NEAREST) > 127
    if preserve_zero_alpha_rgb:
        active_hd = np.ones((th, tw), dtype=bool)
    else:
        active_hd = (alpha_u8 > 0) & (~margin_hd)

    if np.any(active_hd) and not np.all(active_hd):
        d = ndimage.distance_transform_edt(active_hd).astype(np.float32)
        edge_dist = np.clip(d / max(float(d.max()), 1.0), 0.0, 1.0)
    else:
        edge_dist = np.ones((th, tw), dtype=np.float32)

    # Upscale Mojang MERS semantic hints (sharp nearest for tiny emissive eyes/metal buckles, lightly smoothed for broad zones)
    van_met_hd = resize_u8_channel(van_mers[..., 0], tw, th, Image.Resampling.NEAREST).astype(np.float32) / 255.0
    van_emi_hd = resize_u8_channel(van_mers[..., 1], tw, th, Image.Resampling.NEAREST).astype(np.float32) / 255.0
    van_rgh_hd = resize_u8_channel(van_mers[..., 2], tw, th, Image.Resampling.BILINEAR).astype(np.float32) / 255.0
    van_sub_hd = resize_u8_channel(van_mers[..., 3], tw, th, Image.Resampling.BILINEAR).astype(np.float32) / 255.0

    h_van, s_van, v_van = rgb_to_hsv_f32(nearest_rgb)
    luma_hd = rgb_luma(base_rgb)

    return MobContext(
        entry=entry,
        mob_id=mob_id,
        family=family,
        variant=variant,
        pbr_mode=pbr_mode,
        alpha_semantics=alpha_sem,
        th=th,
        tw=tw,
        vh=vh,
        vw=vw,
        seed=stable_seed(mob_id),
        van_rgba=van_rgba,
        van_rgb=van_rgb,
        van_alpha=van_alpha,
        van_active=van_active,
        van_margin=van_margin,
        van_mers=van_mers,
        base_rgb=base_rgb,
        nearest_rgb=nearest_rgb,
        alpha_u8=alpha_u8,
        active_hd=active_hd,
        margin_hd=margin_hd,
        edge_dist=edge_dist,
        smooth_alpha=smooth_alpha,
        preserve_zero_alpha_rgb=preserve_zero_alpha_rgb,
        van_met_hd=van_met_hd,
        van_emi_hd=van_emi_hd,
        van_rgh_hd=van_rgh_hd,
        van_sub_hd=van_sub_hd,
        h_van=h_van,
        s_van=s_van,
        v_van=v_van,
        luma_hd=luma_hd,
    )


# ---------------------------------------------------------------------------
# Procedural Surface Material Building Blocks (Vectorized + C/OpenMP Fast!)
# ---------------------------------------------------------------------------

@dataclass
class SurfaceLayer:
    """Procedural surface contribution ready to composite over a mob's illustrated base."""
    rgb_delta: np.ndarray     # float32 (H, W, 3) multiplicative/additive shade offset (around 0)
    rgb_tint: Optional[np.ndarray]  # optional target tint (H, W, 3) float32
    tint_weight: float
    height: np.ndarray        # float32 (H, W) in [0, 1]
    metallic: np.ndarray      # float32 (H, W) in [0, 1]
    emissive: np.ndarray      # float32 (H, W) in [0, 1]
    roughness: np.ndarray     # float32 (H, W) in [0, 1]
    subsurface: np.ndarray    # float32 (H, W) in [0, 1]


def _empty_fields(ctx: MobContext, base_rough: float = 0.72, base_sub: float = 0.0):
    sh = (ctx.th, ctx.tw)
    rgb = ctx.base_rgb.copy()
    # Subtle structural relief from smoothed base luminance so vanilla anatomy pops in 3D normals
    luma_s = ndimage.gaussian_filter(ctx.luma_hd, sigma=max(1.2, min(sh) / 340.0))
    height = np.clip(0.45 + 0.14 * (luma_s - 0.5), 0.0, 1.0).astype(np.float32)
    metallic = np.zeros(sh, dtype=np.float32)
    emissive = np.zeros(sh, dtype=np.float32)
    roughness = np.full(sh, base_rough, dtype=np.float32)
    subsurface = np.full(sh, base_sub, dtype=np.float32)
    return rgb, height, metallic, emissive, roughness, subsurface


def _blend_scalar(dst: np.ndarray, src: np.ndarray | float, mask: np.ndarray) -> np.ndarray:
    return (dst * (1.0 - mask) + src * mask).astype(np.float32)


def _blend_rgb(dst: np.ndarray, src: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m3 = mask[..., None]
    return (dst * (1.0 - m3) + src * m3).astype(np.float32)


def _modulate_rgb(rgb: np.ndarray, factor: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Multiply RGB by scalar factor (e.g. 0.85..1.15), optionally masked."""
    if mask is None:
        return np.clip(rgb * factor[..., None], 0.0, 255.0).astype(np.float32)
    eff = 1.0 + (factor - 1.0) * mask
    return np.clip(rgb * eff[..., None], 0.0, 255.0).astype(np.float32)


def _eye_dome_height(eye_mask: np.ndarray) -> np.ndarray:
    """Convex jewel-like domed eye lens heightmap from a binary/float eye mask."""
    b = eye_mask > 0.35
    if not np.any(b):
        return np.zeros_like(eye_mask, dtype=np.float32)
    d = ndimage.distance_transform_edt(b).astype(np.float32)
    # Normalize per connected eye component so tiny 1-pixel eyes dome just as cleanly as big eyes
    lbl, n = ndimage.label(b)
    out = np.zeros_like(eye_mask, dtype=np.float32)
    slices = ndimage.find_objects(lbl)
    for i, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub = lbl[sl] == i
        dm = float(d[sl][sub].max())
        if dm > 0.0:
            t = np.clip(d[sl] / dm, 0.0, 1.0)
            dome = np.sqrt(np.clip(2.0 * t - t * t, 0.0, 1.0))
            out[sl] = np.where(sub, dome, out[sl])
    return out


# Reusable high-craft procedural texture field generators
def _field_weave(ctx: MobContext, density: int = 58, seed_off: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    px, py = ctx.period(density)
    h_w, parity, tid = ngen.weave_pattern((ctx.th, ctx.tw), threads_x=px, threads_y=py, seed=ctx.seed + seed_off)
    folds = ngen.domain_warp_fbm((ctx.th, ctx.tw), period=ctx.period(6), octaves=4, warp_amp=0.09, seed=ctx.seed + seed_off + 7)
    height = np.clip(0.36 * h_w + 0.64 * folds, 0.0, 1.0).astype(np.float32)
    shade = (0.91 + 0.11 * h_w + 0.06 * (tid - 0.5) + 0.12 * (folds - 0.5)).astype(np.float32)
    return height, shade


def _field_skin_undead(ctx: MobContext, pores: int = 24, dry: bool = False, wet: bool = False, seed_off: int = 23) -> Tuple[np.ndarray, np.ndarray]:
    sh = (ctx.th, ctx.tw)
    mottle = ngen.domain_warp_fbm(sh, period=ctx.period(8), octaves=5, warp_amp=0.10, seed=ctx.seed + seed_off)
    vor = ngen.voronoi(sh, cells=ctx.period(pores), jitter=0.90, seed=ctx.seed + seed_off + 19, need_f2=False, need_cell_id=False)
    scars = ngen.ridged_fbm(sh, period=ctx.period(10), octaves=4, seed=ctx.seed + seed_off + 41)
    if dry:
        # Parched cracked desert skin
        cracks = ngen.smoothstep(0.02, 0.14, vor.edge)
        height = np.clip(0.42 * mottle + 0.38 * cracks + 0.20 * scars, 0.0, 1.0).astype(np.float32)
        shade = (0.86 + 0.20 * mottle + 0.14 * (cracks - 0.5) - 0.08 * (1.0 - cracks)).astype(np.float32)
    elif wet:
        # Waterlogged algae-textured slick skin with organic nodules
        bumps = 1.0 - np.clip(vor.f1, 0.0, 1.0)
        height = np.clip(0.50 * mottle + 0.30 * bumps + 0.20 * scars, 0.0, 1.0).astype(np.float32)
        shade = (0.88 + 0.18 * mottle + 0.10 * (bumps - 0.5) + 0.08 * (scars - 0.5)).astype(np.float32)
    else:
        pore_d = np.clip(vor.f1 * 1.15, 0.0, 1.0)
        height = np.clip(0.55 * mottle + 0.22 * pore_d + 0.23 * scars, 0.0, 1.0).astype(np.float32)
        shade = (0.88 + 0.20 * mottle + 0.08 * (scars - 0.5) - 0.05 * (1.0 - pore_d)).astype(np.float32)
    return height, shade


def _field_bone(ctx: MobContext, crack_strength: float = 0.28, seed_off: int = 37) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sh = (ctx.th, ctx.tw)
    grain = ngen.anisotropic_grain(sh, direction="vertical", freq_along=6, freq_across=38, warp_amp=0.03, octaves=5, seed=ctx.seed + seed_off)
    cracks_raw = ngen.ridged_fbm(sh, period=ctx.period(9), octaves=5, persistence=0.55, seed=ctx.seed + seed_off + 13)
    cracks = ngen.smoothstep(0.74, 0.94, cracks_raw)
    pores = ngen.value_fbm(sh, period=ctx.period(28), octaves=3, seed=ctx.seed + seed_off + 29)
    height = np.clip(0.58 * grain + 0.22 * pores + 0.20 - crack_strength * cracks, 0.0, 1.0).astype(np.float32)
    shade = (0.91 + 0.14 * grain + 0.06 * (pores - 0.5) - 0.26 * cracks).astype(np.float32)
    return height, shade, cracks


def _field_metal_forged(ctx: MobContext, rivets: bool = True, brushed: bool = True, seed_off: int = 53) -> Tuple[np.ndarray, np.ndarray]:
    sh = (ctx.th, ctx.tw)
    vor = ngen.voronoi(sh, cells=ctx.period(18), jitter=0.82, seed=ctx.seed + seed_off, need_f2=False)
    hammer = 1.0 - np.clip(vor.f1 * 0.85, 0.0, 1.0)
    if brushed:
        brush = ngen.anisotropic_grain(sh, direction="horizontal", freq_along=5, freq_across=48, warp_amp=0.015, octaves=4, seed=ctx.seed + seed_off + 17)
    else:
        brush = ngen.fbm(sh, period=ctx.period(16), octaves=4, seed=ctx.seed + seed_off + 17)
    height = np.clip(0.45 * hammer + 0.35 * brush + 0.20, 0.0, 1.0).astype(np.float32)
    if rivets:
        # Subtle riveted armor plate seams + dome studs
        grid = ngen.masonry_grid(sh, rows=max(4, ctx.th // 128), cols=max(4, ctx.tw // 128), stagger=0.0, mortar_width=0.035, bevel_width=0.07, seed=ctx.seed + seed_off + 31)
        rivet_d = np.sqrt((grid.local_u - 0.14) ** 2 + (grid.local_v - 0.14) ** 2)
        rivet_d2 = np.sqrt((grid.local_u - 0.86) ** 2 + (grid.local_v - 0.86) ** 2)
        rivet_h = np.maximum(1.0 - ngen.smoothstep(0.0, 0.075, rivet_d), 1.0 - ngen.smoothstep(0.0, 0.075, rivet_d2))
        height = np.clip(height * (0.72 + 0.28 * grid.height) + 0.24 * rivet_h - 0.18 * grid.mortar_mask, 0.0, 1.0).astype(np.float32)
        shade = (0.90 + 0.14 * brush + 0.10 * rivet_h - 0.14 * grid.mortar_mask + 0.06 * (vor.cell_id - 0.5)).astype(np.float32)
    else:
        shade = (0.92 + 0.14 * brush + 0.06 * (hammer - 0.5)).astype(np.float32)
    return height, shade


def _field_scales(ctx: MobContext, cells: int = 24, warp_amp: float = 0.035, seed_off: int = 71) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interlocking beveled organic scales (Ender Dragon obsidian scales & Guardian prismarine scales)."""
    sh = (ctx.th, ctx.tw)
    vor = ngen.voronoi(sh, cells=ctx.period(cells), jitter=0.72, warp_amp=warp_amp, warp_period=ctx.period(6), seed=ctx.seed + seed_off)
    bevel = ngen.smoothstep(0.015, 0.16, vor.edge)
    crown = np.sqrt(np.clip(bevel, 0.0, 1.0)) * (1.0 - 0.28 * np.clip(vor.f1, 0.0, 1.0))
    micro = ngen.fbm(sh, period=ctx.period(cells * 2), octaves=3, seed=ctx.seed + seed_off + 23)
    height = np.clip(0.78 * crown + 0.22 * micro, 0.0, 1.0).astype(np.float32)
    ridge = np.clip(bevel * (1.0 - ngen.smoothstep(0.10, 0.26, vor.edge)), 0.0, 1.0)
    shade = (0.82 + 0.26 * crown + 0.10 * (vor.cell_id - 0.5) + 0.08 * ridge).astype(np.float32)
    return height, shade, vor.cell_id


def _field_leather(ctx: MobContext, cells: int = 44, seed_off: int = 89) -> Tuple[np.ndarray, np.ndarray]:
    sh = (ctx.th, ctx.tw)
    vor = ngen.voronoi(sh, cells=ctx.period(max(36, cells)), jitter=0.90, seed=ctx.seed + seed_off, need_f2=False, need_cell_id=False)
    pebble = 1.0 - np.clip(vor.f1 * 0.85, 0.0, 1.0)
    crease = ngen.domain_warp_fbm(sh, period=ctx.period(9), octaves=5, warp_amp=0.08, seed=ctx.seed + seed_off + 19)
    wrinkle = ngen.ridged_fbm(sh, period=ctx.period(12), octaves=4, seed=ctx.seed + seed_off + 37)
    height = np.clip(0.24 * pebble + 0.56 * crease + 0.20 * wrinkle, 0.0, 1.0).astype(np.float32)
    shade = (0.89 + 0.16 * crease + 0.06 * (pebble - 0.5) + 0.06 * (wrinkle - 0.5)).astype(np.float32)
    return height, shade


def _field_bristle_fur(ctx: MobContext, seed_off: int = 101) -> Tuple[np.ndarray, np.ndarray]:
    sh = (ctx.th, ctx.tw)
    fur = ngen.anisotropic_grain(sh, direction="vertical", freq_along=8, freq_across=54, warp_amp=0.045, octaves=5, persistence=0.58, seed=ctx.seed + seed_off)
    clump = ngen.domain_warp_fbm(sh, period=ctx.period(10), octaves=4, warp_amp=0.06, seed=ctx.seed + seed_off + 17)
    height = np.clip(0.65 * fur + 0.35 * clump, 0.0, 1.0).astype(np.float32)
    shade = (0.86 + 0.22 * fur + 0.10 * (clump - 0.5)).astype(np.float32)
    return height, shade


def _field_energy_plasma(ctx: MobContext, period: int = 8, seed_off: int = 113) -> Tuple[np.ndarray, np.ndarray]:
    sh = (ctx.th, ctx.tw)
    arcs = ngen.domain_warp_fbm(sh, period=ctx.period(period), octaves=5, warp_period=ctx.period(max(3, period // 2)), warp_amp=0.14, seed=ctx.seed + seed_off, mode="ridged", warp_levels=2)
    glow = ngen.domain_warp_fbm(sh, period=ctx.period(max(4, period // 2)), octaves=4, warp_amp=0.10, seed=ctx.seed + seed_off + 29)
    filaments = ngen.smoothstep(0.42, 0.88, arcs)
    height = np.clip(0.35 + 0.55 * filaments + 0.10 * glow, 0.0, 1.0).astype(np.float32)
    return height, np.clip(0.35 * glow + 0.65 * filaments, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Finalization: Cavity AO, Micro-Detail, Harmonize, UV-Safe Normals & MERS
# ---------------------------------------------------------------------------

def finalize_mob_material(
    ctx: MobContext,
    rgb: np.ndarray,
    height: np.ndarray,
    metallic: np.ndarray,
    emissive: np.ndarray,
    roughness: np.ndarray,
    subsurface: np.ndarray,
    *,
    normal_strength: float = 2.8,
    ao_strength: float = 0.18,
    edge_strength: float = 0.11,
    micro_speckle: float = 0.024,
    micro_brush: float = 0.018,
    micro_dir: str = "vertical",
    sat: float = 1.12,
    contrast: float = 1.05,
    brightness: float = 1.00,
    warmth: float = 0.0,
    custom_alpha_u8: Optional[np.ndarray] = None,
) -> pbr.PBRMaterial:
    """
    Assemble final UV-masked PBRMaterial with:
      - Emissive-protected cavity AO + convex edge highlights
      - Painterly illustrated micro-detail
      - Vibrant harmonization
      - Seamless EDT-bled height -> DirectX (-Y) normal map (flat outside UV islands)
      - Exact alpha preservation & safe RGB bleed (NEVER touching alpha>0 eyes or ghast_shooting!)
      - Exact pbr_mode ("mer" vs "mers") and strict Metalness/Subsurface mutex
    """
    active = ctx.active_hd
    alpha = ctx.alpha_u8 if custom_alpha_u8 is None else custom_alpha_u8

    # Protect vivid emissive regions from AO darkening & micro-speckle muddiness
    em_protect = np.clip(emissive * 1.4, 0.0, 1.0)[..., None]

    # Bleed height across UV borders BEFORE cavity AO & Scharr normals -> ZERO seam artifacts!
    h_bled = bleed_scalar_outside_mask(np.clip(height, 0.0, 1.0).astype(np.float32), active)

    rgb_u8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    shaded = rgb_u8
    if ao_strength > 0.0:
        shaded = pbr.apply_cavity_ao(shaded, h_bled, strength=ao_strength, warm_shadow_shift=True, periodic=False)
    if edge_strength > 0.0:
        shaded = pbr.apply_edge_highlight(shaded, h_bled, strength=edge_strength, periodic=False)
    if micro_speckle > 0.0 or micro_brush > 0.0:
        shaded, h_micro = pbr.add_micro_detail(
            shaded,
            h_bled,
            speckle_amp=micro_speckle,
            brush_amp=micro_brush,
            brush_direction=micro_dir,
            height_amp=0.018,
            seed=ctx.seed + 777,
            periodic=False,
        )
        if h_micro is not None:
            h_bled = h_micro

    # Blend emissive pixels back cleanly so glowing eyes/cores stay electric & vibrant
    shaded_f = shaded.astype(np.float32) * (1.0 - em_protect) + rgb * em_protect
    shaded_u8 = np.clip(np.rint(shaded_f), 0, 255).astype(np.uint8)

    # Vibrant palette harmonization (respects high saturation via built-in rolloff protection)
    shaded_u8 = pbr.vibrant_harmonize(shaded_u8, saturation=sat, contrast=contrast, brightness=brightness, warmth=warmth)

    # Safe RGB edge-bleed ONLY into empty transparent pixels (never into alpha>0 or ghast_shooting!)
    if not ctx.preserve_zero_alpha_rgb:
        # Keep unused white TGA margins clean white (or bled from active) — wait:
        # bleeding active RGB into alpha==0 prevents black mipmap fringes around cutouts!
        if np.any(alpha == 0):
            bleed_valid = (alpha > 0) & (~ctx.margin_hd)
            if np.any(bleed_valid):
                rgb_bled = bleed_rgb_outside_mask(shaded_u8, bleed_valid)
                shaded_u8 = np.where((alpha == 0)[..., None], rgb_bled, shaded_u8)
        if np.any(ctx.margin_hd):
            # Keep unused white TGA margin neutral white matching vanilla
            shaded_u8[ctx.margin_hd] = np.array([255, 255, 255], dtype=np.uint8)

    rgba = np.empty((ctx.th, ctx.tw, 4), dtype=np.uint8)
    rgba[..., :3] = shaded_u8
    rgba[..., 3] = alpha

    # DirectX (-Y green-down) tangent-space normal map from EDT-bled height
    normal = pbr.height_to_normal(
        h_bled,
        strength=normal_strength,
        periodic=False,
        convention="directx",
        scale_invariant=True,
    )
    normal[~active] = np.array([128, 128, 255], dtype=np.uint8)

    # Mask MER/MERS outside active UV regions
    met = np.where(active, np.clip(metallic, 0.0, 1.0), 0.0).astype(np.float32)
    emi = np.where(active, np.clip(emissive, 0.0, 1.0), 0.0).astype(np.float32)
    rgh = np.where(active, np.clip(roughness, 0.04, 0.98), 0.85).astype(np.float32)

    sub_out: Optional[np.ndarray] = None
    if ctx.pbr_mode == "mers":
        sub = np.where(active, np.clip(subsurface, 0.0, 1.0), 0.0).astype(np.float32)
        # Enforce strict Bedrock 1.21.30 Metalness vs Subsurface mutual exclusion
        metal_wins = met > sub
        sub_wins = (sub >= met) & (sub > 0.0)
        sub = np.where(metal_wins, 0.0, sub)
        met = np.where(sub_wins, 0.0, met)
        sub_out = sub.astype(np.float32)

    return pbr.PBRMaterial(
        albedo=rgba,
        height=h_bled,
        metallic=met,
        emissive=emi,
        roughness=rgh,
        subsurface=sub_out,
        normal=normal,
        normal_strength=normal_strength,
        periodic=False,
    )


# ---------------------------------------------------------------------------
# Bespoke Hostile & Boss Mob Synthesizers (ALL 30 Families / 50 Textures!)
# ---------------------------------------------------------------------------

def synth_zombie(ctx: MobContext) -> pbr.PBRMaterial:
    """Zombie: mottled undead green skin + woven tattered teal tunic + indigo trousers + belt hardware."""
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.78, base_sub=0.14)

    # Semantic zones from vanilla HSV & MERS
    # Undead green skin: hue ~ 0.22..0.42, G > R and G > B
    r_v, g_v, b_v = ctx.nearest_rgb[..., 0], ctx.nearest_rgb[..., 1], ctx.nearest_rgb[..., 2]
    skin_m = ctx.map_van_mask((ctx.van_rgb[..., 1].astype(int) > ctx.van_rgb[..., 0].astype(int) + 10) & (ctx.van_rgb[..., 1].astype(int) > ctx.van_rgb[..., 2].astype(int) + 6), smooth_px=1.2)
    # Teal tunic: cyan/teal G & B high, R low
    tunic_m = ctx.map_van_mask((ctx.van_rgb[..., 2].astype(int) > ctx.van_rgb[..., 0].astype(int) + 25) & (ctx.van_rgb[..., 1].astype(int) > ctx.van_rgb[..., 0].astype(int) + 20), smooth_px=1.2)
    # Indigo trousers: B > G > R
    pants_m = ctx.map_van_mask((ctx.van_rgb[..., 2].astype(int) > ctx.van_rgb[..., 1].astype(int) + 12) & (ctx.van_rgb[..., 2].astype(int) > ctx.van_rgb[..., 0].astype(int) + 12), smooth_px=1.2)
    cloth_m = np.clip(tunic_m + pants_m, 0.0, 1.0)
    # Metallic belt/shoe accent from vanilla MERS
    metal_m = (ctx.van_met_hd > 0.12).astype(np.float32)

    h_skin, s_skin = _field_skin_undead(ctx, pores=26, seed_off=11)
    h_cloth, s_cloth = _field_weave(ctx, density=46, seed_off=29)
    h_met, s_met = _field_metal_forged(ctx, rivets=False, brushed=True, seed_off=43)

    # Dark eyes/mouth stay recessed and glossy-damp
    dark_eye = ngen.smoothstep(0.14, 0.05, ctx.luma_hd) * skin_m

    rgb = _modulate_rgb(rgb, s_skin, skin_m)
    rgb = _modulate_rgb(rgb, s_cloth, cloth_m)
    rgb = _modulate_rgb(rgb, s_met, metal_m)

    height = _blend_scalar(height, h_skin, skin_m)
    height = _blend_scalar(height, h_cloth, cloth_m)
    height = _blend_scalar(height, h_met, metal_m)
    height = np.clip(height - 0.18 * dark_eye, 0.0, 1.0)

    rgh = _blend_scalar(rgh, 0.62 + 0.14 * (1.0 - h_skin), skin_m)
    rgh = _blend_scalar(rgh, 0.88 - 0.08 * h_cloth, cloth_m)
    rgh = _blend_scalar(rgh, 0.28, metal_m)
    met = _blend_scalar(met, 0.82, metal_m)
    sub = _blend_scalar(sub, 0.24, skin_m)
    sub = _blend_scalar(sub, 0.08, cloth_m)
    sub = _blend_scalar(sub, 0.0, metal_m)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=2.9, ao_strength=0.20, sat=1.15)


def synth_husk(ctx: MobContext) -> pbr.PBRMaterial:
    """Husk: parched cracked sun-baked desert skin + coarse sand-dusted tattered linen wrappings."""
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.88, base_sub=0.06)

    # Desert linen wrappings are lighter sandy tan/ochre vs darker dried skin/cloth
    wrap_m = ctx.map_van_mask((ctx.van_rgb[..., 0].astype(int) > 125) & (ctx.van_rgb[..., 1].astype(int) > 105), smooth_px=1.2)
    skin_m = np.clip(1.0 - wrap_m, 0.0, 1.0)

    h_skin, s_skin = _field_skin_undead(ctx, pores=22, dry=True, seed_off=17)
    h_wrap, s_wrap = _field_weave(ctx, density=36, seed_off=33)
    sand_dust = ngen.value_fbm((ctx.th, ctx.tw), period=ctx.period(42), octaves=3, seed=ctx.seed + 71)

    rgb = _modulate_rgb(rgb, s_skin, skin_m)
    rgb = _modulate_rgb(rgb, s_wrap, wrap_m)
    # Warm sun-baked sand dust speckle in crevices
    sand_col = np.array([218.0, 190.0, 138.0], dtype=np.float32)
    dust_w = np.clip((1.0 - h_wrap) * sand_dust * 0.22, 0.0, 0.25)
    rgb = _blend_rgb(rgb, np.broadcast_to(sand_col, rgb.shape), dust_w)

    height = _blend_scalar(h_skin, h_wrap, wrap_m)
    rgh = _blend_scalar(np.full_like(rgh, 0.86), 0.92 - 0.08 * h_wrap, wrap_m)
    sub = _blend_scalar(np.full_like(sub, 0.08), 0.12, wrap_m)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.2, ao_strength=0.22, sat=1.12, warmth=0.05)


def synth_drowned(ctx: MobContext) -> pbr.PBRMaterial:
    """Drowned: wet waterlogged algae-encrusted undead skin + glowing cyan coral veins & eyes!"""
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.32, base_sub=0.28)

    # Glowing cyan coral veins & eyes: vanilla emissive OR emissive alpha (191..208) OR vivid cyan pixels
    cyan_van = (
        (ctx.van_mers[..., 1] > 0)
        | ((ctx.van_alpha > 0) & (ctx.van_alpha <= 215))
        | ((ctx.van_rgb[..., 1].astype(int) > 155) & (ctx.van_rgb[..., 2].astype(int) > 155) & (ctx.van_rgb[..., 0].astype(int) < 115))
    ) & ctx.van_active
    glow_m = ctx.map_van_mask(cyan_van, smooth_px=0.6)
    rag_m = ctx.map_van_mask((ctx.van_rgb[..., 0].astype(int) > ctx.van_rgb[..., 2].astype(int) + 10) & (~cyan_van), smooth_px=1.2)
    skin_m = np.clip(1.0 - np.maximum(glow_m, rag_m), 0.0, 1.0)

    h_skin, s_skin = _field_skin_undead(ctx, pores=28, wet=True, seed_off=21)
    h_rag, s_rag = _field_weave(ctx, density=42, seed_off=39)
    h_vein, vein_e = _field_energy_plasma(ctx, period=12, seed_off=55)

    # Wet slimy sea-moss streaks
    algae = ngen.domain_warp_fbm((ctx.th, ctx.tw), period=ctx.period(10), octaves=4, warp_amp=0.09, seed=ctx.seed + 83)
    rgb = _modulate_rgb(rgb, s_skin * (0.94 + 0.12 * algae), skin_m)
    rgb = _modulate_rgb(rgb, s_rag, rag_m)

    # Boost glowing cyan coral veins & eyes into electric aquatic bioluminescence
    cyan_glow = np.empty_like(rgb)
    cyan_glow[..., 0] = 45.0 + 75.0 * vein_e
    cyan_glow[..., 1] = 225.0 + 30.0 * vein_e
    cyan_glow[..., 2] = 235.0 + 20.0 * vein_e
    rgb = _blend_rgb(rgb, cyan_glow, glow_m * 0.65)

    height = _blend_scalar(h_skin, h_rag, rag_m)
    height = _blend_scalar(height, np.clip(0.55 + 0.35 * h_vein, 0.0, 1.0), glow_m)

    # Slick wet skin roughness vs damp tattered rags vs glossy glowing coral
    rgh = _blend_scalar(0.26 + 0.16 * (1.0 - algae), 0.72, rag_m)
    rgh = _blend_scalar(rgh, 0.14, glow_m)
    emi = np.clip(glow_m * (0.82 + 0.18 * vein_e), 0.0, 1.0)
    sub = _blend_scalar(0.32 + 0.25 * ctx.van_sub_hd, 0.12, rag_m)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.0, ao_strength=0.18, sat=1.18)


def synth_skeleton_family(ctx: MobContext) -> pbr.PBRMaterial:
    """Skeleton, Stray (+overlay), Bogged (+clothes), Wither Skeleton."""
    mid = ctx.mob_id
    if mid in ("skeleton/stray_overlay", "skeleton/bogged_clothes"):
        # Tattered frozen / mossy swamp cloak overlays
        is_stray = (mid == "skeleton/stray_overlay")
        rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.84 if is_stray else 0.88, base_sub=0.14)
        h_w, s_w = _field_weave(ctx, density=40, seed_off=19)
        if is_stray:
            frost = ngen.ridged_fbm((ctx.th, ctx.tw), period=ctx.period(16), octaves=4, seed=ctx.seed + 41)
            frost_m = ngen.smoothstep(0.56, 0.84, frost)
            ice_col = np.array([218.0, 240.0, 255.0], dtype=np.float32)
            rgb = _modulate_rgb(rgb, s_w)
            rgb = _blend_rgb(rgb, np.broadcast_to(ice_col, rgb.shape), frost_m * 0.35)
            height = np.clip(0.75 * h_w + 0.25 * frost, 0.0, 1.0)
            rgh = _blend_scalar(0.84 - 0.10 * h_w, 0.24, frost_m)
            sub = _blend_scalar(np.full_like(sub, 0.12), 0.38, frost_m)
            return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.1, sat=1.10, warmth=-0.05)
        else:
            # Bogged mossy swamp clothes + faint glowing eye pixels from vanilla MERS
            moss = ngen.domain_warp_fbm((ctx.th, ctx.tw), period=ctx.period(12), octaves=4, warp_amp=0.08, seed=ctx.seed + 53)
            moss_m = ctx.map_van_mask((ctx.van_rgb[..., 1].astype(int) > ctx.van_rgb[..., 2].astype(int) + 18) & (ctx.van_rgb[..., 1].astype(int) > 50), smooth_px=1.0)
            eye_m = (ctx.van_emi_hd > 0.02).astype(np.float32)
            rgb = _modulate_rgb(rgb, s_w * (0.94 + 0.12 * moss))
            height = np.clip(0.72 * h_w + 0.28 * moss, 0.0, 1.0)
            rgh = _blend_scalar(0.86, 0.72, moss_m)
            emi = np.clip(eye_m * 0.85, 0.0, 1.0)
            sub = _blend_scalar(np.full_like(sub, 0.10), 0.28, moss_m)
            return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.0, sat=1.14)

    # Skeletal bones: Skeleton, Stray, Bogged, Wither Skeleton
    is_wither = (mid == "skeleton/wither_skeleton")
    is_stray = (mid == "skeleton/stray")
    is_bogged = (mid == "skeleton/bogged")

    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.66 if not is_wither else 0.56, base_sub=0.0)
    h_bone, s_bone, cracks = _field_bone(ctx, crack_strength=0.34 if is_wither else 0.26, seed_off=27)

    # Sunken dark eye sockets / mouth cavities
    socket_m = ngen.smoothstep(0.24, 0.08, ctx.luma_hd) if not is_wither else ngen.smoothstep(0.08, 0.02, ctx.luma_hd)

    rgb = _modulate_rgb(rgb, s_bone)
    height = np.clip(0.82 * h_bone + 0.18 * ctx.luma_hd - 0.24 * socket_m, 0.0, 1.0).astype(np.float32)

    if is_wither:
        # Volcanic charred obsidian-bone with subtle soot metallic sheen & tiny glowing ember fissures
        soot_met = ngen.smoothstep(0.55, 0.85, h_bone) * 0.28
        ember_fissure = cracks * ngen.smoothstep(0.58, 0.88, ngen.fbm((ctx.th, ctx.tw), period=ctx.period(6), octaves=3, seed=ctx.seed + 91))
        ember_col = np.array([220.0, 82.0, 28.0], dtype=np.float32)
        rgb = _blend_rgb(rgb, np.broadcast_to(ember_col, rgb.shape), ember_fissure * 0.45)
        met = soot_met.astype(np.float32)
        emi = np.clip(ember_fissure * 0.42, 0.0, 1.0).astype(np.float32)
        rgh = np.clip(0.54 + 0.24 * (1.0 - h_bone), 0.28, 0.88).astype(np.float32)
        return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.4, ao_strength=0.22, sat=1.10, contrast=1.08)

    if is_stray:
        # Frosted pale glacial bone + glowing icy blue eyes from vanilla MERS
        frost = ngen.ridged_fbm((ctx.th, ctx.tw), period=ctx.period(18), octaves=3, seed=ctx.seed + 61)
        ice_m = ngen.smoothstep(0.62, 0.88, frost)
        eye_m = (ctx.van_emi_hd > 0.02).astype(np.float32)
        ice_glow = np.array([185.0, 240.0, 255.0], dtype=np.float32)
        rgb = _blend_rgb(rgb, np.broadcast_to(ice_glow, rgb.shape), eye_m * 0.55 + ice_m * 0.18)
        rgh = _blend_scalar(0.62 + 0.16 * cracks, 0.22, np.maximum(ice_m, eye_m))
        emi = np.clip(eye_m * 0.88, 0.0, 1.0).astype(np.float32)
        return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.0, sat=1.10, warmth=-0.06)

    if is_bogged:
        # Swamp-stained bone + mossy fungal patches + mushroom caps (red/brown/green)
        moss_m = ctx.map_van_mask((ctx.van_rgb[..., 1].astype(int) > ctx.van_rgb[..., 2].astype(int) + 22) & (ctx.van_rgb[..., 0].astype(int) < 120), smooth_px=1.0)
        shroom_m = ctx.map_van_mask((ctx.van_rgb[..., 0].astype(int) > ctx.van_rgb[..., 2].astype(int) + 35) & (ctx.van_rgb[..., 0].astype(int) > 100), smooth_px=1.0)
        moss_h = ngen.domain_warp_fbm((ctx.th, ctx.tw), period=ctx.period(18), octaves=4, warp_amp=0.06, seed=ctx.seed + 45)
        height = _blend_scalar(height, np.clip(0.45 + 0.45 * moss_h, 0.0, 1.0), np.maximum(moss_m, shroom_m))
        rgh = _blend_scalar(0.68 + 0.14 * cracks, 0.82, moss_m)
        rgh = _blend_scalar(rgh, 0.52, shroom_m)
        return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.1, sat=1.16)

    # Classic Skeleton
    rgh = np.clip(0.62 + 0.20 * cracks + 0.12 * (1.0 - h_bone), 0.35, 0.90).astype(np.float32)
    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.1, ao_strength=0.22, sat=1.06, contrast=1.06)


def synth_creeper(ctx: MobContext) -> pbr.PBRMaterial:
    """Creeper (+ Charged Creeper Armor)."""
    if ctx.mob_id == "creeper/creeper_armor":
        rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.14, base_sub=0.0)
        h_e, plasma = _field_energy_plasma(ctx, period=10, seed_off=19)
        bolt = ngen.smoothstep(0.55, 0.92, plasma)
        # Electric shimmering cyan-white plasma lightning
        electric = np.empty_like(rgb)
        electric[..., 0] = 45.0 + 210.0 * bolt
        electric[..., 1] = 175.0 + 80.0 * plasma
        electric[..., 2] = 245.0 + 10.0 * plasma
        rgb = 0.38 * rgb + 0.62 * electric
        emi = np.clip(0.65 + 0.35 * plasma, 0.0, 1.0).astype(np.float32)
        rgh = np.clip(0.10 + 0.12 * (1.0 - plasma), 0.06, 0.30).astype(np.float32)
        return finalize_mob_material(ctx, rgb, h_e, met, emi, rgh, sub, normal_strength=2.6, ao_strength=0.0, edge_strength=0.08, micro_speckle=0.01, sat=1.22)

    # Classic Creeper: iconic mossy-leaf-camo fibrous organic skin + deep soulful charcoal face
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.80, base_sub=0.26)

    face_dark = ctx.map_van_mask((ctx.van_rgb[..., 0] < 38) & (ctx.van_rgb[..., 1] < 48) & (ctx.van_rgb[..., 2] < 38), smooth_px=0.5)
    body_m = np.clip(1.0 - face_dark, 0.0, 1.0)

    sh = (ctx.th, ctx.tw)
    vor = ngen.voronoi(sh, cells=ctx.period(38), jitter=0.92, warp_amp=0.05, warp_period=ctx.period(8), seed=ctx.seed + 13)
    veins = ngen.ridged_fbm(sh, period=ctx.period(18), octaves=5, persistence=0.55, seed=ctx.seed + 31)
    moss_tuft = ngen.domain_warp_fbm(sh, period=ctx.period(12), octaves=5, warp_amp=0.09, seed=ctx.seed + 47)

    tuft_bump = 1.0 - np.clip(vor.f1 * 0.90, 0.0, 1.0)
    leaf_h = np.clip(0.46 * moss_tuft + 0.34 * veins + 0.20 * tuft_bump, 0.0, 1.0)
    leaf_shade = (0.87 + 0.20 * moss_tuft + 0.12 * (veins - 0.5) + 0.06 * (vor.cell_id - 0.5)).astype(np.float32)

    rgb = _modulate_rgb(rgb, leaf_shade, body_m)
    # Keep iconic Creeper eyes & frown rich velvety soot-black
    rgb = _blend_rgb(rgb, np.broadcast_to(np.array([10.0, 13.0, 11.0], dtype=np.float32), rgb.shape), face_dark * 0.85)

    height = np.clip(_blend_scalar(leaf_h, 0.12, face_dark), 0.0, 1.0)
    rgh = _blend_scalar(0.76 + 0.14 * (1.0 - veins), 0.92, face_dark)
    sub = _blend_scalar(0.24 + 0.14 * moss_tuft, 0.0, face_dark)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.2, ao_strength=0.18, sat=1.18)


def synth_spider(ctx: MobContext) -> pbr.PBRMaterial:
    """Spider & Cave Spider: glossy chitin exoskeleton plates + sensory leg bristles + vivid glowing ruby-red eyes!"""
    is_cave = (ctx.mob_id == "spider/cave_spider")
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.34, base_sub=0.06)

    # Exact emissive eyes: vanilla alpha == 3 OR vanilla MERS emissive > 0!
    eye_van = ((ctx.van_alpha > 0) & (ctx.van_alpha <= 16)) | (ctx.van_mers[..., 1] > 0)
    eye_m = ctx.map_van_mask(eye_van, smooth_px=0.3)
    body_m = np.clip(1.0 - eye_m, 0.0, 1.0)

    sh = (ctx.th, ctx.tw)
    # Sleek glossy curved chitin carapace + dense fine directional sensory bristles
    chitin = ngen.domain_warp_fbm(sh, period=ctx.period(10), octaves=4, warp_amp=0.07, seed=ctx.seed + 17)
    plate_seam = ngen.ridged_fbm(sh, period=ctx.period(8), octaves=3, seed=ctx.seed + 29)
    bristles = ngen.anisotropic_grain(sh, direction="horizontal", freq_along=12, freq_across=64, warp_amp=0.03, octaves=5, seed=ctx.seed + 37)

    # Cave spider gets subtle venomous teal-emerald iridescence on chitin crowns
    chitin_h = np.clip(0.38 * chitin + 0.18 * plate_seam + 0.44 * bristles, 0.0, 1.0)
    chitin_shade = (0.87 + 0.16 * chitin + 0.14 * (bristles - 0.5) + 0.06 * (plate_seam - 0.5)).astype(np.float32)
    rgb = _modulate_rgb(rgb, chitin_shade, body_m)
    if is_cave:
        irid = np.array([18.0, 102.0, 96.0], dtype=np.float32)
        rgb = _blend_rgb(rgb, np.broadcast_to(irid, rgb.shape), body_m * chitin * 0.20)

    # Faceted glowing ruby-red cluster eyes with convex jewel dome!
    dome = _eye_dome_height(eye_m)
    ruby = np.empty_like(rgb)
    ruby[..., 0] = 220.0 + 35.0 * dome
    ruby[..., 1] = 10.0 + 48.0 * (dome ** 2)
    ruby[..., 2] = 18.0 + 32.0 * (dome ** 2)
    rgb = _blend_rgb(rgb, ruby, eye_m * 0.80)

    height = _blend_scalar(chitin_h, 0.55 + 0.45 * dome, eye_m)
    rgh = _blend_scalar(0.22 + 0.34 * bristles, 0.06, eye_m)
    emi = np.clip(eye_m * (0.88 + 0.12 * dome), 0.0, 1.0)
    sub = _blend_scalar(np.full_like(sub, 0.04), 0.18, eye_m)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=2.8, ao_strength=0.16, sat=1.20)


def synth_enderman(ctx: MobContext) -> pbr.PBRMaterial:
    """Enderman: velvety void-black obsidian skin with smoky violet micro-veins + radiant magenta eyes!"""
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.46, base_sub=0.0)

    eye_van = ((ctx.van_alpha > 0) & (ctx.van_alpha <= 16)) | (ctx.van_mers[..., 1] > 0)
    eye_m = ctx.map_van_mask(eye_van, smooth_px=0.3)
    body_m = np.clip(1.0 - eye_m, 0.0, 1.0)

    sh = (ctx.th, ctx.tw)
    void_grain = ngen.domain_warp_fbm(sh, period=ctx.period(12), octaves=5, warp_amp=0.10, seed=ctx.seed + 19)
    veins_raw = ngen.domain_warp_fbm(sh, period=ctx.period(14), octaves=4, warp_amp=0.12, seed=ctx.seed + 43, mode="ridged")
    veins = ngen.smoothstep(0.68, 0.94, veins_raw)

    # Velvety obsidian-charcoal with subtle smoky purple micro-veins
    rgb = _modulate_rgb(rgb, 0.84 + 0.32 * void_grain, body_m)
    purple_vein = np.array([76.0, 26.0, 112.0], dtype=np.float32)
    rgb = _blend_rgb(rgb, np.broadcast_to(purple_vein, rgb.shape), body_m * veins * 0.42)

    # Radiant magenta-purple glowing eyes (preserve vanilla white-lilac sclera vs bright magenta pupil!)
    dome = _eye_dome_height(eye_m)
    rgb = np.where((eye_m > 0.2)[..., None], np.clip(rgb * (1.06 + 0.14 * dome[..., None]), 0.0, 255.0), rgb)

    height = _blend_scalar(np.clip(0.55 * void_grain + 0.35 * veins + 0.10, 0.0, 1.0), 0.58 + 0.42 * dome, eye_m)
    met = _blend_scalar(np.clip(0.24 * ctx.van_met_hd + 0.18 * veins, 0.0, 0.45), 0.0, eye_m)
    rgh = _blend_scalar(0.44 + 0.18 * (1.0 - void_grain) - 0.14 * veins, 0.06, eye_m)
    emi = np.clip(eye_m * (0.92 + 0.08 * dome) + body_m * veins * 0.12, 0.0, 1.0)
    sub = np.zeros_like(sub)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=2.6, ao_strength=0.14, sat=1.18, contrast=1.08)


def synth_witch(ctx: MobContext) -> pbr.PBRMaterial:
    """Witch (64x128 -> 514x1028 exact!): purple felt hat + metallic brass buckle + glowing emerald gem + woven cloak + warty skin."""
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.80, base_sub=0.16)

    # Exact glowing emerald buckle gem from vanilla MERS!
    gem_m = (ctx.van_emi_hd > 0.05).astype(np.float32)
    # Warm tan/beige warty skin & nose wart (head UV sits in y < 20!)
    hat_zone = np.zeros((ctx.vh, ctx.vw), dtype=bool)
    hat_zone[64:, :] = True
    head_zone = np.zeros((ctx.vh, ctx.vw), dtype=bool)
    head_zone[:20, :] = True
    skin_van = head_zone & ctx.van_active
    skin_m = ctx.map_van_mask(skin_van, smooth_px=1.0)
    # Metallic brass buckle frame strictly inside the hat region around the emerald gem (y >= 64, never nose wart!)
    gem_van = ctx.van_mers[..., 1] > 10
    gem_frame_van = ndimage.binary_dilation(gem_van, iterations=1) & (~gem_van) & hat_zone & ctx.van_active
    brass_van = gem_frame_van | (hat_zone & (ctx.van_rgb[..., 1].astype(int) > 75) & (ctx.van_rgb[..., 0].astype(int) > 75) & (ctx.van_rgb[..., 2].astype(int) < 75) & (~gem_van))
    brass_m = np.clip(ctx.map_van_mask(brass_van, smooth_px=0.5) * (1.0 - gem_m), 0.0, 1.0)
    cloth_m = np.clip(1.0 - np.maximum(np.maximum(skin_m, brass_m), gem_m), 0.0, 1.0)

    h_cloth, s_cloth = _field_weave(ctx, density=72, seed_off=17)
    h_skin, s_skin = _field_skin_undead(ctx, pores=28, seed_off=31)
    h_brass, s_brass = _field_metal_forged(ctx, rivets=False, brushed=True, seed_off=47)
    dome = _eye_dome_height(gem_m)

    rgb = _modulate_rgb(rgb, s_cloth, cloth_m)
    rgb = _modulate_rgb(rgb, s_skin, skin_m)
    rgb = _modulate_rgb(rgb, s_brass, brass_m)
    # Warm burnished brass rim framing the emerald hat gem
    brass_col = np.array([218.0, 178.0, 78.0], dtype=np.float32)
    rgb = _blend_rgb(rgb, np.broadcast_to(brass_col, rgb.shape), brass_m * 0.42)
    # Radiant emerald buckle gem
    em_col = np.empty_like(rgb)
    em_col[..., 0] = 28.0 + 70.0 * dome
    em_col[..., 1] = 215.0 + 40.0 * dome
    em_col[..., 2] = 75.0 + 60.0 * dome
    rgb = _blend_rgb(rgb, em_col, gem_m * 0.72)

    height = _blend_scalar(h_cloth, h_skin, skin_m)
    height = _blend_scalar(height, np.clip(0.50 + 0.50 * h_brass, 0.0, 1.0), brass_m)
    height = _blend_scalar(height, 0.55 + 0.45 * dome, gem_m)

    met = _blend_scalar(met, 0.92, brass_m)
    rgh = _blend_scalar(0.84 - 0.08 * h_cloth, 0.64, skin_m)
    rgh = _blend_scalar(rgh, 0.22, brass_m)
    rgh = _blend_scalar(rgh, 0.08, gem_m)
    emi = np.clip(gem_m * (0.85 + 0.15 * dome), 0.0, 1.0)
    sub = _blend_scalar(0.10 * cloth_m, 0.28, skin_m)
    sub = _blend_scalar(sub, 0.0, brass_m)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=2.6, ao_strength=0.16, sat=1.18)


def synth_slime(ctx: MobContext) -> pbr.PBRMaterial:
    """Slime: glossy wet translucent emerald jelly (roughness=0.08) with internal Voronoi bubbles & exact alpha!"""
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.08, base_sub=0.80)

    # Outer gel has alpha == 180, inner core has alpha == 255!
    outer_gel = (ctx.alpha_u8 > 20) & (ctx.alpha_u8 < 245)
    inner_core = ctx.alpha_u8 >= 245
    dark_eyes = inner_core & (ctx.luma_hd < 0.24)

    sh = (ctx.th, ctx.tw)
    # Suspended internal spherical bubbles + undulating liquid wobble
    b1 = ngen.voronoi(sh, cells=ctx.period(16), jitter=0.92, seed=ctx.seed + 13, need_f2=False, need_edge=False)
    b2 = ngen.voronoi(sh, cells=ctx.period(30), jitter=0.92, seed=ctx.seed + 37, need_f2=False, need_edge=False)
    bubble1 = 1.0 - ngen.smoothstep(0.12, 0.36, b1.f1)
    bubble2 = 1.0 - ngen.smoothstep(0.10, 0.32, b2.f1)
    bubbles = np.clip(0.65 * bubble1 + 0.45 * bubble2, 0.0, 1.0)
    wobble = ngen.domain_warp_fbm(sh, period=ctx.period(6), octaves=3, warp_amp=0.08, seed=ctx.seed + 59)

    gel_m = (~dark_eyes).astype(np.float32)
    # Luminous bright emerald-mint highlight rims on suspended bubbles
    bubble_col = np.array([185.0, 255.0, 155.0], dtype=np.float32)
    rgb = _modulate_rgb(rgb, 0.92 + 0.16 * wobble, gel_m)
    rgb = _blend_rgb(rgb, np.broadcast_to(bubble_col, rgb.shape), bubbles * gel_m * 0.34)

    height = np.clip(0.48 + 0.24 * wobble + 0.26 * bubbles, 0.0, 1.0).astype(np.float32)
    height = np.where(dark_eyes, 0.38, height).astype(np.float32)

    # Ultra-glossy wet translucent slime jelly!
    rgh = np.where(dark_eyes, 0.14, 0.07 + 0.05 * (1.0 - wobble)).astype(np.float32)
    sub = np.where(dark_eyes, 0.05, np.where(outer_gel, 0.86, 0.62)).astype(np.float32)

    return finalize_mob_material(
        ctx, rgb, height, met, emi, rgh, sub,
        normal_strength=1.9, ao_strength=0.08, edge_strength=0.14,
        micro_speckle=0.008, micro_brush=0.008, sat=1.22,
    )


def synth_phantom(ctx: MobContext) -> pbr.PBRMaterial:
    """Phantom: midnight-indigo stretched leathery wing membranes + skeletal bone ribs + emerald emissive eyes!"""
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.58, base_sub=0.22)

    eye_van = ((ctx.van_alpha > 0) & (ctx.van_alpha <= 40)) | (ctx.van_mers[..., 1] > 0)
    eye_m = ctx.map_van_mask(eye_van, smooth_px=0.3)
    # Pale skeletal ribs/spine (high luma neutral gray-white inside active body)
    bone_van = ctx.van_active & (~eye_van) & (ctx.van_rgb[..., 0] > 140) & (ctx.van_rgb[..., 1] > 135) & (ctx.van_rgb[..., 2] > 125)
    bone_m = ctx.map_van_mask(bone_van, smooth_px=1.0)
    wing_m = np.clip(1.0 - np.maximum(eye_m, bone_m), 0.0, 1.0)

    sh = (ctx.th, ctx.tw)
    # Stretched taut wing membrane with branching veins
    veins = ngen.domain_warp_fbm(sh, period=ctx.period(12), octaves=5, warp_amp=0.11, seed=ctx.seed + 19, mode="ridged")
    stretch = ngen.anisotropic_grain(sh, direction="horizontal", freq_along=6, freq_across=36, warp_amp=0.03, octaves=4, seed=ctx.seed + 31)
    h_bone, s_bone, _ = _field_bone(ctx, crack_strength=0.22, seed_off=47)
    dome = _eye_dome_height(eye_m)

    wing_h = np.clip(0.48 * stretch + 0.36 * veins + 0.16, 0.0, 1.0)
    wing_shade = (0.86 + 0.18 * stretch + 0.14 * (veins - 0.5)).astype(np.float32)

    rgb = _modulate_rgb(rgb, wing_shade, wing_m)
    rgb = _modulate_rgb(rgb, s_bone, bone_m)
    # Piercing glowing emerald-green eyes!
    em_green = np.empty_like(rgb)
    em_green[..., 0] = 40.0 + 95.0 * dome
    em_green[..., 1] = 235.0 + 20.0 * dome
    em_green[..., 2] = 65.0 + 75.0 * dome
    rgb = _blend_rgb(rgb, em_green, eye_m * 0.78)

    height = _blend_scalar(wing_h, h_bone, bone_m)
    height = _blend_scalar(height, 0.56 + 0.44 * dome, eye_m)
    rgh = _blend_scalar(0.54 + 0.16 * (1.0 - veins), 0.64, bone_m)
    rgh = _blend_scalar(rgh, 0.06, eye_m)
    emi = np.clip(eye_m * (0.90 + 0.10 * dome), 0.0, 1.0)
    sub = _blend_scalar(0.28 + 0.20 * ctx.van_sub_hd, 0.04, bone_m)
    sub = _blend_scalar(sub, 0.18, eye_m)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=2.9, ao_strength=0.18, sat=1.18)


def synth_illager(ctx: MobContext) -> pbr.PBRMaterial:
    """Pillager, Vindicator, Evoker: weathered gray skin + stitched leather/robes + metallic buckles & Evoker 24k gold trim!"""
    is_evoker = (ctx.family == "evoker")
    is_pillager = (ctx.family == "pillager")

    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.78, base_sub=0.12)

    # Metallic trim / buckles directly from Mojang vanilla MERS + gold color cue for Evoker
    gold_van = (ctx.van_rgb[..., 0].astype(int) > 155) & (ctx.van_rgb[..., 1].astype(int) > 125) & (ctx.van_rgb[..., 2].astype(int) < 115)
    metal_van = (ctx.van_mers[..., 0] > 25) | (gold_van if is_evoker else False)
    metal_m = ctx.map_van_mask(metal_van, smooth_px=0.5)

    # Weathered neutral gray illager skin (R≈G≈B in 115..190)
    diff_rg = np.abs(ctx.van_rgb[..., 0].astype(int) - ctx.van_rgb[..., 1].astype(int))
    diff_gb = np.abs(ctx.van_rgb[..., 1].astype(int) - ctx.van_rgb[..., 2].astype(int))
    skin_van = (diff_rg < 20) & (diff_gb < 20) & (ctx.van_rgb[..., 0] > 110) & (ctx.van_rgb[..., 0] < 205) & (~metal_van)
    skin_m = ctx.map_van_mask(skin_van, smooth_px=1.0)
    robe_m = np.clip(1.0 - np.maximum(skin_m, metal_m), 0.0, 1.0)

    h_skin, s_skin = _field_skin_undead(ctx, pores=30, seed_off=19)
    if is_pillager:
        h_robe, s_robe = _field_leather(ctx, cells=26, seed_off=33)
    else:
        h_robe, s_robe = _field_weave(ctx, density=52 if is_evoker else 44, seed_off=33)
    h_met, s_met = _field_metal_forged(ctx, rivets=False, brushed=True, seed_off=51)

    rgb = _modulate_rgb(rgb, s_skin, skin_m)
    rgb = _modulate_rgb(rgb, s_robe, robe_m)
    rgb = _modulate_rgb(rgb, s_met, metal_m)
    if is_evoker:
        # Radiant metallic 24k gold embroidery trim
        gold_col = np.array([242.0, 206.0, 88.0], dtype=np.float32)
        rgb = _blend_rgb(rgb, np.broadcast_to(gold_col, rgb.shape), metal_m * 0.45)

    height = _blend_scalar(h_robe, h_skin, skin_m)
    height = _blend_scalar(height, np.clip(0.55 + 0.45 * h_met, 0.0, 1.0), metal_m)

    met = _blend_scalar(met, 0.95 if is_evoker else 0.88, metal_m)
    rgh = _blend_scalar(0.68 if is_pillager else 0.84, 0.62, skin_m)
    rgh = _blend_scalar(rgh, 0.18 if is_evoker else 0.26, metal_m)
    sub = _blend_scalar(0.08 * robe_m, 0.24, skin_m)
    sub = _blend_scalar(sub, 0.0, metal_m)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.0, ao_strength=0.20, sat=1.15)


def synth_ravager(ctx: MobContext) -> pbr.PBRMaterial:
    """Ravager: thick riveted forged dark-iron war armor (metallic=0.90) over scarred tough gray battle hide!"""
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.74, base_sub=0.0)

    # Armor plates & chains directly from Mojang vanilla MERS (1347 metallic pixels!)
    armor_m = ctx.map_van_mask(ctx.van_mers[..., 0] > 20, smooth_px=0.6)
    # Pale ivory horns (high brightness low sat)
    horn_van = (ctx.van_rgb[..., 0] > 165) & (ctx.van_rgb[..., 1] > 155) & (ctx.van_rgb[..., 2] > 140) & (ctx.van_mers[..., 0] <= 20)
    horn_m = ctx.map_van_mask(horn_van, smooth_px=0.8)
    hide_m = np.clip(1.0 - np.maximum(armor_m, horn_m), 0.0, 1.0)

    h_armor, s_armor = _field_metal_forged(ctx, rivets=True, brushed=True, seed_off=17)
    h_hide, s_hide = _field_leather(ctx, cells=22, seed_off=37)
    scars = ngen.ridged_fbm((ctx.th, ctx.tw), period=ctx.period(10), octaves=4, seed=ctx.seed + 53)
    h_hide = np.clip(0.75 * h_hide + 0.25 * scars, 0.0, 1.0)
    h_horn, s_horn, _ = _field_bone(ctx, crack_strength=0.16, seed_off=67)

    rgb = _modulate_rgb(rgb, s_hide, hide_m)
    rgb = _modulate_rgb(rgb, s_armor, armor_m)
    rgb = _modulate_rgb(rgb, s_horn, horn_m)

    height = _blend_scalar(h_hide, np.clip(0.50 + 0.50 * h_armor, 0.0, 1.0), armor_m)
    height = _blend_scalar(height, h_horn, horn_m)

    met = _blend_scalar(met, 0.90, armor_m)
    rgh = _blend_scalar(0.76 - 0.10 * h_hide, 0.26 + 0.10 * (1.0 - h_armor), armor_m)
    rgh = _blend_scalar(rgh, 0.38, horn_m)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.4, ao_strength=0.22, sat=1.12, contrast=1.08)


def synth_guardian(ctx: MobContext) -> pbr.PBRMaterial:
    """Guardian, Elder Guardian, and Guardian Beam."""
    if ctx.mob_id == "guardian_beam":
        rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.12, base_sub=0.0)
        sh = (ctx.th, ctx.tw)
        beam = ngen.anisotropic_grain(sh, direction="vertical", freq_along=4, freq_across=24, warp_amp=0.04, octaves=4, seed=ctx.seed + 11)
        pulse = ngen.ridged_fbm(sh, period=ctx.period(8), octaves=4, seed=ctx.seed + 29)
        core = np.clip(0.55 * beam + 0.45 * pulse, 0.0, 1.0)
        # Prismatic crystalline energy core (white-gold to pale aqua shimmer)
        prism = np.empty_like(rgb)
        prism[..., 0] = 205.0 + 50.0 * core
        prism[..., 1] = 230.0 + 25.0 * core
        prism[..., 2] = 225.0 + 30.0 * pulse
        rgb = 0.45 * rgb + 0.55 * prism
        emi = np.clip(0.85 + 0.15 * core, 0.0, 1.0).astype(np.float32)
        return finalize_mob_material(ctx, rgb, core, met, emi, rgh, sub, normal_strength=2.2, ao_strength=0.0, micro_speckle=0.01, sat=1.16)

    is_elder = (ctx.mob_id == "guardian_elder")
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.38, base_sub=0.0)

    # Verified Guardian UV regions (from guardian.geo.json):
    # - Cyclops eye pupil cube: x in [8..14), y in [0..3)
    # - Spines cube: x in [0..8), y in [0..11)
    eye_m = ctx.uv_box(8, 0, 14, 3, smooth_px=0.4)
    # Also include glossy sclera eye socket center (white sclera on front face x=16..28, y=16..28)
    sclera_van = ctx.van_active & (ctx.van_rgb[..., 0] > 195) & (ctx.van_rgb[..., 1] > 195) & (ctx.van_rgb[..., 2] > 195)
    sclera_box = np.zeros((ctx.vh, ctx.vw), dtype=bool)
    sclera_box[16:28, 16:28] = True
    sclera_m = ctx.map_van_mask(sclera_van & sclera_box, smooth_px=0.6)
    spine_m = ctx.uv_box(0, 0, 8, 11, smooth_px=0.6)
    body_m = np.clip(1.0 - np.maximum(np.maximum(eye_m, spine_m), sclera_m), 0.0, 1.0)

    h_scale, s_scale, cid = _field_scales(ctx, cells=26, warp_amp=0.03, seed_off=19)
    h_spine, s_spine, _ = _field_bone(ctx, crack_strength=0.14, seed_off=41)
    dome = _eye_dome_height(eye_m)

    # Iridescent prismarine fish-scales shimmer
    rgb = _modulate_rgb(rgb, s_scale, body_m)
    if is_elder:
        # Ancient pearlescent lavender-aqua iridescence on Elder Guardian scales
        pearl = np.empty_like(rgb)
        pearl[..., 0] = 195.0 + 30.0 * cid
        pearl[..., 1] = 205.0 + 25.0 * (1.0 - cid)
        pearl[..., 2] = 215.0 + 30.0 * cid
        rgb = _blend_rgb(rgb, pearl, body_m * 0.16)
    else:
        # Vibrant oceanic teal-turquoise prismarine scale iridescence
        aqua = np.empty_like(rgb)
        aqua[..., 0] = 55.0 + 35.0 * cid
        aqua[..., 1] = 158.0 + 48.0 * cid
        aqua[..., 2] = 148.0 + 52.0 * (1.0 - cid)
        rgb = _blend_rgb(rgb, aqua, body_m * 0.22)

    rgb = _modulate_rgb(rgb, s_spine, spine_m)

    # Piercing glowing cyclops eye!
    if is_elder:
        eye_col = np.empty_like(rgb)
        eye_col[..., 0] = 225.0 + 30.0 * dome
        eye_col[..., 1] = 180.0 + 65.0 * dome
        eye_col[..., 2] = 240.0 + 15.0 * dome
    else:
        eye_col = np.empty_like(rgb)
        eye_col[..., 0] = 225.0 + 30.0 * dome
        eye_col[..., 1] = 22.0 + 65.0 * (dome ** 2)
        eye_col[..., 2] = 28.0 + 35.0 * (dome ** 2)
    rgb = _blend_rgb(rgb, eye_col, eye_m * 0.72)

    height = _blend_scalar(h_scale, h_spine, spine_m)
    height = _blend_scalar(height, 0.52 + 0.48 * dome, eye_m)
    height = _blend_scalar(height, 0.56, sclera_m)

    # Slight pearlescent metallic shimmer on scale edges
    met = _blend_scalar(0.22 * body_m * h_scale, 0.0, np.maximum(eye_m, spine_m))
    rgh = _blend_scalar(0.30 + 0.16 * (1.0 - h_scale), 0.56, spine_m)
    rgh = _blend_scalar(rgh, 0.08, np.maximum(eye_m, sclera_m))
    emi = np.clip(eye_m * (0.88 + 0.12 * dome) + sclera_m * 0.28, 0.0, 1.0)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.2, ao_strength=0.18, sat=1.20)


def synth_warden_family(ctx: MobContext) -> pbr.PBRMaterial:
    """Warden body + ALL 6 bioluminescent / heart / ears / tendrils / pulsating_spots layers."""
    mid = ctx.mob_id
    if mid == "warden/warden":
        rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.44, base_sub=0.10)

        # Pale bony ribcage & horns vs dark ribbed sculk carapace vs cyan glowing highlights
        bone_van = ctx.van_active & (ctx.van_rgb[..., 0] > 145) & (ctx.van_rgb[..., 1] > 140) & (ctx.van_rgb[..., 2] > 110)
        glow_van = ctx.van_active & ((ctx.van_mers[..., 1] > 0) | ((ctx.van_rgb[..., 1].astype(int) > 115) & (ctx.van_rgb[..., 2].astype(int) > 120) & (ctx.van_rgb[..., 0].astype(int) < 75)))
        bone_m = ctx.map_van_mask(bone_van, smooth_px=0.8)
        glow_m = ctx.map_van_mask(glow_van, smooth_px=0.6)
        sculk_m = np.clip(1.0 - np.maximum(bone_m, glow_m), 0.0, 1.0)

        sh = (ctx.th, ctx.tw)
        h_bone, s_bone, _ = _field_bone(ctx, crack_strength=0.28, seed_off=17)
        # Organic ribbed fleshy-stone sculk carapace with flowing deep-dark tendrils
        sculk_vor = ngen.voronoi(sh, cells=ctx.period(38), jitter=0.90, warp_amp=0.06, warp_period=ctx.period(6), seed=ctx.seed + 31, need_f2=False, need_edge=False)
        sculk_ribs = ngen.domain_warp_fbm(sh, period=ctx.period(10), octaves=5, warp_amp=0.12, seed=ctx.seed + 47, mode="ridged")
        sculk_flow = ngen.domain_warp_fbm(sh, period=ctx.period(8), octaves=4, warp_amp=0.10, seed=ctx.seed + 53)
        sculk_pores = 1.0 - np.clip(sculk_vor.f1 * 0.85, 0.0, 1.0)
        h_sculk = np.clip(0.46 * sculk_ribs + 0.34 * sculk_flow + 0.20 * sculk_pores, 0.0, 1.0)
        s_sculk = (0.85 + 0.20 * sculk_ribs + 0.10 * (sculk_flow - 0.5) + 0.05 * (sculk_vor.cell_id - 0.5)).astype(np.float32)

        h_vein, plasma = _field_energy_plasma(ctx, period=12, seed_off=61)

        rgb = _modulate_rgb(rgb, s_sculk, sculk_m)
        rgb = _modulate_rgb(rgb, s_bone, bone_m)
        # Subtle deep-dark turquoise bioluminescent gleam on sculk veins
        cyan = np.empty_like(rgb)
        cyan[..., 0] = 22.0 + 68.0 * plasma
        cyan[..., 1] = 210.0 + 45.0 * plasma
        cyan[..., 2] = 220.0 + 35.0 * plasma
        rgb = _blend_rgb(rgb, cyan, glow_m * 0.65)

        height = _blend_scalar(h_sculk, h_bone, bone_m)
        height = _blend_scalar(height, np.clip(0.55 + 0.40 * h_vein, 0.0, 1.0), glow_m)

        rgh = _blend_scalar(0.34 + 0.22 * (1.0 - sculk_ribs), 0.62, bone_m)
        rgh = _blend_scalar(rgh, 0.12, glow_m)
        emi = np.clip(glow_m * (0.78 + 0.22 * plasma), 0.0, 1.0)
        sub = _blend_scalar(0.14 * sculk_m, 0.04, bone_m)
        sub = _blend_scalar(sub, 0.30, glow_m)

        return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.4, ao_strength=0.22, sat=1.18)

    # All 6 Warden bioluminescent / emissive overlay layers!
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.14, base_sub=0.35 if ctx.pbr_mode == "mers" else 0.0)
    h_e, plasma = _field_energy_plasma(ctx, period=14, seed_off=23)
    dome = _eye_dome_height(ctx.active_hd.astype(np.float32))

    # Vivid electric cyan-turquoise soul-fire palette (rich luminous variation inside every active UV patch!)
    is_heart = (mid == "warden/warden_heart")
    is_biolum = (mid == "warden/warden_bioluminescent_layer")
    core = np.clip(0.55 * dome + 0.45 * plasma, 0.0, 1.0)

    soul = np.empty_like(rgb)
    if is_biolum:
        # Subtle translucent deep turquoise filigree layer
        soul[..., 0] = 16.0 + 70.0 * core
        soul[..., 1] = 155.0 + 85.0 * core
        soul[..., 2] = 168.0 + 82.0 * core
        rgb = 0.25 * rgb + 0.75 * soul
        emi = np.clip(0.80 + 0.20 * core, 0.0, 1.0).astype(np.float32)
    elif is_heart:
        # Blazing soul-fire chamber with hot cyan-white center
        soul[..., 0] = 30.0 + 185.0 * (core ** 1.4)
        soul[..., 1] = 215.0 + 40.0 * core
        soul[..., 2] = 228.0 + 27.0 * core
        rgb = 0.20 * rgb + 0.80 * soul
        emi = np.clip(0.90 + 0.10 * core, 0.0, 1.0).astype(np.float32)
    else:
        # Ears, tendrils, pulsating spots 1 & 2
        boost = 1.08 if "spots_2" in mid else 1.0
        soul[..., 0] = np.clip(18.0 + 135.0 * (core ** 1.3) * boost, 0.0, 255.0)
        soul[..., 1] = np.clip(195.0 + 60.0 * core * boost, 0.0, 255.0)
        soul[..., 2] = np.clip(210.0 + 45.0 * core * boost, 0.0, 255.0)
        rgb = 0.25 * rgb + 0.75 * soul
        emi = np.clip(0.86 + 0.14 * core, 0.0, 1.0).astype(np.float32)

    height = np.clip(0.35 + 0.45 * dome + 0.20 * h_e, 0.0, 1.0).astype(np.float32)
    rgh = np.clip(0.10 + 0.14 * (1.0 - core), 0.06, 0.32).astype(np.float32)

    return finalize_mob_material(
        ctx, rgb, height, met, emi, rgh, sub,
        normal_strength=2.5, ao_strength=0.0, edge_strength=0.10,
        micro_speckle=0.012, micro_brush=0.012, sat=1.22,
    )


def synth_breeze(ctx: MobContext) -> pbr.PBRMaterial:
    """Breeze & Breeze Eyes: swirling storm-cloud wind ribbons + luminous glowing wind-spirit eyes."""
    if ctx.mob_id == "breeze/breeze_eyes":
        rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.10, base_sub=0.0)
        dome = _eye_dome_height(ctx.active_hd.astype(np.float32))
        glow = np.empty_like(rgb)
        glow[..., 0] = 240.0 + 15.0 * dome
        glow[..., 1] = 232.0 + 23.0 * dome
        glow[..., 2] = 195.0 + 60.0 * dome
        rgb = 0.42 * rgb + 0.58 * glow
        emi = np.clip(0.86 + 0.14 * dome, 0.0, 1.0).astype(np.float32)
        return finalize_mob_material(ctx, rgb, 0.45 + 0.55 * dome, met, emi, rgh, sub, normal_strength=2.2, ao_strength=0.0, sat=1.16)

    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.42, base_sub=0.0)
    sh = (ctx.th, ctx.tw)
    swirl = ngen.domain_warp_fbm(sh, period=ctx.period(6), octaves=5, warp_period=ctx.period(3), warp_amp=0.18, seed=ctx.seed + 17, warp_levels=2)
    ribbons = ngen.anisotropic_grain(sh, direction="horizontal", freq_along=4, freq_across=20, warp_amp=0.08, octaves=4, seed=ctx.seed + 31)
    # Trial-chamber metallic brow band (darker cool slate-blue accents)
    brow_m = ctx.map_van_mask((ctx.van_rgb[..., 0] < 95) & (ctx.van_rgb[..., 2] > ctx.van_rgb[..., 0] + 15), smooth_px=0.8)

    wind_h = np.clip(0.55 * swirl + 0.45 * ribbons, 0.0, 1.0)
    rgb = _modulate_rgb(rgb, 0.88 + 0.24 * wind_h)
    height = wind_h
    met = _blend_scalar(0.10 * wind_h, 0.65, brow_m)
    rgh = _blend_scalar(0.36 + 0.20 * (1.0 - swirl), 0.26, brow_m)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=2.8, ao_strength=0.15, sat=1.16)


def synth_creaking(ctx: MobContext) -> pbr.PBRMaterial:
    """Creaking & Creaking Eyes: gnarled furrowed pale-oak bark carapace + incandescent molten-amber resin eyes!"""
    if ctx.mob_id == "creaking/creaking_eyes":
        rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.08, base_sub=0.0)
        dome = _eye_dome_height(ctx.active_hd.astype(np.float32))
        amber = np.empty_like(rgb)
        amber[..., 0] = 250.0 + 5.0 * dome
        amber[..., 1] = 145.0 + 95.0 * dome
        amber[..., 2] = 22.0 + 90.0 * (dome ** 2)
        rgb = 0.25 * rgb + 0.75 * amber
        emi = np.clip(0.92 + 0.08 * dome, 0.0, 1.0).astype(np.float32)
        return finalize_mob_material(ctx, rgb, 0.45 + 0.55 * dome, met, emi, rgh, sub, normal_strength=2.6, ao_strength=0.0, sat=1.22)

    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.86, base_sub=0.0)
    eye_m = ctx.map_van_mask((ctx.van_mers[..., 1] > 10) | ((ctx.van_rgb[..., 0] > 195) & (ctx.van_rgb[..., 1] > 90) & (ctx.van_rgb[..., 2] < 75)), smooth_px=0.4)
    bark_m = np.clip(1.0 - eye_m, 0.0, 1.0)

    sh = (ctx.th, ctx.tw)
    bark = ngen.anisotropic_grain(sh, direction="vertical", freq_along=6, freq_across=36, warp_amp=0.055, octaves=5, ring_freq=6, ring_amp=0.22, seed=ctx.seed + 19)
    furrows = ngen.ridged_fbm(sh, period=ctx.period(14), octaves=5, seed=ctx.seed + 41)
    bark_h = np.clip(0.58 * bark + 0.42 * furrows, 0.0, 1.0)
    dome = _eye_dome_height(eye_m)

    rgb = _modulate_rgb(rgb, 0.84 + 0.28 * bark_h, bark_m)
    amber = np.empty_like(rgb)
    amber[..., 0] = 255.0
    amber[..., 1] = 148.0 + 92.0 * dome
    amber[..., 2] = 26.0 + 85.0 * (dome ** 2)
    rgb = _blend_rgb(rgb, amber, eye_m * 0.75)

    height = _blend_scalar(bark_h, 0.55 + 0.45 * dome, eye_m)
    rgh = _blend_scalar(0.84 + 0.12 * (1.0 - furrows), 0.10, eye_m)
    emi = np.clip(eye_m * (0.92 + 0.08 * dome), 0.0, 1.0)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.6, ao_strength=0.22, sat=1.12)


def synth_blaze(ctx: MobContext) -> pbr.PBRMaterial:
    """Blaze: incandescent molten-gold rods (high metallic golden bands + fiery glowing core emissive=0.95)!"""
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.24, base_sub=0.0)

    sh = (ctx.th, ctx.tw)
    # Brushed forged golden bands + blazing molten plasma flow
    brush = ngen.anisotropic_grain(sh, direction="vertical", freq_along=4, freq_across=34, warp_amp=0.025, octaves=4, seed=ctx.seed + 13)
    flame = ngen.domain_warp_fbm(sh, period=ctx.period(10), octaves=5, warp_amp=0.11, seed=ctx.seed + 37, mode="ridged")

    # Classify hot white-yellow flame/core vs cooler molten bronze/gold rods
    hot_m = ngen.smoothstep(0.52, 0.88, ctx.luma_hd)
    dark_eye = ngen.smoothstep(0.24, 0.10, ctx.luma_hd)
    band_m = np.clip((1.0 - hot_m) * (1.0 - dark_eye), 0.0, 1.0)

    rgb = _modulate_rgb(rgb, 0.90 + 0.20 * brush, band_m)
    # Incandescent solar gold core glow
    solar = np.empty_like(rgb)
    solar[..., 0] = 255.0
    solar[..., 1] = 210.0 + 45.0 * flame
    solar[..., 2] = 65.0 + 150.0 * (hot_m * flame)
    rgb = _blend_rgb(rgb, solar, hot_m * 0.45)

    height = np.clip(0.52 * brush + 0.32 * flame + 0.16 * ctx.luma_hd, 0.0, 1.0).astype(np.float32)
    met = np.clip(0.84 * band_m, 0.0, 0.92).astype(np.float32)
    rgh = _blend_scalar(0.22 + 0.12 * (1.0 - brush), 0.10, hot_m)
    emi = np.clip((0.55 + 0.45 * hot_m) * (1.0 - 0.55 * dark_eye) * (0.88 + 0.12 * flame), 0.0, 1.0).astype(np.float32)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=2.8, ao_strength=0.10, sat=1.22)


def synth_ghast(ctx: MobContext) -> pbr.PBRMaterial:
    """Ghast & Ghast Shooting (128x64 -> 1028x514 exact!): ethereal tear-streaked ivory hide + blazing shooting eyes/mouth!"""
    is_shooting = (ctx.mob_id == "ghast/ghast_shooting")
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.66, base_sub=0.52)

    sh = (ctx.th, ctx.tw)
    # Ethereal misty ghostly hide + silky weeping vertical tear streaks
    mist = ngen.domain_warp_fbm(sh, period=ctx.period(8), octaves=5, warp_amp=0.10, seed=ctx.seed + 19)
    tears = ngen.anisotropic_grain(sh, direction="vertical", freq_along=4, freq_across=32, warp_amp=0.03, octaves=4, seed=ctx.seed + 41)

    # Tear tracks are cooler soft gray-blue streaks (luma 0.65..0.85, lower than ivory ~0.92)
    tear_m = ctx.map_van_mask((ctx.van_rgb[..., 0] < 228) & (ctx.van_rgb[..., 0] > 140), smooth_px=1.2)

    if is_shooting:
        # CRITICAL Bedrock rule: ghast_shooting glowing crimson eyes & roaring mouth have alpha == 0 + MERS emissive > 0!
        fire_van = (ctx.van_alpha == 0) | (ctx.van_mers[..., 1] > 0) | ((ctx.van_rgb[..., 0] > 160) & (ctx.van_rgb[..., 1] < 85))
        fire_m = ctx.map_van_mask(fire_van, smooth_px=0.3)
    else:
        fire_m = np.zeros(sh, dtype=np.float32)

    hide_m = np.clip(1.0 - fire_m, 0.0, 1.0)
    h_hide = np.clip(0.55 * mist + 0.30 * tears + 0.15 * ctx.luma_hd, 0.0, 1.0)
    rgb = _modulate_rgb(rgb, 0.93 + 0.12 * mist + 0.06 * (tears - 0.5), hide_m)

    if is_shooting:
        dome = _eye_dome_height(fire_m)
        flame = ngen.ridged_fbm(sh, period=ctx.period(16), octaves=4, seed=ctx.seed + 67)
        fire_col = np.empty_like(rgb)
        fire_col[..., 0] = 255.0
        fire_col[..., 1] = 35.0 + 135.0 * np.clip(0.65 * dome + 0.35 * flame, 0.0, 1.0)
        fire_col[..., 2] = 12.0 + 48.0 * (dome ** 2)
        rgb = _blend_rgb(rgb, fire_col, fire_m * 0.78)
        height = _blend_scalar(h_hide, 0.35 + 0.50 * dome + 0.15 * flame, fire_m)
        emi = np.clip(fire_m * (0.92 + 0.08 * dome), 0.0, 1.0)
    else:
        height = h_hide

    # Glossy wet weeping tear tracks vs soft ghostly misty hide
    rgh = _blend_scalar(0.64 + 0.14 * (1.0 - mist), 0.24, tear_m * hide_m)
    rgh = _blend_scalar(rgh, 0.10, fire_m)
    sub = _blend_scalar(0.46 + 0.20 * mist, 0.18, fire_m)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=2.3, ao_strength=0.14, sat=1.12)


def synth_magma_cube(ctx: MobContext) -> pbr.PBRMaterial:
    """Magma Cube v2 (64x64) & v1 (64x32): cracked charred basalt crust split open by glowing molten lava cracks!"""
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.86, base_sub=0.0)

    # Exact lava pixels: vanilla alpha == 29 OR vanilla MERS emissive > 0 OR bright fiery orange/yellow RGB!
    lava_van = (
        ((ctx.van_alpha > 0) & (ctx.van_alpha <= 50))
        | (ctx.van_mers[..., 1] > 0)
        | ((ctx.van_rgb[..., 0].astype(int) > 130) & (ctx.van_rgb[..., 1].astype(int) > 45))
    ) & ctx.van_active
    lava_m = ctx.map_van_mask(lava_van, smooth_px=0.5)
    crust_m = np.clip(1.0 - lava_m, 0.0, 1.0)

    sh = (ctx.th, ctx.tw)
    # Sharp polygonal charred basalt crust slabs
    vor = ngen.voronoi(sh, cells=ctx.period(16), jitter=0.82, warp_amp=0.04, warp_period=ctx.period(6), seed=ctx.seed + 13)
    slab = ngen.smoothstep(0.02, 0.16, vor.edge)
    crust_crack = 1.0 - ngen.smoothstep(0.0, 0.08, vor.edge)
    basalt_grain = ngen.fbm(sh, period=ctx.period(22), octaves=5, seed=ctx.seed + 31)
    # Turbulent incandescent molten magma veins
    magma_flow = ngen.domain_warp_fbm(sh, period=ctx.period(10), octaves=4, warp_amp=0.12, seed=ctx.seed + 47)

    rgb = _modulate_rgb(rgb, 0.82 + 0.26 * slab + 0.14 * (basalt_grain - 0.5), crust_m)
    # Molten glowing ember micro-cracks peeking through basalt crust + roaring incandescent lava core!
    lava_col = np.empty_like(rgb)
    lava_col[..., 0] = 255.0
    lava_col[..., 1] = 105.0 + 145.0 * magma_flow
    lava_col[..., 2] = 16.0 + 110.0 * (magma_flow ** 2)
    rgb = _blend_rgb(rgb, lava_col, lava_m * 0.82)
    rgb = _blend_rgb(rgb, lava_col, crust_m * crust_crack * 0.52)

    h_crust = np.clip(0.55 * slab + 0.30 * basalt_grain + 0.15, 0.0, 1.0)
    h_lava = np.clip(0.20 + 0.25 * magma_flow, 0.0, 1.0)
    height = _blend_scalar(h_crust, h_lava, lava_m)

    rgh = _blend_scalar(0.84 + 0.12 * (1.0 - basalt_grain), 0.16, lava_m)
    emi = np.clip(lava_m * (0.86 + 0.14 * magma_flow) + crust_m * crust_crack * 0.42, 0.0, 1.0).astype(np.float32)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.6, ao_strength=0.22, sat=1.22)


def synth_piglin_hoglin_family(ctx: MobContext) -> pbr.PBRMaterial:
    """Piglin, Piglin Brute, Zombified Piglin, Hoglin, Zoglin: bristled hide, stitched leather, 24k gold, ivory tusks, undead rot."""
    fam = ctx.family
    is_undead = fam in ("zombified_piglin", "zoglin")
    is_boar = fam in ("hoglin", "zoglin")

    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.74, base_sub=0.22)

    # 1. Metallic 24k Gold bracers/buckles/earrings (from Mojang MERS + vivid warm yellow-gold color!)
    gold_color = (ctx.van_rgb[..., 0].astype(int) > 175) & (ctx.van_rgb[..., 1].astype(int) > 130) & (ctx.van_rgb[..., 2].astype(int) < 90)
    gold_van = ((ctx.van_mers[..., 0] > 40) | gold_color) if not is_boar else np.zeros((ctx.vh, ctx.vw), dtype=bool)
    gold_m = ctx.map_van_mask(gold_van, smooth_px=0.4)

    # 2. Ivory tusks & exposed bone (high luma neutral/warm ivory)
    tusk_van = (ctx.van_rgb[..., 0] > 205) & (ctx.van_rgb[..., 1] > 195) & (ctx.van_rgb[..., 2] > 165) & (~gold_van)
    tusk_m = ctx.map_van_mask(tusk_van, smooth_px=0.5)

    # 3. Exposed green undead rot on Zombified Piglin / Zoglin
    if is_undead:
        rot_van = (ctx.van_rgb[..., 1].astype(int) > ctx.van_rgb[..., 0].astype(int) + 6) & (ctx.van_rgb[..., 1].astype(int) > ctx.van_rgb[..., 2].astype(int) + 8)
        rot_m = ctx.map_van_mask(rot_van, smooth_px=1.0)
    else:
        rot_m = np.zeros((ctx.th, ctx.tw), dtype=np.float32)

    # 4. Stitched crimson/brown leather tunics & dark armor on Piglins (darker/cooler than pink skin)
    if not is_boar:
        leather_van = (ctx.van_rgb[..., 0] < 135) & (~gold_van) & (~tusk_van) & (ctx.van_rgb[..., 1] < 95)
        leather_m = ctx.map_van_mask(leather_van, smooth_px=1.0) * (1.0 - rot_m)
    else:
        leather_m = np.zeros((ctx.th, ctx.tw), dtype=np.float32)

    hide_m = np.clip(1.0 - np.maximum.reduce([gold_m, tusk_m, rot_m, leather_m]), 0.0, 1.0)

    h_hide, s_hide = _field_bristle_fur(ctx, seed_off=17)
    h_leath, s_leath = _field_leather(ctx, cells=26, seed_off=33)
    h_gold, s_gold = _field_metal_forged(ctx, rivets=False, brushed=True, seed_off=49)
    h_tusk, s_tusk, _ = _field_bone(ctx, crack_strength=0.14, seed_off=63)
    h_rot, s_rot = _field_skin_undead(ctx, pores=26, wet=True, seed_off=79)

    rgb = _modulate_rgb(rgb, s_hide, hide_m)
    rgb = _modulate_rgb(rgb, s_leath, leather_m)
    rgb = _modulate_rgb(rgb, s_gold, gold_m)
    rgb = _modulate_rgb(rgb, s_tusk, tusk_m)
    if is_undead:
        rgb = _modulate_rgb(rgb, s_rot, rot_m)
    if np.any(gold_m > 0.1):
        gold_col = np.array([250.0, 206.0, 68.0], dtype=np.float32)
        rgb = _blend_rgb(rgb, np.broadcast_to(gold_col, rgb.shape), gold_m * 0.35)

    height = _blend_scalar(h_hide, h_leath, leather_m)
    height = _blend_scalar(height, h_tusk, tusk_m)
    height = _blend_scalar(height, np.clip(0.55 + 0.45 * h_gold, 0.0, 1.0), gold_m)
    if is_undead:
        height = _blend_scalar(height, h_rot, rot_m)

    met = _blend_scalar(met, 0.96, gold_m)
    rgh = _blend_scalar(0.70 + 0.14 * (1.0 - h_hide), 0.64, leather_m)
    rgh = _blend_scalar(rgh, 0.34, tusk_m)
    rgh = _blend_scalar(rgh, 0.18, gold_m)
    if is_undead:
        rgh = _blend_scalar(rgh, 0.42, rot_m)

    sub = _blend_scalar(0.24 * hide_m + 0.14 * ctx.van_sub_hd, 0.06, leather_m)
    sub = _blend_scalar(sub, 0.12, tusk_m)
    if is_undead:
        sub = _blend_scalar(sub, 0.28, rot_m)
    sub = _blend_scalar(sub, 0.0, gold_m)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.1, ao_strength=0.20, sat=1.16)


def synth_ender_dragon(ctx: MobContext) -> pbr.PBRMaterial:
    """
    BOSS CROWN JEWEL — Ender Dragon & Dragon Exploding (256x256 -> 1028x1028)!
    Interlocking beveled obsidian-black Voronoi dragon scales with deep violet
    iridescence, taut veined leathery wing membranes, brushed metallic charcoal
    spine spikes, and radiant glowing magenta-purple faceted eyes!
    """
    if ctx.mob_id == "dragon/dragon_exploding":
        # High-res crystalline void-plasma shatter dissolve map preserving exact vanilla dissolve topology!
        rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.12, base_sub=0.0)
        sh = (ctx.th, ctx.tw)
        vor = ngen.voronoi(sh, cells=ctx.period(22), jitter=0.86, warp_amp=0.04, warp_period=ctx.period(6), seed=ctx.seed + 19)
        plasma = ngen.domain_warp_fbm(sh, period=ctx.period(12), octaves=4, warp_amp=0.10, seed=ctx.seed + 37, mode="ridged")
        shatter = ngen.smoothstep(0.02, 0.18, vor.edge)

        # Modulate ONLY mid-dissolve alpha slightly for crisp HD crystal fracture edges (keep 0 & 255 intact!)
        a_f = ctx.alpha_u8.astype(np.float32)
        mid = (a_f > 2.0) & (a_f < 253.0)
        a_mod = np.where(mid, np.clip(a_f + (shatter - 0.5) * 18.0 + (plasma - 0.5) * 10.0, 1.0, 254.0), a_f)
        alpha_out = np.clip(np.rint(a_mod), 0, 255).astype(np.uint8)

        # Radiant pale violet-white energy filigree (high brightness + non-flat variation!)
        vein = np.clip(0.55 * plasma + 0.45 * (1.0 - shatter), 0.0, 1.0)
        rgb[..., 0] = 228.0 + 27.0 * vein
        rgb[..., 1] = 185.0 + 70.0 * (vein ** 1.3)
        rgb[..., 2] = 242.0 + 13.0 * vein

        emi = np.clip(0.84 + 0.16 * vein, 0.0, 1.0).astype(np.float32)
        height = np.clip(0.40 + 0.35 * shatter + 0.25 * plasma, 0.0, 1.0).astype(np.float32)
        return finalize_mob_material(
            ctx, rgb, height, met, emi, rgh, sub,
            normal_strength=2.2, ao_strength=0.0, edge_strength=0.08,
            micro_speckle=0.01, micro_brush=0.01, sat=1.12,
            custom_alpha_u8=alpha_out,
        )

    # MAIN ENDER DRAGON (256x256 -> 1028x1028)
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.38, base_sub=0.0)

    # Exact semantic zones from Mojang's official dragon_mers.tga + RGB:
    # - Radiant glowing magenta eyes (86 vanilla pixels in dragon_mers E > 0)
    eye_m = ctx.map_van_mask(ctx.van_mers[..., 1] > 10, smooth_px=0.3)
    # - Taut veined wing membranes (4406 vanilla pixels in dragon_mers S > 20)
    wing_m = ctx.map_van_mask((ctx.van_mers[..., 3] > 20) & (ctx.van_mers[..., 1] == 0), smooth_px=0.8)
    # - Brushed metallic charcoal-gray spine spikes / horns / claws (neutral gray R>72)
    spike_van = ctx.van_active & (ctx.van_rgb[..., 0] > 72) & (np.abs(ctx.van_rgb[..., 0].astype(int) - ctx.van_rgb[..., 2].astype(int)) < 25) & (ctx.van_mers[..., 1] == 0)
    spike_m = ctx.map_van_mask(spike_van, smooth_px=0.6)
    # - Interlocking obsidian-black dragon scales (everything else active: body, head, neck, legs, tail!)
    scale_m = np.clip(1.0 - np.maximum.reduce([eye_m, wing_m, spike_m]), 0.0, 1.0)

    sh = (ctx.th, ctx.tw)
    # 1. Interlocking beveled obsidian dragon scales (dense crisp Voronoi scales!)
    h_scale, s_scale, cid = _field_scales(ctx, cells=44, warp_amp=0.025, seed_off=17)
    # 2. Taut leathery wing membrane with dramatic branching veins
    wing_vein = ngen.domain_warp_fbm(sh, period=ctx.period(14), octaves=5, warp_amp=0.10, seed=ctx.seed + 37, mode="ridged")
    wing_leath = ngen.anisotropic_grain(sh, direction="horizontal", freq_along=8, freq_across=42, warp_amp=0.04, octaves=4, seed=ctx.seed + 53)
    h_wing = np.clip(0.55 * wing_vein + 0.45 * wing_leath, 0.0, 1.0)
    # 3. Brushed forged charcoal-steel spine spikes & horns
    h_spike, s_spike = _field_metal_forged(ctx, rivets=False, brushed=True, seed_off=71)
    # 4. Faceted radiant magenta eyes
    dome = _eye_dome_height(eye_m)

    # Apply rich scale shading + subtle deep obsidian-violet iridescence on scale crowns!
    rgb = _modulate_rgb(rgb, s_scale, scale_m)
    irid_violet = np.empty_like(rgb)
    irid_violet[..., 0] = 36.0 + 38.0 * cid
    irid_violet[..., 1] = 14.0 + 16.0 * (1.0 - cid)
    irid_violet[..., 2] = 58.0 + 52.0 * cid
    rgb = _blend_rgb(rgb, irid_violet, scale_m * ngen.smoothstep(0.45, 0.90, h_scale) * 0.34)

    # Wing membrane shading + subtle dark plum capillary glow
    rgb = _modulate_rgb(rgb, 0.84 + 0.28 * h_wing, wing_m)
    wing_tint = np.array([34.0, 18.0, 46.0], dtype=np.float32)
    rgb = _blend_rgb(rgb, np.broadcast_to(wing_tint, rgb.shape), wing_m * ngen.smoothstep(0.60, 0.90, wing_vein) * 0.25)

    # Brushed steel spikes
    rgb = _modulate_rgb(rgb, s_spike, spike_m)

    # Radiant glowing purple-magenta faceted eyes!
    mag_eye = np.empty_like(rgb)
    mag_eye[..., 0] = 225.0 + 30.0 * dome
    mag_eye[..., 1] = 65.0 + 135.0 * (dome ** 1.6)
    mag_eye[..., 2] = 250.0 + 5.0 * dome
    rgb = _blend_rgb(rgb, mag_eye, eye_m * 0.72)

    height = _blend_scalar(h_scale, h_wing, wing_m)
    height = _blend_scalar(height, np.clip(0.45 + 0.55 * h_spike, 0.0, 1.0), spike_m)
    height = _blend_scalar(height, 0.55 + 0.45 * dome, eye_m)

    # Physical metallic / roughness calibration:
    # Obsidian scales: semi-metallic glossy dark mineral (M=0.58 on crowns, R=0.26..0.42)
    # Spine spikes: brushed charcoal metal (M=0.84, R=0.24)
    # Wing membranes: matte-satin stretched leather (M=0.04, R=0.58)
    # Eyes: mirror-glossy incandescent emissive (E=1.0, R=0.05)
    met = _blend_scalar(0.42 + 0.26 * h_scale, 0.04, wing_m)
    met = _blend_scalar(met, 0.84, spike_m)
    met = _blend_scalar(met, 0.0, eye_m)

    rgh = _blend_scalar(0.24 + 0.20 * (1.0 - h_scale), 0.58 - 0.12 * wing_vein, wing_m)
    rgh = _blend_scalar(rgh, 0.24, spike_m)
    rgh = _blend_scalar(rgh, 0.05, eye_m)

    emi = np.clip(eye_m * (0.92 + 0.08 * dome), 0.0, 1.0).astype(np.float32)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.5, ao_strength=0.20, edge_strength=0.14, sat=1.18, contrast=1.08)


def synth_wither_boss(ctx: MobContext) -> pbr.PBRMaterial:
    """
    BOSS CROWN JEWEL — Wither, Wither Invulnerable, and Wither Armor Blue!
    Charred necrotic triple-skull & ribcage bone carvings with haunted blue-white
    necrotic core glow and crackling invulnerable energy aura!
    """
    mid = ctx.mob_id
    if mid == "wither_boss/wither_armor_blue":
        rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.14, base_sub=0.0)
        h_e, plasma = _field_energy_plasma(ctx, period=8, seed_off=29)
        bolt = ngen.smoothstep(0.50, 0.90, plasma)
        # Haunted necrotic sapphire-ice soul shield arcs (distinct from Creeper electric cyan!)
        soul = np.empty_like(rgb)
        soul[..., 0] = 68.0 + 185.0 * bolt
        soul[..., 1] = 148.0 + 107.0 * plasma
        soul[..., 2] = 240.0 + 15.0 * plasma
        rgb = 0.35 * rgb + 0.65 * soul
        emi = np.clip(0.72 + 0.28 * plasma, 0.0, 1.0).astype(np.float32)
        return finalize_mob_material(ctx, rgb, h_e, met, emi, rgh, sub, normal_strength=2.6, ao_strength=0.0, edge_strength=0.08, micro_speckle=0.01, sat=1.20)

    is_invuln = (mid == "wither_boss/wither_invulnerable")
    rgb, height, met, emi, rgh, sub = _empty_fields(ctx, base_rough=0.52, base_sub=0.0)

    h_bone, s_bone, cracks = _field_bone(ctx, crack_strength=0.36, seed_off=23)
    h_e, plasma = _field_energy_plasma(ctx, period=12, seed_off=59)

    # Haunted glowing pale blue-white eyes & skeletal core from vanilla MERS + bright eye/tooth pixels
    if is_invuln:
        bright_core = ctx.map_van_mask((ctx.van_rgb[..., 2] > 145) & (ctx.van_rgb[..., 0] > 95), smooth_px=0.5)
    else:
        bright_core = ctx.map_van_mask((ctx.van_mers[..., 1] > 0) | ((ctx.van_rgb[..., 0] > 110) & (ctx.van_rgb[..., 1] > 115)), smooth_px=0.4)

    bone_m = np.clip(1.0 - bright_core, 0.0, 1.0)
    rgb = _modulate_rgb(rgb, s_bone, bone_m)

    if is_invuln:
        # Spectral blue-white necrotic energy coursing through the armored Wither's cracked ribs!
        aura = np.empty_like(rgb)
        aura[..., 0] = 95.0 + 155.0 * plasma
        aura[..., 1] = 175.0 + 80.0 * plasma
        aura[..., 2] = 250.0 + 5.0 * plasma
        rgb = _blend_rgb(rgb, aura, 0.32 * cracks + 0.55 * bright_core)
        height = np.clip(0.78 * h_bone + 0.22 * h_e, 0.0, 1.0).astype(np.float32)
        met = np.clip(0.45 * bone_m * (1.0 - cracks), 0.0, 0.55).astype(np.float32)
        rgh = _blend_scalar(0.32 + 0.20 * cracks, 0.10, bright_core)
        emi = np.clip(0.42 + 0.38 * plasma * cracks + 0.58 * bright_core, 0.0, 1.0).astype(np.float32)
    else:
        # Charred necrotic bone + haunted blue-white eyes & subtle glowing hairline necrotic fissures!
        necro = np.empty_like(rgb)
        necro[..., 0] = 155.0 + 95.0 * plasma
        necro[..., 1] = 218.0 + 37.0 * plasma
        necro[..., 2] = 248.0 + 7.0 * plasma
        rgb = _blend_rgb(rgb, necro, bright_core * 0.65)
        rgb = _blend_rgb(rgb, necro, bone_m * cracks * plasma * 0.38)
        height = np.clip(0.84 * h_bone + 0.16 * ctx.luma_hd, 0.0, 1.0).astype(np.float32)
        met = np.clip(0.28 * bone_m * h_bone, 0.0, 0.35).astype(np.float32)
        rgh = _blend_scalar(0.48 + 0.24 * cracks, 0.08, bright_core)
        emi = np.clip(bright_core * (0.88 + 0.12 * plasma) + bone_m * cracks * plasma * 0.36, 0.0, 1.0).astype(np.float32)

    return finalize_mob_material(ctx, rgb, height, met, emi, rgh, sub, normal_strength=3.5, ao_strength=0.20, edge_strength=0.14, sat=1.16, contrast=1.08)


# ---------------------------------------------------------------------------
# Dispatcher Mapping Every Single One of the 50 Hostile & Boss Mob Entries
# ---------------------------------------------------------------------------

def dispatch_synthesizer(ctx: MobContext) -> pbr.PBRMaterial:
    fam = ctx.family
    if fam == "zombie":
        return synth_zombie(ctx)
    if fam == "husk":
        return synth_husk(ctx)
    if fam == "drowned":
        return synth_drowned(ctx)
    if fam in ("skeleton", "stray", "bogged", "wither_skeleton"):
        return synth_skeleton_family(ctx)
    if fam == "creeper":
        return synth_creeper(ctx)
    if fam in ("spider", "cave_spider"):
        return synth_spider(ctx)
    if fam == "enderman":
        return synth_enderman(ctx)
    if fam == "witch":
        return synth_witch(ctx)
    if fam == "slime":
        return synth_slime(ctx)
    if fam == "phantom":
        return synth_phantom(ctx)
    if fam in ("pillager", "vindicator", "evoker"):
        return synth_illager(ctx)
    if fam == "ravager":
        return synth_ravager(ctx)
    if fam in ("guardian", "elder_guardian"):
        return synth_guardian(ctx)
    if fam == "warden":
        return synth_warden_family(ctx)
    if fam == "breeze":
        return synth_breeze(ctx)
    if fam == "creaking":
        return synth_creaking(ctx)
    if fam == "blaze":
        return synth_blaze(ctx)
    if fam == "ghast":
        return synth_ghast(ctx)
    if fam == "magma_cube":
        return synth_magma_cube(ctx)
    if fam in ("piglin", "piglin_brute", "zombified_piglin", "hoglin", "zoglin"):
        return synth_piglin_hoglin_family(ctx)
    if fam == "ender_dragon":
        return synth_ender_dragon(ctx)
    if fam == "wither":
        return synth_wither_boss(ctx)
    raise ValueError(f"Unhandled hostile mob family {fam!r} for {ctx.mob_id!r}")


# ---------------------------------------------------------------------------
# Channel-Independent Safe Subpack Exporter (Zero Pillow RGBA Premultiply Bugs!)
# ---------------------------------------------------------------------------

def _resize_rgba_safe(
    rgba_ultra: np.ndarray,
    van_alpha: np.ndarray,
    tw: int,
    th: int,
    *,
    smooth_alpha: bool,
    unsharp: Optional[Tuple[float, int, int]] = None,
) -> np.ndarray:
    """
    Resize RGBA cleanly with ZERO Pillow alpha-premultiplication!
    - RGB resized independently with LANCZOS + optional crisp unsharp mask.
    - Alpha resized independently: NEAREST directly from vanilla alpha for discrete
      Bedrock sentinel masks (0, 3, 18, 29, 90, 126, 180, 191, 208, 255), or
      independent L-mode LANCZOS for smooth dissolve/bioluminescent layers.
    """
    rgb_img = Image.fromarray(rgba_ultra[..., :3], mode="RGB").resize((tw, th), Image.Resampling.LANCZOS)
    if unsharp is not None:
        r_rad, pct, thresh = unsharp
        rgb_img = rgb_img.filter(ImageFilter.UnsharpMask(radius=r_rad, percent=pct, threshold=thresh))
    rgb_out = np.asarray(rgb_img, dtype=np.uint8)

    if smooth_alpha:
        a_out = resize_u8_channel(rgba_ultra[..., 3], tw, th, Image.Resampling.LANCZOS)
    else:
        # Direct NEAREST from vanilla alpha ensures zero drift across 1028 -> 256 -> 128!
        a_out = resize_u8_channel(van_alpha, tw, th, Image.Resampling.NEAREST)

    out = np.empty((th, tw, 4), dtype=np.uint8)
    out[..., :3] = rgb_out
    out[..., 3] = a_out
    return out


def _resize_mer_safe(mer_u8: np.ndarray, tw: int, th: int) -> np.ndarray:
    """
    Resize MER (RGB) or MERS (RGBA) strictly channel-by-channel (NEVER Pillow RGBA
    premultiplied resize!) and re-enforce Bedrock 1.21.30 M/S mutual exclusion.
    """
    ch_count = mer_u8.shape[2]
    out = np.empty((th, tw, ch_count), dtype=np.uint8)
    for c in range(ch_count):
        # BILINEAR avoids Lanczos negative ringing on emissive/metallic spikes
        out[..., c] = resize_u8_channel(mer_u8[..., c], tw, th, Image.Resampling.BILINEAR)
    if ch_count == 4:
        m = out[..., 0]
        s = out[..., 3]
        metal_wins = m > s
        sub_wins = (s >= m) & (s > 0)
        out[..., 3] = np.where(metal_wins, np.uint8(0), s)
        out[..., 0] = np.where(sub_wins, np.uint8(0), m)
    return out


def _resize_normal_safe(normal_u8: np.ndarray, tw: int, th: int) -> np.ndarray:
    img = Image.fromarray(normal_u8[..., :3], mode="RGB").resize((tw, th), Image.Resampling.LANCZOS)
    return pbr.renormalize_normal(np.asarray(img, dtype=np.uint8))


def _save_png(arr: np.ndarray, path: Path, compress_level: int = 6) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "RGBA" if (arr.ndim == 3 and arr.shape[2] == 4) else "RGB"
    Image.fromarray(arr, mode=mode).save(path, format="PNG", compress_level=compress_level)


def _write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def export_mob_texture_set(
    ctx: MobContext,
    material: pbr.PBRMaterial,
    pack_root: Path,
    pool: ThreadPoolExecutor,
    compress_level: int = 6,
) -> Dict[str, List[Path]]:
    """
    Write complete Bedrock 1.21.30 PBR texture set across:
      - Root Ultra:             exact target_sizes["ultra"]   (albedo + mer/mers + normal + json)
      - subpacks/vibrant/:      exact target_sizes["vibrant"] (albedo + mer/mers + renorm normal + json)
      - subpacks/performance/:  exact target_sizes["performance"] (albedo + mer/mers + json OMITTING normal!)
    """
    rel_path = Path(ctx.entry["pack_path"])
    sub_dir = rel_path.parent
    stem = rel_path.name

    is_mers = (ctx.pbr_mode == "mers")
    mer_suffix = "_mers" if is_mers else "_mer"
    mer_key = "metalness_emissive_roughness_subsurface" if is_mers else "metalness_emissive_roughness"
    mer_stem = f"{stem}{mer_suffix}"
    nrm_stem = f"{stem}_normal"

    albedo_ultra = material.albedo
    mer_ultra = material.pack_mer(enforce_mers_mutex=True)
    normal_ultra = material.resolve_normal(convention="directx")
    assert normal_ultra is not None

    png_jobs: List[Tuple[np.ndarray, Path]] = []
    json_jobs: List[Tuple[dict, Path]] = []
    written: Dict[str, List[Path]] = {"ultra": [], "vibrant": [], "performance": []}

    def _ts_payload(include_normal: bool) -> dict:
        ts: Dict[str, object] = {
            "color": stem,
            mer_key: mer_stem,
        }
        if include_normal:
            ts["normal"] = nrm_stem
        return {
            "format_version": "1.21.30",
            "minecraft:texture_set": ts,
        }

    # 1. Root Ultra
    u_dir = pack_root / sub_dir
    png_jobs.append((albedo_ultra, u_dir / f"{stem}.png"))
    png_jobs.append((mer_ultra, u_dir / f"{mer_stem}.png"))
    png_jobs.append((normal_ultra, u_dir / f"{nrm_stem}.png"))
    json_jobs.append((_ts_payload(True), u_dir / f"{stem}.texture_set.json"))
    written["ultra"] = [
        u_dir / f"{stem}.png",
        u_dir / f"{mer_stem}.png",
        u_dir / f"{nrm_stem}.png",
        u_dir / f"{stem}.texture_set.json",
    ]

    # 2. Subpack: Vibrant (256 max-dim, full PBR + re-normalized normal)
    vw, vh = (int(x) for x in ctx.entry["target_sizes"]["vibrant"])
    v_dir = pack_root / "subpacks" / "vibrant" / sub_dir
    v_alb = _resize_rgba_safe(
        albedo_ultra, ctx.van_alpha, vw, vh,
        smooth_alpha=ctx.smooth_alpha,
        unsharp=(0.9, 65, 3),
    )
    v_mer = _resize_mer_safe(mer_ultra, vw, vh)
    v_nrm = _resize_normal_safe(normal_ultra, vw, vh)
    png_jobs.append((v_alb, v_dir / f"{stem}.png"))
    png_jobs.append((v_mer, v_dir / f"{mer_stem}.png"))
    png_jobs.append((v_nrm, v_dir / f"{nrm_stem}.png"))
    json_jobs.append((_ts_payload(True), v_dir / f"{stem}.texture_set.json"))
    written["vibrant"] = [
        v_dir / f"{stem}.png",
        v_dir / f"{mer_stem}.png",
        v_dir / f"{nrm_stem}.png",
        v_dir / f"{stem}.texture_set.json",
    ]

    # 3. Subpack: Performance (128 max-dim, albedo + MER/MERS, NO normal map!)
    pw, ph = (int(x) for x in ctx.entry["target_sizes"]["performance"])
    p_dir = pack_root / "subpacks" / "performance" / sub_dir
    p_alb = _resize_rgba_safe(
        albedo_ultra, ctx.van_alpha, pw, ph,
        smooth_alpha=ctx.smooth_alpha,
        unsharp=(0.7, 45, 3),
    )
    p_mer = _resize_mer_safe(mer_ultra, pw, ph)
    png_jobs.append((p_alb, p_dir / f"{stem}.png"))
    png_jobs.append((p_mer, p_dir / f"{mer_stem}.png"))
    json_jobs.append((_ts_payload(False), p_dir / f"{stem}.texture_set.json"))
    written["performance"] = [
        p_dir / f"{stem}.png",
        p_dir / f"{mer_stem}.png",
        p_dir / f"{stem}.texture_set.json",
    ]

    futs = [pool.submit(_save_png, arr, path, compress_level) for arr, path in png_jobs]
    for payload, jpath in json_jobs:
        _write_json(payload, jpath)
    for f in futs:
        f.result()

    return written


# ---------------------------------------------------------------------------
# Entry Point & CLI
# ---------------------------------------------------------------------------

def generate_all_hostile_mobs(
    pack_root: Path = PACK_ROOT,
    only_ids: Optional[Sequence[str]] = None,
    compress_level: int = 6,
    verbose: bool = True,
) -> int:
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    entries: List[dict] = inv["workers"]["mobs_hostile"]
    if only_ids:
        wanted = set(only_ids)
        entries = [e for e in entries if e["id"] in wanted or e["mob_family"] in wanted]

    t0 = time.perf_counter()
    count = 0
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as pool:
        for idx, entry in enumerate(entries, start=1):
            ts = time.perf_counter()
            ctx = load_mob_context(entry)
            mat = dispatch_synthesizer(ctx)
            export_mob_texture_set(ctx, mat, pack_root, pool, compress_level=compress_level)
            dt = time.perf_counter() - ts
            count += 1
            if verbose:
                em_max = float(mat.emissive.max())
                met_max = float(mat.metallic.max())
                print(
                    f"[{idx:2d}/{len(entries)}] {ctx.mob_id:38s} "
                    f"({ctx.tw}x{ctx.th}, {ctx.pbr_mode:4s}, met={met_max:.2f}, em={em_max:.2f}) "
                    f"in {dt:.2f}s",
                    flush=True,
                )

    total = time.perf_counter() - t0
    if verbose:
        print(f"\nGenerated {count}/{len(entries)} hostile & boss mob texture sets in {total:.2f}s.")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Vibrant Ultra Hostile & Boss Mob PBR Textures.")
    parser.add_argument("--pack-root", type=Path, default=PACK_ROOT)
    parser.add_argument("--only", nargs="*", default=None, help="Filter by texture id or mob_family.")
    parser.add_argument("--compress-level", type=int, default=6)
    args = parser.parse_args()
    generate_all_hostile_mobs(
        pack_root=args.pack_root,
        only_ids=args.only,
        compress_level=args.compress_level,
        verbose=True,
    )


if __name__ == "__main__":
    main()
