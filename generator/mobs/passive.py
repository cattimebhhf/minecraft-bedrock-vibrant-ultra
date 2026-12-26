"""
passive.py - Studio-Grade Illustrated-HD PBR Texture Generator for ALL 109
Minecraft Bedrock Passive & Friendly Mob Textures (19 Mob Families).

Reads exact asset specifications from `ref/vanilla_inventory.json["workers"]["mobs_passive"]`
and uses vanilla Bedrock textures, vanilla `*_mers.tga` maps, and `.geo.json` bone UV boxes
strictly as read-only semantic layout & palette guides to synthesize 100% original,
UV-locked, ultra-crisp illustrated-HD biological PBR surfaces across:
  - Root Ultra Master (`1028` longest side, exact aspect ratio preserved)
  - `subpacks/vibrant/` (`256` longest side, full PBR + re-normalized DirectX normals)
  - `subpacks/performance/` (`128` longest side, Albedo + MER/MERS, omits `"normal"`)

Critical Bedrock 1.21.120+ / Vibrant Visuals guarantees:
  - DirectX (-Y green-down) tangent-space normals, unit-normalized, neutral (128,128,255) outside UVs
  - Strictly channel-independent RGBA / MERS resizing (NEVER triggers Pillow RGBA premultiply bug!)
  - Strict preservation of `dye_alpha_mask` discrete alpha (`0`, `1`/`3`/`4`, `255`) on sheep,
    all 11 tame cats, and all 9 tame wolves (with neutral grayscale dyeable wool/collars!)
  - Per-pixel Metalness vs. Subsurface mutual exclusion enforced at Ultra, Vibrant, and Performance
  - Zero UV drift: exact eye, snout, horn, hoof, beak, collar, saddle, shell, moss & wing alignment
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from generator.core import atlas, noise, pbr

# ---------- Paths & Constants ----------

PACK_ROOT_DEFAULT = Path("/home/antigravity/vibrant_ultra_pack/pack")
INVENTORY_PATH_DEFAULT = Path("/home/antigravity/vibrant_ultra_pack/ref/vanilla_inventory.json")
VANILLA_ROOT_DEFAULT = Path("/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack")

NEUTRAL_NORMAL = np.array([128, 128, 255], dtype=np.uint8)

# Exact pixel rectangles (x0, y0, x1, y1) in vanilla texture coordinates for sculpted eyes
# Verified directly against ref/bedrock-samples/resource_pack/textures/entity/*
EYE_RECTS: Dict[str, List[Tuple[int, int, int, int]]] = {
    "cow": [(6, 9, 8, 10), (12, 9, 14, 10)],
    "sheep": [(8, 10, 10, 11), (12, 10, 14, 11)],
    "pig": [(8, 11, 10, 12), (14, 11, 16, 12)],
    "chicken": [(3, 4, 4, 5), (6, 4, 7, 5)],
    "horse": [(3, 21, 5, 22), (15, 21, 17, 22)],
    "donkey": [(3, 21, 5, 22), (15, 21, 17, 22)],
    "mule": [(3, 21, 5, 22), (15, 21, 17, 22)],
    "rabbit_v2": [(6, 22, 7, 24), (8, 22, 9, 24)],
    "rabbit_legacy": [(38, 5, 39, 7), (40, 5, 41, 7)],
    "cat": [(5, 6, 7, 7), (8, 6, 10, 7)],
    "wolf": [(4, 6, 6, 7), (8, 6, 10, 7)],
    "fox": [(6, 9, 8, 10), (12, 9, 14, 10)],
    "panda": [(11, 19, 13, 20), (18, 19, 20, 20)],
    "polar_bear": [(8, 10, 9, 11), (12, 10, 13, 11)],
    "goat": [(37, 58, 38, 60), (55, 58, 56, 60)],
    "camel": [(26, 8, 29, 9), (34, 8, 37, 9)],
    "sniffer": [(14, 31, 17, 32), (34, 31, 37, 32)],
    "armadillo": [(44, 19, 45, 20), (48, 19, 49, 20)],
    "bee": [(9, 13, 12, 16), (15, 13, 18, 16)],
    "iron_golem": [(9, 14, 10, 15), (14, 14, 15, 15)],
}

# Mapping from mob family/path to canonical Bedrock geometry file(s)
GEO_MAP: Dict[str, str] = {
    "cow_v2": "cow.v2.geo.json",
    "cow_warm": "cow.warm.geo.json",
    "cow_cold": "cow.cold.geo.json",
    "cow_legacy": "cow.geo.json",
    "sheep": "sheep.geo.json",
    "pig_v3": "pig.v3.geo.json",
    "pig_legacy": "pig.geo.json",
    "chicken_cold": "chicken.cold.geo.json",
    "chicken": "chicken.geo.json",
    "horse": "horse_v3.geo.json",
    "donkey": "horse_v3.geo.json",
    "mule": "horse_v3.geo.json",
    "rabbit_v2": "rabbit.v2.geo.json",
    "rabbit_legacy": "rabbit.geo.json",
    "cat": "cat.geo.json",
    "wolf": "wolf.geo.json",
    "fox": "fox.geo.json",
    "panda": "panda.geo.json",
    "polar_bear": "polar_bear.geo.json",
    "goat": "goat.geo.json",
    "camel": "camel.geo.json",
    "sniffer": "sniffer.geo.json",
    "armadillo": "armadillo.geo.json",
    "bee": "bee.geo.json",
    "iron_golem": "iron_golem.geo.json",
}

_GEO_CACHE: Dict[Tuple[str, int, int], Dict[str, np.ndarray]] = {}


def stable_seed(key: str) -> int:
    """Deterministic 31-bit integer seed derived from asset path."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


# ---------- Safe Alpha Bleeding & Vanilla Reference Loading ----------

def bleed_rgb_into_empty(rgba: np.ndarray, empty_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Fill RGB of strictly empty (`alpha == 0`) pixels with the exact RGB of their
    nearest non-empty pixel via EDT.

    Unlike `atlas.bleed_rgb_into_transparent(threshold=8)`, this NEVER overwrites
    low-alpha dye-mask pixels (`alpha=1, 3, 4` on sheep/cat_tame/wolf_tame)!
    """
    arr = np.asarray(rgba, dtype=np.uint8)
    empty = (arr[..., 3] == 0) if empty_mask is None else np.asarray(empty_mask, dtype=bool)
    if not np.any(empty) or np.all(empty):
        return arr.copy()
    _, indices = ndimage.distance_transform_edt(empty, return_indices=True)
    out = arr.copy()
    out[..., 0] = arr[indices[0], indices[1], 0]
    out[..., 1] = arr[indices[0], indices[1], 1]
    out[..., 2] = arr[indices[0], indices[1], 2]
    return out


def bleed_rgb_by_mask(rgb: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Fill RGB outside `valid_mask` with nearest valid pixel RGB."""
    empty = ~np.asarray(valid_mask, dtype=bool)
    if not np.any(empty) or np.all(empty):
        return np.asarray(rgb, dtype=np.uint8).copy()
    _, indices = ndimage.distance_transform_edt(empty, return_indices=True)
    arr = np.asarray(rgb, dtype=np.uint8)
    out = arr.copy()
    out[..., 0] = arr[indices[0], indices[1], 0]
    out[..., 1] = arr[indices[0], indices[1], 1]
    out[..., 2] = arr[indices[0], indices[1], 2]
    return out


def rasterize_geo_bones(geo_filename: str, tex_w: int, tex_h: int, vanilla_root: Path) -> Dict[str, np.ndarray]:
    """
    Parse all geometries inside a Bedrock `.geo.json` file and rasterize exact
    boolean UV masks `(tex_h, tex_w)` for every named bone.
    """
    cache_key = (geo_filename, tex_w, tex_h)
    if cache_key in _GEO_CACHE:
        return _GEO_CACHE[cache_key]

    geo_path = vanilla_root / "models" / "entity" / geo_filename
    bone_masks: Dict[str, np.ndarray] = {}
    if not geo_path.exists():
        _GEO_CACHE[cache_key] = bone_masks
        return bone_masks

    data = json.loads(geo_path.read_text(encoding="utf-8"))
    geos = data.get("minecraft:geometry", [])
    if not geos:
        geos = []
        for k, v in data.items():
            if isinstance(v, dict) and k.startswith("geometry."):
                geos.append({
                    "description": {
                        "texture_width": v.get("texturewidth", tex_w),
                        "texture_height": v.get("textureheight", tex_h),
                    },
                    "bones": v.get("bones", []),
                })

    for g in geos:
        desc = g.get("description", {})
        gw = float(desc.get("texture_width") or tex_w)
        gh = float(desc.get("texture_height") or tex_h)
        sx = tex_w / gw
        sy = tex_h / gh

        for b in g.get("bones", []):
            bname = str(b.get("name", "unknown")).lower()
            cubes = b.get("cubes", [])
            if not cubes:
                continue
            m = bone_masks.get(bname)
            if m is None:
                m = np.zeros((tex_h, tex_w), dtype=bool)
            for c in cubes:
                uv = c.get("uv")
                sz = c.get("size")
                if uv is None or sz is None:
                    continue
                rects: List[Tuple[float, float, float, float]] = []
                if isinstance(uv, list):
                    u, v = float(uv[0]), float(uv[1])
                    w = int(round(abs(float(sz[0]))))
                    h = int(round(abs(float(sz[1]))))
                    dep = int(round(abs(float(sz[2]))))
                    rects.append((u + dep, v, u + dep + 2 * w, v + dep))
                    rects.append((u, v + dep, u + 2 * dep + 2 * w, v + dep + h))
                elif isinstance(uv, dict):
                    for face_data in uv.values():
                        if isinstance(face_data, dict) and "uv" in face_data and "uv_size" in face_data:
                            fu, fv = float(face_data["uv"][0]), float(face_data["uv"][1])
                            fw, fh = float(face_data["uv_size"][0]), float(face_data["uv_size"][1])
                            rects.append((min(fu, fu + fw), min(fv, fv + fh), max(fu, fu + fw), max(fv, fv + fh)))
                for x0, y0, x1, y1 in rects:
                    ix0 = max(0, int(np.floor(x0 * sx)))
                    iy0 = max(0, int(np.floor(y0 * sy)))
                    ix1 = min(tex_w, int(np.ceil(x1 * sx)))
                    iy1 = min(tex_h, int(np.ceil(y1 * sy)))
                    if ix1 > ix0 and iy1 > iy0:
                        m[iy0:iy1, ix0:ix1] = True
            if m.any():
                bone_masks[bname] = m

    _GEO_CACHE[cache_key] = bone_masks
    return bone_masks


def select_geo_filename(entry: Dict) -> str:
    """Resolve the best matching `.geo.json` file for a `mobs_passive` inventory entry."""
    fam = entry["mob_family"]
    pid = entry["id"]
    vh = entry["vanilla_size"][1]
    if fam == "cow":
        if "cold" in pid:
            return GEO_MAP["cow_cold"]
        if "warm" in pid:
            return GEO_MAP["cow_warm"]
        return GEO_MAP["cow_v2"] if vh == 64 else GEO_MAP["cow_legacy"]
    if fam == "pig":
        return GEO_MAP["pig_v3"] if vh == 64 else GEO_MAP["pig_legacy"]
    if fam == "chicken":
        return GEO_MAP["chicken_cold"] if "cold" in pid else GEO_MAP["chicken"]
    if fam == "rabbit":
        return GEO_MAP["rabbit_v2"] if vh == 64 else GEO_MAP["rabbit_legacy"]
    return GEO_MAP.get(fam, "")


def select_eye_key(entry: Dict) -> str:
    fam = entry["mob_family"]
    if fam == "rabbit":
        return "rabbit_v2" if entry["vanilla_size"][1] == 64 else "rabbit_legacy"
    return fam


@dataclass
class MobContext:
    """Complete vanilla guide, HD grids, bone masks, and semantic zone masks for a mob."""

    entry: Dict
    seed: int
    src_h: int
    src_w: int
    th: int
    tw: int
    van_rgba: np.ndarray        # (src_h, src_w, 4) uint8
    van_mers: np.ndarray        # (src_h, src_w, 4) uint8
    van_active: np.ndarray      # (src_h, src_w) bool (alpha > 0)
    van_dye: np.ndarray         # (src_h, src_w) bool (dyeable alpha == 255 on dye_alpha_mask)
    van_bones: Dict[str, np.ndarray]
    is_dye_mask: bool
    is_soft_overlay: bool       # True for horse_markings_*

    # HD masks at (th, tw)
    alpha_hd: np.ndarray        # (th, tw) uint8 exact UV-safe alpha
    active_hd: np.ndarray       # (th, tw) bool (alpha_hd > 0)
    dye_hd: np.ndarray          # (th, tw) bool
    eye_hd: np.ndarray          # (th, tw) float32 [0, 1]
    eye_rects_hd: List[Tuple[int, int, int, int]] = field(default_factory=list)
    van_mers_hd: Optional[np.ndarray] = None  # (th, tw, 4) float32 [0, 1]

    def bone_mask_van(self, *substrings: str) -> np.ndarray:
        """Union of vanilla-resolution bone masks whose names contain any substring."""
        out = np.zeros((self.src_h, self.src_w), dtype=bool)
        for name, m in self.van_bones.items():
            for s in substrings:
                if s in name:
                    out |= m
                    break
        return out & self.van_active

    def up_mask(self, van_mask: np.ndarray, smooth_px: float = 0.0) -> np.ndarray:
        """Upscale a vanilla boolean or float mask cleanly to HD (th, tw)."""
        arr = (np.asarray(van_mask, dtype=np.float32) * 255.0).clip(0, 255).astype(np.uint8)
        up = np.asarray(
            Image.fromarray(arr, mode="L").resize((self.tw, self.th), Image.Resampling.NEAREST),
            dtype=np.float32,
        ) / 255.0
        if smooth_px > 0.0:
            up = ndimage.gaussian_filter(up, sigma=smooth_px)
            up *= self.active_hd.astype(np.float32)
        return np.clip(up, 0.0, 1.0).astype(np.float32)

    def up_mask_bool(self, van_mask: np.ndarray) -> np.ndarray:
        arr = (np.asarray(van_mask, dtype=np.uint8) * 255)
        up = np.asarray(
            Image.fromarray(arr, mode="L").resize((self.tw, self.th), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
        return (up > 127) & self.active_hd


def build_mob_context(entry: Dict, vanilla_root: Path) -> MobContext:
    """Load vanilla color, vanilla MERS, and geometry bone masks for one passive mob."""
    van_path = vanilla_root / entry["vanilla_file"]
    van_rgba = np.asarray(Image.open(van_path).convert("RGBA"), dtype=np.uint8)
    src_h, src_w = van_rgba.shape[:2]

    # Exact target Ultra size from inventory (note JSON stores [W, H])
    tw, th = int(entry["target_sizes"]["ultra"][0]), int(entry["target_sizes"]["ultra"][1])

    # Load vanilla MERS guide (guaranteed present across all 109 passive mobs)
    mers_tga = vanilla_root / f"{entry['pack_path']}_mers.tga"
    mers_png = vanilla_root / f"{entry['pack_path']}_mers.png"
    if mers_tga.exists():
        van_mers = np.asarray(Image.open(mers_tga).convert("RGBA"), dtype=np.uint8)
    elif mers_png.exists():
        van_mers = np.asarray(Image.open(mers_png).convert("RGBA"), dtype=np.uint8)
    else:
        van_mers = np.zeros((src_h, src_w, 4), dtype=np.uint8)
        van_mers[..., 2] = 185

    if van_mers.shape[:2] != (src_h, src_w):
        # Resize each MERS channel independently if dimensions ever differ
        ch = [
            np.asarray(
                Image.fromarray(van_mers[..., i], mode="L").resize((src_w, src_h), Image.Resampling.NEAREST),
                dtype=np.uint8,
            )
            for i in range(4)
        ]
        van_mers = np.stack(ch, axis=-1)

    is_dye_mask = entry["alpha_semantics"] == "dye_alpha_mask"
    is_soft_overlay = "horse_markings_" in entry["id"]

    van_a = van_rgba[..., 3]
    van_active = van_a > 0
    van_dye = (van_a == 255) if is_dye_mask else np.zeros((src_h, src_w), dtype=bool)

    geo_file = select_geo_filename(entry)
    van_bones = rasterize_geo_bones(geo_file, src_w, src_h, vanilla_root)

    # Upscale alpha safely
    if is_soft_overlay:
        # Smooth feathered alpha for horse markings (we'll add crisp fur-edge modulation later)
        alpha_hd = np.asarray(
            Image.fromarray(van_a, mode="L").resize((tw, th), Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
        # Strictly zero outside dilated vanilla active mask so empty UV background stays clean
        active_near = np.asarray(
            Image.fromarray((van_active.astype(np.uint8) * 255), mode="L").resize((tw, th), Image.Resampling.NEAREST),
            dtype=np.uint8,
        ) > 0
        active_dil = ndimage.binary_dilation(active_near, iterations=max(2, tw // 256))
        alpha_hd = np.where(active_dil, alpha_hd, np.uint8(0))
    else:
        # Exact discrete alpha preserved via NEAREST (critical for alpha=1/3/4/255 dye masks & cutouts!)
        alpha_hd = np.asarray(
            Image.fromarray(van_a, mode="L").resize((tw, th), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )

    active_hd = alpha_hd > 0
    dye_hd = (alpha_hd == 255) if is_dye_mask else np.zeros((th, tw), dtype=bool)

    # Exact eye mask & HD eye rectangles (skip horse_markings overlays!)
    eye_hd = np.zeros((th, tw), dtype=np.float32)
    eye_rects_hd: List[Tuple[int, int, int, int]] = []
    if not is_soft_overlay:
        ekey = select_eye_key(entry)
        sx = tw / float(src_w)
        sy = th / float(src_h)
        for x0, y0, x1, y1 in EYE_RECTS.get(ekey, []):
            if x1 <= src_w and y1 <= src_h:
                # Verify eye pixels are actually active on this texture
                if van_active[y0:y1, x0:x1].any():
                    hx0 = int(round(x0 * sx))
                    hy0 = int(round(y0 * sy))
                    hx1 = int(round(x1 * sx))
                    hy1 = int(round(y1 * sy))
                    eye_hd[hy0:hy1, hx0:hx1] = 1.0
                    eye_rects_hd.append((hx0, hy0, hx1, hy1))
        eye_hd *= active_hd.astype(np.float32)

    # Upscale vanilla MERS channels independently (NO RGBA premultiply!)
    van_mers_ch = [
        np.asarray(
            Image.fromarray(van_mers[..., i], mode="L").resize((tw, th), Image.Resampling.NEAREST),
            dtype=np.float32,
        ) / 255.0
        for i in range(4)
    ]
    van_mers_hd = np.stack(van_mers_ch, axis=-1)

    return MobContext(
        entry=entry,
        seed=stable_seed(entry["pack_path"]),
        src_h=src_h,
        src_w=src_w,
        th=th,
        tw=tw,
        van_rgba=van_rgba,
        van_mers=van_mers,
        van_active=van_active,
        van_dye=van_dye,
        van_bones=van_bones,
        is_dye_mask=is_dye_mask,
        is_soft_overlay=is_soft_overlay,
        alpha_hd=alpha_hd,
        active_hd=active_hd,
        dye_hd=dye_hd,
        eye_hd=eye_hd,
        eye_rects_hd=eye_rects_hd,
        van_mers_hd=van_mers_hd,
    )


# ---------- Edge-Aware Organic Color Field Reconstruction ----------

def reconstruct_hd_base_color(
    ctx: MobContext,
    rigid_van_mask: Optional[np.ndarray] = None,
    feather_strength: float = 0.34,
    feather_dir: str = "vertical",
    smooth_within_patch: float = 0.65,
    color_edge_thresh: float = 28.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct an ultra-sharp, organic illustrated-HD base color field from the
    vanilla pixel layout WITHOUT blurry Lanczos haloing or blocky pixel stairs:

    1. Bleeds RGB strictly into `alpha == 0` empty background first (preserving `alpha=1/3/4`).
    2. Separates crisp anatomical edges (spots, stripes, eyes, hooves, markings) from gentle
       1-pixel shading steps using RGB gradient magnitude in vanilla space.
    3. On smooth shading zones, blends into an edge-preserving smooth painterly gradient so
       body curvature looks illustrated rather than tiled.
    4. On organic color patch borders (fur spots, calico patches, panda black/white, sniffer
       moss), warps the UV lookup slightly along fine directional hair fibers (`feather_strength`
       in vanilla pixels) so individual hairs cross patch borders organically!
    5. On `rigid_van_mask` (eyes, pupils, nostrils, horns, hooves, beaks, collars, saddles,
       metal hardware, shell seams), ZERO warp is applied — preserving 100% razor-sharp UV locks!

    Returns:
        base_rgb: (th, tw, 3) float32 in [0, 255]
        edge_hd:  (th, tw) float32 in [0, 1] high-contrast anatomical boundary indicator
    """
    th, tw = ctx.th, ctx.tw
    src_h, src_w = ctx.src_h, ctx.src_w

    # 1. Bleed RGB strictly from active (alpha > 0) pixels into empty (alpha == 0) pixels
    bled_rgba = bleed_rgb_into_empty(ctx.van_rgba, empty_mask=~ctx.van_active)
    bled_rgb = bled_rgba[..., :3]

    # For dye_alpha_mask mobs, prevent dyeable wool/collar RGB from bleeding into body fur
    # during smooth reconstruction by processing body & dye regions separately if both exist.
    if ctx.is_dye_mask and ctx.van_dye.any() and (ctx.van_active & ~ctx.van_dye).any():
        body_rgb_src = bleed_rgb_by_mask(bled_rgb, ctx.van_active & ~ctx.van_dye)
        dye_rgb_src = bleed_rgb_by_mask(bled_rgb, ctx.van_dye)
    else:
        body_rgb_src = bled_rgb
        dye_rgb_src = None

    # 2. Compute vanilla pixel color-edge map (max RGB distance to 4-neighbors)
    f_src = body_rgb_src.astype(np.float32)
    diff_x = np.zeros((src_h, src_w), dtype=np.float32)
    diff_y = np.zeros((src_h, src_w), dtype=np.float32)
    dx_mag = np.linalg.norm(f_src[:, 1:] - f_src[:, :-1], axis=-1)
    dy_mag = np.linalg.norm(f_src[1:, :] - f_src[:-1, :], axis=-1)
    diff_x[:, :-1] = np.maximum(diff_x[:, :-1], dx_mag)
    diff_x[:, 1:] = np.maximum(diff_x[:, 1:], dx_mag)
    diff_y[:-1, :] = np.maximum(diff_y[:-1, :], dy_mag)
    diff_y[1:, :] = np.maximum(diff_y[1:, :], dy_mag)
    van_edge = np.maximum(diff_x, diff_y)
    # Soft boundary indicator in [0, 1]
    van_edge_norm = noise.smoothstep(color_edge_thresh * 0.6, color_edge_thresh * 1.8, van_edge)

    # Rigid mask in HD (always includes eyes + any dye/collar border + caller's rigid zones)
    rigid_hd = ctx.eye_hd.copy()
    if rigid_van_mask is not None:
        rigid_hd = np.maximum(rigid_hd, ctx.up_mask(rigid_van_mask, smooth_px=0.0))
    if ctx.is_dye_mask:
        rigid_hd = np.maximum(rigid_hd, ctx.dye_hd.astype(np.float32))
    # Dilate rigid mask slightly (3px) so fur warp never leaks into eyes/collars/hardware
    rigid_guard = ndimage.maximum_filter(rigid_hd, size=7)

    # 3. Build HD coordinates mapped to vanilla pixel grid [0, src_w) x [0, src_h)
    u = (np.arange(tw, dtype=np.float32) + 0.5) * (src_w / float(tw)) - 0.5
    v = (np.arange(th, dtype=np.float32) + 0.5) * (src_h / float(th)) - 0.5
    ug, vg = np.meshgrid(u, v)

    # 4. Directional hair-feathered UV displacement on organic fur boundaries
    if feather_strength > 0.0:
        # Fine crisp anisotropic hair displacement along fur direction + gentle organic contour sway
        if feather_dir == "horizontal":
            f_fine = noise.anisotropic_grain(
                (th, tw), direction="horizontal", freq_along=20, freq_across=148,
                warp_amp=0.022, octaves=4, persistence=0.58, seed=ctx.seed + 101,
            )
            f_med = noise.fbm((th, tw), period=(28, 52), octaves=3, seed=ctx.seed + 107)
            du = ((f_fine - 0.5) * 1.9 + (f_med - 0.5) * 0.85) * feather_strength
            dv = ((f_med - 0.5) * 0.55) * feather_strength
        else:
            f_fine = noise.anisotropic_grain(
                (th, tw), direction="vertical", freq_along=20, freq_across=148,
                warp_amp=0.022, octaves=4, persistence=0.58, seed=ctx.seed + 101,
            )
            f_med = noise.fbm((th, tw), period=(52, 28), octaves=3, seed=ctx.seed + 107)
            du = ((f_med - 0.5) * 0.55) * feather_strength
            dv = ((f_fine - 0.5) * 1.9 + (f_med - 0.5) * 0.85) * feather_strength

        allow_warp = np.clip(1.0 - rigid_guard, 0.0, 1.0)
        uw = np.clip(ug + du * allow_warp, 0.0, src_w - 1.001)
        vw = np.clip(vg + dv * allow_warp, 0.0, src_h - 1.001)
    else:
        uw = np.clip(ug, 0.0, src_w - 1.001)
        vw = np.clip(vg, 0.0, src_h - 1.001)

    # Nearest lookup at hair-feathered coordinates -> RAZOR-CRISP organic hair-feathered patch edges!
    ix = np.clip(np.rint(uw).astype(np.int32), 0, src_w - 1)
    iy = np.clip(np.rint(vw).astype(np.int32), 0, src_h - 1)
    crisp_rgb = f_src[iy, ix]

    # Bilinear lookup at hair-feathered coordinates -> smooth painterly shading inside uniform zones!
    x0 = np.floor(uw).astype(np.int32)
    y0 = np.floor(vw).astype(np.int32)
    x1 = np.minimum(x0 + 1, src_w - 1)
    y1 = np.minimum(y0 + 1, src_h - 1)
    fx = (uw - x0)[..., None]
    fy = (vw - y0)[..., None]
    c00 = f_src[y0, x0]
    c10 = f_src[y0, x1]
    c01 = f_src[y1, x0]
    c11 = f_src[y1, x1]
    smooth_rgb = (
        c00 * (1.0 - fx) * (1.0 - fy)
        + c10 * fx * (1.0 - fy)
        + c01 * (1.0 - fx) * fy
        + c11 * fx * fy
    )

    # Smooth organic curve blending: keeps high-contrast markings crisp and hair-feathered
    # while eliminating blocky stair-steps across gentle & medium tonal transitions
    local_delta = np.linalg.norm(smooth_rgb - crisp_rgb, axis=-1)
    edge_at_w = van_edge_norm[iy, ix]
    sharp_gate = np.maximum(
        noise.smoothstep(color_edge_thresh * 0.60, color_edge_thresh * 1.45, local_delta),
        edge_at_w * 0.65,
    )
    blend_smooth = np.clip(smooth_within_patch * (1.0 - 0.72 * sharp_gate) * (1.0 - 0.85 * rigid_guard), 0.0, 1.0)
    base_rgb = crisp_rgb * (1.0 - blend_smooth[..., None]) + smooth_rgb * blend_smooth[..., None]

    # Soft directional micro-AA on organic feathered edges so hair transitions look hand-painted
    if feather_strength > 0.0:
        aa_rgb = ndimage.gaussian_filter(base_rgb, sigma=(0.95, 0.95, 0.0))
        aa_mask = (sharp_gate * (1.0 - rigid_guard) * 0.50)[..., None]
        base_rgb = base_rgb * (1.0 - aa_mask) + aa_rgb * aa_mask

    # Strictly restore exact unwarped vanilla color on rigid anatomical zones (eyes/pupils/hardware)
    exact_ix = np.clip(np.rint(np.clip(ug, 0.0, src_w - 1.0)).astype(np.int32), 0, src_w - 1)
    exact_iy = np.clip(np.rint(np.clip(vg, 0.0, src_h - 1.0)).astype(np.int32), 0, src_h - 1)
    exact_rgb = f_src[exact_iy, exact_ix]
    if np.any(rigid_hd > 0.01):
        base_rgb = base_rgb * (1.0 - rigid_hd[..., None]) + exact_rgb * rigid_hd[..., None]

    # For dye_alpha_mask mobs, reconstruct dyeable region cleanly from dye_rgb_src (no body color bleed!)
    if dye_rgb_src is not None:
        dye_f = dye_rgb_src.astype(np.float32)
        dye_smooth = np.asarray(
            Image.fromarray(dye_rgb_src, mode="RGB").resize((tw, th), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        dye_exact = dye_f[exact_iy, exact_ix]
        dye_recon = 0.55 * dye_exact + 0.45 * dye_smooth
        dm = ctx.dye_hd[..., None].astype(np.float32)
        base_rgb = base_rgb * (1.0 - dm) + dye_recon * dm

    edge_hd = np.clip(edge_at_w, 0.0, 1.0).astype(np.float32)
    return np.clip(base_rgb, 0.0, 255.0).astype(np.float32), edge_hd


# ---------- Procedural Biological Surface Synthesizers ----------

@dataclass
class SurfaceLayer:
    """Intermediate procedural surface deltas & PBR targets to composite onto a mob."""

    color_mul: np.ndarray    # (H, W) float32 multiplicative brightness modulation (~0.75..1.25)
    color_tint: Optional[np.ndarray] = None  # optional (H, W, 3) float32 additive tint
    height: np.ndarray = None                # (H, W) float32 [0, 1]
    roughness: np.ndarray = None             # (H, W) float32 [0, 1]
    metallic: Optional[np.ndarray] = None    # (H, W) float32 [0, 1]
    subsurface: Optional[np.ndarray] = None  # (H, W) float32 [0, 1]
    emissive: Optional[np.ndarray] = None    # (H, W) float32 [0, 1]


def synth_fur_coat(
    shape: Tuple[int, int],
    seed: int,
    style: str = "canine_guard",
    direction: str = "vertical",
    scale_mult: float = 1.0,
) -> SurfaceLayer:
    """
    Multi-scale biological fur synthesizer tuned to distinct mammal coat classes:
      - `velvet_hide`     : short sleek velvety coat (cow, horse body)
      - `shaggy_highland` : long cascading drooping shaggy locks (cold cow, cold pig, goat)
      - `canine_guard`    : dense layered directional guard hairs + soft undercoat (wolves)
      - `feline_sleek`    : ultra-fine silky dense cat coat (short-hair cats)
      - `feline_plush`    : lush fluffy medium-long coat (persian, ragdoll)
      - `vulpine_plush`   : fluffy plush double fox coat + tail tufts
      - `lagomorph_down`  : ultra-soft downy velvety rabbit fur
      - `ursine_shaggy`   : thick chunky shaggy bamboo-bear fur (pandas)
      - `arctic_hollow`   : luminous water-repellent coarse arctic fur + strong subsurface (polar bear)
      - `equine_mane`     : bold long flowing coarse horse mane & tail strands
      - `desert_camel`    : warm tufted curly sandy desert wool-coat
      - `bumblebee_pile`  : dense velvety plush bumblebee pile fuzz
    """
    h, w = shape
    ar = w / float(h)
    sm = float(scale_mult)

    # Preset parameters: (clump_along, clump_across, strand_along, strand_across,
    #                     warp_amp, contrast_mul, base_rough, rough_var, base_sub, under_cool_tint)
    presets = {
        "velvet_hide":     (10, 52, 22, 152, 0.024, 0.19, 0.70, 0.14, 0.13, False),
        "shaggy_highland": (5,  26, 11, 82,  0.052, 0.31, 0.84, 0.12, 0.22, False),
        "canine_guard":    (7,  38, 16, 118, 0.036, 0.26, 0.82, 0.12, 0.18, False),
        "feline_sleek":    (12, 64, 26, 172, 0.022, 0.21, 0.72, 0.13, 0.15, False),
        "feline_plush":    (8,  42, 18, 124, 0.040, 0.24, 0.84, 0.12, 0.24, False),
        "vulpine_plush":   (7,  40, 16, 120, 0.042, 0.26, 0.83, 0.12, 0.24, False),
        "lagomorph_down":  (11, 58, 24, 156, 0.028, 0.20, 0.85, 0.10, 0.28, False),
        "ursine_shaggy":   (6,  32, 14, 98,  0.046, 0.27, 0.85, 0.11, 0.24, False),
        "arctic_hollow":   (7,  36, 16, 110, 0.038, 0.24, 0.76, 0.14, 0.44, True),
        "equine_mane":     (4,  48, 10, 156, 0.032, 0.34, 0.54, 0.18, 0.10, False),
        "desert_camel":    (8,  34, 18, 102, 0.048, 0.23, 0.86, 0.10, 0.18, False),
        "bumblebee_pile":  (14, 58, 28, 146, 0.034, 0.23, 0.86, 0.10, 0.24, False),
    }
    ca, cx, sa, sx, wamp, cmul, r_base, r_var, s_base, cool_valleys = presets.get(style, presets["canine_guard"])

    # Normalize aspect ratio so hair thickness is isotropic across 1028x514 and 1028x1028
    def _scale_pair(along: int, across: int) -> Tuple[int, int]:
        if direction == "vertical":
            fa = max(2, int(round(along * sm)))
            fc = max(6, int(round(across * sm * ar)))
            return fa, fc
        else:
            fa = max(2, int(round(along * sm * ar)))
            fc = max(6, int(round(across * sm)))
            return fa, fc

    ca_s, cx_s = _scale_pair(ca, cx)
    sa_s, sx_s = _scale_pair(sa, sx)

    # Layer 1: Soft undercoat tuft clusters (macro volume locks)
    clumps = noise.anisotropic_grain(
        (h, w), direction=direction, freq_along=ca_s, freq_across=cx_s,
        warp_amp=wamp, octaves=4, persistence=0.55, seed=seed + 11,
    )
    # Layer 2: High-frequency individual crisp guard hair strands
    strands = noise.anisotropic_grain(
        (h, w), direction=direction, freq_along=sa_s, freq_across=sx_s,
        warp_amp=wamp * 0.65, octaves=4, persistence=0.58, seed=seed + 37,
    )
    # Layer 3: Subtle organic tuft-tip shimmer (ridged highlights along hair crests)
    if style in ("shaggy_highland", "equine_mane", "canine_guard", "vulpine_plush", "ursine_shaggy", "arctic_hollow"):
        p_ridge = (max(8, sx_s // 2), max(4, sa_s)) if direction == "vertical" else (max(4, sa_s), max(8, sx_s // 2))
        crests = noise.ridged_fbm((h, w), period=p_ridge, octaves=3, persistence=0.52, seed=seed + 73)
        height = np.clip(0.40 * clumps + 0.40 * strands + 0.20 * crests, 0.0, 1.0).astype(np.float32)
    else:
        micro = noise.fbm((h, w), period=(max(12, int(40 * ar)), 40), octaves=3, seed=seed + 73)
        height = np.clip(0.38 * clumps + 0.48 * strands + 0.14 * micro, 0.0, 1.0).astype(np.float32)

    # Sculpted fur shading: dark hair roots/valleys, luminous sheen along raised hair crests
    color_mul = (1.0 + (height - 0.50) * (2.0 * cmul)).astype(np.float32)

    # Raised hair shafts are slightly silkier than deep fuzzy undercoat crevices
    roughness = np.clip(r_base + (0.55 - height) * r_var, 0.35, 0.96).astype(np.float32)
    subsurface = np.clip(s_base * (0.72 + 0.56 * height), 0.0, 0.85).astype(np.float32)

    tint = None
    if cool_valleys:
        # Polar bear / arctic hollow fur catches crisp cool glacial-blue bounce in deep hair valleys!
        valley = np.clip((0.52 - height) * 2.0, 0.0, 1.0)
        tint = np.zeros((h, w, 3), dtype=np.float32)
        tint[..., 0] = -10.0 * valley
        tint[..., 1] = -2.0 * valley
        tint[..., 2] = +12.0 * valley

    return SurfaceLayer(
        color_mul=color_mul,
        color_tint=tint,
        height=height,
        roughness=roughness,
        subsurface=subsurface,
    )


def synth_curly_wool(
    shape: Tuple[int, int],
    seed: int,
    curl_cells: int = 44,
    rough_base: float = 0.89,
    sub_base: float = 0.54,
) -> SurfaceLayer:
    """
    Soft, billowy, curly fleecy wool tufts (ideal for sheep dyeable fleece, goat wool, camel humps).
    Uses multi-scale domain-warped billow curls + puffy overlapping cotton locks + kinky micro-fibers
    (strictly avoiding hard polygonal Voronoi tile cracks!).
    """
    h, w = shape
    ar = w / float(h)
    cx = max(12, int(round(curl_cells * ar)))
    cy = max(12, int(round(curl_cells)))

    # Soft billowy overlapping fleece clouds via 2-level swirled domain-warped turbulence
    billow_macro = 1.0 - noise.domain_warp_fbm(
        (h, w), period=(max(8, cx // 2), max(8, cy // 2)), octaves=4, persistence=0.52,
        warp_period=(max(6, cx // 3), max(6, cy // 3)), warp_octaves=3, warp_amp=0.042,
        seed=seed + 13, mode="turbulence", warp_levels=1,
    )
    # Tight kinky curled wool ringlets
    curls = noise.domain_warp_fbm(
        (h, w), period=(cx, cy), octaves=4, persistence=0.55,
        warp_period=(max(8, cx // 2), max(8, cy // 2)), warp_octaves=3, warp_amp=0.036,
        seed=seed + 41, mode="fbm", warp_levels=2,
    )
    # Soft circular puffy wool-ball centers (f1 ONLY, NO hard polygonal vor.edge lines!)
    vor = noise.voronoi(
        (h, w), cells=(cx, cy), jitter=0.95, seed=seed + 57,
        warp_amp=0.028, warp_period=(max(6, cx // 3), max(6, cy // 3)), warp_octaves=3,
        need_f1=True, need_f2=False, need_edge=False, need_cell_id=False,
    )
    soft_puff = np.clip(1.0 - vor.f1 * 0.85, 0.0, 1.0)
    soft_puff = (soft_puff * soft_puff * (3.0 - 2.0 * soft_puff)).astype(np.float32)

    # Fine cottony wool micro-fibers
    fuzz = noise.fbm((h, w), period=(cx * 3, cy * 3), octaves=3, persistence=0.60, seed=seed + 89)

    height = np.clip(0.36 * billow_macro + 0.30 * curls + 0.22 * soft_puff + 0.12 * fuzz, 0.0, 1.0).astype(np.float32)

    # Soft bright fleecy shading (keeps dyeable sheep wool luminous ~208..255!)
    color_mul = (0.88 + 0.22 * height).astype(np.float32)
    roughness = np.clip(rough_base + (0.5 - height) * 0.09, 0.80, 0.97).astype(np.float32)
    subsurface = np.clip(sub_base * (0.72 + 0.50 * height), 0.0, 0.82).astype(np.float32)

    return SurfaceLayer(
        color_mul=color_mul,
        height=height,
        roughness=roughness,
        subsurface=subsurface,
    )


def synth_feather_plumage(
    shape: Tuple[int, int],
    seed: int,
    rows: int = 34,
    cols: int = 44,
) -> SurfaceLayer:
    """
    Organic overlapping teardrop/scalloped avian plumage feathers with curved imbricated
    tips, central rachis quill shaft, angled barbs, and soft downy fibers (no straight brick rows!).
    """
    h, w = shape
    ar = w / float(h)
    r_cnt = max(12, int(round(rows)))
    c_cnt = max(12, int(round(cols * ar)))

    # Organic curved coordinates for scalloped overlapping feather plumes
    u = (np.arange(w, dtype=np.float32) / float(w))[None, :]
    v = (np.arange(h, dtype=np.float32) / float(h))[:, None]
    warp_u = (noise.fbm((h, w), period=(max(6, c_cnt // 4), max(6, r_cnt // 4)), octaves=3, seed=seed + 19) - 0.5) * 0.020
    warp_v = (noise.fbm((h, w), period=(max(6, c_cnt // 4), max(6, r_cnt // 4)), octaves=3, seed=seed + 29) - 0.5) * 0.020

    # Evaluate two staggered overlapping scallop layers so teardrop tips layer naturally!
    gv = (v + warp_v) * float(r_cnt)
    gu_a = (u + warp_u) * float(c_cnt)
    gu_b = gu_a + 0.5

    def _scallop_layer(gu: np.ndarray, gv_shift: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        fu = gu - np.floor(gu)
        dx = (fu - 0.5) * 2.0  # [-1, 1] across feather
        # Curved teardrop bottom contour: bends row boundary into graceful arcs!
        arch = np.sqrt(np.clip(1.0 - dx * dx, 0.0, 1.0))
        curved_v = gv_shift - 0.38 * arch
        fv = curved_v - np.floor(curved_v)  # 0 at top overlap, 1 at curved tip
        dome = np.clip((0.30 + 0.70 * arch) * (0.35 + 0.65 * fv), 0.0, 1.0)
        rachis = np.exp(-((dx * 7.0) ** 2)).astype(np.float32) * (1.0 - 0.35 * fv)
        barbs = (0.5 + 0.5 * np.sin((np.abs(dx) * 8.5 - fv * 4.5) * (2.0 * np.pi))).astype(np.float32)
        return dome.astype(np.float32), rachis, barbs

    dome_a, rach_a, barb_a = _scallop_layer(gu_a, gv)
    dome_b, rach_b, barb_b = _scallop_layer(gu_b, gv + 0.5)
    pick_a = dome_a >= dome_b
    feather_dome = np.where(pick_a, dome_a, dome_b)
    rachis = np.where(pick_a, rach_a, rach_b)
    barbs = np.where(pick_a, barb_a, barb_b)

    fine_down = noise.anisotropic_grain(
        (h, w), direction="vertical", freq_along=max(8, r_cnt // 2), freq_across=max(40, c_cnt * 3),
        warp_amp=0.022, octaves=4, seed=seed + 53,
    )

    height = np.clip(
        feather_dome * 0.46 + fine_down * 0.30 + barbs * 0.12 + rachis * 0.12,
        0.0, 1.0,
    ).astype(np.float32)

    color_mul = (0.87 + 0.25 * height).astype(np.float32)
    roughness = np.clip(0.76 + (0.5 - height) * 0.15 - rachis * 0.08, 0.54, 0.92).astype(np.float32)
    subsurface = np.clip(0.32 * (0.65 + 0.55 * feather_dome), 0.0, 0.65).astype(np.float32)

    return SurfaceLayer(
        color_mul=color_mul,
        height=height,
        roughness=roughness,
        subsurface=subsurface,
    )


def synth_skin_hide(
    shape: Tuple[int, int],
    seed: int,
    pore_cells: int = 96,
    bristle_amp: float = 0.22,
    rough_base: float = 0.62,
    sub_base: float = 0.34,
) -> SurfaceLayer:
    """
    Supple warm biological skin/hide with ultra-fine subtle dermal micro-pores, soft organic
    skin mottling, and optional sparse directional bristles (NEVER coarse polygonal tile cracks!).
    """
    h, w = shape
    ar = w / float(h)
    cx = max(28, int(round(max(pore_cells, 88) * ar)))
    cy = max(28, int(round(max(pore_cells, 88))))

    # Subtle fine biological micro-pores (soft f1 dimples only, NO polygonal vor.edge cracks!)
    pores = noise.voronoi(
        (h, w), cells=(cx, cy), jitter=0.90, seed=seed + 23,
        need_f1=True, need_f2=False, need_edge=False, need_cell_id=False,
    )
    dimple = np.clip(0.72 + 0.28 * noise.smoothstep(0.05, 0.55, pores.f1), 0.0, 1.0)
    folds = noise.domain_warp_fbm(
        (h, w), period=(max(6, int(12 * ar)), 12), octaves=4, persistence=0.52,
        warp_period=(max(4, int(6 * ar)), 6), warp_amp=0.045, seed=seed + 61,
    )
    grain = noise.fbm((h, w), period=(max(16, int(44 * ar)), 44), octaves=3, seed=seed + 71)
    skin_h = np.clip(0.28 * dimple + 0.44 * folds + 0.28 * grain, 0.0, 1.0)

    if bristle_amp > 0.0:
        bristles = noise.anisotropic_grain(
            (h, w), direction="vertical", freq_along=16, freq_across=max(56, int(112 * ar)),
            warp_amp=0.02, octaves=3, seed=seed + 97,
        )
        height = np.clip((1.0 - bristle_amp) * skin_h + bristle_amp * bristles, 0.0, 1.0).astype(np.float32)
    else:
        height = skin_h.astype(np.float32)

    color_mul = (0.91 + 0.18 * height).astype(np.float32)
    roughness = np.clip(rough_base + (0.5 - height) * 0.14, 0.32, 0.88).astype(np.float32)
    subsurface = np.clip(sub_base * (0.78 + 0.42 * height), 0.0, 0.65).astype(np.float32)

    return SurfaceLayer(
        color_mul=color_mul,
        height=height,
        roughness=roughness,
        subsurface=subsurface,
    )


def synth_wet_snout(shape: Tuple[int, int], seed: int) -> SurfaceLayer:
    """Glossy pebbled wet leather nose / snout (pig snout, cow muzzle, dog/cat/bear/fox nose)."""
    h, w = shape
    ar = w / float(h)
    vor = noise.voronoi(
        (h, w), cells=(max(32, int(84 * ar)), 84), jitter=0.90, seed=seed + 31,
        need_f1=True, need_f2=False, need_edge=True, need_cell_id=False,
    )
    pebble = np.clip(1.0 - vor.f1 * 1.05, 0.0, 1.0)
    grooves = noise.smoothstep(0.0, 0.18, vor.edge)
    height = np.clip(0.62 * pebble + 0.38 * grooves, 0.0, 1.0).astype(np.float32)
    color_mul = (0.90 + 0.20 * height).astype(np.float32)
    # Wet glistening nose sheen!
    roughness = np.clip(0.18 + (1.0 - grooves) * 0.14, 0.12, 0.38).astype(np.float32)
    subsurface = np.full((h, w), 0.18, dtype=np.float32)
    return SurfaceLayer(color_mul=color_mul, height=height, roughness=roughness, subsurface=subsurface)


def synth_keratin_hard(
    shape: Tuple[int, int],
    seed: int,
    direction: str = "horizontal",
    ridge_freq: int = 28,
    rough_base: float = 0.24,
) -> SurfaceLayer:
    """
    Ridged hard keratin for horns (cow, goat annular ridges), hooves, beaks, claws, and scaled feet.
    """
    h, w = shape
    ar = w / float(h)
    if direction == "horizontal":
        period = (max(4, int(6 * ar)), max(12, ridge_freq))
    else:
        period = (max(12, int(ridge_freq * ar)), 6)

    annular = noise.ridged_fbm((h, w), period=period, octaves=4, persistence=0.55, seed=seed + 43)
    striations = noise.anisotropic_grain(
        (h, w), direction="vertical" if direction == "horizontal" else "horizontal",
        freq_along=8, freq_across=max(40, int(64 * ar)), warp_amp=0.015, octaves=3, seed=seed + 79,
    )
    height = np.clip(0.62 * annular + 0.38 * striations, 0.0, 1.0).astype(np.float32)
    color_mul = (0.84 + 0.30 * height).astype(np.float32)
    roughness = np.clip(rough_base + (0.55 - height) * 0.16, 0.14, 0.48).astype(np.float32)
    subsurface = np.full((h, w), 0.04, dtype=np.float32)
    return SurfaceLayer(color_mul=color_mul, height=height, roughness=roughness, subsurface=subsurface)


def synth_armadillo_scutes(shape: Tuple[int, int], seed: int) -> SurfaceLayer:
    """
    Articulated overlapping organic keratin armor scutes with crisp transverse hinge
    bands, rounded hexagonal osteoderm scales, and satin shell specular (Armadillo carapace).
    """
    h, w = shape
    # Transverse articulated shell bands (curved organic rows, narrower crisp hinges)
    bands = noise.masonry_grid(
        (h, w), rows=34, cols=30, stagger=0.5,
        mortar_width=0.055, bevel_width=0.22, jitter=0.14,
        warp_amp=0.012, warp_period=10, seed=seed + 17,
    )
    # Rounded polygonal osteoderm keratin scutes layered organically across the carapace
    scutes = noise.voronoi(
        (h, w), cells=(54, 54), jitter=0.52, seed=seed + 59,
        warp_amp=0.008, warp_period=10,
        need_f1=True, need_f2=False, need_edge=True, need_cell_id=True,
    )
    hinge_groove = 1.0 - bands.mortar_mask
    scute_seam = noise.smoothstep(0.02, 0.16, scutes.edge)
    scute_dome = np.clip(1.0 - scutes.f1 * 0.85, 0.0, 1.0)
    pits = noise.fbm((h, w), period=56, octaves=3, seed=seed + 83)

    # Rounded domed armor plates (blending transverse bands + hexagonal osteoderms)
    lu = bands.local_u
    lv = bands.local_v
    arch_dome = np.sqrt(np.clip(np.sin(np.pi * lu) * np.sin(np.pi * lv), 0.0, 1.0)).astype(np.float32)
    plate_h = np.clip(
        0.44 * (0.45 * bands.height + 0.55 * arch_dome)
        + 0.42 * (0.55 * scute_seam + 0.45 * scute_dome)
        + 0.14 * pits,
        0.0, 1.0,
    ) * (0.32 + 0.68 * hinge_groove)
    height = np.clip(plate_h * (0.88 + 0.22 * (0.5 * bands.brick_id + 0.5 * scutes.cell_id)), 0.0, 1.0).astype(np.float32)

    # Crisp recessed dark hinge crevices + warm sunlit scute bevel catchlights
    color_mul = np.clip(0.78 + 0.34 * height + 0.07 * bands.bevel_mask, 0.58, 1.22).astype(np.float32)
    # Satin keratin shell polish on plate crowns, rougher dusty crevices in hinges
    roughness = np.clip(0.28 + bands.mortar_mask * 0.42 + (1.0 - scute_seam) * 0.20 + (0.5 - pits) * 0.08, 0.20, 0.84).astype(np.float32)
    subsurface = np.full((h, w), 0.05, dtype=np.float32)
    return SurfaceLayer(color_mul=color_mul, height=height, roughness=roughness, subsurface=subsurface)


def synth_botanical_moss(shape: Tuple[int, int], seed: int, allow_subsurface: bool = True) -> SurfaceLayer:
    """
    Rich layered ancient moss & foliage tufts (Sniffer mossy back & Iron Golem creeping vines).
    """
    h, w = shape
    ar = w / float(h)
    cx = max(18, int(round(46 * ar)))
    cy = 46

    clusters = noise.voronoi(
        (h, w), cells=(cx, cy), jitter=0.92, seed=seed + 29,
        warp_amp=0.024, warp_period=(max(8, cx // 3), max(8, cy // 3)),
        need_f1=True, need_f2=False, need_edge=True, need_cell_id=True,
    )
    fronds = noise.ridged_fbm((h, w), period=(cx * 2, cy * 2), octaves=4, persistence=0.58, seed=seed + 67)
    fine_leaf = noise.fbm((h, w), period=(cx * 3, cy * 3), octaves=3, seed=seed + 113)

    tuft = np.clip((1.0 - clusters.f1 * 1.1) * (0.40 + 0.60 * noise.smoothstep(0.0, 0.22, clusters.edge)), 0.0, 1.0)
    height = np.clip(0.45 * tuft + 0.35 * fronds + 0.20 * fine_leaf, 0.0, 1.0).astype(np.float32)
    # Rich natural botanical tone variation across leaf clusters
    color_mul = np.clip(0.78 + 0.36 * height + (clusters.cell_id - 0.5) * 0.14, 0.60, 1.25).astype(np.float32)
    roughness = np.clip(0.76 + (0.5 - height) * 0.18, 0.58, 0.94).astype(np.float32)
    subsurface = (np.clip(0.42 * (0.65 + 0.55 * height), 0.0, 0.72).astype(np.float32)) if allow_subsurface else None
    return SurfaceLayer(color_mul=color_mul, height=height, roughness=roughness, subsurface=subsurface)


def synth_leather_tack(shape: Tuple[int, int], seed: int, is_collar: bool = False) -> SurfaceLayer:
    """
    Pebbled saddle leather & stitched dyeable pet collars (neutral grayscale safe when `is_collar=True`).
    """
    h, w = shape
    ar = w / float(h)
    cells_y = 68 if is_collar else 54
    vor = noise.voronoi(
        (h, w), cells=(max(20, int(cells_y * ar)), cells_y), jitter=0.88, seed=seed + 37,
        need_f1=True, need_f2=False, need_edge=True, need_cell_id=False,
    )
    pebble = np.clip(0.65 + 0.35 * noise.smoothstep(0.0, 0.22, vor.edge) - 0.20 * vor.f1, 0.0, 1.0)
    grain = noise.fbm((h, w), period=(max(12, int(24 * ar)), 24), octaves=3, seed=seed + 71)
    height = np.clip(0.62 * pebble + 0.38 * grain, 0.0, 1.0).astype(np.float32)
    if is_collar:
        # Keep collar shading crisp yet high-luminance neutral for vivid Minecraft dyeing
        color_mul = (0.88 + 0.22 * height).astype(np.float32)
        roughness = np.clip(0.42 + (0.5 - height) * 0.14, 0.30, 0.62).astype(np.float32)
    else:
        color_mul = (0.84 + 0.28 * height).astype(np.float32)
        roughness = np.clip(0.46 + (0.5 - height) * 0.16, 0.32, 0.68).astype(np.float32)
    subsurface = np.zeros((h, w), dtype=np.float32)
    return SurfaceLayer(color_mul=color_mul, height=height, roughness=roughness, subsurface=subsurface)


def synth_forged_metal(
    shape: Tuple[int, int],
    seed: int,
    weathered: bool = True,
    metallic_base: float = 0.88,
    rough_base: float = 0.30,
) -> SurfaceLayer:
    """
    Hammered & brushed wrought metal for Iron Golem plates and saddle/bridle buckles & bits.
    Strictly sets `subsurface = 0.0` to obey Bedrock 1.21.30 Metalness/Subsurface mutual exclusion.
    """
    h, w = shape
    ar = w / float(h)
    brushed = noise.anisotropic_grain(
        (h, w), direction="horizontal", freq_along=8, freq_across=max(32, int(56 / max(ar, 0.5))),
        warp_amp=0.015, octaves=4, seed=seed + 47,
    )
    if weathered:
        dents = noise.voronoi(
            (h, w), cells=(max(16, int(28 * ar)), 28), jitter=0.90, seed=seed + 83,
            need_f1=True, need_f2=False, need_edge=True, need_cell_id=False,
        )
        hammer = np.clip(0.55 + 0.45 * dents.f1, 0.0, 1.0)
        scratches = noise.ridged_fbm((h, w), period=(max(12, int(24 * ar)), 24), octaves=3, seed=seed + 127)
        patina = noise.fbm((h, w), period=(max(8, int(14 * ar)), 14), octaves=4, seed=seed + 151)
        height = np.clip(0.45 * hammer + 0.30 * brushed + 0.15 * (1.0 - scratches * 0.5) + 0.10 * patina, 0.0, 1.0).astype(np.float32)
        color_mul = np.clip(0.86 + 0.24 * height - 0.08 * np.clip(patina - 0.55, 0.0, 1.0), 0.72, 1.18).astype(np.float32)
        metallic = np.clip(metallic_base - 0.18 * noise.smoothstep(0.58, 0.82, patina), 0.62, 0.96).astype(np.float32)
        roughness = np.clip(rough_base + 0.26 * noise.smoothstep(0.50, 0.82, patina) + (0.5 - height) * 0.12, 0.16, 0.68).astype(np.float32)
    else:
        height = np.clip(0.65 * brushed + 0.35 * noise.fbm((h, w), period=24, octaves=3, seed=seed + 91), 0.0, 1.0).astype(np.float32)
        color_mul = (0.90 + 0.20 * height).astype(np.float32)
        metallic = np.full((h, w), metallic_base, dtype=np.float32)
        roughness = np.clip(rough_base + (0.5 - height) * 0.10, 0.14, 0.42).astype(np.float32)

    subsurface = np.zeros((h, w), dtype=np.float32)
    return SurfaceLayer(
        color_mul=color_mul,
        height=height,
        roughness=roughness,
        metallic=metallic,
        subsurface=subsurface,
    )


def synth_gossamer_wings(shape: Tuple[int, int], seed: int) -> SurfaceLayer:
    """Delicate veined translucent insect wings (for all 4 Bee variants)."""
    h, w = shape
    cells = noise.voronoi(
        (h, w), cells=(28, 28), jitter=0.78, seed=seed + 53,
        warp_amp=0.015, warp_period=8,
        need_f1=False, need_f2=False, need_edge=True, need_cell_id=False,
    )
    veins = 1.0 - noise.smoothstep(0.02, 0.12, cells.edge)
    irid = noise.fbm((h, w), period=14, octaves=3, seed=seed + 97)
    height = np.clip(0.35 + 0.55 * veins + 0.10 * irid, 0.0, 1.0).astype(np.float32)
    color_mul = (0.92 + 0.16 * veins + (irid - 0.5) * 0.08).astype(np.float32)
    # Subtle iridescent pastel sheen on gossamer wing membranes
    tint = np.zeros((h, w, 3), dtype=np.float32)
    tint[..., 0] = (irid - 0.5) * 14.0
    tint[..., 1] = (0.5 - np.abs(irid - 0.5)) * 12.0
    tint[..., 2] = (0.5 - irid) * 18.0 + 6.0
    roughness = np.clip(0.11 + 0.18 * veins, 0.08, 0.34).astype(np.float32)
    subsurface = np.clip(0.86 - 0.25 * veins, 0.50, 0.94).astype(np.float32)
    return SurfaceLayer(
        color_mul=color_mul,
        color_tint=tint,
        height=height,
        roughness=roughness,
        subsurface=subsurface,
    )


# ---------- Material Compositor & Sculpted Jewel Eyes ----------

@dataclass
class MobPBRCanvas:
    """Working HD canvas for compositing multiple biological surface layers cleanly."""

    albedo_f32: np.ndarray     # (H, W, 3) float32 [0, 255]
    height: np.ndarray         # (H, W) float32 [0, 1]
    metallic: np.ndarray       # (H, W) float32 [0, 1]
    emissive: np.ndarray       # (H, W) float32 [0, 1]
    roughness: np.ndarray      # (H, W) float32 [0, 1]
    subsurface: np.ndarray     # (H, W) float32 [0, 1]
    use_mers: bool = True

    @classmethod
    def from_base_layer(cls, base_rgb: np.ndarray, layer: SurfaceLayer, use_mers: bool = True) -> "MobPBRCanvas":
        h, w = base_rgb.shape[:2]
        alb = base_rgb * layer.color_mul[..., None]
        if layer.color_tint is not None:
            alb = alb + layer.color_tint
        met = layer.metallic.copy() if layer.metallic is not None else np.zeros((h, w), dtype=np.float32)
        emi = layer.emissive.copy() if layer.emissive is not None else np.zeros((h, w), dtype=np.float32)
        rgh = layer.roughness.copy()
        sub = layer.subsurface.copy() if (layer.subsurface is not None and use_mers) else np.zeros((h, w), dtype=np.float32)
        return cls(
            albedo_f32=np.clip(alb, 0.0, 255.0).astype(np.float32),
            height=layer.height.copy(),
            metallic=met,
            emissive=emi,
            roughness=rgh,
            subsurface=sub,
            use_mers=use_mers,
        )

    def blend_layer(self, base_rgb: np.ndarray, layer: SurfaceLayer, mask: np.ndarray, height_bias: float = 0.0) -> None:
        """Composite a specialized biological material zone onto the canvas cleanly."""
        m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
        if float(m.max()) < 1e-4:
            return
        m3 = m[..., None]
        layer_alb = base_rgb * layer.color_mul[..., None]
        if layer.color_tint is not None:
            layer_alb = layer_alb + layer.color_tint
        layer_alb = np.clip(layer_alb, 0.0, 255.0)

        self.albedo_f32 = self.albedo_f32 * (1.0 - m3) + layer_alb * m3
        lh = np.clip(layer.height + height_bias, 0.0, 1.0)
        self.height = self.height * (1.0 - m) + lh * m
        self.roughness = self.roughness * (1.0 - m) + layer.roughness * m
        if layer.metallic is not None:
            self.metallic = self.metallic * (1.0 - m) + layer.metallic * m
        else:
            self.metallic = self.metallic * (1.0 - m)
        if layer.emissive is not None:
            self.emissive = self.emissive * (1.0 - m) + layer.emissive * m
        if self.use_mers:
            if layer.subsurface is not None:
                self.subsurface = self.subsurface * (1.0 - m) + layer.subsurface * m
            else:
                self.subsurface = self.subsurface * (1.0 - m)


def apply_sculpted_eyes(
    canvas: MobPBRCanvas,
    ctx: MobContext,
    base_rgb: np.ndarray,
    eye_roughness: float = 0.08,
    eye_emissive: float = 0.0,
    jewel_iris_boost: float = 0.0,
) -> None:
    """
    Sculpt glossy domed corneas + subtle recessed eyelid rims + jewel iris clarity
    strictly inside `ctx.eye_rects_hd` without moving a single eye pixel.
    """
    if not ctx.eye_rects_hd:
        return
    h, w = ctx.th, ctx.tw
    for x0, y0, x1, y1 in ctx.eye_rects_hd:
        ew = max(1, x1 - x0)
        eh = max(1, y1 - y0)

        # Subtle recessed eyelid crease right outside the eye rectangle (2-3px halo)
        pad = max(2, min(ew, eh) // 5)
        py0, py1 = max(0, y0 - pad), min(h, y1 + pad)
        px0, px1 = max(0, x0 - pad), min(w, x1 + pad)
        rim = np.zeros((py1 - py0, px1 - px0), dtype=np.float32)
        rim[:, :] = 1.0
        rim[(y0 - py0):(y1 - py0), (x0 - px0):(x1 - px0)] = 0.0
        rim = ndimage.gaussian_filter(rim, sigma=max(1.0, pad * 0.55))
        rim[(y0 - py0):(y1 - py0), (x0 - px0):(x1 - px0)] = 0.0
        rim *= ctx.active_hd[py0:py1, px0:px1].astype(np.float32)
        canvas.height[py0:py1, px0:px1] = np.clip(canvas.height[py0:py1, px0:px1] - 0.14 * rim, 0.0, 1.0)
        canvas.albedo_f32[py0:py1, px0:px1] *= (1.0 - 0.12 * rim)[..., None]

        # Domed cornea lens profile inside the eye rectangle
        yy = np.linspace(-1.0, 1.0, eh, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, ew, dtype=np.float32)[None, :]
        r2 = np.clip(xx * xx + yy * yy, 0.0, 1.4)
        dome = np.sqrt(np.clip(1.0 - 0.55 * r2, 0.05, 1.0)).astype(np.float32)

        # Restore razor-sharp clean eye color (with subtle jewel-iris depth & catchlight)
        eye_src = base_rgb[y0:y1, x0:x1].copy()
        luma = 0.299 * eye_src[..., 0] + 0.587 * eye_src[..., 1] + 0.114 * eye_src[..., 2]
        chroma = eye_src.max(axis=-1) - eye_src.min(axis=-1)
        is_iris = (chroma > 22.0) | ((luma > 35.0) & (luma < 210.0))

        # Slight radial lens vignette + tiny glossy micro-catchlight on dark/iris cornea
        shade = 0.90 + 0.16 * dome
        if jewel_iris_boost > 0.0:
            # Enrich jewel iris saturation (cats!)
            mean_c = eye_src.mean(axis=-1, keepdims=True)
            iris_f = is_iris.astype(np.float32)[..., None]
            eye_src = eye_src + (eye_src - mean_c) * (jewel_iris_boost * iris_f)
        eye_col = np.clip(eye_src * shade[..., None], 0.0, 255.0)

        # Tiny specular glint pinpoint in upper-left of dark pupil/iris pixels
        glint = np.exp(-(((xx + 0.32) * 3.8) ** 2 + ((yy + 0.32) * 3.8) ** 2)).astype(np.float32)
        dark_or_iris = ((luma < 185.0).astype(np.float32))
        eye_col = np.clip(eye_col + glint[..., None] * dark_or_iris[..., None] * 38.0, 0.0, 255.0)

        act = ctx.active_hd[y0:y1, x0:x1].astype(np.float32)
        a3 = act[..., None]
        canvas.albedo_f32[y0:y1, x0:x1] = canvas.albedo_f32[y0:y1, x0:x1] * (1.0 - a3) + eye_col * a3
        canvas.height[y0:y1, x0:x1] = canvas.height[y0:y1, x0:x1] * (1.0 - act) + (0.48 + 0.42 * dome) * act
        canvas.roughness[y0:y1, x0:x1] = canvas.roughness[y0:y1, x0:x1] * (1.0 - act) + eye_roughness * act
        canvas.metallic[y0:y1, x0:x1] *= (1.0 - act)
        if canvas.use_mers:
            canvas.subsurface[y0:y1, x0:x1] *= (1.0 - act)
        if eye_emissive > 0.0:
            # Apply gentle glow primarily to iris / pupil pixels (never blinding white sclera!)
            emi_mask = np.where((luma < 230.0) | (chroma > 20.0), 1.0, 0.20).astype(np.float32)
            canvas.emissive[y0:y1, x0:x1] = np.maximum(
                canvas.emissive[y0:y1, x0:x1],
                eye_emissive * emi_mask * dome * act,
            )


def finalize_mob_material(
    canvas: MobPBRCanvas,
    ctx: MobContext,
    normal_strength: float = 2.6,
    cavity_strength: float = 0.16,
    edge_hl_strength: float = 0.08,
    saturation: float = 1.08,
    contrast: float = 1.03,
    warmth: float = 0.0,
) -> pbr.PBRMaterial:
    """
    Finalize a MobPBRCanvas into a UV-masked, cavity-shaded, DirectX-normal PBRMaterial.
    Strictly preserves neutral grayscale on `dye_hd` (sheep wool & pet collars) and exact
    discrete `ctx.alpha_hd` values!
    """
    alb_u8 = np.clip(np.rint(canvas.albedo_f32), 0, 255).astype(np.uint8)

    # Save exact neutral grayscale dye pixels BEFORE any warmth/saturation boost so wool/collars stay neutral!
    dye_saved = alb_u8.copy() if ctx.is_dye_mask else None
    eye_saved = alb_u8.copy()

    # Omnidirectional cavity AO + crisp convex edge highlights (non-periodic for UV sheets!)
    if cavity_strength > 0.0:
        alb_u8 = pbr.apply_cavity_ao(
            alb_u8, canvas.height, strength=cavity_strength,
            radius_px=max(2, min(ctx.th, ctx.tw) // 160),
            warm_shadow_shift=(not ctx.is_dye_mask), periodic=False,
        )
    if edge_hl_strength > 0.0:
        alb_u8 = pbr.apply_edge_highlight(
            alb_u8, canvas.height, strength=edge_hl_strength,
            radius_px=max(2, min(ctx.th, ctx.tw) // 220),
            periodic=False,
        )

    # Subtle vibrant illustrated-HD harmony on non-dye body regions
    if saturation != 1.0 or contrast != 1.0 or warmth != 0.0:
        alb_u8 = pbr.vibrant_harmonize(
            alb_u8, saturation=saturation, contrast=contrast, brightness=1.0, warmth=warmth,
        )

    # Preserve pure neutral grayscale (R == G == B) on dyeable sheep wool & pet collars!
    if ctx.is_dye_mask and dye_saved is not None and ctx.dye_hd.any():
        # Apply gentle neutral cavity AO only to dyeable pixels, then enforce R == G == B
        dye_ao = pbr.apply_cavity_ao(
            dye_saved, canvas.height, strength=cavity_strength * 0.75,
            radius_px=max(2, min(ctx.th, ctx.tw) // 160),
            warm_shadow_shift=False, periodic=False,
        )
        gray = np.clip(
            np.rint(0.299 * dye_ao[..., 0] + 0.587 * dye_ao[..., 1] + 0.114 * dye_ao[..., 2]),
            0, 255,
        ).astype(np.uint8)
        for ch in range(3):
            alb_u8[..., ch] = np.where(ctx.dye_hd, gray, alb_u8[..., ch])

    # Keep sculpted eyes crisp and unmudded by cavity AO
    if np.any(ctx.eye_hd > 0.5):
        em = ctx.eye_hd > 0.5
        for ch in range(3):
            alb_u8[..., ch] = np.where(em, eye_saved[..., ch], alb_u8[..., ch])

    # Compute DirectX (-Y green-down) tangent-space normal from heightmap
    # Flatten height slightly outside active UV islands before gradient so borders don't spike!
    h_bled = canvas.height.copy()
    if not np.all(ctx.active_hd):
        _, idx = ndimage.distance_transform_edt(~ctx.active_hd, return_indices=True)
        h_bled = canvas.height[idx[0], idx[1]]
    normal_u8 = pbr.height_to_normal(
        h_bled, strength=normal_strength, periodic=False, convention="directx", scale_invariant=True,
    )
    normal_u8[~ctx.active_hd] = NEUTRAL_NORMAL

    # Assemble RGBA albedo with exact UV-safe alpha and bleed RGB into strictly empty (alpha==0) margins
    rgba = np.empty((ctx.th, ctx.tw, 4), dtype=np.uint8)
    rgba[..., :3] = alb_u8
    rgba[..., 3] = ctx.alpha_hd
    rgba = bleed_rgb_into_empty(rgba, empty_mask=~ctx.active_hd)

    # Zero metallic, emissive, subsurface strictly outside active UV islands
    act_f = ctx.active_hd
    met = np.where(act_f, np.clip(canvas.metallic, 0.0, 1.0), 0.0).astype(np.float32)
    emi = np.where(act_f, np.clip(canvas.emissive, 0.0, 1.0), 0.0).astype(np.float32)
    rgh = np.where(act_f, np.clip(canvas.roughness, 0.04, 0.98), 0.85).astype(np.float32)
    sub = (
        np.where(act_f, np.clip(canvas.subsurface, 0.0, 1.0), 0.0).astype(np.float32)
        if canvas.use_mers
        else None
    )

    return pbr.PBRMaterial(
        albedo=rgba,
        height=canvas.height,
        metallic=met,
        emissive=emi,
        roughness=rgh,
        subsurface=sub,
        normal=normal_u8,
        normal_strength=normal_strength,
        periodic=False,
    )


# ---------- Helper Semantic Mask Extractors ----------

def _leg_bottom_hoof_mask(ctx: MobContext, leg_substrings: Sequence[str], bottom_frac: float = 0.22) -> np.ndarray:
    """Detect lower hoof strips on leg UV boxes (dark keratin hooves at bottom of legs)."""
    legs = ctx.bone_mask_van(*leg_substrings)
    if not legs.any():
        return np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    rgb = ctx.van_rgba[..., :3].astype(np.float32)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # Find each connected leg island and mark its bottom rows (and very dark lower toes)
    labeled, n = ndimage.label(legs)
    hoof = np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    for i in range(1, n + 1):
        m = labeled == i
        ys, _ = np.where(m)
        y0, y1 = int(ys.min()), int(ys.max())
        span = max(1, y1 - y0 + 1)
        cut = y1 - max(1, int(round(span * bottom_frac))) + 1
        hoof |= m & (np.arange(ctx.src_h)[:, None] >= cut)
    # Also include glossy hoof pixels flagged in vanilla MERS inside legs
    hoof |= legs & (ctx.van_mers[..., 2] < 110) & (luma < 120)
    return hoof & ctx.van_active


def _van_metal_mask(ctx: MobContext) -> np.ndarray:
    """Exact metal hardware pixels flagged in vanilla MERS (`M > 64`)."""
    return ctx.van_active & (ctx.van_mers[..., 0] > 64)


# ---------- 19 Passive Mob Family Synthesizers ----------

def synth_cow(ctx: MobContext) -> pbr.PBRMaterial:
    pid = ctx.entry["id"]
    is_cold = "cold" in pid
    is_warm = "warm" in pid

    # Detect horns, snout, hooves, udder
    head_m = ctx.bone_mask_van("head")
    legs_m = ctx.bone_mask_van("leg")
    body_m = ctx.bone_mask_van("body")
    rgb = ctx.van_rgba[..., :3].astype(np.float32)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    # Horns in cow variants (exact vanilla UV regions + bone cubes)
    horn_van = np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    if is_cold:
        horn_van[32:40, 0:8] = True
    elif is_warm:
        horn_van[0:6, 27:47] = True
    else:
        horn_van[0:5, 22:26] = True
    horn_van &= ctx.van_active

    # Snout (broad wet muzzle box on cow_v2/cow_cold/cow_warm/cow)
    snout_van = np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    if is_cold:
        snout_van[32:38, 8:24] = True
    elif ctx.src_h == 64:
        snout_van[32:38, 0:16] = True
    else:
        # Legacy 64x32 cow muzzle on lower front head
        snout_van[11:14, 7:13] = True
    snout_van &= ctx.van_active

    hoof_van = _leg_bottom_hoof_mask(ctx, ("leg",), bottom_frac=0.20)
    # Pink udder (high red relative to green/blue on body)
    udder_van = body_m & (rgb[..., 0] > rgb[..., 1] + 22) & (rgb[..., 0] > 170)

    rigid_van = horn_van | hoof_van | snout_van
    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.42 if is_cold else 0.34,
        feather_dir="vertical",
        smooth_within_patch=0.65,
    )

    coat_style = "shaggy_highland" if is_cold else "velvet_hide"
    coat = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style=coat_style, direction="vertical")
    canvas = MobPBRCanvas.from_base_layer(base_rgb, coat, use_mers=True)

    # Udder soft rosy skin
    if udder_van.any():
        skin = synth_skin_hide((ctx.th, ctx.tw), ctx.seed + 5, pore_cells=60, bristle_amp=0.05, rough_base=0.58, sub_base=0.38)
        canvas.blend_layer(base_rgb, skin, ctx.up_mask(udder_van, smooth_px=1.5))

    # Wet glossy snout
    if snout_van.any():
        snout_l = synth_wet_snout((ctx.th, ctx.tw), ctx.seed + 9)
        canvas.blend_layer(base_rgb, snout_l, ctx.up_mask(snout_van, smooth_px=1.2), height_bias=0.04)

    # Keratin ridged horns & glossy dark hooves
    if horn_van.any():
        horn_l = synth_keratin_hard((ctx.th, ctx.tw), ctx.seed + 13, direction="horizontal", ridge_freq=32, rough_base=0.22)
        canvas.blend_layer(base_rgb, horn_l, ctx.up_mask(horn_van, smooth_px=0.8), height_bias=0.06)
    if hoof_van.any():
        hoof_l = synth_keratin_hard((ctx.th, ctx.tw), ctx.seed + 17, direction="vertical", ridge_freq=26, rough_base=0.22)
        canvas.blend_layer(base_rgb, hoof_l, ctx.up_mask(hoof_van, smooth_px=0.8), height_bias=0.03)

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.08, eye_emissive=0.0)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=3.0 if is_cold else 2.3,
        cavity_strength=0.18 if is_cold else 0.14,
        saturation=1.10 if is_warm else 1.07,
        warmth=0.04 if is_warm else 0.0,
    )


def synth_sheep(ctx: MobContext) -> pbr.PBRMaterial:
    # CRITICAL: dye_alpha_mask (`alpha == 255` dyeable wool, `alpha == 3` sheared skin/face/hooves)!
    hoof_van = _leg_bottom_hoof_mask(ctx, ("leg",), bottom_frac=0.22) & (~ctx.van_dye)
    rigid_van = ctx.van_dye | hoof_van

    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.20, feather_dir="vertical", smooth_within_patch=0.70,
    )

    # Sheared rosy-beige skin base (`alpha == 3`)
    skin = synth_skin_hide((ctx.th, ctx.tw), ctx.seed, pore_cells=56, bristle_amp=0.18, rough_base=0.72, sub_base=0.28)
    canvas = MobPBRCanvas.from_base_layer(base_rgb, skin, use_mers=True)

    # Dense curly fleecy dyeable wool (`alpha == 255`, strictly neutral grayscale preserved in finalize!)
    wool = synth_curly_wool((ctx.th, ctx.tw), ctx.seed + 11, curl_cells=42, rough_base=0.90, sub_base=0.58)
    canvas.blend_layer(base_rgb, wool, ctx.dye_hd.astype(np.float32), height_bias=0.10)

    # Glossy dark keratin hooves
    if hoof_van.any():
        hoof_l = synth_keratin_hard((ctx.th, ctx.tw), ctx.seed + 23, direction="vertical", ridge_freq=28, rough_base=0.24)
        canvas.blend_layer(base_rgb, hoof_l, ctx.up_mask(hoof_van, smooth_px=0.8))

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.08, eye_emissive=0.0)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.9,
        cavity_strength=0.17,
        edge_hl_strength=0.09,
        saturation=1.06,
        warmth=0.02,
    )


def synth_pig(ctx: MobContext) -> pbr.PBRMaterial:
    pid = ctx.entry["id"]
    is_cold = "cold" in pid
    is_warm = "warm" in pid
    is_saddle = "saddle" in pid

    # Snout cube uv=[16,16], size=[4,3,1] -> x=[16..26), y=[16..20)
    snout_van = np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    snout_van[16:20, 16:26] = True
    snout_van &= ctx.van_active
    hoof_van = _leg_bottom_hoof_mask(ctx, ("leg",), bottom_frac=0.18)
    metal_van = _van_metal_mask(ctx)

    # Saddle leather detection on pig_saddle (brownish leather pixels on body)
    saddle_van = np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    if is_saddle:
        rgb = ctx.van_rgba[..., :3].astype(np.float32)
        # Brown saddle leather has much lower blue & greener/darker hue than rosy pink pig skin
        saddle_van = ctx.van_active & (~metal_van) & (
            ((rgb[..., 0] < 165) & (rgb[..., 2] < 95) & (rgb[..., 0] > rgb[..., 2] + 25))
            | (ctx.van_mers[..., 2] < 120)
        )
        # Keep saddle strictly on body (not face/snout)
        saddle_van &= ~ctx.bone_mask_van("head")

    rigid_van = snout_van | hoof_van | metal_van | saddle_van
    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.38 if is_cold else 0.18,
        feather_dir="vertical",
        smooth_within_patch=0.72,
    )

    if is_cold:
        # Shaggy winter pig bristles!
        coat = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style="shaggy_highland", direction="vertical")
        canvas = MobPBRCanvas.from_base_layer(base_rgb, coat, use_mers=True)
    elif is_warm:
        # Earthy mahogany bristled hide
        hide = synth_skin_hide((ctx.th, ctx.tw), ctx.seed, pore_cells=58, bristle_amp=0.36, rough_base=0.68, sub_base=0.22)
        canvas = MobPBRCanvas.from_base_layer(base_rgb, hide, use_mers=True)
    else:
        # Warm rosy pig hide with fine dermal pores & soft sparse bristles
        hide = synth_skin_hide((ctx.th, ctx.tw), ctx.seed, pore_cells=64, bristle_amp=0.18, rough_base=0.58, sub_base=0.36)
        canvas = MobPBRCanvas.from_base_layer(base_rgb, hide, use_mers=True)

    # Plump glossy rosy snout
    if snout_van.any():
        snout_l = synth_wet_snout((ctx.th, ctx.tw), ctx.seed + 7)
        snout_l.subsurface = np.full((ctx.th, ctx.tw), 0.34, dtype=np.float32)
        canvas.blend_layer(base_rgb, snout_l, ctx.up_mask(snout_van, smooth_px=1.0), height_bias=0.05)

    # Dark satin hooves
    if hoof_van.any():
        hoof_l = synth_keratin_hard((ctx.th, ctx.tw), ctx.seed + 13, direction="vertical", ridge_freq=28, rough_base=0.26)
        canvas.blend_layer(base_rgb, hoof_l, ctx.up_mask(hoof_van, smooth_px=0.8))

    # Pig saddle leather & forged metallic buckle/stirrup rings
    if saddle_van.any():
        leather = synth_leather_tack((ctx.th, ctx.tw), ctx.seed + 19, is_collar=False)
        canvas.blend_layer(base_rgb, leather, ctx.up_mask(saddle_van, smooth_px=0.8), height_bias=0.08)
    if metal_van.any():
        metal = synth_forged_metal((ctx.th, ctx.tw), ctx.seed + 29, weathered=False, metallic_base=0.92, rough_base=0.22)
        canvas.blend_layer(base_rgb, metal, ctx.up_mask(metal_van, smooth_px=0.5), height_bias=0.12)

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.08, eye_emissive=0.0)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.8 if is_cold else 2.2,
        cavity_strength=0.16,
        saturation=1.10,
        warmth=0.03,
    )


def synth_chicken(ctx: MobContext) -> pbr.PBRMaterial:
    beak_van = ctx.bone_mask_van("beak")
    comb_van = ctx.bone_mask_van("comb")
    legs_van = ctx.bone_mask_van("leg")
    # Also catch red wattle/comb pixels on head front/chin
    rgb = ctx.van_rgba[..., :3].astype(np.float32)
    red_flesh = ctx.van_active & (rgb[..., 0] > 145) & (rgb[..., 1] < 85) & (rgb[..., 2] < 85)
    comb_van = comb_van | red_flesh

    rigid_van = beak_van | comb_van | legs_van
    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.24, feather_dir="vertical", smooth_within_patch=0.65,
    )

    # Overlapping layered plumage feathers across body, wings & head
    feathers = synth_feather_plumage((ctx.th, ctx.tw), ctx.seed, rows=32, cols=44)
    canvas = MobPBRCanvas.from_base_layer(base_rgb, feathers, use_mers=True)

    # Bright bumpy fleshy red comb & wattle (rich velvety shading without flat red clipping)
    if comb_van.any():
        flesh = synth_skin_hide((ctx.th, ctx.tw), ctx.seed + 7, pore_cells=92, bristle_amp=0.0, rough_base=0.34, sub_base=0.48)
        flesh.color_mul = (0.76 + 0.28 * flesh.height).astype(np.float32)
        canvas.blend_layer(base_rgb, flesh, ctx.up_mask(comb_van, smooth_px=0.8), height_bias=0.05)

    # Smooth keratin beak & scaled keratin legs/feet
    if beak_van.any():
        beak_l = synth_keratin_hard((ctx.th, ctx.tw), ctx.seed + 13, direction="horizontal", ridge_freq=22, rough_base=0.26)
        canvas.blend_layer(base_rgb, beak_l, ctx.up_mask(beak_van, smooth_px=0.6), height_bias=0.06)
    if legs_van.any():
        leg_l = synth_keratin_hard((ctx.th, ctx.tw), ctx.seed + 19, direction="horizontal", ridge_freq=40, rough_base=0.38)
        canvas.blend_layer(base_rgb, leg_l, ctx.up_mask(legs_van, smooth_px=0.6))

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.07, eye_emissive=0.0)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.6,
        cavity_strength=0.16,
        edge_hl_strength=0.09,
        saturation=1.10,
        warmth=0.02,
    )


def synth_horse_markings(ctx: MobContext) -> pbr.PBRMaterial:
    """
    Crisp hair-feathered coat markings overlay (`horse_markings_white`, `whitefield`,
    `whitedots`, `blackdots`) with silky equine fur strands & natural hair-edged alpha.
    """
    h, w = ctx.th, ctx.tw
    base_rgb = bleed_rgb_into_empty(ctx.van_rgba, empty_mask=~ctx.van_active)[..., :3]
    base_hd = np.asarray(
        Image.fromarray(base_rgb, mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )

    # Fine sleek equine coat texture
    fur = synth_fur_coat((h, w), ctx.seed, style="velvet_hide", direction="vertical")
    # Hair-feather the soft overlay alpha edge so white blazes/dapples blend like real hair!
    a_f = ctx.alpha_hd.astype(np.float32) / 255.0
    hair_edge = (fur.height - 0.5) * 0.28
    # Only feather mid-alpha transition bands so solid centers stay solid & empty stays 0
    is_edge = (a_f > 0.02) & (a_f < 0.96)
    a_mod = np.where(is_edge, np.clip(a_f + hair_edge * np.sin(np.pi * a_f), 0.0, 1.0), a_f)
    ctx.alpha_hd = np.clip(np.rint(a_mod * 255.0), 0, 255).astype(np.uint8)
    ctx.active_hd = ctx.alpha_hd > 0

    # Keep black dots deep jet-black with realistic silky charcoal hair-strand sheen (never dead flat #000000!)
    # and white markings luminous ivory-white with delicate shaded fur depth
    if float(base_hd.mean()) < 15.0:
        base_hd = np.clip(base_hd + (10.0 + 22.0 * fur.height[..., None]), 0.0, 255.0).astype(np.float32)
    elif float(base_hd.min()) > 240.0:
        base_hd = np.clip(base_hd * (0.90 + 0.12 * fur.height[..., None]), 0.0, 255.0).astype(np.float32)

    canvas = MobPBRCanvas.from_base_layer(base_hd, fur, use_mers=True)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=1.6,
        cavity_strength=0.10,
        edge_hl_strength=0.06,
        saturation=1.0,
        contrast=1.03,
    )


def synth_equine(ctx: MobContext) -> pbr.PBRMaterial:
    """Horse (7 coat colors), Donkey, and Mule with sleek equine coat, flowing mane/tail, hooves & tack."""
    if ctx.is_soft_overlay:
        return synth_horse_markings(ctx)

    fam = ctx.entry["mob_family"]
    is_donkey_mule = fam in ("donkey", "mule")

    mane_tail_van = ctx.bone_mask_van("mane", "tail")
    tack_van = ctx.bone_mask_van("saddle", "bridle", "reins", "bag")
    metal_van = _van_metal_mask(ctx) | ctx.bone_mask_van("bit")
    muzzle_van = ctx.bone_mask_van("muzzle")
    hoof_van = _leg_bottom_hoof_mask(ctx, ("leg",), bottom_frac=0.18)

    rigid_van = tack_van | metal_van | hoof_van | mane_tail_van
    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.28, feather_dir="vertical", smooth_within_patch=0.72,
    )

    # Sleek glossy short muscular coat for horses; slightly plusher velvety coat for donkey/mule
    coat_style = "canine_guard" if is_donkey_mule else "velvet_hide"
    coat = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style=coat_style, direction="vertical")
    if not is_donkey_mule:
        coat.roughness = np.clip(coat.roughness - 0.10, 0.50, 0.78)
    canvas = MobPBRCanvas.from_base_layer(base_rgb, coat, use_mers=True)

    # Long flowing coarse strands on Mane & Tail
    if mane_tail_van.any():
        mane = synth_fur_coat((ctx.th, ctx.tw), ctx.seed + 11, style="equine_mane", direction="vertical")
        canvas.blend_layer(base_rgb, mane, ctx.up_mask(mane_tail_van, smooth_px=1.0), height_bias=0.06)

    # Velvety soft muzzle with slight wet nose sheen on lower tip
    if muzzle_van.any():
        muz = synth_skin_hide((ctx.th, ctx.tw), ctx.seed + 17, pore_cells=68, bristle_amp=0.12, rough_base=0.46, sub_base=0.20)
        canvas.blend_layer(base_rgb, muz, ctx.up_mask(muzzle_van, smooth_px=1.2))

    # Gleaming keratin hooves
    if hoof_van.any():
        hoof = synth_keratin_hard((ctx.th, ctx.tw), ctx.seed + 23, direction="vertical", ridge_freq=28, rough_base=0.20)
        canvas.blend_layer(base_rgb, hoof, ctx.up_mask(hoof_van, smooth_px=0.8), height_bias=0.04)

    # Stitched leather saddle, bridle, reins & saddlebags
    if tack_van.any():
        tack = synth_leather_tack((ctx.th, ctx.tw), ctx.seed + 31, is_collar=False)
        canvas.blend_layer(base_rgb, tack, ctx.up_mask(tack_van, smooth_px=0.6), height_bias=0.08)

    # Gleaming forged iron bridle bits & saddle buckles
    if metal_van.any():
        bit = synth_forged_metal((ctx.th, ctx.tw), ctx.seed + 41, weathered=False, metallic_base=0.92, rough_base=0.20)
        canvas.blend_layer(base_rgb, bit, ctx.up_mask(metal_van, smooth_px=0.4), height_bias=0.12)

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.07, eye_emissive=0.0)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.5,
        cavity_strength=0.15,
        edge_hl_strength=0.08,
        saturation=1.08,
        warmth=0.02,
    )


def synth_rabbit(ctx: MobContext) -> pbr.PBRMaterial:
    ears_van = ctx.bone_mask_van("ear")
    tail_van = ctx.bone_mask_van("tail")
    nose_van = ctx.bone_mask_van("nose")
    if not nose_van.any() and ctx.src_h == 64:
        # Rabbit v2 nose pixel at x=7, y=24
        nose_van = np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
        nose_van[24:25, 7:8] = True
        nose_van &= ctx.van_active

    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=nose_van,
        feather_strength=0.34, feather_dir="vertical", smooth_within_patch=0.70,
    )

    down = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style="lagomorph_down", direction="vertical")
    canvas = MobPBRCanvas.from_base_layer(base_rgb, down, use_mers=True)

    # Warm translucent thin-skin subsurface glow through tall rabbit ears!
    if ears_van.any():
        ear_m = ctx.up_mask(ears_van, smooth_px=1.2)
        canvas.subsurface = np.clip(canvas.subsurface + 0.24 * ear_m, 0.0, 0.62)

    # Extra-fluffy cotton ball tail
    if tail_van.any():
        cotton = synth_curly_wool((ctx.th, ctx.tw), ctx.seed + 13, curl_cells=52, rough_base=0.92, sub_base=0.52)
        canvas.blend_layer(base_rgb, cotton, ctx.up_mask(tail_van, smooth_px=1.0), height_bias=0.05)

    # Cute twitchy wet pink nose
    if nose_van.any():
        nose_l = synth_wet_snout((ctx.th, ctx.tw), ctx.seed + 19)
        nose_l.subsurface = np.full((ctx.th, ctx.tw), 0.32, dtype=np.float32)
        canvas.blend_layer(base_rgb, nose_l, ctx.up_mask(nose_van, smooth_px=0.6))

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.07, eye_emissive=0.0)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.3,
        cavity_strength=0.14,
        saturation=1.08,
        warmth=0.02,
    )


def synth_cat(ctx: MobContext) -> pbr.PBRMaterial:
    pid = ctx.entry["id"]
    is_plush = ("persian" in pid) or ("ragdoll" in pid)

    # Nose cube on snout front: x=[2..5), y=[26..28) -> center nose pixel (x=3, y=26)
    nose_van = np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    if ctx.src_h >= 28 and ctx.src_w >= 6:
        nose_van[26:27, 2:5] = True
    nose_van &= ctx.van_active & (~ctx.van_dye)

    rigid_van = nose_van | ctx.van_dye
    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.36 if is_plush else 0.30,
        feather_dir="vertical",
        smooth_within_patch=0.66,
    )

    coat_style = "feline_plush" if is_plush else "feline_sleek"
    coat = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style=coat_style, direction="vertical")
    canvas = MobPBRCanvas.from_base_layer(base_rgb, coat, use_mers=True)

    # Glossy pink/black velvety nose leather
    if nose_van.any():
        nose_l = synth_wet_snout((ctx.th, ctx.tw), ctx.seed + 11)
        canvas.blend_layer(base_rgb, nose_l, ctx.up_mask(nose_van, smooth_px=0.6))

    # Dyeable neutral-grayscale stitched leather collar on `*_tame` (`alpha == 255`)
    if ctx.is_dye_mask and ctx.dye_hd.any():
        collar = synth_leather_tack((ctx.th, ctx.tw), ctx.seed + 23, is_collar=True)
        canvas.blend_layer(base_rgb, collar, ctx.dye_hd.astype(np.float32), height_bias=0.10)

    # Vivid glossy jewel feline eyes with subtle tasteful nocturnal tapetum gleam!
    apply_sculpted_eyes(
        canvas, ctx, base_rgb,
        eye_roughness=0.06,
        eye_emissive=0.15,
        jewel_iris_boost=0.35,
    )
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.4 if is_plush else 2.1,
        cavity_strength=0.14,
        edge_hl_strength=0.08,
        saturation=1.10,
        warmth=0.01,
    )


def synth_wolf(ctx: MobContext) -> pbr.PBRMaterial:
    pid = ctx.entry["id"]
    is_angry = "_angry" in pid
    is_snowy = "snowy" in pid

    # Snout nose tip on wolf: cube uv=[0,10], size=[3,3,4] -> front face x=[4..7), y=[14..17)
    nose_van = np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    nose_van[14:16, 4:7] = True
    nose_van &= ctx.van_active & (~ctx.van_dye)
    tail_van = ctx.bone_mask_van("tail")

    rigid_van = nose_van | ctx.van_dye
    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.38, feather_dir="vertical", smooth_within_patch=0.66,
    )

    coat_style = "arctic_hollow" if is_snowy else "canine_guard"
    coat = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style=coat_style, direction="vertical")
    canvas = MobPBRCanvas.from_base_layer(base_rgb, coat, use_mers=True)

    # Extra-bushy feathered plume on wolf tail
    if tail_van.any():
        tail_fur = synth_fur_coat((ctx.th, ctx.tw), ctx.seed + 7, style="vulpine_plush", direction="vertical")
        canvas.blend_layer(base_rgb, tail_fur, ctx.up_mask(tail_van, smooth_px=1.0), height_bias=0.04)

    # Wet glossy canine nose
    if nose_van.any():
        nose_l = synth_wet_snout((ctx.th, ctx.tw), ctx.seed + 13)
        canvas.blend_layer(base_rgb, nose_l, ctx.up_mask(nose_van, smooth_px=0.8), height_bias=0.05)

    # Dyeable neutral-grayscale stitched leather collar on `*_tame` (`alpha == 255`)
    if ctx.is_dye_mask and ctx.dye_hd.any():
        collar = synth_leather_tack((ctx.th, ctx.tw), ctx.seed + 29, is_collar=True)
        canvas.blend_layer(base_rgb, collar, ctx.dye_hd.astype(np.float32), height_bias=0.10)

    # Nocturnal gleam on wolf eyes; fiercer ruby glint on angry wolves!
    apply_sculpted_eyes(
        canvas, ctx, base_rgb,
        eye_roughness=0.07,
        eye_emissive=0.28 if is_angry else 0.12,
        jewel_iris_boost=0.25 if is_angry else 0.12,
    )
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.7,
        cavity_strength=0.16,
        edge_hl_strength=0.08,
        saturation=1.08,
        warmth=-0.02 if is_snowy else 0.01,
    )


def synth_fox(ctx: MobContext) -> pbr.PBRMaterial:
    is_arctic = "arctic" in ctx.entry["id"]

    # Snout tip & dark button nose: fox snout uv=[6,18], size=[4,2,3] -> front x=[9..13), y=[21..23)
    nose_van = np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    nose_van[21:23, 10:12] = True
    nose_van &= ctx.van_active
    tail_van = ctx.bone_mask_van("tail")

    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=nose_van,
        feather_strength=0.40, feather_dir="vertical", smooth_within_patch=0.68,
    )

    coat_style = "arctic_hollow" if is_arctic else "vulpine_plush"
    coat = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style=coat_style, direction="vertical")
    canvas = MobPBRCanvas.from_base_layer(base_rgb, coat, use_mers=True)

    # Extra-fluffy bushy tail tufts!
    if tail_van.any():
        tail_l = synth_fur_coat((ctx.th, ctx.tw), ctx.seed + 11, style="shaggy_highland", direction="vertical", scale_mult=1.15)
        tail_l.subsurface = np.clip(tail_l.subsurface + (0.18 if is_arctic else 0.08), 0.0, 0.65)
        canvas.blend_layer(base_rgb, tail_l, ctx.up_mask(tail_van, smooth_px=1.2), height_bias=0.06)

    # Glossy jet-black button nose
    if nose_van.any():
        nose_l = synth_wet_snout((ctx.th, ctx.tw), ctx.seed + 19)
        canvas.blend_layer(base_rgb, nose_l, ctx.up_mask(nose_van, smooth_px=0.6))

    # Subtle bright nocturnal vulpine eye sparkle
    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.07, eye_emissive=0.13, jewel_iris_boost=0.20)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.7,
        cavity_strength=0.16,
        edge_hl_strength=0.09,
        saturation=1.14 if not is_arctic else 1.04,
        warmth=0.04 if not is_arctic else -0.02,
    )


def synth_panda(ctx: MobContext) -> pbr.PBRMaterial:
    # Nose on snout cube uv=[45,16], size=[7,5,2] -> front x=[47..54), y=[18..23)
    nose_van = np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    nose_van[18:21, 49:52] = True
    nose_van &= ctx.van_active

    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=nose_van,
        feather_strength=0.40, feather_dir="vertical", smooth_within_patch=0.68,
    )

    coat = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style="ursine_shaggy", direction="vertical")
    # Boost soft cream-fur subsurface slightly on pale fur patches
    luma_hd = (0.299 * base_rgb[..., 0] + 0.587 * base_rgb[..., 1] + 0.114 * base_rgb[..., 2]) / 255.0
    coat.subsurface = np.clip(coat.subsurface * (0.55 + 0.90 * luma_hd), 0.0, 0.45)
    canvas = MobPBRCanvas.from_base_layer(base_rgb, coat, use_mers=True)

    # Wet glossy bear nose
    if nose_van.any():
        nose_l = synth_wet_snout((ctx.th, ctx.tw), ctx.seed + 13)
        canvas.blend_layer(base_rgb, nose_l, ctx.up_mask(nose_van, smooth_px=1.0), height_bias=0.04)

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.07, eye_emissive=0.0)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.8,
        cavity_strength=0.17,
        edge_hl_strength=0.09,
        saturation=1.06,
        warmth=0.01,
    )


def synth_polar_bear(ctx: MobContext) -> pbr.PBRMaterial:
    # Snout cube uv=[0,44], size=[5,3,3] -> nose tip on front x=[3..8), y=[47..50)
    nose_van = np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    rgb = ctx.van_rgba[..., :3].astype(np.float32)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # Dark wet nose & mouth pixels on snout + head lower front
    nose_van = ctx.van_active & (luma < 85) & (ctx.bone_mask_van("head") | (np.arange(ctx.src_h)[:, None] >= 44))
    claws_van = _leg_bottom_hoof_mask(ctx, ("leg",), bottom_frac=0.14) & (luma < 140)

    rigid_van = nose_van | claws_van
    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.36, feather_dir="vertical", smooth_within_patch=0.72,
    )

    # Luminous hollow icy-white water-repellent arctic fur with strong subsurface scattering!
    arctic = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style="arctic_hollow", direction="vertical", scale_mult=1.1)
    arctic.subsurface = np.clip(arctic.subsurface * 1.18, 0.25, 0.62)
    canvas = MobPBRCanvas.from_base_layer(base_rgb, arctic, use_mers=True)

    if nose_van.any():
        nose_l = synth_wet_snout((ctx.th, ctx.tw), ctx.seed + 11)
        canvas.blend_layer(base_rgb, nose_l, ctx.up_mask(nose_van, smooth_px=1.0), height_bias=0.04)
    if claws_van.any():
        claws = synth_keratin_hard((ctx.th, ctx.tw), ctx.seed + 19, direction="vertical", ridge_freq=24, rough_base=0.26)
        canvas.blend_layer(base_rgb, claws, ctx.up_mask(claws_van, smooth_px=0.8))

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.07, eye_emissive=0.0)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.8,
        cavity_strength=0.15,
        edge_hl_strength=0.10,
        saturation=1.04,
        warmth=-0.02,
    )


def synth_goat(ctx: MobContext) -> pbr.PBRMaterial:
    horns_van = ctx.bone_mask_van("horn")
    hoof_van = _leg_bottom_hoof_mask(ctx, ("leg",), bottom_frac=0.22)
    rigid_van = horns_van | hoof_van

    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.40, feather_dir="vertical", smooth_within_patch=0.68,
    )

    # Shaggy alpine wool-fleece draping downward
    fleece = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style="shaggy_highland", direction="vertical")
    # Blend subtle curly wool richness into torso fleece
    wool = synth_curly_wool((ctx.th, ctx.tw), ctx.seed + 5, curl_cells=48, rough_base=0.86, sub_base=0.30)
    fleece.height = np.clip(0.65 * fleece.height + 0.35 * wool.height, 0.0, 1.0)
    fleece.color_mul = np.clip(0.68 * fleece.color_mul + 0.32 * wool.color_mul, 0.70, 1.25)
    canvas = MobPBRCanvas.from_base_layer(base_rgb, fleece, use_mers=True)

    # Dramatically ridged annular keratin horns!
    if horns_van.any():
        horns = synth_keratin_hard((ctx.th, ctx.tw), ctx.seed + 17, direction="horizontal", ridge_freq=46, rough_base=0.24)
        canvas.blend_layer(base_rgb, horns, ctx.up_mask(horns_van, smooth_px=0.8), height_bias=0.08)

    # Dark satin hooves
    if hoof_van.any():
        hooves = synth_keratin_hard((ctx.th, ctx.tw), ctx.seed + 23, direction="vertical", ridge_freq=28, rough_base=0.22)
        canvas.blend_layer(base_rgb, hooves, ctx.up_mask(hoof_van, smooth_px=0.8), height_bias=0.04)

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.07, eye_emissive=0.0, jewel_iris_boost=0.22)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=3.0,
        cavity_strength=0.17,
        edge_hl_strength=0.09,
        saturation=1.06,
        warmth=0.02,
    )


def synth_camel(ctx: MobContext) -> pbr.PBRMaterial:
    saddle_van = ctx.bone_mask_van("saddle", "bridle", "reins")
    metal_van = _van_metal_mask(ctx)
    hump_van = ctx.bone_mask_van("hump")
    legs_van = ctx.bone_mask_van("leg")
    hoof_van = _leg_bottom_hoof_mask(ctx, ("leg",), bottom_frac=0.12)

    rigid_van = saddle_van | metal_van | hoof_van
    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.30, feather_dir="vertical", smooth_within_patch=0.70,
    )

    # Sandy desert wool-coat across torso & neck
    desert = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style="desert_camel", direction="vertical", scale_mult=1.2)
    canvas = MobPBRCanvas.from_base_layer(base_rgb, desert, use_mers=True)

    # Curly tufted wool over the hump
    if hump_van.any():
        hump_wool = synth_curly_wool((ctx.th, ctx.tw), ctx.seed + 7, curl_cells=56, rough_base=0.88, sub_base=0.26)
        canvas.blend_layer(base_rgb, hump_wool, ctx.up_mask(hump_van, smooth_px=1.5), height_bias=0.04)

    # Finer sleek desert coat on long legs + calloused leathery foot pads
    if legs_van.any():
        leg_coat = synth_fur_coat((ctx.th, ctx.tw), ctx.seed + 11, style="velvet_hide", direction="vertical", scale_mult=1.15)
        canvas.blend_layer(base_rgb, leg_coat, ctx.up_mask(legs_van & ~hoof_van, smooth_px=1.2))
    if hoof_van.any():
        pads = synth_leather_tack((ctx.th, ctx.tw), ctx.seed + 17, is_collar=False)
        canvas.blend_layer(base_rgb, pads, ctx.up_mask(hoof_van, smooth_px=0.8))

    # Woven carpet/leather desert saddle & ornate bridle
    if saddle_van.any():
        # Combine woven saddle blanket texture & leather trim
        w_h, _, _ = noise.weave_pattern((ctx.th, ctx.tw), threads_x=72, threads_y=72, seed=ctx.seed + 23)
        saddle_l = synth_leather_tack((ctx.th, ctx.tw), ctx.seed + 29, is_collar=False)
        saddle_l.height = np.clip(0.55 * w_h + 0.45 * saddle_l.height, 0.0, 1.0)
        saddle_l.color_mul = np.clip(0.84 + 0.28 * saddle_l.height, 0.70, 1.22)
        saddle_l.roughness = np.clip(0.62 + (0.5 - w_h) * 0.16, 0.42, 0.86)
        canvas.blend_layer(base_rgb, saddle_l, ctx.up_mask(saddle_van & ~metal_van, smooth_px=0.6), height_bias=0.07)

    # Gleaming brass/iron saddle & bridle rings (`van_M > 64`)
    if metal_van.any():
        brass = synth_forged_metal((ctx.th, ctx.tw), ctx.seed + 37, weathered=False, metallic_base=0.92, rough_base=0.22)
        canvas.blend_layer(base_rgb, brass, ctx.up_mask(metal_van, smooth_px=0.5), height_bias=0.12)

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.08, eye_emissive=0.0)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.6,
        cavity_strength=0.16,
        edge_hl_strength=0.08,
        saturation=1.10,
        warmth=0.04,
    )


def synth_sniffer(ctx: MobContext) -> pbr.PBRMaterial:
    """
    Ancient mossy giant (192x192 -> 1028x1028):
      - Lush ancient mossy-green back foliage tufts (`S = 0.42`, lush botanical normals)
      - Deep crimson-terracotta ancient textured hide + shaggy red bristles
      - Golden-ochre floppy ears & broad sniffing snout/beak
    """
    rgb = ctx.van_rgba[..., :3].astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    moss_van = ctx.van_active & (g > r + 8) & (g > b + 5)
    yellow_van = ctx.van_active & ((r > 155) & (g > 105) & (b < 95) & (~moss_van))
    ears_nose_van = ctx.bone_mask_van("ear", "nose", "beak") | yellow_van

    # Allow lush organic hair/foliage feathering on moss-to-hide edges, keep beak/eyes sharp
    rigid_van = ctx.bone_mask_van("beak")
    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.34, feather_dir="vertical", smooth_within_patch=0.68,
    )

    # Base: deep crimson-terracotta ancient weathered hide + coarse shaggy bristles
    hide = synth_skin_hide((ctx.th, ctx.tw), ctx.seed, pore_cells=62, bristle_amp=0.40, rough_base=0.76, sub_base=0.18)
    canvas = MobPBRCanvas.from_base_layer(base_rgb, hide, use_mers=True)

    # Supple golden-ochre floppy ears & broad textured snout
    if ears_nose_van.any():
        ear_skin = synth_skin_hide((ctx.th, ctx.tw), ctx.seed + 11, pore_cells=76, bristle_amp=0.08, rough_base=0.44, sub_base=0.30)
        canvas.blend_layer(base_rgb, ear_skin, ctx.up_mask(ears_nose_van & ~moss_van, smooth_px=1.2), height_bias=0.02)

    # Lush ancient mossy-green back foliage tufts!
    if moss_van.any():
        moss = synth_botanical_moss((ctx.th, ctx.tw), ctx.seed + 23, allow_subsurface=True)
        canvas.blend_layer(base_rgb, moss, ctx.up_mask(moss_van, smooth_px=1.4), height_bias=0.12)

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.08, eye_emissive=0.0)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=3.0,
        cavity_strength=0.18,
        edge_hl_strength=0.09,
        saturation=1.14,
        warmth=0.02,
    )


def synth_armadillo(ctx: MobContext) -> pbr.PBRMaterial:
    """
    Articulated overlapping geometric keratin armor scutes with crisp recessed hinge
    normals & satin shell highlights over a soft downy underbelly, ears & legs.
    """
    rolled_van = ctx.bone_mask_van("rolled")
    body_van = ctx.bone_mask_van("body")
    tail_van = ctx.bone_mask_van("tail")
    legs_ears_van = ctx.bone_mask_van("leg", "ear")
    head_van = ctx.bone_mask_van("head")

    # Armor scutes cover the rolled shell, dorsal body carapace, tail bands, and top head plate
    # Soft underbelly/legs/ears/face get downy skin/fur
    rgb = ctx.van_rgba[..., :3].astype(np.float32)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # Body carapace uses reddish-terracotta armor plates; pale undersides & face/legs are soft
    armor_van = (rolled_van | tail_van | (body_van & (ctx.van_mers[..., 2] < 190)) | (body_van & (luma < 155))) & (~legs_ears_van) & (~head_van)
    # Include the armored dorsal carapace solidly (only exclude very soft belly strip if brighter)
    armor_van |= rolled_van | (body_van & (rgb[..., 0] > 110) & (luma < 175))
    armor_van &= ctx.van_active

    rigid_van = armor_van
    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.20, feather_dir="vertical", smooth_within_patch=0.64,
    )

    # Soft downy warm pink-tan underbelly, face, ears & legs
    soft = synth_skin_hide((ctx.th, ctx.tw), ctx.seed, pore_cells=64, bristle_amp=0.22, rough_base=0.78, sub_base=0.28)
    canvas = MobPBRCanvas.from_base_layer(base_rgb, soft, use_mers=True)

    # Articulated geometric keratin armor scutes!
    if armor_van.any():
        scutes = synth_armadillo_scutes((ctx.th, ctx.tw), ctx.seed + 13)
        canvas.blend_layer(base_rgb, scutes, ctx.up_mask(armor_van, smooth_px=0.8), height_bias=0.10)

    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.07, eye_emissive=0.0)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=3.3,
        cavity_strength=0.20,
        edge_hl_strength=0.11,
        saturation=1.10,
        warmth=0.03,
    )


def synth_bee(ctx: MobContext) -> pbr.PBRMaterial:
    pid = ctx.entry["id"]
    is_angry = "angry" in pid
    has_nectar = "nectar" in pid

    wings_van = ctx.bone_mask_van("wing") | (ctx.van_active & (ctx.van_mers[..., 3] > 170))
    chitin_van = ctx.bone_mask_van("leg", "stinger")
    rgb = ctx.van_rgba[..., :3].astype(np.float32)
    pollen_van = (
        ctx.van_active & (~wings_van) & (rgb[..., 0] > 215) & (rgb[..., 1] > 205) & (rgb[..., 2] > 155)
        if has_nectar
        else np.zeros((ctx.src_h, ctx.src_w), dtype=bool)
    )

    rigid_van = wings_van | chitin_van | pollen_van
    base_rgb, _ = reconstruct_hd_base_color(
        ctx, rigid_van_mask=rigid_van,
        feather_strength=0.22, feather_dir="horizontal", smooth_within_patch=0.64,
    )

    # Fuzzy velvety golden & soot-black bumblebee pile fur
    fuzz = synth_fur_coat((ctx.th, ctx.tw), ctx.seed, style="bumblebee_pile", direction="vertical")
    canvas = MobPBRCanvas.from_base_layer(base_rgb, fuzz, use_mers=True)

    # Translucent iridescent veined gossamer wings!
    if wings_van.any():
        wings = synth_gossamer_wings((ctx.th, ctx.tw), ctx.seed + 11)
        canvas.blend_layer(base_rgb, wings, ctx.up_mask(wings_van, smooth_px=0.6))

    # Glossy dark chitin legs & stinger
    if chitin_van.any():
        chitin = synth_keratin_hard((ctx.th, ctx.tw), ctx.seed + 17, direction="vertical", ridge_freq=24, rough_base=0.20)
        canvas.blend_layer(base_rgb, chitin, ctx.up_mask(chitin_van, smooth_px=0.5))

    # Golden powdery nectar pollen clusters dusted on belly!
    if pollen_van.any():
        pollen_noise = noise.voronoi((ctx.th, ctx.tw), cells=(76, 76), jitter=0.9, seed=ctx.seed + 29, need_f1=True, need_f2=False, need_edge=False, need_cell_id=False)
        p_h = np.clip(1.0 - pollen_noise.f1 * 1.15, 0.0, 1.0).astype(np.float32)
        pollen_l = SurfaceLayer(
            color_mul=(0.94 + 0.16 * p_h).astype(np.float32),
            height=p_h,
            roughness=np.full((ctx.th, ctx.tw), 0.94, dtype=np.float32),
            subsurface=np.full((ctx.th, ctx.tw), 0.28, dtype=np.float32),
        )
        canvas.blend_layer(base_rgb, pollen_l, ctx.up_mask(pollen_van, smooth_px=1.0), height_bias=0.06)

    # Big glossy compound eyes (fiery angry crimson glow on bee_angry / bee_angry_nectar!)
    apply_sculpted_eyes(
        canvas, ctx, base_rgb,
        eye_roughness=0.07,
        eye_emissive=0.30 if is_angry else 0.0,
        jewel_iris_boost=0.30 if is_angry else 0.12,
    )
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.5,
        cavity_strength=0.15,
        edge_hl_strength=0.08,
        saturation=1.14,
        warmth=0.03,
    )


def synth_iron_golem(ctx: MobContext) -> pbr.PBRMaterial:
    """
    Ancient forged wrought-iron guardian (`pbr_mode: "mer"`, 3-ch RGB MER, NO subsurface!):
      - Hammered antique forged iron plates (`metallic = 0.78-0.94`, `roughness = 0.22-0.44`)
      - Creeping emerald vines & moss sculpted raised above the metal (`metallic = 0.0`, matte!)
      - Soulful ember-lit eyes (`emissive = 0.26`, glossy!)
    """
    rgb = ctx.van_rgba[..., :3].astype(np.float32)
    vine_van = ctx.van_active & (rgb[..., 1] > rgb[..., 0] + 8) & (rgb[..., 1] > rgb[..., 2] + 8)
    metal_van = ctx.van_active & (~vine_van)

    base_rgb, edge_hd = reconstruct_hd_base_color(
        ctx, rigid_van_mask=metal_van,
        feather_strength=0.14, feather_dir="vertical", smooth_within_patch=0.60,
    )

    # Forged weathered antique iron body (`use_mers=False` -> 3-channel RGB MER per inventory!)
    iron = synth_forged_metal((ctx.th, ctx.tw), ctx.seed, weathered=True, metallic_base=0.88, rough_base=0.30)
    # Subtle riveted plate seam grooves along vanilla iron panel boundaries
    iron.height = np.clip(iron.height - 0.16 * edge_hd, 0.0, 1.0)
    canvas = MobPBRCanvas.from_base_layer(base_rgb, iron, use_mers=False)

    # Creeping emerald vines raised over the iron plates (strictly non-metallic!)
    if vine_van.any():
        vines = synth_botanical_moss((ctx.th, ctx.tw), ctx.seed + 19, allow_subsurface=False)
        vines.metallic = np.zeros((ctx.th, ctx.tw), dtype=np.float32)
        canvas.blend_layer(base_rgb, vines, ctx.up_mask(vine_van, smooth_px=1.0), height_bias=0.16)

    # Subtle glowing ember eyes matching vanilla iron_golem_mers.tga!
    apply_sculpted_eyes(canvas, ctx, base_rgb, eye_roughness=0.08, eye_emissive=0.26, jewel_iris_boost=0.30)
    return finalize_mob_material(
        canvas, ctx,
        normal_strength=2.9,
        cavity_strength=0.18,
        edge_hl_strength=0.11,
        saturation=1.08,
        contrast=1.04,
        warmth=0.01,
    )


FAMILY_DISPATCH = {
    "cow": synth_cow,
    "sheep": synth_sheep,
    "pig": synth_pig,
    "chicken": synth_chicken,
    "horse": synth_equine,
    "donkey": synth_equine,
    "mule": synth_equine,
    "rabbit": synth_rabbit,
    "cat": synth_cat,
    "wolf": synth_wolf,
    "fox": synth_fox,
    "panda": synth_panda,
    "polar_bear": synth_polar_bear,
    "goat": synth_goat,
    "camel": synth_camel,
    "sniffer": synth_sniffer,
    "armadillo": synth_armadillo,
    "bee": synth_bee,
    "iron_golem": synth_iron_golem,
}


def synthesize_passive_mob(entry: Dict, vanilla_root: Path = VANILLA_ROOT_DEFAULT) -> Tuple[pbr.PBRMaterial, MobContext]:
    """Synthesize Ultra-master PBRMaterial for one `mobs_passive` inventory entry."""
    ctx = build_mob_context(entry, vanilla_root)
    fn = FAMILY_DISPATCH.get(entry["mob_family"])
    if fn is None:
        raise ValueError(f"Unsupported passive mob family: {entry['mob_family']!r}")
    mat = fn(ctx)
    return mat, ctx


# ---------- Channel-Independent Safe Multi-Profile Exporter (Zero Pillow RGBA Bug!) ----------

def _resize_albedo_safe(
    rgba_u8: np.ndarray,
    van_alpha: np.ndarray,
    new_h: int,
    new_w: int,
    is_dye_mask: bool,
    is_soft_overlay: bool,
    unsharp: Optional[Tuple[float, int, int]] = None,
) -> np.ndarray:
    """
    Channel-independent RGBA resize that NEVER triggers Pillow's RGBA alpha premultiplication bug!
    - Resizes RGB strictly as 3-channel `mode="RGB"` with Lanczos (+ optional unsharp).
    - Resizes Alpha strictly as 1-channel `mode="L"`:
        * `NEAREST` directly from vanilla alpha for `dye_alpha_mask` & `standard_cutout`
          so discrete `alpha=1/3/4/255` and cutout edges stay 100% exact!
        * `LANCZOS` from HD feathered alpha for soft semi-transparent `horse_markings_*` overlays!
    - Re-bleeds RGB into strictly empty (`alpha == 0`) margins so Android mipmaps have zero halos.
    """
    if is_soft_overlay:
        a_out = np.asarray(
            Image.fromarray(rgba_u8[..., 3], mode="L").resize((new_w, new_h), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    else:
        # Directly resample exact vanilla alpha via NEAREST to preserve 0/1/3/4/255 with zero drift!
        a_out = np.asarray(
            Image.fromarray(van_alpha, mode="L").resize((new_w, new_h), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )

    if is_dye_mask and np.any(rgba_u8[..., 3] == 255):
        # Resize body fur & dyeable wool/collar independently so adjacent colorful fur
        # NEVER bleeds chroma into dyeable alpha==255 pixels during Lanczos downscaling!
        src_a = rgba_u8[..., 3]
        src_dye = src_a == 255
        src_body = (src_a > 0) & (~src_dye)

        body_src_rgb = bleed_rgb_by_mask(rgba_u8[..., :3], src_body) if src_body.any() else rgba_u8[..., :3]
        body_img = Image.fromarray(body_src_rgb, mode="RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
        if unsharp is not None:
            r_rad, pct, thresh = unsharp
            body_img = body_img.filter(ImageFilter.UnsharpMask(radius=r_rad, percent=pct, threshold=thresh))
        rgb_out = np.asarray(body_img, dtype=np.uint8).copy()

        dye_src_rgb = bleed_rgb_by_mask(rgba_u8[..., :3], src_dye)
        dye_gray_src = np.clip(
            np.rint(0.299 * dye_src_rgb[..., 0] + 0.587 * dye_src_rgb[..., 1] + 0.114 * dye_src_rgb[..., 2]),
            0, 255,
        ).astype(np.uint8)
        dye_img = Image.fromarray(dye_gray_src, mode="L").resize((new_w, new_h), Image.Resampling.LANCZOS)
        if unsharp is not None:
            r_rad, pct, thresh = unsharp
            dye_img = dye_img.filter(ImageFilter.UnsharpMask(radius=r_rad, percent=pct, threshold=thresh))
        dye_out = np.asarray(dye_img, dtype=np.uint8)
        dst_dye = a_out == 255
        for ch in range(3):
            rgb_out[..., ch] = np.where(dst_dye, dye_out, rgb_out[..., ch])
    else:
        rgb_img = Image.fromarray(rgba_u8[..., :3], mode="RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
        if unsharp is not None:
            r_rad, pct, thresh = unsharp
            rgb_img = rgb_img.filter(ImageFilter.UnsharpMask(radius=r_rad, percent=pct, threshold=thresh))
        rgb_out = np.asarray(rgb_img, dtype=np.uint8)

    out = np.empty((new_h, new_w, 4), dtype=np.uint8)
    out[..., :3] = rgb_out
    out[..., 3] = a_out
    return bleed_rgb_into_empty(out, empty_mask=(a_out == 0))


def _resize_mer_safe(
    mer_u8: np.ndarray,
    active_sub: np.ndarray,
    new_h: int,
    new_w: int,
) -> np.ndarray:
    """
    Resize MER (RGB) or MERS (RGBA) strictly channel-by-channel as `mode="L"` so
    `Subsurface == 0` NEVER wipes out `Metalness/Emissive/Roughness` via Pillow RGBA premultiply!
    Re-enforces Bedrock 1.21.30 per-pixel Metalness vs. Subsurface mutual exclusion after resize.
    """
    ch = mer_u8.shape[2]
    resized = [
        np.asarray(
            Image.fromarray(mer_u8[..., i], mode="L").resize((new_w, new_h), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        for i in range(ch)
    ]
    out = np.stack(resized, axis=-1)

    # Zero M, E (and S) outside active UV islands
    out[..., 0] = np.where(active_sub, out[..., 0], np.uint8(0))
    out[..., 1] = np.where(active_sub, out[..., 1], np.uint8(0))
    if ch == 4:
        out[..., 3] = np.where(active_sub, out[..., 3], np.uint8(0))
        # Enforce Bedrock 1.21.30 Metalness vs. Subsurface mutex (higher wins; tie -> subsurface)
        m = out[..., 0]
        s = out[..., 3]
        metal_wins = m > s
        sub_wins = (s >= m) & (s > 0)
        out[..., 3] = np.where(metal_wins, np.uint8(0), s)
        out[..., 0] = np.where(sub_wins, np.uint8(0), m)
    return out


def _resize_normal_safe(normal_u8: np.ndarray, active_sub: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Lanczos-downscale DirectX normal map, unit-renormalize, and flatten outside active UVs."""
    n_img = Image.fromarray(normal_u8[..., :3], mode="RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
    n_renorm = pbr.renormalize_normal(np.asarray(n_img, dtype=np.uint8))
    n_renorm[~active_sub] = NEUTRAL_NORMAL
    return n_renorm


def _save_png(arr: np.ndarray, path: Path, compress_level: int = 6) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "RGBA" if (arr.ndim == 3 and arr.shape[2] == 4) else "RGB"
    Image.fromarray(arr, mode=mode).save(path, format="PNG", compress_level=compress_level)


def _write_ts_json(path: Path, base_name: str, is_mers: bool, mer_stem: str, normal_stem: Optional[str]) -> None:
    mer_key = "metalness_emissive_roughness_subsurface" if is_mers else "metalness_emissive_roughness"
    ts: Dict[str, object] = {
        "color": base_name,
        mer_key: mer_stem,
    }
    if normal_stem is not None:
        ts["normal"] = normal_stem
    payload = {
        "format_version": "1.21.30",
        "minecraft:texture_set": ts,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def export_mob_texture_set(
    mat: pbr.PBRMaterial,
    ctx: MobContext,
    pack_root: Path = PACK_ROOT_DEFAULT,
    compress_level: int = 6,
    io_pool: Optional[ThreadPoolExecutor] = None,
) -> Dict[str, Path]:
    """
    Export one passive mob texture set across all 3 Bedrock profiles:
      1. Root Ultra (`pack/<pack_path>.*`) at exact `target_sizes["ultra"]`
      2. Vibrant (`pack/subpacks/vibrant/<pack_path>.*`) at exact `target_sizes["vibrant"]`
      3. Performance (`pack/subpacks/performance/<pack_path>.*`) at exact `target_sizes["performance"]` (NO normal!)
    """
    entry = ctx.entry
    rel_path = Path(entry["pack_path"])
    base_name = rel_path.name
    rel_dir = rel_path.parent
    is_mers = entry["pbr_mode"] == "mers"
    mer_stem = f"{base_name}_mers" if is_mers else f"{base_name}_mer"
    normal_stem = f"{base_name}_normal"

    albedo_u8 = mat.albedo
    mer_u8 = mat.pack_mer(enforce_mers_mutex=True)
    normal_u8 = mat.resolve_normal(convention="directx")
    assert normal_u8 is not None

    # Validate MER/MERS channel count matches inventory pbr_mode
    expected_ch = 4 if is_mers else 3
    if mer_u8.shape[2] != expected_ch:
        raise ValueError(f"{entry['pack_path']}: expected {expected_ch}-ch MER/S, got {mer_u8.shape}")

    van_alpha = ctx.van_rgba[..., 3]
    png_jobs: List[Tuple[np.ndarray, Path]] = []
    json_jobs: List[Tuple[Path, str, bool, str, Optional[str]]] = []

    # 1. Root Ultra Master
    ultra_dir = pack_root / rel_dir
    png_jobs.append((albedo_u8, ultra_dir / f"{base_name}.png"))
    png_jobs.append((mer_u8, ultra_dir / f"{mer_stem}.png"))
    png_jobs.append((normal_u8, ultra_dir / f"{normal_stem}.png"))
    json_jobs.append((ultra_dir / f"{base_name}.texture_set.json", base_name, is_mers, mer_stem, normal_stem))

    # 2. Vibrant Subpack (256 max-dim, full PBR + re-normalized DirectX normal)
    vw, vh = int(entry["target_sizes"]["vibrant"][0]), int(entry["target_sizes"]["vibrant"][1])
    vib_dir = pack_root / "subpacks" / "vibrant" / rel_dir
    vib_alb = _resize_albedo_safe(
        albedo_u8, van_alpha, vh, vw, ctx.is_dye_mask, ctx.is_soft_overlay,
        unsharp=(1.0, 65, 3),
    )
    vib_act = vib_alb[..., 3] > 0
    vib_mer = _resize_mer_safe(mer_u8, vib_act, vh, vw)
    vib_nrm = _resize_normal_safe(normal_u8, vib_act, vh, vw)
    png_jobs.append((vib_alb, vib_dir / f"{base_name}.png"))
    png_jobs.append((vib_mer, vib_dir / f"{mer_stem}.png"))
    png_jobs.append((vib_nrm, vib_dir / f"{normal_stem}.png"))
    json_jobs.append((vib_dir / f"{base_name}.texture_set.json", base_name, is_mers, mer_stem, normal_stem))

    # 3. Performance Subpack (128 max-dim, Albedo + MER/MERS, OMITS "normal"!)
    pw, ph = int(entry["target_sizes"]["performance"][0]), int(entry["target_sizes"]["performance"][1])
    perf_dir = pack_root / "subpacks" / "performance" / rel_dir
    perf_alb = _resize_albedo_safe(
        albedo_u8, van_alpha, ph, pw, ctx.is_dye_mask, ctx.is_soft_overlay,
        unsharp=(0.8, 45, 3),
    )
    perf_act = perf_alb[..., 3] > 0
    perf_mer = _resize_mer_safe(mer_u8, perf_act, ph, pw)
    png_jobs.append((perf_alb, perf_dir / f"{base_name}.png"))
    png_jobs.append((perf_mer, perf_dir / f"{mer_stem}.png"))
    json_jobs.append((perf_dir / f"{base_name}.texture_set.json", base_name, is_mers, mer_stem, None))

    # Execute parallel PNG writes + JSON writes
    if io_pool is not None:
        futs = [io_pool.submit(_save_png, arr, p, compress_level) for arr, p in png_jobs]
        for jp, bn, im, ms, ns in json_jobs:
            _write_ts_json(jp, bn, im, ms, ns)
        for f in futs:
            f.result()
    else:
        for arr, p in png_jobs:
            _save_png(arr, p, compress_level)
        for jp, bn, im, ms, ns in json_jobs:
            _write_ts_json(jp, bn, im, ms, ns)

    return {
        "ultra_color": ultra_dir / f"{base_name}.png",
        "vibrant_color": vib_dir / f"{base_name}.png",
        "performance_color": perf_dir / f"{base_name}.png",
    }


# ---------- Automated Full-Pack Verification ----------

def verify_all_passive_mobs(
    entries: Sequence[Dict],
    pack_root: Path = PACK_ROOT_DEFAULT,
    vanilla_root: Path = VANILLA_ROOT_DEFAULT,
) -> Tuple[int, List[str]]:
    """
    Strictly audit all generated passive mob texture sets across Ultra, Vibrant, and Performance:
      - Exact file existence (no missing PNGs/JSONs, no stray normal in performance)
      - Exact pixel dimensions matching `target_sizes`
      - Valid `.texture_set.json` 1.21.30 schema (mutex keys, no `"normal"` in performance)
      - Exact `dye_alpha_mask` discrete alpha fidelity (0 / 1|3|4 / 255) & neutral grayscale wool/collars
      - Per-pixel MERS Metalness vs. Subsurface mutual exclusion across ALL 3 profiles
      - Non-zero roughness inside active UVs (proves Pillow RGBA premultiply bug did NOT occur!)
      - Valid DirectX unit-length normal maps with neutral (128,128,255) outside UV islands
    """
    errors: List[str] = []
    passed = 0

    for entry in entries:
        rel = Path(entry["pack_path"])
        base = rel.name
        is_mers = entry["pbr_mode"] == "mers"
        mer_key = "metalness_emissive_roughness_subsurface" if is_mers else "metalness_emissive_roughness"
        mer_stem = f"{base}_mers" if is_mers else f"{base}_mer"
        nrm_stem = f"{base}_normal"
        is_dye = entry["alpha_semantics"] == "dye_alpha_mask"
        van_img = np.asarray(Image.open(vanilla_root / entry["vanilla_file"]).convert("RGBA"), dtype=np.uint8)
        van_a_uniq = set(np.unique(van_img[..., 3]).tolist())

        ok_item = True
        for prof, sub_root, expect_normal in [
            ("ultra", pack_root, True),
            ("vibrant", pack_root / "subpacks" / "vibrant", True),
            ("performance", pack_root / "subpacks" / "performance", False),
        ]:
            tw, th = int(entry["target_sizes"][prof][0]), int(entry["target_sizes"][prof][1])
            d = sub_root / rel.parent
            c_path = d / f"{base}.png"
            m_path = d / f"{mer_stem}.png"
            n_path = d / f"{nrm_stem}.png"
            j_path = d / f"{base}.texture_set.json"

            for fp in (c_path, m_path, j_path):
                if not fp.exists():
                    errors.append(f"[{prof}] Missing {fp}")
                    ok_item = False
            if expect_normal and not n_path.exists():
                errors.append(f"[{prof}] Missing normal {n_path}")
                ok_item = False
            if (not expect_normal) and n_path.exists():
                errors.append(f"[{prof}] Unexpected normal in performance: {n_path}")
                ok_item = False
            if not ok_item:
                continue

            # Validate JSON
            try:
                js = json.loads(j_path.read_text(encoding="utf-8"))
                ts = js["minecraft:texture_set"]
                if js.get("format_version") != "1.21.30":
                    errors.append(f"[{prof}] {j_path}: bad format_version")
                    ok_item = False
                if ts.get("color") != base or ts.get(mer_key) != mer_stem:
                    errors.append(f"[{prof}] {j_path}: bad color/mer keys")
                    ok_item = False
                if expect_normal and ts.get("normal") != nrm_stem:
                    errors.append(f"[{prof}] {j_path}: missing normal key")
                    ok_item = False
                if (not expect_normal) and ("normal" in ts):
                    errors.append(f"[{prof}] {j_path}: normal key present in performance!")
                    ok_item = False
                if "heightmap" in ts:
                    errors.append(f"[{prof}] {j_path}: forbidden heightmap key")
                    ok_item = False
            except Exception as exc:
                errors.append(f"[{prof}] {j_path}: JSON error {exc}")
                ok_item = False

            # Validate Albedo
            c_arr = np.asarray(Image.open(c_path), dtype=np.uint8)
            if c_arr.shape != (th, tw, 4):
                errors.append(f"[{prof}] {c_path}: shape {c_arr.shape} != {(th, tw, 4)}")
                ok_item = False
                continue

            a = c_arr[..., 3]
            active = a > 0
            if not active.any():
                errors.append(f"[{prof}] {c_path}: completely transparent!")
                ok_item = False
            if is_dye:
                got_uniq = set(np.unique(a).tolist())
                if not got_uniq.issubset(van_a_uniq):
                    errors.append(f"[{prof}] {c_path}: dye alpha drift {got_uniq} not subset of {van_a_uniq}")
                    ok_item = False
                dye_px = a == 255
                if dye_px.any():
                    drgb = c_arr[dye_px, :3].astype(np.int32)
                    max_chroma = int(np.max(drgb.max(axis=-1) - drgb.min(axis=-1)))
                    if max_chroma > 3:
                        errors.append(f"[{prof}] {c_path}: dyeable wool/collar not neutral grayscale (max_chroma={max_chroma})")
                        ok_item = False
                body_px = (a > 0) & (a < 255)
                if body_px.any():
                    # Guard against Pillow RGBA premultiply turning low-alpha body into black/red!
                    mean_luma = float(c_arr[body_px, :3].mean())
                    if mean_luma < 8.0:
                        errors.append(f"[{prof}] {c_path}: low-alpha body looks corrupted/black (mean={mean_luma:.1f})")
                        ok_item = False

            # Validate MER / MERS
            m_arr = np.asarray(Image.open(m_path), dtype=np.uint8)
            exp_m_shape = (th, tw, 4 if is_mers else 3)
            if m_arr.shape != exp_m_shape:
                errors.append(f"[{prof}] {m_path}: shape {m_arr.shape} != {exp_m_shape}")
                ok_item = False
            else:
                # Verify roughness was NOT wiped to 0 on S==0 pixels!
                act_r = m_arr[active, 2]
                if float(act_r.mean()) < 25.0:
                    errors.append(f"[{prof}] {m_path}: active roughness collapsed (mean={act_r.mean():.1f})")
                    ok_item = False
                if is_mers:
                    both = (m_arr[..., 0] > 0) & (m_arr[..., 3] > 0)
                    if both.any():
                        errors.append(f"[{prof}] {m_path}: MERS M/S mutex violated on {int(both.sum())} px!")
                        ok_item = False

            # Validate Normal
            if expect_normal:
                n_arr = np.asarray(Image.open(n_path), dtype=np.uint8)
                if n_arr.shape != (th, tw, 3):
                    errors.append(f"[{prof}] {n_path}: shape {n_arr.shape} != {(th, tw, 3)}")
                    ok_item = False
                else:
                    if int(n_arr[..., 2].min()) < 128:
                        errors.append(f"[{prof}] {n_path}: invalid normal Z < 128")
                        ok_item = False
                    outside = ~active
                    if outside.any():
                        bad_out = np.any(n_arr[outside] != NEUTRAL_NORMAL, axis=-1)
                        if bad_out.any():
                            errors.append(f"[{prof}] {n_path}: non-neutral normal outside UV on {int(bad_out.sum())} px")
                            ok_item = False

        if ok_item:
            passed += 1

    return passed, errors


# ---------- Main Runner ----------

def generate_all(
    pack_root: Path = PACK_ROOT_DEFAULT,
    inventory_path: Path = INVENTORY_PATH_DEFAULT,
    vanilla_root: Path = VANILLA_ROOT_DEFAULT,
    only_filter: Optional[str] = None,
    compress_level: int = 6,
    verify: bool = True,
) -> Tuple[int, List[str]]:
    inv = json.loads(inventory_path.read_text(encoding="utf-8"))
    entries: List[Dict] = inv["workers"]["mobs_passive"]
    if only_filter:
        tokens = [t.strip().lower() for t in only_filter.split(",") if t.strip()]
        entries = [e for e in entries if any(t in e["pack_path"].lower() or t == e["mob_family"].lower() for t in tokens)]

    t0 = time.perf_counter()
    print(f"[mobs_passive] Synthesizing {len(entries)} passive mob texture sets -> {pack_root}")

    with ThreadPoolExecutor(max_workers=2) as io_pool:
        for idx, entry in enumerate(entries, start=1):
            ti = time.perf_counter()
            mat, ctx = synthesize_passive_mob(entry, vanilla_root=vanilla_root)
            export_mob_texture_set(mat, ctx, pack_root=pack_root, compress_level=compress_level, io_pool=io_pool)
            dt = time.perf_counter() - ti
            if idx == 1 or idx % 10 == 0 or idx == len(entries) or len(entries) <= 20:
                print(
                    f"  [{idx:3d}/{len(entries)}] {entry['pack_path']:48s} "
                    f"({ctx.tw}x{ctx.th}, {entry['pbr_mode']}, {entry['alpha_semantics']}) in {dt:.2f}s",
                    flush=True,
                )

    total_dt = time.perf_counter() - t0
    print(f"[mobs_passive] Generation complete: {len(entries)} texture sets in {total_dt:.1f}s ({total_dt/max(1,len(entries)):.2f}s/mob)")

    if verify:
        tv = time.perf_counter()
        passed, errors = verify_all_passive_mobs(entries, pack_root=pack_root, vanilla_root=vanilla_root)
        print(f"[mobs_passive] Verification: {passed}/{len(entries)} passed, {len(errors)} errors in {time.perf_counter()-tv:.1f}s")
        for err in errors[:25]:
            print(f"  ERROR: {err}")
        return passed, errors

    return len(entries), []


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Vibrant Ultra PBR passive mob textures (109 sets).")
    parser.add_argument("--pack-root", type=Path, default=PACK_ROOT_DEFAULT)
    parser.add_argument("--inventory", type=Path, default=INVENTORY_PATH_DEFAULT)
    parser.add_argument("--vanilla-root", type=Path, default=VANILLA_ROOT_DEFAULT)
    parser.add_argument("--only", type=str, default=None, help="Comma-separated substring/family filter for testing.")
    parser.add_argument("--compress-level", type=int, default=6)
    parser.add_argument("--verify-only", action="store_true", help="Only run full verification without regenerating.")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        inv = json.loads(args.inventory.read_text(encoding="utf-8"))
        entries = inv["workers"]["mobs_passive"]
        if args.only:
            tokens = [t.strip().lower() for t in args.only.split(",") if t.strip()]
            entries = [e for e in entries if any(t in e["pack_path"].lower() or t == e["mob_family"].lower() for t in tokens)]
        passed, errors = verify_all_passive_mobs(entries, pack_root=args.pack_root, vanilla_root=args.vanilla_root)
        print(f"[mobs_passive] Verify-only: {passed}/{len(entries)} passed, {len(errors)} errors")
        for err in errors[:30]:
            print(f"  ERROR: {err}")
        return 0 if not errors else 1

    _, errors = generate_all(
        pack_root=args.pack_root,
        inventory_path=args.inventory,
        vanilla_root=args.vanilla_root,
        only_filter=args.only,
        compress_level=args.compress_level,
        verify=(not args.no_verify),
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
