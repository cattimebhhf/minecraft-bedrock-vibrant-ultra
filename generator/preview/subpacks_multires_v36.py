"""
subpacks_multires_v36.py — Fast Parallel 5-Tier Multi-Resolution Subpack Generator (v3.6):

Builds ALL 5 selectable resolution tiers inside a single Vibrant Ultra .mcpack:
  - smooth_64x      (64x  — Ultra-Light Mobile,  memory_tier=2)
  - hd_128x         (128x — Balanced Mobile,     memory_tier=4)
  - ultra_256x      (256x — High Mobile,         memory_tier=6)
  - pro_512x        (512x — Flagship Smooth,     memory_tier=8)
  - realism_1024_3d (1024x — Flagship Max,       memory_tier=12, inherits 100% root directly!)

Uses smart differential overrides (only writes PNGs & texture_set groups that exceed the tier's
target resolution!) while strictly preserving:
  - Matched resolutions across color / normal / MERS inside every .texture_set.json
  - Per-frame flipbook downscaling (zero frame-boundary bleed!)
  - DirectX -Y Normal map renormalization
  - Exact Bedrock dyeable leather alpha masks ({0, 1, 255} / {0, 3, 255})
  - Strict R == G == B neutral grayscale on biome-tinted foliage & grass!
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from PIL import Image

from generator.core.pbr import _resize_array, renormalize_normal

_GRAYSCALE_STEMS = {
    "grass_top", "grass_carried", "tallgrass", "tallgrass_carried",
    "double_plant_grass_top", "double_plant_grass_bottom", "double_plant_grass_carried",
    "fern", "fern_carried", "double_plant_fern_top", "double_plant_fern_bottom", "double_plant_fern_carried",
    "waterlily", "leaf_litter", "bush", "wildflowers_stem",
    "leaves_oak", "leaves_oak_opaque", "leaves_oak_carried",
    "leaves_big_oak", "leaves_big_oak_opaque", "leaves_big_oak_carried",
    "leaves_birch", "leaves_birch_opaque", "leaves_birch_carried",
    "leaves_spruce", "leaves_spruce_opaque", "leaves_spruce_carried",
    "leaves_jungle", "leaves_jungle_opaque", "leaves_jungle_carried",
    "leaves_acacia", "leaves_acacia_opaque", "leaves_acacia_carried",
    "mangrove_leaves", "mangrove_leaves_opaque", "mangrove_leaves_carried",
}


def _target_dims_for_tier(
    rel_posix: str,
    w: int,
    h: int,
    max_tex: int,
    max_fb_frame: int,
    max_env: int,
) -> Tuple[int, int, bool, int]:
    """
    Compute (new_w, new_h, is_flipbook, n_frames) for a texture given a subpack tier cap.
    Preserves exact POT aspect ratios (e.g. 1024x512 armor -> 512x256 / 256x128 / 128x64 / 64x32)
    and exact flipbook frame counts!
    """
    if (
        "colormap/" in rel_posix
        or rel_posix.startswith("textures/particle/")
        or rel_posix.endswith("clouds.png")
        or rel_posix.endswith("weather.png")
        or rel_posix.endswith("end_portal_colors.png")
    ):
        return w, h, False, 1

    # Environment textures (cubemap, sun, moon, end_sky, end_flash, water_caustics)
    if rel_posix.startswith("textures/environment/"):
        if rel_posix.endswith("water_caustics.png"):
            n_f = h // w
            nw = min(w, max_fb_frame)
            return nw, nw * n_f, True, n_f
        if max(w, h) <= max_env:
            return w, h, False, 1
        scale = max_env / float(max(w, h))
        return max(16, int(round(w * scale))), max(16, int(round(h * scale))), False, 1

    # Vertical block flipbook strips (water, lava, fire, swaying grass, seagrass, kelp, corals, portal)
    is_fb = (h > w) and (h % w == 0) and (h // w >= 2) and ("textures/entity/" not in rel_posix) and ("textures/models/" not in rel_posix)
    if is_fb:
        n_f = h // w
        nw = min(w, max_fb_frame)
        return nw, nw * n_f, True, n_f

    # Regular square or rectangular (2:1 armor / 2:1 mob) textures
    cap = max_tex
    if max(w, h) <= cap:
        return w, h, False, 1
    scale = cap / float(max(w, h))
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    return nw, nh, False, 1


def _downscale_one_png(
    src: Path,
    dst: Path,
    rel_posix: str,
    new_w: int,
    new_h: int,
    is_fb: bool,
    n_frames: int,
    is_normal: bool,
    is_mer: bool,
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src)
    w, h = im.size
    if new_w == w and new_h == h:
        shutil.copy2(src, dst)
        return

    stem = src.stem.lower()
    arr = np.asarray(im)

    # Preserve exact Bedrock dyeable leather alpha masks ({0, 1, 255} / {0, 3, 255})!
    if (not is_normal) and (not is_mer) and ("leather" in stem) and arr.ndim == 3 and arr.shape[2] == 4:
        rgb_s = _resize_array(arr[..., :3], new_h, new_w, is_normal=False, is_mer=False)
        a_s = np.asarray(Image.fromarray(arr[..., 3], mode="L").resize((new_w, new_h), Image.Resampling.NEAREST))
        out = np.concatenate([rgb_s, a_s[..., None]], axis=-1)
    elif is_normal:
        out = renormalize_normal(
            _resize_array(arr, new_h, new_w, is_flipbook=is_fb, n_frames=n_frames, is_normal=True, is_mer=False)
        )
    elif is_mer:
        out = _resize_array(arr, new_h, new_w, is_flipbook=is_fb, n_frames=n_frames, is_normal=False, is_mer=True)
    else:
        out = _resize_array(arr, new_h, new_w, is_flipbook=is_fb, n_frames=n_frames, is_normal=False, is_mer=False)
        if stem in _GRAYSCALE_STEMS and out.ndim == 3 and out.shape[2] >= 3:
            out = out.copy()
            g = out[..., 0]
            out[..., 1] = g
            out[..., 2] = g

    mode = "L" if out.ndim == 2 else ("RGBA" if out.shape[2] == 4 else "RGB")
    Image.fromarray(out, mode=mode).save(dst, format="PNG", compress_level=6)


def _mirror_vv_configs_to_subpack(stage_root: Path, sub_dir: Path) -> None:
    """
    Mirror Vibrant Visuals JSON configs (fogs, biomes, biomes_client.json, atmospherics,
    lighting, water, color_grading, cubemaps, shadows, particles) into each subpack (~35 KB compressed)
    so 64x, 128x, 256x, 512x, and 1024x all guarantee 100% identical God Rays, Biome Fog, RTX Water & Rain Puddles!
    """
    for folder in ("shadows", "fogs", "biomes", "atmospherics", "lighting", "water", "color_grading", "cubemaps", "particles"):
        src_d = stage_root / folder
        if src_d.exists():
            dst_d = sub_dir / folder
            if dst_d.exists():
                shutil.rmtree(dst_d)
            shutil.copytree(src_d, dst_d)
    bc = stage_root / "biomes_client.json"
    if bc.exists():
        shutil.copy2(bc, sub_dir / "biomes_client.json")


def build_multires_subpacks_v36(stage_root: Path) -> Dict[str, Dict[str, int]]:
    """
    Generate all 4 downscaled subpacks (pro_512x, ultra_256x, hd_128x, smooth_64x) directly from
    the finalized 1024x root inside stage_root/subpacks/ (while realism_1024_3d uses root textures directly!),
    and mirror all Vibrant Visuals fog/lighting/biome configs into ALL 5 subpacks for 100% parity.
    """
    tex_root = stage_root / "textures"
    all_pngs = sorted(tex_root.rglob("*.png"))
    all_ts = sorted(tex_root.rglob("*.texture_set.json"))

    # Classify normal & MER PNGs and map each texture_set.json to its companion PNGs
    normal_rels: Set[str] = set()
    mer_rels: Set[str] = set()
    ts_groups: List[Tuple[Path, List[str]]] = []
    png_to_ts_group: Dict[str, int] = {}

    for ts_p in all_ts:
        rel_dir = ts_p.relative_to(stage_root).parent
        ts = json.loads(ts_p.read_text(encoding="utf-8")).get("minecraft:texture_set", {})
        members: List[str] = []
        for k in ("color", "metalness_emissive_roughness", "metalness_emissive_roughness_subsurface", "normal", "heightmap"):
            v = ts.get(k)
            if isinstance(v, str):
                rp = (rel_dir / f"{v}.png").as_posix()
                if (stage_root / rp).exists():
                    members.append(rp)
                    if k == "normal":
                        normal_rels.add(rp)
                    elif "metalness" in k:
                        mer_rels.add(rp)
        gidx = len(ts_groups)
        ts_groups.append((ts_p, members))
        for m in members:
            png_to_ts_group[m] = gidx

    # Pre-read PNG dimensions once (fast header-only read!)
    dims_map: Dict[str, Tuple[int, int]] = {}
    for p in all_pngs:
        rp = p.relative_to(stage_root).as_posix()
        dims_map[rp] = Image.open(p).size

    # Tier definitions: (folder_name, max_tex, max_fb_frame, max_env)
    tiers = [
        ("pro_512x",   512, 128, 1024),
        ("ultra_256x", 256, 128, 512),
        ("hd_128x",    128, 64,  512),
        ("smooth_64x", 64,  64,  256),
    ]

    summary: Dict[str, Dict[str, int]] = {}
    for folder, max_tex, max_fb, max_env in tiers:
        sub_dir = stage_root / "subpacks" / folder
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
        sub_dir.mkdir(parents=True, exist_ok=True)
        _mirror_vv_configs_to_subpack(stage_root, sub_dir)

        # Determine which PNGs need resizing for this tier, expanding to full texture_set groups!
        needed_pngs: Set[str] = set()
        needed_ts_idx: Set[int] = set()
        target_info: Dict[str, Tuple[int, int, bool, int]] = {}

        for rp, (w, h) in dims_map.items():
            nw, nh, is_fb, n_f = _target_dims_for_tier(rp, w, h, max_tex, max_fb, max_env)
            target_info[rp] = (nw, nh, is_fb, n_f)
            if nw != w or nh != h:
                needed_pngs.add(rp)
                if rp in png_to_ts_group:
                    needed_ts_idx.add(png_to_ts_group[rp])

        # Include all companion PNGs of any overridden texture_set so color/normal/mers stay 100% self-contained!
        for gidx in needed_ts_idx:
            ts_p, members = ts_groups[gidx]
            dst_ts = sub_dir / ts_p.relative_to(stage_root)
            dst_ts.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ts_p, dst_ts)
            for m in members:
                needed_pngs.add(m)

        # Copy flipbook_textures.json cleanly so animated strips always match!
        if (stage_root / "textures/flipbook_textures.json").exists():
            (sub_dir / "textures").mkdir(parents=True, exist_ok=True)
            shutil.copy2(stage_root / "textures/flipbook_textures.json", sub_dir / "textures/flipbook_textures.json")

        jobs = []
        for rp in sorted(needed_pngs):
            nw, nh, is_fb, n_f = target_info[rp]
            jobs.append((stage_root / rp, sub_dir / rp, rp, nw, nh, is_fb, n_f, rp in normal_rels, rp in mer_rels))

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(lambda args: _downscale_one_png(*args), jobs))

        # Estimate raw VRAM of this tier (combining overridden subpack PNGs + inherited root PNGs)
        tier_px = 0
        for rp, (w, h) in dims_map.items():
            if rp in needed_pngs:
                nw, nh, _, _ = target_info[rp]
                tier_px += nw * nh
            else:
                tier_px += w * h
        summary[folder] = {
            "overridden_pngs": len(needed_pngs),
            "overridden_ts": len(needed_ts_idx),
            "raw_vram_mb": int(round(tier_px * 5.33 / (1024 * 1024))),
        }

    # Mirror VV configs cleanly into realism_1024_3d too (inherits 100% root textures, explicit fog/biome configs!)
    r1024 = stage_root / "subpacks" / "realism_1024_3d"
    r1024.mkdir(parents=True, exist_ok=True)
    _mirror_vv_configs_to_subpack(stage_root, r1024)

    return summary
