#!/usr/bin/env python3
"""
Vibrant Ultra — End-to-End Pack Verifier & QA Auditor
Exclusively owned by spec-architect.

Validates the generated Minecraft Bedrock 1.21.120+ / Vibrant Visuals PBR resource pack
against ref/vanilla_inventory.json, ref/SPEC.md, and ref/bedrock-samples/.

Usage:
  python3 generator/validate.py --category blocks_natural_ores
  python3 generator/validate.py --category blocks_wood_plants
  python3 generator/validate.py --category blocks_building_nether_end
  python3 generator/validate.py --category animated_flipbooks
  python3 generator/validate.py --category mobs_passive
  python3 generator/validate.py --category mobs_hostile
  python3 generator/validate.py --category environment_and_biomes
  python3 generator/validate.py --category vibrant_visuals
  python3 generator/validate.py --all
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path("/home/antigravity/vibrant_ultra_pack")
INVENTORY_PATH = PROJECT_ROOT / "ref" / "vanilla_inventory.json"
VANILLA_RP_ROOT = PROJECT_ROOT / "ref" / "bedrock-samples" / "resource_pack"
DEFAULT_PACK_DIR = PROJECT_ROOT / "pack"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "ref" / "validation_report.json"

FORBIDDEN_EXTS = {".glsl", ".fsh", ".vsh", ".hlsl", ".bin", ".vertex", ".fragment", ".bgfx"}
UUID4_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
VALID_TONEMAPPERS = {
    "reinhard",
    "reinhard_luma",
    "reinhard_luminance",
    "hable",
    "aces",
    "generic",
}
HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$")

# Directional / non-full-wrap block textures where vertical wrap isn't expected (horizontal wrap still checked)
NO_VERTICAL_TILE_SUBSTRS = (
    "_side",
    "_front",
    "_back",
    "grass_block_snow",
    "sandstone_normal",
    "sandstone_smooth",
    "sandstone_carved",
    "red_sandstone_normal",
    "red_sandstone_smooth",
    "red_sandstone_carved",
    "bookshelf",
    "chiseled_",
    "pumpkin_face",
    "furnace_",
    "blast_furnace_",
    "smoker_",
    "crafting_table",
    "enchanting_table",
    "barrel_",
    "chest_",
    "tnt_",
    "beehive_",
    "bee_nest_",
    "respawn_anchor_",
    "piston_",
    "observer_",
    "dispenser_",
    "dropper_",
    "smithing_table_",
    "stonecutter",
    "anvil_",
    "jukebox_",
    "noteblock",
    "endframe_",
    "sculk_catalyst_",
    "sculk_sensor_",
    "sculk_shrieker_",
    "calibrated_sculk_",
    "froglight_side",
    "quartz_block_lines",
    "purpur_pillar",
    "lodestone_",
    "beacon",
    "door_",
    "_door_",
    "trapdoor",
    "copper_bulb",
    "copper_grate",
)

# Fully non-tiling UI/special faces where neither X nor Y seam check applies
NO_SEAM_CHECK_SUBSTRS = (
    "_front",
    "_back",
    "crafting_table_top",
    "enchanting_table_top",
    "barrel_top",
    "chest_",
    "beehive_front",
    "bee_nest_front",
    "pumpkin_face",
    "observer_",
    "dispenser_",
    "dropper_",
    "smithing_table_",
    "stonecutter",
    "anvil_",
    "jukebox_top",
    "beacon",
    "endframe_",
    "door_",
    "_door_",
    "trapdoor",
    "copper_bulb",
    "copper_grate",
    "pointed_dripstone",
    "amethyst_cluster",
    "dragon_egg",
    "end_rod",
)


def strip_json_comments(text: str) -> str:
    # Only strip // comments outside strings (safe line-level strip for Bedrock sample JSONs)
    return re.sub(r'(?m)^\s*//.*$', '', text)


def load_json_strict(path: Path) -> Tuple[Optional[Any], Optional[str]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f), None
    except Exception as exc:
        return None, f"Invalid JSON ({exc})"


def check_vanilla_has_transparency(vanilla_file: Optional[str]) -> Tuple[bool, bool]:
    """Return (has_transparent_pixels, has_mid_alpha_mask) from vanilla bedrock-samples reference."""
    if not vanilla_file:
        return False, False
    vp = VANILLA_RP_ROOT / vanilla_file
    if not vp.exists():
        return False, False
    with Image.open(vp) as im:
        if "A" not in im.getbands():
            return False, False
        arr = np.asarray(im.convert("RGBA"))
        a = arr[:, :, 3]
        has_trans = bool(np.any(a < 250))
        has_mid = bool(np.any((a >= 1) & (a <= 245)))
        return has_trans, has_mid


def resolve_tier_root(pack_dir: Path, tier: str) -> Path:
    if tier == "ultra":
        return pack_dir
    return pack_dir / "subpacks" / tier


def find_image_in_dir(base_no_ext: Path) -> Tuple[Optional[Path], List[str]]:
    """Find image (.png or .tga) at base_no_ext, flagging duplicate .png+.tga conflicts."""
    errs = []
    png = base_no_ext.with_suffix(".png")
    tga = base_no_ext.with_suffix(".tga")
    if png.exists() and tga.exists():
        errs.append(f"Duplicate .png and .tga in same folder (Bedrock .tga overrides .png): {base_no_ext}")
    if png.exists():
        return png, errs
    if tga.exists():
        return tga, errs
    return None, errs


def validate_normal_map(norm_path: Path, expected_wh: Tuple[int, int]) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    try:
        with Image.open(norm_path) as im:
            im.load()
            w, h = im.size
            if (w, h) != expected_wh:
                errors.append(f"Normal map {norm_path} size {w}x{h} != expected {expected_wh[0]}x{expected_wh[1]}")
                return errors, warnings
            if len(im.getbands()) not in (3, 4):
                errors.append(f"Normal map {norm_path} has unsupported mode {im.mode} (expected RGB/RGBA)")
                return errors, warnings
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    except Exception as exc:
        errors.append(f"Corrupt normal map PNG {norm_path}: {exc}")
        return errors, warnings

    # Subsample large textures stride=2 for speed while still measuring hundreds of thousands of pixels
    sub = arr[::2, ::2] if arr.shape[0] >= 512 else arr
    mean_r, mean_g, mean_b = float(sub[:, :, 0].mean()), float(sub[:, :, 1].mean()), float(sub[:, :, 2].mean())
    if mean_b <= 200.0:
        errors.append(
            f"Normal map {norm_path} mean Z(B)={mean_b:.1f} <= 200 (invalid tangent-space normal map)"
        )
    if not (95.0 <= mean_r <= 161.0 and 95.0 <= mean_g <= 161.0):
        warnings.append(
            f"Normal map {norm_path} unusual mean XY=({mean_r:.1f}, {mean_g:.1f}) (expected near 128)"
        )

    nx = (sub[:, :, 0] - 128.0) / 127.0
    ny = (sub[:, :, 1] - 128.0) / 127.0
    nz = (sub[:, :, 2] - 128.0) / 127.0
    mag = np.sqrt(nx * nx + ny * ny + nz * nz)
    mean_err = float(np.mean(np.abs(mag - 1.0)))
    p99_err = float(np.percentile(np.abs(mag - 1.0), 99))
    if mean_err > 0.08 or p99_err > 0.22:
        errors.append(
            f"Normal map {norm_path} not unit-normalized (mean |N|-1={mean_err:.3f}, p99={p99_err:.3f})"
        )
    return errors, warnings


def validate_mer_or_mers(
    mer_path: Path, expected_wh: Tuple[int, int], is_mers: bool
) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    try:
        with Image.open(mer_path) as im:
            im.load()
            w, h = im.size
            bands = len(im.getbands())
            if (w, h) != expected_wh:
                errors.append(f"MER/S map {mer_path} size {w}x{h} != expected {expected_wh[0]}x{expected_wh[1]}")
                return errors, warnings
            if is_mers and bands != 4:
                errors.append(f"MERS map {mer_path} MUST be 4-channel RGBA (got {im.mode})")
                return errors, warnings
            if not is_mers and bands not in (3, 4):
                errors.append(f"MER map {mer_path} MUST be RGB/RGBA (got {im.mode})")
                return errors, warnings
            if is_mers:
                arr = np.asarray(im)
                sub = arr[::2, ::2] if arr.shape[0] >= 512 else arr
                # Bedrock 1.21.30 M/S mutex check
                both = np.mean((sub[:, :, 0] > 32) & (sub[:, :, 3] > 32))
                if both > 0.05:
                    warnings.append(
                        f"MERS map {mer_path} has {both*100:.1f}% pixels with both Metalness>32 and Subsurface>32 (mutually exclusive in Bedrock)"
                    )
                # Catch Pillow RGBA premultiply wipeout (R/G/B zeroed where subsurface A==0 -> mirror roughness=0!)
                a0 = sub[:, :, 3] == 0
                if float(np.mean(a0)) > 0.15:
                    mean_rough_a0 = float(sub[:, :, 2][a0].mean())
                    if mean_rough_a0 < 5.0:
                        errors.append(
                            f"MERS map {mer_path} has Roughness(B)={mean_rough_a0:.1f} where Subsurface(A)==0 (likely Pillow RGBA premultiply wipeout!)"
                        )
    except Exception as exc:
        errors.append(f"Corrupt MER/S PNG {mer_path}: {exc}")
    return errors, warnings


def validate_texture_set_json(
    ts_path: Path,
    base_name: str,
    expected_wh: Tuple[int, int],
    tier: str,
    expect_normal_in_tier: bool,
    pack_pbr_mode: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    data, jerr = load_json_strict(ts_path)
    if jerr or not isinstance(data, dict):
        errors.append(f"{ts_path}: {jerr or 'root is not JSON object'}")
        return errors, warnings

    fv = data.get("format_version")
    if fv != "1.21.30":
        errors.append(f"{ts_path}: format_version is {fv!r}, expected '1.21.30'")

    ts = data.get("minecraft:texture_set")
    if not isinstance(ts, dict):
        errors.append(f"{ts_path}: missing 'minecraft:texture_set' object")
        return errors, warnings

    # Required color layer
    if "color" not in ts:
        errors.append(f"{ts_path}: missing required 'color' layer")

    # Mutually exclusive checks
    if "normal" in ts and "heightmap" in ts:
        errors.append(f"{ts_path}: both 'normal' and 'heightmap' defined (mutually exclusive!)")
    if "metalness_emissive_roughness" in ts and "metalness_emissive_roughness_subsurface" in ts:
        errors.append(
            f"{ts_path}: both 'metalness_emissive_roughness' and 'metalness_emissive_roughness_subsurface' defined (mutually exclusive!)"
        )

    # Performance tier MUST omit normal!
    if tier == "performance" and "normal" in ts:
        errors.append(f"{ts_path}: performance subpack texture_set MUST omit 'normal'")
    if tier == "performance" and "heightmap" in ts:
        errors.append(f"{ts_path}: performance subpack texture_set should omit 'heightmap'")
    if expect_normal_in_tier and tier in ("ultra", "vibrant") and "normal" not in ts:
        errors.append(f"{ts_path}: {tier} texture_set missing expected 'normal' layer")

    ts_dir = ts_path.parent

    # Verify referenced files exist in same directory & inspect maps
    def resolve_ref(val: Any, layer_name: str) -> Optional[Path]:
        if isinstance(val, str) and not val.startswith("#"):
            # Could have extension or not
            cand = ts_dir / val
            if cand.suffix.lower() in (".png", ".tga", ".jpg", ".jpeg"):
                if not cand.exists():
                    errors.append(f"{ts_path}: layer '{layer_name}' references missing file '{val}'")
                    return None
                return cand
            img, derrs = find_image_in_dir(cand)
            errors.extend(derrs)
            if img is None:
                errors.append(f"{ts_path}: layer '{layer_name}' references missing texture '{val}'")
                return None
            return img
        return None

    if "color" in ts:
        resolve_ref(ts["color"], "color")

    if "normal" in ts:
        np_path = resolve_ref(ts["normal"], "normal")
        if np_path is not None:
            ne, nw = validate_normal_map(np_path, expected_wh)
            errors.extend(ne)
            warnings.extend(nw)

    if "metalness_emissive_roughness" in ts:
        val = ts["metalness_emissive_roughness"]
        if isinstance(val, list):
            if len(val) != 3 or not all(isinstance(v, (int, float)) and 0 <= v <= 255 for v in val):
                errors.append(f"{ts_path}: uniform MER must be 3 values in [0,255], got {val}")
        elif isinstance(val, str) and val.startswith("#"):
            if not re.match(r"^#[0-9a-fA-F]{6}$", val):
                errors.append(f"{ts_path}: invalid hex MER '{val}'")
        else:
            mp = resolve_ref(val, "metalness_emissive_roughness")
            if mp is not None:
                me, mw = validate_mer_or_mers(mp, expected_wh, is_mers=False)
                errors.extend(me)
                warnings.extend(mw)

    if "metalness_emissive_roughness_subsurface" in ts:
        val = ts["metalness_emissive_roughness_subsurface"]
        if isinstance(val, list):
            if len(val) != 4 or not all(isinstance(v, (int, float)) and 0 <= v <= 255 for v in val):
                errors.append(f"{ts_path}: uniform MERS must be 4 values in [0,255], got {val}")
        elif isinstance(val, str) and val.startswith("#"):
            if not re.match(r"^#[0-9a-fA-F]{8}$", val):
                errors.append(f"{ts_path}: invalid hex MERS '{val}'")
        else:
            mp = resolve_ref(val, "metalness_emissive_roughness_subsurface")
            if mp is not None:
                me, mw = validate_mer_or_mers(mp, expected_wh, is_mers=True)
                errors.extend(me)
                warnings.extend(mw)

    return errors, warnings


def check_seamless_edges(arr_rgb: np.ndarray, entry_id: str, check_vertical: bool) -> Tuple[List[str], List[str]]:
    """Measure edge seam discontinuity vs interior gradient on a tileable block texture."""
    errors: List[str] = []
    warnings: List[str] = []
    f = arr_rgb.astype(np.float32)

    # Horizontal seam (col 0 vs col W-1)
    h_seam = float(np.mean(np.abs(f[:, 0] - f[:, -1])))
    h_int = float(np.mean(np.abs(f[:, 1:] - f[:, :-1])))
    h_ratio = h_seam / max(h_int, 1.0)
    if h_ratio > 6.0 and h_seam > 28.0:
        errors.append(f"{entry_id}: severe horizontal seam discontinuity (edge={h_seam:.1f}, int={h_int:.1f}, ratio={h_ratio:.2f}x)")
    elif h_ratio > 3.5 and h_seam > 18.0:
        warnings.append(f"{entry_id}: elevated horizontal edge contrast (edge={h_seam:.1f}, int={h_int:.1f}, ratio={h_ratio:.2f}x)")

    if check_vertical:
        v_seam = float(np.mean(np.abs(f[0, :] - f[-1, :])))
        v_int = float(np.mean(np.abs(f[1:, :] - f[:-1, :])))
        v_ratio = v_seam / max(v_int, 1.0)
        if v_ratio > 6.0 and v_seam > 28.0:
            errors.append(f"{entry_id}: severe vertical seam discontinuity (edge={v_seam:.1f}, int={v_int:.1f}, ratio={v_ratio:.2f}x)")
        elif v_ratio > 3.5 and v_seam > 18.0:
            warnings.append(f"{entry_id}: elevated vertical edge contrast (edge={v_seam:.1f}, int={v_int:.1f}, ratio={v_ratio:.2f}x)")

    return errors, warnings


def validate_single_texture_entry(
    pack_dir: Path,
    category: str,
    entry: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate one inventory entry across ultra, vibrant, and performance tiers."""
    errors: List[str] = []
    warnings: List[str] = []
    pack_path = entry["pack_path"]
    entry_id = entry["id"]
    target_sizes = entry["target_sizes"]

    is_flipbook = category == "animated_flipbooks"
    is_block = category in ("blocks_natural_ores", "blocks_wood_plants", "blocks_building_nether_end") and entry.get("category") != "chest_entities"
    is_mob = category in ("mobs_passive", "mobs_hostile")
    is_env = category == "environment_and_biomes"
    is_custom_vv = bool(entry.get("must_list_in_textures_list"))

    has_pbr = True
    if is_env:
        has_pbr = bool(entry.get("has_pbr_texture_set", False))
    if is_custom_vv:
        has_pbr = False

    expect_normal = bool(entry.get("needs_normal", has_pbr)) and not is_env
    if is_env and has_pbr and entry.get("category") == "end":
        # endercrystal can have normal or mer; don't force normal on particles/beams
        expect_normal = False

    vanilla_has_trans, vanilla_has_mid_alpha = check_vanilla_has_transparency(entry.get("vanilla_file"))

    checked_tiers = 0
    for tier in ("ultra", "vibrant", "performance"):
        tier_root = resolve_tier_root(pack_dir, tier)
        base_no_ext = tier_root / pack_path
        expected_w, expected_h = target_sizes[tier]

        # If non-PBR env texture has identical size across tiers (e.g., 256x256 colormaps),
        # subpacks may cleanly inherit from root if absent.
        img_path, dup_errs = find_image_in_dir(base_no_ext)
        errors.extend(dup_errs)

        if img_path is None:
            if tier != "ultra" and not has_pbr and target_sizes[tier] == target_sizes["ultra"]:
                continue
            errors.append(f"[{tier}] Missing texture: {base_no_ext}.png")
            continue

        checked_tiers += 1

        # Open & verify PNG integrity + dimensions
        try:
            with Image.open(img_path) as im:
                im.load()
                w, h = im.size
                mode = im.mode
                arr = np.asarray(im)
        except Exception as exc:
            errors.append(f"[{tier}] Corrupt image {img_path}: {exc}")
            continue

        if (w, h) != (expected_w, expected_h):
            errors.append(
                f"[{tier}] {pack_path}: size {w}x{h} != expected {expected_w}x{expected_h}"
            )

        # GL_MAX_TEXTURE_SIZE safety
        if w > 8192 or h > 8192:
            errors.append(f"[{tier}] {pack_path}: dimension {w}x{h} exceeds Android GL_MAX_TEXTURE_SIZE (8192)")

        # Flipbook frame count & temporal loop check (on ultra)
        if is_flipbook:
            if h % w != 0:
                errors.append(f"[{tier}] {pack_path}: flipbook height {h} not multiple of width {w}")
            else:
                n_frames = h // w
                exp_frames = entry[f"{tier}_frames"]
                if n_frames != exp_frames:
                    errors.append(f"[{tier}] {pack_path}: flipbook has {n_frames} frames, expected {exp_frames}")
                elif tier == "ultra" and n_frames >= 3:
                    rgb = arr[:, :, :3].astype(np.float32) if arr.ndim == 3 else arr.astype(np.float32)
                    frames = rgb.reshape(n_frames, w, w, -1)
                    # subsample for fast loop check
                    f_sub = frames[:, ::4, ::4, :] if w >= 512 else frames
                    adj_diffs = [float(np.mean(np.abs(f_sub[i + 1] - f_sub[i]))) for i in range(n_frames - 1)]
                    mean_adj = float(np.mean(adj_diffs)) if adj_diffs else 1.0
                    loop_diff = float(np.mean(np.abs(f_sub[-1] - f_sub[0])))
                    if mean_adj > 0.5 and (loop_diff / mean_adj) > 3.5 and loop_diff > 18.0:
                        warnings.append(
                            f"[{tier}] {pack_path}: flipbook loop jump detected (loop={loop_diff:.1f} vs adj={mean_adj:.1f}, ratio={loop_diff/mean_adj:.2f}x)"
                        )

        # Check grass_side overlay_alpha_mask dirt RGB preservation across ALL tiers (catches Pillow RGBA premultiply wipeout in subpacks!)
        if entry.get("tint_mode") == "overlay_alpha_mask":
            has_alpha_ch = arr.ndim == 3 and arr.shape[2] == 4
            if not has_alpha_ch:
                errors.append(f"[{tier}] {pack_path}: overlay_alpha_mask requires RGBA image (got {mode})")
            else:
                rgb_t = arr[:, :, :3]
                alpha_t = arr[:, :, 3]
                a0_mask = alpha_t == 0
                a255_mask = alpha_t >= 250
                frac_a0 = float(np.mean(a0_mask))
                frac_a255 = float(np.mean(a255_mask))
                if frac_a0 < 0.15 or frac_a255 < 0.05:
                    errors.append(
                        f"[{tier}] {pack_path}: grass_side overlay mask invalid (alpha=0: {frac_a0*100:.1f}%, alpha>=250: {frac_a255*100:.1f}%)"
                    )
                else:
                    dirt_rgb = rgb_t[a0_mask].astype(np.float32)
                    if float(dirt_rgb.mean()) < 15.0:
                        errors.append(
                            f"[{tier}] {pack_path}: grass_side dirt pixels (alpha=0) have stripped/black RGB (mean={dirt_rgb.mean():.1f})!"
                        )
                    if tier == "ultra":
                        lip_rgb = rgb_t[a255_mask].astype(np.float32)
                        spread = float(np.mean(lip_rgb.max(axis=1) - lip_rgb.min(axis=1)))
                        if spread > 18.0:
                            errors.append(
                                f"[{tier}] {pack_path}: grass_side overhang (alpha>=250) is not neutral grayscale (channel spread={spread:.1f} > 18)"
                            )

        # Detailed pixel quality checks on Ultra master (all tiers already checked for size & corruption)
        if tier == "ultra":
            has_alpha_ch = arr.ndim == 3 and arr.shape[2] == 4
            rgb = arr[:, :, :3] if arr.ndim == 3 else np.stack([arr, arr, arr], axis=-1)
            alpha = arr[:, :, 3] if has_alpha_ch else None

            tint_mode = entry.get("tint_mode", "none")
            alpha_mode = entry.get("alpha_mode", "opaque")
            alpha_sem = entry.get("alpha_semantics", "standard_cutout")

            if tint_mode != "overlay_alpha_mask":
                # 2. Visible pixel non-blank / non-solid check (use alpha > 0 for discrete dye/emissive masks like wolf_tame alpha=1!)
                if alpha is not None:
                    vis_thresh = 0 if (is_mob and alpha_sem in ("emissive_alpha_mask", "dye_alpha_mask")) else 8
                    vis_mask = alpha > vis_thresh
                    if not np.any(vis_mask):
                        errors.append(f"[ultra] {pack_path}: completely transparent (0 visible pixels)!")
                    else:
                        vis_rgb = rgb[vis_mask].astype(np.float32)
                        std_val = float(vis_rgb.std())
                        if std_val < 1.2 and pack_path != "textures/environment/end_portal_colors":
                            errors.append(f"[ultra] {pack_path}: looks blank/solid-color (visible RGB std={std_val:.2f} < 1.2)")
                        # 3. Grayscale biome tint check
                        if tint_mode == "grayscale_biome":
                            spread = float(np.mean(vis_rgb.max(axis=1) - vis_rgb.min(axis=1)))
                            if spread > 18.0:
                                errors.append(
                                    f"[ultra] {pack_path}: biome-tinted texture MUST be neutral grayscale (RGB spread={spread:.1f} > 18)"
                                )
                else:
                    std_val = float(rgb.astype(np.float32).std())
                    if std_val < 1.2 and pack_path != "textures/environment/end_portal_colors":
                        errors.append(f"[ultra] {pack_path}: looks blank/solid-color (RGB std={std_val:.2f} < 1.2)")
                    if tint_mode == "grayscale_biome":
                        r_f = rgb.astype(np.float32)
                        spread = float(np.mean(r_f.max(axis=2) - r_f.min(axis=2)))
                        if spread > 14.0:
                            errors.append(
                                f"[ultra] {pack_path}: biome-tinted texture MUST be neutral grayscale (RGB spread={spread:.1f} > 14)"
                            )

                # 4. Alpha preservation vs vanilla reference
                if vanilla_has_trans and (alpha_mode in ("cutout", "translucent") or is_mob or entry.get("category") in ("chest_entities", "weather", "particles")):
                    if not has_alpha_ch:
                        errors.append(f"[ultra] {pack_path}: vanilla has transparency but generated image is {mode} (no alpha)")
                    elif int(alpha.min()) >= 250:
                        errors.append(f"[ultra] {pack_path}: vanilla has transparent cutouts/alpha but generated image is 100% opaque (min alpha={int(alpha.min())})")

                # 5. Entity emissive_alpha_mask & dye_alpha_mask preservation
                if is_mob and alpha_sem in ("emissive_alpha_mask", "dye_alpha_mask") and vanilla_has_mid_alpha:
                    if not has_alpha_ch:
                        errors.append(f"[ultra] {pack_path}: {alpha_sem} mob MUST be RGBA")
                    else:
                        has_mid = bool(np.any((alpha >= 1) & (alpha <= 245)))
                        if not has_mid:
                            warnings.append(
                                f"[ultra] {pack_path}: {alpha_sem} mob has no mid-alpha (1..245) pixels (vanilla uses mid-alpha for Classic glow/dye masking)"
                            )

                # 6. Seamless tileability check for static opaque blocks
                if is_block and alpha_mode == "opaque" and not any(s in entry_id for s in NO_SEAM_CHECK_SUBSTRS):
                    check_vert = not any(s in entry_id for s in NO_VERTICAL_TILE_SUBSTRS)
                    se, sw = check_seamless_edges(rgb, f"[ultra] {pack_path}", check_vertical=check_vert)
                    errors.extend(se)
                    warnings.extend(sw)

        # PBR .texture_set.json validation
        if has_pbr:
            ts_path = tier_root / f"{pack_path}.texture_set.json"
            if not ts_path.exists():
                errors.append(f"[{tier}] Missing .texture_set.json: {ts_path}")
            else:
                te, tw = validate_texture_set_json(
                    ts_path=ts_path,
                    base_name=Path(pack_path).name,
                    expected_wh=(expected_w, expected_h),
                    tier=tier,
                    expect_normal_in_tier=expect_normal,
                    pack_pbr_mode=entry.get("pbr_mode"),
                )
                errors.extend(te)
                warnings.extend(tw)

    return {
        "pack_path": pack_path,
        "tiers_checked": checked_tiers,
        "errors": errors,
        "warnings": warnings,
    }


def validate_vibrant_visuals_and_manifest(pack_dir: Path, inventory: Dict[str, Any]) -> Dict[str, Any]:
    """Validate manifest.json, all Vibrant Visuals JSONs, all 90 client biomes, flipbooks JSON, textures_list.json, and forbidden shader files."""
    errors: List[str] = []
    warnings: List[str] = []
    stats: Dict[str, Any] = {}

    # 1. Forbidden fake shader file scan across entire pack/
    forbidden_found = []
    for root, _, files in os.walk(pack_dir):
        for fn in files:
            low = fn.lower()
            if low.endswith(".material.bin") or Path(low).suffix in FORBIDDEN_EXTS:
                forbidden_found.append(str(Path(root) / fn))
    if forbidden_found:
        errors.append(f"Forbidden/unsupported shader files found ({len(forbidden_found)}): {forbidden_found[:10]}")
    stats["forbidden_shader_files"] = len(forbidden_found)

    # 2. manifest.json validation
    manifest_path = pack_dir / "manifest.json"
    if not manifest_path.exists():
        errors.append(f"Missing {manifest_path}")
    else:
        mf, jerr = load_json_strict(manifest_path)
        if jerr or not isinstance(mf, dict):
            errors.append(f"manifest.json: {jerr}")
        else:
            if mf.get("format_version") != 2:
                errors.append(f"manifest.json: format_version={mf.get('format_version')!r}, expected 2")
            hdr = mf.get("header", {})
            huuid = hdr.get("uuid", "")
            if not isinstance(huuid, str) or not UUID4_RE.match(huuid):
                errors.append(f"manifest.json: header.uuid '{huuid}' is not a valid UUID v4")
            mev = hdr.get("min_engine_version")
            if not (isinstance(mev, list) and len(mev) == 3 and tuple(mev) >= (1, 21, 120)):
                errors.append(f"manifest.json: header.min_engine_version={mev!r}, expected >= [1, 21, 120]")
            mods = mf.get("modules", [])
            if not mods or mods[0].get("type") != "resources":
                errors.append("manifest.json: missing 'resources' module")
            else:
                muuid = mods[0].get("uuid", "")
                if not isinstance(muuid, str) or not UUID4_RE.match(muuid):
                    errors.append(f"manifest.json: module.uuid '{muuid}' is not a valid UUID v4")
                if muuid.lower() == huuid.lower():
                    errors.append("manifest.json: header.uuid and module.uuid MUST be distinct")
            caps = mf.get("capabilities", [])
            if "pbr" not in caps:
                errors.append(f"manifest.json: capabilities={caps!r} missing required 'pbr'")
            subpacks = mf.get("subpacks", [])
            sp_folders = [sp.get("folder_name") for sp in subpacks if isinstance(sp, dict)]
            for req_sp in ("performance", "vibrant", "ultra"):
                if req_sp not in sp_folders:
                    errors.append(f"manifest.json: subpacks missing '{req_sp}'")
                elif not (pack_dir / "subpacks" / req_sp).is_dir():
                    errors.append(f"Missing subpack directory: {pack_dir / 'subpacks' / req_sp}")
            tiers = [sp.get("memory_tier") for sp in subpacks if isinstance(sp, dict)]
            if len(tiers) != len(set(tiers)):
                errors.append(f"manifest.json: duplicate subpack memory_tier values {tiers}")

    # 3. Validate Vibrant Visuals JSON directories across root + subpack overrides
    defined_ids: Dict[str, Set[str]] = {
        "atmosphere": set(),
        "lighting": set(),
        "color_grading": set(),
        "water": set(),
        "fog": set(),
        "cubemap": set(),
    }

    # Check textures_list.json first so water caustics can cross-verify
    tl_path = pack_dir / "textures" / "textures_list.json"
    textures_list_set: Set[str] = set()
    if tl_path.exists():
        tl_data, jerr = load_json_strict(tl_path)
        if jerr or not isinstance(tl_data, list):
            errors.append(f"textures/textures_list.json: {jerr or 'must be a JSON array'}")
        else:
            for item in tl_data:
                if not isinstance(item, str):
                    errors.append(f"textures/textures_list.json: non-string item {item!r}")
                else:
                    textures_list_set.add(item)
                    img, _ = find_image_in_dir(pack_dir / item)
                    if img is None:
                        errors.append(f"textures/textures_list.json lists missing texture '{item}'")
    else:
        warnings.append("textures/textures_list.json not present (required if custom water_caustics texture is used)")

    def audit_vv_root(root: Path, label: str, collect_ids: bool):
        # Deprecated point_lights/global.json MUST NOT exist
        if (root / "point_lights" / "global.json").exists():
            errors.append(f"[{label}] Deprecated point_lights/global.json present; use local_lighting/local_lighting.json (1.21.120)")

        # Atmospherics
        atmo_dir = root / "atmospherics"
        if atmo_dir.is_dir():
            for fp in sorted(atmo_dir.glob("*.json")):
                d, je = load_json_strict(fp)
                if je or not isinstance(d, dict):
                    errors.append(f"[{label}] {fp}: {je}")
                    continue
                obj = d.get("minecraft:atmosphere_settings")
                if not isinstance(obj, dict):
                    errors.append(f"[{label}] {fp}: missing 'minecraft:atmosphere_settings'")
                    continue
                ident = obj.get("description", {}).get("identifier", "")
                if ":" not in ident:
                    errors.append(f"[{label}] {fp}: identifier '{ident}' missing namespace")
                elif collect_ids:
                    defined_ids["atmosphere"].add(ident)

        # Lighting
        light_dir = root / "lighting"
        if light_dir.is_dir():
            offsets = set()
            for fp in sorted(light_dir.glob("*.json")):
                d, je = load_json_strict(fp)
                if je or not isinstance(d, dict):
                    errors.append(f"[{label}] {fp}: {je}")
                    continue
                fv = d.get("format_version", "")
                obj = d.get("minecraft:lighting_settings")
                if not isinstance(obj, dict):
                    errors.append(f"[{label}] {fp}: missing 'minecraft:lighting_settings'")
                    continue
                ident = obj.get("description", {}).get("identifier", "")
                if ":" not in ident:
                    errors.append(f"[{label}] {fp}: identifier '{ident}' missing namespace")
                elif collect_ids:
                    defined_ids["lighting"].add(ident)
                dl = obj.get("directional_lights", {})
                if fv >= "1.21.80" and dl and "orbital" not in dl and "flash" not in dl:
                    errors.append(f"[{label}] {fp}: format_version {fv} requires 'orbital' inside 'directional_lights'")
                orb = dl.get("orbital", {})
                if "orbital_offset_degrees" in orb:
                    offsets.add(json.dumps(orb["orbital_offset_degrees"], sort_keys=True))
                amb = obj.get("ambient", {})
                if "illuminance" in amb and isinstance(amb["illuminance"], (int, float)):
                    if not (0.0 <= amb["illuminance"] <= 5.0):
                        errors.append(f"[{label}] {fp}: ambient.illuminance {amb['illuminance']} out of [0.0, 5.0]")
                sky = obj.get("sky", {})
                if "intensity" in sky and isinstance(sky["intensity"], (int, float)):
                    if not (0.1 <= sky["intensity"] <= 1.0):
                        errors.append(f"[{label}] {fp}: sky.intensity {sky['intensity']} out of [0.1, 1.0]")
            if len(offsets) > 1:
                errors.append(f"[{label}] lighting/*.json has inconsistent orbital_offset_degrees ({offsets}) — cannot blend across biomes!")

        # Local lighting
        ll_path = root / "local_lighting" / "local_lighting.json"
        if ll_path.exists():
            d, je = load_json_strict(ll_path)
            if je or not isinstance(d, dict):
                errors.append(f"[{label}] {ll_path}: {je}")
            else:
                if d.get("format_version") != "1.21.120":
                    errors.append(f"[{label}] {ll_path}: format_version={d.get('format_version')!r}, expected '1.21.120'")
                lls = d.get("minecraft:local_light_settings")
                if not isinstance(lls, dict) or not lls:
                    errors.append(f"[{label}] {ll_path}: missing/empty 'minecraft:local_light_settings'")
                else:
                    for blk, cfg in lls.items():
                        if ":" not in blk:
                            errors.append(f"[{label}] {ll_path}: block '{blk}' missing namespace")
                        lt = cfg.get("light_type")
                        if lt not in ("static_light", "point_light"):
                            errors.append(f"[{label}] {ll_path}: '{blk}' invalid light_type {lt!r}")

        # Color grading
        cg_dir = root / "color_grading"
        if cg_dir.is_dir():
            operators = set()
            for fp in sorted(cg_dir.glob("*.json")):
                d, je = load_json_strict(fp)
                if je or not isinstance(d, dict):
                    errors.append(f"[{label}] {fp}: {je}")
                    continue
                obj = d.get("minecraft:color_grading_settings")
                if not isinstance(obj, dict):
                    errors.append(f"[{label}] {fp}: missing 'minecraft:color_grading_settings'")
                    continue
                ident = obj.get("description", {}).get("identifier", "")
                if ":" not in ident:
                    errors.append(f"[{label}] {fp}: identifier '{ident}' missing namespace")
                elif collect_ids:
                    defined_ids["color_grading"].add(ident)
                tm = obj.get("tone_mapping", {})
                if "operator" in tm:
                    op = tm["operator"]
                    if op not in VALID_TONEMAPPERS:
                        errors.append(f"[{label}] {fp}: invalid tone_mapping.operator {op!r}")
                    operators.add(op)
                cg = obj.get("color_grading", {})
                hi = cg.get("highlights", {})
                sh = cg.get("shadows", {})
                if hi.get("enabled") and sh.get("enabled") and hi.get("highlightsMin") == sh.get("shadowsMax"):
                    errors.append(f"[{label}] {fp}: highlightsMin cannot equal shadowsMax")
            if len(operators) > 1:
                errors.append(f"[{label}] color_grading/*.json uses multiple tone_mapping operators ({operators}) — cannot blend across biomes!")

        # Water (STRICTLY NO sampleWidth!)
        w_dir = root / "water"
        if w_dir.is_dir():
            wave_enabled_vals = set()
            caustic_cfgs = set()
            for fp in sorted(w_dir.glob("*.json")):
                raw_txt = fp.read_text(encoding="utf-8", errors="replace")
                if "sampleWidth" in raw_txt:
                    errors.append(f"[{label}] {fp}: FORBIDDEN 'sampleWidth' found (removed in Bedrock 1.21.120!)")
                d, je = load_json_strict(fp)
                if je or not isinstance(d, dict):
                    errors.append(f"[{label}] {fp}: {je}")
                    continue
                if d.get("format_version") != "1.21.120":
                    errors.append(f"[{label}] {fp}: format_version={d.get('format_version')!r}, expected '1.21.120'")
                obj = d.get("minecraft:water_settings")
                if not isinstance(obj, dict):
                    errors.append(f"[{label}] {fp}: missing 'minecraft:water_settings'")
                    continue
                if "biome_water_color_contribution" in obj:
                    errors.append(f"[{label}] {fp}: 'biome_water_color_contribution' requires 1.26.0, incompatible with min_engine_version 1.21.120")
                ident = obj.get("description", {}).get("identifier", "")
                if ":" not in ident:
                    errors.append(f"[{label}] {fp}: identifier '{ident}' missing namespace")
                elif collect_ids:
                    defined_ids["water"].add(ident)
                waves = obj.get("waves", {})
                if "enabled" in waves:
                    wave_enabled_vals.add(waves["enabled"])
                caust = obj.get("caustics", {})
                if caust:
                    caustic_cfgs.add(json.dumps(caust, sort_keys=True))
                    ctex = caust.get("texture")
                    if ctex:
                        if ctex not in textures_list_set:
                            errors.append(f"[{label}] {fp}: caustics.texture '{ctex}' not declared in textures/textures_list.json")
                        img, _ = find_image_in_dir(pack_dir / ctex)
                        if img is None:
                            errors.append(f"[{label}] {fp}: caustics.texture '{ctex}' missing on disk")
            if len(wave_enabled_vals) > 1:
                errors.append(f"[{label}] water/*.json has mixed waves.enabled ({wave_enabled_vals}) — cannot blend across biomes!")
            if len(caustic_cfgs) > 1:
                errors.append(f"[{label}] water/*.json has differing caustics configs across biomes — caustics cannot blend across biomes!")

        # Fogs
        f_dir = root / "fogs"
        if f_dir.is_dir():
            for fp in sorted(f_dir.glob("*.json")):
                d, je = load_json_strict(fp)
                if je or not isinstance(d, dict):
                    errors.append(f"[{label}] {fp}: {je}")
                    continue
                obj = d.get("minecraft:fog_settings")
                if not isinstance(obj, dict):
                    errors.append(f"[{label}] {fp}: missing 'minecraft:fog_settings'")
                    continue
                ident = obj.get("description", {}).get("identifier", "")
                if ":" not in ident:
                    errors.append(f"[{label}] {fp}: identifier '{ident}' missing namespace")
                elif collect_ids:
                    defined_ids["fog"].add(ident)
                vol = obj.get("volumetric", {})
                for med, dens in vol.get("density", {}).items():
                    if isinstance(dens, dict) and dens.get("uniform") is True:
                        if "zero_density_height" in dens or "max_density_height" in dens:
                            errors.append(f"[{label}] {fp}: volumetric.density.{med} sets uniform=true AND height fields (mutually exclusive)")
                for med, hg in vol.get("henyey_greenstein_g", {}).items():
                    gval = hg.get("henyey_greenstein_g") if isinstance(hg, dict) else None
                    if gval is not None and not (-1.0 <= gval <= 1.0):
                        errors.append(f"[{label}] {fp}: henyey_greenstein_g.{med}={gval} out of [-1.0, 1.0]")

        # PBR fallback
        pbr_p = root / "pbr" / "global.json"
        if pbr_p.exists():
            d, je = load_json_strict(pbr_p)
            if je or not isinstance(d, dict):
                errors.append(f"[{label}] {pbr_p}: {je}")
            else:
                obj = d.get("minecraft:pbr_fallback_settings")
                if not isinstance(obj, dict):
                    errors.append(f"[{label}] {pbr_p}: missing 'minecraft:pbr_fallback_settings'")

        # Shadows
        sh_p = root / "shadows" / "global.json"
        if sh_p.exists():
            d, je = load_json_strict(sh_p)
            if je or not isinstance(d, dict):
                errors.append(f"[{label}] {sh_p}: {je}")
            else:
                ss = d.get("minecraft:shadow_settings", {})
                if ss.get("shadow_style") not in ("soft_shadows", "blocky_shadows"):
                    errors.append(f"[{label}] {sh_p}: invalid shadow_style {ss.get('shadow_style')!r}")

        # Cubemaps (optional)
        cm_dir = root / "cubemaps"
        if cm_dir.is_dir():
            for fp in sorted(cm_dir.glob("*.json")):
                d, je = load_json_strict(fp)
                if je or not isinstance(d, dict):
                    errors.append(f"[{label}] {fp}: {je}")
                    continue
                obj = d.get("minecraft:cubemap_settings")
                if not isinstance(obj, dict):
                    errors.append(f"[{label}] {fp}: missing 'minecraft:cubemap_settings'")
                elif collect_ids:
                    defined_ids["cubemap"].add(obj.get("description", {}).get("identifier", ""))

    # Root must have all core VV directories/files
    for req_file in ("atmospherics/atmospherics.json", "lighting/global.json", "local_lighting/local_lighting.json",
                     "color_grading/color_grading.json", "water/water.json", "pbr/global.json", "shadows/global.json"):
        if not (pack_dir / req_file).exists():
            errors.append(f"Missing required Vibrant Visuals config: {pack_dir / req_file}")

    audit_vv_root(pack_dir, "root", collect_ids=True)
    for sp in ("ultra", "vibrant", "performance"):
        sp_dir = pack_dir / "subpacks" / sp
        if sp_dir.is_dir():
            audit_vv_root(sp_dir, f"subpacks/{sp}", collect_ids=False)

    # 4. Validate ALL 90 client_biome.json files and cross-reference EVERY identifier!
    expected_biomes = inventory["workers"]["environment_and_biomes"]["biomes"]
    biomes_ok = 0
    for b in expected_biomes:
        bp = pack_dir / b["file"]
        if not bp.exists():
            errors.append(f"Missing client biome: {bp}")
            continue
        d, je = load_json_strict(bp)
        if je or not isinstance(d, dict):
            errors.append(f"{bp}: {je}")
            continue
        if d.get("format_version") != "1.21.120":
            errors.append(f"{bp}: format_version={d.get('format_version')!r}, expected '1.21.120'")
        cb = d.get("minecraft:client_biome", {})
        if cb.get("description", {}).get("identifier") != b["identifier"]:
            errors.append(f"{bp}: identifier mismatch ({cb.get('description', {}).get('identifier')} != {b['identifier']})")
        comps = cb.get("components", {})

        # Verify every VV component resolves to an identifier defined in OUR pack!
        ref_checks = [
            ("minecraft:atmosphere_identifier", "atmosphere_identifier", "atmosphere"),
            ("minecraft:lighting_identifier", "lighting_identifier", "lighting"),
            ("minecraft:color_grading_identifier", "color_grading_identifier", "color_grading"),
            ("minecraft:water_identifier", "water_identifier", "water"),
            ("minecraft:fog_appearance", "fog_identifier", "fog"),
        ]
        for comp_k, field_k, pool_k in ref_checks:
            if comp_k not in comps:
                errors.append(f"{bp}: missing component '{comp_k}'")
            else:
                val = comps[comp_k].get(field_k, "")
                if val not in defined_ids[pool_k]:
                    errors.append(
                        f"{bp}: {comp_k}.{field_k}='{val}' does NOT resolve to any defined {pool_k} JSON in pack!"
                    )

        # Verify no cubemap_identifier on 1.21.120 client_biome
        if "minecraft:cubemap_identifier" in comps:
            errors.append(f"{bp}: minecraft:cubemap_identifier requires format_version >= 1.21.130 (conflicts with 1.21.120)")

        # Verify vanilla sounds/music/foliage preserved
        for keep_k in ("minecraft:ambient_sounds", "minecraft:biome_music"):
            if keep_k in b.get("preserve_vanilla_components", {}) and keep_k not in comps:
                warnings.append(f"{bp}: dropped vanilla '{keep_k}' component")

        biomes_ok += 1

    # 5. Validate flipbook_textures.json across tiers
    for tier in ("ultra", "vibrant", "performance"):
        tier_root = resolve_tier_root(pack_dir, tier)
        fb_path = tier_root / "textures" / "flipbook_textures.json"
        if tier == "ultra" and not fb_path.exists():
            errors.append(f"Missing root {fb_path}")
            continue
        if not fb_path.exists():
            # vibrant may inherit root flipbook_textures.json if frame counts match; performance has fewer frames!
            if tier == "performance":
                errors.append(f"Missing {fb_path} (performance subpack reduces 16-frame strips to 8 frames)")
            continue
        fb_data, je = load_json_strict(fb_path)
        if je or not isinstance(fb_data, list):
            errors.append(f"[{tier}] {fb_path}: {je or 'must be JSON array'}")
            continue
        # Verify our 36 animated flipbooks are listed and frame indices are in-bounds
        fb_map = defaultdict(list)
        for item in fb_data:
            if isinstance(item, dict) and "flipbook_texture" in item:
                fb_map[item["flipbook_texture"]].append(item)
        for af in inventory["workers"]["animated_flipbooks"]:
            tex = af["pack_path"]
            if tex not in fb_map:
                errors.append(f"[{tier}] {fb_path}: missing animated flipbook entry for '{tex}'")
                continue
            img_p, _ = find_image_in_dir(tier_root / tex)
            if img_p is None and tier != "ultra":
                img_p, _ = find_image_in_dir(pack_dir / tex)
            if img_p is not None:
                with Image.open(img_p) as im:
                    w, h = im.size
                n_frames = h // w if w > 0 else 0
                for ent in fb_map[tex]:
                    if "frames" in ent:
                        if any(idx < 0 or idx >= n_frames for idx in ent["frames"]):
                            errors.append(
                                f"[{tier}] {fb_path}: '{tex}' frames index out of range [0, {n_frames-1}] (max={max(ent['frames'])})"
                            )

    stats.update({
        "defined_identifiers": {k: len(v) for k, v in defined_ids.items()},
        "client_biomes_verified": biomes_ok,
        "client_biomes_expected": len(expected_biomes),
    })
    return {"errors": errors, "warnings": warnings, "stats": stats}


def run_category_audit(pack_dir: Path, inventory: Dict[str, Any], category: str, workers: int = 4) -> Dict[str, Any]:
    t0 = time.time()
    if category == "vibrant_visuals":
        res = validate_vibrant_visuals_and_manifest(pack_dir, inventory)
        res["elapsed_s"] = round(time.time() - t0, 2)
        return res

    payload = inventory["workers"][category]
    entries = payload["textures"] + payload["custom_vv_textures"] if isinstance(payload, dict) else payload

    all_errors: List[str] = []
    all_warnings: List[str] = []
    tiers_checked_total = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(validate_single_texture_entry, pack_dir, category, e) for e in entries]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            tiers_checked_total += r["tiers_checked"]
            all_errors.extend(r["errors"])
            all_warnings.extend(r["warnings"])

    all_errors.sort()
    all_warnings.sort()
    return {
        "entries_expected": len(entries),
        "tier_files_checked": tiers_checked_total,
        "errors": all_errors,
        "warnings": all_warnings,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Vibrant Ultra Bedrock Resource Pack QA Validator")
    parser.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--category",
        type=str,
        choices=[
            "blocks_natural_ores",
            "blocks_wood_plants",
            "blocks_building_nether_end",
            "animated_flipbooks",
            "mobs_passive",
            "mobs_hostile",
            "environment_and_biomes",
            "vibrant_visuals",
        ],
    )
    parser.add_argument("--all", action="store_true", help="Run full end-to-end audit and write validation_report.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-print", type=int, default=40)
    args = parser.parse_args()

    if not args.all and not args.category:
        parser.error("Specify either --category <name> or --all")

    with open(INVENTORY_PATH, "r", encoding="utf-8") as f:
        inventory = json.load(f)

    cats = (
        [
            "blocks_natural_ores",
            "blocks_wood_plants",
            "blocks_building_nether_end",
            "animated_flipbooks",
            "mobs_passive",
            "mobs_hostile",
            "environment_and_biomes",
            "vibrant_visuals",
        ]
        if args.all
        else [args.category]
    )

    t_start = time.time()
    report: Dict[str, Any] = {
        "pack_dir": str(args.pack_dir),
        "inventory_path": str(INVENTORY_PATH),
        "categories": {},
    }
    total_errors = 0
    total_warnings = 0

    for cat in cats:
        res = run_category_audit(args.pack_dir, inventory, cat, workers=args.workers)
        n_err = len(res["errors"])
        n_warn = len(res["warnings"])
        total_errors += n_err
        total_warnings += n_warn
        status = "PASS" if n_err == 0 else "FAIL"
        extra = (
            f"biomes={res['stats']['client_biomes_verified']}/{res['stats']['client_biomes_expected']}, forbidden={res['stats']['forbidden_shader_files']}"
            if cat == "vibrant_visuals"
            else f"entries={res['entries_expected']}, tier_files={res['tier_files_checked']}"
        )
        print(f"[{status}] {cat:28s} | {extra} | errors={n_err} warnings={n_warn} ({res['elapsed_s']}s)")
        for e in res["errors"][: args.max_print]:
            print(f"   ERR:  {e}")
        if n_err > args.max_print:
            print(f"   ... ({n_err - args.max_print} more errors)")
        for w in res["warnings"][: min(10, args.max_print)]:
            print(f"   WARN: {w}")
        report["categories"][cat] = {
            "status": status,
            "error_count": n_err,
            "warning_count": n_warn,
            **res,
        }

    report["summary"] = {
        "overall_status": "PASS" if total_errors == 0 else "FAIL",
        "total_errors": total_errors,
        "total_warnings": total_warnings,
        "total_elapsed_s": round(time.time() - t_start, 2),
    }

    if args.all:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport written to {args.report}")

    print(f"\nOVERALL: {report['summary']['overall_status']} (errors={total_errors}, warnings={total_warnings}, time={report['summary']['total_elapsed_s']}s)")
    sys.exit(0 if total_errors == 0 else 1)


if __name__ == "__main__":
    main()
