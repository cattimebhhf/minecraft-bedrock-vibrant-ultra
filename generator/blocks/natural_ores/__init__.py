"""
generator.blocks.natural_ores - Complete 123-texture PBR generator package for
Minecraft Bedrock "Vibrant Ultra" Resource Pack (`blocks_natural_ores`).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from generator.core import ExportConfig, PBRMaterial, write_texture_set

from .common import INVENTORY_PATH, PACK_ROOT
from . import ores_metals, sand_sandstone, snow_ice_sculk, soil_grass, stone_cave

ALL_GENERATORS: Dict[str, Callable[[int], PBRMaterial]] = {}
for _mod in (soil_grass, sand_sandstone, stone_cave, snow_ice_sculk, ores_metals):
    for _k, _fn in _mod.GENERATORS.items():
        if _k in ALL_GENERATORS:
            raise RuntimeError(f"Duplicate generator key: {_k}")
        ALL_GENERATORS[_k] = _fn


def load_inventory_entries() -> List[Dict[str, object]]:
    """Load the canonical 123 `blocks_natural_ores` entries from vanilla_inventory.json."""
    with open(INVENTORY_PATH, "r", encoding="utf-8") as f:
        inv = json.load(f)
    entries = inv["workers"]["blocks_natural_ores"]
    if len(entries) != 123:
        raise RuntimeError(f"Expected 123 blocks_natural_ores entries, got {len(entries)}")
    return entries


def verify_registry_against_inventory() -> List[Dict[str, object]]:
    """Verify exact 1-to-1 coverage of all 123 inventory texture IDs."""
    entries = load_inventory_entries()
    inv_ids = {e["id"] for e in entries}
    reg_ids = set(ALL_GENERATORS.keys())
    missing = sorted(inv_ids - reg_ids)
    extra = sorted(reg_ids - inv_ids)
    if missing or extra:
        raise RuntimeError(f"Registry mismatch! missing={missing}, extra={extra}")
    return entries


def _check_material_sanity(entry: Dict[str, object], mat: PBRMaterial, expected_size: int) -> None:
    """Assert strict physical, format, NaN, tint, alpha, and PBR invariants."""
    eid = str(entry["id"])
    if mat.shape != (expected_size, expected_size):
        raise ValueError(f"{eid}: shape {mat.shape} != {(expected_size, expected_size)}")

    for ch_name, arr in (
        ("height", mat.height),
        ("metallic", mat.metallic),
        ("emissive", mat.emissive),
        ("roughness", mat.roughness),
        ("subsurface", mat.subsurface),
    ):
        if arr is not None:
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{eid}: NaN/Inf detected in {ch_name}")

    pbr_mode = entry.get("pbr_mode", "mer")
    if pbr_mode == "mers" and not mat.has_subsurface:
        raise ValueError(f"{eid}: inventory specifies pbr_mode='mers' but material has no subsurface")
    if pbr_mode == "mer" and mat.has_subsurface:
        raise ValueError(f"{eid}: inventory specifies pbr_mode='mer' but material has subsurface")

    tint_mode = entry.get("tint_mode", "none")
    alpha_mode = entry.get("alpha_mode", "opaque")
    if tint_mode == "grayscale_biome":
        rgb = mat.albedo[..., :3].astype(np.float32)
        spread = float(np.mean(rgb.max(axis=2) - rgb.min(axis=2)))
        if spread > 2.0:
            raise ValueError(f"{eid}: grayscale_biome RGB spread {spread:.2f} > 2.0")
    elif tint_mode == "overlay_alpha_mask":
        if not mat.has_alpha:
            raise ValueError(f"{eid}: overlay_alpha_mask requires RGBA")
        a = mat.albedo[..., 3]
        rgb = mat.albedo[..., :3].astype(np.float32)
        a0 = a == 0
        a255 = a == 255
        if not np.any(a0) or not np.any(a255):
            raise ValueError(f"{eid}: overlay_alpha_mask missing alpha=0 or alpha=255 region")
        if float(rgb[a0].mean()) < 30.0:
            raise ValueError(f"{eid}: overlay_alpha_mask alpha=0 dirt RGB stripped!")
        spread = float(np.mean(rgb[a255].max(axis=1) - rgb[a255].min(axis=1)))
        if spread > 2.0:
            raise ValueError(f"{eid}: overlay_alpha_mask overhang spread {spread:.2f} > 2.0")
    elif alpha_mode in ("cutout", "translucent"):
        if not mat.has_alpha or int(mat.albedo[..., 3].min()) >= 250:
            raise ValueError(f"{eid}: alpha_mode={alpha_mode} requires transparency")


def generate_all(
    pack_root: Path = PACK_ROOT,
    size: int = 1028,
    only_ids: Optional[Sequence[str]] = None,
    compress_level: int = 6,
    verbose: bool = True,
) -> Tuple[int, float]:
    """
    Generate and export all 123 (or selected subset) `blocks_natural_ores` texture sets
    across Ultra master (root), Vibrant (256x256), and Performance (128x128).
    """
    entries = verify_registry_against_inventory()
    if only_ids:
        wanted = set(only_ids)
        entries = [e for e in entries if e["id"] in wanted]
        if not entries:
            raise ValueError(f"No matching entries found for only_ids={sorted(wanted)}")

    cfg = ExportConfig.default(pack_root=pack_root, compress_level=compress_level)
    t_start = time.perf_counter()

    for idx, entry in enumerate(entries, start=1):
        eid = str(entry["id"])
        pack_path = str(entry["pack_path"])
        target_w, target_h = entry["target_sizes"]["ultra"]
        tex_size = size if size != 1028 else int(target_w)
        if size == 1028 and (target_w != 1028 or target_h != 1028):
            raise ValueError(f"{eid}: unexpected target_sizes.ultra={(target_w, target_h)}")

        t0 = time.perf_counter()
        mat = ALL_GENERATORS[eid](tex_size)
        _check_material_sanity(entry, mat, tex_size)

        rel_p = Path(pack_path)
        out_dir = pack_root / rel_p.parent
        base_name = rel_p.name

        write_texture_set(
            out_dir=out_dir,
            base_name=base_name,
            material=mat,
            config=cfg,
            write_subpacks=True,
            write_normal=bool(entry.get("needs_normal", True)),
            parallel_io=True,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        if verbose and (idx <= 5 or idx % 10 == 0 or idx == len(entries)):
            print(f"[{idx:3d}/{len(entries)}] {eid:38s} ({tex_size}x{tex_size}, {entry['pbr_mode']}) -> {dt:.0f} ms", flush=True)

    total_s = time.perf_counter() - t_start
    if verbose:
        print(f"\nCompleted {len(entries)}/123 blocks_natural_ores texture sets in {total_s:.1f}s ({total_s / max(1, len(entries)) * 1000:.0f} ms/tex).", flush=True)
    return len(entries), total_s


__all__ = [
    "ALL_GENERATORS",
    "load_inventory_entries",
    "verify_registry_against_inventory",
    "generate_all",
]
