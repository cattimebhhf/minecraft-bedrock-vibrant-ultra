#!/usr/bin/env python3
"""
building_nether_end.py - Complete PBR Texture Generator for all 313
`blocks_building_nether_end` textures (including 5 World Chest entities) in
the Minecraft Bedrock "Vibrant Ultra" Resource Pack.

Generates:
  - Root Ultra Master (`1028x1028` square blocks; `1028x514` double chests)
    with Albedo + MER/MERS + DirectX `-Y` Normal + `.texture_set.json` (1.21.30)
  - `subpacks/vibrant/` (`256x256` / `256x128`) with full PBR + re-normalized normal
  - `subpacks/performance/` (`128x128` / `128x64`) with Albedo + MER/MERS (NO normal)

Usage:
  OMP_NUM_THREADS=2 PYTHONPATH=/home/antigravity/vibrant_ultra_pack \\
      python3 generator/blocks/building_nether_end.py [--only ID ...] [--verify-only]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import types
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from generator.core import HAS_FASTNOISE, PBRMaterial


# Load sibling helper modules under `generator/blocks/building_nether_end/` cleanly
# without letting a package directory shadow `generator.blocks.building_nether_end`.
def _load_helpers():
    helper_dir = Path(__file__).resolve().with_name("building_nether_end")
    pkg_name = "_bne_helpers"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(helper_dir)]
        sys.modules[pkg_name] = pkg

    loaded = {}
    for mod_name in (
        "common",
        "masonry_colors",
        "copper_precious",
        "utility_workstations",
        "utility_misc_redstone",
        "nether_end",
    ):
        full = f"{pkg_name}.{mod_name}"
        if full in sys.modules:
            loaded[mod_name] = sys.modules[full]
            continue
        spec = importlib.util.spec_from_file_location(full, helper_dir / f"{mod_name}.py")
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load helper module {mod_name}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        loaded[mod_name] = mod
    return loaded


_HELPERS = _load_helpers()
_COMMON = _HELPERS["common"]


def build_full_registry() -> Dict[str, Callable]:
    """Assemble the complete 313-texture generator dispatch table."""
    reg: Dict[str, Callable] = {}
    for mod_key, fn_name in (
        ("masonry_colors", "build_masonry_colors_registry"),
        ("copper_precious", "build_copper_precious_registry"),
        ("utility_workstations", "build_utility_workstations_registry"),
        ("utility_misc_redstone", "build_utility_misc_redstone_registry"),
        ("nether_end", "build_nether_end_registry"),
    ):
        sub = getattr(_HELPERS[mod_key], fn_name)()
        overlap = set(reg).intersection(sub)
        if overlap:
            raise RuntimeError(f"Duplicate generator keys in {mod_key}: {sorted(overlap)}")
        reg.update(sub)
    return reg


def load_inventory_items() -> List[Dict[str, object]]:
    with open(_COMMON.INVENTORY_PATH, "r", encoding="utf-8") as f:
        inv = json.load(f)
    return list(inv["workers"]["blocks_building_nether_end"])


def synthesize_item(item: Dict[str, object], registry: Dict[str, Callable]) -> PBRMaterial:
    tex_id = str(item["id"])
    if tex_id not in registry:
        raise KeyError(f"Missing generator for inventory texture: {tex_id}")
    tw, th = item["target_sizes"]["ultra"]  # [W, H]
    fn = registry[tex_id]
    if tex_id.startswith("entity/chest/"):
        return fn((th, tw))
    if tw != th:
        return fn((th, tw))
    return fn(tw)


def verify_outputs(items: List[Dict[str, object]], pack_root: Path = _COMMON.PACK_ROOT) -> Tuple[int, List[str]]:
    """Comprehensive verification of all 313 texture sets across Ultra, Vibrant, and Performance."""
    errors: List[str] = []
    checked = 0

    for item in items:
        tex_id = str(item["id"])
        pack_rel = Path(str(item["pack_path"]))
        sub_dir = pack_rel.parent
        base_name = pack_rel.name
        is_mers = (item["pbr_mode"] == "mers")
        mer_key = "metalness_emissive_roughness_subsurface" if is_mers else "metalness_emissive_roughness"
        mer_stem = f"{base_name}{'_mers' if is_mers else '_mer'}"
        alpha_mode = str(item["alpha_mode"])

        profiles = [
            ("ultra", pack_root / sub_dir, item["target_sizes"]["ultra"], True),
            ("vibrant", pack_root / "subpacks" / "vibrant" / sub_dir, item["target_sizes"]["vibrant"], True),
            ("performance", pack_root / "subpacks" / "performance" / sub_dir, item["target_sizes"]["performance"], False),
        ]

        for prof_name, pdir, (exp_w, exp_h), expect_normal in profiles:
            ts_path = pdir / f"{base_name}.texture_set.json"
            alb_path = pdir / f"{base_name}.png"
            mer_path = pdir / f"{mer_stem}.png"
            nrm_path = pdir / f"{base_name}_normal.png"

            if not ts_path.exists():
                errors.append(f"[{prof_name}] {tex_id}: missing {ts_path.name}")
                continue
            try:
                ts = json.loads(ts_path.read_text(encoding="utf-8"))
                mts = ts["minecraft:texture_set"]
                if ts.get("format_version") != "1.21.30":
                    errors.append(f"[{prof_name}] {tex_id}: bad format_version {ts.get('format_version')}")
                if mts.get("color") != base_name:
                    errors.append(f"[{prof_name}] {tex_id}: color mismatch")
                if mer_key not in mts:
                    errors.append(f"[{prof_name}] {tex_id}: missing {mer_key}")
                if expect_normal and mts.get("normal") != f"{base_name}_normal":
                    errors.append(f"[{prof_name}] {tex_id}: missing normal key")
                if not expect_normal and "normal" in mts:
                    errors.append(f"[{prof_name}] {tex_id}: performance must omit normal key")
            except Exception as exc:
                errors.append(f"[{prof_name}] {tex_id}: invalid JSON ({exc})")
                continue

            if not alb_path.exists():
                errors.append(f"[{prof_name}] {tex_id}: missing {alb_path.name}")
                continue
            with Image.open(alb_path) as im:
                if im.size != (exp_w, exp_h):
                    errors.append(f"[{prof_name}] {tex_id}: albedo size {im.size} != {(exp_w, exp_h)}")
                if alpha_mode in ("cutout", "translucent") and im.mode != "RGBA":
                    errors.append(f"[{prof_name}] {tex_id}: expected RGBA for {alpha_mode}, got {im.mode}")

            if not mer_path.exists():
                errors.append(f"[{prof_name}] {tex_id}: missing {mer_path.name}")
            else:
                with Image.open(mer_path) as mim:
                    if mim.size != (exp_w, exp_h):
                        errors.append(f"[{prof_name}] {tex_id}: MER size {mim.size} != {(exp_w, exp_h)}")
                    if is_mers and mim.mode != "RGBA":
                        errors.append(f"[{prof_name}] {tex_id}: MERS must be RGBA, got {mim.mode}")
                    arr = np.asarray(mim)
                    if is_mers:
                        # Check MERS mutual exclusion & non-wiped roughness
                        if np.any((arr[..., 0] > 0) & (arr[..., 3] > 0)):
                            errors.append(f"[{prof_name}] {tex_id}: MERS M & S overlap!")
                    if float(arr[..., 2].max()) == 0:
                        errors.append(f"[{prof_name}] {tex_id}: Roughness channel wiped to 0!")
                    if item.get("emissive") and prof_name == "ultra" and int(arr[..., 1].max()) < 15:
                        errors.append(f"[{prof_name}] {tex_id}: emissive=True but max G={int(arr[..., 1].max())}")

            if expect_normal:
                if not nrm_path.exists():
                    errors.append(f"[{prof_name}] {tex_id}: missing {nrm_path.name}")
                else:
                    with Image.open(nrm_path) as nim:
                        if nim.size != (exp_w, exp_h):
                            errors.append(f"[{prof_name}] {tex_id}: normal size {nim.size} != {(exp_w, exp_h)}")
                        if nim.mode != "RGB":
                            errors.append(f"[{prof_name}] {tex_id}: normal must be RGB, got {nim.mode}")
            else:
                if nrm_path.exists():
                    errors.append(f"[{prof_name}] {tex_id}: performance should not contain {nrm_path.name}")

        checked += 1

    return checked, errors


def generate_all(
    only_ids: Optional[List[str]] = None,
    compress_level: int = 6,
    skip_existing: bool = False,
) -> int:
    items = load_inventory_items()
    registry = build_full_registry()

    inv_ids = {str(it["id"]) for it in items}
    reg_ids = set(registry.keys())
    if inv_ids != reg_ids:
        missing = sorted(inv_ids - reg_ids)
        extra = sorted(reg_ids - inv_ids)
        raise RuntimeError(f"Registry mismatch! missing={missing[:10]} ({len(missing)}), extra={extra[:10]} ({len(extra)})")

    if only_ids:
        wanted = set(only_ids)
        items = [it for it in items if str(it["id"]) in wanted]
        if not items:
            raise ValueError(f"No matching texture IDs found for {only_ids}")

    print(f"[building_nether_end] HAS_FASTNOISE={HAS_FASTNOISE} | generating {len(items)} texture sets -> {_COMMON.PACK_ROOT}", flush=True)
    t_start = time.time()

    for idx, item in enumerate(items, start=1):
        tex_id = str(item["id"])
        if skip_existing:
            pack_rel = Path(str(item["pack_path"]))
            perf_ts = _COMMON.PACK_ROOT / "subpacks" / "performance" / pack_rel.parent / f"{pack_rel.name}.texture_set.json"
            ultra_ts = _COMMON.PACK_ROOT / pack_rel.parent / f"{pack_rel.name}.texture_set.json"
            if perf_ts.exists() and ultra_ts.exists():
                continue

        mat = synthesize_item(item, registry)
        _COMMON.export_inventory_item(item, mat, pack_root=_COMMON.PACK_ROOT, compress_level=compress_level)

        if idx % 25 == 0 or idx == len(items):
            elapsed = time.time() - t_start
            rate = idx / max(elapsed, 1e-3)
            eta = (len(items) - idx) / max(rate, 1e-3)
            print(f"  [{idx:3d}/{len(items)}] {tex_id:38s} | {elapsed:5.1f}s elapsed | {rate:.2f} tex/s | ETA {eta:4.1f}s", flush=True)

    total_time = time.time() - t_start
    print(f"[building_nether_end] Finished {len(items)} texture sets in {total_time:.1f}s.", flush=True)
    return len(items)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 313 blocks_building_nether_end PBR texture sets.")
    parser.add_argument("--only", nargs="*", help="Generate only the specified texture IDs.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already exported texture sets.")
    parser.add_argument("--compress-level", type=int, default=6, help="PNG compression level (default: 6).")
    parser.add_argument("--verify-only", action="store_true", help="Run self-verification without regenerating.")
    args = parser.parse_args()

    items = load_inventory_items()
    if not args.verify_only:
        generate_all(only_ids=args.only, compress_level=args.compress_level, skip_existing=args.skip_existing)

    target_items = items if not args.only else [it for it in items if str(it["id"]) in set(args.only)]
    checked, errors = verify_outputs(target_items)
    print(f"[verify] Checked {checked}/{len(target_items)} texture sets: {len(errors)} errors.", flush=True)
    if errors:
        for e in errors[:25]:
            print(f"  ERROR: {e}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
