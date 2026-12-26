#!/usr/bin/env python3
"""
wood_plants.py - Master generator for ALL 249 `blocks_wood_plants` PBR texture sets
in the Minecraft Bedrock "Vibrant Ultra" Resource Pack.

Generates:
  - Root Ultra master: 1028 x 1028 (Albedo + MER/MERS + DirectX Normal + .texture_set.json)
  - subpacks/vibrant/:  256 x 256  (Albedo + MER/MERS + re-normalized Normal + .texture_set.json)
  - subpacks/performance/: 128 x 128 (Albedo + MER/MERS, omits Normal + .texture_set.json)

Usage:
  OMP_NUM_THREADS=2 PYTHONPATH=/home/antigravity/vibrant_ultra_pack \\
      python3 /home/antigravity/vibrant_ultra_pack/generator/blocks/wood_plants.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from generator.core import pbr
from generator.blocks.wood_plants import botanical, foliage, palettes, wood

PROJECT_ROOT = Path("/home/antigravity/vibrant_ultra_pack")
INVENTORY_PATH = PROJECT_ROOT / "ref" / "vanilla_inventory.json"
VANILLA_RP_ROOT = PROJECT_ROOT / "ref" / "bedrock-samples" / "resource_pack"
PACK_ROOT = PROJECT_ROOT / "pack"

_SPECIES_MAP = {
    "wood_oak": "oak",
    "wood_spruce": "spruce",
    "wood_birch": "birch",
    "wood_jungle": "jungle",
    "wood_acacia": "acacia",
    "wood_dark_oak": "dark_oak",
    "wood_mangrove": "mangrove",
    "wood_cherry": "cherry",
    "wood_pale_oak": "pale_oak",
    "wood_bamboo": "bamboo",
    "wood_crimson": "crimson",
    "wood_warped": "warped",
}


def synthesize_entry(entry: Dict[str, Any], size: int = 1028) -> pbr.PBRMaterial:
    """Dispatch a single `blocks_wood_plants` inventory entry to its specialized PBR generator."""
    asset_id: str = entry["id"]
    cat: str = entry["category"]
    mcls: str = entry["material_class"]
    pbr_mode: str = entry["pbr_mode"]
    grayscale_biome: bool = entry["tint_mode"] == "grayscale_biome"
    alpha_mode: str = entry["alpha_mode"]
    is_emissive: bool = bool(entry["emissive"])
    vanilla_path: Path = VANILLA_RP_ROOT / entry["vanilla_file"]
    seed: int = palettes.seed_from_name(asset_id)

    mat: Optional[pbr.PBRMaterial] = None

    # ---- 1. ALL 12 WOOD FAMILIES ----
    if cat in _SPECIES_MAP:
        sp = _SPECIES_MAP[cat]

        if mcls.startswith("bark_"):
            mat = wood.make_bark(sp, size=size, seed=seed)
        elif mcls.startswith("log_top_") or mcls.startswith("fungus_stem_top_"):
            mat = wood.make_log_top(sp, size=size, seed=seed, stripped=False)
        elif mcls.startswith("stripped_wood_top_"):
            mat = wood.make_log_top(sp, size=size, seed=seed, stripped=True)
        elif mcls.startswith("stripped_wood_"):
            mat = wood.make_stripped_wood(sp, size=size, seed=seed)
        elif mcls.startswith("planks_"):
            mat = wood.make_planks(sp, size=size, seed=seed)
        elif mcls == "bamboo_block":
            mat = wood.make_bamboo_block(stripped=False, size=size, seed=seed)
        elif mcls == "stripped_bamboo":
            mat = wood.make_bamboo_block(stripped=True, size=size, seed=seed)
        elif mcls == "bamboo_block_top":
            mat = wood.make_bamboo_block_top(stripped=False, size=size, seed=seed)
        elif mcls == "stripped_bamboo_top":
            mat = wood.make_bamboo_block_top(stripped=True, size=size, seed=seed)
        elif mcls == "mosaic_bamboo":
            mat = wood.make_bamboo_mosaic(size=size, seed=seed)
        elif mcls == "bamboo_stalk":
            mat = foliage.make_bamboo_stem(vanilla_path, size=size, seed=seed)
        elif mcls.startswith("door_"):
            mat = wood.make_door_or_trapdoor(sp, vanilla_path, size=size, seed=seed, is_trapdoor=False)
        elif mcls.startswith("trapdoor_"):
            mat = wood.make_door_or_trapdoor(sp, vanilla_path, size=size, seed=seed, is_trapdoor=True)
        elif mcls == "roots_mangrove":
            mat = wood.make_mangrove_roots(vanilla_path, size=size, seed=seed, is_top=asset_id.endswith("_top"))
        elif mcls.startswith("leaves_"):
            if sp == "bamboo":
                # bamboo_leaf, bamboo_singleleaf, bamboo_small_leaf are slender leaf cutout sprites!
                mat = botanical.make_botanical_sprite(
                    asset_id=asset_id, category="foliage", vanilla_path=vanilla_path,
                    size=size, seed=seed, grayscale_biome=grayscale_biome, is_emissive=is_emissive,
                )
            else:
                mat = foliage.make_leaves(
                    species=sp, size=size, seed=seed,
                    grayscale_biome=grayscale_biome,
                    opaque=(alpha_mode == "opaque"),
                    flowering=False,
                )
        elif mcls.startswith("sapling_"):
            mat = botanical.make_botanical_sprite(
                asset_id=asset_id, category="saplings", vanilla_path=vanilla_path,
                size=size, seed=seed, grayscale_biome=grayscale_biome, is_emissive=is_emissive,
            )

    # ---- 2. FOLIAGE (MOSS, AZALEA, DRIPLEAF, WEB, GRASSES, FERNS, VINES, ETC.) ----
    elif cat == "foliage":
        if asset_id == "moss_block":
            mat = foliage.make_moss_block(pale=False, size=size, seed=seed)
        elif asset_id == "pale_moss_block":
            mat = foliage.make_moss_block(pale=True, size=size, seed=seed)
        elif asset_id == "azalea_leaves":
            mat = foliage.make_leaves("azalea", size=size, seed=seed, grayscale_biome=False, opaque=False, flowering=False)
        elif asset_id == "azalea_leaves_flowers":
            mat = foliage.make_leaves("azalea", size=size, seed=seed, grayscale_biome=False, opaque=False, flowering=True)
        elif asset_id == "azalea_top":
            mat = foliage.make_azalea_bush(flowering=False, is_side=False, vanilla_path=vanilla_path, size=size, seed=seed)
        elif asset_id == "azalea_side":
            mat = foliage.make_azalea_bush(flowering=False, is_side=True, vanilla_path=vanilla_path, size=size, seed=seed)
        elif asset_id == "flowering_azalea_top":
            mat = foliage.make_azalea_bush(flowering=True, is_side=False, vanilla_path=vanilla_path, size=size, seed=seed)
        elif asset_id == "flowering_azalea_side":
            mat = foliage.make_azalea_bush(flowering=True, is_side=True, vanilla_path=vanilla_path, size=size, seed=seed)
        elif asset_id == "big_dripleaf_top":
            mat = foliage.make_big_dripleaf(is_top=True, vanilla_path=vanilla_path, size=size, seed=seed)
        elif asset_id == "big_dripleaf_stem":
            mat = foliage.make_big_dripleaf(is_top=False, vanilla_path=vanilla_path, size=size, seed=seed)
        elif asset_id == "web":
            mat = foliage.make_web(vanilla_path, size=size, seed=seed)
        else:
            mat = botanical.make_botanical_sprite(
                asset_id=asset_id, category="foliage", vanilla_path=vanilla_path,
                size=size, seed=seed, grayscale_biome=grayscale_biome, is_emissive=is_emissive,
            )

    # ---- 3. MUSHROOMS (GIANT MUSHROOM BLOCKS + SMALL MUSHROOMS) ----
    elif cat == "mushrooms":
        if asset_id == "mushroom_block_skin_red":
            mat = botanical.make_mushroom_block("skin_red", size=size, seed=seed)
        elif asset_id == "mushroom_block_skin_brown":
            mat = botanical.make_mushroom_block("skin_brown", size=size, seed=seed)
        elif asset_id == "mushroom_block_skin_stem":
            mat = botanical.make_mushroom_block("skin_stem", size=size, seed=seed)
        elif asset_id == "mushroom_block_inside":
            mat = botanical.make_mushroom_block("inside", size=size, seed=seed)
        else:
            mat = botanical.make_botanical_sprite(
                asset_id=asset_id, category="mushrooms", vanilla_path=vanilla_path,
                size=size, seed=seed, grayscale_biome=grayscale_biome, is_emissive=is_emissive,
            )

    # ---- 4. PRODUCE (CACTUS, PUMPKIN, JACK-O'-LANTERN, MELON, HAY BALE) ----
    elif cat == "produce":
        if asset_id == "cactus_top":
            mat = botanical.make_cactus("top", vanilla_path, size=size, seed=seed)
        elif asset_id == "cactus_side":
            mat = botanical.make_cactus("side", vanilla_path, size=size, seed=seed)
        elif asset_id == "cactus_bottom":
            mat = botanical.make_cactus("bottom", vanilla_path, size=size, seed=seed)
        elif asset_id == "pumpkin_top":
            mat = botanical.make_pumpkin("top", vanilla_path, size=size, seed=seed)
        elif asset_id == "pumpkin_side":
            mat = botanical.make_pumpkin("side", vanilla_path, size=size, seed=seed)
        elif asset_id == "pumpkin_face_off":
            mat = botanical.make_pumpkin("face_off", vanilla_path, size=size, seed=seed)
        elif asset_id == "pumpkin_face_on":
            mat = botanical.make_pumpkin("face_on", vanilla_path, size=size, seed=seed)
        elif asset_id == "melon_top":
            mat = botanical.make_melon(is_top=True, size=size, seed=seed)
        elif asset_id == "melon_side":
            mat = botanical.make_melon(is_top=False, size=size, seed=seed)
        elif asset_id == "hay_block_top":
            mat = botanical.make_hay_block(is_top=True, size=size, seed=seed)
        elif asset_id == "hay_block_side":
            mat = botanical.make_hay_block(is_top=False, size=size, seed=seed)

    # ---- 5. FLOWERS (26) & CROPS (30) ----
    elif cat in ("flowers", "crops"):
        mat = botanical.make_botanical_sprite(
            asset_id=asset_id, category=cat, vanilla_path=vanilla_path,
            size=size, seed=seed, grayscale_biome=grayscale_biome, is_emissive=is_emissive,
        )

    if mat is None:
        raise RuntimeError(f"Unhandled blocks_wood_plants inventory entry: id={asset_id}, cat={cat}, cls={mcls}")

    # Enforce strict inventory pbr_mode compliance (MER vs MERS)
    if pbr_mode == "mers" and mat.subsurface is None:
        mat.subsurface = np.full(mat.shape, 0.45, dtype=np.float32)
    elif pbr_mode == "mer" and mat.subsurface is not None:
        mat.subsurface = None

    return mat


def _process_one(args: Tuple[Dict[str, Any], int, int]) -> Tuple[str, float, Optional[str]]:
    """Worker entrypoint to synthesize and write one texture set across Ultra/Vibrant/Performance."""
    entry, size, compress_level = args
    t0 = time.perf_counter()
    pack_path = entry["pack_path"]
    try:
        mat = synthesize_entry(entry, size=size)
        rel_dir = Path(pack_path).parent
        base_name = Path(pack_path).name
        out_dir = PACK_ROOT / rel_dir
        cfg = pbr.ExportConfig.default(PACK_ROOT, compress_level=compress_level)
        pbr.write_texture_set(
            out_dir=out_dir,
            base_name=base_name,
            material=mat,
            write_subpacks=True,
            config=cfg,
            rel_subdir=rel_dir,
            write_normal=bool(entry.get("needs_normal", True)),
            parallel_io=True,
        )
        return pack_path, time.perf_counter() - t0, None
    except Exception as exc:
        return pack_path, time.perf_counter() - t0, f"{type(exc).__name__}: {exc}"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate all 249 blocks_wood_plants PBR texture sets.")
    parser.add_argument("--only", type=str, default=None, help="Optional regex filter on entry id / pack_path")
    parser.add_argument("--workers", type=int, default=2, help="Number of worker processes (default 2 with OMP_NUM_THREADS=2)")
    parser.add_argument("--size", type=int, default=1028, help="Master Ultra texture resolution (default 1028)")
    parser.add_argument("--compress-level", type=int, default=6, help="PNG zlib compression level (default 6)")
    args = parser.parse_args(argv)

    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    entries: List[Dict[str, Any]] = inv["workers"]["blocks_wood_plants"]
    if args.only:
        rx = re.compile(args.only)
        entries = [e for e in entries if rx.search(e["id"]) or rx.search(e["pack_path"])]

    total = len(entries)
    print(f"[blocks_wood_plants] Starting generation of {total} texture sets at {args.size}x{args.size} (workers={args.workers})...", flush=True)
    t_start = time.perf_counter()

    tasks = [(e, args.size, args.compress_level) for e in entries]
    errors: List[Tuple[str, str]] = []
    done = 0

    if args.workers <= 1 or total <= 4:
        for task in tasks:
            pp, dt, err = _process_one(task)
            done += 1
            if err:
                errors.append((pp, err))
                print(f"  [ERROR] {pp}: {err}", flush=True)
            elif done % 20 == 0 or done == total:
                elapsed = time.perf_counter() - t_start
                print(f"  [{done:3d}/{total}] {pp} ({dt:.2f}s | elapsed {elapsed:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_process_one, task) for task in tasks]
            for fut in as_completed(futs):
                pp, dt, err = fut.result()
                done += 1
                if err:
                    errors.append((pp, err))
                    print(f"  [ERROR] {pp}: {err}", flush=True)
                elif done % 25 == 0 or done == total:
                    elapsed = time.perf_counter() - t_start
                    rate = done / max(elapsed, 0.1)
                    eta = (total - done) / max(rate, 0.01)
                    print(f"  [{done:3d}/{total}] {pp} ({dt:.2f}s | {elapsed:.1f}s elapsed, ~{eta:.0f}s left)", flush=True)

    elapsed = time.perf_counter() - t_start
    print(f"[blocks_wood_plants] Finished {done - len(errors)}/{total} textures in {elapsed:.1f}s ({len(errors)} errors).", flush=True)
    if errors:
        for pp, err in errors:
            print(f"  FAILED {pp}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
