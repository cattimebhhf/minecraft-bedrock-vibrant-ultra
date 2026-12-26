#!/usr/bin/env python3
"""
natural_ores.py - CLI entry point for generating all 123 Natural Terrain & Ores
PBR texture sets for the Minecraft Bedrock "Vibrant Ultra" Resource Pack.

Usage:
  PYTHONPATH=/home/antigravity/vibrant_ultra_pack OMP_NUM_THREADS=2 \
      python3 generator/blocks/natural_ores.py

Options:
  --size 1028            Master resolution (default 1028x1028)
  --only id1,id2,...     Generate only specified texture IDs
  --pack-root PATH       Target pack root (default /home/antigravity/vibrant_ultra_pack/pack)
  --compress-level 6     PNG zlib compression level (1-9, default 6)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path("/home/antigravity/vibrant_ultra_pack")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure OpenMP stays lean inside the shared VM
os.environ.setdefault("OMP_NUM_THREADS", "2")

from generator.blocks.natural_ores import generate_all, verify_registry_against_inventory
from generator.blocks.natural_ores.common import PACK_ROOT


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 123 Vibrant Ultra blocks_natural_ores PBR textures.")
    parser.add_argument("--size", type=int, default=1028, help="Ultra master resolution (default: 1028)")
    parser.add_argument("--only", type=str, default="", help="Comma-separated texture IDs to generate")
    parser.add_argument("--pack-root", type=Path, default=PACK_ROOT, help="Output pack directory")
    parser.add_argument("--compress-level", type=int, default=6, help="PNG compression level (default: 6)")
    parser.add_argument("--check-only", action="store_true", help="Verify 123-texture registry without rendering")
    args = parser.parse_args()

    if args.check_only:
        entries = verify_registry_against_inventory()
        print(f"OK: Registry covers all {len(entries)}/123 blocks_natural_ores textures.")
        return 0

    only_ids = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
    count, elapsed = generate_all(
        pack_root=args.pack_root,
        size=args.size,
        only_ids=only_ids,
        compress_level=args.compress_level,
        verbose=True,
    )
    print(f"SUCCESS: Exported {count} texture sets in {elapsed:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
