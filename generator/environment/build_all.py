"""
build_all.py - Master orchestrator for Vibrant Visuals configs, 90 client biomes,
36 animated flipbooks, and 36 environment/sky/colormap/particle/caustics textures.

Run:
    OMP_NUM_THREADS=2 PYTHONPATH=/home/antigravity/vibrant_ultra_pack python3 -m generator.environment.build_all
"""

from __future__ import annotations

import time
from pathlib import Path

from .env_textures import generate_all_env_textures
from .flipbooks import generate_all_flipbooks
from .vv_configs import PACK_ROOT, generate_all_vv_configs


def main(pack_root: Path = PACK_ROOT) -> None:
    t0 = time.perf_counter()
    vv_counts = generate_all_vv_configs(pack_root)
    fb_count = generate_all_flipbooks(pack_root)
    env_count = generate_all_env_textures(pack_root)
    print(
        f"\n[build_all] COMPLETE in {time.perf_counter()-t0:.1f}s: "
        f"{vv_counts['client_biomes']} biomes, {fb_count} flipbooks, {env_count} env textures."
    )


if __name__ == "__main__":
    main()
