"""
package_pack.py - Packages Vibrant Ultra into verified Bedrock .mcpack installers
and a complete project .zip archive in /home/antigravity/vibrant_ultra_pack/dist/:

  1. VibrantUltra_Bedrock_Full_1028x.mcpack
       Complete master Bedrock .mcpack (root 1028x1028 Ultra + subpacks/ultra,
       subpacks/vibrant 256x, subpacks/performance 128x).
  2. VibrantUltra_Bedrock_Mobile_Vibrant_256x.mcpack
       Streamlined Android-friendly .mcpack (separate RFC-4122 v4 UUIDs,
       promotes subpacks/vibrant 256x to root + includes subpacks/performance 128x).
  3. VibrantUltra_Bedrock_Complete_Project.zip
       Complete project bundle (unpacked VibrantUltraBedrock/ resource pack,
       generator/, previews/, docs/, README.md, ref/SPEC.md,
       ref/vanilla_inventory.json, ref/validation_report.json).

Verifies every archive with zipfile.testzip() is None and prints exact file counts
and sizes in MB.
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path("/home/antigravity/vibrant_ultra_pack")
PACK_ROOT = PROJECT_ROOT / "pack"
DIST_DIR = PROJECT_ROOT / "dist"

# Separate deterministic valid RFC-4122 Version 4 UUIDs for Mobile 256x .mcpack
MOBILE_HEADER_UUID = "9b2e5c71-4a68-4f19-a83d-6c14e9b2f507"
MOBILE_MODULE_UUID = "4e73d8a2-1f95-4c64-8b20-9a57c3d1e842"

_SKIP_NAMES = {".DS_Store", "Thumbs.db", ".gitkeep"}
_SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache"}
_ALREADY_COMPRESSED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".zip", ".mcpack"}


def _should_skip(path: Path) -> bool:
    if path.name in _SKIP_NAMES or path.name.endswith(".pyc"):
        return True
    for part in path.parts:
        if part in _SKIP_DIRS:
            return True
    return False


def _compress_type(path: Path) -> int:
    # Store already-zlib-compressed PNGs with ZIP_STORED for fast Bedrock import & tiny overhead;
    # deflate all JSON/text/code files!
    if path.suffix.lower() in _ALREADY_COMPRESSED_EXTS:
        return zipfile.ZIP_STORED
    return zipfile.ZIP_DEFLATED


def _verify_zip(zip_path: Path) -> Tuple[int, float]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP integrity check FAILED on {zip_path}: corrupted entry {bad}")
        count = len(zf.namelist())
    size_mb = zip_path.stat().st_size / (1024.0 * 1024.0)
    return count, size_mb


def build_full_mcpack(pack_root: Path = PACK_ROOT, dist_dir: Path = DIST_DIR) -> Tuple[Path, int, float]:
    out = dist_dir / "VibrantUltra_Bedrock_Full_1028x.mcpack"
    dist_dir.mkdir(parents=True, exist_ok=True)
    assert (pack_root / "manifest.json").exists(), "Missing pack/manifest.json"
    assert (pack_root / "pack_icon.png").exists(), "Missing pack/pack_icon.png"

    with zipfile.ZipFile(out, "w", allowZip64=True) as zf:
        for p in sorted(pack_root.rglob("*")):
            if not p.is_file() or _should_skip(p):
                continue
            arc = p.relative_to(pack_root).as_posix()
            zf.write(p, arcname=arc, compress_type=_compress_type(p), compresslevel=6)

    count, mb = _verify_zip(out)
    print(f"[package] {out.name:<46s} | {count:6,d} files | {mb:7.1f} MB | testzip=OK", flush=True)
    return out, count, mb


def build_mobile_mcpack(pack_root: Path = PACK_ROOT, dist_dir: Path = DIST_DIR) -> Tuple[Path, int, float]:
    """
    Build streamlined Mobile Vibrant 256x .mcpack:
    - Promotes subpacks/vibrant/ as archive root (ZERO 1028px PNGs included!).
    - Keeps all non-overridden root assets (biomes/, atmospherics/, lighting/,
      local_lighting/, color_grading/, pbr/, textures/textures_list.json, pack_icon.png).
    - Includes subpacks/performance/ (128x lightweight fallback) + VV-only subpacks/vibrant/.
    - Writes a fresh manifest.json with unique RFC-4122 v4 UUIDs.
    """
    out = dist_dir / "VibrantUltra_Bedrock_Mobile_Vibrant_256x.mcpack"
    dist_dir.mkdir(parents=True, exist_ok=True)

    vibrant_root = pack_root / "subpacks" / "vibrant"
    perf_root = pack_root / "subpacks" / "performance"
    assert vibrant_root.exists() and perf_root.exists(), "Missing vibrant/performance subpacks"

    mobile_manifest = {
        "format_version": 2,
        "header": {
            "name": "Vibrant Ultra — Mobile Edition (256x PBR)",
            "description": (
                "Android-optimized 256x Vibrant Visuals & PBR pack (promoted Vibrant 256x "
                "root + 128x Performance subpack, lightweight download & smooth mobile FPS)."
            ),
            "uuid": MOBILE_HEADER_UUID,
            "version": [1, 0, 0],
            "min_engine_version": [1, 21, 120],
        },
        "modules": [
            {
                "description": "Vibrant Ultra Mobile 256x PBR & Vibrant Visuals Module",
                "type": "resources",
                "uuid": MOBILE_MODULE_UUID,
                "version": [1, 0, 0],
            }
        ],
        "capabilities": ["pbr"],
        "subpacks": [
            {
                "folder_name": "performance",
                "name": "Performance (128x Lightweight PBR)",
                "memory_tier": 4,
            },
            {
                "folder_name": "vibrant",
                "name": "Vibrant (256x Full PBR + Mobile Visuals)",
                "memory_tier": 12,
            },
        ],
    }

    written_arcs = set()
    with zipfile.ZipFile(out, "w", allowZip64=True) as zf:
        # 1. Mobile manifest.json
        zf.writestr("manifest.json", json.dumps(mobile_manifest, indent=2) + "\n", compress_type=zipfile.ZIP_DEFLATED)
        written_arcs.add("manifest.json")

        # 2. Promote ALL files from subpacks/vibrant/ into archive root
        for p in sorted(vibrant_root.rglob("*")):
            if not p.is_file() or _should_skip(p):
                continue
            arc = p.relative_to(vibrant_root).as_posix()
            zf.write(p, arcname=arc, compress_type=_compress_type(p), compresslevel=6)
            written_arcs.add(arc)

        # 3. Copy root non-subpack files NOT already promoted by vibrant (biomes/, atmospherics/, lighting/,
        #    local_lighting/, color_grading/, pbr/, textures_list.json, pack_icon.png)
        for p in sorted(pack_root.rglob("*")):
            if not p.is_file() or _should_skip(p):
                continue
            rel = p.relative_to(pack_root)
            if rel.parts[0] == "subpacks":
                continue
            arc = rel.as_posix()
            if arc in written_arcs:
                continue
            # Safety check: never accidentally leak a 1028px texture from root!
            if rel.parts[0] == "textures" and p.suffix.lower() == ".png":
                # Every texture in pack/textures/ has a vibrant counterpart; if somehow not, skip 1028 leak
                raise RuntimeError(f"Unexpected root texture missing in subpacks/vibrant: {arc}")
            zf.write(p, arcname=arc, compress_type=_compress_type(p), compresslevel=6)
            written_arcs.add(arc)

        # 4. Include subpacks/performance/ verbatim
        for p in sorted(perf_root.rglob("*")):
            if not p.is_file() or _should_skip(p):
                continue
            arc = (Path("subpacks/performance") / p.relative_to(perf_root)).as_posix()
            zf.write(p, arcname=arc, compress_type=_compress_type(p), compresslevel=6)
            written_arcs.add(arc)

        # 5. Include lightweight VV-only subpacks/vibrant/ overrides (shadows/water/fogs, zero PNG duplication!)
        for vv_sub in ("shadows", "water", "fogs"):
            vv_dir = vibrant_root / vv_sub
            if vv_dir.exists():
                for p in sorted(vv_dir.rglob("*")):
                    if not p.is_file() or _should_skip(p):
                        continue
                    arc = (Path("subpacks/vibrant") / p.relative_to(vibrant_root)).as_posix()
                    zf.write(p, arcname=arc, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
                    written_arcs.add(arc)

    count, mb = _verify_zip(out)
    print(f"[package] {out.name:<46s} | {count:6,d} files | {mb:7.1f} MB | testzip=OK", flush=True)
    return out, count, mb


def build_complete_project_zip(project_root: Path = PROJECT_ROOT, dist_dir: Path = DIST_DIR) -> Tuple[Path, int, float]:
    """
    Build clean project bundle zip containing:
      - VibrantUltraBedrock/ (full unpacked resource pack)
      - generator/ (procedural PBR engine + all generators + validator, excluding __pycache__)
      - previews/ (all 6 high-res showcase PNGs)
      - docs/ & README.md (if present)
      - ref/SPEC.md, ref/vanilla_inventory.json, ref/validation_report.json
        (excluding ref/bedrock-samples/ third-party repo & excluding double-zipped .mcpacks!)
    """
    out = dist_dir / "VibrantUltra_Bedrock_Complete_Project.zip"
    dist_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out, "w", allowZip64=True) as zf:
        def _add_tree(src_dir: Path, dst_prefix: str) -> None:
            if not src_dir.exists():
                return
            for p in sorted(src_dir.rglob("*")):
                if not p.is_file() or _should_skip(p):
                    continue
                arc = (Path(dst_prefix) / p.relative_to(src_dir)).as_posix()
                zf.write(p, arcname=arc, compress_type=_compress_type(p), compresslevel=6)

        _add_tree(project_root / "pack", "VibrantUltraBedrock")
        _add_tree(project_root / "generator", "generator")
        _add_tree(project_root / "previews", "previews")
        _add_tree(project_root / "docs", "docs")

        for single_rel, arc_name in [
            ("README.md", "README.md"),
            ("INSTALL_ANDROID.md", "INSTALL_ANDROID.md"),
            ("ref/SPEC.md", "ref/SPEC.md"),
            ("ref/vanilla_inventory.json", "ref/vanilla_inventory.json"),
            ("ref/validation_report.json", "ref/validation_report.json"),
        ]:
            sp = project_root / single_rel
            if sp.exists():
                zf.write(sp, arcname=arc_name, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)

    count, mb = _verify_zip(out)
    print(f"[package] {out.name:<46s} | {count:6,d} files | {mb:7.1f} MB | testzip=OK", flush=True)
    return out, count, mb


def package_all(project_root: Path = PROJECT_ROOT) -> Dict[str, Dict[str, object]]:
    t0 = time.perf_counter()
    pack_root = project_root / "pack"
    dist_dir = project_root / "dist"

    full_p, full_n, full_mb = build_full_mcpack(pack_root, dist_dir)
    mob_p, mob_n, mob_mb = build_mobile_mcpack(pack_root, dist_dir)
    proj_p, proj_n, proj_mb = build_complete_project_zip(project_root, dist_dir)

    summary = {
        full_p.name: {"path": str(full_p), "files": full_n, "size_mb": round(full_mb, 2), "integrity": "PASS"},
        mob_p.name: {"path": str(mob_p), "files": mob_n, "size_mb": round(mob_mb, 2), "integrity": "PASS"},
        proj_p.name: {"path": str(proj_p), "files": proj_n, "size_mb": round(proj_mb, 2), "integrity": "PASS"},
    }
    manifest_summary = dist_dir / "packaging_summary.json"
    manifest_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[package] All 3 archives built & verified in {time.perf_counter()-t0:.1f}s -> {manifest_summary}")
    return summary


if __name__ == "__main__":
    package_all()
