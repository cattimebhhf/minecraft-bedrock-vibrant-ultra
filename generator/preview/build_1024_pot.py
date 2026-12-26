"""
build_1024_pot.py - Builds VibrantUltra_Bedrock_1024x_POT.mcpack:
A true Power-of-Two (POT) 1024x1024 edition of ALL 916 textures in Vibrant Ultra!

Key VRAM optimizations vs the 1028x1028 Full-PBR master (~12x less peak padded GPU VRAM):
  1. True Power-of-Two 1024x1024 (1024x512 for 2:1 entities/moon, 512x1024 for Witch,
     256x256 for Bedrock colormaps, <=8192px tall for animated flipbooks) — completely
     eliminates the 4x NPOT 1028 -> 2048 GPU mipmap atlas padding penalty!
  2. Uniform JSON PBR values in .texture_set.json (computed directly from our master
     MER/MERS maps, preserving metalness, emissive glow, gloss roughness, and subsurface
     scattering while omitting 1,772 giant 1024x1024 _mer/_normal PNGs -> 3x less VRAM & disk!).
  3. Includes a built-in Android Smooth 64x Full-PBR fallback subpack (gear slider)
     if the target Android GPU cannot fit a 1024x1024 terrain atlas.
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from generator.core.pbr import _resize_array

PROJECT_ROOT = Path("/home/antigravity/vibrant_ultra_pack")
PACK_ROOT = PROJECT_ROOT / "pack"
DIST_DIR = PROJECT_ROOT / "dist"
STAGE_ROOT = PROJECT_ROOT / "pot_1024_stage"

# Unique RFC-4122 Version 4 UUIDs for the 1024x POT Edition
POT_HEADER_UUID = "6d42a8e1-9c35-4b70-a512-2f8e4d1c93a6"
POT_MODULE_UUID = "1f97b3c8-5e24-4d86-8a39-7c4d2e6b05f1"

_ALREADY_COMPRESSED = {".png", ".jpg", ".jpeg", ".webp", ".zip", ".mcpack"}


def _nearest_pot(v: int, max_pot: int = 1024, min_pot: int = 16) -> int:
    """Map 1028->1024, 514->512, 256->256, etc. strictly to power-of-two."""
    pots = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    pots = [p for p in pots if min_pot <= p <= max_pot]
    return min(pots, key=lambda p: abs(p - v))


def _is_pot(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _compute_uniform_mers(mer_path: Path, albedo_path: Path, has_subsurface: bool) -> List[int]:
    """Derive faithful physical uniform [M, E, R] or [M, E, R, S] from our generated MER/MERS PNG."""
    mer = np.asarray(Image.open(mer_path))
    # Weight only opaque/active UV pixels if albedo has alpha
    alb = np.asarray(Image.open(albedo_path))
    if alb.ndim == 3 and alb.shape[2] == 4 and alb.shape[:2] == mer.shape[:2]:
        mask = alb[:, :, 3] > 0
        if not np.any(mask):
            mask = np.ones(mer.shape[:2], dtype=bool)
    else:
        mask = np.ones(mer.shape[:2], dtype=bool)

    r_vals = mer[:, :, 0][mask].astype(np.float32)
    g_vals = mer[:, :, 1][mask].astype(np.float32)
    b_vals = mer[:, :, 2][mask].astype(np.float32)

    m = int(round(float(np.mean(r_vals))))
    # For emissive: preserve strong glow on genuinely emissive blocks/eye-overlays without glowing whole stone ores
    em_mean = float(np.mean(g_vals))
    em_p90 = float(np.percentile(g_vals, 90))
    if em_mean >= 35.0:
        e = int(min(255, round(max(em_mean, em_p90 * 0.85))))
    elif em_p90 >= 140.0 and em_mean >= 15.0:
        # Moderately glowing blocks (magma, crying obsidian, sculk, embers)
        e = int(min(180, round(em_mean * 1.4)))
    else:
        e = 0

    r = int(np.clip(round(float(np.mean(b_vals))), 8, 250))

    if has_subsurface and mer.ndim == 3 and mer.shape[2] == 4:
        s_vals = mer[:, :, 3][mask].astype(np.float32)
        s = int(round(float(np.mean(s_vals))))
        # Enforce Bedrock 1.21.30 M/S mutual exclusion
        if m > 0 and s > 0:
            if m > s:
                s = 0
            else:
                m = 0
        return [int(np.clip(m, 0, 255)), int(np.clip(e, 0, 255)), r, int(np.clip(s, 0, 255))]
    return [int(np.clip(m, 0, 255)), int(np.clip(e, 0, 255)), r]


def _convert_albedo_to_pot(src: Path, dst: Path) -> Tuple[int, int, int, int]:
    """Convert any root Ultra albedo PNG (e.g. 1028x1028, 1028x514, 514x1028, 512x8192) to strict POT."""
    im = Image.open(src)
    arr = np.asarray(im)
    h, w = arr.shape[:2]

    # Colormaps MUST stay exact 256x256
    if "colormap" in src.parts:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return w, h, w, h

    is_fb = h > w and (h % w == 0) and (h // w) >= 2 and ("entity" not in src.parts)
    if is_fb:
        n_frames = h // w
        # Keep exact POT frame size and <=8192px total height!
        new_w = _nearest_pot(w, max_pot=1024)
        while new_w * n_frames > 8192 and new_w > 16:
            new_w //= 2
        new_h = new_w * n_frames
        if new_w == w and new_h == h:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return w, h, new_w, new_h
        out_arr = _resize_array(arr, new_h, new_w, is_flipbook=True, n_frames=n_frames, is_normal=False, is_mer=False)
    else:
        # Static block (1028x1028 -> 1024x1024) or entity/env (1028x514 -> 1024x512, 514x1028 -> 512x1024)
        new_w = _nearest_pot(w, max_pot=1024)
        new_h = _nearest_pot(h, max_pot=1024)
        if new_w == w and new_h == h:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return w, h, new_w, new_h
        out_arr = _resize_array(arr, new_h, new_w, is_flipbook=False, n_frames=1, is_normal=False, is_mer=False)

    dst.parent.mkdir(parents=True, exist_ok=True)
    if out_arr.ndim == 2:
        mode = "L"
    elif out_arr.shape[2] == 4:
        mode = "RGBA"
    else:
        mode = "RGB"
    Image.fromarray(out_arr, mode=mode).save(dst, format="PNG", compress_level=6)
    return w, h, new_w, new_h


def build_1024_pot_pack() -> Path:
    t0 = time.perf_counter()
    if STAGE_ROOT.exists():
        shutil.rmtree(STAGE_ROOT)
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Manifest: root is 1024x1024 True Power-of-Two (Uniform-MER PBR, ~12x less GPU atlas memory than 1028x Full PBR!)
    manifest = {
        "format_version": 2,
        "header": {
            "name": "Vibrant Ultra — 1024x Power-of-Two Edition",
            "description": (
                "All 916 textures at true Power-of-Two 1024x1024 (zero 1028 NPOT padding) "
                "with compact Uniform-MER PBR (.texture_set.json) to cut GPU VRAM ~12x vs 1028x Full PBR, "
                "plus all 90 Vibrant Visuals biomes & built-in 64x Android Smooth fallback subpack."
            ),
            "uuid": POT_HEADER_UUID,
            "version": [1, 0, 2],
            "min_engine_version": [1, 21, 120],
        },
        "modules": [
            {
                "description": "Vibrant Ultra 1024x Power-of-Two PBR & Vibrant Visuals Module",
                "type": "resources",
                "uuid": POT_MODULE_UUID,
                "version": [1, 0, 2],
            }
        ],
        "capabilities": ["pbr"],
        "subpacks": [
            {
                "folder_name": "smooth_64x",
                "name": "Android Smooth Fallback (64x Full PBR — ~74 MB VRAM)",
                "memory_tier": 4,
            },
            {
                "folder_name": "pot_1024x",
                "name": "1024x Power-of-Two All Textures (Uniform-MER PBR)",
                "memory_tier": 12,
            },
        ],
    }
    (STAGE_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(PACK_ROOT / "pack_icon.png", STAGE_ROOT / "pack_icon.png")

    # 2. Copy all Vibrant Visuals & biome JSONs to root (using balanced vibrant water/fog tuning)
    for folder in ["atmospherics", "biomes", "color_grading", "lighting", "local_lighting", "pbr", "shadows"]:
        src_dir = PACK_ROOT / folder
        if src_dir.exists():
            shutil.copytree(src_dir, STAGE_ROOT / folder)

    vibrant_src = PACK_ROOT / "subpacks" / "vibrant"
    shutil.copytree(vibrant_src / "water", STAGE_ROOT / "water")
    shutil.copytree(vibrant_src / "fogs", STAGE_ROOT / "fogs")

    (STAGE_ROOT / "textures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PACK_ROOT / "textures" / "textures_list.json", STAGE_ROOT / "textures" / "textures_list.json")
    shutil.copy2(PACK_ROOT / "textures" / "flipbook_textures.json", STAGE_ROOT / "textures" / "flipbook_textures.json")

    # Lightweight VV-only subpacks/pot_1024x (root already holds all 1024x textures, ZERO duplication!)
    pot_sub = STAGE_ROOT / "subpacks" / "pot_1024x"
    (pot_sub / "shadows").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PACK_ROOT / "shadows" / "global.json", pot_sub / "shadows" / "global.json")

    # 3. Collect all .texture_set.json files and identify exact MER/MERS/Normal companion files
    #    (Never use naive endswith('_normal.png'), because Minecraft vanilla has real albedo files
    #     named sandstone_normal.png, red_sandstone_normal.png, piston_top_normal.png, double_normal.png!)
    tex_sets = sorted((PACK_ROOT / "textures").rglob("*.texture_set.json"))
    pbr_companion_pngs = set()
    for ts_p in tex_sets:
        ts_obj = json.loads(ts_p.read_text(encoding="utf-8")).get("minecraft:texture_set", {})
        for k in ("metalness_emissive_roughness", "metalness_emissive_roughness_subsurface", "normal", "heightmap"):
            v = ts_obj.get(k)
            if isinstance(v, str):
                pbr_companion_pngs.add((ts_p.parent / f"{v}.png").resolve())

    albedo_tasks: List[Tuple[Path, Path]] = []
    for p in sorted((PACK_ROOT / "textures").rglob("*.png")):
        if not p.is_file():
            continue
        if p.resolve() in pbr_companion_pngs:
            continue
        rel = p.relative_to(PACK_ROOT)
        albedo_tasks.append((p, STAGE_ROOT / rel))

    print(f"[1024_pot] Converting {len(albedo_tasks)} albedo PNGs to strict Power-of-Two 1024x...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda pair: _convert_albedo_to_pot(pair[0], pair[1]), albedo_tasks))

    # 4. Write compact Uniform-MER/MERS .texture_set.json (omits 1024x normal & MER PNGs!)
    print(f"[1024_pot] Baking {len(tex_sets)} compact Uniform-MER .texture_set.json files...", flush=True)

    def _bake_ts(ts_path: Path) -> None:
        raw = json.loads(ts_path.read_text(encoding="utf-8"))
        ts = raw.get("minecraft:texture_set", {})
        color_ref = ts.get("color")
        albedo_p = ts_path.parent / f"{color_ref}.png"
        new_ts: Dict[str, object] = {"color": color_ref}

        if "metalness_emissive_roughness_subsurface" in ts:
            mers_ref = ts["metalness_emissive_roughness_subsurface"]
            if isinstance(mers_ref, str):
                mer_p = ts_path.parent / f"{mers_ref}.png"
                if mer_p.exists() and albedo_p.exists():
                    new_ts["metalness_emissive_roughness_subsurface"] = _compute_uniform_mers(mer_p, albedo_p, True)
            else:
                new_ts["metalness_emissive_roughness_subsurface"] = mers_ref
        elif "metalness_emissive_roughness" in ts:
            mer_ref = ts["metalness_emissive_roughness"]
            if isinstance(mer_ref, str):
                mer_p = ts_path.parent / f"{mer_ref}.png"
                if mer_p.exists() and albedo_p.exists():
                    new_ts["metalness_emissive_roughness"] = _compute_uniform_mers(mer_p, albedo_p, False)
            else:
                new_ts["metalness_emissive_roughness"] = mer_ref

        out_doc = {"format_version": raw.get("format_version", "1.21.30"), "minecraft:texture_set": new_ts}
        dst = STAGE_ROOT / ts_path.relative_to(PACK_ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_bake_ts, tex_sets))

    # 5. Also embed Smooth 64x Full PBR fallback from VibrantUltra_Bedrock_Android_Smooth_64x.mcpack into subpacks/smooth_64x/
    smooth_mcpack = DIST_DIR / "VibrantUltra_Bedrock_Android_Smooth_64x.mcpack"
    if smooth_mcpack.exists():
        print("[1024_pot] Embedding Smooth 64x Full PBR fallback subpack...", flush=True)
        smooth_sub = STAGE_ROOT / "subpacks" / "smooth_64x"
        with zipfile.ZipFile(smooth_mcpack, "r") as sz:
            for info in sz.infolist():
                name = info.filename
                if name.startswith(("textures/", "water/", "fogs/", "shadows/")) and not name.endswith("/"):
                    dst = smooth_sub / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(sz.read(name))

    # Measure exact root 1024x POT VRAM & verify every root PNG is strictly Power-of-Two (per-frame for vertical strips)!
    root_px = 0
    root_cnt = 0
    non_pot = []
    for p in (STAGE_ROOT / "textures").rglob("*.png"):
        w, h = Image.open(p).size
        root_px += w * h
        root_cnt += 1
        is_valid_strip = _is_pot(w) and (h % w == 0) and h <= 8192
        if not ((_is_pot(w) and _is_pot(h)) or is_valid_strip):
            non_pot.append((str(p.relative_to(STAGE_ROOT)), w, h))

    if non_pot:
        raise RuntimeError(f"Found non-POT textures in 1024x POT root: {non_pot[:10]}")

    print(
        f"[1024_pot] Root 1024x POT verified: {root_cnt} PNGs (0 non-POT!) | "
        f"{root_px * 5.33 / (1024**2):.1f} MB raw RGBA8+mips (~{root_px * 5.33 / (1024**3):.2f} GB)",
        flush=True,
    )

    # 6. Package .mcpack + verify integrity
    out_mcpack = DIST_DIR / "VibrantUltra_Bedrock_1024x_POT.mcpack"
    with zipfile.ZipFile(out_mcpack, "w", allowZip64=True) as zf:
        for p in sorted(STAGE_ROOT.rglob("*")):
            if not p.is_file():
                continue
            arc = p.relative_to(STAGE_ROOT).as_posix()
            ctype = zipfile.ZIP_STORED if p.suffix.lower() in _ALREADY_COMPRESSED else zipfile.ZIP_DEFLATED
            zf.write(p, arcname=arc, compress_type=ctype, compresslevel=6)

    with zipfile.ZipFile(out_mcpack, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt ZIP entry: {bad}")
        total_files = len(zf.namelist())

    size_mb = out_mcpack.stat().st_size / (1024.0 * 1024.0)
    print(
        f"\n[1024_pot] BUILT {out_mcpack.name} | {total_files:,d} files | {size_mb:.2f} MB | "
        f"testzip=OK in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    shutil.rmtree(STAGE_ROOT)
    return out_mcpack


if __name__ == "__main__":
    build_1024_pot_pack()
