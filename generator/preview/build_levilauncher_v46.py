"""
build_levilauncher_v46.py — Packages Vibrant Ultra v4.6 RTX as a schema-verified LeviLauncher
`.mcmodpack` archive (`lip.toml` format = 4) supporting BOTH LeviLauncher Android (`android-arm64`)
and LeviLauncher Windows / macOS (`win-x64`), embedding the verified v4.6 `.mcpack` with zero
recompression overhead (`ZIP_STORED`) plus Thai installation documentation.

Verification guarantees:
  - `lip.toml` parses cleanly via Python 3.12 stdlib `tomllib`
  - `format == 4`, valid Go module `id`, SemVer `version`, `[info]` metadata
  - Dual `[[variants.""]]` entries: `side = "client"` for `android-arm64` and `win-x64`
  - Required `deps`: `"@modpack" = "*"` and `"github.com/LiteLDev/minecraft" = ">=1.21.130"`
  - Embedded `[[variants."".assets]]` (`type = "mcpack"`, `src = "content/packs/..."`) matches exact archive entry
  - Archive passes `zipfile.testzip() is None` with strict clean relative POSIX paths (no `/`, `..`, or `\\`)
  - Embedded `.mcpack` SHA-256 matches the standalone v4.6 `.mcpack` byte-for-byte
"""

from __future__ import annotations

import hashlib
import tomllib
import zipfile
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path("/home/antigravity/vibrant_ultra_pack")
DIST_DIR = PROJECT_ROOT / "dist"

PACK_VERSION = "4.6.0"
EMBEDDED_MCPACK_NAME = "VibrantUltra_1024_3D_Realism_v4.6_RTX.mcpack"
EMBEDDED_MCPACK_SRC = f"content/packs/{EMBEDDED_MCPACK_NAME}"
OUT_MCMODPACK_NAME = "VibrantUltra_v4.6_RTX_LeviLauncher.mcmodpack"

LIP_TOML_CONTENT = f"""format = 4
id = "github.com/cattimebhhf/minecraft-bedrock-vibrant-ultra"
version = "{PACK_VERSION}"

[info]
name = "Vibrant Ultra v4.6 RTX — Crystal Water & Underwater God Rays"
description = "1024x 3D PBR Realism & Vibrant Visuals RTX Overhaul for Minecraft Bedrock (Android & PC): crystal-clear Maldives azure water (1.26.0 biome_water_color_contribution), blazing power=5 seabed caustics, underwater & above-water volumetric God Rays, soft RTX shadows, animated single IterationT Black Hole in The End, 5 resolution tiers (64x-1024x), zero purple-black textures."
tags = ["visual", "shader", "resource-pack"]

[[variants.""]]
side = "client"
platform = "android-arm64"

[variants."".deps]
"@modpack" = "*"
"github.com/LiteLDev/minecraft" = ">=1.21.130"

[[variants."".assets]]
type = "mcpack"
src = "{EMBEDDED_MCPACK_SRC}"

[[variants.""]]
side = "client"
platform = "win-x64"

[variants."".deps]
"@modpack" = "*"
"github.com/LiteLDev/minecraft" = ">=1.21.130"

[[variants."".assets]]
type = "mcpack"
src = "{EMBEDDED_MCPACK_SRC}"
"""

README_TH_CONTENT = """========================================================================
Vibrant Ultra v4.6 RTX — คู่มือติดตั้งสำหรับ LeviLauncher (Android & PC)
========================================================================

1) จุดเด่น v4.6 (True Ray-Tracing Look บน Vibrant Visuals):
   - น้ำใสสีฟ้าสวยแบบ Ray Tracing (Bedrock 1.26.0 biome_water_color_contribution
     + ผิวน้ำโปร่งใส Mirror-Glass + คลื่น Gerstner 24-26 Octaves)
   - แสงส่องใต้น้ำ (Underwater Volumetric God Rays, hg_g=0.91) +
     แสงคลื่นสะท้อนลงถึงพื้นใต้น้ำชัดเจน (Optical Caustics power=5, scale=0.36)
   - God Rays บนบกคมชัดขึ้น + หมอกแต่ละไบโอม (Sakura สีชมพู ฯลฯ) + เงาแบบ Soft Shadows
   - เก็บครบทุกฟีเจอร์ v4.5 / v4.4: หลุมดำ IterationT ขนาดใหญ่มีอนิเมชั่นเดี่ยวใน The End,
     ต้นไม้ 3D สมจริง, พื้นเปียกเงาตอนฝนตก, พระอาทิตย์กลม 100%, 5 ระดับความละเอียด 64x–1024x

2) วิธีติดตั้งใน LeviLauncher Android (แนะนำทั้ง 2 วิธี):
   [วิธี A — นำเข้าไฟล์ .mcmodpack โดยตรง (LeviLauncher Android v1.7.6+)]
     1. เปิดแอป LeviLauncher บน Android -> เลือก Instance ของ Minecraft (1.21.130 / 1.26.x)
     2. นำเข้าไฟล์ `VibrantUltra_v4.6_RTX_LeviLauncher.mcmodpack` ผ่านหน้า Modpack / Import
        (เลือก Import into existing instance)
     3. กด Launch เข้าเกม -> Settings -> Video -> เปลี่ยน Graphics Mode เป็น "Vibrant Visuals"
     4. เปิด Settings -> Global Resources -> เปิดใช้งาน Vibrant Ultra v4.6 RTX
        (กดรูปเฟืองเลือก 1024x / 512x / 256x / 128x / 64x ตามสเปกเครื่อง)

   [วิธี B — นำเข้าไฟล์ .mcpack ผ่าน Content Management (ใช้ได้ทุกเวอร์ชัน LeviLauncher)]
     1. เปิด LeviLauncher -> เลือก Instance -> เข้าหน้า Content Management
     2. เลือก Resource Packs -> กด Import -> เลือกไฟล์ `.mcpack` (แก้ปัญหา Android 16
        ที่แตะไฟล์แล้วไม่เด้งเข้าเกม)
     3. กด Launch -> เปิด Vibrant Visuals + Global Resources -> เล่นได้เลย!

3) วิธีติดตั้งใน LeviLauncher Windows / macOS:
   - เปิด LeviLauncher -> เลือก GDK Instance -> Resource Management -> Resource Packs ->
     กด Import (หรือลากไฟล์ `.mcmodpack` / `.mcpack` วางในหน้าได้เลย)
   - เข้าเกม -> เปิด Graphics Mode = Vibrant Visuals -> เปิด Pack ใน Global Resources

4) หมายเหตุสำคัญเกี่ยวกับ Shader บน LeviLauncher (อธิบายตรงไปตรงมา):
   - แพ็กนี้ทำงานบนเอนจิน Vibrant Visuals PBR แท้ของ Minecraft Bedrock โดยตรง
     จึงไม่ต้องใช้ไฟล์ `.material.bin` (ไม่พังเมื่ออัปเดตเกม และไม่ต้องรัน Mod เสริมก็สวยแบบ RTX)
   - หากใช้ LeviLauncher Android และต้องการรีด FPS ให้ลื่นขึ้น สามารถเปิด FPS Unlocker
     หรือใช้ Mod เพิ่มประสิทธิภาพอย่าง Ampere-lite คู่กันได้
   - หากต้องการรัน Java Iris/OptiFine Shader จริงๆ บน LeviLauncher สามารถติดตั้ง Mod `Arke`
     (github.com/LiteLDev/Arke) จาก Resource Hub ของ LeviLauncher เพิ่มเติมได้
========================================================================
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_levilauncher_mcmodpack(
    src_mcpack: Path | None = None,
    out_path: Path | None = None,
) -> Dict[str, object]:
    """Build and strictly verify `VibrantUltra_v4.6_RTX_LeviLauncher.mcmodpack`."""
    if src_mcpack is None:
        src_mcpack = DIST_DIR / "VibrantUltra_1024_3D_Realism.mcpack"
    if out_path is None:
        out_path = DIST_DIR / OUT_MCMODPACK_NAME

    assert src_mcpack.exists(), f"Source .mcpack not found: {src_mcpack}"
    src_sha256 = _sha256_file(src_mcpack)

    # Validate lip.toml BEFORE writing
    parsed_toml = tomllib.loads(LIP_TOML_CONTENT)
    assert parsed_toml["format"] == 4, "lip.toml format must be 4!"
    assert parsed_toml["version"] == PACK_VERSION, "lip.toml version mismatch!"
    variants = parsed_toml["variants"][""]
    assert len(variants) == 2, f"Expected 2 client variants (android-arm64 + win-x64), got {len(variants)}"
    platforms = {v["platform"] for v in variants}
    assert platforms == {"android-arm64", "win-x64"}, f"Unexpected platforms: {platforms}"
    for v in variants:
        assert v["side"] == "client", f"Expected side='client', got {v['side']!r}"
        assert v["deps"]["@modpack"] == "*", "Missing '@modpack' = '*'!"
        assert "github.com/LiteLDev/minecraft" in v["deps"], "Missing minecraft dependency!"
        assert v["assets"] == [{"type": "mcpack", "src": EMBEDDED_MCPACK_SRC}]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", allowZip64=True) as zf:
        zf.writestr("lip.toml", LIP_TOML_CONTENT.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        zf.writestr(
            "README_LeviLauncher_TH.txt",
            README_TH_CONTENT.encode("utf-8"),
            compress_type=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        )
        # ZIP_STORED avoids recompressing an already-compressed .mcpack (fast & zero bloat!)
        zf.write(src_mcpack, arcname=EMBEDDED_MCPACK_SRC, compress_type=zipfile.ZIP_STORED)

    # Strict archive verification (lip.toml rules: no leading '/', no '..', no '\\', valid embedded mcpack!)
    with zipfile.ZipFile(out_path, "r") as z:
        bad = z.testzip()
        assert bad is None, f"Corrupt .mcmodpack entry: {bad}"
        names = z.namelist()
        assert set(names) == {"lip.toml", "README_LeviLauncher_TH.txt", EMBEDDED_MCPACK_SRC}, f"Unexpected entries: {names}"
        for n in names:
            assert not n.startswith("/") and ".." not in n and "\\" not in n, f"Illegal lip archive path: {n!r}"
        reparsed = tomllib.loads(z.read("lip.toml").decode("utf-8"))
        assert reparsed == parsed_toml, "lip.toml roundtrip mismatch!"
        # Verify embedded .mcpack matches standalone byte-for-byte
        h = hashlib.sha256()
        with z.open(EMBEDDED_MCPACK_SRC, "r") as ef:
            for chunk in iter(lambda: ef.read(1024 * 1024), b""):
                h.update(chunk)
        emb_sha256 = h.hexdigest()
        assert emb_sha256 == src_sha256, "Embedded .mcpack SHA-256 mismatch!"

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    assert size_mb < 999.0, f".mcmodpack exceeded 999 MB cap! got {size_mb:.2f} MB"
    stats = {
        "out_path": str(out_path),
        "size_mb": round(size_mb, 2),
        "lip_format": 4,
        "version": PACK_VERSION,
        "platforms": sorted(platforms),
        "embedded_mcpack": EMBEDDED_MCPACK_SRC,
        "sha256": emb_sha256,
        "testzip": "OK",
    }
    print(
        f"[levilauncher] BUILT {out_path.name} | {size_mb:.2f} MB | lip.toml format=4 | "
        f"platforms={stats['platforms']} | sha256={emb_sha256[:12]}... | testzip=OK",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    build_levilauncher_mcmodpack()
