"""
verify_env.py - Self-verification audit for core-engine's Wave 2 deliverables:
  - 36 animated_flipbooks + flipbook_textures.json (root, vibrant, performance)
  - 36 environment_and_biomes textures (incl. water_caustics)
  - manifest.json, Vibrant Visuals JSONs, all 90 biomes/*.client_biome.json,
    and subpacks/{ultra,vibrant,performance} overrides.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Set

import numpy as np
from PIL import Image

PACK_ROOT = Path("/home/antigravity/vibrant_ultra_pack/pack")
INVENTORY_PATH = Path("/home/antigravity/vibrant_ultra_pack/ref/vanilla_inventory.json")

UUID_V4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$", re.I)


def _check_normal_img(path: Path) -> None:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    assert arr[..., 2].mean() > 200.0, f"Bad normal mean Z={arr[..., 2].mean():.1f} in {path}"
    v = (arr - 127.5) / 127.5
    lens = np.linalg.norm(v, axis=-1)
    assert 0.94 <= float(lens.min()) and float(lens.max()) <= 1.06, f"Non-unit normal in {path}: [{lens.min():.3f}, {lens.max():.3f}]"


def _check_texture_set(ts_path: Path, expect_normal: bool, expect_mers: bool, expected_size: tuple[int, int]) -> None:
    assert ts_path.exists(), f"Missing {ts_path}"
    doc = json.loads(ts_path.read_text(encoding="utf-8"))
    assert doc["format_version"] == "1.21.30", f"Wrong format_version in {ts_path}"
    ts = doc["minecraft:texture_set"]
    assert "color" in ts and "heightmap" not in ts
    assert not ("metalness_emissive_roughness" in ts and "metalness_emissive_roughness_subsurface" in ts)

    col_p = ts_path.parent / f"{ts['color']}.png"
    assert col_p.exists(), f"Missing referenced color {col_p}"
    with Image.open(col_p) as im:
        assert im.size == expected_size, f"Color size {im.size} != {expected_size} at {col_p}"
        arr = np.asarray(im)
        assert float(arr[..., :3].std()) > 0.5, f"Blank/solid color at {col_p}"

    mer_key = "metalness_emissive_roughness_subsurface" if expect_mers else "metalness_emissive_roughness"
    assert mer_key in ts, f"Expected {mer_key} in {ts_path}"
    mer_val = ts[mer_key]
    if isinstance(mer_val, str):
        mer_p = ts_path.parent / f"{mer_val}.png"
        assert mer_p.exists(), f"Missing referenced MER {mer_p}"
        with Image.open(mer_p) as mim:
            assert mim.size == expected_size, f"MER size {mim.size} != {expected_size} at {mer_p}"
            if expect_mers:
                assert mim.mode == "RGBA", f"MERS must be 4-ch RGBA at {mer_p}, got {mim.mode}"
                m_arr = np.asarray(mim)
                both = (m_arr[..., 0] > 0) & (m_arr[..., 3] > 0)
                assert not np.any(both), f"MERS M/S mutex violated on {both.sum()} px at {mer_p}"

    if expect_normal:
        assert "normal" in ts, f"Expected normal in {ts_path}"
        nrm_p = ts_path.parent / f"{ts['normal']}.png"
        assert nrm_p.exists(), f"Missing referenced normal {nrm_p}"
        with Image.open(nrm_p) as nim:
            assert nim.size == expected_size, f"Normal size {nim.size} != {expected_size} at {nrm_p}"
        _check_normal_img(nrm_p)
    else:
        assert "normal" not in ts, f"Performance texture_set MUST omit normal at {ts_path}"


def verify_all(pack_root: Path = PACK_ROOT) -> None:
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))

    # 1. Verify manifest.json
    man = json.loads((pack_root / "manifest.json").read_text(encoding="utf-8"))
    assert man["format_version"] == 2
    assert UUID_V4_RE.match(man["header"]["uuid"]), "Invalid header UUIDv4"
    assert UUID_V4_RE.match(man["modules"][0]["uuid"]), "Invalid module UUIDv4"
    assert man["header"]["uuid"] != man["modules"][0]["uuid"]
    assert man["header"]["min_engine_version"] == [1, 21, 120]
    assert "pbr" in man["capabilities"]
    sp_names = [s["folder_name"] for s in man["subpacks"]]
    assert sp_names == ["performance", "vibrant", "ultra"]
    assert len({s["memory_tier"] for s in man["subpacks"]}) == 3

    # 2. Verify Vibrant Visuals JSONs & collect identifiers
    ids: Dict[str, Set[str]] = {"atmo": set(), "light": set(), "grade": set(), "water": set(), "fog": set()}

    for p in (pack_root / "atmospherics").glob("*.json"):
        d = json.loads(p.read_text())
        assert d["format_version"] == "1.21.40"
        ids["atmo"].add(d["minecraft:atmosphere_settings"]["description"]["identifier"])

    offsets = set()
    for p in (pack_root / "lighting").glob("*.json"):
        d = json.loads(p.read_text())
        assert d["format_version"] == "1.21.80"
        ls = d["minecraft:lighting_settings"]
        ids["light"].add(ls["description"]["identifier"])
        offsets.add(ls["directional_lights"]["orbital"]["orbital_offset_degrees"])
    assert len(offsets) == 1, f"Non-uniform orbital_offset_degrees: {offsets}"

    ops = set()
    for p in (pack_root / "color_grading").glob("*.json"):
        d = json.loads(p.read_text())
        assert d["format_version"] == "1.21.90"
        cg = d["minecraft:color_grading_settings"]
        ids["grade"].add(cg["description"]["identifier"])
        ops.add(cg["tone_mapping"]["operator"])
    assert len(ops) == 1, f"Non-uniform tone_mapping.operator: {ops}"

    for sp_prefix in [Path("."), Path("subpacks/ultra"), Path("subpacks/vibrant"), Path("subpacks/performance")]:
        w_dir = pack_root / sp_prefix / "water"
        caustics_seen = set()
        waves_en_seen = set()
        for p in w_dir.glob("*.json"):
            raw = p.read_text()
            assert "sampleWidth" not in raw, f"Forbidden sampleWidth found in {p}"
            assert "biome_water_color_contribution" not in raw, f"1.26-only field found in {p}"
            d = json.loads(raw)
            assert d["format_version"] == "1.21.120"
            ws = d["minecraft:water_settings"]
            if sp_prefix == Path("."):
                ids["water"].add(ws["description"]["identifier"])
            waves_en_seen.add(ws["waves"]["enabled"])
            caustics_seen.add(json.dumps(ws["caustics"], sort_keys=True))
        assert len(waves_en_seen) == 1 and len(caustics_seen) == 1, f"Inconsistent water blend fields in {w_dir}"

    for p in (pack_root / "fogs").glob("*.json"):
        d = json.loads(p.read_text())
        assert d["format_version"] == "1.21.90"
        fs = d["minecraft:fog_settings"]
        ids["fog"].add(fs["description"]["identifier"])
        air_d = fs["volumetric"]["density"]["air"]
        if air_d.get("uniform"):
            assert "zero_density_height" not in air_d and "max_density_height" not in air_d
        else:
            assert air_d["max_density_height"] < air_d["zero_density_height"]

    # Check pbr/global.json, shadows/global.json, local_lighting, textures_list
    assert json.loads((pack_root / "pbr/global.json").read_text())["format_version"] == "1.21.40"
    assert json.loads((pack_root / "shadows/global.json").read_text())["format_version"] == "1.21.80"
    assert json.loads((pack_root / "local_lighting/local_lighting.json").read_text())["format_version"] == "1.21.120"
    tlist = json.loads((pack_root / "textures/textures_list.json").read_text())
    assert "textures/environment/water_caustics" in tlist

    # 3. Verify all 90 client biomes resolve every identifier
    biomes = inv["workers"]["environment_and_biomes"]["biomes"]
    assert len(biomes) == 90
    for b in biomes:
        bp = pack_root / b["file"]
        assert bp.exists(), f"Missing biome file {bp}"
        d = json.loads(bp.read_text())
        assert d["format_version"] == "1.21.120"
        comps = d["minecraft:client_biome"]["components"]
        assert comps["minecraft:fog_appearance"]["fog_identifier"] in ids["fog"]
        assert comps["minecraft:atmosphere_identifier"]["atmosphere_identifier"] in ids["atmo"]
        assert comps["minecraft:lighting_identifier"]["lighting_identifier"] in ids["light"]
        assert comps["minecraft:color_grading_identifier"]["color_grading_identifier"] in ids["grade"]
        assert comps["minecraft:water_identifier"]["water_identifier"] in ids["water"]
        for k in b.get("preserve_vanilla_components", {}):
            assert k in comps, f"Lost vanilla component {k} in {bp}"
    print(f"[PASS] VV configs + manifest + all 90 client biomes verified ({ {k: len(v) for k, v in ids.items()} })")

    # 4. Verify all 36 animated flipbooks + flipbook_textures.json
    flipbooks = inv["workers"]["animated_flipbooks"]
    assert len(flipbooks) == 36
    fb_root_json = {e["flipbook_texture"]: e for e in json.loads((pack_root / "textures/flipbook_textures.json").read_text())}
    fb_perf_json = {e["flipbook_texture"]: e for e in json.loads((pack_root / "subpacks/performance/textures/flipbook_textures.json").read_text())}

    for item in flipbooks:
        pp = item["pack_path"]
        is_mers = (item.get("pbr_mode") == "mers")
        assert pp in fb_root_json and len(fb_root_json[pp]["frames"]) == item["ultra_frames"], f"flipbook_textures.json mismatch for {pp}"
        assert pp in fb_perf_json and len(fb_perf_json[pp]["frames"]) == item["performance_frames"], f"perf flipbook_textures.json mismatch for {pp}"

        for prof, root_p, exp_nrm in [
            ("ultra", pack_root, True),
            ("vibrant", pack_root / "subpacks/vibrant", True),
            ("performance", pack_root / "subpacks/performance", False),
        ]:
            w, h = item["target_sizes"][prof]
            assert h <= 8192, f"Strip height {h} > 8192 on {pp} ({prof})"
            ts_p = root_p / f"{pp}.texture_set.json"
            _check_texture_set(ts_p, expect_normal=exp_nrm, expect_mers=is_mers, expected_size=(w, h))

        # Verify grayscale water tint compliance
        if item.get("tint_mode") == "grayscale_biome":
            arr = np.asarray(Image.open(pack_root / f"{pp}.png").convert("RGB"), dtype=np.int16)
            assert int(np.abs(arr[..., 0] - arr[..., 1]).max()) <= 2 and int(np.abs(arr[..., 1] - arr[..., 2]).max()) <= 2, f"Non-grayscale water {pp}"

    print(f"[PASS] All 36 animated flipbooks + flipbook_textures.json verified across Ultra/Vibrant/Performance")

    # 5. Verify all 36 environment_and_biomes textures (35 + water_caustics)
    eb = inv["workers"]["environment_and_biomes"]
    all_env = eb["textures"] + eb["custom_vv_textures"]
    assert len(all_env) == 36
    for item in all_env:
        pp = item["pack_path"]
        has_pbr = bool(item.get("has_pbr_texture_set", False))
        is_mers = ("smoke" in item["id"])
        for prof, root_p, exp_nrm in [
            ("ultra", pack_root, True),
            ("vibrant", pack_root / "subpacks/vibrant", True),
            ("performance", pack_root / "subpacks/performance", False),
        ]:
            w, h = item["target_sizes"][prof]
            if has_pbr:
                _check_texture_set(root_p / f"{pp}.texture_set.json", expect_normal=exp_nrm, expect_mers=is_mers, expected_size=(w, h))
            else:
                img_p = root_p / f"{pp}.png"
                assert img_p.exists(), f"Missing {img_p}"
                with Image.open(img_p) as im:
                    assert im.size == (w, h), f"Env size {im.size} != {(w, h)} at {img_p}"
                    arr = np.asarray(im.convert("RGBA"))
                    assert float(arr[..., :3].std()) > 0.5, f"Blank env texture {img_p}"

    print(f"[PASS] All 36 environment/sky/colormap/particle/caustics textures verified across Ultra/Vibrant/Performance")

    # 6. Verify ZERO forbidden fake shader files anywhere in pack/
    forbidden = list(pack_root.rglob("*.glsl")) + list(pack_root.rglob("*.fsh")) + list(pack_root.rglob("*.vsh")) + list(pack_root.rglob("*.hlsl")) + list(pack_root.rglob("*.material.bin"))
    assert not forbidden, f"Forbidden fake shader files found: {forbidden}"
    print("[PASS] Zero forbidden shader files (.glsl/.fsh/.vsh/.hlsl/.material.bin)")
    print("\nALL ENVIRONMENT, FLIPBOOKS & VIBRANT VISUALS SELF-CHECKS PASSED!")


if __name__ == "__main__":
    verify_all()
