"""
test_core.py - Comprehensive unit test & performance benchmark suite for
generator.core procedural PBR graphics engine.

Run:
    PYTHONPATH=/home/antigravity/vibrant_ultra_pack python3 -m generator.core.test_core
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

# Ensure pack root is importable when executed directly
_PACK_ROOT = Path(__file__).resolve().parents[2]
if str(_PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACK_ROOT))

from generator.core import (
    HAS_FASTNOISE,
    ExportConfig,
    PBRMaterial,
    add_micro_detail,
    anisotropic_grain,
    apply_cavity_ao,
    apply_edge_highlight,
    apply_uv_mask,
    bleed_rgb_into_transparent,
    blend_materials,
    build_flipbook_strip,
    color_ramp,
    compute_aspect_target_size,
    domain_warp_fbm,
    fbm,
    fbm_3d_loop,
    height_blend,
    height_to_normal,
    load_vanilla_ref,
    masonry_grid,
    pack_mer,
    renormalize_normal,
    ridged_fbm,
    turbulence,
    upscale_vanilla_guide,
    value_fbm,
    vibrant_harmonize,
    voronoi,
    weave_pattern,
    worley_3d_loop,
    write_texture_set,
)


def _seam_ratio(arr: np.ndarray) -> Tuple[float, float]:
    """
    Compute (x_seam_ratio, y_seam_ratio) testing periodic wrap continuity across
    X=0/W-1 and Y=0/H-1 against local adjacent & interior pixel-to-pixel gradients.
    A perfectly seamless periodic tile has ratios <= 1.35 (any seam spikes >> 2.0).
    """
    a = arr.astype(np.float32)
    dx_int = float(np.sqrt(np.mean((a[:, 1:] - a[:, :-1]) ** 2)))
    dx_adj = float(np.sqrt(np.mean((a[:, 1] - a[:, 0]) ** 2)))
    dx_wrap = float(np.sqrt(np.mean((a[:, 0] - a[:, -1]) ** 2)))

    dy_int = float(np.sqrt(np.mean((a[1:, :] - a[:-1, :]) ** 2)))
    dy_adj = float(np.sqrt(np.mean((a[1, :] - a[0, :]) ** 2)))
    dy_wrap = float(np.sqrt(np.mean((a[0, :] - a[-1, :]) ** 2)))

    ref_x = max(dx_int, dx_adj)
    ref_y = max(dy_int, dy_adj)
    rx = dx_wrap / max(ref_x, 1e-6) if ref_x > 1e-6 else 1.0
    ry = dy_wrap / max(ref_y, 1e-6) if ref_y > 1e-6 else 1.0
    return rx, ry


def _check_normal_validity(nrm: np.ndarray, label: str) -> None:
    assert nrm.dtype == np.uint8 and nrm.ndim == 3 and nrm.shape[2] == 3, f"{label}: bad shape/dtype {nrm.shape} {nrm.dtype}"
    assert int(nrm[..., 2].min()) >= 128, f"{label}: negative Z normal found (min B={nrm[..., 2].min()})"
    v = (nrm.astype(np.float32) - 127.5) / 127.5
    lengths = np.linalg.norm(v, axis=-1)
    min_l, max_l, mean_l = float(lengths.min()), float(lengths.max()), float(lengths.mean())
    assert 0.96 <= min_l and max_l <= 1.04 and abs(mean_l - 1.0) < 0.015, (
        f"{label}: invalid normal unit lengths min={min_l:.4f} mean={mean_l:.4f} max={max_l:.4f}"
    )


def test_c_library_loaded() -> None:
    assert HAS_FASTNOISE, "_fastnoise.so failed to load! Must compile C OpenMP library."
    print("[PASS] _fastnoise.so C/OpenMP library loaded")


def test_seamless_2d_generators() -> None:
    N = 1028
    cases = {
        "fbm": fbm(N, period=8, octaves=5, seed=11),
        "ridged_fbm": ridged_fbm(N, period=8, octaves=5, seed=22),
        "turbulence": turbulence(N, period=8, octaves=5, seed=33),
        "value_fbm": value_fbm(N, period=12, octaves=4, seed=44),
        "domain_warp_1": domain_warp_fbm(N, period=8, octaves=5, warp_amp=0.14, seed=55, warp_levels=1),
        "domain_warp_2": domain_warp_fbm(N, period=6, octaves=4, warp_amp=0.12, seed=66, warp_levels=2),
        "voronoi_f1": voronoi(N, cells=8, jitter=0.85, seed=77, warp_amp=0.04).f1,
        "voronoi_edge": voronoi(N, cells=8, jitter=0.85, seed=77, warp_amp=0.04).edge,
        "aniso_wood": anisotropic_grain(N, direction="horizontal", freq_along=4, freq_across=36, ring_freq=6, seed=88),
        "aniso_bark": anisotropic_grain(N, direction="vertical", freq_along=4, freq_across=28, seed=99),
        "masonry_even": masonry_grid(N, rows=4, cols=2, stagger=0.5, warp_amp=0.01, seed=101).height,
        "masonry_odd_jit": masonry_grid(N, rows=5, cols=3, stagger=0.33, jitter=0.25, seed=102).height,
        "weave": weave_pattern(N, threads_x=24, threads_y=24, seed=103)[0],
    }

    for name, field in cases.items():
        assert field.shape == (N, N) and field.dtype == np.float32, f"{name}: wrong shape/dtype"
        assert np.isfinite(field).all(), f"{name}: non-finite values"
        rx, ry = _seam_ratio(field)
        assert rx < 1.45 and ry < 1.45, f"{name}: seam detected! rx={rx:.3f}, ry={ry:.3f}"

    # Also verify periodic normal map seam continuity
    h = cases["domain_warp_1"]
    nrm = height_to_normal(h, strength=3.5, periodic=True)
    _check_normal_validity(nrm, "periodic_1028_normal")
    nrx, nry = _seam_ratio(nrm)
    assert nrx < 1.45 and nry < 1.45, f"normal seam detected! rx={nrx:.3f}, ry={nry:.3f}"
    print(f"[PASS] Seamless 1028x1028 continuity verified across all 13 generators + normal map (nrm seam ratio: {nrx:.2f}x, {nry:.2f}x)")


def test_normal_map_directx_convention() -> None:
    # 1. Flat heightmap must yield exact neutral (128, 128, 255)
    flat = np.full((128, 128), 0.5, dtype=np.float32)
    n_flat = height_to_normal(flat, strength=3.0, periodic=True)
    assert np.all(n_flat[..., 0] == 128) and np.all(n_flat[..., 1] == 128) and np.all(n_flat[..., 2] == 255), (
        f"Flat normal mismatch: got unique {np.unique(n_flat.reshape(-1, 3), axis=0)}"
    )

    # 2. Raised Gaussian bump centered at (0.5, 0.5) in normalized UV space
    def _make_bump(sz: int) -> np.ndarray:
        yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32) / float(sz)
        r2 = ((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / (0.12 ** 2)
        return np.exp(-r2).astype(np.float32)

    bump_256 = _make_bump(256)
    bump_1028 = _make_bump(1028)

    n_dx = height_to_normal(bump_256, strength=6.0, periodic=False, convention="directx")
    _check_normal_validity(n_dx, "bump_directx")
    # Sample at u = 0.5 + 0.08 (right slope), u = 0.5 - 0.08 (left slope), etc.
    c, off = 128, int(round(0.08 * 256))
    assert n_dx[c, c + off, 0] > 165, f"Expected R > 165 on right slope, got {n_dx[c, c + off, 0]}"
    assert n_dx[c, c - off, 0] < 90, f"Expected R < 90 on left slope, got {n_dx[c, c - off, 0]}"
    # DirectX (-Y green-down): bottom slope has G > 128, top slope has G < 128
    assert n_dx[c + off, c, 1] > 165, f"DirectX bottom slope expected G > 165, got {n_dx[c + off, c, 1]}"
    assert n_dx[c - off, c, 1] < 90, f"DirectX top slope expected G < 90, got {n_dx[c - off, c, 1]}"

    # Resolution invariance: same physical bump at 1028x1028 yields matching slope angle
    n_dx_1028 = height_to_normal(bump_1028, strength=6.0, periodic=False, convention="directx")
    c2, off2 = 514, int(round(0.08 * 1028))
    assert abs(int(n_dx_1028[c2, c2 + off2, 0]) - int(n_dx[c, c + off, 0])) <= 3, (
        f"Scale invariance drift: 256->{n_dx[c, c + off, 0]} vs 1028->{n_dx_1028[c2, c2 + off2, 0]}"
    )

    # OpenGL flips green polarity
    n_gl = height_to_normal(bump_256, strength=6.0, periodic=False, convention="opengl")
    assert n_gl[c - off, c, 1] > 165 and n_gl[c + off, c, 1] < 90, "OpenGL green channel flip failed"

    # Re-normalization recovers unit vectors after artificial shrinkage
    shrunk = np.clip((n_dx.astype(np.float32) - 127.5) * 0.6 + 127.5, 0, 255).astype(np.uint8)
    renorm = renormalize_normal(shrunk)
    _check_normal_validity(renorm, "renormalized")
    print("[PASS] DirectX (-Y green-down) normal map polarity, flat neutral (128,128,255), scale invariance, and re-normalization verified")


def test_mer_mers_packing_and_export() -> None:
    N = 1028
    # Verify MERS mutual exclusion rule
    m = np.array([[0.9, 0.2], [0.5, 0.0]], dtype=np.float32)
    e = np.array([[0.0, 0.4], [0.0, 1.0]], dtype=np.float32)
    r = np.array([[0.3, 0.7], [0.8, 0.2]], dtype=np.float32)
    s = np.array([[0.3, 0.8], [0.5, 0.6]], dtype=np.float32)
    mers = pack_mer(m, e, r, subsurface=s, enforce_mers_mutex=True)
    assert mers.shape == (2, 2, 4)
    # [0,0]: M(0.9) > S(0.3) -> M wins, S=0
    assert mers[0, 0, 0] > 200 and mers[0, 0, 3] == 0
    # [0,1]: S(0.8) > M(0.2) -> S wins, M=0
    assert mers[0, 1, 0] == 0 and mers[0, 1, 3] > 200
    # [1,0]: tie (0.5 == 0.5) -> subsurface wins per Bedrock spec, M=0
    assert mers[1, 0, 0] == 0 and mers[1, 0, 3] >= 127

    # Full end-to-end 1028x1028 export with ExportConfig (MER block + MERS foliage block)
    with tempfile.TemporaryDirectory() as tmp:
        pack_root = Path(tmp) / "vibrant_pack"
        cfg = ExportConfig.default(pack_root)
        blocks_dir = pack_root / "textures" / "blocks"

        h_stone = 0.6 * fbm(N, period=8, octaves=5, seed=1) + 0.4 * ridged_fbm(N, period=12, octaves=4, seed=2)
        alb = color_ramp(h_stone, [(0.0, "#4e535b"), (0.5, "#7e8590"), (1.0, "#b2bac6")])
        alb = apply_cavity_ao(alb, h_stone, strength=0.22)
        alb = apply_edge_highlight(alb, h_stone, strength=0.12)
        alb, h_stone = add_micro_detail(alb, h_stone, seed=3)
        alb = vibrant_harmonize(alb, saturation=1.10)

        # 1) Opaque MER block with spatially varying roughness
        mat_stone = PBRMaterial(
            albedo=alb,
            height=h_stone,
            metallic=0.0,
            emissive=0.0,
            roughness=np.clip(0.55 + 0.35 * (1.0 - h_stone), 0.1, 0.98).astype(np.float32),
            normal_strength=3.2,
        )
        res = write_texture_set(blocks_dir, "stone", mat_stone, config=cfg)

        # Verify exact dimensions across all 3 profiles
        expected_dims = {"ultra": (1028, 1028), "vibrant": (256, 256), "performance": (128, 128)}
        for prof_name, (eh, ew) in expected_dims.items():
            files = res[prof_name]
            with Image.open(files["color"]) as im:
                assert im.size == (ew, eh), f"{prof_name} color size {im.size} != {(ew, eh)}"
            ts = json.loads(files["texture_set"].read_text(encoding="utf-8"))
            assert ts["format_version"] == "1.21.30"
            tset = ts["minecraft:texture_set"]
            assert tset["color"] == "stone"
            assert "heightmap" not in tset
            assert "metalness_emissive_roughness" in tset
            assert "metalness_emissive_roughness_subsurface" not in tset

            if prof_name in ("ultra", "vibrant"):
                assert "normal" in tset and tset["normal"] == "stone_normal"
                with Image.open(files["normal"]) as nim:
                    assert nim.size == (ew, eh)
                    _check_normal_validity(np.asarray(nim), f"{prof_name}_normal")
                with Image.open(files["mer"]) as mim:
                    assert mim.size == (ew, eh) and mim.mode == "RGB"
            else:
                # Performance profile MUST omit "normal" so root 1028 normal isn't loaded!
                assert "normal" not in tset, "performance subpack must omit normal in texture_set.json"
                assert "normal" not in files

        # 2) RGBA MERS block with uniform MER in performance mode (compact JSON array)
        rgba = np.empty((N, N, 4), dtype=np.uint8)
        rgba[..., :3] = alb
        rgba[..., 3] = np.where(h_stone > 0.3, 255, 0).astype(np.uint8)
        mat_leaf = PBRMaterial(
            albedo=rgba,
            height=h_stone,
            metallic=0.0,
            emissive=0.0,
            roughness=0.72,
            subsurface=0.45,
        )
        res_leaf = write_texture_set(blocks_dir, "oak_leaves", mat_leaf, config=cfg)
        ts_u = json.loads(res_leaf["ultra"]["texture_set"].read_text(encoding="utf-8"))
        assert ts_u["minecraft:texture_set"]["metalness_emissive_roughness_subsurface"] == "oak_leaves_mers"
        with Image.open(res_leaf["ultra"]["mer"]) as mim:
            assert mim.mode == "RGBA" and mim.size == (1028, 1028)
        ts_p = json.loads(res_leaf["performance"]["texture_set"].read_text(encoding="utf-8"))
        # Uniform MERS collapses to compact 4-int JSON array in performance subpack!
        mers_perf = ts_p["minecraft:texture_set"]["metalness_emissive_roughness_subsurface"]
        assert isinstance(mers_perf, list) and len(mers_perf) == 4, f"Expected compact uniform MERS list, got {mers_perf}"

    print("[PASS] MER/MERS packing, mutex rule, ExportConfig (1028 / 256 / 128), and .texture_set.json schema verified")


def test_atlas_uv_and_flipbook() -> None:
    # 1. Synthetic vanilla 64x32 entity texture with two UV islands & transparent gap
    with tempfile.TemporaryDirectory() as tmp:
        van_path = Path(tmp) / "cow.png"
        van = np.zeros((32, 64, 4), dtype=np.uint8)
        van[4:16, 4:24] = [140, 95, 65, 255]    # island 1: brown body
        van[8:28, 34:56] = [235, 225, 215, 255] # island 2: cream patch
        Image.fromarray(van, mode="RGBA").save(van_path)

        ref = load_vanilla_ref(van_path)
        assert (ref.width, ref.height) == (64, 32) and ref.has_transparency
        islands = ref.extract_uv_islands()
        assert len(islands) == 2, f"Expected 2 UV islands, found {len(islands)}"

        guide = upscale_vanilla_guide(ref, target_size=1028, alpha_mode="cutout")
        assert (guide.target_h, guide.target_w) == (514, 1028), f"Aspect mismatch: {(guide.target_h, guide.target_w)}"
        # Verify zero black halo on transparent side near island boundary
        assert guide.guide_rgb[0, 0].sum() > 100, "RGB edge-bleed failed to fill transparent margin"

        fur_h = anisotropic_grain((514, 1028), direction="vertical", freq_along=8, freq_across=48, seed=7)
        raw_mat = PBRMaterial(
            albedo=guide.guide_rgb,
            height=fur_h,
            metallic=0.2,
            emissive=0.3,
            roughness=0.8,
            periodic=False,
        )
        masked = apply_uv_mask(raw_mat, guide.alpha_u8)
        outside = guide.alpha_u8 == 0
        assert np.all(masked.albedo[outside, 3] == 0)
        assert np.all(masked.albedo[outside, :3].sum(axis=-1) > 100), "Mipmap RGB bleed missing on masked albedo"
        assert np.all(masked.emissive[outside] == 0.0) and np.all(masked.metallic[outside] == 0.0)
        assert np.all(masked.normal[outside] == np.array([128, 128, 255], dtype=np.uint8))

        # Test non-square subpack export preserves 2:1 aspect ratio
        pack_root = Path(tmp) / "pack"
        cfg = ExportConfig.default(pack_root)
        res_mob = write_texture_set(pack_root / "textures/entity/cow", "cow", masked, config=cfg)
        assert Image.open(res_mob["ultra"]["color"]).size == (1028, 514)
        assert Image.open(res_mob["vibrant"]["color"]).size == (256, 128)
        assert Image.open(res_mob["performance"]["color"]).size == (128, 64)

        # 2. Animated 3D looping flipbook strip (16 frames x 256x256 -> 4096x256 <= 8192)
        n_frames = 16
        fsize = 256
        frames = []
        for fi in range(n_frames):
            z = fi / float(n_frames)
            waves = fbm_3d_loop(fsize, z, period=(6, 6, 4), octaves=4, seed=42)
            caustics = worley_3d_loop(fsize, z, cells=(5, 5, 3), jitter=0.85, seed=99).edge
            h_f = np.clip(0.65 * waves + 0.35 * (1.0 - np.clip(caustics * 2.5, 0.0, 1.0)), 0.0, 1.0).astype(np.float32)
            col = color_ramp(h_f, [(0.0, "#0b4f8c"), (0.55, "#1d8fd4"), (1.0, "#a8f0ff")])
            frames.append(PBRMaterial(albedo=col, height=h_f, roughness=0.08, subsurface=0.35, normal_strength=2.5))

        strip, report = build_flipbook_strip(frames, max_texture_size=8192, check_loop=True)
        assert strip.shape == (fsize * n_frames, fsize)
        assert report.is_seamless and report.continuity_ratio < 1.35, f"Loop continuity poor: {report}"
        _check_normal_validity(strip.normal, "flipbook_strip_normal")

        # Verify GL_MAX_TEXTURE_SIZE guard raises when exceeded
        try:
            build_flipbook_strip(frames, max_texture_size=2048, auto_fit=False, check_loop=True)
            raise AssertionError("Expected ValueError for strip > max_texture_size")
        except ValueError:
            pass

        # Verify auto_fit scales safely under limit
        strip_fit, _ = build_flipbook_strip(frames, max_texture_size=2048, auto_fit=True, check_loop=True)
        assert strip_fit.shape[0] <= 2048 and strip_fit.shape == (128 * n_frames, 128)

        # Verify flipbook subpack resize keeps 16 frames cleanly
        res_fb = write_texture_set(pack_root / "textures/blocks", "water_still", strip, config=cfg)
        assert Image.open(res_fb["vibrant"]["color"]).size == (256, 256 * n_frames)
        assert Image.open(res_fb["performance"]["color"]).size == (128, 128 * n_frames)

    print(
        f"[PASS] Atlas UV masking (1028x514 -> 256x128 -> 128x64) & 3D looping flipbook "
        f"(16f, loop ratio={report.continuity_ratio:.3f}, GL_MAX_TEXTURE_SIZE guarded) verified"
    )


def run_benchmarks() -> None:
    N = 1028
    # Warm up OpenMP thread pool
    _ = fbm(256, period=8, octaves=3, seed=0)

    print("\n--- Performance Benchmarks at 1028 x 1028 (4 CPU cores, OpenMP) ---")

    def bench(label: str, fn):
        t0 = time.perf_counter()
        res = fn()
        dt = (time.perf_counter() - t0) * 1000.0
        print(f"  {label:<34s}: {dt:6.1f} ms")
        return res, dt

    h_fbm, _ = bench("fbm (5 octaves)", lambda: fbm(N, period=8, octaves=5, seed=10))
    bench("ridged_fbm (5 octaves)", lambda: ridged_fbm(N, period=8, octaves=5, seed=11))
    bench("domain_warp_fbm (5+3 oct, 1-lvl)", lambda: domain_warp_fbm(N, period=8, octaves=5, warp_octaves=3, seed=12))
    bench("voronoi (F1+F2+exact edge+id)", lambda: voronoi(N, cells=8, jitter=0.85, seed=13))
    bench("masonry_grid (4x2 + bevel + UV)", lambda: masonry_grid(N, rows=4, cols=2, seed=14))
    bench("anisotropic_grain (wood + rings)", lambda: anisotropic_grain(N, direction="horizontal", ring_freq=6, seed=15))
    bench("height_to_normal (Scharr 3x3)", lambda: height_to_normal(h_fbm, strength=3.0, periodic=True))
    bench("fbm_3d_loop (256x256 frame)", lambda: fbm_3d_loop(256, 0.25, period=(6, 6, 4), octaves=4, seed=16))
    bench("worley_3d_loop (256x256 frame)", lambda: worley_3d_loop(256, 0.25, cells=(5, 5, 3), seed=17))

    # Full realistic illustrated-HD 1028x1028 PBR material synthesis (e.g. mossy cobblestone)
    t0 = time.perf_counter()
    v = voronoi(N, cells=7, jitter=0.88, seed=201, warp_amp=0.035, warp_period=6)
    rock_detail = fbm(N, period=12, octaves=5, seed=202)
    cracks = ridged_fbm(N, period=16, octaves=4, seed=203)
    cobble_h = np.clip(
        np.sqrt(np.clip(v.edge * 3.8, 0.0, 1.0)) * (0.72 + 0.18 * v.cell_id) + 0.14 * rock_detail - 0.08 * (1.0 - cracks),
        0.0, 1.0,
    ).astype(np.float32)
    albedo = color_ramp(
        np.clip(0.55 * rock_detail + 0.30 * v.cell_id + 0.15 * cobble_h, 0.0, 1.0),
        [(0.0, "#464c54"), (0.35, "#6b737d"), (0.7, "#8c949e"), (1.0, "#b6bec7")],
    )
    albedo = apply_cavity_ao(albedo, cobble_h, strength=0.25)
    albedo = apply_edge_highlight(albedo, cobble_h, strength=0.14)
    albedo, cobble_h = add_micro_detail(albedo, cobble_h, seed=204)
    albedo = vibrant_harmonize(albedo, saturation=1.10, contrast=1.06)
    rough = np.clip(0.58 + 0.34 * (1.0 - cobble_h), 0.15, 0.96).astype(np.float32)
    mat = PBRMaterial(albedo=albedo, height=cobble_h, metallic=0.0, emissive=0.0, roughness=rough, normal_strength=3.5)
    _ = mat.resolve_normal()
    _ = mat.pack_mer()
    synth_s = time.perf_counter() - t0
    print(f"\n  FULL 1028x1028 PBR SYNTHESIS (albedo + height + normal + MER): {synth_s * 1000.0:.1f} ms ({synth_s:.3f} s)")
    assert synth_s < 0.30, f"Synthesis exceeded 0.30s budget: {synth_s:.3f}s"

    # Full end-to-end including PNG/JSON export across Ultra + Vibrant + Performance
    with tempfile.TemporaryDirectory() as tmp:
        cfg = ExportConfig.default(Path(tmp) / "pack")
        t1 = time.perf_counter()
        write_texture_set(Path(tmp) / "pack/textures/blocks", "cobblestone", mat, config=cfg)
        export_s = time.perf_counter() - t1
        print(f"  MULTI-PROFILE EXPORT (Ultra 1028 + Vibrant 256 + Perf 128 PNG/JSON): {export_s * 1000.0:.1f} ms ({export_s:.3f} s)")
        print(f"  TOTAL END-TO-END (synthesis + 3-profile disk write): {(synth_s + export_s) * 1000.0:.1f} ms")


def test_rgba_premultiply_and_low_alpha_regression() -> None:
    """Regression suite for #14: Pillow RGBA premultiply & wolf/sheep/emissive low-alpha bugs."""
    with tempfile.TemporaryDirectory() as tmp:
        pack_root = Path(tmp) / "pack"
        cfg = ExportConfig.default(pack_root)
        # Force non-compact performance MER too so we verify both 256 & 128 MERS PNGs
        cfg.subpacks[1].compact_uniform_mer = False

        # 1) MERS where left half is metallic/non-SSS (M=220, R=60, S=0) and right half is SSS (M=0, R=200, S=140)
        #    Plus a patch with M=0, E=0, R=200, S=0 (formerly wiped to [0,0,0,0] by Pillow RGBA resize!)
        N = 512
        alb = np.full((N, N, 3), [160, 130, 110], dtype=np.uint8)
        met = np.zeros((N, N), dtype=np.float32)
        met[:, : N // 3] = 0.86
        rgh = np.full((N, N), 200.0 / 255.0, dtype=np.float32)
        rgh[:, : N // 3] = 60.0 / 255.0
        sub = np.zeros((N, N), dtype=np.float32)
        sub[:, 2 * N // 3 :] = 140.0 / 255.0
        mat_mers = PBRMaterial(albedo=alb, height=fbm(N, period=4, octaves=2), metallic=met, emissive=0.0, roughness=rgh, subsurface=sub)
        res_mers = write_texture_set(pack_root / "textures/blocks", "mers_reg", mat_mers, config=cfg)

        for sp in ("vibrant", "performance"):
            m_im = np.asarray(Image.open(res_mers[sp]["mer"]).convert("RGBA"))
            w_sp = m_im.shape[1]
            # Middle strip has S=0, M=0, R=200 -> MUST keep R≈200 (never wiped to 0!)
            mid_px = m_im[w_sp // 2, w_sp // 2]
            assert 195 <= int(mid_px[2]) <= 205 and int(mid_px[3]) == 0, f"{sp} MERS S=0 wiped RGB! got {mid_px}"
            # Left strip has M≈220, S=0 -> MUST keep M≈220 & R≈60!
            left_px = m_im[w_sp // 2, w_sp // 8]
            assert left_px[0] > 200 and 55 <= left_px[2] <= 65 and left_px[3] == 0, f"{sp} MERS metal wiped! got {left_px}"
            # Verify M/S mutex across ENTIRE resized MERS image (never both > 0!)
            both_pos = (m_im[..., 0] > 0) & (m_im[..., 3] > 0)
            assert not np.any(both_pos), f"{sp} MERS mutex violated on {both_pos.sum()} pixels after resize!"

        # 2) grass_side overlay_alpha_mask: alpha=0 carries brown dirt [134, 96, 67], alpha=255 carries gray grass [180, 180, 180]
        gs = np.empty((N, N, 4), dtype=np.uint8)
        gs[..., :3] = [134, 96, 67]
        gs[..., 3] = 0
        gs[: N // 3, :, :3] = [180, 180, 180]
        gs[: N // 3, :, 3] = 255
        mat_gs = PBRMaterial(albedo=gs, height=fbm(N, period=4, octaves=2), roughness=0.85)
        res_gs = write_texture_set(pack_root / "textures/blocks", "grass_side", mat_gs, config=cfg)
        for sp in ("vibrant", "performance"):
            g_im = np.asarray(Image.open(res_gs[sp]["color"]).convert("RGBA"))
            h_sp = g_im.shape[0]
            # Dirt region (alpha=0) MUST keep brown RGB [134, 96, 67], NEVER wiped to [0,0,0]!
            dirt_px = g_im[int(h_sp * 0.75), h_sp // 2]
            assert int(dirt_px[3]) == 0 and abs(int(dirt_px[0]) - 134) <= 3 and abs(int(dirt_px[1]) - 96) <= 3, (
                f"{sp} grass_side alpha=0 dirt RGB corrupted: {dirt_px}"
            )
            # Discrete alpha mask MUST only contain {0, 255}
            assert set(np.unique(g_im[..., 3]).tolist()).issubset({0, 255}), f"{sp} grass_side alpha blurred!"

        # 3) wolf_ashen_tame dye_alpha_mask (alpha=1 body fur, alpha=255 collar, alpha=0 empty margin)
        wolf_van = Path(tmp) / "wolf_ashen_tame.png"
        w_raw = np.zeros((32, 64, 4), dtype=np.uint8)
        w_raw[4:20, 4:24] = [180, 120, 90, 1]     # body fur with alpha=1!
        w_raw[4:10, 26:36] = [230, 40, 40, 255]   # dyeable red collar with alpha=255!
        Image.fromarray(w_raw, mode="RGBA").save(wolf_van)

        ref = load_vanilla_ref(wolf_van)
        assert ref.opaque_mask[10, 10], "load_vanilla_ref missed alpha=1 wolf body pixel!"
        guide = upscale_vanilla_guide(ref, target_size=512, alpha_mode="cutout")
        assert guide.island_mask[10 * 8, 10 * 8], "upscale_vanilla_guide missed alpha=1 body!"
        body_rgb = guide.guide_rgb[10 * 8, 10 * 8]
        assert abs(int(body_rgb[0]) - 180) <= 3 and abs(int(body_rgb[1]) - 120) <= 3, (
            f"alpha=1 wolf body overwritten by bleed: {body_rgb}"
        )

        mat_wolf = apply_uv_mask(
            PBRMaterial(albedo=guide.guide_rgb, height=fbm((256, 512), period=4, octaves=2), roughness=0.78, periodic=False),
            guide.alpha_u8,
        )
        res_wolf = write_texture_set(pack_root / "textures/entity/wolf", "wolf_ashen_tame", mat_wolf, config=cfg)
        for sp in ("vibrant", "performance"):
            w_im = np.asarray(Image.open(res_wolf[sp]["color"]).convert("RGBA"))
            # Check discrete alpha preserved exactly {0, 1, 255} and body RGB intact (not blown up to [255,0,0]!)
            u_alpha = set(np.unique(w_im[..., 3]).tolist())
            assert u_alpha == {0, 1, 255}, f"{sp} wolf alpha corrupted: {u_alpha}"
            body_mask = w_im[..., 3] == 1
            mean_body = w_im[body_mask, :3].mean(axis=0)
            assert abs(mean_body[0] - 180) <= 5 and abs(mean_body[1] - 120) <= 5 and abs(mean_body[2] - 90) <= 5, (
                f"{sp} wolf alpha=1 RGB corrupted by premultiply: {mean_body}"
            )

    print("[PASS] Regression #14 verified: MERS S=0 preserved, M/S mutex after resize, grass_side alpha=0 dirt intact, wolf alpha=1 fur & discrete mask preserved")


def main() -> None:
    test_c_library_loaded()
    test_seamless_2d_generators()
    test_normal_map_directx_convention()
    test_mer_mers_packing_and_export()
    test_atlas_uv_and_flipbook()
    test_rgba_premultiply_and_low_alpha_regression()
    run_benchmarks()
    print("\nALL CORE ENGINE TESTS PASSED!")


if __name__ == "__main__":
    main()
