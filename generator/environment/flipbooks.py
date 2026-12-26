"""
flipbooks.py - Generates ALL 36 animated vertical flipbook PBR texture strips
listed in ref/vanilla_inventory.json["workers"]["animated_flipbooks"] plus
textures/flipbook_textures.json (root Ultra/Vibrant & subpacks/performance/).

Features:
- True 3D periodic time-looping procedural synthesis (fbm_3d_loop, worley_3d_loop,
  periodic flow advection) with zero spatial OR temporal seams.
- Per-frame periodic DirectX (-Y green-down) Scharr tangent-space normal maps
  computed BEFORE vertical stacking so block boundaries never bleed across frames.
- Strict Android GL_MAX_TEXTURE_SIZE <= 8192 compliance matching exact target_sizes
  in vanilla_inventory.json across Ultra (root), Vibrant (256), and Performance (128).
- Vanilla UV-aligned synthesis for structured blocks (lanterns, campfires, lit
  furnaces, sculk sensors/shriekers/catalysts) using generator.core.atlas.
"""

from __future__ import annotations

import copy
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from generator.core import (
    PBRMaterial,
    add_micro_detail,
    anisotropic_grain,
    apply_cavity_ao,
    apply_edge_highlight,
    bleed_rgb_into_transparent,
    color_ramp,
    domain_warp_fbm,
    fbm,
    fbm_3d_loop,
    height_to_normal,
    load_vanilla_ref,
    masonry_grid,
    pack_mer,
    renormalize_normal,
    ridged_fbm,
    smoothstep,
    upscale_vanilla_guide,
    vibrant_harmonize,
    voronoi,
    worley_3d_loop,
)
from generator.core.pbr import _build_texture_set_json, _resize_array, _save_png

PACK_ROOT = Path("/home/antigravity/vibrant_ultra_pack/pack")
VANILLA_RP = Path("/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack")
INVENTORY_PATH = Path("/home/antigravity/vibrant_ultra_pack/ref/vanilla_inventory.json")


def _strip_jsonc_comments(text: str) -> str:
    """Remove // and /* */ comments from Mojang's JSONC files safely."""
    out = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    lines = []
    for line in out.splitlines():
        # Strip // comments not inside quotes
        in_str = False
        esc = False
        cut = len(line)
        for idx, ch in enumerate(line):
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
            elif not in_str and ch == "/" and idx + 1 < len(line) and line[idx + 1] == "/":
                cut = idx
                break
        lines.append(line[:cut])
    return "\n".join(lines)


def _roll_periodic(arr: np.ndarray, shift_y: int = 0, shift_x: int = 0) -> np.ndarray:
    res = arr
    if shift_y != 0:
        res = np.roll(res, shift_y, axis=0)
    if shift_x != 0:
        res = np.roll(res, shift_x, axis=1)
    return res


def _load_vanilla_frames(vanilla_rel: str, n_out_frames: int, frame_size: int, alpha_mode: str = "cutout") -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Load vanilla vertical flipbook strip and sample `n_out_frames` evenly spaced
    frames, returning list of (guide_rgb, nearest_rgb, alpha_u8) at (frame_size, frame_size).
    """
    p = VANILLA_RP / vanilla_rel
    img = Image.open(p).convert("RGBA")
    rgba = np.asarray(img, dtype=np.uint8)
    vh, vw = rgba.shape[:2]
    n_van = max(1, vh // max(1, vw))
    fh_v = vh // n_van

    frames_out = []
    for i in range(n_out_frames):
        vi = int((i * n_van) // n_out_frames) % n_van
        sub = rgba[vi * fh_v : (vi + 1) * fh_v, :vw]
        bled = bleed_rgb_into_transparent(sub, alpha_threshold=0)
        rgb_img = Image.fromarray(np.ascontiguousarray(bled[..., :3]), mode="RGB")
        guide_rgb = np.asarray(rgb_img.resize((frame_size, frame_size), Image.Resampling.BICUBIC), dtype=np.uint8)
        nearest_rgb = np.asarray(rgb_img.resize((frame_size, frame_size), Image.Resampling.NEAREST), dtype=np.uint8)
        a_img = Image.fromarray(np.ascontiguousarray(sub[..., 3]), mode="L")
        if alpha_mode == "smooth":
            a_u8 = np.asarray(a_img.resize((frame_size, frame_size), Image.Resampling.LANCZOS), dtype=np.uint8)
        else:
            a_u8 = np.asarray(a_img.resize((frame_size, frame_size), Image.Resampling.NEAREST), dtype=np.uint8)
        frames_out.append((guide_rgb, nearest_rgb, a_u8))
    return frames_out


# ---------- Bespoke 3D-Looping Flipbook Frame Synthesizers ----------

def _synth_water(frame_size: int, n_frames: int, flowing: bool = False, cauldron: bool = False, seed: int = 100) -> List[PBRMaterial]:
    """
    Grayscale biome-tinted water strip (`water_still_grey`, `water_flow_grey`, `cauldron_water`).
    Neutral grayscale RGB (R=G=B in ~155..238) + translucent alpha (216..238) + silky MERS + wave normals.
    """
    frames: List[PBRMaterial] = []
    for fi in range(n_frames):
        z = fi / float(n_frames)
        # Dual-scale 3D periodic waves + cellular caustic glint
        p_xy = (6, 6) if not flowing else (8, 4)
        w1 = fbm_3d_loop(frame_size, z, period=(p_xy[0], p_xy[1], 4), octaves=4, persistence=0.52, seed=seed)
        w2 = fbm_3d_loop(frame_size, z, period=(p_xy[0] * 2, p_xy[1] * 2, 4), octaves=3, persistence=0.50, seed=seed + 37)
        c3 = worley_3d_loop(frame_size, z, cells=(5, 5, 3), jitter=0.85, seed=seed + 71, need_f2=True, need_edge=True, need_cell_id=False)
        caustic = np.power(np.clip(1.0 - c3.edge * 2.2, 0.0, 1.0), 2.2).astype(np.float32)

        if flowing:
            # Seamless downward flow advection (exact integer periodic shift across loop!)
            shift_y = int(round(z * frame_size))
            w1 = _roll_periodic(w1, shift_y=shift_y)
            w2 = _roll_periodic(w2, shift_y=shift_y * 2)
            caustic = _roll_periodic(caustic, shift_y=shift_y)

        h = np.clip(0.50 * w1 + 0.30 * w2 + 0.20 * caustic, 0.0, 1.0).astype(np.float32)
        # Neutral grayscale luminance calibrated for vibrant biome water tinting
        lum = np.clip(162.0 + 52.0 * h + 28.0 * caustic, 138.0, 248.0).astype(np.uint8)
        alpha = np.clip(218.0 + 20.0 * h + (6.0 if cauldron else 0.0), 210.0, 242.0).astype(np.uint8)

        rgba = np.empty((frame_size, frame_size, 4), dtype=np.uint8)
        rgba[..., 0] = lum
        rgba[..., 1] = lum
        rgba[..., 2] = lum
        rgba[..., 3] = alpha

        rgh = np.clip(0.06 + 0.06 * (1.0 - h), 0.04, 0.16).astype(np.float32)
        sub = np.clip(0.42 + 0.14 * caustic, 0.35, 0.62).astype(np.float32)
        nrm = height_to_normal(h, strength=2.4 if not flowing else 2.8, periodic=True)
        frames.append(PBRMaterial(albedo=rgba, height=h, metallic=0.0, emissive=0.0, roughness=rgh, subsurface=sub, normal=nrm))
    return frames


def _synth_lava(frame_size: int, n_frames: int, flowing: bool = False, with_alpha: bool = False, seed: int = 200) -> List[PBRMaterial]:
    """Incandescent churning magma veins with cooling basalt crust & intense selective emissive."""
    frames: List[PBRMaterial] = []
    for fi in range(n_frames):
        z = fi / float(n_frames)
        w_cells = worley_3d_loop(frame_size, z, cells=(5, 5, 3) if not flowing else (6, 4, 3), jitter=0.90, seed=seed, need_cell_id=True)
        conv = fbm_3d_loop(frame_size, z, period=(6, 6, 4), octaves=4, persistence=0.55, seed=seed + 53)
        turb = fbm_3d_loop(frame_size, z, period=(10, 10, 4), octaves=3, persistence=0.5, seed=seed + 97, mode="ridged")

        crust = smoothstep(0.14, 0.42, w_cells.edge + (conv - 0.5) * 0.28)
        heat = np.clip(1.0 - crust * 0.85 + 0.25 * turb, 0.0, 1.0).astype(np.float32)

        if flowing:
            shift_y = int(round(z * frame_size))
            heat = _roll_periodic(heat, shift_y=shift_y)
            crust = _roll_periodic(crust, shift_y=shift_y)
            turb = _roll_periodic(turb, shift_y=shift_y)

        albedo = color_ramp(
            heat,
            [
                (0.00, "#240c0a"),
                (0.22, "#59160a"),
                (0.45, "#b82d08"),
                (0.68, "#f26b0c"),
                (0.86, "#ffc42e"),
                (1.00, "#fff6c2"),
            ],
            smooth=True,
        )
        albedo = vibrant_harmonize(albedo, saturation=1.10, contrast=1.06)

        h = np.clip(0.35 + 0.50 * crust + 0.15 * turb, 0.0, 1.0).astype(np.float32)
        emi = np.clip(np.power(heat, 1.35) * 1.15, 0.05, 1.0).astype(np.float32)
        rgh = np.clip(0.24 + 0.62 * crust, 0.18, 0.90).astype(np.float32)
        nrm = height_to_normal(h, strength=3.2, periodic=True)

        if with_alpha:
            rgba = np.empty((frame_size, frame_size, 4), dtype=np.uint8)
            rgba[..., :3] = albedo
            rgba[..., 3] = 255
            alb_out = rgba
        else:
            alb_out = albedo
        frames.append(PBRMaterial(albedo=alb_out, height=h, metallic=0.0, emissive=emi, roughness=rgh, normal=nrm))
    return frames


def _synth_fire(frame_size: int, n_frames: int, soul: bool = False, seed: int = 300) -> List[PBRMaterial]:
    """Rising turbulent illustrated flame tongues with crisp alpha & bright selective emissive."""
    yy, xx = np.mgrid[0:frame_size, 0:frame_size].astype(np.float32) / float(frame_size)
    # Vertical flame envelope: dense hot base at bottom (y=1), wispy peaks rising toward top (y=0)
    y_up = yy  # 0 at top, 1 at bottom
    frames: List[PBRMaterial] = []
    stops = (
        [(0.0, "#092b3a"), (0.28, "#0f7ca6"), (0.55, "#28d6f5"), (0.80, "#9ef6ff"), (1.0, "#f2ffff")]
        if soul
        else [(0.0, "#5c0e04"), (0.28, "#c42c08"), (0.55, "#ff7812"), (0.80, "#ffd43b"), (1.0, "#fff8d6")]
    )

    for fi in range(n_frames):
        z = fi / float(n_frames)
        # Advect upward seamlessly by shifting periodic 3D turbulence upward by -z
        shift_y = -int(round(z * frame_size))
        n1 = _roll_periodic(fbm_3d_loop(frame_size, z, period=(6, 4, 4), octaves=4, seed=seed), shift_y=shift_y)
        n2 = _roll_periodic(fbm_3d_loop(frame_size, z, period=(12, 8, 4), octaves=3, seed=seed + 41, mode="turbulence"), shift_y=shift_y * 2)
        licks = 0.55 * n1 + 0.45 * n2

        # Horizontal tongue lobes so fire breaks into dramatic pointed tips
        lobe = 0.5 + 0.5 * np.sin(2.0 * np.pi * (xx * 3.0 + (n1 - 0.5) * 0.65))
        flame_density = y_up * 1.15 + licks * 0.62 + lobe * 0.18 - 0.68
        alpha_f = smoothstep(0.02, 0.24, flame_density)
        # Ensure very top pixels cleanly fade to 0 so fire doesn't clip harshly at top edge
        alpha_f *= smoothstep(0.01, 0.14, y_up)

        intensity = np.clip(flame_density * 1.25 + 0.20 * y_up, 0.0, 1.0).astype(np.float32)
        rgb = color_ramp(intensity, stops, smooth=True)
        rgba = np.empty((frame_size, frame_size, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = np.clip(np.rint(alpha_f * 255.0), 0, 255).astype(np.uint8)
        rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)

        h = np.clip(intensity * alpha_f, 0.0, 1.0).astype(np.float32)
        emi = np.clip(alpha_f * (0.65 + 0.35 * intensity), 0.0, 1.0).astype(np.float32)
        nrm = height_to_normal(h, strength=1.6, periodic=True)
        frames.append(PBRMaterial(albedo=rgba, height=h, metallic=0.0, emissive=emi, roughness=0.45, normal=nrm))
    return frames


def _synth_portal(frame_size: int, n_frames: int, respawn_anchor: bool = False, seed: int = 400) -> List[PBRMaterial]:
    """Hypnotic swirling ultraviolet/magenta dimensional portal plasma."""
    yy, xx = np.mgrid[0:frame_size, 0:frame_size].astype(np.float32) / float(frame_size)
    frames: List[PBRMaterial] = []
    for fi in range(n_frames):
        z = fi / float(n_frames)
        w1 = fbm_3d_loop(frame_size, z, period=(4, 4, 4), octaves=4, seed=seed)
        w2 = fbm_3d_loop(frame_size, z, period=(8, 8, 4), octaves=4, seed=seed + 29, mode="ridged")
        v3 = worley_3d_loop(frame_size, z, cells=(4, 4, 3), jitter=0.90, seed=seed + 61, need_edge=True, need_cell_id=False)

        # Periodic vortex wave
        ang = 2.0 * np.pi * z
        swirl = 0.5 + 0.5 * np.sin(2.0 * np.pi * (xx * 2.0 + yy * 2.0) + (w1 - 0.5) * 6.0 + ang)
        plasma = np.clip(0.42 * w2 + 0.35 * swirl + 0.23 * (1.0 - np.clip(v3.edge * 2.0, 0.0, 1.0)), 0.0, 1.0).astype(np.float32)

        stops = (
            [(0.0, "#1c0836"), (0.30, "#6218ad"), (0.58, "#b23cf2"), (0.82, "#f094ff"), (1.0, "#fff2c2")]
            if respawn_anchor
            else [(0.0, "#24064a"), (0.32, "#6c16bd"), (0.62, "#b53ef5"), (0.85, "#e68aff"), (1.0, "#ffe8ff")]
        )
        rgb = color_ramp(plasma, stops, smooth=True)

        if respawn_anchor:
            # Framed slightly by dark obsidian rim around outer border
            edge_d = np.minimum(np.minimum(xx, 1.0 - xx), np.minimum(yy, 1.0 - yy))
            rim = 1.0 - smoothstep(0.06, 0.14, edge_d)
            obs = color_ramp(w1, [(0.0, "#0b0714"), (1.0, "#221536")])
            rgb = np.clip(np.rint(rgb.astype(np.float32) * (1.0 - rim[..., None]) + obs.astype(np.float32) * rim[..., None]), 0, 255).astype(np.uint8)
            alpha = np.full((frame_size, frame_size), 255, dtype=np.uint8)
            emi = np.clip((1.0 - rim * 0.85) * (0.55 + 0.45 * plasma), 0.0, 1.0).astype(np.float32)
        else:
            alpha = np.clip(np.rint((0.68 + 0.28 * plasma) * 255.0), 155, 248).astype(np.uint8)
            emi = np.clip(0.55 + 0.45 * plasma, 0.45, 1.0).astype(np.float32)

        rgba = np.empty((frame_size, frame_size, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = alpha
        nrm = height_to_normal(plasma, strength=2.6, periodic=True)
        rgh = np.clip(0.14 + 0.22 * (1.0 - plasma), 0.10, 0.45).astype(np.float32)
        frames.append(PBRMaterial(albedo=rgba, height=plasma, metallic=0.0, emissive=emi, roughness=rgh, normal=nrm))
    return frames


def _synth_sea_lantern(frame_size: int, n_frames: int, seed: int = 500) -> List[PBRMaterial]:
    """Ornate beveled prismarine border framing a softly pulsing crystalline aquamarine core."""
    yy, xx = np.mgrid[0:frame_size, 0:frame_size].astype(np.float32) / float(frame_size)
    edge_d = np.minimum(np.minimum(xx, 1.0 - xx), np.minimum(yy, 1.0 - yy))
    border_mask = 1.0 - smoothstep(0.11, 0.15, edge_d)
    bevel_inner = smoothstep(0.11, 0.18, edge_d) * (1.0 - smoothstep(0.18, 0.26, edge_d))

    base_rock = domain_warp_fbm(frame_size, period=8, octaves=5, warp_amp=0.08, seed=seed)
    v_frame = voronoi(frame_size, cells=10, jitter=0.82, seed=seed + 11)
    frame_h = np.clip(0.55 + 0.30 * np.sqrt(np.clip(v_frame.edge * 3.5, 0.0, 1.0)) + 0.15 * base_rock, 0.0, 1.0).astype(np.float32)
    frame_rgb = color_ramp(0.65 * base_rock + 0.35 * v_frame.cell_id, [(0.0, "#467a7c"), (0.5, "#6ea8a6"), (1.0, "#a8d8d2")])
    frame_rgb = apply_cavity_ao(frame_rgb, frame_h, strength=0.22)
    frame_rgb = apply_edge_highlight(frame_rgb, frame_h, strength=0.14)

    frames: List[PBRMaterial] = []
    for fi in range(n_frames):
        z = fi / float(n_frames)
        pulse = 0.5 + 0.5 * np.sin(2.0 * np.pi * z)
        cryst = worley_3d_loop(frame_size, z, cells=(6, 6, 2), jitter=0.80, seed=seed + 31, need_edge=True, need_cell_id=True)
        shimmer = fbm_3d_loop(frame_size, z, period=(8, 8, 2), octaves=4, seed=seed + 47)

        r_center = np.hypot(xx - 0.5, yy - 0.5)
        core_glow = np.clip(1.0 - r_center * 1.45 + 0.28 * shimmer + 0.12 * pulse - 0.15 * cryst.edge, 0.0, 1.0).astype(np.float32)
        core_rgb = color_ramp(core_glow, [(0.0, "#68bcc2"), (0.35, "#9ee6e6"), (0.72, "#d8f8f6"), (1.0, "#ffffff")], smooth=True)

        m = border_mask[..., None]
        rgb = np.clip(np.rint(core_rgb.astype(np.float32) * (1.0 - m) + frame_rgb.astype(np.float32) * m), 0, 255).astype(np.uint8)
        rgb, h_comb = add_micro_detail(rgb, (frame_h * border_mask + (0.45 + 0.25 * shimmer + 0.18 * bevel_inner) * (1.0 - border_mask)).astype(np.float32), speckle_amp=0.025, brush_amp=0.015, seed=seed + fi)
        rgba = np.empty((frame_size, frame_size, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255

        emi = np.clip((1.0 - border_mask) * (0.68 + 0.26 * core_glow + 0.06 * pulse), 0.0, 1.0).astype(np.float32)
        rgh = np.clip(0.14 * (1.0 - border_mask) + (0.55 + 0.25 * (1.0 - frame_h)) * border_mask, 0.08, 0.88).astype(np.float32)
        nrm = height_to_normal(h_comb, strength=3.0, periodic=True)
        frames.append(PBRMaterial(albedo=rgba, height=h_comb, metallic=0.0, emissive=emi, roughness=rgh, normal=nrm))
    return frames


def _synth_prismarine_rough(frame_size: int, n_frames: int, seed: int = 550) -> List[PBRMaterial]:
    """Iconic color-shifting fractured prismarine cobbles (seafoam -> turquoise -> cobalt -> emerald)."""
    v = voronoi(frame_size, cells=7, jitter=0.86, seed=seed, warp_amp=0.035, warp_period=6)
    rock = fbm(frame_size, period=12, octaves=5, seed=seed + 13)
    cracks = ridged_fbm(frame_size, period=14, octaves=4, seed=seed + 29)
    h_base = np.clip(np.sqrt(np.clip(v.edge * 3.8, 0.0, 1.0)) * (0.72 + 0.18 * v.cell_id) + 0.14 * rock - 0.08 * (1.0 - cracks), 0.0, 1.0).astype(np.float32)
    mortar = 1.0 - smoothstep(0.03, 0.11, v.edge)

    palettes = [
        [(0.0, "#1d4a4c"), (0.35, "#367d7c"), (0.70, "#56b0a4"), (1.0, "#8ed8c8")],
        [(0.0, "#1c4856"), (0.35, "#2f788c"), (0.70, "#4ca6ba"), (1.0, "#84d2e0")],
        [(0.0, "#244460"), (0.35, "#3e6f96"), (0.70, "#5e98bf"), (1.0, "#94c4e4")],
        [(0.0, "#20504a"), (0.35, "#3b8a76"), (0.70, "#5ec29e"), (1.0, "#96e0c2")],
    ]
    base_val = np.clip(0.55 * rock + 0.30 * v.cell_id + 0.15 * h_base, 0.0, 1.0).astype(np.float32)
    nrm = height_to_normal(h_base, strength=3.4, periodic=True)
    rgh = np.clip(0.32 + 0.42 * mortar + 0.16 * (1.0 - h_base), 0.22, 0.90).astype(np.float32)

    frames: List[PBRMaterial] = []
    for fi in range(n_frames):
        pal = palettes[fi % len(palettes)]
        rgb = color_ramp(base_val, pal, smooth=True)
        # Tint mortar crevices slightly with next palette sheen
        rgb = apply_cavity_ao(rgb, h_base, strength=0.26)
        rgb = apply_edge_highlight(rgb, h_base, strength=0.15)
        rgb, _ = add_micro_detail(rgb, None, speckle_amp=0.028, brush_amp=0.018, seed=seed + 5)
        rgb = vibrant_harmonize(rgb, saturation=1.10, contrast=1.05)
        rgba = np.empty((frame_size, frame_size, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        frames.append(PBRMaterial(albedo=rgba, height=h_base, metallic=0.0, emissive=0.0, roughness=rgh, normal=nrm))
    return frames


def _synth_magma(frame_size: int, n_frames: int, seed: int = 600) -> List[PBRMaterial]:
    """Volcanic fractured crust with pulsing incandescent magma veins."""
    v = voronoi(frame_size, cells=7, jitter=0.90, seed=seed, warp_amp=0.045, warp_period=6)
    rock = domain_warp_fbm(frame_size, period=10, octaves=5, warp_amp=0.08, seed=seed + 19)
    cracks = ridged_fbm(frame_size, period=12, octaves=4, seed=seed + 37)
    vein_mask = np.clip(1.0 - smoothstep(0.02, 0.18, v.edge) + 0.35 * np.power(cracks, 3.0), 0.0, 1.0).astype(np.float32)
    h_base = np.clip((1.0 - vein_mask * 0.72) * (0.68 + 0.22 * rock + 0.10 * v.cell_id), 0.0, 1.0).astype(np.float32)
    nrm = height_to_normal(h_base, strength=3.8, periodic=True)

    crust_rgb = color_ramp(rock * 0.7 + v.cell_id * 0.3, [(0.0, "#1c0e0e"), (0.5, "#3a1b18"), (1.0, "#5e2a1e")])
    crust_rgb = apply_cavity_ao(crust_rgb, h_base, strength=0.24)
    crust_rgb, _ = add_micro_detail(crust_rgb, None, speckle_amp=0.035, brush_amp=0.018, seed=seed + 7)

    frames: List[PBRMaterial] = []
    for fi in range(n_frames):
        z = fi / float(n_frames)
        pulse = 0.80 + 0.20 * np.sin(2.0 * np.pi * z)
        glow_n = fbm_3d_loop(frame_size, z, period=(8, 8, 2), octaves=3, seed=seed + 83)
        heat = np.clip(vein_mask * (0.68 + 0.32 * glow_n) * pulse, 0.0, 1.0).astype(np.float32)
        lava_rgb = color_ramp(heat, [(0.0, "#400d06"), (0.35, "#b82a06"), (0.68, "#ff7210"), (0.90, "#ffd638"), (1.0, "#fff7c8")], smooth=True)

        blend = smoothstep(0.12, 0.55, vein_mask)[..., None]
        rgb = np.clip(np.rint(crust_rgb.astype(np.float32) * (1.0 - blend) + lava_rgb.astype(np.float32) * blend), 0, 255).astype(np.uint8)
        rgba = np.empty((frame_size, frame_size, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        emi = np.clip(np.power(heat, 1.2) * 1.1, 0.0, 1.0).astype(np.float32)
        rgh = np.clip(0.86 * (1.0 - vein_mask) + 0.24 * vein_mask, 0.20, 0.92).astype(np.float32)
        frames.append(PBRMaterial(albedo=rgba, height=h_base, metallic=0.0, emissive=emi, roughness=rgh, normal=nrm))
    return frames


def _synth_fungus_stem(frame_size: int, n_frames: int, warped: bool = False, seed: int = 700) -> List[PBRMaterial]:
    """Nether crimson/warped huge fungus bark with vertical ridges & pulsing bioluminescent veins."""
    grain = anisotropic_grain(frame_size, direction="vertical", freq_along=4, freq_across=34, warp_amp=0.045, octaves=5, seed=seed)
    ridges = ridged_fbm(frame_size, period=(16, 4), octaves=4, seed=seed + 23)
    h_base = np.clip(0.62 * grain + 0.38 * ridges, 0.0, 1.0).astype(np.float32)
    vein_mask = smoothstep(0.62, 0.88, ridges) * smoothstep(0.30, 0.70, 1.0 - grain)

    bark_stops = (
        [(0.0, "#12323a"), (0.4, "#1e565e"), (0.75, "#2d7c7e"), (1.0, "#46a49e")]
        if warped
        else [(0.0, "#2d0b1a"), (0.4, "#58162e"), (0.75, "#7e223d"), (1.0, "#a8364e")]
    )
    vein_stops = (
        [(0.0, "#188894"), (0.5, "#34e6dc"), (1.0, "#b8fff8")]
        if warped
        else [(0.0, "#a82432"), (0.5, "#f26a32"), (1.0, "#ffd268")]
    )
    bark_rgb = color_ramp(grain, bark_stops, smooth=True)
    bark_rgb = apply_cavity_ao(bark_rgb, h_base, strength=0.25)
    bark_rgb = apply_edge_highlight(bark_rgb, h_base, strength=0.12)
    bark_rgb, h_base = add_micro_detail(bark_rgb, h_base, brush_direction="vertical", seed=seed + 5)
    nrm = height_to_normal(h_base, strength=3.6, periodic=True)

    frames: List[PBRMaterial] = []
    for fi in range(n_frames):
        z = fi / float(n_frames)
        wave = fbm_3d_loop(frame_size, z, period=(6, 4, 2), octaves=3, seed=seed + 61)
        pulse = np.clip(vein_mask * (0.55 + 0.45 * wave), 0.0, 1.0).astype(np.float32)
        v_rgb = color_ramp(pulse, vein_stops, smooth=True)
        m = smoothstep(0.08, 0.45, pulse)[..., None]
        rgb = np.clip(np.rint(bark_rgb.astype(np.float32) * (1.0 - m) + v_rgb.astype(np.float32) * m), 0, 255).astype(np.uint8)
        rgba = np.empty((frame_size, frame_size, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        emi = np.clip(pulse * 0.82, 0.0, 0.85).astype(np.float32)
        rgh = np.clip(0.76 - 0.30 * pulse, 0.38, 0.86).astype(np.float32)
        frames.append(PBRMaterial(albedo=rgba, height=h_base, metallic=0.0, emissive=emi, roughness=rgh, normal=nrm))
    return frames


def _synth_sculk_surface(frame_size: int, n_frames: int, is_vein: bool = False, vanilla_rel: Optional[str] = None, seed: int = 800) -> List[PBRMaterial]:
    """Deep Dark midnight organic matrix inlaid with twinkling cyan bioluminescent starlight."""
    base_org = domain_warp_fbm(frame_size, period=8, octaves=5, warp_amp=0.14, seed=seed, warp_levels=2)
    v = voronoi(frame_size, cells=12, jitter=0.90, seed=seed + 17)
    h_base = np.clip(0.55 * base_org + 0.30 * (1.0 - v.f1) + 0.15 * np.sqrt(np.clip(v.edge * 3.0, 0.0, 1.0)), 0.0, 1.0).astype(np.float32)
    dark_rgb = color_ramp(base_org, [(0.0, "#040d14"), (0.45, "#071b24"), (0.80, "#0c2d38"), (1.0, "#144452")], smooth=True)
    dark_rgb = apply_cavity_ao(dark_rgb, h_base, strength=0.20)

    van_frames = _load_vanilla_frames(vanilla_rel, n_frames, frame_size, alpha_mode="cutout") if (is_vein and vanilla_rel) else None

    frames: List[PBRMaterial] = []
    for fi in range(n_frames):
        z = fi / float(n_frames)
        stars_n = fbm_3d_loop(frame_size, z, period=(16, 16, 2), octaves=4, seed=seed + 53, mode="ridged")
        pulse_n = fbm_3d_loop(frame_size, z, period=(6, 6, 2), octaves=3, seed=seed + 79)
        specks = np.power(np.clip((stars_n - 0.56) * 2.4, 0.0, 1.0), 2.2) * (0.45 + 0.55 * pulse_n)
        glow_c = color_ramp(np.clip(specks * 1.4, 0.0, 1.0), [(0.0, "#0b3d4a"), (0.45, "#19b8c8"), (0.82, "#5cf4ff"), (1.0, "#dcffff")], smooth=True)

        m = np.clip(specks * 1.35, 0.0, 1.0)[..., None]
        rgb = np.clip(np.rint(dark_rgb.astype(np.float32) * (1.0 - m) + glow_c.astype(np.float32) * m), 0, 255).astype(np.uint8)

        if van_frames is not None:
            _, _, a_u8 = van_frames[fi]
            rgba = np.empty((frame_size, frame_size, 4), dtype=np.uint8)
            rgba[..., :3] = rgb
            rgba[..., 3] = a_u8
            rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)
            inside = a_u8 > 0
            emi = np.where(inside, np.clip(specks * 1.15, 0.0, 1.0), 0.0).astype(np.float32)
            sub = np.where(inside, np.clip(0.18 + 0.35 * specks, 0.0, 0.60), 0.0).astype(np.float32)
            nrm = height_to_normal(h_base, strength=2.8, periodic=True)
            nrm[~inside] = np.array([128, 128, 255], dtype=np.uint8)
        else:
            rgba = np.empty((frame_size, frame_size, 4), dtype=np.uint8)
            rgba[..., :3] = rgb
            rgba[..., 3] = 255
            emi = np.clip(specks * 1.15, 0.0, 1.0).astype(np.float32)
            sub = np.clip(0.16 + 0.32 * specks, 0.0, 0.55).astype(np.float32)
            nrm = height_to_normal(h_base, strength=3.0, periodic=True)

        rgh = np.clip(0.28 + 0.24 * (1.0 - base_org) - 0.14 * specks, 0.12, 0.60).astype(np.float32)
        frames.append(PBRMaterial(albedo=rgba, height=h_base, metallic=0.0, emissive=emi, roughness=rgh, subsurface=sub, normal=nrm))
    return frames


def _synth_uv_guided_flipbook(
    item: Dict[str, Any],
    frame_size: int,
    n_frames: int,
    seed: int = 900,
) -> List[PBRMaterial]:
    """
    UV-aligned illustrated-HD animated flipbook synthesizer for structured vanilla
    blocks: lanterns (6), campfires + lit logs (4), lit furnaces (2), sculk
    sensors/catalysts/shriekers (6).

    Strictly preserves every vanilla UV box, alpha cutout, and iconographic shape
    while injecting crisp HD procedural texture, metallic/roughness PBR response,
    flickering emissive glow, and tactile surface normals!
    """
    bid = item["id"]
    pbr_mode = item.get("pbr_mode", "mer")
    van_frames = _load_vanilla_frames(item["vanilla_file"], n_frames, frame_size, alpha_mode="cutout")

    # Classify material physics for structured UV-guided blocks
    is_lantern = "lantern" in bid
    is_copper_lantern = "copper_lantern" in bid
    is_campfire_fire = bid in ("campfire", "soul_campfire")
    is_campfire_log = bid in ("campfire_log_lit", "soul_campfire_log_lit")
    is_furnace = bid in ("blast_furnace_front_on", "smoker_front_on")
    is_sculk_block = "sculk" in bid
    is_soul = ("soul" in bid) or is_sculk_block

    # Pre-synthesize reusable HD surface grain layers
    grain_v = anisotropic_grain(frame_size, direction="vertical", freq_along=4, freq_across=28, seed=seed + 1)
    grain_h = anisotropic_grain(frame_size, direction="horizontal", freq_along=4, freq_across=28, seed=seed + 2)
    metal_n = fbm(frame_size, period=14, octaves=4, seed=seed + 3)
    patina_n = domain_warp_fbm(frame_size, period=8, octaves=4, warp_amp=0.10, seed=seed + 4)

    frames: List[PBRMaterial] = []
    for fi in range(n_frames):
        z = fi / float(n_frames)
        guide_rgb, nearest_rgb, a_u8 = van_frames[fi]
        inside = a_u8 > 0

        # Blend 70% smooth bicubic guide + 30% crisp nearest guide so UV borders stay razor-sharp
        base_f = guide_rgb.astype(np.float32) * 0.68 + nearest_rgb.astype(np.float32) * 0.32
        r_c, g_c, b_c = base_f[..., 0] / 255.0, base_f[..., 1] / 255.0, base_f[..., 2] / 255.0
        luma = 0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c
        sat = (np.maximum(np.maximum(r_c, g_c), b_c) - np.minimum(np.minimum(r_c, g_c), b_c)) / np.maximum(np.maximum(r_c, g_c), np.maximum(b_c, 1e-4))

        # Dynamic 3D periodic flicker / animated texture layer
        anim_n = fbm_3d_loop(frame_size, z, period=(8, 8, 2), octaves=4, seed=seed + 55)
        flicker = 0.88 + 0.12 * np.sin(2.0 * np.pi * z)

        # Detect glowing vs metallic vs stone/wood regions directly from vanilla pixel semantics
        if is_lantern:
            # Bright warm/cyan/emerald center window = emissive; dark housing = forged iron / copper
            glow_mask = smoothstep(0.46, 0.72, luma) * inside
            metal_mask = (1.0 - glow_mask) * inside
            # Add brushed forged metal texture on housing + luminous flicker inside window
            tex_mod = (metal_n - 0.5) * 0.22 * metal_mask + (anim_n - 0.5) * 0.20 * glow_mask
            if is_copper_lantern:
                # Subtle copper brushed sheen & verdigris roughness variation
                rgh = np.clip((0.26 + 0.30 * patina_n) * metal_mask + 0.15 * glow_mask, 0.12, 0.85)
                met = np.clip((0.86 if "oxidized" not in bid else 0.45) * metal_mask * (1.0 - 0.35 * (sat > 0.35) * (g_c > r_c)), 0.0, 0.95)
            else:
                rgh = np.clip((0.32 + 0.24 * metal_n) * metal_mask + 0.14 * glow_mask, 0.12, 0.72)
                met = np.clip(0.84 * metal_mask, 0.0, 0.90)
            emi = np.clip(glow_mask * (0.78 + 0.22 * anim_n) * flicker, 0.0, 1.0)
            h_f = np.clip(0.35 + 0.42 * metal_mask + 0.14 * metal_n * metal_mask + 0.12 * anim_n * glow_mask, 0.0, 1.0)
        elif is_campfire_fire:
            # Rising flames strictly inside vanilla silhouette
            shift_y = -int(round(z * frame_size))
            fl = _roll_periodic(fbm_3d_loop(frame_size, z, period=(8, 6, 3), octaves=4, seed=seed + 71), shift_y=shift_y)
            tex_mod = (fl - 0.5) * 0.30
            emi = np.clip(inside.astype(np.float32) * (0.75 + 0.25 * luma) * (0.85 + 0.15 * fl), 0.0, 1.0)
            met = np.zeros((frame_size, frame_size), dtype=np.float32)
            rgh = np.full((frame_size, frame_size), 0.42, dtype=np.float32)
            h_f = np.clip((0.40 + 0.50 * fl) * inside, 0.0, 1.0)
        elif is_campfire_log:
            # Glowing embers (warm orange or bright cyan) vs charred bark wood
            ember_mask = (smoothstep(0.38, 0.65, sat) * smoothstep(0.28, 0.60, luma)) * inside
            wood_mask = (1.0 - ember_mask) * inside
            tex_mod = (grain_h - 0.5) * 0.26 * wood_mask + (anim_n - 0.5) * 0.25 * ember_mask
            emi = np.clip(ember_mask * (0.72 + 0.28 * anim_n) * flicker, 0.0, 1.0)
            met = np.zeros((frame_size, frame_size), dtype=np.float32)
            rgh = np.clip(0.84 * wood_mask + 0.35 * ember_mask, 0.25, 0.92)
            h_f = np.clip(0.50 * wood_mask + 0.26 * grain_h * wood_mask + 0.20 * anim_n * ember_mask, 0.0, 1.0)
        elif is_furnace:
            # Glowing fire mouth (warm saturated orange/yellow) vs iron/stone casing
            fire_mask = smoothstep(0.45, 0.72, r_c - b_c) * smoothstep(0.35, 0.65, luma)
            iron_mask = (1.0 - fire_mask) * (1.0 - smoothstep(0.25, 0.50, sat))
            tex_mod = (metal_n - 0.5) * 0.18 * (1.0 - fire_mask) + (anim_n - 0.5) * 0.26 * fire_mask
            emi = np.clip(fire_mask * (0.80 + 0.20 * anim_n) * flicker, 0.0, 1.0)
            met = np.clip((0.68 if "blast" in bid else 0.18) * iron_mask * smoothstep(0.20, 0.45, luma), 0.0, 0.85)
            rgh = np.clip(0.52 * (1.0 - fire_mask) + 0.24 * metal_n + 0.20 * fire_mask, 0.18, 0.90)
            h_f = np.clip(0.62 * (1.0 - fire_mask) + 0.22 * metal_n - 0.35 * fire_mask + 0.15 * anim_n * fire_mask, 0.0, 1.0)
        else:
            # Sculk sensor tendrils, catalyst bloom, shrieker inner top
            cyan_glow = smoothstep(0.26, 0.58, (b_c + g_c) * 0.5 - r_c * 0.45) * inside
            if "inactive" in bid:
                cyan_glow *= 0.35
            elif "can_summon" in bid or "active" in bid or "bloom" in bid:
                cyan_glow = np.clip(cyan_glow * 1.25, 0.0, 1.0)
            bone_mask = smoothstep(0.55, 0.80, luma) * (1.0 - smoothstep(0.18, 0.40, sat)) * inside
            tex_mod = (patina_n - 0.5) * 0.20 + (anim_n - 0.5) * 0.24 * cyan_glow + (grain_v - 0.5) * 0.14 * bone_mask
            emi = np.clip(cyan_glow * (0.65 + 0.35 * anim_n), 0.0, 1.0)
            met = np.zeros((frame_size, frame_size), dtype=np.float32)
            rgh = np.clip(0.32 + 0.38 * bone_mask - 0.15 * cyan_glow + 0.14 * patina_n, 0.12, 0.82)
            h_f = np.clip(0.42 + 0.28 * bone_mask + 0.18 * patina_n + 0.16 * anim_n * cyan_glow, 0.0, 1.0)

        rgb_f = base_f * (1.0 + tex_mod[..., None])
        rgb = np.clip(np.rint(rgb_f), 0, 255).astype(np.uint8)
        rgb = apply_cavity_ao(rgb, h_f.astype(np.float32), strength=0.18, periodic=not item.get("alpha_mode") == "cutout")
        rgb = apply_edge_highlight(rgb, h_f.astype(np.float32), strength=0.10, periodic=not item.get("alpha_mode") == "cutout")
        rgb, h_f = add_micro_detail(rgb, h_f.astype(np.float32), speckle_amp=0.024, brush_amp=0.014, seed=seed + fi)
        rgb = vibrant_harmonize(rgb, saturation=1.10, contrast=1.05)

        if item["vanilla_mode"] == "RGB" and item["alpha_mode"] == "opaque":
            alb_out = rgb
        else:
            rgba = np.empty((frame_size, frame_size, 4), dtype=np.uint8)
            rgba[..., :3] = rgb
            rgba[..., 3] = a_u8
            rgba = bleed_rgb_into_transparent(rgba, alpha_threshold=0)
            alb_out = rgba

        nrm = height_to_normal(h_f, strength=2.8, periodic=True)
        if alb_out.shape[2] == 4:
            nrm[~inside] = np.array([128, 128, 255], dtype=np.uint8)

        sub = None
        if pbr_mode == "mers":
            sub = np.where(inside, np.clip(0.22 + 0.30 * emi, 0.0, 0.55) * (1.0 - met), 0.0).astype(np.float32)

        frames.append(PBRMaterial(
            albedo=alb_out,
            height=h_f,
            metallic=met.astype(np.float32),
            emissive=emi.astype(np.float32),
            roughness=rgh.astype(np.float32),
            subsurface=sub,
            normal=nrm,
        ))
    return frames


def _synthesize_flipbook_frames(item: Dict[str, Any], seed: int) -> List[PBRMaterial]:
    bid = item["id"]
    uw, uh = item["target_sizes"]["ultra"]
    n_u = int(item["ultra_frames"])
    assert uh == uw * n_u, f"Flipbook {bid}: target ultra {uw}x{uh} != {n_u} frames of {uw}"

    if bid == "water_still_grey":
        return _synth_water(uw, n_u, flowing=False, cauldron=False, seed=seed)
    if bid == "water_flow_grey":
        return _synth_water(uw, n_u, flowing=True, cauldron=False, seed=seed)
    if bid == "cauldron_water":
        return _synth_water(uw, n_u, flowing=False, cauldron=True, seed=seed)
    if bid == "lava_still":
        return _synth_lava(uw, n_u, flowing=False, with_alpha=False, seed=seed)
    if bid == "lava_flow":
        return _synth_lava(uw, n_u, flowing=True, with_alpha=True, seed=seed)
    if bid in ("fire_0", "fire_1"):
        return _synth_fire(uw, n_u, soul=False, seed=seed + (73 if bid == "fire_1" else 0))
    if bid in ("soul_fire_0", "soul_fire_1"):
        return _synth_fire(uw, n_u, soul=True, seed=seed + (73 if bid == "soul_fire_1" else 0))
    if bid == "portal":
        return _synth_portal(uw, n_u, respawn_anchor=False, seed=seed)
    if bid == "respawn_anchor_top":
        return _synth_portal(uw, n_u, respawn_anchor=True, seed=seed)
    if bid == "sea_lantern":
        return _synth_sea_lantern(uw, n_u, seed=seed)
    if bid == "prismarine_rough":
        return _synth_prismarine_rough(uw, n_u, seed=seed)
    if bid == "magma":
        return _synth_magma(uw, n_u, seed=seed)
    if bid == "huge_fungus/crimson_log_side":
        return _synth_fungus_stem(uw, n_u, warped=False, seed=seed)
    if bid == "huge_fungus/warped_stem_side":
        return _synth_fungus_stem(uw, n_u, warped=True, seed=seed)
    if bid == "sculk":
        return _synth_sculk_surface(uw, n_u, is_vein=False, seed=seed)
    if bid == "sculk_vein":
        return _synth_sculk_surface(uw, n_u, is_vein=True, vanilla_rel=item["vanilla_file"], seed=seed)
    return _synth_uv_guided_flipbook(item, uw, n_u, seed=seed)


def _export_flipbook_strip(item: Dict[str, Any], frames: List[PBRMaterial], pack_root: Path, pool: ThreadPoolExecutor) -> None:
    """
    Export one animated flipbook across Ultra (root), Vibrant (256), and
    Performance (128, with frame subsampling when performance_frames < ultra_frames!).
    """
    rel_stem = Path(item["pack_path"])  # e.g. textures/blocks/water_still_grey
    base_name = rel_stem.name
    rel_dir = rel_stem.parent

    pbr_mode = item.get("pbr_mode", "mer")
    is_mers = (pbr_mode == "mers")
    mer_suffix = "_mers" if is_mers else "_mer"
    mer_key = "metalness_emissive_roughness_subsurface" if is_mers else "metalness_emissive_roughness"
    mer_stem = f"{base_name}{mer_suffix}"
    nrm_stem = f"{base_name}_normal"

    # Assemble Ultra strip
    n_u = int(item["ultra_frames"])
    n_v = int(item["vibrant_frames"])
    n_p = int(item["performance_frames"])

    # Guarantee 4-channel RGBA whenever is_mers=True (never accidentally 3-channel RGB!)
    def _frame_mer(f: PBRMaterial) -> np.ndarray:
        if is_mers:
            sub = f.subsurface if f.subsurface is not None else np.clip(0.28 * f.emissive * (1.0 - f.metallic), 0.0, 0.45).astype(np.float32)
        else:
            sub = None
        return pack_mer(f.metallic, f.emissive, f.roughness, subsurface=sub, shape=f.shape, enforce_mers_mutex=True)

    alb_u = np.concatenate([f.albedo for f in frames], axis=0)
    mer_u = np.concatenate([_frame_mer(f) for f in frames], axis=0)
    nrm_u = np.concatenate([f.resolve_normal() for f in frames], axis=0)

    # Verify exact Ultra dimensions match inventory
    uw, uh = item["target_sizes"]["ultra"]
    assert alb_u.shape[:2] == (uh, uw), f"{item['id']}: ultra {alb_u.shape[:2]} != {(uh, uw)}"
    assert uh <= 8192, f"{item['id']}: strip height {uh} > 8192!"

    # Assemble Vibrant strip (frame-by-frame premultiply-free downscale)
    vw, vh = item["target_sizes"]["vibrant"]
    v_idx = [int((i * n_u) // n_v) % n_u for i in range(n_v)]
    v_fh = vh // n_v
    alb_v = np.concatenate([_resize_array(frames[i].albedo, v_fh, vw, unsharp=(0.9, 65, 3)) for i in v_idx], axis=0)
    mer_v = np.concatenate([_resize_array(_frame_mer(frames[i]), v_fh, vw, is_mer=True) for i in v_idx], axis=0)
    nrm_v = np.concatenate([_resize_array(frames[i].resolve_normal(), v_fh, vw, is_normal=True) for i in v_idx], axis=0)
    assert alb_v.shape[:2] == (vh, vw)

    # Assemble Performance strip (frame-subsampled e.g. 16->8, NO normal map!)
    pw, ph = item["target_sizes"]["performance"]
    p_idx = [int((i * n_u) // n_p) % n_u for i in range(n_p)]
    p_fh = ph // n_p
    alb_p = np.concatenate([_resize_array(frames[i].albedo, p_fh, pw, unsharp=(0.7, 45, 3)) for i in p_idx], axis=0)
    mer_p = np.concatenate([_resize_array(_frame_mer(frames[i]), p_fh, pw, is_mer=True) for i in p_idx], axis=0)
    assert alb_p.shape[:2] == (ph, pw)

    # Queue parallel PNG writes + JSON writes
    u_dir = pack_root / rel_dir
    v_dir = pack_root / "subpacks" / "vibrant" / rel_dir
    p_dir = pack_root / "subpacks" / "performance" / rel_dir
    for d in (u_dir, v_dir, p_dir):
        d.mkdir(parents=True, exist_ok=True)

    futs = [
        pool.submit(_save_png, alb_u, u_dir / f"{base_name}.png", 6),
        pool.submit(_save_png, mer_u, u_dir / f"{mer_stem}.png", 6),
        pool.submit(_save_png, nrm_u, u_dir / f"{nrm_stem}.png", 6),
        pool.submit(_save_png, alb_v, v_dir / f"{base_name}.png", 6),
        pool.submit(_save_png, mer_v, v_dir / f"{mer_stem}.png", 6),
        pool.submit(_save_png, nrm_v, v_dir / f"{nrm_stem}.png", 6),
        pool.submit(_save_png, alb_p, p_dir / f"{base_name}.png", 6),
        pool.submit(_save_png, mer_p, p_dir / f"{mer_stem}.png", 6),
    ]

    ts_u = _build_texture_set_json(base_name, "1.21.30", mer_key, mer_stem, nrm_stem)
    ts_p = _build_texture_set_json(base_name, "1.21.30", mer_key, mer_stem, None)
    (u_dir / f"{base_name}.texture_set.json").write_text(json.dumps(ts_u, indent=2) + "\n", encoding="utf-8")
    (v_dir / f"{base_name}.texture_set.json").write_text(json.dumps(ts_u, indent=2) + "\n", encoding="utf-8")
    (p_dir / f"{base_name}.texture_set.json").write_text(json.dumps(ts_p, indent=2) + "\n", encoding="utf-8")

    for fut in futs:
        fut.result()


def _write_flipbook_manifests(inv_flipbooks: List[Dict[str, Any]], pack_root: Path) -> None:
    """
    Write textures/flipbook_textures.json (root Ultra & Vibrant) and
    subpacks/performance/textures/flipbook_textures.json preserving all untouched
    vanilla flipbooks while updating our 36 animated strips with exact frame counts.
    """
    raw_van = (VANILLA_RP / "textures" / "flipbook_textures.json").read_text(encoding="utf-8")
    van_entries: List[Dict[str, Any]] = json.loads(_strip_jsonc_comments(raw_van))

    by_path: Dict[str, Dict[str, Any]] = {it["pack_path"]: it for it in inv_flipbooks}

    def _build_entries(profile: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen_paths = set()
        for entry in van_entries:
            fp = entry.get("flipbook_texture", "")
            e = copy.deepcopy(entry)
            if fp in by_path:
                item = by_path[fp]
                seen_paths.add(fp)
                n_f = int(item[f"{profile}_frames"])
                tpf = int(item["target_ticks_per_frame"])
                if profile == "performance" and int(item["ultra_frames"]) > n_f:
                    # Keep wall-clock animation speed consistent when frame count halved
                    tpf = max(1, int(round(tpf * (int(item["ultra_frames"]) / float(n_f)))))
                e["ticks_per_frame"] = tpf
                e["blend_frames"] = bool(item.get("blend_frames", True))
                e["frames"] = list(range(n_f))
            out.append(e)

        # Ensure any entry from our 36 not already in vanilla JSON is added cleanly
        for fp, item in by_path.items():
            if fp not in seen_paths:
                n_f = int(item[f"{profile}_frames"])
                tpf = int(item["target_ticks_per_frame"])
                if profile == "performance" and int(item["ultra_frames"]) > n_f:
                    tpf = max(1, int(round(tpf * (int(item["ultra_frames"]) / float(n_f)))))
                for ve in item.get("vanilla_flipbook_entries", []):
                    ne = copy.deepcopy(ve)
                    ne["ticks_per_frame"] = tpf
                    ne["blend_frames"] = bool(item.get("blend_frames", True))
                    ne["frames"] = list(range(n_f))
                    out.append(ne)
        return out

    root_entries = _build_entries("ultra")
    perf_entries = _build_entries("performance")

    for target_path, payload in [
        (pack_root / "textures" / "flipbook_textures.json", root_entries),
        (pack_root / "subpacks" / "vibrant" / "textures" / "flipbook_textures.json", root_entries),
        (pack_root / "subpacks" / "performance" / "textures" / "flipbook_textures.json", perf_entries),
    ]:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def generate_all_flipbooks(pack_root: Path = PACK_ROOT) -> int:
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    items: List[Dict[str, Any]] = inv["workers"]["animated_flipbooks"]
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=4) as pool:
        for idx, item in enumerate(items, 1):
            t_item = time.perf_counter()
            frames = _synthesize_flipbook_frames(item, seed=1000 + idx * 97)
            _export_flipbook_strip(item, frames, pack_root, pool)
            uw, uh = item["target_sizes"]["ultra"]
            print(f"[flipbooks {idx:2d}/{len(items)}] {item['id']:38s} {uw}x{uh} ({item['ultra_frames']}f) in {time.perf_counter()-t_item:.2f}s", flush=True)

    _write_flipbook_manifests(items, pack_root)
    print(f"[flipbooks] Completed all {len(items)} animated flipbooks + flipbook_textures.json in {time.perf_counter()-t0:.1f}s")
    return len(items)


if __name__ == "__main__":
    generate_all_flipbooks()
