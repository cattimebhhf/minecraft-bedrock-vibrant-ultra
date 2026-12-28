"""
weapons_armor_1024_v35.py — Complete 1024x 3D PBR Swords & Full Armor Overhaul (Vibrant Ultra v3.5):

  1. ALL 7 SWORDS at FULL 1024x1024 Albedo + 1024x1024 Sculpted 3D Normal + 1024x1024 Physical MERS:
     - wood_sword, stone_sword, copper_sword, iron_sword, gold_sword, diamond_sword, netherite_sword
     - Analytically forged razor-beveled 45-deg diagonal blades with central fuller, Damascus /
       crystalline / brushed-metal grain, stitched leather grip, sculpted crossguard, gem pommel,
       mirror metallic blades (Type 1/2 reflections!) & glowing frost-cyan / molten-gold runes!

  2. ALL 26 WEARABLE ARMOR MODELS at FULL 1024px Wide (1024x512 adult, 1024x1024 baby) + 3D PBR:
     - leather_1/2/baby (preserving EXACT Bedrock dyeable alpha: A=255 grayscale dyeable body,
       A=1 untinted saddle-brown straps/buckles, A=0 transparent!), cloth_1/2,
       chain_1/2/chainmail_baby (interlocking 3D forged steel chainmail rings!),
       copper_1/2/baby, iron_1/2/baby, gold_1/2/baby, diamond_1/2/baby, netherite_1/2/baby,
       turtle_1/turtle_scute_baby, and elytra!
     - 100% pixel-aligned with Mojang's official UV islands from ref/bedrock-samples!

  3. ALL 31 ARMOR INVENTORY ICONS at FULL 1024x1024 Albedo + 1024x1024 3D Normal + 1024x1024 MERS:
     - Every helmet, chestplate, leggings & boots across leather, chainmail, copper, iron, gold,
       diamond, netherite + turtle_helmet + elytra + broken_elytra!
     - Preserves exact Bedrock dyeable alpha (A=3 untinted straps, A=255 dyeable body) on leather icons!
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from generator.core.noise import domain_warp_fbm, fbm, normalize01, smoothstep
from generator.core.pbr import _resize_array, height_to_normal, pack_mer, renormalize_normal

REF_RP = Path("/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack")


def _save_png(arr: np.ndarray, dst: Path, compress_level: int = 6) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if arr.ndim == 2 else ("RGBA" if arr.shape[2] == 4 else "RGB")
    Image.fromarray(arr, mode=mode).save(dst, format="PNG", compress_level=compress_level)


def _write_ts(folder: Path, stem: str) -> None:
    (folder / f"{stem}.texture_set.json").write_text(
        json.dumps(
            {
                "format_version": "1.21.30",
                "minecraft:texture_set": {
                    "color": stem,
                    "metalness_emissive_roughness_subsurface": f"{stem}_mers",
                    "normal": f"{stem}_normal",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 1. Procedural 1024px Material Fields for All 9 Armor/Weapon Tiers
# ---------------------------------------------------------------------------

def _make_material_fields(
    tier: str,
    h: int,
    w: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate rich 1024px physical material maps (rgb_f32 [0..255], height [0..1],
    metal [0..1], emissive [0..1], rough [0..1], sss [0..1]) for a given weapon/armor tier.
    """
    n_macro = normalize01(fbm((h, w), period=(max(4, h // 128), max(4, w // 128)), octaves=4, seed=seed))
    n_fine = normalize01(fbm((h, w), period=(max(16, h // 24), max(16, w // 24)), octaves=4, seed=seed + 1))
    n_brush = normalize01(fbm((h, w), period=(max(8, h // 64), max(32, w // 12)), octaves=3, seed=seed + 2))
    n_warp = normalize01(
        domain_warp_fbm((h, w), period=(max(6, h // 96), max(6, w // 96)), octaves=4, warp_period=6, warp_amp=0.11, seed=seed + 3)
    )

    metal = np.zeros((h, w), dtype=np.float32)
    emi = np.zeros((h, w), dtype=np.float32)
    sss = np.zeros((h, w), dtype=np.float32)

    if tier == "wood":
        grain = normalize01(fbm((h, w), period=(6, 42), octaves=4, seed=seed + 10))
        rings = 0.5 + 0.5 * np.sin((grain * 10.0 + n_macro * 3.0) * math.pi)
        base = np.array([148.0, 102.0, 56.0], dtype=np.float32)
        dark = np.array([96.0, 62.0, 32.0], dtype=np.float32)
        rgb = dark + (base - dark) * (0.45 + 0.55 * rings)[..., None] * (0.90 + 0.20 * n_fine[..., None])
        hf = 0.40 + 0.35 * rings + 0.20 * n_fine
        rough = np.clip(0.56 + 0.24 * (1.0 - rings), 0.44, 0.84)

    elif tier == "stone":
        cracks = smoothstep(0.0, 0.16, np.abs(n_warp * 2.0 - 1.0))
        base = np.array([154.0, 156.0, 160.0], dtype=np.float32)
        dark = np.array([86.0, 88.0, 94.0], dtype=np.float32)
        rgb = (dark + (base - dark) * (0.42 + 0.42 * n_macro + 0.22 * n_fine)[..., None]) * (0.68 + 0.32 * cracks[..., None])
        hf = np.clip(0.25 + 0.45 * n_macro + 0.25 * n_fine, 0.0, 1.0) * (0.45 + 0.55 * cracks)
        rough = np.clip(0.62 + 0.28 * (1.0 - n_fine), 0.48, 0.92)

    elif tier == "copper":
        # Brushed rose-copper with hammered warmth + delicate oxidized turquoise crevices!
        patina = smoothstep(0.76, 0.93, n_warp) * 0.48
        cop = np.array([224.0, 126.0, 86.0], dtype=np.float32) * (0.86 + 0.24 * n_brush[..., None])
        ox = np.array([82.0, 182.0, 154.0], dtype=np.float32)
        rgb = cop * (1.0 - patina[..., None]) + ox * patina[..., None]
        hf = 0.52 + 0.28 * n_brush + 0.14 * n_fine - 0.18 * patina
        metal = np.clip(0.96 - 0.55 * patina, 0.35, 1.0)
        rough = np.clip(0.14 + 0.10 * (1.0 - n_brush) + 0.48 * patina, 0.10, 0.72)

    elif tier == "iron":
        # Mirror-brushed forged Damascus steel!
        dam = 0.5 + 0.5 * np.sin((n_warp * 9.0 + n_brush * 2.5) * math.pi)
        steel = np.array([216.0, 222.0, 232.0], dtype=np.float32) * (0.84 + 0.16 * dam[..., None] + 0.08 * n_brush[..., None])
        rgb = np.clip(steel, 130, 248)
        hf = 0.50 + 0.26 * dam + 0.18 * n_brush
        metal = np.full((h, w), 0.98, dtype=np.float32)
        rough = np.clip(0.11 + 0.11 * (1.0 - dam), 0.08, 0.26)

    elif tier == "gold":
        # Royal 24k mirror-gold with subtle baroque filigree sheen!
        fil = 0.5 + 0.5 * np.cos((n_warp * 8.0) * math.pi)
        gold = np.array([255.0, 212.0, 74.0], dtype=np.float32) * (0.88 + 0.16 * fil[..., None] + 0.06 * n_brush[..., None])
        rgb = np.clip(gold, 165, 255)
        hf = 0.55 + 0.24 * fil + 0.14 * n_brush
        metal = np.ones((h, w), dtype=np.float32)
        rough = np.clip(0.06 + 0.07 * (1.0 - fil), 0.04, 0.16)

    elif tier == "diamond":
        # Faceted crystalline azure-cyan diamond with specular crystalline planes & glowing inner shimmer!
        facets = np.abs(np.sin((n_warp * 6.5 + n_macro * 4.0) * math.pi))
        facet_step = np.floor(facets * 5.0) / 5.0 * 0.45 + facets * 0.55
        sparkle = smoothstep(0.84, 0.98, n_fine * facets)
        c_deep = np.array([34.0, 188.0, 208.0], dtype=np.float32)
        c_hi = np.array([152.0, 250.0, 255.0], dtype=np.float32)
        rgb = c_deep + (c_hi - c_deep) * np.clip(facet_step + 0.45 * sparkle, 0.0, 1.0)[..., None]
        hf = 0.45 + 0.42 * facet_step + 0.13 * sparkle
        metal = np.full((h, w), 0.22, dtype=np.float32)
        emi = (sparkle * 0.28).astype(np.float32)
        rough = np.clip(0.05 + 0.09 * (1.0 - facet_step), 0.04, 0.18)
        sss = np.full((h, w), 0.45, dtype=np.float32)

    elif tier == "netherite":
        # Forged blackened obsidian-Damascus Netherite with glowing molten-gold ancient veins!
        dam = 0.5 + 0.5 * np.sin((n_warp * 11.0 + n_macro * 3.5) * math.pi)
        veins = smoothstep(0.89, 0.965, 1.0 - np.abs(n_warp * 2.0 - 1.0)) * smoothstep(0.45, 0.75, n_macro)
        dark_metal = np.array([62.0, 56.0, 64.0], dtype=np.float32) + np.array([34.0, 30.0, 38.0], dtype=np.float32) * dam[..., None]
        gold_vein = np.array([255.0, 178.0, 68.0], dtype=np.float32)
        rgb = dark_metal * (1.0 - veins[..., None]) + gold_vein * veins[..., None]
        hf = 0.48 + 0.30 * dam + 0.22 * veins
        metal = np.clip(0.94 + 0.06 * veins, 0.88, 1.0)
        emi = (veins * 0.65).astype(np.float32)
        rough = np.clip(0.16 + 0.12 * (1.0 - dam) - 0.10 * veins, 0.06, 0.34)

    elif tier == "chain":
        # True 1024px interlocking forged steel chainmail rings!
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        pitch = max(10.0, w / 86.0)
        # Staggered dual-layer overlapping ring lattice
        def _ring_layer(px, py):
            u = ((px % pitch) / pitch) - 0.5
            v = ((py % pitch) / pitch) - 0.5
            r = np.sqrt(u * u + v * v)
            ring = smoothstep(0.44, 0.37, r) * smoothstep(0.17, 0.24, r)
            dome = np.clip(1.0 - ((r - 0.305) / 0.12) ** 2, 0.0, 1.0)
            return ring, dome

        r1, d1 = _ring_layer(xx, yy)
        r2, d2 = _ring_layer(xx + pitch * 0.5, yy + pitch * 0.5)
        ring_mask = np.maximum(r1, r2)
        ring_h = np.maximum(d1, d2)
        steel = (118.0 + 122.0 * ring_h + 18.0 * n_fine)[..., None] * np.array([0.94, 0.97, 1.02], dtype=np.float32)
        rgb = np.clip(steel * (0.25 + 0.75 * ring_mask[..., None]), 28, 248)
        hf = ring_h * 0.85 + 0.15 * n_fine
        metal = np.where(ring_mask > 0.25, 0.98, 0.20).astype(np.float32)
        rough = np.clip(0.14 + 0.16 * (1.0 - ring_h), 0.10, 0.42)

    elif tier in ("leather", "cloth"):
        # Supple pebbled saddle leather (neutral grayscale when dyeable 'leather', warm chestnut when 'cloth')
        pebble = normalize01(fbm((h, w), period=(max(20, h // 18), max(20, w // 18)), octaves=4, seed=seed + 20))
        luma = 152.0 + 42.0 * pebble + 24.0 * (n_macro - 0.5)
        if tier == "leather":
            lu = np.clip(luma, 108.0, 218.0)
            rgb = np.stack([lu, lu, lu], axis=-1)
        else:
            rgb = np.stack([
                np.clip(luma * 0.94, 65, 215),
                np.clip(luma * 0.58, 38, 145),
                np.clip(luma * 0.36, 22, 95),
            ], axis=-1)
        hf = 0.35 + 0.45 * pebble + 0.20 * n_macro
        metal = np.zeros((h, w), dtype=np.float32)
        rough = np.clip(0.56 + 0.24 * (1.0 - pebble), 0.44, 0.86)

    elif tier == "turtle":
        # Organic hexagonal emerald-jade turtle scute shell plates!
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sc = max(24.0, w / 28.0)
        hx = np.cos(xx / sc * math.pi)
        hy = np.cos((xx * 0.5 + yy * 0.866) / sc * math.pi)
        hz = np.cos((-xx * 0.5 + yy * 0.866) / sc * math.pi)
        cells = normalize01(np.abs(hx * hy * hz) ** 0.35)
        grooves = smoothstep(0.10, 0.28, cells)
        c_dark = np.array([34.0, 98.0, 56.0], dtype=np.float32)
        c_hi = np.array([82.0, 188.0, 102.0], dtype=np.float32)
        rgb = (c_dark + (c_hi - c_dark) * (0.35 + 0.65 * cells)[..., None]) * (0.55 + 0.45 * grooves[..., None])
        hf = 0.20 + 0.68 * grooves * (0.5 + 0.5 * cells) + 0.12 * n_fine
        rough = np.clip(0.28 + 0.32 * (1.0 - grooves), 0.22, 0.72)
        sss = np.full((h, w), 0.32, dtype=np.float32)

    else:  # elytra
        # Iridescent armored dragonfly-chitin wing scales + metallic spine ribs
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ribs = np.power(0.5 + 0.5 * np.sin((xx * 0.045 + yy * 0.025 + n_warp * 3.0) * math.pi), 4.0)
        irid = normalize01(n_warp)
        c1 = np.array([124.0, 128.0, 148.0], dtype=np.float32)
        c2 = np.array([172.0, 162.0, 206.0], dtype=np.float32)
        rgb = c1 * (1.0 - irid[..., None]) + c2 * irid[..., None] + ribs[..., None] * 34.0
        hf = 0.38 + 0.38 * ribs + 0.24 * n_fine
        metal = np.clip(0.42 + 0.35 * ribs, 0.25, 0.85)
        rough = np.clip(0.18 + 0.22 * (1.0 - ribs), 0.12, 0.46)

    return np.clip(rgb, 0.0, 255.0), np.clip(hf, 0.0, 1.0), metal, emi, rough, sss


# ---------------------------------------------------------------------------
# 2. Bespoke 1024x1024 Forged Swords (ALL 7 Tiers!)
# ---------------------------------------------------------------------------

def _generate_sword_1024(tier: str, size: int = 1024, seed: int = 5100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Analytically sculpt a photorealistic 1024x1024 forged sword matching Minecraft's exact
    bottom-left -> top-right diagonal weapon silhouette (held & hotbar aligned!):
      - Tapered double-edged blade with crisp faceted bevel & recessed central blood-groove fuller
      - Tier-authentic forged crossguard with curled wing-tips & central medallion
      - Stitched diagonal leather-wrapped grip with metallic wire bands
      - Faceted ornamental pommel with glowing/jewel core!
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx + 0.5) / size          # 0 (left) -> 1 (right)
    v = 1.0 - (yy + 0.5) / size    # 0 (bottom) -> 1 (top)

    # Rotated sword-axis coordinates:
    # s = position along sword from bottom-left (0) to top-right (sqrt(2) ≈ 1.4142)
    # t = signed perpendicular offset from blade centerline
    inv_s2 = 1.0 / math.sqrt(2.0)
    s = (u + v) * inv_s2
    t = (u - v) * inv_s2
    at = np.abs(t)

    # Material field for the blade
    mat_rgb, mat_h, mat_m, mat_e, mat_r, mat_s = _make_material_fields(tier, size, size, seed)

    # --- A. Blade Geometry (s in [0.51 .. 1.29], razor-pointed tip at s=1.29!) ---
    s_b0, s_b1 = 0.515, 1.285
    bs = np.clip((s - s_b0) / (s_b1 - s_b0), 0.0, 1.0)
    # Broad sturdy ricasso near guard -> subtle waist -> heroic broadsword width -> crisp diamond point!
    tip_taper = np.where(bs < 0.78, 1.0 - 0.10 * (bs / 0.78), np.maximum(0.0, 1.0 - np.maximum(0.0, (bs - 0.78) / 0.22) ** 1.15))
    half_w = (0.092 if tier in ("netherite", "diamond") else 0.085) * tip_taper
    blade_mask = (s >= s_b0) & (s <= s_b1) & (at <= half_w)

    # Crisp double-beveled diamond cross-section + recessed central fuller groove!
    rel_t = np.where(half_w > 1e-4, np.clip(at / np.maximum(half_w, 1e-4), 0.0, 1.0), 1.0)
    bevel_h = np.clip(1.0 - rel_t, 0.0, 1.0)  # Peaks at centerline ridge, slopes sharply to razor edge!
    fuller_mask = (bs > 0.04) & (bs < 0.68) & (rel_t < 0.28)
    fuller_depth = np.where(fuller_mask, np.cos((rel_t / 0.28) * math.pi * 0.5) * smoothstep(0.68, 0.58, bs) * smoothstep(0.04, 0.10, bs), 0.0)
    blade_h = np.clip(0.32 + 0.58 * np.power(bevel_h, 0.78) - 0.28 * fuller_depth + 0.10 * (mat_h - 0.5), 0.05, 1.0)

    # Razor edge glint along outer bevels!
    edge_glint = smoothstep(0.64, 0.94, rel_t) * blade_mask
    # Glowing engraved runes inside fuller for Diamond & Netherite!
    rune_wave = np.sin(bs * 42.0) * np.cos(rel_t * 14.0)
    rune_mask = (
        (tier in ("diamond", "netherite"))
        & fuller_mask
        & (rel_t < 0.16)
        & (rune_wave > 0.35)
    )

    # --- B. Sculpted Crossguard (centered at s=0.49, perpendicular span |t| <= 0.215) ---
    guard_half_t = 0.220 if tier in ("netherite", "diamond", "gold") else 0.200
    # Slightly flared & arched medieval wings curving toward blade tip
    g_curve = 0.032 * (at / guard_half_t) ** 1.8
    g_thick = 0.048 * (1.0 - 0.35 * (at / guard_half_t) ** 1.6) + 0.014 * np.exp(-((at / 0.05) ** 2))
    guard_dist = np.abs(s - (0.495 + g_curve))
    guard_mask = (at <= guard_half_t) & (guard_dist <= g_thick)
    guard_h = np.clip(0.50 + 0.45 * (1.0 - (guard_dist / np.maximum(g_thick, 1e-4)) ** 1.6) + 0.08 * np.cos(at * 55.0), 0.1, 1.0)

    # --- C. Stitched Leather-Wrapped Grip (s in [0.22 .. 0.47], |t| <= 0.038) ---
    grip_w = 0.038 + 0.004 * np.sin((s - 0.22) * 58.0)
    grip_mask = (s >= 0.22) & (s <= 0.475) & (at <= grip_w) & (~guard_mask)
    wrap_band = 0.5 + 0.5 * np.sin((s * 72.0 + t * 24.0))
    grip_cyl = np.sqrt(np.maximum(0.0, 1.0 - np.clip(at / np.maximum(grip_w, 1e-4), 0.0, 1.0) ** 2))
    grip_h = np.clip(0.28 + 0.46 * grip_cyl + 0.14 * wrap_band, 0.05, 1.0)

    # --- D. Ornamental Faceted Pommel (centered at s=0.185, t=0) ---
    p_r = np.sqrt(((s - 0.185) / 0.068) ** 2 + (t / 0.068) ** 2)
    pommel_mask = p_r <= 1.0
    pommel_gem = p_r <= 0.52
    pommel_h = np.clip(0.35 + 0.60 * np.sqrt(np.maximum(0.0, 1.0 - np.minimum(p_r, 1.0) ** 2)), 0.05, 1.0)

    # Tier-specific guard, grip & pommel-gem palettes
    guard_colors = {
        "wood":      (108, 72, 40),
        "stone":     (96, 100, 108),
        "copper":    (184, 104, 62),
        "iron":      (168, 174, 186),
        "gold":      (244, 188, 52),
        "diamond":   (52, 118, 146),
        "netherite": (188, 142, 62),  # Ancient gold-inlaid dark Netherite guard!
    }
    gem_colors = {
        "wood":      (142, 104, 64),
        "stone":     (132, 138, 146),
        "copper":    (84, 198, 164),   # Patina turquoise cabochon
        "iron":      (192, 206, 224),  # Polished steel boss
        "gold":      (224, 38, 62),    # Royal ruby gem!
        "diamond":   (126, 252, 255),  # Radiant diamond crystal!
        "netherite": (255, 128, 36),   # Glowing molten ember core!
    }
    grip_cols = {
        "wood":      (94, 58, 30),
        "stone":     (88, 62, 42),
        "copper":    (96, 52, 34),
        "iron":      (86, 46, 30),
        "gold":      (134, 28, 38),    # Royal crimson velvet grip!
        "diamond":   (46, 34, 68),     # Deep royal indigo leather grip!
        "netherite": (44, 32, 38),     # Obsidian-wrapped charcoal leather!
    }

    # Assemble RGBA, Height, Metal, Emissive, Rough, SSS
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    hf = np.zeros((size, size), dtype=np.float32)
    met = np.zeros((size, size), dtype=np.float32)
    emi = np.zeros((size, size), dtype=np.float32)
    rou = np.full((size, size), 0.65, dtype=np.float32)
    sss = np.zeros((size, size), dtype=np.float32)

    # 1) Blade layer
    # Subtle bevel shading (one side slightly sunlit, fuller slightly recessed!)
    bevel_shade = 0.86 + 0.24 * np.where(t >= 0, 1.0 - 0.3 * rel_t, 0.72 + 0.28 * rel_t) - 0.24 * fuller_depth + 0.18 * edge_glint
    b_rgb = np.clip(mat_rgb * bevel_shade[..., None], 16, 255)
    rgb = np.where(blade_mask[..., None], b_rgb, rgb)
    hf = np.where(blade_mask, blade_h, hf)
    met = np.where(blade_mask, mat_m, met)
    emi = np.where(blade_mask, mat_e, emi)
    rou = np.where(blade_mask, np.clip(mat_r - 0.05 * edge_glint, 0.04, 0.90), rou)
    sss = np.where(blade_mask, mat_s, sss)

    # Glowing runes inside blade fuller
    if np.any(rune_mask):
        rcol = np.array([148.0, 255.0, 255.0] if tier == "diamond" else [255.0, 162.0, 48.0], dtype=np.float32)
        rgb = np.where(rune_mask[..., None], rcol, rgb)
        emi = np.where(rune_mask, 0.88, emi)
        rou = np.where(rune_mask, 0.08, rou)

    # 2) Leather grip layer
    g_base = np.array(grip_cols[tier], dtype=np.float32)
    g_rgb = np.clip(g_base * (0.62 + 0.36 * grip_cyl + 0.16 * wrap_band)[..., None], 14, 240)
    rgb = np.where(grip_mask[..., None], g_rgb, rgb)
    hf = np.where(grip_mask, grip_h, hf)
    met = np.where(grip_mask, 0.0, met)
    emi = np.where(grip_mask, 0.0, emi)
    rou = np.where(grip_mask, 0.74, rou)

    # 3) Crossguard layer
    gc = np.array(guard_colors[tier], dtype=np.float32)
    g_spec = 0.72 + 0.38 * guard_h
    g_met = 0.0 if tier in ("wood", "stone") else 0.96
    g_rou = 0.62 if tier in ("wood", "stone") else 0.14
    rgb = np.where(guard_mask[..., None], np.clip(gc * g_spec[..., None], 16, 255), rgb)
    hf = np.where(guard_mask, guard_h, hf)
    met = np.where(guard_mask, g_met, met)
    emi = np.where(guard_mask, 0.0, emi)
    rou = np.where(guard_mask, g_rou, rou)

    # 4) Pommel & central gem layer
    rgb = np.where(pommel_mask[..., None], np.clip(gc * (0.70 + 0.38 * pommel_h)[..., None], 16, 255), rgb)
    hf = np.where(pommel_mask, pommel_h, hf)
    met = np.where(pommel_mask, g_met, met)
    rou = np.where(pommel_mask, g_rou, rou)

    gem_c = np.array(gem_colors[tier], dtype=np.float32)
    gem_hi = 0.72 + 0.42 * np.clip(1.0 - p_r / 0.52, 0.0, 1.0)
    rgb = np.where(pommel_gem[..., None], np.clip(gem_c * gem_hi[..., None], 18, 255), rgb)
    met = np.where(pommel_gem, 0.15 if tier in ("gold", "diamond", "netherite") else g_met, met)
    emi = np.where(pommel_gem, 0.75 if tier in ("diamond", "netherite") else (0.30 if tier == "gold" else 0.0), emi)
    rou = np.where(pommel_gem, 0.06 if tier in ("gold", "diamond", "netherite", "copper") else g_rou, rou)

    opaque = blade_mask | guard_mask | grip_mask | pommel_mask
    # Edge-bleed color outward slightly to eliminate dark mipmap borders on held weapons!
    mean_c = rgb[opaque].mean(axis=0) if np.any(opaque) else np.array([180.0, 180.0, 180.0])
    rgb_bled = np.where(opaque[..., None], rgb, mean_c[None, None, :])
    albedo = np.concatenate([np.clip(rgb_bled, 0, 255).astype(np.uint8), np.where(opaque, 255, 0).astype(np.uint8)[..., None]], axis=-1)

    h_sm = np.asarray(Image.fromarray((hf * 255.0).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=np.float32) / 255.0
    normal = height_to_normal(h_sm, strength=7.5, periodic=False)
    mers = pack_mer(met, emi, rou, sss)
    return albedo, mers, normal


# ---------------------------------------------------------------------------
# 3. 1024px UV-Exact Wearable Armor Models (ALL 26 files!)
# ---------------------------------------------------------------------------

def _upgrade_wearable_armor_1024(
    ref_path: Path,
    tier: str,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Upgrade any vanilla wearable armor texture (64x32 -> 1024x512, or 64x64 baby -> 1024x1024)
    to TRUE 1024px forged 3D PBR armor while keeping 100% pixel-exact Mojang UV boundaries,
    exact leather dyeable alpha (A=255 neutral dyeable body, A=1 untinted brown trim, A=0 air),
    beveled plate borders, recessed seams, and hammered rivets!
    """
    orig = np.asarray(Image.open(ref_path).convert("RGBA"))
    oh, ow = orig.shape[:2]
    scale = 1024 // ow  # 16x upscale (64x32 -> 1024x512, 64x64 -> 1024x1024)
    tw, th = ow * scale, oh * scale

    # Exact vanilla alpha mask & dye-strap mask (critical for leather_1/2/baby!)
    orig_a = orig[..., 3]
    alpha_up = np.repeat(np.repeat(orig_a, scale, axis=0), scale, axis=1)
    is_leather_dye = tier == "leather"
    opaque = alpha_up > 0
    strap_mask = (alpha_up == 1) if is_leather_dye else np.zeros((th, tw), dtype=bool)
    body_mask = (alpha_up == 255) if is_leather_dye else opaque

    # Smooth vanilla shading guide (preserves Mojang's exact belt, buckle, visor & collar design!)
    orig_lum = (0.299 * orig[..., 0] + 0.587 * orig[..., 1] + 0.114 * orig[..., 2]).astype(np.float32)
    v_op = orig_a > 0
    mean_ol = float(orig_lum[v_op].mean()) if np.any(v_op) else 140.0
    # Normalize vanilla tonal variation around 1.0 (clipped cleanly)
    lum_bled = np.where(v_op, orig_lum, mean_ol)
    lum_up = np.asarray(Image.fromarray(np.clip(lum_bled, 0, 255).astype(np.uint8), mode="L").resize((tw, th), Image.Resampling.BICUBIC), dtype=np.float32)
    tonal_guide = np.clip(lum_up / max(mean_ol, 1.0), 0.58, 1.38)

    # Detect crisp armor plate edges & vanilla dark trim seams for sculpted 3D beveling!
    # Distance inward from transparent UV border (bevel width ~12px at 1024w)
    op_img = Image.fromarray(np.where(opaque, 255, 0).astype(np.uint8), mode="L")
    eroded_1 = np.asarray(op_img.filter(ImageFilter.MinFilter(7)), dtype=np.float32) / 255.0
    eroded_2 = np.asarray(op_img.filter(ImageFilter.MinFilter(15)), dtype=np.float32) / 255.0
    border_bevel = np.clip((eroded_1 + eroded_2) * 0.5, 0.0, 1.0)
    trim_band = opaque & (eroded_2 < 0.5)

    # Generate high-res 1024px forged material
    mat_rgb, mat_h, mat_m, mat_e, mat_r, mat_s = _make_material_fields(tier, th, tw, seed)

    # Subtle forged panel shading + beveled raised rim trim + rivets!
    panel_grad = np.clip(0.76 + 0.30 * tonal_guide, 0.55, 1.24)
    rgb = mat_rgb * panel_grad[..., None]

    # Raised metallic trim band along armor plate edges (gold filigree on Netherite, bright steel on Iron/Diamond!)
    if tier == "netherite":
        trim_col = np.array([218.0, 168.0, 74.0], dtype=np.float32)
        rgb = np.where(trim_band[..., None], rgb * 0.55 + trim_col * 0.45, rgb)
        mat_e = np.where(trim_band, np.maximum(mat_e, 0.16), mat_e)
    elif tier == "diamond":
        trim_col = np.array([156.0, 252.0, 255.0], dtype=np.float32)
        rgb = np.where(trim_band[..., None], rgb * 0.65 + trim_col * 0.35, rgb)
        mat_e = np.where(trim_band, np.maximum(mat_e, 0.22), mat_e)
    elif tier in ("iron", "gold", "copper"):
        rgb = np.where(trim_band[..., None], rgb * 1.12, rgb)
    elif tier == "leather":
        # Keep dyeable body STRICTLY neutral grayscale (R==G==B) so Minecraft dyes look vivid & pure!
        g_body = np.clip(rgb[..., 0] * (0.94 + 0.06 * border_bevel), 88.0, 236.0)
        rgb = np.stack([g_body, g_body, g_body], axis=-1)

    # Untinted leather straps & brass buckles (alpha == 1 in vanilla leather_1/2/baby!)
    if np.any(strap_mask):
        strap_rgb = np.array([104.0, 62.0, 34.0], dtype=np.float32) * (0.78 + 0.34 * mat_h[..., None])
        rgb = np.where(strap_mask[..., None], strap_rgb, rgb)
        mat_r = np.where(strap_mask, 0.52, mat_r)

    # Sculpted 3D armor heightmap: bevel dome + vanilla panel relief + material grain + raised trim rim!
    hf = np.clip(
        (0.26 + 0.30 * border_bevel + 0.24 * np.clip((tonal_guide - 0.65) / 0.65, 0.0, 1.0) + 0.22 * mat_h + (0.14 * trim_band))
        * opaque,
        0.0,
        1.0,
    ).astype(np.float32)

    # Edge-bleed rgb into transparent UV space (prevents dark black seams at UV edges!)
    mean_c = rgb[opaque].mean(axis=0) if np.any(opaque) else np.array([160.0, 160.0, 160.0])
    rgb_out = np.where(opaque[..., None], np.clip(rgb, 8, 255), mean_c[None, None, :]).astype(np.uint8)
    # Preserve EXACT vanilla alpha values (0, 1, 255)!
    albedo = np.concatenate([rgb_out, alpha_up[..., None]], axis=-1)

    h_sm = np.asarray(Image.fromarray((hf * 255.0).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=1.1)), dtype=np.float32) / 255.0
    normal = height_to_normal(h_sm, strength=7.0, periodic=False)
    mers = pack_mer(mat_m, mat_e, mat_r, mat_s)
    return albedo, mers, normal


# ---------------------------------------------------------------------------
# 4. 1024x1024 Armor Inventory Icons (ALL 31 Icons!)
# ---------------------------------------------------------------------------

def _upgrade_armor_icon_1024(
    ref_path: Path,
    tier: str,
    seed: int,
    size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Transform a 16x16 vanilla armor item icon into a smooth, curved, sculpted 1024x1024 3D PBR
    inventory icon (zero blocky 16px stairsteps!) while preserving exact Bedrock dyeable alpha
    (A=3 untinted brown straps, A=255 grayscale dyeable body) on leather icons!
    """
    orig = np.asarray(Image.open(ref_path).convert("RGBA"))
    orig_a = orig[..., 3]
    is_leather_dye = (tier == "leather") and (3 in np.unique(orig_a))

    # Smooth organic contour from 16x16 silhouette (bicubic + crisp threshold = smooth sculpted curves!)
    op_raw = np.where(orig_a > 0, 255, 0).astype(np.uint8)
    op_up = np.asarray(Image.fromarray(op_raw, mode="L").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)
    op_blur = np.asarray(Image.fromarray(np.clip(op_up, 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=size * 0.014)), dtype=np.float32)
    opaque = op_blur >= 122.0

    # Smooth untinted strap mask if leather icon (alpha == 3)
    if is_leather_dye:
        st_raw = np.where(orig_a == 3, 255, 0).astype(np.uint8)
        st_up = np.asarray(Image.fromarray(st_raw, mode="L").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)
        strap_mask = opaque & (st_up >= 128.0)
    else:
        strap_mask = np.zeros((size, size), dtype=bool)

    # Smooth vanilla shading guide (preserves helmet visor opening, chestplate neckline, boot cuffs!)
    orig_lum = (0.299 * orig[..., 0] + 0.587 * orig[..., 1] + 0.114 * orig[..., 2]).astype(np.float32)
    v_op = orig_a > 0
    mean_ol = float(orig_lum[v_op].mean()) if np.any(v_op) else 140.0
    lum_bled = np.where(v_op, orig_lum, mean_ol)
    lum_up = np.asarray(Image.fromarray(np.clip(lum_bled, 0, 255).astype(np.uint8), mode="L").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)
    tonal = np.clip(lum_up / max(mean_ol, 1.0), 0.52, 1.42)

    # Soft 3D pillow/dome inflation inside icon silhouette!
    op_u8 = np.where(opaque, 255, 0).astype(np.uint8)
    dome = np.asarray(Image.fromarray(op_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=size * 0.045)), dtype=np.float32) / 255.0
    rim_in = np.asarray(Image.fromarray(op_u8, mode="L").filter(ImageFilter.MinFilter(17)), dtype=np.float32) / 255.0
    trim_band = opaque & (rim_in < 0.5)

    mat_rgb, mat_h, mat_m, mat_e, mat_r, mat_s = _make_material_fields(tier, size, size, seed)

    # Lighting gradient (top-left studio highlight -> bottom-right sculptural depth!)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    studio = 1.14 - 0.28 * (0.55 * xx + 0.45 * yy)
    rgb = mat_rgb * np.clip(0.68 + 0.34 * tonal, 0.52, 1.26)[..., None] * (0.74 + 0.32 * dome)[..., None] * studio[..., None]

    if tier == "netherite":
        rgb = np.where(trim_band[..., None], rgb * 0.48 + np.array([224.0, 172.0, 74.0]) * 0.52, rgb)
        mat_e = np.where(trim_band, np.maximum(mat_e, 0.22), mat_e)
    elif tier == "diamond":
        rgb = np.where(trim_band[..., None], rgb * 0.62 + np.array([156.0, 252.0, 255.0]) * 0.38, rgb)
        mat_e = np.where(trim_band, np.maximum(mat_e, 0.25), mat_e)
    elif tier in ("iron", "gold", "copper"):
        rgb = np.where(trim_band[..., None], rgb * 1.14, rgb)
    elif tier == "leather":
        g_body = np.clip(rgb[..., 0], 78.0, 232.0)
        rgb = np.stack([g_body, g_body, g_body], axis=-1)

    if np.any(strap_mask):
        strap_rgb = np.array([98.0, 58.0, 32.0], dtype=np.float32) * (0.76 + 0.36 * mat_h[..., None])
        rgb = np.where(strap_mask[..., None], strap_rgb, rgb)
        mat_r = np.where(strap_mask, 0.52, mat_r)

    hf = np.clip((0.20 + 0.46 * dome + 0.20 * np.clip((tonal - 0.55) / 0.75, 0.0, 1.0) + 0.16 * mat_h + 0.10 * trim_band) * opaque, 0.0, 1.0).astype(np.float32)

    alpha_out = np.where(opaque, 255, 0).astype(np.uint8)
    if is_leather_dye:
        alpha_out = np.where(strap_mask, 3, alpha_out).astype(np.uint8)

    mean_c = rgb[opaque].mean(axis=0) if np.any(opaque) else np.array([160.0, 160.0, 160.0])
    rgb_out = np.where(opaque[..., None], np.clip(rgb, 8, 255), mean_c[None, None, :]).astype(np.uint8)
    albedo = np.concatenate([rgb_out, alpha_out[..., None]], axis=-1)

    h_sm = np.asarray(Image.fromarray((hf * 255.0).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.float32) / 255.0
    normal = height_to_normal(h_sm, strength=7.2, periodic=False)
    mers = pack_mer(mat_m, mat_e, mat_r, mat_s)
    return albedo, mers, normal


# ---------------------------------------------------------------------------
# 5. Master Installer for ALL Swords & Armor (root 1024px + smooth_64x!)
# ---------------------------------------------------------------------------

def install_swords_and_armor_1024(
    stage_root: Path,
    smooth_sub: Optional[Path] = None,
) -> Dict[str, int]:
    """
    Synthesizes and installs ALL 7 Swords (1024x1024), ALL 26 Wearable Armor Models (1024x512 /
    1024x1024), and ALL 31 Armor Inventory Icons (1024x1024) with Full 3D PBR (albedo + normal +
    MERS + .texture_set.json) into root AND scaled lightweight versions into smooth_64x!
    """
    items_root = stage_root / "textures/items"
    armor_root = stage_root / "textures/models/armor"
    items_sm = (smooth_sub / "textures/items") if (smooth_sub and smooth_sub.exists()) else None
    armor_sm = (smooth_sub / "textures/models/armor") if (smooth_sub and smooth_sub.exists()) else None
    items_root.mkdir(parents=True, exist_ok=True)
    armor_root.mkdir(parents=True, exist_ok=True)

    def _save_set(folder: Path, sm_folder: Optional[Path], stem: str, a: np.ndarray, m: np.ndarray, n: np.ndarray, sm_w: int, sm_h: int) -> None:
        _save_png(a, folder / f"{stem}.png")
        _save_png(m, folder / f"{stem}_mers.png")
        _save_png(n, folder / f"{stem}_normal.png")
        _write_ts(folder, stem)
        if sm_folder is not None:
            sm_folder.mkdir(parents=True, exist_ok=True)
            # Preserve exact leather dyeable alpha values when downscaling for smooth_64x!
            if "leather" in stem:
                sa = np.asarray(Image.fromarray(a, mode="RGBA").resize((sm_w, sm_h), Image.Resampling.NEAREST))
            else:
                sa = _resize_array(a, sm_h, sm_w, is_normal=False, is_mer=False)
            sm = _resize_array(m, sm_h, sm_w, is_normal=False, is_mer=True)
            sn = renormalize_normal(_resize_array(n, sm_h, sm_w, is_normal=True, is_mer=False))
            _save_png(sa, sm_folder / f"{stem}.png")
            _save_png(sm, sm_folder / f"{stem}_mers.png")
            _save_png(sn, sm_folder / f"{stem}_normal.png")
            _write_ts(sm_folder, stem)

    # 1. ALL 7 Swords (1024x1024!)
    sword_tiers = ["wood", "stone", "copper", "iron", "gold", "diamond", "netherite"]

    def _build_sword(pair):
        idx, tier = pair
        a, m, n = _generate_sword_1024(tier, size=1024, seed=5100 + idx * 37)
        _save_set(items_root, items_sm, f"{tier}_sword", a, m, n, 128, 128)

    # 2. ALL 26 Wearable Armor Models (1024x512 adult, 1024x1024 baby!)
    armor_models = [
        ("leather_1.tga",        "leather_1",         "leather"),
        ("leather_2.tga",        "leather_2",         "leather"),
        ("leather_baby.tga",     "leather_baby",      "leather"),
        ("cloth_1.png",          "cloth_1",           "cloth"),
        ("cloth_2.png",          "cloth_2",           "cloth"),
        ("chain_1.png",          "chain_1",           "chain"),
        ("chain_2.png",          "chain_2",           "chain"),
        ("chainmail_baby.png",   "chainmail_baby",    "chain"),
        ("copper_1.png",         "copper_1",          "copper"),
        ("copper_2.png",         "copper_2",          "copper"),
        ("copper_baby.png",      "copper_baby",       "copper"),
        ("iron_1.png",           "iron_1",            "iron"),
        ("iron_2.png",           "iron_2",            "iron"),
        ("iron_baby.png",        "iron_baby",         "iron"),
        ("gold_1.png",           "gold_1",            "gold"),
        ("gold_2.png",           "gold_2",            "gold"),
        ("gold_baby.png",        "gold_baby",         "gold"),
        ("diamond_1.png",        "diamond_1",         "diamond"),
        ("diamond_2.png",        "diamond_2",         "diamond"),
        ("diamond_baby.png",     "diamond_baby",      "diamond"),
        ("netherite_1.png",      "netherite_1",       "netherite"),
        ("netherite_2.png",      "netherite_2",       "netherite"),
        ("netherite_baby.png",   "netherite_baby",    "netherite"),
        ("turtle_1.png",         "turtle_1",          "turtle"),
        ("turtle_scute_baby.png","turtle_scute_baby", "turtle"),
        ("elytra.png",           "elytra",            "elytra"),
    ]

    def _build_armor_model(pair):
        idx, (ref_fn, stem, tier) = pair
        ref_p = REF_RP / "textures/models/armor" / ref_fn
        if not ref_p.exists():
            return 0
        a, m, n = _upgrade_wearable_armor_1024(ref_p, tier=tier, seed=5300 + idx * 29)
        sm_h = 128 if a.shape[0] == 512 else 256
        _save_set(armor_root, armor_sm, stem, a, m, n, 256, sm_h)
        return 1

    # 3. ALL 31 Armor Inventory Icons (1024x1024!)
    armor_icons = []
    for t_name, mat_tier in [
        ("leather", "leather"),
        ("chainmail", "chain"),
        ("copper", "copper"),
        ("iron", "iron"),
        ("gold", "gold"),
        ("diamond", "diamond"),
        ("netherite", "netherite"),
    ]:
        for piece in ("helmet", "chestplate", "leggings", "boots"):
            stem = f"{t_name}_{piece}"
            ref_png = REF_RP / "textures/items" / f"{stem}.png"
            ref_tga = REF_RP / "textures/items" / f"{stem}.tga"
            rp = ref_tga if ref_tga.exists() else ref_png
            if rp.exists():
                armor_icons.append((rp, stem, mat_tier))
    for extra_stem, extra_tier in [("turtle_helmet", "turtle"), ("elytra", "elytra"), ("broken_elytra", "elytra")]:
        rp = REF_RP / "textures/items" / f"{extra_stem}.png"
        if rp.exists():
            armor_icons.append((rp, extra_stem, extra_tier))

    def _build_armor_icon(pair):
        idx, (rp, stem, tier) = pair
        a, m, n = _upgrade_armor_icon_1024(rp, tier=tier, seed=5600 + idx * 23, size=1024)
        _save_set(items_root, items_sm, stem, a, m, n, 128, 128)
        return 1

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_build_sword, enumerate(sword_tiers)))
        m_cnt = sum(ex.map(_build_armor_model, enumerate(armor_models)))
        i_cnt = sum(ex.map(_build_armor_icon, enumerate(armor_icons)))

    return {"swords_1024": len(sword_tiers), "armor_models_1024": m_cnt, "armor_icons_1024": i_cnt}
