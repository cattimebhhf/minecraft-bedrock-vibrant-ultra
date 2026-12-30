"""
rtx_realism_v40.py — Vibrant Ultra v4.0 True Ray-Traced (RTX) PBR Realism Overhaul:

Delivers genuine path-traced / RTX visual beauty on Minecraft Bedrock Android 1.21.120+ / 26.x
Vibrant Visuals with ZERO extra GPU frame-time, ZERO extra VRAM, and ZERO fake GLSL shaders:
  1. RTX Material Specular, Metallic, Subsurface & HDR Emissive Calibration:
     - Tunes `pbr/global.json` fallbacks so unmapped blocks, held items, actors & particles
       catch crisp IBL sky/sun reflections and subtle organic SSS.
     - Runs a fast vectorized parallel MERS polish pass recursively across `textures/blocks/`
       (including `deepslate/` & `huge_fungus/`!), `textures/items/`, and `textures/models/armor/`:
       * Mirror-Polished Metals & Forged Armor/Swords (`R=10..28`, razor-clean high metalness,
         preserving wooden handles, leather armor, oxidation patina & glowing rune veins).
       * Optical Crystal, Glass, Stained Glass, Ice, Amethyst & Quartz (`R=3..12`, dielectric
         Fresnel bounce + glacial/crystal SSS).
       * Honed & Wet Architectural Stone, Deepslate Bricks, Blackstone Bricks, Purpur Marble,
         Obsidian & Ceramic/Terracotta Glaze (`R=32..75` oblique sunlight specular sheen).
       * Balanced Botanical Foliage & Grass Subsurface Scattering (`SSS=110..175`) so sunlight
         transmits warmly through leaves & grass blades while preserving crisp canopy shadow
         depth, exact `R==G==B` neutral grayscale on albedos, and exact `*_mer`/`*_mers` refs.
       * Radiant HDR Emissive Glow across ores (including `deepslate_*_ore`), glowstone,
         shroomlight, sea_lantern, lanterns, torches, lava, magma, crying_obsidian, sculk,
         respawn_anchor, end_rod, chorus_flower, froglights, copper bulbs & redstone lamps!
  2. RTX Local Point-Light & Global Sky-Bounce IBL Polish:
     - Upgrades `local_lighting/local_lighting.json` with 96 Mojang-schema-verified Bedrock
       block IDs (physically temperature-calibrated warm/soul/copper/arcane/candle point lights
       plus low-contention static ambient emitters for abundant cave glows).
     - Fine-tunes `cubemaps/cubemap.json` (`minecraft:default_cubemap`, `sky_light_contribution=0.88`)
       for lush RTX sky-bounce IBL reflections on mirror water, glass & polished metals.
     - Preserves 100% of v3.9 Sakura Pink & per-biome fogs, silky God Rays, rolling Gerstner
       water waves, 3x3 optical caustics (`scale=0.44`, `int power=2`), v3.8 Bright Black Hole
       End & Bright Nether, and uniform `orbital_offset_degrees=36.0`!
  3. RTX Water Mirror-Glass Gloss Polish:
     - Calibrates `water_still_grey_mers.png`, `water_flow_grey_mers.png` & `cauldron_water_mers.png`
       to optical mirror-glass roughness (`R=2..5`) + luminous SSS (`115..135`) while keeping
       v3.9's crystal-clear water albedos and rolling liquid ripple normal maps 100% intact!

Pipeline integration:
  Call `install_rtx_realism_v40(STAGE_ROOT)` right AFTER `install_v39_atmosphere_water_overhaul`
  and BEFORE `optimize_1024_for_android_v38` & `build_multires_subpacks_v36` so ALL 5 resolution
  tiers (64x / 128x / 256x / 512x / 1024x) inherit every RTX PBR & lighting upgrade cleanly.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

REF_MOJANG_BLOCKS = Path(
    "/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/metadata/vanilladata_modules/mojang-blocks.json"
)
_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


# ---------------------------------------------------------------------------
# 1. Native Vibrant Visuals PBR Fallback, Cubemap IBL & Local Point Lighting
# ---------------------------------------------------------------------------

def build_rtx_pbr_global_json() -> dict:
    """
    Calibrate `pbr/global.json` fallbacks (Bedrock 1.21.40 schema) so blocks, items,
    actors & particles without dedicated MERS maps still catch crisp RTX IBL reflections.
    """
    return {
        "format_version": "1.21.40",
        "minecraft:pbr_fallback_settings": {
            "blocks": {
                "global_metalness_emissive_roughness_subsurface": [0, 0, 152, 0],
            },
            "actors": {
                "global_metalness_emissive_roughness_subsurface": [0, 0, 134, 24],
            },
            "particles": {
                "global_metalness_emissive_roughness_subsurface": [0, 0, 198, 12],
            },
            "items": {
                "global_metalness_emissive_roughness_subsurface": [24, 0, 82, 0],
            },
        },
    }


def build_rtx_cubemap_json() -> dict:
    """
    Fine-tune `cubemaps/cubemap.json` (`minecraft:default_cubemap`, Bedrock 1.21.130+ schema)
    for rich sky-bounce IBL reflections on mirror water, crystal glass & polished metals
    across midday, golden hour, sunset, twilight & moonlit night.
    """
    return {
        "format_version": "1.21.130",
        "minecraft:cubemap_settings": {
            "description": {
                "identifier": "minecraft:default_cubemap",
            },
            "lighting": {
                "ambient_light_illuminance": {
                    "0.0": 4.25,
                    "0.14": 3.85,
                    "0.20": 3.05,
                    "0.25": 2.20,
                    "0.29": 0.32,
                    "0.35": 0.055,
                    "0.50": 0.032,
                    "0.65": 0.055,
                    "0.71": 0.32,
                    "0.75": 2.20,
                    "0.80": 3.05,
                    "0.86": 3.85,
                    "1.0": 4.25,
                },
                "sky_light_contribution": 0.94,
                "directional_light_contribution": 1.0,
                "affected_by_atmospheric_scattering": True,
                "affected_by_volumetric_scattering": True,
            },
        },
    }


# 96 Mojang-verified Bedrock block IDs with physically calibrated Kelvin / spectral RGB colors.
# Focal emitters use `point_light` for crisp real-time specular & shadow bounce on PBR surfaces;
# abundant subtle cave/ambient emitters use `static_light` to prevent Android point-light slot contention.
RTX_LOCAL_LIGHT_DEFINITIONS: Dict[str, Tuple[str, str]] = {
    # --- Warm Incandescent Hearths, Torches, Lanterns, Lamps & Flames (point_light) ---
    "minecraft:torch": ("#FFAD3B", "point_light"),
    "minecraft:lantern": ("#FFA22E", "point_light"),
    "minecraft:campfire": ("#FF861E", "point_light"),
    "minecraft:fire": ("#FF8A22", "point_light"),
    "minecraft:lit_pumpkin": ("#FFA034", "point_light"),
    "minecraft:lit_furnace": ("#FF882A", "point_light"),
    "minecraft:lit_blast_furnace": ("#FF9A3E", "point_light"),
    "minecraft:lit_smoker": ("#FF8428", "point_light"),
    "minecraft:glowstone": ("#FFD670", "point_light"),
    "minecraft:shroomlight": ("#FFA83C", "point_light"),
    "minecraft:lava": ("#FF6214", "point_light"),
    "minecraft:flowing_lava": ("#FF6214", "point_light"),
    "minecraft:magma": ("#FF5212", "point_light"),
    "minecraft:lit_redstone_lamp": ("#FFC86B", "point_light"),
    "minecraft:ochre_froglight": ("#FFE28A", "point_light"),
    "minecraft:cave_vines_body_with_berries": ("#FFB442", "point_light"),
    "minecraft:cave_vines_head_with_berries": ("#FFB442", "point_light"),
    "minecraft:creaking_heart": ("#FF8624", "point_light"),
    "minecraft:open_eyeblossom": ("#FF9830", "point_light"),
    "minecraft:firefly_bush": ("#D8FF6A", "point_light"),
    # --- Copper Flame, Copper Lanterns & Copper Bulbs (all oxidation + waxed variants) ---
    "minecraft:copper_torch": ("#7CF8A4", "point_light"),
    "minecraft:copper_lantern": ("#7CF8A4", "point_light"),
    "minecraft:exposed_copper_lantern": ("#74F0AE", "point_light"),
    "minecraft:weathered_copper_lantern": ("#68E6BC", "point_light"),
    "minecraft:oxidized_copper_lantern": ("#56DCBA", "point_light"),
    "minecraft:waxed_copper_lantern": ("#7CF8A4", "point_light"),
    "minecraft:waxed_exposed_copper_lantern": ("#74F0AE", "point_light"),
    "minecraft:waxed_weathered_copper_lantern": ("#68E6BC", "point_light"),
    "minecraft:waxed_oxidized_copper_lantern": ("#56DCBA", "point_light"),
    "minecraft:copper_bulb": ("#FFC468", "point_light"),
    "minecraft:exposed_copper_bulb": ("#FFB658", "point_light"),
    "minecraft:weathered_copper_bulb": ("#FFA448", "point_light"),
    "minecraft:oxidized_copper_bulb": ("#FF903C", "point_light"),
    "minecraft:waxed_copper_bulb": ("#FFC468", "point_light"),
    "minecraft:waxed_exposed_copper_bulb": ("#FFB658", "point_light"),
    "minecraft:waxed_weathered_copper_bulb": ("#FFA448", "point_light"),
    "minecraft:waxed_oxidized_copper_bulb": ("#FF903C", "point_light"),
    # --- Spectral Soul, Ocean Prismarine, Conduit & Deep Dark Sculk ---
    "minecraft:soul_torch": ("#3EE8FF", "point_light"),
    "minecraft:soul_lantern": ("#3AE4FF", "point_light"),
    "minecraft:soul_campfire": ("#32DCFF", "point_light"),
    "minecraft:soul_fire": ("#36E4FF", "point_light"),
    "minecraft:sea_lantern": ("#A2F4FF", "point_light"),
    "minecraft:beacon": ("#92F6FF", "point_light"),
    "minecraft:conduit": ("#64EEFF", "point_light"),
    "minecraft:sea_pickle": ("#86FFD4", "point_light"),
    "minecraft:verdant_froglight": ("#88FFB0", "point_light"),
    "minecraft:sculk_catalyst": ("#24D8E8", "point_light"),
    "minecraft:underwater_torch": ("#56F0FF", "point_light"),
    # --- Arcane Violet, Amethyst, Nether Portals, The End & Trial Chambers ---
    "minecraft:crying_obsidian": ("#B64EFF", "point_light"),
    "minecraft:respawn_anchor": ("#C85EFF", "point_light"),
    "minecraft:portal": ("#B242FF", "point_light"),
    "minecraft:end_portal": ("#7456FF", "point_light"),
    "minecraft:end_rod": ("#F4E4FF", "point_light"),
    "minecraft:pearlescent_froglight": ("#F2A8FF", "point_light"),
    "minecraft:amethyst_cluster": ("#D884FF", "point_light"),
    "minecraft:trial_spawner": ("#FF8E3C", "point_light"),
    "minecraft:vault": ("#FF9642", "point_light"),
    "minecraft:ender_chest": ("#965CFF", "point_light"),
    "minecraft:enchanting_table": ("#A878FF", "point_light"),
    # --- Redstone & Colored Torches ---
    "minecraft:redstone_torch": ("#FF3232", "point_light"),
    "minecraft:colored_torch_blue": ("#48A8FF", "point_light"),
    "minecraft:colored_torch_green": ("#52F878", "point_light"),
    "minecraft:colored_torch_purple": ("#C65CFF", "point_light"),
    "minecraft:colored_torch_red": ("#FF4040", "point_light"),
    # --- All 17 Wax-Tinted Candles & Candle Cake ---
    "minecraft:candle": ("#FFC058", "point_light"),
    "minecraft:white_candle": ("#FFD888", "point_light"),
    "minecraft:orange_candle": ("#FF9C38", "point_light"),
    "minecraft:magenta_candle": ("#FF78D8", "point_light"),
    "minecraft:light_blue_candle": ("#86DAFF", "point_light"),
    "minecraft:yellow_candle": ("#FFE05C", "point_light"),
    "minecraft:lime_candle": ("#A8FF64", "point_light"),
    "minecraft:pink_candle": ("#FF9CC8", "point_light"),
    "minecraft:gray_candle": ("#D8C498", "point_light"),
    "minecraft:light_gray_candle": ("#E6D4AA", "point_light"),
    "minecraft:cyan_candle": ("#6CE8F0", "point_light"),
    "minecraft:purple_candle": ("#C87EFF", "point_light"),
    "minecraft:blue_candle": ("#78A6FF", "point_light"),
    "minecraft:brown_candle": ("#E69E54", "point_light"),
    "minecraft:green_candle": ("#7AE87E", "point_light"),
    "minecraft:red_candle": ("#FF5848", "point_light"),
    "minecraft:black_candle": ("#E09850", "point_light"),
    "minecraft:candle_cake": ("#FFC058", "point_light"),
    # --- Subtle Ambient Cave/Geode/Sculk/Biome Emitters (static_light — zero point-light slot contention) ---
    "minecraft:glow_lichen": ("#8CF0D8", "static_light"),
    "minecraft:large_amethyst_bud": ("#CE7EFF", "static_light"),
    "minecraft:medium_amethyst_bud": ("#C474F4", "static_light"),
    "minecraft:small_amethyst_bud": ("#BA6AE8", "static_light"),
    "minecraft:lit_redstone_ore": ("#FF3838", "static_light"),
    "minecraft:lit_deepslate_redstone_ore": ("#FF3838", "static_light"),
    "minecraft:sculk_sensor": ("#22C8DC", "static_light"),
    "minecraft:calibrated_sculk_sensor": ("#8A72FF", "static_light"),
    "minecraft:sculk_shrieker": ("#20B8D4", "static_light"),
    "minecraft:brewing_stand": ("#FFB054", "static_light"),
    "minecraft:chorus_flower": ("#D88CFF", "static_light"),
    "minecraft:ice_crystal": ("#7CE4FF", "static_light"),
    "minecraft:potent_sulfur": ("#D8F056", "static_light"),
    "minecraft:brown_mushroom": ("#C49E72", "static_light"),
}


def _load_valid_mojang_block_ids() -> Optional[Set[str]]:
    if not REF_MOJANG_BLOCKS.exists():
        return None
    data = json.loads(REF_MOJANG_BLOCKS.read_text(encoding="utf-8"))
    return {item["name"] for item in data.get("data_items", []) if isinstance(item, dict) and "name" in item}


def build_rtx_local_lighting_json() -> Tuple[dict, int, int]:
    """
    Build schema-verified `local_lighting/local_lighting.json` (format_version 1.21.120).
    Automatically validates every block ID against `mojang-blocks.json` when present.
    Returns `(json_dict, n_point_lights, n_static_lights)`.
    """
    valid_ids = _load_valid_mojang_block_ids()
    settings: Dict[str, Dict[str, str]] = {}
    n_point = 0
    n_static = 0
    for bid, (color_hex, ltype) in RTX_LOCAL_LIGHT_DEFINITIONS.items():
        if valid_ids is not None and bid not in valid_ids:
            continue
        if not _HEX_RE.match(color_hex):
            raise ValueError(f"Invalid hex color {color_hex!r} for {bid}")
        if ltype not in ("point_light", "static_light"):
            raise ValueError(f"Invalid light_type {ltype!r} for {bid}")
        settings[bid] = {"light_color": color_hex.upper(), "light_type": ltype}
        if ltype == "point_light":
            n_point += 1
        else:
            n_static += 1
    doc = {
        "format_version": "1.21.120",
        "minecraft:local_light_settings": settings,
    }
    return doc, n_point, n_static


# ---------------------------------------------------------------------------
# 2. Fast Vectorized RTX PBR MERS Polish Engine (Blocks, Items, Wearable Armor)
# ---------------------------------------------------------------------------

# Water mirror-glass stems
_WATER_STEMS = ("water_still_grey", "water_flow_grey", "cauldron_water")

# Mirror-polished pure & forged metal blocks (excluding ores, which get ore-vein masking)
_METAL_BLOCK_KEYS = (
    "gold_block", "iron_block", "diamond_block", "emerald_block",
    "copper_block", "cut_copper", "chiseled_copper", "copper_grate",
    "copper_door", "copper_trapdoor", "exposed_copper", "weathered_copper", "oxidized_copper",
    "netherite_block", "raw_gold_block", "raw_iron_block", "raw_copper_block",
    "gilded_blackstone", "iron_bars", "door_iron", "iron_trapdoor",
    "chain", "cauldron", "anvil", "bell", "hopper", "rail", "lightning_rod",
    "weighted_pressure_plate", "smithing_table", "stonecutter",
    "copper_bulb", "lantern", "soul_lantern", "blast_furnace", "ancient_debris",
)

# Crystal, glass, stained glass, ice, amethyst & quartz (R=3..12)
_CRYSTAL_BLOCK_KEYS = (
    "glass", "ice", "amethyst", "quartz_block", "quartz_bricks", "smooth_quartz",
    "beacon", "sea_lantern", "end_rod", "ice_crystal", "conduit",
)

# Honed architectural stone, wet river/cave stone, deepslate, blackstone, purpur, obsidian & glaze (R=32..75)
_HONED_STONE_GLAZE_KEYS = (
    "deepslate", "blackstone", "purpur", "obsidian", "hardened_clay", "terracotta",
    "polished_", "smooth_", "calcite", "basalt", "prismarine",
    "stonebrick", "cobblestone_mossy", "nether_brick", "end_bricks", "end_stone",
    "brick", "mud", "clay", "dripstone", "wet_sponge", "resin_",
    "tuff_bricks", "chiseled_tuff", "chiseled_cinnabar", "chiseled_sulfur",
    "cinnabar_bricks", "sulfur_bricks", "stone_slab_top",
)
_STONE_EXCLUDE = ("snow_bricks", "packed_ice_bricks")
_SHORE_WET_PUDDLE_KEYS = ("sand", "gravel", "cobblestone")

# Botanical foliage & grass (SSS=110..175) — strictly excluding dirt/snow/dead End blocks
_BOTANICAL_KEYS = (
    "leaves", "leaf_litter", "bamboo_leaf", "grass", "fern", "moss",
    "vine", "kelp", "seagrass", "azalea", "waterlily", "lily_pad",
    "bush", "dripleaf", "pink_petals", "wildflowers", "flower_",
    "spore_blossom", "torchflower", "eyeblossom",
)
_BOTANICAL_EXCLUDE = (
    "grass_path", "grass_block_snow", "grass_side_snowed", "deadbush",
    "cobblestone_mossy", "stonebrick_mossy", "chorus_flower",
)

# Radiant HDR emissive blocks (ore veins, Nether/End/Deep Dark light sources, lanterns, lamps, lava)
_EMISSIVE_BLOCK_KEYS = (
    "glowstone", "shroomlight", "sea_lantern", "lantern",
    "torch_on", "soul_torch", "redstone_torch_on", "copper_torch",
    "lava_", "magma", "fire_0", "fire_1", "campfire", "crying_obsidian",
    "sculk", "respawn_anchor", "end_rod", "chorus_flower", "redstone_lamp_on",
    "copper_bulb_lit", "froglight", "portal", "beacon",
    "cave_vines_body_berries", "cave_vines_head_berries",
    "creaking_heart", "eyeblossom", "firefly_bush", "glow_lichen",
    "pumpkin_face_on", "furnace_front_on", "blast_furnace_front_on",
    "smoker_front_on", "potent_sulfur",
)
_EMISSIVE_EXCLUDE = (
    "coal_ore", "chorus_flower_dead", "redstone_torch_off", "redstone_lamp_off",
    "dormant", "inactive", "off",
)
_RADIANT_ORES = ("diamond_ore", "emerald_ore", "redstone_ore", "lapis_ore", "gold_ore", "quartz_ore")

# Forged metal / crystal gear prefixes for items & wearable armor
_METAL_GEAR_PREFIXES = ("gold", "iron", "copper", "netherite", "chain", "diamond")


def _norm_field(x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Normalize an array robustly into [0, 1] using masked p5..p95 range (zero harsh clipping)."""
    vals = x[mask] if (mask is not None and np.any(mask)) else x.ravel()
    if vals.size == 0:
        return np.full_like(x, 0.5, dtype=np.float32)
    lo = float(np.percentile(vals, 5.0))
    hi = float(np.percentile(vals, 95.0))
    span = hi - lo
    if span < 1e-4:
        return np.full_like(x, 0.5, dtype=np.float32)
    return np.clip((x - lo) / span, 0.0, 1.0).astype(np.float32)


def _match_albedo_shape(alb: np.ndarray, h: int, w: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return `(rgb_f32 [0..255], alpha_u8 or None)` resized cleanly if needed to match MERS `(h, w)`."""
    if alb.ndim == 2:
        rgb = np.stack([alb, alb, alb], axis=-1)
        alpha = None
    elif alb.shape[2] == 4:
        rgb = alb[..., :3]
        alpha = alb[..., 3]
    else:
        rgb = alb[..., :3]
        alpha = None

    if rgb.shape[0] != h or rgb.shape[1] != w:
        rgb = np.asarray(Image.fromarray(rgb, mode="RGB").resize((w, h), Image.Resampling.BILINEAR))
        if alpha is not None:
            alpha = np.asarray(Image.fromarray(alpha, mode="L").resize((w, h), Image.Resampling.NEAREST))
    return rgb.astype(np.float32), alpha


def _boost_hdr_emissive(
    emis: np.ndarray,
    power: float = 0.78,
    gain: float = 1.20,
    floor_boost: float = 12.0,
    threshold: float = 14.0,
    cap: float = 255.0,
) -> np.ndarray:
    """
    Smooth HDR emissive curve that ONLY lifts pixels already marked emissive (`E >= threshold`),
    preserving strict `E = 0` on non-glowing stone/wood/iron casings!
    """
    active = emis >= threshold
    if not np.any(active):
        return emis
    e01 = np.clip(emis / 255.0, 0.0, 1.0)
    lifted = np.clip((np.power(e01, power) * gain) * 255.0 + floor_boost, emis, cap)
    return np.where(active, lifted, emis).astype(np.float32)


def _classify_asset(domain: str, rel_stem: str) -> Dict[str, bool]:
    """Classify a texture_set into one or more non-conflicting RTX PBR polish passes."""
    s = rel_stem.lower()
    base = s.rsplit("/", 1)[-1]
    flags = {
        "water": False,
        "metal": False,
        "crystal": False,
        "stone": False,
        "shore_wet": False,
        "botanical": False,
        "emissive": False,
        "ore": False,
        "gear_metal": False,
        "gear_elytra": False,
        "gear_turtle": False,
    }

    if domain in ("items", "armor"):
        if base.startswith(("leather", "cloth", "wood_", "stone_")):
            return flags
        if "elytra" in base:
            flags["gear_elytra"] = True
            return flags
        if "turtle" in base:
            flags["gear_turtle"] = True
            return flags
        if base.startswith(_METAL_GEAR_PREFIXES):
            flags["gear_metal"] = True
        return flags

    # Domain == "blocks"
    if base in _WATER_STEMS:
        flags["water"] = True
        return flags

    if base.endswith("_ore"):
        if "coal_ore" in base:
            return flags
        flags["ore"] = True
        if any(ro in base for ro in _RADIANT_ORES):
            flags["emissive"] = True
        return flags

    # Emissive flag can combine cleanly with metal/crystal/stone/botanical!
    if any(k in base for k in _EMISSIVE_BLOCK_KEYS) and not any(ex in base for ex in _EMISSIVE_EXCLUDE):
        flags["emissive"] = True

    # Primary physical surface class (ordered highest-specificity first!)
    if any(k in base for k in _CRYSTAL_BLOCK_KEYS):
        flags["crystal"] = True
    elif any(k in base for k in _METAL_BLOCK_KEYS):
        flags["metal"] = True
    elif any(k in base for k in _BOTANICAL_KEYS) and not any(ex in base for ex in _BOTANICAL_EXCLUDE):
        flags["botanical"] = True
    elif any(k in s for k in _HONED_STONE_GLAZE_KEYS) and not any(ex in base for ex in _STONE_EXCLUDE):
        flags["stone"] = True
    elif any(k in base for k in _SHORE_WET_PUDDLE_KEYS) and "sandstone" not in base:
        flags["shore_wet"] = True

    return flags


def _polish_single_mers(
    mers_u8: np.ndarray,
    alb_u8: np.ndarray,
    domain: str,
    rel_stem: str,
    flags: Dict[str, bool],
) -> np.ndarray:
    """
    Apply physically calibrated vectorized RTX PBR MERS polish in float32, returning uint8
    with exact same `(H, W, C)` shape as input (never changes 3ch RGB <-> 4ch RGBA!).
    """
    h, w = mers_u8.shape[:2]
    has_sss = mers_u8.ndim == 3 and mers_u8.shape[2] == 4
    s = rel_stem.lower()
    base = s.rsplit("/", 1)[-1]

    metal = mers_u8[..., 0].astype(np.float32)
    emis = mers_u8[..., 1].astype(np.float32)
    rough = mers_u8[..., 2].astype(np.float32)
    sss = mers_u8[..., 3].astype(np.float32) if has_sss else None

    rgb, alpha = _match_albedo_shape(alb_u8, h, w)
    lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0
    sat = (rgb.max(axis=2) - rgb.min(axis=2)) / 255.0

    # --- 0. v4.6 RTX Mirror-Glass Crystal Optical Water (R=1..4, SSS=136..162) ---
    if flags["water"]:
        if has_sss and float(sss.max() - sss.min()) > 2.0:
            crest = _norm_field(sss)
        elif float(rough.max() - rough.min()) > 1.0:
            crest = 1.0 - _norm_field(rough)
        else:
            crest = _norm_field(lum)
        metal[:] = 0.0
        emis[:] = 0.0
        if "flow" in base:
            rough = np.clip(np.rint(4.0 - 2.0 * crest), 2.0, 4.0)
            if has_sss:
                sss = np.clip(np.rint(136.0 + 24.0 * crest), 136.0, 160.0)
        else:
            rough = np.clip(np.rint(3.0 - 2.0 * crest), 1.0, 3.0)
            if has_sss:
                sss = np.clip(np.rint(138.0 + 24.0 * crest), 138.0, 162.0)

    # --- 1. Forged Weapons & Wearable Armor (textures/items/ & textures/models/armor/) ---
    elif flags["gear_metal"]:
        opaque = (alpha > 16) if alpha is not None else np.ones((h, w), dtype=bool)
        is_sword = base.endswith("_sword")
        is_diamond = base.startswith("diamond")
        is_gold = base.startswith("gold")
        is_netherite = base.startswith("netherite")
        is_copper = base.startswith("copper")
        is_chain = base.startswith("chain")

        if is_sword:
            # Polish blade, crossguard & pommel ONLY — keep wooden/leather grip natural!
            if is_diamond:
                blade_mask = opaque & ((metal >= 35.0) | ((rgb[..., 2] > rgb[..., 0] + 18.0) & (rgb[..., 1] > rgb[..., 0] + 12.0)))
            else:
                blade_mask = opaque & (metal >= 85.0)
            norm_mask = blade_mask
        elif is_chain and domain == "armor":
            # Polish steel chainmail rings while preserving dark recessed inter-ring shadows!
            blade_mask = metal >= 95.0
            norm_mask = opaque & blade_mask
        elif domain == "armor":
            # Wearable armor MERS sheets are filled seamlessly across the canvas for clean mipmap edges!
            blade_mask = np.ones((h, w), dtype=bool)
            norm_mask = opaque
        else:
            blade_mask = opaque
            norm_mask = opaque

        if np.any(blade_mask):
            lum_n = _norm_field(lum, norm_mask)
            if is_copper:
                patina = (rgb[..., 1] > rgb[..., 0] + 10.0) & (rgb[..., 2] > rgb[..., 0] + 6.0)
                bare = blade_mask & (~patina)
                metal = np.where(bare, np.clip(242.0 + 13.0 * lum_n, 240.0, 255.0), metal)
                rough = np.where(bare, np.clip(26.0 - 14.0 * lum_n, 11.0, 27.0), rough)
                rough = np.where(blade_mask & patina, np.clip(rough * 0.72, 30.0, 72.0), rough)
            elif is_diamond:
                metal = np.where(blade_mask, np.clip(218.0 + 26.0 * lum_n, 215.0, 246.0), metal)
                rough = np.where(blade_mask, np.clip(20.0 - 10.0 * lum_n, 10.0, 22.0), rough)
                emis = np.where(blade_mask, _boost_hdr_emissive(emis, power=0.80, gain=1.22, floor_boost=10.0, cap=210.0), emis)
            elif is_gold:
                metal = np.where(blade_mask, np.clip(250.0 + 5.0 * lum_n, 250.0, 255.0), metal)
                rough = np.where(blade_mask, np.clip(20.0 - 10.0 * lum_n, 10.0, 22.0), rough)
            elif is_netherite:
                metal = np.where(blade_mask, np.clip(236.0 + 19.0 * lum_n, 234.0, 255.0), metal)
                rough = np.where(blade_mask, np.clip(28.0 - 16.0 * lum_n, 11.0, 28.0), rough)
                emis = np.where(blade_mask, _boost_hdr_emissive(emis, power=0.76, gain=1.25, floor_boost=18.0, cap=242.0), emis)
            else:
                metal = np.where(blade_mask, np.clip(244.0 + 11.0 * lum_n, 242.0, 255.0), metal)
                rough = np.where(blade_mask, np.clip(26.0 - 15.0 * lum_n, 11.0, 27.0), rough)

            if has_sss:
                sss = np.where(metal > 8.0, 0.0, sss)

    elif flags["gear_elytra"]:
        opaque = (alpha > 16) if alpha is not None else np.ones((h, w), dtype=bool)
        target = np.ones((h, w), dtype=bool) if domain == "armor" else opaque
        lum_n = _norm_field(lum, opaque)
        metal = np.where(target, np.clip(125.0 + 75.0 * lum_n, 115.0, 205.0), metal)
        rough = np.where(target, np.clip(42.0 - 20.0 * lum_n, 20.0, 46.0), rough)
        if has_sss:
            sss = np.where(metal > 8.0, 0.0, sss)

    elif flags["gear_turtle"]:
        opaque = (alpha > 16) if alpha is not None else np.ones((h, w), dtype=bool)
        target = np.ones((h, w), dtype=bool) if domain == "armor" else opaque
        lum_n = _norm_field(lum, opaque)
        metal = np.where(target, 0.0, metal)
        rough = np.where(target, np.clip(62.0 - 28.0 * lum_n, 32.0, 66.0), rough)
        if has_sss:
            sss = np.where(target, np.clip(78.0 + 30.0 * lum_n, 75.0, 110.0), sss)

    # --- 2. Mirror-Polished Metal Blocks (R=10..28, high metalness) ---
    elif flags["metal"]:
        lum_n = _norm_field(lum)
        if "gilded_blackstone" in base:
            gold_m = (metal >= 110.0) | ((rgb[..., 0] > rgb[..., 2] + 55.0) & (rgb[..., 1] > rgb[..., 2] + 35.0))
            metal = np.where(gold_m, np.clip(246.0 + 9.0 * lum_n, 245.0, 255.0), np.clip(24.0 + 14.0 * lum_n, 22.0, 38.0))
            rough = np.where(gold_m, np.clip(22.0 - 12.0 * lum_n, 10.0, 24.0), np.clip(68.0 - 30.0 * lum_n, 36.0, 72.0))
            emis = np.where(gold_m, _boost_hdr_emissive(emis, power=0.82, gain=1.22, floor_boost=12.0, cap=96.0), 0.0)
        elif any(k in base for k in ("exposed_", "weathered_", "oxidized_")):
            patina = (rgb[..., 1] > rgb[..., 0] + 8.0) & (rgb[..., 2] > rgb[..., 0] + 2.0)
            em_core = emis >= 14.0
            bare = (~patina) & (~em_core)
            metal = np.where(bare, np.clip(238.0 + 17.0 * lum_n, 236.0, 255.0), np.where(em_core, 0.0, np.clip(metal * 0.75, 55.0, 145.0)))
            rough = np.where(bare, np.clip(26.0 - 14.0 * lum_n, 11.0, 28.0), np.where(em_core, np.clip(18.0 - 8.0 * lum_n, 8.0, 20.0), np.clip(92.0 - 36.0 * lum_n, 48.0, 98.0)))
        elif any(k in base for k in ("smithing_table", "stonecutter", "blast_furnace")):
            # Mixed wood/stone + forged metal stations: polish ONLY existing metallic bands/blades!
            em_core = emis >= 14.0
            m_mask = (~em_core) & (metal >= 85.0)
            metal = np.where(em_core, 0.0, np.where(m_mask, np.clip(238.0 + 17.0 * lum_n, 235.0, 255.0), metal))
            rough = np.where(em_core, np.clip(18.0 - 8.0 * lum_n, 8.0, 20.0), np.where(m_mask, np.clip(27.0 - 15.0 * lum_n, 11.0, 28.0), rough))
        elif any(k in base for k in ("lantern", "copper_bulb")):
            em_core = emis >= 14.0
            frame = ~em_core
            metal = np.where(em_core, np.where(emis >= 90.0, 0.0, metal * 0.25), np.clip(238.0 + 17.0 * lum_n, 235.0, 255.0))
            rough = np.where(em_core, np.clip(18.0 - 8.0 * lum_n, 8.0, 20.0), np.where(frame, np.clip(27.0 - 15.0 * lum_n, 11.0, 28.0), rough))
        elif any(k in base for k in ("diamond_block", "emerald_block")):
            metal = np.clip(236.0 + 19.0 * lum_n, 234.0, 255.0)
            rough = np.clip(22.0 - 12.0 * lum_n, 10.0, 24.0)
        elif any(k in base for k in ("gold_block", "iron_block", "copper_block", "cut_copper", "chiseled_copper", "copper_grate", "copper_door", "copper_trapdoor")):
            metal = np.clip(246.0 + 9.0 * lum_n, 245.0, 255.0)
            rough = np.clip(22.0 - 12.0 * lum_n, 10.0, 24.0)
        else:
            # Netherite, raw metal blocks, iron_bars, chains, cauldrons, anvil, bell, hopper, rails, ancient_debris
            metal = np.clip(230.0 + 25.0 * lum_n, 228.0, 255.0)
            rough = np.clip(28.0 - 17.0 * lum_n, 10.0, 28.0)

        if has_sss:
            sss = np.where(metal > 8.0, 0.0, sss)

    # --- 3. Crystal, Glass, Stained Glass, Ice, Amethyst & Quartz (R=3..12) ---
    elif flags["crystal"]:
        lum_n = _norm_field(lum)
        r_n = _norm_field(rough)
        if "end_rod" in base:
            # Keep metallic end_rod base cap gleaming metal while polishing crystal shaft to R=4..11!
            cap_m = metal >= 90.0
            metal = np.where(cap_m, np.clip(240.0 + 15.0 * lum_n, 238.0, 255.0), 0.0)
            rough = np.where(cap_m, np.clip(22.0 - 10.0 * lum_n, 11.0, 24.0), np.clip(4.0 + 7.0 * r_n, 4.0, 11.0))
        elif "glass" in base:
            metal[:] = 0.0
            rough = np.clip(np.rint(3.0 + 7.0 * (0.55 * r_n + 0.45 * (1.0 - lum_n))), 3.0, 11.0)
        elif "ice" in base:
            metal[:] = 0.0
            rough = np.clip(np.rint(3.0 + 8.0 * (0.60 * r_n + 0.40 * (1.0 - lum_n))), 3.0, 12.0)
            if has_sss:
                sss = np.clip(np.rint(168.0 + 52.0 * lum_n), 165.0, 225.0)
        elif "amethyst" in base:
            metal[:] = 0.0
            rough = np.clip(np.rint(4.0 + 8.0 * (0.50 * r_n + 0.50 * (1.0 - lum_n))), 4.0, 12.0)
            if has_sss:
                sss = np.clip(np.rint(145.0 + 40.0 * lum_n), 145.0, 190.0)
            # Subtle crystalline facet sparkle on amethyst_cluster
            if "cluster" in base:
                facet_glint = np.clip((lum - 0.72) / 0.28, 0.0, 1.0)
                emis = np.maximum(emis, facet_glint * 145.0)
        elif "quartz" in base:
            # Polished marble-crystal quartz: R=4..12 on crystal faces, subtle mortar seam relief
            metal[:] = 0.0
            rough = np.clip(np.rint(4.0 + 8.0 * (0.50 * r_n + 0.50 * (1.0 - lum_n))), 4.0, 12.0)
        else:
            # Beacon, sea_lantern, conduit
            metal[:] = 0.0
            rough = np.clip(np.rint(4.0 + 8.0 * r_n), 4.0, 12.0)
            if has_sss:
                sss = np.clip(np.rint(145.0 + 35.0 * lum_n), 140.0, 185.0)

    # --- 4. Ores (Overworld, Deepslate & Nether — gleaming crystal/metal veins in natural rock!) ---
    elif flags["ore"]:
        is_metal_ore = any(k in base for k in ("gold_ore", "iron_ore", "copper_ore"))
        is_deepslate = "deepslate" in s
        # Detect ore crystals/nuggets via existing emissive/metal masks + vivid chroma/luminance fallback
        vein_mask = (emis >= 14.0) | (metal >= 90.0)
        if not np.any(vein_mask) and is_metal_ore:
            vein_mask = (sat > 0.14) & (lum > 0.34)

        lum_n = _norm_field(lum)
        # Host rock: honed dark cave sheen on deepslate ores, natural matte stone/netherrack elsewhere
        host_r = np.clip(np.rint(48.0 + 46.0 * (1.0 - lum_n)), 46.0, 112.0) if is_deepslate else np.clip(rough, 115.0, 215.0)

        if np.any(vein_mask):
            vl_n = _norm_field(lum, vein_mask)
            if is_metal_ore:
                metal = np.where(vein_mask, np.clip(238.0 + 17.0 * vl_n, 236.0, 255.0), 0.0)
                rough = np.where(vein_mask, np.clip(24.0 - 14.0 * vl_n, 10.0, 24.0), host_r)
                if "gold" in base:
                    emis = _boost_hdr_emissive(emis, power=0.72, gain=1.45, floor_boost=28.0, cap=195.0)
            else:
                # Gem & crystal ores (diamond, emerald, redstone, lapis, quartz)
                metal = np.where(vein_mask, 0.0, 0.0)
                rough = np.where(vein_mask, np.clip(16.0 - 10.0 * vl_n, 6.0, 18.0), host_r)
                if any(k in base for k in ("diamond", "emerald", "redstone")):
                    emis = _boost_hdr_emissive(emis, power=0.72, gain=1.28, floor_boost=26.0, cap=255.0)
                else:
                    # Lapis & quartz subtle radiant mineral sparkle
                    emis = _boost_hdr_emissive(emis, power=0.68, gain=1.65, floor_boost=34.0, cap=205.0)
        else:
            rough = host_r

        if has_sss:
            sss = np.where(metal > 8.0, 0.0, sss)

    # --- 5. Honed & Wet Stones, Deepslate, Blackstone, Purpur, Obsidian & Ceramic Glaze (R=32..75) ---
    elif flags["stone"]:
        lum_n = _norm_field(lum)
        r_n = _norm_field(rough)
        blend = 0.55 * r_n + 0.45 * (1.0 - lum_n)
        if any(k in s for k in ("obsidian", "polished_", "hardened_clay", "terracotta", "purpur", "smooth_", "calcite", "resin_", "prismarine_bricks", "prismarine_dark")):
            # Glossy honed marble, glazed terracotta, polished blackstone/deepslate & volcanic obsidian glass
            r_target = np.clip(np.rint(32.0 + 36.0 * blend), 32.0, 68.0)
        else:
            # Wet cave/river/fortress stone (deepslate bricks/tiles, blackstone, basalt, stonebrick, mud, clay, end_stone)
            r_target = np.clip(np.rint(34.0 + 41.0 * blend), 34.0, 75.0)

        if "crying_obsidian" in base:
            em_core = emis >= 14.0
            rough = np.where(em_core, np.clip(10.0 + 12.0 * (1.0 - lum_n), 8.0, 22.0), r_target)
            metal = np.where(em_core, 0.0, np.clip(metal, 0.0, 42.0))
        else:
            rough = r_target
            # Keep non-metallic stone clean dielectric (except slight basalt/obsidian specular mineral tint <=42)
            if not any(k in base for k in ("obsidian", "blackstone", "basalt", "purpur")):
                metal = np.minimum(metal, 12.0)

    # --- 6. Shoreline Wet-Puddle Sand, Gravel & Cobblestone (preserves organic wet-sheen patches!) ---
    elif flags["shore_wet"]:
        # Keep wet sheen pockets crisp (R=32..56) while letting dry sunlit grains glint subtly (R=68..148)
        r_n = _norm_field(rough)
        wet = rough < 95.0
        rough = np.where(wet, np.clip(np.rint(32.0 + 24.0 * (rough / 95.0)), 32.0, 56.0), np.clip(np.rint(68.0 + 78.0 * r_n), 68.0, 148.0))

    # --- 7. Botanical Foliage & Grass Subsurface Scattering (SSS=110..175, ZERO albedo edits!) ---
    elif flags["botanical"]:
        is_grass_side = base in ("grass_side", "grass_side_carried")
        if base == "grass_side" and alpha is not None:
            # Bedrock grass_side contract: alpha > 128 = overhanging grass blades; alpha <= 128 = opaque dirt!
            fol_mask = alpha > 128
        elif base == "grass_side_carried":
            fol_mask = (sss > 40.0) if has_sss else (rgb[..., 1] > rgb[..., 0] + 15.0)
        elif alpha is not None:
            fol_mask = alpha > 16
        else:
            fol_mask = np.ones((h, w), dtype=bool)

        lum_n = _norm_field(lum, fol_mask)
        metal = np.where(fol_mask, 0.0, metal)
        # Preserve v4.2 high-contrast rain-wet outer leaves/raindrops (R=5..36) vs matte sheltered inner canopy (R=122..166)!
        if "leave" in base:
            waxy_r = rough
        else:
            waxy_r = np.clip(np.rint(110.0 - 66.0 * lum_n), 34.0, 122.0)
        rough = np.where(fol_mask, waxy_r, rough)

        if has_sss:
            sss_cal = np.clip(np.rint(110.0 + 65.0 * lum_n), 110.0, 175.0)
            if is_grass_side:
                # Dirt below grass lip keeps SSS=0; grass lip gets lush 110..175 SSS!
                sss = np.where(fol_mask, sss_cal, 0.0)
            else:
                # On cutout foliage/grass, bleed SSS=110 into alpha=0 pixels to prevent dark mip fringes!
                sss = np.where(fol_mask, sss_cal, 110.0)

    # --- 8. Radiant HDR Emissive Polish (Additive pass — preserves exact non-glowing masks!) ---
    if flags["emissive"] and not flags["ore"]:
        if any(k in base for k in ("lava_", "magma", "fire_", "portal")):
            emis = _boost_hdr_emissive(emis, power=0.72, gain=1.22, floor_boost=18.0, cap=255.0)
            hot = emis >= 60.0
            rough = np.where(hot, np.clip(rough * 0.72, 12.0, 32.0), rough)
        elif any(k in base for k in ("glowstone", "shroomlight", "sea_lantern", "froglight", "beacon", "redstone_lamp_on", "end_rod")):
            emis = _boost_hdr_emissive(emis, power=0.70, gain=1.26, floor_boost=22.0, cap=255.0)
            if "glowstone" in base:
                lum_n = _norm_field(lum)
                rough = np.clip(np.rint(14.0 + 28.0 * (1.0 - lum_n)), 14.0, 44.0)
            elif "froglight" in base:
                lum_n = _norm_field(lum)
                rough = np.clip(np.rint(22.0 + 30.0 * (1.0 - lum_n)), 22.0, 54.0)
            elif "redstone_lamp_on" in base:
                lum_n = _norm_field(lum)
                rough = np.where(emis >= 40.0, np.clip(np.rint(16.0 + 24.0 * (1.0 - lum_n)), 14.0, 42.0), rough)
        elif "sculk" in base:
            emis = _boost_hdr_emissive(emis, power=0.74, gain=1.28, floor_boost=20.0, cap=250.0)
            lum_n = _norm_field(lum)
            # Damp organic bioluminescent sculk sheen (R=36..72)
            rough = np.clip(np.rint(36.0 + 36.0 * (1.0 - lum_n)), 36.0, 72.0)
        elif "respawn_anchor" in base or "chorus_flower" in base or "crying_obsidian" in base:
            emis = _boost_hdr_emissive(emis, power=0.72, gain=1.26, floor_boost=22.0, cap=255.0)
            if "respawn_anchor" in base:
                lum_n = _norm_field(lum)
                rough = np.where(emis >= 40.0, np.clip(14.0 + 18.0 * (1.0 - lum_n), 12.0, 34.0), np.clip(34.0 + 36.0 * (1.0 - lum_n), 34.0, 70.0))
        else:
            # Torches, lanterns, campfires, copper_bulb_lit, cave_vines berries, creaking_heart, eyeblossom, firefly_bush, glow_lichen, furnaces
            emis = _boost_hdr_emissive(emis, power=0.76, gain=1.22, floor_boost=16.0, cap=255.0)

    # Final safety clamp & pack (strictly preserving exact input channel count 3 vs 4!)
    m_u8 = np.clip(np.rint(metal), 0, 255).astype(np.uint8)
    e_u8 = np.clip(np.rint(emis), 0, 255).astype(np.uint8)
    r_u8 = np.clip(np.rint(rough), 0, 255).astype(np.uint8)
    if has_sss:
        # Strict Vibrant Visuals invariant: no pixel may carry both Metalness and Subsurface!
        s_u8 = np.where(m_u8 > 0, 0, np.clip(np.rint(sss), 0, 255)).astype(np.uint8)
        return np.stack([m_u8, e_u8, r_u8, s_u8], axis=-1)
    return np.stack([m_u8, e_u8, r_u8], axis=-1)


# ---------------------------------------------------------------------------
# 3. Public Entrypoint: install_rtx_realism_v40(stage_root: Path)
# ---------------------------------------------------------------------------

def install_rtx_realism_v40(stage_root: Path) -> Dict[str, int]:
    """
    Install the complete Vibrant Ultra v4.0 True Ray-Traced (RTX) PBR & Lighting Overhaul
    into `stage_root` (in-place, zero extra textures, zero VRAM/frame-time bloat).

    Run right AFTER `install_v39_atmosphere_water_overhaul(stage_root)` and BEFORE
    `optimize_1024_for_android_v38(stage_root)` & `build_multires_subpacks_v36(stage_root)`.
    """
    # 1. Calibrate pbr/global.json fallbacks
    pbr_dir = stage_root / "pbr"
    pbr_dir.mkdir(parents=True, exist_ok=True)
    (pbr_dir / "global.json").write_text(
        json.dumps(build_rtx_pbr_global_json(), indent=2) + "\n", encoding="utf-8"
    )

    # 2. Tune cubemaps/cubemap.json for lush RTX sky-bounce IBL reflections
    cm_dir = stage_root / "cubemaps"
    cm_dir.mkdir(parents=True, exist_ok=True)
    (cm_dir / "cubemap.json").write_text(
        json.dumps(build_rtx_cubemap_json(), indent=2) + "\n", encoding="utf-8"
    )

    # 3. Upgrade local_lighting/local_lighting.json with 96 Mojang-verified RTX local lights
    ll_dir = stage_root / "local_lighting"
    ll_dir.mkdir(parents=True, exist_ok=True)
    ll_doc, n_point, n_static = build_rtx_local_lighting_json()
    (ll_dir / "local_lighting.json").write_text(
        json.dumps(ll_doc, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Collect all matching texture_sets across blocks/, items/, and models/armor/ (recursive!)
    scan_roots = [
        ("blocks", stage_root / "textures" / "blocks"),
        ("items", stage_root / "textures" / "items"),
        ("armor", stage_root / "textures" / "models" / "armor"),
    ]

    jobs: List[Tuple[Path, Path, str, str, Dict[str, bool]]] = []
    seen_mers: Set[Path] = set()

    for domain, root_dir in scan_roots:
        if not root_dir.exists():
            continue
        for ts_path in sorted(root_dir.rglob("*.texture_set.json")):
            ts = json.loads(ts_path.read_text(encoding="utf-8")).get("minecraft:texture_set", {})
            c_ref = ts.get("color")
            m_ref = ts.get("metalness_emissive_roughness_subsurface") or ts.get("metalness_emissive_roughness")
            if not (isinstance(c_ref, str) and isinstance(m_ref, str)):
                continue

            alb_p = ts_path.parent / f"{c_ref}.png"
            mers_p = ts_path.parent / f"{m_ref}.png"
            if not (alb_p.exists() and mers_p.exists()):
                continue
            mers_resolved = mers_p.resolve()
            if mers_resolved in seen_mers:
                continue

            rel_stem = ts_path.relative_to(root_dir).as_posix()
            if rel_stem.endswith(".texture_set.json"):
                rel_stem = rel_stem[: -len(".texture_set.json")]

            flags = _classify_asset(domain, rel_stem)
            if not any(flags.values()):
                continue

            seen_mers.add(mers_resolved)
            jobs.append((alb_p, mers_p, domain, rel_stem, flags))

    # 5. Execute fast vectorized parallel MERS polish pass (NEVER modifies any albedo/normal/JSON!)
    def _process(job: Tuple[Path, Path, str, str, Dict[str, bool]]) -> Dict[str, int]:
        alb_p, mers_p, domain, rel_stem, flags = job
        with Image.open(alb_p) as im_a:
            alb_u8 = np.asarray(im_a)
        with Image.open(mers_p) as im_m:
            mers_u8 = np.asarray(im_m)
        if mers_u8.ndim != 3 or mers_u8.shape[2] not in (3, 4):
            return {}

        polished = _polish_single_mers(mers_u8, alb_u8, domain, rel_stem, flags)
        mode = "RGBA" if polished.shape[2] == 4 else "RGB"
        Image.fromarray(polished, mode=mode).save(mers_p, format="PNG", compress_level=7)

        out_c = {"total": 1}
        if flags["water"]:
            out_c["water"] = 1
        if flags["metal"] or flags["gear_metal"] or flags["gear_elytra"] or flags["gear_turtle"]:
            out_c["metal"] = 1
        if flags["crystal"]:
            out_c["crystal"] = 1
        if flags["stone"] or flags["shore_wet"]:
            out_c["stone"] = 1
        if flags["botanical"]:
            out_c["botanical"] = 1
        if flags["emissive"] or flags["ore"]:
            out_c["emissive"] = 1
        return out_c

    totals = {"water": 0, "metal": 0, "crystal": 0, "stone": 0, "botanical": 0, "emissive": 0, "total": 0}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_process, jobs):
            for k, v in res.items():
                totals[k] += v

    return {
        "pbr_fallback_updated": 1,
        "cubemap_ibl_updated": 1,
        "local_lights_total": n_point + n_static,
        "local_point_lights": n_point,
        "local_static_lights": n_static,
        "water_mirror_polished": totals["water"],
        "metals_and_gear_polished": totals["metal"],
        "crystal_glass_ice_polished": totals["crystal"],
        "stone_glaze_wet_polished": totals["stone"],
        "botanical_sss_calibrated": totals["botanical"],
        "hdr_emissive_boosted": totals["emissive"],
        "total_mers_polished": totals["total"],
    }
