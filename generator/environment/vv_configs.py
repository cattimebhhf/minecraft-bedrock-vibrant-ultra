"""
vv_configs.py - Generates manifest.json, all Vibrant Visuals 1.21.120+ rendering
JSONs (atmospherics, lighting, local_lighting, color_grading, water, fogs,
pbr/global.json, shadows/global.json), all 90 biomes/*.client_biome.json files,
per-subpack overrides (ultra/vibrant/performance), and textures/textures_list.json.

Strictly follows ref/SPEC.md & ref/vanilla_inventory.json (v1.21.120+ native,
zero experimental toggles, zero fake shader files, 100% identifier resolution).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

PACK_ROOT = Path("/home/antigravity/vibrant_ultra_pack/pack")
INVENTORY_PATH = Path("/home/antigravity/vibrant_ultra_pack/ref/vanilla_inventory.json")

# Deterministic valid RFC-4122 Version 4 UUIDs for Vibrant Ultra Resource Pack
HEADER_UUID = "7f4c9a2e-3b81-4d6f-9e12-8c5a1b3d4e90"
MODULE_UUID = "2a91e6b4-8c53-4a72-b109-4f6d2e8c7a31"

# Uniform non-blendable constants required across all biome configs (SPEC Section 4)
ORBITAL_OFFSET_DEGREES = 12.0
TONE_MAPPING_OPERATOR = "generic"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# ---------- 1. Manifest, Global PBR, Shadows & Local Lighting ----------

def build_manifest() -> Dict[str, Any]:
    return {
        "format_version": 2,
        "header": {
            "name": "Vibrant Ultra — PBR & Vibrant Visuals",
            "description": (
                "1028x Master Illustrated-HD PBR & Vibrant Visuals pack with 3 "
                "Android-ready quality subpacks (Ultra 1028x, Vibrant 256x, Performance 128x)."
            ),
            "uuid": HEADER_UUID,
            "version": [1, 0, 0],
            "min_engine_version": [1, 21, 120],
        },
        "modules": [
            {
                "description": "Vibrant Ultra PBR Resource & Vibrant Visuals Module",
                "type": "resources",
                "uuid": MODULE_UUID,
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
                "name": "Vibrant (256x Recommended Mobile PBR)",
                "memory_tier": 12,
            },
            {
                "folder_name": "ultra",
                "name": "Ultra (1028x Master PBR + Max Visuals)",
                "memory_tier": 24,
            },
        ],
    }


def build_pbr_global() -> Dict[str, Any]:
    return {
        "format_version": "1.21.40",
        "minecraft:pbr_fallback_settings": {
            "blocks": {"global_metalness_emissive_roughness_subsurface": [0, 0, 215, 0]},
            "actors": {"global_metalness_emissive_roughness_subsurface": [0, 0, 200, 12]},
            "particles": {"global_metalness_emissive_roughness_subsurface": [0, 0, 235, 0]},
            "items": {"global_metalness_emissive_roughness_subsurface": [0, 0, 185, 0]},
        },
    }


def build_shadows_global() -> Dict[str, Any]:
    return {
        "format_version": "1.21.80",
        "minecraft:shadow_settings": {
            "shadow_style": "soft_shadows",
        },
    }


def build_local_lighting() -> Dict[str, Any]:
    """Curated Complementary/BSL-inspired warm, soul, copper, and mystical local lights."""
    return {
        "format_version": "1.21.120",
        "minecraft:local_light_settings": {
            # Warm torchlight & lanterns (point lights for dynamic shadows/specular)
            "minecraft:torch": {"light_color": "#FFB85C", "light_type": "point_light"},
            "minecraft:lantern": {"light_color": "#FFA640", "light_type": "point_light"},
            "minecraft:candle": {"light_color": "#FFC266", "light_type": "point_light"},
            # Soul blue-cyan eerie lights
            "minecraft:soul_torch": {"light_color": "#38E8FF", "light_type": "point_light"},
            "minecraft:soul_lantern": {"light_color": "#38E8FF", "light_type": "point_light"},
            # Copper emerald-mint lights (1.21.110+)
            "minecraft:copper_torch": {"light_color": "#8CF5A2", "light_type": "point_light"},
            "minecraft:copper_lantern": {"light_color": "#8CF5A2", "light_type": "point_light"},
            "minecraft:exposed_copper_lantern": {"light_color": "#8CF5A2", "light_type": "point_light"},
            "minecraft:weathered_copper_lantern": {"light_color": "#74E8B2", "light_type": "point_light"},
            "minecraft:oxidized_copper_lantern": {"light_color": "#5CE0C4", "light_type": "point_light"},
            # Redstone, End Rod, Sea Pickle
            "minecraft:redstone_torch": {"light_color": "#FF3636", "light_type": "point_light"},
            "minecraft:end_rod": {"light_color": "#F6E8FF", "light_type": "point_light"},
            "minecraft:sea_pickle": {"light_color": "#9CFFD8", "light_type": "point_light"},
            # Full-block & environmental static emitters
            "minecraft:glowstone": {"light_color": "#FFD17A", "light_type": "static_light"},
            "minecraft:shroomlight": {"light_color": "#FF9947", "light_type": "static_light"},
            "minecraft:sea_lantern": {"light_color": "#94F2FF", "light_type": "static_light"},
            "minecraft:lava": {"light_color": "#FF6418", "light_type": "static_light"},
            "minecraft:flowing_lava": {"light_color": "#FF6418", "light_type": "static_light"},
            "minecraft:magma": {"light_color": "#FF5512", "light_type": "static_light"},
            "minecraft:fire": {"light_color": "#FF8C32", "light_type": "static_light"},
            "minecraft:soul_fire": {"light_color": "#38E8FF", "light_type": "static_light"},
            "minecraft:campfire": {"light_color": "#FF9638", "light_type": "static_light"},
            "minecraft:soul_campfire": {"light_color": "#38E8FF", "light_type": "static_light"},
            "minecraft:lit_redstone_lamp": {"light_color": "#FFC266", "light_type": "static_light"},
            "minecraft:lit_pumpkin": {"light_color": "#FF9E38", "light_type": "static_light"},
            "minecraft:lit_furnace": {"light_color": "#FF8E34", "light_type": "static_light"},
            "minecraft:lit_blast_furnace": {"light_color": "#FF9E44", "light_type": "static_light"},
            "minecraft:lit_smoker": {"light_color": "#FF8E34", "light_type": "static_light"},
            "minecraft:ochre_froglight": {"light_color": "#FFE08C", "light_type": "static_light"},
            "minecraft:verdant_froglight": {"light_color": "#8CFFA8", "light_type": "static_light"},
            "minecraft:pearlescent_froglight": {"light_color": "#F0A8FF", "light_type": "static_light"},
            "minecraft:crying_obsidian": {"light_color": "#A44CFF", "light_type": "static_light"},
            "minecraft:portal": {"light_color": "#B84DFF", "light_type": "static_light"},
            "minecraft:respawn_anchor": {"light_color": "#C26BFF", "light_type": "static_light"},
            "minecraft:beacon": {"light_color": "#94F2FF", "light_type": "static_light"},
            "minecraft:conduit": {"light_color": "#8CF2FF", "light_type": "static_light"},
            "minecraft:amethyst_cluster": {"light_color": "#D48CFF", "light_type": "static_light"},
            "minecraft:sculk_catalyst": {"light_color": "#28D6E6", "light_type": "static_light"},
            "minecraft:copper_bulb": {"light_color": "#FFB85C", "light_type": "static_light"},
            "minecraft:exposed_copper_bulb": {"light_color": "#FFB254", "light_type": "static_light"},
            "minecraft:weathered_copper_bulb": {"light_color": "#FFA648", "light_type": "static_light"},
            "minecraft:oxidized_copper_bulb": {"light_color": "#FF983E", "light_type": "static_light"},
        },
    }


# ---------- 2. Atmospherics Builders (1.21.40) ----------

def _overworld_atmo(
    ident: str,
    zenith_day: List[int],
    zenith_dusk: List[int],
    zenith_night: List[int],
    horizon_day: List[int],
    horizon_sunset: List[int],
    horizon_dusk: List[int],
    horizon_night: List[int],
    horizon_sunrise: List[int],
    rayleigh_day: float = 11.5,
    rayleigh_sunset: float = 5.5,
    rayleigh_night: float = 4.0,
    sun_mie_day: float = 0.16,
    sun_mie_sunset: float = 1.45,
    moon_mie: float = 0.48,
    glare_sunset: float = 0.14,
) -> Dict[str, Any]:
    return {
        "format_version": "1.21.40",
        "minecraft:atmosphere_settings": {
            "description": {"identifier": ident},
            "horizon_blend_stops": {
                "min": {"0.0": 0.0, "1.0": 0.0},
                "start": {
                    "0.0": 0.72, "0.22": 0.50, "0.25": 0.42, "0.33": 0.26,
                    "0.5": 0.28, "0.75": 0.38, "0.84": 0.66, "1.0": 0.72,
                },
                "mie_start": {"0.0": 0.50, "0.20": 0.95, "0.80": 0.95, "1.0": 0.50},
                "max": {"0.0": 0.25, "1.0": 0.25},
            },
            "rayleigh_strength": {
                "0.0": rayleigh_day,
                "0.25": rayleigh_sunset,
                "0.5": rayleigh_night,
                "0.75": rayleigh_sunset,
                "1.0": rayleigh_day,
            },
            "sun_mie_strength": {
                "0.0": sun_mie_day,
                "0.21": sun_mie_sunset * 0.80,
                "0.25": sun_mie_sunset,
                "0.34": 0.0,
                "0.66": 0.0,
                "0.75": sun_mie_sunset * 0.95,
                "0.81": sun_mie_day * 1.25,
                "1.0": sun_mie_day,
            },
            "moon_mie_strength": {
                "0.0": 0.0, "0.32": moon_mie * 0.75, "0.5": moon_mie, "0.68": moon_mie * 0.75, "1.0": 0.0,
            },
            "sun_glare_shape": {
                "0.0": 0.02, "0.25": glare_sunset, "0.35": 0.0, "0.65": 0.0, "0.75": glare_sunset, "1.0": 0.02,
            },
            "sky_zenith_color": {
                "0.0": zenith_day,
                "0.22": zenith_dusk,
                "0.34": [max(4, c + 4) for c in zenith_night],
                "0.5": zenith_night,
                "0.66": [max(4, c + 6) for c in zenith_night],
                "0.78": [min(255, c + 8) for c in zenith_dusk],
                "1.0": zenith_day,
            },
            "sky_horizon_color": {
                "0.0": horizon_day,
                "0.22": [min(255, int(0.4 * horizon_day[i] + 0.6 * horizon_sunset[i])) for i in range(3)],
                "0.26": horizon_sunset,
                "0.33": horizon_dusk,
                "0.5": horizon_night,
                "0.67": [min(255, c + 12) for c in horizon_dusk],
                "0.75": horizon_sunrise,
                "0.84": [min(255, int(0.8 * horizon_day[i] + 0.2 * horizon_sunrise[i])) for i in range(3)],
                "1.0": horizon_day,
            },
        },
    }


def _static_dimension_atmo(
    ident: str,
    zenith: List[int],
    horizon: List[int],
    rayleigh: float = 0.25,
    horizon_max: float = 1.0,
) -> Dict[str, Any]:
    return {
        "format_version": "1.21.40",
        "minecraft:atmosphere_settings": {
            "description": {"identifier": ident},
            "horizon_blend_stops": {
                "min": 0.0,
                "start": 0.85,
                "mie_start": 0.5,
                "max": horizon_max,
            },
            "rayleigh_strength": {"0.0": rayleigh, "1.0": rayleigh},
            "sun_mie_strength": {"0.0": 0.0, "1.0": 0.0},
            "moon_mie_strength": {"0.0": 0.0, "1.0": 0.0},
            "sun_glare_shape": {"0.0": 0.0, "1.0": 0.0},
            "sky_zenith_color": {"0.0": zenith, "1.0": zenith},
            "sky_horizon_color": {"0.0": horizon, "1.0": horizon},
        },
    }


def build_all_atmospherics() -> Dict[str, Tuple[str, Dict[str, Any]]]:
    """Return {identifier: (relative_path, json_dict)} for all atmospheric profiles."""
    items: List[Tuple[str, str, Dict[str, Any]]] = [
        (
            "vibrant_ultra:default_atmospherics",
            "atmospherics/atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:default_atmospherics",
                zenith_day=[38, 118, 230], zenith_dusk=[48, 90, 184], zenith_night=[8, 13, 34],
                horizon_day=[168, 218, 255], horizon_sunset=[255, 126, 76],
                horizon_dusk=[114, 72, 142], horizon_night=[26, 42, 84], horizon_sunrise=[255, 168, 108],
            ),
        ),
        (
            "vibrant_ultra:forest_atmospherics",
            "atmospherics/forest_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:forest_atmospherics",
                zenith_day=[36, 122, 226], zenith_dusk=[46, 94, 178], zenith_night=[8, 14, 34],
                horizon_day=[174, 224, 248], horizon_sunset=[255, 136, 78],
                horizon_dusk=[106, 74, 136], horizon_night=[24, 42, 80], horizon_sunrise=[255, 176, 114],
                rayleigh_day=12.0, sun_mie_day=0.20, sun_mie_sunset=1.55,
            ),
        ),
        (
            "vibrant_ultra:jungle_atmospherics",
            "atmospherics/jungle_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:jungle_atmospherics",
                zenith_day=[32, 136, 224], zenith_dusk=[46, 106, 176], zenith_night=[8, 18, 36],
                horizon_day=[166, 232, 240], horizon_sunset=[255, 144, 76],
                horizon_dusk=[96, 84, 136], horizon_night=[22, 48, 78], horizon_sunrise=[255, 188, 118],
                rayleigh_day=10.5, sun_mie_day=0.28, sun_mie_sunset=1.65,
            ),
        ),
        (
            "vibrant_ultra:cherry_grove_atmospherics",
            "atmospherics/cherry_grove_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:cherry_grove_atmospherics",
                zenith_day=[64, 134, 236], zenith_dusk=[96, 106, 204], zenith_night=[14, 16, 42],
                horizon_day=[224, 220, 255], horizon_sunset=[255, 146, 152],
                horizon_dusk=[158, 92, 168], horizon_night=[40, 44, 92], horizon_sunrise=[255, 186, 178],
                rayleigh_day=12.0, sun_mie_day=0.22, sun_mie_sunset=1.50,
            ),
        ),
        (
            "vibrant_ultra:desert_atmospherics",
            "atmospherics/desert_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:desert_atmospherics",
                zenith_day=[46, 128, 228], zenith_dusk=[74, 104, 182], zenith_night=[9, 14, 34],
                horizon_day=[242, 224, 184], horizon_sunset=[255, 134, 62],
                horizon_dusk=[146, 82, 118], horizon_night=[30, 40, 74], horizon_sunrise=[255, 182, 106],
                rayleigh_day=9.5, sun_mie_day=0.35, sun_mie_sunset=1.80, glare_sunset=0.18,
            ),
        ),
        (
            "vibrant_ultra:badlands_atmospherics",
            "atmospherics/badlands_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:badlands_atmospherics",
                zenith_day=[52, 118, 214], zenith_dusk=[86, 92, 168], zenith_night=[12, 14, 34],
                horizon_day=[244, 204, 166], horizon_sunset=[255, 108, 56],
                horizon_dusk=[154, 72, 108], horizon_night=[34, 36, 68], horizon_sunrise=[255, 162, 96],
                rayleigh_day=9.0, sun_mie_day=0.32, sun_mie_sunset=1.75,
            ),
        ),
        (
            "vibrant_ultra:savanna_atmospherics",
            "atmospherics/savanna_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:savanna_atmospherics",
                zenith_day=[48, 126, 224], zenith_dusk=[68, 98, 178], zenith_night=[10, 14, 34],
                horizon_day=[224, 224, 194], horizon_sunset=[255, 124, 60],
                horizon_dusk=[138, 78, 124], horizon_night=[28, 40, 76], horizon_sunrise=[255, 176, 104],
                rayleigh_day=10.5, sun_mie_day=0.26, sun_mie_sunset=1.75,
            ),
        ),
        (
            "vibrant_ultra:snowy_atmospherics",
            "atmospherics/snowy_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:snowy_atmospherics",
                zenith_day=[56, 126, 232], zenith_dusk=[66, 98, 188], zenith_night=[8, 16, 40],
                horizon_day=[206, 232, 255], horizon_sunset=[255, 152, 134],
                horizon_dusk=[112, 96, 164], horizon_night=[30, 52, 98], horizon_sunrise=[255, 188, 158],
                rayleigh_day=13.5, sun_mie_day=0.14, sun_mie_sunset=1.25, moon_mie=0.62,
            ),
        ),
        (
            "vibrant_ultra:ice_spikes_atmospherics",
            "atmospherics/ice_spikes_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:ice_spikes_atmospherics",
                zenith_day=[44, 132, 238], zenith_dusk=[52, 106, 198], zenith_night=[6, 20, 48],
                horizon_day=[186, 234, 255], horizon_sunset=[238, 154, 176],
                horizon_dusk=[96, 104, 176], horizon_night=[24, 62, 108], horizon_sunrise=[236, 196, 210],
                rayleigh_day=14.0, sun_mie_day=0.15, sun_mie_sunset=1.15, moon_mie=0.68,
            ),
        ),
        (
            "vibrant_ultra:swamp_atmospherics",
            "atmospherics/swamp_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:swamp_atmospherics",
                zenith_day=[68, 114, 164], zenith_dusk=[64, 86, 134], zenith_night=[10, 18, 28],
                horizon_day=[168, 196, 176], horizon_sunset=[232, 146, 96],
                horizon_dusk=[86, 86, 108], horizon_night=[24, 38, 46], horizon_sunrise=[224, 176, 128],
                rayleigh_day=8.5, sun_mie_day=0.30, sun_mie_sunset=1.35,
            ),
        ),
        (
            "vibrant_ultra:mangrove_atmospherics",
            "atmospherics/mangrove_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:mangrove_atmospherics",
                zenith_day=[56, 122, 186], zenith_dusk=[62, 92, 148], zenith_night=[9, 18, 30],
                horizon_day=[178, 210, 198], horizon_sunset=[246, 144, 88],
                horizon_dusk=[96, 82, 118], horizon_night=[24, 42, 54], horizon_sunrise=[242, 180, 124],
                rayleigh_day=9.2, sun_mie_day=0.28, sun_mie_sunset=1.45,
            ),
        ),
        (
            "vibrant_ultra:dark_forest_atmospherics",
            "atmospherics/dark_forest_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:dark_forest_atmospherics",
                zenith_day=[34, 96, 186], zenith_dusk=[40, 74, 148], zenith_night=[6, 11, 28],
                horizon_day=[150, 194, 224], horizon_sunset=[242, 124, 82],
                horizon_dusk=[92, 64, 122], horizon_night=[20, 32, 66], horizon_sunrise=[240, 162, 112],
                rayleigh_day=10.5, sun_mie_day=0.22, sun_mie_sunset=1.45,
            ),
        ),
        (
            "vibrant_ultra:pale_garden_atmospherics",
            "atmospherics/pale_garden_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:pale_garden_atmospherics",
                zenith_day=[96, 112, 134], zenith_dusk=[78, 86, 112], zenith_night=[14, 16, 26],
                horizon_day=[186, 196, 204], horizon_sunset=[208, 152, 136],
                horizon_dusk=[102, 96, 118], horizon_night=[32, 36, 50], horizon_sunrise=[204, 174, 162],
                rayleigh_day=7.5, sun_mie_day=0.22, sun_mie_sunset=1.10, moon_mie=0.55,
            ),
        ),
        (
            "vibrant_ultra:mushroom_atmospherics",
            "atmospherics/mushroom_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:mushroom_atmospherics",
                zenith_day=[74, 108, 222], zenith_dusk=[92, 84, 186], zenith_night=[16, 14, 44],
                horizon_day=[206, 200, 248], horizon_sunset=[255, 136, 174],
                horizon_dusk=[142, 86, 174], horizon_night=[42, 36, 88], horizon_sunrise=[255, 174, 186],
                rayleigh_day=11.0, sun_mie_day=0.22, sun_mie_sunset=1.40,
            ),
        ),
        (
            "vibrant_ultra:ocean_atmospherics",
            "atmospherics/ocean_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:ocean_atmospherics",
                zenith_day=[28, 118, 238], zenith_dusk=[44, 92, 192], zenith_night=[6, 14, 38],
                horizon_day=[158, 224, 255], horizon_sunset=[255, 128, 78],
                horizon_dusk=[110, 74, 150], horizon_night=[24, 46, 94], horizon_sunrise=[255, 174, 116],
                rayleigh_day=12.8, sun_mie_day=0.18, sun_mie_sunset=1.60, moon_mie=0.55,
            ),
        ),
        (
            "vibrant_ultra:deep_dark_atmospherics",
            "atmospherics/deep_dark_atmospherics.json",
            _overworld_atmo(
                "vibrant_ultra:deep_dark_atmospherics",
                zenith_day=[24, 72, 138], zenith_dusk=[22, 54, 108], zenith_night=[4, 12, 24],
                horizon_day=[96, 152, 178], horizon_sunset=[174, 112, 116],
                horizon_dusk=[52, 62, 98], horizon_night=[12, 32, 52], horizon_sunrise=[164, 138, 142],
                rayleigh_day=8.0, sun_mie_day=0.12, sun_mie_sunset=0.90, moon_mie=0.35,
            ),
        ),
        # --- Nether Dimension Atmospherics ---
        (
            "vibrant_ultra:nether_wastes_atmospherics",
            "atmospherics/nether_wastes_atmospherics.json",
            _static_dimension_atmo("vibrant_ultra:nether_wastes_atmospherics", [58, 14, 10], [108, 34, 18], rayleigh=0.22),
        ),
        (
            "vibrant_ultra:nether_crimson_atmospherics",
            "atmospherics/nether_crimson_atmospherics.json",
            _static_dimension_atmo("vibrant_ultra:nether_crimson_atmospherics", [74, 12, 22], [128, 28, 36], rayleigh=0.25),
        ),
        (
            "vibrant_ultra:nether_warped_atmospherics",
            "atmospherics/nether_warped_atmospherics.json",
            _static_dimension_atmo("vibrant_ultra:nether_warped_atmospherics", [14, 48, 66], [28, 86, 102], rayleigh=0.28),
        ),
        (
            "vibrant_ultra:nether_soulsand_atmospherics",
            "atmospherics/nether_soulsand_atmospherics.json",
            _static_dimension_atmo("vibrant_ultra:nether_soulsand_atmospherics", [18, 42, 62], [38, 76, 98], rayleigh=0.26),
        ),
        (
            "vibrant_ultra:nether_basalt_atmospherics",
            "atmospherics/nether_basalt_atmospherics.json",
            _static_dimension_atmo("vibrant_ultra:nether_basalt_atmospherics", [42, 38, 48], [84, 72, 82], rayleigh=0.20),
        ),
        # --- The End Dimension Atmospherics ---
        (
            "vibrant_ultra:end_atmospherics",
            "atmospherics/end_atmospherics.json",
            _static_dimension_atmo("vibrant_ultra:end_atmospherics", [26, 16, 52], [10, 6, 24], rayleigh=38.0, horizon_max=0.25),
        ),
    ]
    return {ident: (rel, data) for ident, rel, data in items}


# ---------- 3. Lighting Builders (1.21.80) ----------

def _overworld_lighting(
    ident: str,
    sun_noon: float = 115.0,
    sun_sunset: float = 28.0,
    sun_noon_rgb: List[int] = (255, 246, 232),
    sun_sunset_rgb: List[int] = (255, 134, 64),
    moon_peak: float = 0.58,
    moon_rgb: List[int] = (148, 182, 255),
    ambient_hex: str = "#DCE8FF",
    ambient_lux: float = 0.035,
    sky_intensity: float = 0.95,
    emissive_desat: float = 0.05,
) -> Dict[str, Any]:
    return {
        "format_version": "1.21.80",
        "minecraft:lighting_settings": {
            "description": {"identifier": ident},
            "directional_lights": {
                "orbital": {
                    "sun": {
                        "illuminance": {
                            "0.0": sun_noon,
                            "0.18": round(sun_noon * 0.80, 2),
                            "0.25": sun_sunset,
                            "0.285": 1.2,
                            "0.295": 0.0,
                            "0.705": 0.0,
                            "0.715": 1.2,
                            "0.75": sun_sunset,
                            "0.82": round(sun_noon * 0.80, 2),
                            "1.0": sun_noon,
                        },
                        "color": {
                            "0.0": list(sun_noon_rgb),
                            "0.18": [255, 214, 152],
                            "0.25": list(sun_sunset_rgb),
                            "0.29": [255, 96, 58],
                            "0.5": [255, 105, 45],
                            "0.72": [255, 130, 92],
                            "0.78": [255, 202, 138],
                            "1.0": list(sun_noon_rgb),
                        },
                    },
                    "moon": {
                        "illuminance": {
                            "0.0": 0.0,
                            "0.21": 0.0,
                            "0.24": round(moon_peak * 0.78, 3),
                            "0.5": moon_peak,
                            "0.76": round(moon_peak * 0.78, 3),
                            "0.79": 0.0,
                            "1.0": 0.0,
                        },
                        "color": {
                            "0.0": list(moon_rgb),
                            "1.0": list(moon_rgb),
                        },
                    },
                    "orbital_offset_degrees": ORBITAL_OFFSET_DEGREES,
                },
                "flash": {
                    "illuminance": 12.0,
                    "color": [224, 108, 255],
                },
            },
            "emissive": {"desaturation": emissive_desat},
            "ambient": {"color": ambient_hex, "illuminance": ambient_lux},
            "sky": {"intensity": sky_intensity},
        },
    }


def _dimension_lighting(
    ident: str,
    ambient_hex: str,
    ambient_lux: float,
    dir_rgb: List[int],
    dir_lux: float,
    flash_lux: float,
    flash_rgb: List[int],
    sky_intensity: float = 0.65,
    emissive_desat: float = 0.04,
) -> Dict[str, Any]:
    """Schema-strict 1.21.80 lighting for Nether & End with matching uniform orbital_offset_degrees."""
    return {
        "format_version": "1.21.80",
        "minecraft:lighting_settings": {
            "description": {"identifier": ident},
            "directional_lights": {
                "orbital": {
                    "sun": {
                        "illuminance": {"0.0": dir_lux, "1.0": dir_lux},
                        "color": {"0.0": dir_rgb, "1.0": dir_rgb},
                    },
                    "moon": {
                        "illuminance": {"0.0": dir_lux, "1.0": dir_lux},
                        "color": {"0.0": dir_rgb, "1.0": dir_rgb},
                    },
                    "orbital_offset_degrees": ORBITAL_OFFSET_DEGREES,
                },
                "flash": {
                    "illuminance": flash_lux,
                    "color": flash_rgb,
                },
            },
            "emissive": {"desaturation": emissive_desat},
            "ambient": {"color": ambient_hex, "illuminance": ambient_lux},
            "sky": {"intensity": sky_intensity},
        },
    }


def build_all_lighting() -> Dict[str, Tuple[str, Dict[str, Any]]]:
    items: List[Tuple[str, str, Dict[str, Any]]] = [
        ("vibrant_ultra:default_lighting", "lighting/global.json", _overworld_lighting("vibrant_ultra:default_lighting")),
        (
            "vibrant_ultra:warm_lighting",
            "lighting/warm_lighting.json",
            _overworld_lighting(
                "vibrant_ultra:warm_lighting",
                sun_noon=124.0, sun_sunset=32.0,
                sun_noon_rgb=[255, 240, 212], sun_sunset_rgb=[255, 122, 54],
                moon_peak=0.52, ambient_hex="#FFF0D8", ambient_lux=0.04, sky_intensity=0.98,
            ),
        ),
        (
            "vibrant_ultra:jungle_lighting",
            "lighting/jungle_lighting.json",
            _overworld_lighting(
                "vibrant_ultra:jungle_lighting",
                sun_noon=118.0, sun_sunset=29.0,
                sun_noon_rgb=[255, 248, 224], sun_sunset_rgb=[255, 138, 66],
                moon_peak=0.55, ambient_hex="#D8F2E2", ambient_lux=0.042, sky_intensity=0.94,
            ),
        ),
        (
            "vibrant_ultra:cherry_grove_lighting",
            "lighting/cherry_grove_lighting.json",
            _overworld_lighting(
                "vibrant_ultra:cherry_grove_lighting",
                sun_noon=116.0, sun_sunset=30.0,
                sun_noon_rgb=[255, 244, 242], sun_sunset_rgb=[255, 142, 124],
                moon_peak=0.62, moon_rgb=[178, 184, 255],
                ambient_hex="#F2E4FF", ambient_lux=0.042, sky_intensity=0.98,
            ),
        ),
        (
            "vibrant_ultra:snowy_lighting",
            "lighting/snowy_lighting.json",
            _overworld_lighting(
                "vibrant_ultra:snowy_lighting",
                sun_noon=112.0, sun_sunset=26.0,
                sun_noon_rgb=[246, 250, 255], sun_sunset_rgb=[255, 148, 118],
                moon_peak=0.68, moon_rgb=[164, 204, 255],
                ambient_hex="#D6EBFF", ambient_lux=0.048, sky_intensity=0.96,
            ),
        ),
        (
            "vibrant_ultra:swamp_lighting",
            "lighting/swamp_lighting.json",
            _overworld_lighting(
                "vibrant_ultra:swamp_lighting",
                sun_noon=98.0, sun_sunset=24.0,
                sun_noon_rgb=[242, 244, 218], sun_sunset_rgb=[242, 138, 82],
                moon_peak=0.50, moon_rgb=[138, 174, 212],
                ambient_hex="#C8DAC8", ambient_lux=0.036, sky_intensity=0.84,
            ),
        ),
        (
            "vibrant_ultra:dark_forest_lighting",
            "lighting/dark_forest_lighting.json",
            _overworld_lighting(
                "vibrant_ultra:dark_forest_lighting",
                sun_noon=104.0, sun_sunset=24.0,
                sun_noon_rgb=[248, 242, 224], sun_sunset_rgb=[246, 124, 72],
                moon_peak=0.52, ambient_hex="#C8D6F0", ambient_lux=0.032, sky_intensity=0.86,
            ),
        ),
        (
            "vibrant_ultra:pale_garden_lighting",
            "lighting/pale_garden_lighting.json",
            _overworld_lighting(
                "vibrant_ultra:pale_garden_lighting",
                sun_noon=88.0, sun_sunset=20.0,
                sun_noon_rgb=[232, 236, 244], sun_sunset_rgb=[214, 152, 134],
                moon_peak=0.60, moon_rgb=[172, 184, 214],
                ambient_hex="#CFD6E0", ambient_lux=0.034, sky_intensity=0.78,
            ),
        ),
        (
            "vibrant_ultra:ocean_lighting",
            "lighting/ocean_lighting.json",
            _overworld_lighting(
                "vibrant_ultra:ocean_lighting",
                sun_noon=120.0, sun_sunset=30.0,
                sun_noon_rgb=[255, 248, 236], sun_sunset_rgb=[255, 132, 70],
                moon_peak=0.62, moon_rgb=[152, 192, 255],
                ambient_hex="#D4ECFF", ambient_lux=0.04, sky_intensity=1.0,
            ),
        ),
        (
            "vibrant_ultra:deep_dark_lighting",
            "lighting/deep_dark_lighting.json",
            _overworld_lighting(
                "vibrant_ultra:deep_dark_lighting",
                sun_noon=102.0, sun_sunset=24.0,
                moon_peak=0.46, ambient_hex="#9CC6D8", ambient_lux=0.025, sky_intensity=0.82,
                emissive_desat=0.02,
            ),
        ),
        # --- Nether Lighting ---
        (
            "vibrant_ultra:nether_lighting",
            "lighting/nether_lighting.json",
            _dimension_lighting(
                "vibrant_ultra:nether_lighting",
                ambient_hex="#FFB894", ambient_lux=0.46,
                dir_rgb=[255, 194, 148], dir_lux=60.0,
                flash_lux=4.0, flash_rgb=[255, 128, 64],
                sky_intensity=0.55, emissive_desat=0.03,
            ),
        ),
        (
            "vibrant_ultra:nether_warped_lighting",
            "lighting/nether_warped_lighting.json",
            _dimension_lighting(
                "vibrant_ultra:nether_warped_lighting",
                ambient_hex="#8CE8F2", ambient_lux=0.48,
                dir_rgb=[184, 244, 255], dir_lux=56.0,
                flash_lux=4.0, flash_rgb=[88, 224, 255],
                sky_intensity=0.58, emissive_desat=0.02,
            ),
        ),
        (
            "vibrant_ultra:nether_soulsand_lighting",
            "lighting/nether_soulsand_lighting.json",
            _dimension_lighting(
                "vibrant_ultra:nether_soulsand_lighting",
                ambient_hex="#A4D8F5", ambient_lux=0.44,
                dir_rgb=[192, 228, 255], dir_lux=52.0,
                flash_lux=4.0, flash_rgb=[96, 206, 255],
                sky_intensity=0.54, emissive_desat=0.02,
            ),
        ),
        # --- End Lighting ---
        (
            "vibrant_ultra:end_lighting",
            "lighting/end_lighting.json",
            _dimension_lighting(
                "vibrant_ultra:end_lighting",
                ambient_hex="#D6C4FF", ambient_lux=0.16,
                dir_rgb=[228, 214, 255], dir_lux=78.0,
                flash_lux=14.0, flash_rgb=[224, 102, 255],
                sky_intensity=0.68, emissive_desat=0.02,
            ),
        ),
    ]
    return {ident: (rel, data) for ident, rel, data in items}


# ---------- 4. Color Grading Builders (1.21.90) ----------

def _make_color_grading(
    ident: str,
    mid_contrast: Tuple[float, float, float] = (1.12, 1.12, 1.12),
    mid_gain: Tuple[float, float, float] = (1.02, 1.01, 1.00),
    mid_sat: Tuple[float, float, float] = (1.12, 1.12, 1.12),
    hi_gain: Tuple[float, float, float] = (1.03, 1.02, 0.99),
    hi_sat: Tuple[float, float, float] = (1.06, 1.05, 1.04),
    sh_gain: Tuple[float, float, float] = (0.97, 0.99, 1.04),
    sh_sat: Tuple[float, float, float] = (1.06, 1.08, 1.12),
    temp_k: float = 6650.0,
) -> Dict[str, Any]:
    return {
        "format_version": "1.21.90",
        "minecraft:color_grading_settings": {
            "description": {"identifier": ident},
            "color_grading": {
                "midtones": {
                    "contrast": list(mid_contrast),
                    "gain": list(mid_gain),
                    "gamma": [2.2, 2.2, 2.2],
                    "offset": [0.0, 0.0, 0.0],
                    "saturation": list(mid_sat),
                },
                "highlights": {
                    "enabled": True,
                    "highlightsMin": 1.35,
                    "contrast": [1.04, 1.04, 1.03],
                    "gain": list(hi_gain),
                    "gamma": [2.2, 2.2, 2.2],
                    "offset": [0.0, 0.0, 0.0],
                    "saturation": list(hi_sat),
                },
                "shadows": {
                    "enabled": True,
                    "shadowsMax": 0.45,
                    "contrast": [1.06, 1.06, 1.08],
                    "gain": list(sh_gain),
                    "gamma": [2.2, 2.2, 2.2],
                    "offset": [0.0, 0.0, 0.0],
                    "saturation": list(sh_sat),
                },
                "temperature": {
                    "enabled": True,
                    "temperature": float(temp_k),
                    "type": "color_temperature",
                },
            },
            "tone_mapping": {
                "operator": TONE_MAPPING_OPERATOR,
            },
        },
    }


def build_all_color_grading() -> Dict[str, Tuple[str, Dict[str, Any]]]:
    items: List[Tuple[str, str, Dict[str, Any]]] = [
        ("vibrant_ultra:default_color_grading", "color_grading/color_grading.json", _make_color_grading("vibrant_ultra:default_color_grading")),
        (
            "vibrant_ultra:lush_color_grading",
            "color_grading/lush_color_grading.json",
            _make_color_grading(
                "vibrant_ultra:lush_color_grading",
                mid_contrast=(1.13, 1.14, 1.12), mid_gain=(1.01, 1.03, 1.00),
                mid_sat=(1.14, 1.18, 1.12), sh_gain=(0.96, 1.01, 1.03), temp_k=6750.0,
            ),
        ),
        (
            "vibrant_ultra:cherry_grove_color_grading",
            "color_grading/cherry_grove_color_grading.json",
            _make_color_grading(
                "vibrant_ultra:cherry_grove_color_grading",
                mid_contrast=(1.10, 1.10, 1.10), mid_gain=(1.04, 1.01, 1.03),
                mid_sat=(1.14, 1.12, 1.14), hi_gain=(1.05, 1.02, 1.04), temp_k=6800.0,
            ),
        ),
        (
            "vibrant_ultra:warm_color_grading",
            "color_grading/warm_color_grading.json",
            _make_color_grading(
                "vibrant_ultra:warm_color_grading",
                mid_contrast=(1.14, 1.13, 1.11), mid_gain=(1.05, 1.02, 0.97),
                mid_sat=(1.14, 1.12, 1.08), hi_gain=(1.06, 1.02, 0.96), temp_k=7150.0,
            ),
        ),
        (
            "vibrant_ultra:cool_color_grading",
            "color_grading/cool_color_grading.json",
            _make_color_grading(
                "vibrant_ultra:cool_color_grading",
                mid_contrast=(1.11, 1.12, 1.13), mid_gain=(0.98, 1.00, 1.04),
                mid_sat=(1.08, 1.10, 1.14), sh_gain=(0.95, 1.00, 1.07), temp_k=6150.0,
            ),
        ),
        (
            "vibrant_ultra:swamp_color_grading",
            "color_grading/swamp_color_grading.json",
            _make_color_grading(
                "vibrant_ultra:swamp_color_grading",
                mid_contrast=(1.12, 1.12, 1.10), mid_gain=(0.99, 1.02, 0.97),
                mid_sat=(1.04, 1.08, 1.02), sh_gain=(0.96, 1.00, 0.98), temp_k=6450.0,
            ),
        ),
        (
            "vibrant_ultra:pale_garden_color_grading",
            "color_grading/pale_garden_color_grading.json",
            _make_color_grading(
                "vibrant_ultra:pale_garden_color_grading",
                mid_contrast=(1.10, 1.10, 1.12), mid_gain=(0.98, 0.99, 1.02),
                mid_sat=(0.86, 0.88, 0.92), hi_sat=(0.90, 0.90, 0.94), temp_k=6000.0,
            ),
        ),
        (
            "vibrant_ultra:ocean_color_grading",
            "color_grading/ocean_color_grading.json",
            _make_color_grading(
                "vibrant_ultra:ocean_color_grading",
                mid_contrast=(1.12, 1.13, 1.14), mid_gain=(1.00, 1.02, 1.04),
                mid_sat=(1.12, 1.16, 1.18), sh_gain=(0.95, 1.00, 1.06), temp_k=6550.0,
            ),
        ),
        (
            "vibrant_ultra:deep_dark_color_grading",
            "color_grading/deep_dark_color_grading.json",
            _make_color_grading(
                "vibrant_ultra:deep_dark_color_grading",
                mid_contrast=(1.16, 1.16, 1.18), mid_gain=(0.95, 1.00, 1.05),
                mid_sat=(1.05, 1.14, 1.18), sh_gain=(0.92, 0.98, 1.06), temp_k=5950.0,
            ),
        ),
        (
            "vibrant_ultra:nether_color_grading",
            "color_grading/nether_color_grading.json",
            _make_color_grading(
                "vibrant_ultra:nether_color_grading",
                mid_contrast=(1.16, 1.14, 1.12), mid_gain=(1.06, 0.99, 0.94),
                mid_sat=(1.16, 1.10, 1.06), hi_gain=(1.08, 1.01, 0.94),
                sh_gain=(1.02, 0.95, 0.96), temp_k=7350.0,
            ),
        ),
        (
            "vibrant_ultra:nether_warped_color_grading",
            "color_grading/nether_warped_color_grading.json",
            _make_color_grading(
                "vibrant_ultra:nether_warped_color_grading",
                mid_contrast=(1.15, 1.16, 1.16), mid_gain=(0.95, 1.03, 1.06),
                mid_sat=(1.08, 1.18, 1.18), sh_gain=(0.94, 1.02, 1.08), temp_k=5900.0,
            ),
        ),
        (
            "vibrant_ultra:end_color_grading",
            "color_grading/end_color_grading.json",
            _make_color_grading(
                "vibrant_ultra:end_color_grading",
                mid_contrast=(1.16, 1.14, 1.18), mid_gain=(1.02, 0.98, 1.07),
                mid_sat=(1.14, 1.08, 1.18), hi_gain=(1.06, 1.00, 1.08),
                sh_gain=(0.98, 0.94, 1.08), temp_k=6100.0,
            ),
        ),
    ]
    return {ident: (rel, data) for ident, rel, data in items}


# ---------- 5. Water Builders (1.21.120, ZERO sampleWidth!) ----------

def _make_water(
    ident: str,
    cdom: float,
    chlorophyll: float,
    sediment: float,
    depth: float = 0.85,
    frequency: float = 1.15,
    octaves: int = 18,
    speed: float = 1.75,
    shape: float = 1.65,
    pull: float = 0.35,
    mix: float = 0.24,
) -> Dict[str, Any]:
    """
    Strictly valid 1.21.120 water settings.
    - NO `sampleWidth` (removed in 1.21.120).
    - NO `biome_water_color_contribution` (1.26.0+ only).
    - Uniform `waves.enabled = True` & identical `caustics` across all water files!
    """
    return {
        "format_version": "1.21.120",
        "minecraft:water_settings": {
            "description": {"identifier": ident},
            "particle_concentrations": {
                "cdom": round(cdom, 3),
                "chlorophyll": round(chlorophyll, 3),
                "suspended_sediment": round(sediment, 3),
            },
            "waves": {
                "enabled": True,
                "depth": round(depth, 3),
                "direction_increment": 78.0,
                "frequency": round(frequency, 3),
                "frequency_scaling": 1.18,
                "mix": round(mix, 3),
                "octaves": int(octaves),
                "pull": round(pull, 3),
                "shape": round(shape, 3),
                "speed": round(speed, 3),
                "speed_scaling": 1.04,
            },
            "caustics": {
                "enabled": True,
                "frame_length": 0.06,
                "power": 3,
                "scale": 0.55,
                "texture": "textures/environment/water_caustics",
            },
        },
    }


def build_all_water(octaves_override: Optional[int] = None) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    def _oct(base: int) -> int:
        return int(octaves_override) if octaves_override is not None else base

    specs = [
        # (ident, rel_path, cdom, chloro, sed, depth, freq, oct, speed, shape, pull, mix)
        ("vibrant_ultra:default_water", "water/water.json", 0.32, 0.22, 0.18, 0.85, 1.15, 18, 1.75, 1.65, 0.35, 0.24),
        # Crystal turquoise tropical warm ocean
        ("vibrant_ultra:warm_ocean_water", "water/warm_ocean_water.json", 0.08, 0.14, 0.06, 0.72, 1.22, 18, 1.90, 1.55, 0.30, 0.22),
        # Vivid sunlit azure lukewarm ocean
        ("vibrant_ultra:lukewarm_ocean_water", "water/lukewarm_ocean_water.json", 0.16, 0.20, 0.10, 0.82, 1.18, 18, 1.85, 1.60, 0.34, 0.24),
        # Deep rich vibrant blue ocean
        ("vibrant_ultra:temperate_ocean_water", "water/temperate_ocean_water.json", 0.26, 0.24, 0.14, 0.98, 1.10, 18, 1.95, 1.72, 0.38, 0.26),
        # Dramatic royal deep ocean
        ("vibrant_ultra:deep_ocean_water", "water/deep_ocean_water.json", 0.38, 0.30, 0.16, 1.15, 1.02, 18, 2.05, 1.85, 0.42, 0.28),
        # Crisp cold northern ocean
        ("vibrant_ultra:cold_ocean_water", "water/cold_ocean_water.json", 0.42, 0.38, 0.25, 1.05, 1.12, 18, 2.10, 1.80, 0.40, 0.26),
        # Icy glacial frozen ocean
        ("vibrant_ultra:frozen_ocean_water", "water/frozen_ocean_water.json", 0.28, 0.18, 0.32, 0.65, 1.25, 18, 1.35, 1.50, 0.25, 0.20),
        # Sparkling clear rivers & beaches
        ("vibrant_ultra:river_water", "water/river_water.json", 0.18, 0.18, 0.12, 0.62, 1.38, 18, 2.25, 1.48, 0.28, 0.22),
        # Pristine spring water (cherry grove, lush caves, meadow, jungle)
        ("vibrant_ultra:clear_water", "water/clear_water.json", 0.10, 0.12, 0.08, 0.58, 1.32, 18, 1.65, 1.45, 0.26, 0.20),
        # Murky atmospheric swamp water
        ("vibrant_ultra:swamp_water", "water/swamp_water.json", 2.85, 2.10, 3.20, 0.42, 1.05, 18, 0.95, 1.35, 0.18, 0.18),
        # Tannin-rich emerald mangrove water
        ("vibrant_ultra:mangrove_water", "water/mangrove_water.json", 2.10, 1.65, 2.20, 0.48, 1.12, 18, 1.15, 1.40, 0.22, 0.20),
    ]
    return {
        ident: (
            rel,
            _make_water(ident, cd, ch, sd, dp, fr, _oct(oc), sp, sh, pl, mx),
        )
        for ident, rel, cd, ch, sd, dp, fr, oc, sp, sh, pl, mx in specs
    }


# ---------- 6. Fog Builders (1.21.90 Distance + Volumetric + Henyey-Greenstein) ----------

def _make_fog(
    ident: str,
    air_color: str,
    air_start: float = 0.74,
    air_end: float = 1.0,
    weather_color: str = "#6E829B",
    weather_start: float = 0.24,
    weather_end: float = 0.74,
    water_color: str = "#228BE6",
    water_end: float = 72.0,
    vol_air_density: float = 0.032,
    vol_air_zero_h: float = 256.0,
    vol_air_max_h: float = 84.0,
    vol_air_uniform: bool = False,
    vol_weather_density: float = 0.14,
    vol_water_density: float = 0.075,
    air_scatter: Tuple[float, float, float] = (0.044, 0.052, 0.068),
    air_absorb: Tuple[float, float, float] = (0.002, 0.002, 0.004),
    water_scatter: Tuple[float, float, float] = (0.016, 0.054, 0.086),
    water_absorb: Tuple[float, float, float] = (0.088, 0.026, 0.014),
    hg_air: float = 0.72,
    hg_water: float = 0.64,
    fixed_air: bool = False,
    density_scale: float = 1.0,
) -> Dict[str, Any]:
    air_dist_type = "fixed" if fixed_air else "render"
    if vol_air_uniform:
        vol_air = {"max_density": round(vol_air_density * density_scale, 5), "uniform": True}
    else:
        vol_air = {
            "max_density": round(vol_air_density * density_scale, 5),
            "zero_density_height": float(vol_air_zero_h),
            "max_density_height": float(vol_air_max_h),
        }

    return {
        "format_version": "1.21.90",
        "minecraft:fog_settings": {
            "description": {"identifier": ident},
            "distance": {
                "air": {
                    "fog_start": air_start,
                    "fog_end": air_end,
                    "fog_color": air_color,
                    "render_distance_type": air_dist_type,
                },
                "weather": {
                    "fog_start": weather_start,
                    "fog_end": weather_end,
                    "fog_color": weather_color,
                    "render_distance_type": "render",
                },
                "water": {
                    "fog_start": 0.0,
                    "fog_end": water_end,
                    "fog_color": water_color,
                    "render_distance_type": "fixed",
                    "transition_fog": {
                        "init_fog": {
                            "fog_start": 0.0,
                            "fog_end": 0.01,
                            "fog_color": water_color,
                            "render_distance_type": "fixed",
                        },
                        "min_percent": 0.25,
                        "mid_seconds": 4,
                        "mid_percent": 0.65,
                        "max_seconds": 24,
                    },
                },
                "lava": {
                    "fog_start": 0.0,
                    "fog_end": 0.75,
                    "fog_color": "#B82800",
                    "render_distance_type": "fixed",
                },
                "lava_resistance": {
                    "fog_start": 2.0,
                    "fog_end": 5.5,
                    "fog_color": "#B82800",
                    "render_distance_type": "fixed",
                },
            },
            "volumetric": {
                "density": {
                    "air": vol_air,
                    "weather": {
                        "max_density": round(vol_weather_density * density_scale, 5),
                        "zero_density_height": 260.0,
                        "max_density_height": 96.0,
                    },
                    "water": {
                        "max_density": round(vol_water_density * density_scale, 5),
                        "uniform": True,
                    },
                },
                "media_coefficients": {
                    "air": {"scattering": list(air_scatter), "absorption": list(air_absorb)},
                    "water": {"scattering": list(water_scatter), "absorption": list(water_absorb)},
                },
                "henyey_greenstein_g": {
                    "air": {"henyey_greenstein_g": float(hg_air)},
                    "water": {"henyey_greenstein_g": float(hg_water)},
                },
            },
        },
    }


def build_all_fogs(density_scale: float = 1.0) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    ds = density_scale
    items: List[Tuple[str, str, Dict[str, Any]]] = [
        ("vibrant_ultra:fog_default", "fogs/default_fog_settings.json", _make_fog("vibrant_ultra:fog_default", "#B8DEFF", density_scale=ds)),
        ("vibrant_ultra:fog_forest", "fogs/forest_fog_settings.json", _make_fog("vibrant_ultra:fog_forest", "#BEE2FA", vol_air_density=0.040, hg_air=0.76, density_scale=ds)),
        ("vibrant_ultra:fog_meadow", "fogs/meadow_fog_settings.json", _make_fog("vibrant_ultra:fog_meadow", "#C6E6FF", vol_air_density=0.028, water_color="#2CA8F0", water_end=78.0, hg_air=0.74, density_scale=ds)),
        ("vibrant_ultra:fog_jungle", "fogs/jungle_fog_settings.json", _make_fog("vibrant_ultra:fog_jungle", "#B6E6DA", air_start=0.60, vol_air_density=0.068, vol_air_max_h=92.0, air_scatter=(0.042, 0.062, 0.058), water_color="#1AB8C8", water_end=76.0, hg_air=0.80, density_scale=ds)),
        ("vibrant_ultra:fog_cherry_grove", "fogs/cherry_grove_fog_settings.json", _make_fog("vibrant_ultra:fog_cherry_grove", "#E8D8FF", vol_air_density=0.044, air_scatter=(0.064, 0.052, 0.068), water_color="#38A8F0", water_end=80.0, hg_air=0.78, density_scale=ds)),
        ("vibrant_ultra:fog_desert", "fogs/desert_fog_settings.json", _make_fog("vibrant_ultra:fog_desert", "#F0DEC0", air_start=0.66, vol_air_density=0.048, air_scatter=(0.068, 0.056, 0.038), water_color="#28A4CC", hg_air=0.74, density_scale=ds)),
        ("vibrant_ultra:fog_badlands", "fogs/badlands_fog_settings.json", _make_fog("vibrant_ultra:fog_badlands", "#E8C6A2", air_start=0.65, vol_air_density=0.050, air_scatter=(0.072, 0.048, 0.034), water_color="#488496", hg_air=0.74, density_scale=ds)),
        ("vibrant_ultra:fog_savanna", "fogs/savanna_fog_settings.json", _make_fog("vibrant_ultra:fog_savanna", "#E6DFC4", air_start=0.70, vol_air_density=0.038, air_scatter=(0.062, 0.056, 0.042), hg_air=0.74, density_scale=ds)),
        ("vibrant_ultra:fog_snowy", "fogs/snowy_fog_settings.json", _make_fog("vibrant_ultra:fog_snowy", "#D4EBFF", air_start=0.64, weather_color="#B4CBE0", vol_air_density=0.052, air_scatter=(0.058, 0.066, 0.078), water_color="#1E6DA8", water_end=60.0, hg_air=0.70, density_scale=ds)),
        ("vibrant_ultra:fog_ice_spikes", "fogs/ice_spikes_fog_settings.json", _make_fog("vibrant_ultra:fog_ice_spikes", "#C4E6FF", air_start=0.60, weather_color="#A8CBE8", vol_air_density=0.058, air_scatter=(0.048, 0.068, 0.088), water_color="#1876BA", water_end=64.0, hg_air=0.72, density_scale=ds)),
        ("vibrant_ultra:fog_taiga", "fogs/taiga_fog_settings.json", _make_fog("vibrant_ultra:fog_taiga", "#B8D6EA", air_start=0.68, vol_air_density=0.046, air_scatter=(0.046, 0.056, 0.068), water_color="#1E6E8A", water_end=64.0, hg_air=0.75, density_scale=ds)),
        ("vibrant_ultra:fog_mountains", "fogs/mountains_fog_settings.json", _make_fog("vibrant_ultra:fog_mountains", "#C2E0FA", air_start=0.76, vol_air_density=0.036, vol_air_zero_h=280.0, vol_air_max_h=104.0, hg_air=0.74, density_scale=ds)),
        ("vibrant_ultra:fog_swamp", "fogs/swamp_fog_settings.json", _make_fog("vibrant_ultra:fog_swamp", "#9EB49E", air_start=0.44, air_end=0.92, vol_air_density=0.095, vol_air_max_h=78.0, air_scatter=(0.046, 0.058, 0.044), air_absorb=(0.006, 0.004, 0.008), water_color="#486B4E", water_end=26.0, vol_water_density=0.22, water_scatter=(0.028, 0.046, 0.024), water_absorb=(0.14, 0.09, 0.16), hg_air=0.66, hg_water=0.52, density_scale=ds)),
        ("vibrant_ultra:fog_mangrove", "fogs/mangrove_fog_settings.json", _make_fog("vibrant_ultra:fog_mangrove", "#9ABAA8", air_start=0.48, air_end=0.94, vol_air_density=0.085, vol_air_max_h=80.0, air_scatter=(0.042, 0.060, 0.050), water_color="#3B7A68", water_end=34.0, vol_water_density=0.17, water_scatter=(0.022, 0.052, 0.040), water_absorb=(0.13, 0.065, 0.11), hg_air=0.70, hg_water=0.56, density_scale=ds)),
        ("vibrant_ultra:fog_dark_forest", "fogs/dark_forest_fog_settings.json", _make_fog("vibrant_ultra:fog_dark_forest", "#9BB8D4", air_start=0.58, vol_air_density=0.060, air_scatter=(0.040, 0.048, 0.062), hg_air=0.78, density_scale=ds)),
        ("vibrant_ultra:fog_pale_garden", "fogs/pale_garden_fog_settings.json", _make_fog("vibrant_ultra:fog_pale_garden", "#B2B8C2", air_start=0.42, air_end=0.88, vol_air_density=0.105, air_scatter=(0.054, 0.056, 0.060), air_absorb=(0.006, 0.006, 0.005), water_color="#5B707C", water_end=40.0, hg_air=0.62, density_scale=ds)),
        ("vibrant_ultra:fog_mushroom", "fogs/mushroom_fog_settings.json", _make_fog("vibrant_ultra:fog_mushroom", "#CFC4EE", air_start=0.66, vol_air_density=0.048, air_scatter=(0.058, 0.048, 0.072), water_color="#5668BA", water_end=66.0, hg_air=0.74, density_scale=ds)),
        ("vibrant_ultra:fog_caves", "fogs/caves_fog_settings.json", _make_fog("vibrant_ultra:fog_caves", "#9EC4DE", air_start=0.68, vol_air_density=0.045, vol_air_max_h=64.0, hg_air=0.68, density_scale=ds)),
        ("vibrant_ultra:fog_lush_caves", "fogs/lush_caves_fog_settings.json", _make_fog("vibrant_ultra:fog_lush_caves", "#ACE4D4", air_start=0.66, vol_air_density=0.052, vol_air_max_h=68.0, air_scatter=(0.044, 0.064, 0.056), water_color="#26B8AE", water_end=78.0, hg_air=0.75, density_scale=ds)),
        ("vibrant_ultra:fog_deep_dark", "fogs/deep_dark_fog_settings.json", _make_fog("vibrant_ultra:fog_deep_dark", "#142636", air_start=0.40, air_end=0.86, vol_air_density=0.088, vol_air_uniform=True, air_scatter=(0.012, 0.036, 0.048), air_absorb=(0.014, 0.008, 0.006), water_color="#12384C", water_end=45.0, hg_air=0.60, density_scale=ds)),
        # --- Oceans & Rivers ---
        ("vibrant_ultra:fog_ocean_warm", "fogs/ocean_warm_fog_settings.json", _make_fog("vibrant_ultra:fog_ocean_warm", "#B8ECFF", vol_air_density=0.026, water_color="#00C4E8", water_end=96.0, vol_water_density=0.042, water_scatter=(0.012, 0.068, 0.088), water_absorb=(0.065, 0.016, 0.010), hg_air=0.74, hg_water=0.72, density_scale=ds)),
        ("vibrant_ultra:fog_ocean_lukewarm", "fogs/ocean_lukewarm_fog_settings.json", _make_fog("vibrant_ultra:fog_ocean_lukewarm", "#B8E6FF", vol_air_density=0.028, water_color="#0E9CE8", water_end=86.0, vol_water_density=0.054, water_scatter=(0.014, 0.060, 0.090), water_absorb=(0.075, 0.022, 0.012), hg_water=0.68, density_scale=ds)),
        ("vibrant_ultra:fog_ocean_temperate", "fogs/ocean_temperate_fog_settings.json", _make_fog("vibrant_ultra:fog_ocean_temperate", "#B4DFFF", vol_air_density=0.030, water_color="#1678DB", water_end=74.0, vol_water_density=0.068, water_scatter=(0.015, 0.050, 0.088), water_absorb=(0.092, 0.030, 0.014), hg_water=0.66, density_scale=ds)),
        ("vibrant_ultra:fog_ocean_deep", "fogs/ocean_deep_fog_settings.json", _make_fog("vibrant_ultra:fog_ocean_deep", "#A8D4F8", vol_air_density=0.032, water_color="#1054B8", water_end=64.0, vol_water_density=0.082, water_scatter=(0.012, 0.040, 0.082), water_absorb=(0.115, 0.042, 0.018), hg_water=0.62, density_scale=ds)),
        ("vibrant_ultra:fog_ocean_cold", "fogs/ocean_cold_fog_settings.json", _make_fog("vibrant_ultra:fog_ocean_cold", "#B6D8EE", vol_air_density=0.036, water_color="#186094", water_end=60.0, vol_water_density=0.085, water_scatter=(0.016, 0.044, 0.072), water_absorb=(0.11, 0.046, 0.026), hg_water=0.60, density_scale=ds)),
        ("vibrant_ultra:fog_ocean_frozen", "fogs/ocean_frozen_fog_settings.json", _make_fog("vibrant_ultra:fog_ocean_frozen", "#C8E4F8", vol_air_density=0.042, water_color="#1B6FA8", water_end=58.0, vol_water_density=0.080, water_scatter=(0.018, 0.052, 0.080), water_absorb=(0.10, 0.040, 0.022), hg_water=0.62, density_scale=ds)),
        ("vibrant_ultra:fog_river", "fogs/river_fog_settings.json", _make_fog("vibrant_ultra:fog_river", "#BEE4FF", vol_air_density=0.028, water_color="#1FA2E0", water_end=84.0, vol_water_density=0.052, water_scatter=(0.015, 0.060, 0.086), water_absorb=(0.078, 0.024, 0.014), hg_water=0.68, density_scale=ds)),
        # --- Nether Dimension Fogs ---
        ("vibrant_ultra:fog_nether_wastes", "fogs/nether_wastes_fog_settings.json", _make_fog("vibrant_ultra:fog_nether_wastes", "#4A120C", air_start=0.14, air_end=0.88, vol_air_density=0.125, vol_air_uniform=True, air_scatter=(0.078, 0.024, 0.012), air_absorb=(0.010, 0.024, 0.028), hg_air=0.58, density_scale=ds)),
        ("vibrant_ultra:fog_nether_crimson", "fogs/nether_crimson_fog_settings.json", _make_fog("vibrant_ultra:fog_nether_crimson", "#5C101C", air_start=0.12, air_end=0.84, vol_air_density=0.145, vol_air_uniform=True, air_scatter=(0.088, 0.018, 0.024), air_absorb=(0.008, 0.026, 0.022), hg_air=0.62, density_scale=ds)),
        ("vibrant_ultra:fog_nether_warped", "fogs/nether_warped_fog_settings.json", _make_fog("vibrant_ultra:fog_nether_warped", "#12384A", air_start=0.15, air_end=0.90, vol_air_density=0.130, vol_air_uniform=True, air_scatter=(0.018, 0.068, 0.082), air_absorb=(0.024, 0.008, 0.006), hg_air=0.64, density_scale=ds)),
        ("vibrant_ultra:fog_nether_soulsand", "fogs/nether_soulsand_fog_settings.json", _make_fog("vibrant_ultra:fog_nether_soulsand", "#183A4E", air_start=0.12, air_end=0.85, vol_air_density=0.140, vol_air_uniform=True, air_scatter=(0.024, 0.060, 0.084), air_absorb=(0.020, 0.010, 0.006), hg_air=0.62, density_scale=ds)),
        ("vibrant_ultra:fog_nether_basalt", "fogs/nether_basalt_fog_settings.json", _make_fog("vibrant_ultra:fog_nether_basalt", "#38323E", air_start=0.10, air_end=0.80, vol_air_density=0.155, vol_air_uniform=True, air_scatter=(0.052, 0.046, 0.056), air_absorb=(0.016, 0.016, 0.014), hg_air=0.52, density_scale=ds)),
        # --- The End Dimension Fog ---
        ("vibrant_ultra:fog_the_end", "fogs/the_end_fog_settings.json", _make_fog("vibrant_ultra:fog_the_end", "#1B1230", air_start=0.22, air_end=0.96, vol_air_density=0.072, vol_air_uniform=True, air_scatter=(0.044, 0.022, 0.078), air_absorb=(0.012, 0.018, 0.006), water_color="#5C44A8", water_end=64.0, hg_air=0.66, density_scale=ds)),
    ]
    return {ident: (rel, data) for ident, rel, data in items}


# ---------- 7. Visual Profile -> VV Identifiers Mapping (All 34 Profiles) ----------

PROFILE_BINDINGS: Dict[str, Dict[str, Any]] = {
    "overworld_temperate": {
        "fog": "vibrant_ultra:fog_default",
        "atmosphere": "vibrant_ultra:default_atmospherics",
        "lighting": "vibrant_ultra:default_lighting",
        "color_grading": "vibrant_ultra:default_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#2892E8", "surface_opacity": 0.56},
    },
    "overworld_forest": {
        "fog": "vibrant_ultra:fog_forest",
        "atmosphere": "vibrant_ultra:forest_atmospherics",
        "lighting": "vibrant_ultra:default_lighting",
        "color_grading": "vibrant_ultra:lush_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#2490E0", "surface_opacity": 0.56},
    },
    "overworld_meadow": {
        "fog": "vibrant_ultra:fog_meadow",
        "atmosphere": "vibrant_ultra:forest_atmospherics",
        "lighting": "vibrant_ultra:default_lighting",
        "color_grading": "vibrant_ultra:lush_color_grading",
        "water": "vibrant_ultra:clear_water",
        "water_appearance": {"surface_color": "#2AA4F0", "surface_opacity": 0.52},
    },
    "overworld_jungle": {
        "fog": "vibrant_ultra:fog_jungle",
        "atmosphere": "vibrant_ultra:jungle_atmospherics",
        "lighting": "vibrant_ultra:jungle_lighting",
        "color_grading": "vibrant_ultra:lush_color_grading",
        "water": "vibrant_ultra:clear_water",
        "water_appearance": {"surface_color": "#14B4C8", "surface_opacity": 0.52},
    },
    "overworld_cherry_grove": {
        "fog": "vibrant_ultra:fog_cherry_grove",
        "atmosphere": "vibrant_ultra:cherry_grove_atmospherics",
        "lighting": "vibrant_ultra:cherry_grove_lighting",
        "color_grading": "vibrant_ultra:cherry_grove_color_grading",
        "water": "vibrant_ultra:clear_water",
        "water_appearance": {"surface_color": "#48B2F5", "surface_opacity": 0.52},
    },
    "overworld_desert": {
        "fog": "vibrant_ultra:fog_desert",
        "atmosphere": "vibrant_ultra:desert_atmospherics",
        "lighting": "vibrant_ultra:warm_lighting",
        "color_grading": "vibrant_ultra:warm_color_grading",
        "water": "vibrant_ultra:river_water",
        "water_appearance": {"surface_color": "#22A6CE", "surface_opacity": 0.55},
    },
    "overworld_badlands": {
        "fog": "vibrant_ultra:fog_badlands",
        "atmosphere": "vibrant_ultra:badlands_atmospherics",
        "lighting": "vibrant_ultra:warm_lighting",
        "color_grading": "vibrant_ultra:warm_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#3C8DA6", "surface_opacity": 0.60},
    },
    "overworld_savanna": {
        "fog": "vibrant_ultra:fog_savanna",
        "atmosphere": "vibrant_ultra:savanna_atmospherics",
        "lighting": "vibrant_ultra:warm_lighting",
        "color_grading": "vibrant_ultra:warm_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#2892C8", "surface_opacity": 0.58},
    },
    "overworld_snowy": {
        "fog": "vibrant_ultra:fog_snowy",
        "atmosphere": "vibrant_ultra:snowy_atmospherics",
        "lighting": "vibrant_ultra:snowy_lighting",
        "color_grading": "vibrant_ultra:cool_color_grading",
        "water": "vibrant_ultra:frozen_ocean_water",
        "water_appearance": {"surface_color": "#2072B8", "surface_opacity": 0.62},
    },
    "overworld_ice_spikes": {
        "fog": "vibrant_ultra:fog_ice_spikes",
        "atmosphere": "vibrant_ultra:ice_spikes_atmospherics",
        "lighting": "vibrant_ultra:snowy_lighting",
        "color_grading": "vibrant_ultra:cool_color_grading",
        "water": "vibrant_ultra:frozen_ocean_water",
        "water_appearance": {"surface_color": "#1A7EC8", "surface_opacity": 0.60},
    },
    "overworld_taiga": {
        "fog": "vibrant_ultra:fog_taiga",
        "atmosphere": "vibrant_ultra:snowy_atmospherics",
        "lighting": "vibrant_ultra:default_lighting",
        "color_grading": "vibrant_ultra:cool_color_grading",
        "water": "vibrant_ultra:cold_ocean_water",
        "water_appearance": {"surface_color": "#227494", "surface_opacity": 0.60},
    },
    "overworld_mountains": {
        "fog": "vibrant_ultra:fog_mountains",
        "atmosphere": "vibrant_ultra:default_atmospherics",
        "lighting": "vibrant_ultra:default_lighting",
        "color_grading": "vibrant_ultra:cool_color_grading",
        "water": "vibrant_ultra:river_water",
        "water_appearance": {"surface_color": "#1E88D4", "surface_opacity": 0.56},
    },
    "overworld_swamp": {
        "fog": "vibrant_ultra:fog_swamp",
        "atmosphere": "vibrant_ultra:swamp_atmospherics",
        "lighting": "vibrant_ultra:swamp_lighting",
        "color_grading": "vibrant_ultra:swamp_color_grading",
        "water": "vibrant_ultra:swamp_water",
        "water_appearance": {"surface_color": "#4E6E52", "surface_opacity": 0.72},
    },
    "overworld_mangrove_swamp": {
        "fog": "vibrant_ultra:fog_mangrove",
        "atmosphere": "vibrant_ultra:mangrove_atmospherics",
        "lighting": "vibrant_ultra:swamp_lighting",
        "color_grading": "vibrant_ultra:swamp_color_grading",
        "water": "vibrant_ultra:mangrove_water",
        "water_appearance": {"surface_color": "#388472", "surface_opacity": 0.68},
    },
    "overworld_dark_forest": {
        "fog": "vibrant_ultra:fog_dark_forest",
        "atmosphere": "vibrant_ultra:dark_forest_atmospherics",
        "lighting": "vibrant_ultra:dark_forest_lighting",
        "color_grading": "vibrant_ultra:lush_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#2270A8", "surface_opacity": 0.62},
    },
    "overworld_pale_garden": {
        "fog": "vibrant_ultra:fog_pale_garden",
        "atmosphere": "vibrant_ultra:pale_garden_atmospherics",
        "lighting": "vibrant_ultra:pale_garden_lighting",
        "color_grading": "vibrant_ultra:pale_garden_color_grading",
        "water": "vibrant_ultra:cold_ocean_water",
        "water_appearance": {"surface_color": "#5E7682", "surface_opacity": 0.66},
    },
    "overworld_mushroom": {
        "fog": "vibrant_ultra:fog_mushroom",
        "atmosphere": "vibrant_ultra:mushroom_atmospherics",
        "lighting": "vibrant_ultra:cherry_grove_lighting",
        "color_grading": "vibrant_ultra:cherry_grove_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#5870C8", "surface_opacity": 0.58},
    },
    "overworld_caves": {
        "fog": "vibrant_ultra:fog_caves",
        "atmosphere": "vibrant_ultra:default_atmospherics",
        "lighting": "vibrant_ultra:default_lighting",
        "color_grading": "vibrant_ultra:default_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#268CE0", "surface_opacity": 0.58},
    },
    "overworld_lush_caves": {
        "fog": "vibrant_ultra:fog_lush_caves",
        "atmosphere": "vibrant_ultra:jungle_atmospherics",
        "lighting": "vibrant_ultra:jungle_lighting",
        "color_grading": "vibrant_ultra:lush_color_grading",
        "water": "vibrant_ultra:clear_water",
        "water_appearance": {"surface_color": "#1EBCC0", "surface_opacity": 0.52},
    },
    "overworld_deep_dark": {
        "fog": "vibrant_ultra:fog_deep_dark",
        "atmosphere": "vibrant_ultra:deep_dark_atmospherics",
        "lighting": "vibrant_ultra:deep_dark_lighting",
        "color_grading": "vibrant_ultra:deep_dark_color_grading",
        "water": "vibrant_ultra:cold_ocean_water",
        "water_appearance": {"surface_color": "#14425E", "surface_opacity": 0.68},
    },
    "overworld_beach": {
        "fog": "vibrant_ultra:fog_ocean_lukewarm",
        "atmosphere": "vibrant_ultra:ocean_atmospherics",
        "lighting": "vibrant_ultra:ocean_lighting",
        "color_grading": "vibrant_ultra:ocean_color_grading",
        "water": "vibrant_ultra:river_water",
        "water_appearance": {"surface_color": "#14B2EA", "surface_opacity": 0.50},
    },
    "overworld_river": {
        "fog": "vibrant_ultra:fog_river",
        "atmosphere": "vibrant_ultra:default_atmospherics",
        "lighting": "vibrant_ultra:ocean_lighting",
        "color_grading": "vibrant_ultra:ocean_color_grading",
        "water": "vibrant_ultra:river_water",
        "water_appearance": {"surface_color": "#1CA4E6", "surface_opacity": 0.52},
    },
    # --- Oceans ---
    "ocean_warm": {
        "fog": "vibrant_ultra:fog_ocean_warm",
        "atmosphere": "vibrant_ultra:ocean_atmospherics",
        "lighting": "vibrant_ultra:ocean_lighting",
        "color_grading": "vibrant_ultra:ocean_color_grading",
        "water": "vibrant_ultra:warm_ocean_water",
        "water_appearance": {"surface_color": "#02C8EE", "surface_opacity": 0.46},
    },
    "ocean_lukewarm": {
        "fog": "vibrant_ultra:fog_ocean_lukewarm",
        "atmosphere": "vibrant_ultra:ocean_atmospherics",
        "lighting": "vibrant_ultra:ocean_lighting",
        "color_grading": "vibrant_ultra:ocean_color_grading",
        "water": "vibrant_ultra:lukewarm_ocean_water",
        "water_appearance": {"surface_color": "#0EA2EC", "surface_opacity": 0.50},
    },
    "ocean_temperate": {
        "fog": "vibrant_ultra:fog_ocean_temperate",
        "atmosphere": "vibrant_ultra:ocean_atmospherics",
        "lighting": "vibrant_ultra:ocean_lighting",
        "color_grading": "vibrant_ultra:ocean_color_grading",
        "water": "vibrant_ultra:temperate_ocean_water",
        "water_appearance": {"surface_color": "#167CE0", "surface_opacity": 0.56},
    },
    "ocean_deep": {
        "fog": "vibrant_ultra:fog_ocean_deep",
        "atmosphere": "vibrant_ultra:ocean_atmospherics",
        "lighting": "vibrant_ultra:ocean_lighting",
        "color_grading": "vibrant_ultra:ocean_color_grading",
        "water": "vibrant_ultra:deep_ocean_water",
        "water_appearance": {"surface_color": "#1258C4", "surface_opacity": 0.62},
    },
    "ocean_cold": {
        "fog": "vibrant_ultra:fog_ocean_cold",
        "atmosphere": "vibrant_ultra:snowy_atmospherics",
        "lighting": "vibrant_ultra:snowy_lighting",
        "color_grading": "vibrant_ultra:cool_color_grading",
        "water": "vibrant_ultra:cold_ocean_water",
        "water_appearance": {"surface_color": "#1A669E", "surface_opacity": 0.62},
    },
    "ocean_frozen": {
        "fog": "vibrant_ultra:fog_ocean_frozen",
        "atmosphere": "vibrant_ultra:ice_spikes_atmospherics",
        "lighting": "vibrant_ultra:snowy_lighting",
        "color_grading": "vibrant_ultra:cool_color_grading",
        "water": "vibrant_ultra:frozen_ocean_water",
        "water_appearance": {"surface_color": "#1E78B6", "surface_opacity": 0.60},
    },
    # --- Nether ---
    "nether_wastes": {
        "fog": "vibrant_ultra:fog_nether_wastes",
        "atmosphere": "vibrant_ultra:nether_wastes_atmospherics",
        "lighting": "vibrant_ultra:nether_lighting",
        "color_grading": "vibrant_ultra:nether_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#905957", "surface_opacity": 0.70},
    },
    "nether_crimson": {
        "fog": "vibrant_ultra:fog_nether_crimson",
        "atmosphere": "vibrant_ultra:nether_crimson_atmospherics",
        "lighting": "vibrant_ultra:nether_lighting",
        "color_grading": "vibrant_ultra:nether_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#905957", "surface_opacity": 0.70},
    },
    "nether_warped": {
        "fog": "vibrant_ultra:fog_nether_warped",
        "atmosphere": "vibrant_ultra:nether_warped_atmospherics",
        "lighting": "vibrant_ultra:nether_warped_lighting",
        "color_grading": "vibrant_ultra:nether_warped_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#4C8C96", "surface_opacity": 0.66},
    },
    "nether_soulsand": {
        "fog": "vibrant_ultra:fog_nether_soulsand",
        "atmosphere": "vibrant_ultra:nether_soulsand_atmospherics",
        "lighting": "vibrant_ultra:nether_soulsand_lighting",
        "color_grading": "vibrant_ultra:nether_warped_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#4A7C96", "surface_opacity": 0.68},
    },
    "nether_basalt": {
        "fog": "vibrant_ultra:fog_nether_basalt",
        "atmosphere": "vibrant_ultra:nether_basalt_atmospherics",
        "lighting": "vibrant_ultra:nether_lighting",
        "color_grading": "vibrant_ultra:nether_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#685E6C", "surface_opacity": 0.72},
    },
    # --- The End ---
    "the_end": {
        "fog": "vibrant_ultra:fog_the_end",
        "atmosphere": "vibrant_ultra:end_atmospherics",
        "lighting": "vibrant_ultra:end_lighting",
        "color_grading": "vibrant_ultra:end_color_grading",
        "water": "vibrant_ultra:default_water",
        "water_appearance": {"surface_color": "#624EA8", "surface_opacity": 0.65},
    },
}


# ---------- 8. Master Generation Entrypoint ----------

def generate_all_vv_configs(pack_root: Path = PACK_ROOT) -> Dict[str, int]:
    """Generate manifest, all Vibrant Visuals JSONs, all 90 client biomes, and subpack overrides."""
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    eb = inv["workers"]["environment_and_biomes"]
    biomes_list: List[Dict[str, Any]] = eb["biomes"]

    # 1. Root manifest + global PBR + shadows + local_lighting + textures_list
    _write_json(pack_root / "manifest.json", build_manifest())
    _write_json(pack_root / "pbr" / "global.json", build_pbr_global())
    _write_json(pack_root / "shadows" / "global.json", build_shadows_global())
    _write_json(pack_root / "local_lighting" / "local_lighting.json", build_local_lighting())
    _write_json(pack_root / "textures" / "textures_list.json", ["textures/environment/water_caustics"])

    # 2. Root Vibrant Visuals profile JSONs
    atmos = build_all_atmospherics()
    lights = build_all_lighting()
    grades = build_all_color_grading()
    waters = build_all_water(octaves_override=20)
    fogs = build_all_fogs(density_scale=1.0)

    for mapping in (atmos, lights, grades, waters, fogs):
        for _, (rel, payload) in mapping.items():
            _write_json(pack_root / rel, payload)

    # 3. Verify 100% identifier resolution across all 34 visual profiles
    for prof_name, bind in PROFILE_BINDINGS.items():
        assert bind["fog"] in fogs, f"Missing fog {bind['fog']} for {prof_name}"
        assert bind["atmosphere"] in atmos, f"Missing atmo {bind['atmosphere']} for {prof_name}"
        assert bind["lighting"] in lights, f"Missing lighting {bind['lighting']} for {prof_name}"
        assert bind["color_grading"] in grades, f"Missing grading {bind['color_grading']} for {prof_name}"
        assert bind["water"] in waters, f"Missing water {bind['water']} for {prof_name}"

    # 4. Write all 90 biomes/*.client_biome.json preserving vanilla sounds/music/foliage/grass/etc.
    biome_count = 0
    seen_profiles: Set[str] = set()
    for b in biomes_list:
        prof = b["visual_profile"]
        if prof not in PROFILE_BINDINGS:
            raise KeyError(f"Unmapped visual_profile {prof!r} on biome {b['identifier']}")
        seen_profiles.add(prof)
        bind = PROFILE_BINDINGS[prof]

        components: Dict[str, Any] = {
            "minecraft:fog_appearance": {"fog_identifier": bind["fog"]},
            "minecraft:water_appearance": copy.deepcopy(bind["water_appearance"]),
            "minecraft:atmosphere_identifier": {"atmosphere_identifier": bind["atmosphere"]},
            "minecraft:color_grading_identifier": {"color_grading_identifier": bind["color_grading"]},
            "minecraft:lighting_identifier": {"lighting_identifier": bind["lighting"]},
            "minecraft:water_identifier": {"water_identifier": bind["water"]},
        }
        # Preserve all vanilla non-VV components (ambient_sounds, biome_music, foliage, grass, precipitation, sky_color)
        for comp_key, comp_val in b.get("preserve_vanilla_components", {}).items():
            components[comp_key] = copy.deepcopy(comp_val)

        doc = {
            "format_version": "1.21.120",
            "minecraft:client_biome": {
                "description": {"identifier": b["identifier"]},
                "components": components,
            },
        }
        _write_json(pack_root / b["file"], doc)
        biome_count += 1

    # 5. Per-Subpack Vibrant Visuals Overrides (ultra / vibrant / performance)
    # Note: subpacks/ultra/ ONLY overrides VV JSONs (zero texture duplication!)
    subpack_tuning = {
        "ultra": {"water_octaves": 24, "fog_density_scale": 1.15},
        "vibrant": {"water_octaves": 14, "fog_density_scale": 1.00},
        "performance": {"water_octaves": 6, "fog_density_scale": 0.55},
    }
    for sp_name, tune in subpack_tuning.items():
        sp_root = pack_root / "subpacks" / sp_name
        _write_json(sp_root / "shadows" / "global.json", build_shadows_global())
        for _, (rel, payload) in build_all_water(octaves_override=tune["water_octaves"]).items():
            _write_json(sp_root / rel, payload)
        for _, (rel, payload) in build_all_fogs(density_scale=tune["fog_density_scale"]).items():
            _write_json(sp_root / rel, payload)

    counts = {
        "atmospherics": len(atmos),
        "lighting": len(lights),
        "color_grading": len(grades),
        "water": len(waters),
        "fogs": len(fogs),
        "client_biomes": biome_count,
        "visual_profiles_covered": len(seen_profiles),
    }
    print(f"[vv_configs] Generated VV configs & {biome_count} client biomes across {len(seen_profiles)} profiles: {counts}")
    return counts


if __name__ == "__main__":
    generate_all_vv_configs()
