"""
build_cinematic_golden.py - Builds VibrantUltra_Cinematic_Golden_Edition.mcpack:
Surgically tuned from real Android in-game testing to match the warm, golden-hour
cinematic shader aesthetic:
  - FIXES choppy zebra-striped water -> silky, glassy fine ocean ripples (depth 0.13-0.18,
    freq 3.0-3.4, shape 1.06) that create a shimmering vertical golden sun-reflection ribbon!
  - FIXES blurry Android RenderDragon 1024x atlas crushing -> uncrushed native 64x Full PBR
    (default) + 128x Full PBR (flagship) + 32x Lite (budget), with boosted tactile pixel-mosaic
    contrast, strong sculpted DirectX -Y normal maps, and grazing specular sheen on grass/moss/stone!
  - FIXES flat washed-out midday lighting -> ACES filmic tone mapping, warm 5200-5500K golden
    color grading, deep dramatic canopy shadows (sky.intensity 0.34-0.42), 22-deg angled sunlight,
    extended golden sunrise/sunset Mie glow, and golden volumetric god-rays (henyey_greenstein_g 0.78)!
  - FIXES missing clouds & small sun -> proper 256x256 billowing cumulus clouds.png + radiant
    pixel-craft blazing golden sun_vv.png & sun.png!
  - BOOSTS cozy warm campfire, lantern, torch & glow-berry point lights + fiery orange-gold
    emissive MER (emissive.desaturation: 0.02) + sunlit leaf subsurface scattering!
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from generator.core.noise import fbm, domain_warp_fbm, normalize01, smoothstep
from generator.core.pbr import _resize_array, height_to_normal, renormalize_normal

PROJECT_ROOT = Path("/home/antigravity/vibrant_ultra_pack")
PACK_ROOT = PROJECT_ROOT / "pack"
DIST_DIR = PROJECT_ROOT / "dist"
STAGE_ROOT = PROJECT_ROOT / "cinematic_golden_stage"

# Unique RFC-4122 Version 4 UUIDs for Cinematic Golden Edition
GOLD_HEADER_UUID = "e4b91c52-8d3a-4f67-9a1e-5c2d8f4a7b90"
GOLD_MODULE_UUID = "2a7c4e89-6b15-4d32-8f90-1e4a7c6b3d28"

_ALREADY_COMPRESSED = {".png", ".jpg", ".jpeg", ".webp", ".zip", ".mcpack"}


# ---------------------------------------------------------------------------
# 1. Bespoke Hero Visual Upgrades (Sun, Clouds, Tactile Grass/Moss/Fire/Lantern)
# ---------------------------------------------------------------------------

def _make_radiant_golden_sun(size: int = 256) -> Image.Image:
    """Blazing pixel-crafted Minecraft sun disc with warm golden-amber corona (matches Image 2)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = (size - 1) * 0.5
    dx = (xx - cx) / (size * 0.5)
    dy = (yy - cx) / (size * 0.5)
    r = np.sqrt(dx * dx + dy * dy)

    # Subtle stepped pixel-ring core (quantized on a 32x32 grid for authentic Minecraft sunlit disc!)
    grid = 32.0
    qx = (np.floor((xx / size) * grid) + 0.5) / grid * 2.0 - 1.0
    qy = (np.floor((yy / size) * grid) + 0.5) / grid * 2.0 - 1.0
    qr = np.sqrt(qx * qx + qy * qy)

    # Crisp radiant pixelated sun disc (radius ~0.34) + soft fiery golden corona out to 0.98
    disc = np.clip((0.36 - qr) / 0.06, 0.0, 1.0)
    inner_glow = np.exp(-np.power(r / 0.42, 2.2))
    outer_corona = np.exp(-np.power(r / 0.72, 1.8)) * 0.55

    # Warm white-gold center -> golden amber halo
    rr = np.clip(disc * 1.0 + inner_glow * 1.0 + outer_corona * 1.0, 0.0, 1.0)
    gg = np.clip(disc * 0.99 + inner_glow * 0.86 + outer_corona * 0.62, 0.0, 1.0)
    bb = np.clip(disc * 0.92 + inner_glow * 0.52 + outer_corona * 0.20, 0.0, 1.0)
    aa = np.clip(disc * 1.0 + inner_glow * 0.85 + outer_corona * 0.55, 0.0, 1.0)
    # Feather edge cleanly to 0 at border so no square box artifact ever appears
    edge_fade = np.clip((0.98 - r) / 0.14, 0.0, 1.0)
    aa *= edge_fade

    rgba = np.stack([rr, gg, bb, aa], axis=-1)
    return Image.fromarray((np.clip(rgba, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGBA")


def _make_billowing_clouds_256() -> Image.Image:
    """
    Proper 256x256 Bedrock clouds.png with solid cumulus cloud silhouettes (A=255)
    and clean transparent sky gaps (A=0) so Minecraft's cloud layer renders lush
    sunlit cloud formations that catch golden sunset scattering!
    """
    w = h = 256
    base = domain_warp_fbm((h, w), period=5, octaves=4, warp_period=3, warp_amp=0.14, seed=7741)
    detail = fbm((h, w), period=12, octaves=3, seed=7742)
    cloud_field = normalize01(base * 0.78 + detail * 0.22)

    # Create natural broken cumulus sky (~42% cloud coverage, soft sculpted edges, solid A=255 cores)
    alpha_f = smoothstep(0.49, 0.60, cloud_field)
    # Bedrock 3D clouds threshold alpha cleanly; boost cores to crisp 255 while keeping gentle wisps
    alpha_u8 = np.where(alpha_f > 0.35, 255, np.where(alpha_f > 0.12, (alpha_f * 240).astype(np.uint8), 0)).astype(np.uint8)

    # Bright warm-white tops with subtle cloud underside volume shading (RGB stays high so VV tints sunset gold!)
    shade = 236.0 + 19.0 * smoothstep(0.55, 0.88, cloud_field)
    rgb = np.stack([shade, shade * 0.995, shade * 0.985], axis=-1).clip(0, 255).astype(np.uint8)
    rgba = np.concatenate([rgb, alpha_u8[:, :, None]], axis=-1)
    return Image.fromarray(rgba, mode="RGBA")


def _enhance_tactile_block_albedo(arr: np.ndarray, filename: str) -> np.ndarray:
    """
    Give key outdoor terrain blocks (grass, dirt, stone, cobble, moss, wood, leaves)
    Image-2-style crisp tactile pixel-mosaic contrast & depth so they look razor-sharp
    at 64x64 / 128x128 and NEVER look like flat blurry plastic!
    """
    h, w = arr.shape[:2]
    stem = Path(filename).stem.lower()
    rgb = arr[:, :, :3].astype(np.float32)
    alpha = arr[:, :, 3:4] if (arr.ndim == 3 and arr.shape[2] == 4) else None

    if stem in ("grass_top", "grass_carried"):
        # Add crisp 16x16 tactile micro-pixel tuft mosaic + rich luminance contrast (strictly grayscale for grass_top!)
        cell = max(2, w // 16)
        gy, gx = np.mgrid[0:h, 0:w]
        rng = np.random.default_rng(102401)
        tile_var = rng.uniform(-22.0, 22.0, size=(16, 16)).astype(np.float32)
        mosaic = tile_var[(gy // cell) % 16, (gx // cell) % 16]
        fine = (fbm((h, w), period=16, octaves=3, seed=4091) - 0.5) * 44.0
        # Stretch existing contrast + inject crisp mosaic & blade detail
        mean_l = rgb.mean(axis=(0, 1), keepdims=True)
        rgb = mean_l + (rgb - mean_l) * 1.95 + (mosaic * 0.55 + fine * 0.65)[:, :, None]
        if stem == "grass_top":
            # Enforce strict neutral grayscale for Bedrock biome tinting!
            luma = np.clip(rgb.mean(axis=2, keepdims=True), 75.0, 228.0)
            rgb = np.repeat(luma, 3, axis=2)
        else:
            rgb = np.clip(rgb, 20.0, 245.0)
    elif stem in ("grass_side", "grass_side_snowed"):
        # Crisp contrast on both dirt & grass overhang (preserving binary alpha overlay cleanly!)
        mean_l = rgb.mean(axis=(0, 1), keepdims=True)
        rgb = np.clip(mean_l + (rgb - mean_l) * 1.35, 10.0, 245.0)
        if stem == "grass_side" and alpha is not None:
            # Keep alpha==255 grass lip strictly neutral grayscale!
            lip = alpha[:, :, 0] > 128
            luma = np.clip(rgb[:, :, :3].mean(axis=2), 80.0, 225.0)
            for c in range(3):
                rgb[:, :, c] = np.where(lip, luma, rgb[:, :, c])
    elif any(k in stem for k in ("cobblestone", "stonebrick", "dirt", "planks", "log_", "bricks", "deepslate", "moss", "gravel", "sand")):
        # Subtle crisp local contrast punch (1.20x) so sunlight & shadows sculpt every block clearly
        mean_c = rgb.mean(axis=(0, 1), keepdims=True)
        rgb = np.clip(mean_c + (rgb - mean_c) * 1.22, 6.0, 250.0)

    out_rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    if alpha is not None:
        return np.concatenate([out_rgb, alpha], axis=-1)
    return out_rgb


def _boost_normal_relief(norm_u8: np.ndarray, boost: float = 1.45) -> np.ndarray:
    """Amplify DirectX -Y tangent-space normal XY slopes for crisp sunlit grazing relief (Image 2 look)."""
    nf = (norm_u8.astype(np.float32) - 128.0) / 127.0
    nx = nf[:, :, 0] * boost
    ny = nf[:, :, 1] * boost
    nz = np.maximum(nf[:, :, 2], 0.15)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    out = np.empty_like(norm_u8)
    out[:, :, 0] = np.clip(np.round(nx * inv_len * 127.0 + 128.0), 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(np.round(ny * inv_len * 127.0 + 128.0), 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(np.round(nz * inv_len * 127.0 + 128.0), 128, 255).astype(np.uint8)
    return out


def _enhance_cinematic_mer(mer_u8: np.ndarray, filename: str) -> np.ndarray:
    """
    Tune MER/MERS maps for rich golden-hour specular glints on grass/moss/stone,
    vivid glowing lanterns/campfires/torches/fire, and lush sunlit SSS on foliage!
    """
    stem = Path(filename).stem.lower()
    out = mer_u8.copy()

    # 1. Fiery warm emissive boost on campfires, lanterns, torches, fire, glow berries, glowstone
    if any(k in stem for k in ("campfire", "fire_0", "fire_1", "lantern", "torch", "glowstone", "shroomlight", "froglight", "sea_lantern", "cave_vines", "jack_o_lantern", "pumpkin_face_on")):
        em = out[:, :, 1].astype(np.float32)
        out[:, :, 1] = np.where(em > 25, np.clip(em * 1.35 + 35.0, 0, 255), em).astype(np.uint8)

    # 2. Grazing sunlit dew/sheen on outdoor grass, moss, stone, cobble, leaves, planks (makes golden sunset skim across ground like Image 2!)
    elif any(k in stem for k in ("grass_top", "grass_side", "moss", "cobblestone", "stonebrick", "dirt", "planks", "water")):
        r = out[:, :, 2].astype(np.float32)
        # Gently polish roughness down ~20-28% so low golden sun catches micro-facets without turning plastic
        out[:, :, 2] = np.clip(r * 0.74, 48.0, 230.0).astype(np.uint8)

    # 3. Sunlit subsurface glow through leaves & flowers (backlit green-gold foliage arch in Image 2!)
    if out.ndim == 3 and out.shape[2] == 4 and any(k in stem for k in ("leaves", "flower", "poppy", "dandelion", "fern", "grass", "azalea", "vine", "moss", "petal")):
        s = out[:, :, 3].astype(np.float32)
        m = out[:, :, 0]
        # Respect Bedrock M/S mutex: only boost S where M==0
        boosted_s = np.clip(s * 1.35 + 24.0, 0, 220).astype(np.uint8)
        out[:, :, 3] = np.where(m == 0, boosted_s, out[:, :, 3])

    return out


# ---------------------------------------------------------------------------
# 2. Cinematic Golden-Hour Vibrant Visuals Shader Re-Engineering
# ---------------------------------------------------------------------------

def _reengineer_water_json(raw: dict, octaves: int) -> dict:
    """
    FIX Screenshot 1's choppy pink/blue zebra waves -> Image 2's silky, calm, glassy
    horizontal ocean ripples that create a continuous blazing golden sun-reflection path!
    """
    d = json.loads(json.dumps(raw))
    ws = d.get("minecraft:water_settings", {})
    ident = ws.get("description", {}).get("identifier", "")

    # Calm glassy fine ripples: low wave depth (0.12-0.17), higher frequency (2.8-3.6), smooth sine shape (1.06)!
    is_deep = "deep" in ident or "ocean" in ident
    is_swamp = "swamp" in ident or "murk" in ident
    ws["waves"] = {
        "enabled": True,
        "depth": 0.17 if is_deep else (0.10 if is_swamp else 0.14),
        "direction_increment": 62.0,
        "frequency": 2.9 if is_deep else 3.4,
        "frequency_scaling": 1.24,
        "mix": 0.44,
        "octaves": octaves,
        "pull": 0.10,
        "shape": 1.07,
        "speed": 0.85 if is_deep else 0.72,
        "speed_scaling": 1.06,
    }
    # Clean reflective optical water clarity (crystal clear lakes & golden-mirror oceans)
    pc = ws.get("particle_concentrations", {})
    if isinstance(pc, dict) and not is_swamp:
        pc["cdom"] = round(min(float(pc.get("cdom", 0.12)), 0.18), 3)
        pc["chlorophyll"] = round(min(float(pc.get("chlorophyll", 0.10)), 0.16), 3)
        pc["suspended_sediment"] = round(min(float(pc.get("suspended_sediment", 0.06)), 0.08), 3)

    # Crisp subtle caustics (not overpowering surface reflections)
    ca = ws.get("caustics", {})
    if isinstance(ca, dict):
        ca["enabled"] = True
        ca["frame_length"] = 0.07
        ca["power"] = 2
        ca["scale"] = 0.65
        ca["texture"] = "textures/environment/water_caustics"
    return d


def _reengineer_atmospherics_json(raw: dict) -> dict:
    """
    Transform cool pale midday sky into rich cinematic warm sapphire day +
    extended blazing peach-gold sunrise/sunset Mie horizon (Image 2 sky!).
    Preserves Nether & End dimension atmospheres!
    """
    d = json.loads(json.dumps(raw))
    a = d.get("minecraft:atmosphere_settings", {})
    ident = a.get("description", {}).get("identifier", "")
    if any(k in ident for k in ("nether", "crimson", "warped", "soulsand", "basalt", "end")):
        return d

    # Strong golden Mie solar scatter & wide warm sunset glow
    a["horizon_blend_stops"] = {
        "min": {"0.0": 0.0, "1.0": 0.0},
        "start": {
            "0.0": 0.70,
            "0.15": 0.52,
            "0.22": 0.36,
            "0.26": 0.28,
            "0.34": 0.24,
            "0.50": 0.25,
            "0.68": 0.26,
            "0.74": 0.32,
            "0.80": 0.48,
            "0.88": 0.66,
            "1.0": 0.70,
        },
        "mie_start": {
            "0.0": 0.55,
            "0.16": 0.92,
            "0.25": 1.0,
            "0.75": 1.0,
            "0.84": 0.92,
            "1.0": 0.55,
        },
        "max": {"0.0": 0.28, "1.0": 0.28},
    }
    a["rayleigh_strength"] = {
        "0.0": 8.5,
        "0.16": 6.5,
        "0.25": 4.2,
        "0.50": 3.5,
        "0.75": 4.2,
        "0.84": 6.5,
        "1.0": 8.5,
    }
    a["sun_mie_strength"] = {
        "0.0": 0.28,
        "0.14": 0.75,
        "0.21": 1.75,
        "0.25": 2.35,
        "0.30": 0.85,
        "0.35": 0.0,
        "0.65": 0.0,
        "0.70": 0.85,
        "0.75": 2.25,
        "0.80": 1.55,
        "0.88": 0.55,
        "1.0": 0.28,
    }
    a["moon_mie_strength"] = {
        "0.0": 0.0,
        "0.32": 0.30,
        "0.50": 0.45,
        "0.68": 0.30,
        "1.0": 0.0,
    }
    a["sun_glare_shape"] = {
        "0.0": 0.04,
        "0.16": 0.09,
        "0.25": 0.16,
        "0.34": 0.0,
        "0.66": 0.0,
        "0.75": 0.16,
        "0.84": 0.09,
        "1.0": 0.04,
    }
    # Rich cinematic azure zenith -> dusty amber twilight -> deep starry navy night
    a["sky_zenith_color"] = {
        "0.0": [46, 110, 194],
        "0.16": [66, 108, 170],
        "0.23": [116, 102, 134],
        "0.28": [52, 46, 82],
        "0.35": [14, 22, 46],
        "0.50": [8, 15, 34],
        "0.65": [14, 22, 46],
        "0.72": [58, 52, 86],
        "0.78": [126, 110, 138],
        "0.86": [66, 110, 174],
        "1.0": [46, 110, 194],
    }
    # Warm sunlit cream-gold horizon at midday -> BLAZING PEACH-AMBER GOLD at sunrise/sunset (Image 2!)
    a["sky_horizon_color"] = {
        "0.0": [196, 214, 224],
        "0.14": [242, 206, 162],
        "0.21": [255, 176, 104],
        "0.25": [255, 146, 72],
        "0.29": [202, 104, 68],
        "0.35": [52, 58, 92],
        "0.50": [22, 34, 62],
        "0.65": [52, 58, 92],
        "0.71": [210, 116, 78],
        "0.75": [255, 162, 88],
        "0.80": [255, 194, 128],
        "0.88": [232, 214, 184],
        "1.0": [196, 214, 224],
    }
    return d


def _reengineer_lighting_json(raw: dict) -> dict:
    """
    Deep dramatic shadows under tree canopies (lower sky.intensity: 0.36 vs washed-out 0.90),
    rich warm golden sunlight (22 deg orbital offset for long cinematic shadows),
    and vivid fiery non-desaturated campfire/lantern emissives (desaturation: 0.02)!
    """
    d = json.loads(json.dumps(raw))
    ls = d.get("minecraft:lighting_settings", {})
    ident = ls.get("description", {}).get("identifier", "")

    # Preserve Nether/End special lighting, only keep uniform orbital_offset_degrees: 22.0!
    orb = ls.get("directional_lights", {}).get("orbital", {})
    orb["orbital_offset_degrees"] = 22.0
    ls["emissive"] = {"desaturation": 0.02}

    if any(k in ident for k in ("nether", "crimson", "warped", "soulsand", "basalt", "end")):
        return d

    # Warm golden-hour directional sun + balanced cool-silver moonlight
    orb["sun"] = {
        "illuminance": {
            "0.0": 122.0,
            "0.14": 106.0,
            "0.21": 74.0,
            "0.25": 42.0,
            "0.285": 4.5,
            "0.298": 0.0,
            "0.702": 0.0,
            "0.715": 4.5,
            "0.75": 42.0,
            "0.79": 74.0,
            "0.86": 106.0,
            "1.0": 122.0,
        },
        "color": {
            "0.0": [255, 232, 186],    # Warm sunlit gold-white midday
            "0.14": [255, 206, 134],   # Warm afternoon honey
            "0.21": [255, 166, 78],    # Rich golden hour
            "0.25": [255, 134, 46],    # Blazing sunset orange-gold (Image 2!)
            "0.29": [255, 102, 36],    # Deep amber dusk
            "0.50": [255, 118, 48],
            "0.71": [255, 112, 42],
            "0.75": [255, 148, 62],    # Radiant golden sunrise
            "0.80": [255, 186, 104],
            "0.88": [255, 222, 168],
            "1.0": [255, 232, 186],
        },
    }
    orb["moon"] = {
        "illuminance": {
            "0.0": 0.0,
            "0.28": 0.0,
            "0.32": 0.55,
            "0.50": 0.72,
            "0.68": 0.55,
            "0.72": 0.0,
            "1.0": 0.0,
        },
        "color": {
            "0.0": [154, 186, 255],
            "1.0": [154, 186, 255],
        },
    }
    # Deep moody shadows under foliage/arches while keeping caves playable!
    ls["ambient"] = {"color": "#FFE0B8", "illuminance": 0.032}
    ls["sky"] = {"intensity": 0.36}
    return d


def _reengineer_color_grading_json(raw: dict) -> dict:
    """
    Cinematic ACES filmic tone mapping (uniform across ALL biomes!) + warm 5300K
    golden-hour color temperature + deep rich shadow contrast + glowing amber highlights!
    """
    d = json.loads(json.dumps(raw))
    cg = d.get("minecraft:color_grading_settings", {})
    ident = cg.get("description", {}).get("identifier", "")

    # Uniform ACES filmic tone mapper across EVERY biome (iconic shader contrast & sunset highlight roll-off!)
    cg["tone_mapping"] = {"operator": "aces"}

    if any(k in ident for k in ("nether", "end", "deep_dark")):
        return d

    is_cold = "snow" in ident or "cold" in ident or "ice" in ident
    temp_k = 5950.0 if is_cold else 5350.0  # Lower Kelvin = WARMER golden hour in Bedrock color_temperature!

    cg["color_grading"] = {
        "midtones": {
            "contrast": [1.14, 1.13, 1.11],
            "gain": [1.05, 1.01, 0.94] if not is_cold else [1.01, 1.02, 1.04],
            "gamma": [2.2, 2.2, 2.2],
            "offset": [0.0, 0.0, 0.0],
            "saturation": [1.16, 1.14, 1.08],
        },
        "highlights": {
            "enabled": True,
            "highlightsMin": 1.15,
            "contrast": [1.06, 1.05, 1.03],
            "gain": [1.10, 1.02, 0.88] if not is_cold else [1.04, 1.03, 1.01],
            "gamma": [2.2, 2.2, 2.2],
            "offset": [0.0, 0.0, 0.0],
            "saturation": [1.12, 1.08, 1.02],
        },
        "shadows": {
            "enabled": True,
            "shadowsMax": 0.42,
            "contrast": [1.16, 1.15, 1.16],
            "gain": [0.88, 0.86, 0.89],
            "gamma": [2.2, 2.2, 2.2],
            "offset": [0.0, 0.0, 0.0],
            "saturation": [1.08, 1.06, 1.06],
        },
        "temperature": {
            "enabled": True,
            "temperature": temp_k,
            "type": "color_temperature",
        },
    }
    return d


def _reengineer_fog_json(raw: dict, density_scale: float = 0.85) -> dict:
    """Warm golden sunlit volumetric god-rays (henyey_greenstein_g: 0.78) & soft coastal haze."""
    d = json.loads(json.dumps(raw))
    fs = d.get("minecraft:fog_settings", {})
    ident = fs.get("description", {}).get("identifier", "")
    is_special = any(k in ident for k in ("nether", "crimson", "warped", "soulsand", "basalt", "end", "deep_dark", "swamp"))

    vol = fs.get("volumetric", {})
    ds = vol.get("density", {})
    if isinstance(ds, dict):
        for k, v in ds.items():
            if isinstance(v, dict) and "max_density" in v:
                base_d = float(v["max_density"])
                if not is_special and k == "air":
                    # Noticeable dreamy sunlit volumetric shafts without washing out distance
                    v["max_density"] = round(max(0.032, min(base_d * 1.15, 0.068)) * density_scale, 5)
                else:
                    v["max_density"] = round(base_d * density_scale, 5)

    mc = vol.get("media_coefficients", {})
    if isinstance(mc, dict) and "air" in mc and not is_special:
        mc["air"]["scattering"] = [0.072, 0.056, 0.036]  # Warm golden-amber god-ray scatter!
        mc["air"]["absorption"] = [0.008, 0.010, 0.014]

    hg = vol.get("henyey_greenstein_g", {})
    if isinstance(hg, dict) and "air" in hg and not is_special:
        hg["air"]["henyey_greenstein_g"] = 0.78  # Crisp forward-scattered sunbeams through tree leaves!

    return d


def _reengineer_local_lighting(raw: dict) -> dict:
    """Vivid cozy golden campfire, hanging lantern, torch & glow-berry point lights (Image 2!)."""
    d = json.loads(json.dumps(raw))
    ll = d.get("minecraft:local_light_settings", {})
    warm_overrides = {
        "minecraft:campfire": {"light_color": "#FF8418", "light_type": "point_light"},
        "minecraft:lantern": {"light_color": "#FFA22E", "light_type": "point_light"},
        "minecraft:torch": {"light_color": "#FFAA36", "light_type": "point_light"},
        "minecraft:candle": {"light_color": "#FFB845", "light_type": "point_light"},
        "minecraft:lit_pumpkin": {"light_color": "#FF9224", "light_type": "point_light"},
        "minecraft:glowstone": {"light_color": "#FFB442", "light_type": "static_light"},
        "minecraft:shroomlight": {"light_color": "#FF9C2E", "light_type": "static_light"},
        "minecraft:cave_vines_body_with_berries": {"light_color": "#FFAC38", "light_type": "point_light"},
        "minecraft:cave_vines_head_with_berries": {"light_color": "#FFAC38", "light_type": "point_light"},
        "minecraft:lava": {"light_color": "#FF6414", "light_type": "static_light"},
        "minecraft:fire": {"light_color": "#FF8A1E", "light_type": "static_light"},
    }
    ll.update(warm_overrides)
    return d


# ---------------------------------------------------------------------------
# 3. Safe Channel-Independent Texture Pipeline (64x Default / 128x High / 32x Lite)
# ---------------------------------------------------------------------------

def _process_png_tier(
    src: Path,
    dst: Path,
    scale_div: int,
    *,
    is_normal: bool,
    is_mer: bool,
    is_block: bool,
    min_dim: int = 16,
) -> None:
    im = Image.open(src)
    arr = np.asarray(im)
    h, w = arr.shape[:2]

    # Exact flipbook detection (never split portrait entities like witch.png!)
    is_fb = h > w and (h % w == 0) and (h // w) >= 2 and ("entity" not in src.parts)
    n_frames = (h // w) if is_fb else 1

    if is_fb:
        new_w = max(min_dim, w // scale_div)
        new_h = new_w * n_frames
        while new_h > 2048 and new_w > 16:
            new_w //= 2
            new_h = new_w * n_frames
    else:
        new_w = max(min_dim, int(round(w / scale_div)))
        new_h = max(min_dim, int(round(h / scale_div)))

    if new_w == w and new_h == h:
        out_arr = arr.copy()
    elif is_normal:
        out_arr = _resize_array(arr, new_h, new_w, is_flipbook=is_fb, n_frames=n_frames, is_normal=True, is_mer=False)
        out_arr = renormalize_normal(out_arr)
    elif is_mer:
        out_arr = _resize_array(arr, new_h, new_w, is_flipbook=is_fb, n_frames=n_frames, is_normal=False, is_mer=True)
    else:
        out_arr = _resize_array(
            arr, new_h, new_w, is_flipbook=is_fb, n_frames=n_frames, unsharp=(1.0, 110, 2), is_normal=False, is_mer=False
        )

    # Apply Cinematic Golden PBR polish!
    if is_normal:
        out_arr = _boost_normal_relief(out_arr, boost=1.45)
    elif is_mer:
        out_arr = _enhance_cinematic_mer(out_arr, src.name)
    elif is_block and not is_fb:
        out_arr = _enhance_tactile_block_albedo(out_arr, src.name)

    dst.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if out_arr.ndim == 2 else ("RGBA" if out_arr.shape[2] == 4 else "RGB")
    Image.fromarray(out_arr, mode=mode).save(dst, format="PNG", compress_level=7)


def build_cinematic_golden_pack() -> Path:
    t0 = time.perf_counter()
    if STAGE_ROOT.exists():
        shutil.rmtree(STAGE_ROOT)
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)

    vibrant_src = PACK_ROOT / "subpacks" / "vibrant"   # 256x full PBR source (fast & crisp!)
    perf_src = PACK_ROOT / "subpacks" / "performance"  # 128x Albedo+MER source
    assert vibrant_src.exists() and perf_src.exists()

    # 1. Manifest: Default = Cinematic 64x Full PBR (uncrushed crisp normals + MERS!),
    #    plus Lite 32x Ultra-Fast & Flagship 128x Full PBR!
    manifest = {
        "format_version": 2,
        "header": {
            "name": "Vibrant Ultra — Golden Cinema Edition (64x/128x PBR)",
            "description": (
                "Cinematic Golden-Hour Vibrant Visuals shader & crisp Full PBR pack: silky sunset-mirror "
                "ocean ripples, ACES warm golden color grading, deep canopy shadows, volumetric god-rays, "
                "fiery campfires & lanterns, billowing clouds, and uncrushed 64x/128x Full PBR relief."
            ),
            "uuid": GOLD_HEADER_UUID,
            "version": [2, 0, 0],
            "min_engine_version": [1, 21, 120],
        },
        "modules": [
            {
                "description": "Vibrant Ultra Golden Cinema PBR & Vibrant Visuals Module",
                "type": "resources",
                "uuid": GOLD_MODULE_UUID,
                "version": [2, 0, 0],
            }
        ],
        "capabilities": ["pbr"],
        "subpacks": [
            {
                "folder_name": "lite_32x",
                "name": "Lite Cinema (32x Ultra-Fast — 2-4 GB Android)",
                "memory_tier": 1,
            },
            {
                "folder_name": "cinema_64x",
                "name": "Golden Cinema (64x Full PBR + Normals — Recommended)",
                "memory_tier": 4,
            },
            {
                "folder_name": "ultra_128x",
                "name": "Ultra Crisp Cinema (128x Full PBR + Normals — 8-16 GB Flagship)",
                "memory_tier": 24,
            },
        ],
    }
    (STAGE_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(PACK_ROOT / "pack_icon.png", STAGE_ROOT / "pack_icon.png")

    # 2. Write Re-Engineered Cinematic Golden-Hour Vibrant Visuals JSONs!
    shutil.copytree(PACK_ROOT / "biomes", STAGE_ROOT / "biomes")
    shutil.copytree(PACK_ROOT / "pbr", STAGE_ROOT / "pbr")
    shutil.copytree(PACK_ROOT / "shadows", STAGE_ROOT / "shadows")

    # Atmospherics
    (STAGE_ROOT / "atmospherics").mkdir(parents=True, exist_ok=True)
    for p in sorted((PACK_ROOT / "atmospherics").glob("*.json")):
        out = _reengineer_atmospherics_json(json.loads(p.read_text()))
        (STAGE_ROOT / "atmospherics" / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Lighting
    (STAGE_ROOT / "lighting").mkdir(parents=True, exist_ok=True)
    for p in sorted((PACK_ROOT / "lighting").glob("*.json")):
        out = _reengineer_lighting_json(json.loads(p.read_text()))
        (STAGE_ROOT / "lighting" / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Local Lighting (cozy fiery campfires & lanterns!)
    (STAGE_ROOT / "local_lighting").mkdir(parents=True, exist_ok=True)
    ll_out = _reengineer_local_lighting(json.loads((PACK_ROOT / "local_lighting/local_lighting.json").read_text()))
    (STAGE_ROOT / "local_lighting/local_lighting.json").write_text(json.dumps(ll_out, indent=2) + "\n", encoding="utf-8")

    # Color Grading (ACES warm golden cinema!)
    (STAGE_ROOT / "color_grading").mkdir(parents=True, exist_ok=True)
    for p in sorted((PACK_ROOT / "color_grading").glob("*.json")):
        out = _reengineer_color_grading_json(json.loads(p.read_text()))
        (STAGE_ROOT / "color_grading" / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Water (silky mirror-calm ripples!)
    (STAGE_ROOT / "water").mkdir(parents=True, exist_ok=True)
    for p in sorted((vibrant_src / "water").glob("*.json")):
        out = _reengineer_water_json(json.loads(p.read_text()), octaves=10)
        (STAGE_ROOT / "water" / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Fogs (golden volumetric god-rays!)
    (STAGE_ROOT / "fogs").mkdir(parents=True, exist_ok=True)
    for p in sorted((vibrant_src / "fogs").glob("*.json")):
        out = _reengineer_fog_json(json.loads(p.read_text()), density_scale=0.85)
        (STAGE_ROOT / "fogs" / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # 3. Collect exact normal/MER companion sets from vibrant_src .texture_set.json (safe for sandstone_normal etc.!)
    (STAGE_ROOT / "textures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PACK_ROOT / "textures/textures_list.json", STAGE_ROOT / "textures/textures_list.json")
    shutil.copy2(vibrant_src / "textures/flipbook_textures.json", STAGE_ROOT / "textures/flipbook_textures.json")

    vibrant_normals = set()
    vibrant_mers = set()
    for p in sorted((vibrant_src / "textures").rglob("*.texture_set.json")):
        rel = p.relative_to(vibrant_src)
        for base_dst in (STAGE_ROOT, STAGE_ROOT / "subpacks" / "ultra_128x"):
            dst = base_dst / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
        ts = json.loads(p.read_text(encoding="utf-8")).get("minecraft:texture_set", {})
        if isinstance(ts.get("normal"), str):
            vibrant_normals.add((p.parent / f"{ts['normal']}.png").resolve())
        for mk in ("metalness_emissive_roughness", "metalness_emissive_roughness_subsurface"):
            if isinstance(ts.get(mk), str):
                vibrant_mers.add((p.parent / f"{ts[mk]}.png").resolve())

    # 4. Build subpacks/cinema_64x (VV-only override; textures come from root!)
    c64 = STAGE_ROOT / "subpacks" / "cinema_64x"
    (c64 / "shadows").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PACK_ROOT / "shadows/global.json", c64 / "shadows/global.json")

    # 5. Build subpacks/ultra_128x VV overrides (14 octaves water + rich volumetric shafts)
    u128 = STAGE_ROOT / "subpacks" / "ultra_128x"
    (u128 / "water").mkdir(parents=True, exist_ok=True)
    for p in sorted((vibrant_src / "water").glob("*.json")):
        out = _reengineer_water_json(json.loads(p.read_text()), octaves=14)
        (u128 / "water" / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (u128 / "fogs").mkdir(parents=True, exist_ok=True)
    for p in sorted((vibrant_src / "fogs").glob("*.json")):
        out = _reengineer_fog_json(json.loads(p.read_text()), density_scale=1.05)
        (u128 / "fogs" / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (u128 / "textures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(vibrant_src / "textures/flipbook_textures.json", u128 / "textures/flipbook_textures.json")

    # 6. Build subpacks/lite_32x VV overrides (6 octaves water + lighter fog + no normal maps)
    l32 = STAGE_ROOT / "subpacks" / "lite_32x"
    (l32 / "water").mkdir(parents=True, exist_ok=True)
    for p in sorted((perf_src / "water").glob("*.json")):
        out = _reengineer_water_json(json.loads(p.read_text()), octaves=6)
        (l32 / "water" / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (l32 / "fogs").mkdir(parents=True, exist_ok=True)
    for p in sorted((perf_src / "fogs").glob("*.json")):
        out = _reengineer_fog_json(json.loads(p.read_text()), density_scale=0.55)
        (l32 / "fogs" / p.name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (l32 / "textures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(perf_src / "textures/flipbook_textures.json", l32 / "textures/flipbook_textures.json")
    perf_mers = set()
    for p in sorted((perf_src / "textures").rglob("*.texture_set.json")):
        rel = p.relative_to(perf_src)
        dst = l32 / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        ts = json.loads(p.read_text(encoding="utf-8")).get("minecraft:texture_set", {})
        for mk in ("metalness_emissive_roughness", "metalness_emissive_roughness_subsurface"):
            if isinstance(ts.get(mk), str):
                perf_mers.add((p.parent / f"{ts[mk]}.png").resolve())

    # 7. Process ALL textures across 3 tiers (64x root, 128x flagship, 32x lite)
    tasks_64 = []
    tasks_128 = []
    for src in sorted((vibrant_src / "textures").rglob("*.png")):
        rel = src.relative_to(vibrant_src)
        rsrc = src.resolve()
        if "colormap" in rel.parts:
            for base_dst in (STAGE_ROOT, u128):
                dst = base_dst / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            continue
        is_n = rsrc in vibrant_normals
        is_m = rsrc in vibrant_mers
        is_blk = "blocks" in rel.parts
        tasks_64.append((src, STAGE_ROOT / rel, 4, is_n, is_m, is_blk))
        tasks_128.append((src, u128 / rel, 2, is_n, is_m, is_blk))

    tasks_32 = []
    for src in sorted((perf_src / "textures").rglob("*.png")):
        rel = src.relative_to(perf_src)
        if "colormap" in rel.parts:
            dst = l32 / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            continue
        is_m = src.resolve() in perf_mers
        is_blk = "blocks" in rel.parts
        tasks_32.append((src, l32 / rel, 4, False, is_m, is_blk))

    print(
        f"[golden_cinema] Synthesizing {len(tasks_64)} (64x PBR) + {len(tasks_128)} (128x PBR) + {len(tasks_32)} (32x Lite) PNGs...",
        flush=True,
    )

    def _run_task(t):
        src, dst, div, is_n, is_m, is_blk = t
        _process_png_tier(src, dst, div, is_normal=is_n, is_mer=is_m, is_block=is_blk)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_run_task, tasks_64))
        list(ex.map(_run_task, tasks_128))
        list(ex.map(_run_task, tasks_32))

    # 8. Install bespoke Radiant Golden Sun & proper 256x256 Billowing Clouds across ALL 3 tiers!
    sun_256 = _make_radiant_golden_sun(256)
    sun_128 = sun_256.resize((128, 128), Image.Resampling.LANCZOS)
    clouds_256 = _make_billowing_clouds_256()

    for tier_root, sun_img in [(STAGE_ROOT, sun_256), (u128, sun_256), (l32, sun_128)]:
        env_dir = tier_root / "textures" / "environment"
        env_dir.mkdir(parents=True, exist_ok=True)
        sun_img.save(env_dir / "sun.png", format="PNG", compress_level=7)
        sun_img.save(env_dir / "sun_vv.png", format="PNG", compress_level=7)
        clouds_256.save(env_dir / "clouds.png", format="PNG", compress_level=7)

    # Measure exact VRAM per tier
    def _vram_mb(base: Path) -> Tuple[int, float]:
        px, cnt = 0, 0
        for p in (base / "textures").rglob("*.png"):
            if "subpacks" in p.relative_to(base).parts:
                continue
            w, h = Image.open(p).size
            px += w * h
            cnt += 1
        return cnt, px * 5.33 / (1024.0 * 1024.0)

    c64_n, c64_mb = _vram_mb(STAGE_ROOT)
    u128_n, u128_mb = _vram_mb(u128)
    l32_n, l32_mb = _vram_mb(l32)
    print(f"[golden_cinema] Cinema 64x root  : {c64_n:4d} PNGs | {c64_mb:6.1f} MB raw RGBA8+mips", flush=True)
    print(f"[golden_cinema] Ultra 128x sub   : {u128_n:4d} PNGs | {u128_mb:6.1f} MB raw RGBA8+mips", flush=True)
    print(f"[golden_cinema] Lite  32x sub    : {l32_n:4d} PNGs | {l32_mb:6.1f} MB raw RGBA8+mips", flush=True)

    # 9. Package .mcpack + full reference & integrity verification!
    out_mcpack = DIST_DIR / "VibrantUltra_Cinematic_Golden_Edition.mcpack"
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_mcpack, "w", allowZip64=True) as zf:
        for p in sorted(STAGE_ROOT.rglob("*")):
            if not p.is_file():
                continue
            arc = p.relative_to(STAGE_ROOT).as_posix()
            ct = zipfile.ZIP_STORED if p.suffix.lower() in _ALREADY_COMPRESSED else zipfile.ZIP_DEFLATED
            zf.write(p, arcname=arc, compress_type=ct, compresslevel=6)

    with zipfile.ZipFile(out_mcpack, "r") as z:
        bad = z.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt archive entry: {bad}")
        names = set(z.namelist())
        bad_refs = []
        for n in names:
            if n.endswith(".texture_set.json"):
                ts = json.loads(z.read(n))["minecraft:texture_set"]
                folder = n.rsplit("/", 1)[0]
                for k in ("color", "metalness_emissive_roughness", "metalness_emissive_roughness_subsurface", "normal", "heightmap"):
                    v = ts.get(k)
                    if isinstance(v, str) and f"{folder}/{v}.png" not in names:
                        bad_refs.append((n, k, f"{folder}/{v}.png"))
        assert not bad_refs, f"Broken texture_set refs: {bad_refs[:5]}"
        # Verify grass_top is strictly neutral grayscale
        with z.open("textures/blocks/grass_top.png") as f:
            gt = np.asarray(Image.open(f))
            spread = int(np.max(gt[:, :, :3].max(axis=2) - gt[:, :, :3].min(axis=2)))
            assert spread == 0, f"grass_top not neutral grayscale! spread={spread}"
        total_files = len(names)

    size_mb = out_mcpack.stat().st_size / (1024.0 * 1024.0)
    print(
        f"\n[golden_cinema] BUILT {out_mcpack.name} | {total_files:,d} files | {size_mb:.2f} MB | "
        f"testzip=OK | bad_refs=0 in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Save visual check samples before deleting staging
    sample_dir = PROJECT_ROOT / "previews" / "golden_cinema_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for rel, out_n in [
        ("textures/environment/sun_vv.png", "sun_vv.png"),
        ("textures/environment/clouds.png", "clouds.png"),
        ("textures/blocks/grass_top.png", "grass_top_64.png"),
        ("textures/blocks/cobblestone_mossy.png", "cobblestone_mossy_64.png"),
        ("subpacks/ultra_128x/textures/blocks/grass_top.png", "grass_top_128.png"),
    ]:
        shutil.copy2(STAGE_ROOT / rel, sample_dir / out_n)

    shutil.rmtree(STAGE_ROOT)
    return out_mcpack


if __name__ == "__main__":
    build_cinematic_golden_pack()
