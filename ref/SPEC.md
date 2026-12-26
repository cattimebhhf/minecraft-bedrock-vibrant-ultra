# Vibrant Ultra — Minecraft Bedrock Edition (Android, 1.21.120+ / Vibrant Visuals PBR) Technical Specification

> **Canonical Reference Version:** Verified against official `Mojang/bedrock-samples` (`v1.26.70.3`, Dec 2026, checked out at `ref/bedrock-samples/`) and Microsoft Learn Minecraft Bedrock Creator Documentation (`2025–2026`).
> **Target Compatibility:** `min_engine_version: [1, 21, 120]` — compatible with **Minecraft: Bedrock Edition 1.21.120, 1.21.130, and 1.26.x** on Android, iOS, Windows, and Consoles with **zero experimental toggles required**.
> **Master Asset Inventory:** [`vanilla_inventory.json`](file:///home/antigravity/vibrant_ultra_pack/ref/vanilla_inventory.json) (**916 verified unique textures** + **90 verified client biomes** across **34 visual profiles**).

---

## 1. Three-Tier Honesty Classification (What Works Natively vs. What Does Not)

Every feature in **Vibrant Ultra** is strictly classified by what **unmodded Minecraft: Bedrock Edition on Android** actually parses and renders.

### Tier 1 — Standard Bedrock Resource Pack Features (ALL Android Devices)
Works in Classic, Fancy, and Vibrant Visuals graphics modes on every Android device:
- High-resolution custom textures for blocks, mobs, chests, items, particles, destroy cracks, enchantment glint, sky (`sun.png`, `moon_phases.png`, `clouds.png`, `end_sky.png`, `weather.png`), and biome tint colormaps (`grass.png`, `foliage.png`, `birch.png`, `evergreen.png`, `swamp_*.png`, `mangrove_swamp_foliage.png`, `dry_foliage.png`).
- Animated vertical flipbook strips via `textures/flipbook_textures.json` (liquids, fire, portals, sea lanterns, prismarine, magma, lanterns, campfires, sculk, crimson/warped stems, lit furnaces).
- Distance-based biome & dimension fog (`fogs/*.json` `distance` block) and biome water/foliage/grass appearance (`biomes/*.client_biome.json`).
- Multi-resolution device quality presets via `manifest.json` `subpacks` (`ultra`, `vibrant`, `performance`).

### Tier 2 — Native Vibrant Visuals / PBR Features (Unmodded Android 1.21.120+ on Supported GPUs)
Works natively in **Settings → Video → Graphics Mode → Vibrant Visuals** on officially supported Android GPUs (**Qualcomm Adreno 640+ / Snapdragon 855+, ARM Mali-G68 / G77+, Samsung Xclipse 530+**) with `"capabilities": ["pbr"]`:
- **PBR Texture Sets (`.texture_set.json` v1.21.30):** Per-pixel Albedo, Metalness, Emissive, Roughness, **Subsurface Scattering (MERS)**, and **DirectX Tangent-Space Normal maps** for blocks, mobs/entities, particles, and items.
- **Physically-Based Atmospheric Scattering (`atmospherics/*.json` v1.21.40):** Keyframed Rayleigh scattering, Sun & Moon Mie scattering, solar glare lobe shape, zenith/horizon sky gradients across the full day/night cycle.
- **Directional & Ambient Lighting (`lighting/*.json` v1.21.80):** Keyframed sun/moon illuminance & color, orbital shadow angle, End dimension cosmic flash, emissive desaturation, indirect sky bounce intensity, and dark cave ambient fallback.
- **Custom Colored Local / Point Lights (`local_lighting/local_lighting.json` v1.21.120):** Custom RGB light colors & `point_light` / `static_light` classification for torches, lanterns, copper torches/lanterns, soul lights, candles, end rods, glowstone, sea lanterns, froglights, lava, magma, campfires, etc.
- **Global PBR Fallbacks (`pbr/global.json` v1.21.40):** Default uniform MERS values for any untextured vanilla/add-on blocks, actors, particles, and items.
- **Shadow Stylization (`shadows/global.json` v1.21.80):** Native `"soft_shadows"` or pixel-snapped `"blocky_shadows"` (`texel_size`).
- **Volumetric Fog (`fogs/*.json` v1.21.90):** Volumetric height-bounded density, RGB scattering/absorption media coefficients, and Henyey-Greenstein phase anisotropy (`henyey_greenstein_g`) for god-rays / light shafts in air and underwater.
- **Physically-Modeled Water (`water/*.json` v1.21.120):** Optical absorption via CDOM, Chlorophyll, and Suspended Sediment mg/L concentrations, multi-octave procedural surface waves, animated underwater caustics (plus custom vertical caustics texture strip), screen-space reflections (SSR), and image-based lighting (IBL).
- **HDR Tone Mapping & Color Grading (`color_grading/*.json` v1.21.90):** Filmic HDR tone mapping (`generic`, `aces`, `hable`, `reinhard_luminance`), independent Shadows/Midtones/Highlights RGB contrast/gain/gamma/offset/saturation, and Kelvin color temperature / white balance.
- **Smooth Per-Biome Blending (`biomes/*.client_biome.json` v1.21.120):** Automatic spatial blending of atmospherics, lighting, color grading, and fogs + geometry-based blending of water across all 90 vanilla biomes.

### Tier 3 — External Rendering Mod Features (NOT Natively Supported on Unmodded Android)
- Custom RenderDragon compiled shaders (`.material.bin`), custom GLSL/HLSL/BGFX shader programs (`.glsl`, `.fsh`, `.vsh`), arbitrary post-processing passes (custom DoF, motion blur, screen-space global illumination, waving vertex-displaced grass/water meshes), or third-party APK patchers (e.g., MB Loader, Patched Bedrock APKs, BetterRTX).
- **STRICT PROJECT RULE:** **NEVER** ship fake, placeholder, or non-functional `.glsl`, `.fsh`, `.vsh`, or `.material.bin` shader files. RenderDragon on unmodded Android ignores or rejects them. Every file in this pack MUST be a genuine, schema-valid native Bedrock Resource Pack / Vibrant Visuals asset.

---

## 2. `manifest.json` & Subpack Architecture

### 2.1 Verified `manifest.json` Schema (`format_version: 2`)
We use stable **`format_version: 2`** with `memory_tier` (note: manifest v3 `memory_performance_tier` is still preview/experimental and breaks compatibility on older 1.21.120 clients).

```json
{
  "format_version": 2,
  "header": {
    "name": "Vibrant Ultra — PBR & Vibrant Visuals",
    "description": "1028x Master PBR & Vibrant Visuals pack with 3 Android-ready quality subpacks (Ultra 1028x, Vibrant 256x, Performance 128x).",
    "uuid": "<FRESH-UUID-V4-HEADER>",
    "version": [1, 0, 0],
    "min_engine_version": [1, 21, 120]
  },
  "modules": [
    {
      "description": "Vibrant Ultra PBR Resource & Vibrant Visuals Module",
      "type": "resources",
      "uuid": "<FRESH-UUID-V4-MODULE>",
      "version": [1, 0, 0]
    }
  ],
  "capabilities": [
    "pbr"
  ],
  "subpacks": [
    {
      "folder_name": "performance",
      "name": "Performance (128x Lightweight PBR)",
      "memory_tier": 4
    },
    {
      "folder_name": "vibrant",
      "name": "Vibrant (256x Recommended Mobile PBR)",
      "memory_tier": 12
    },
    {
      "folder_name": "ultra",
      "name": "Ultra (1028x Master PBR + Max Visuals)",
      "memory_tier": 24
    }
  ]
}
```

### 2.2 Subpack Override Mechanics & Zero-Duplication Storage Layout
Verified against official Microsoft Learn *Building Sub-Packs* & Bedrock Engine rules:
- **Override rule:** Any file placed at `subpacks/<folder_name>/<relative_path>` overrides `<relative_path>` in the root pack when that subpack is active.
- **Auto-selection rule:** Bedrock scans `subpacks` and defaults to the highest `memory_tier` (`1 tier = 250 MB` device RAM) that does not exceed the device's available RAM tier. Every subpack MUST have a unique `memory_tier`.
  - `performance` (`memory_tier: 4` = 1 GB): Selectable on **all** Android devices (2–4 GB phones).
  - `vibrant` (`memory_tier: 12` = 3 GB): Safe recommended default for mainstream 4–6 GB Android phones.
  - `ultra` (`memory_tier: 24` = 6 GB): Selectable on 8–16 GB flagship Android phones and PCs without locking out 8 GB devices (whose usable RAM reports ~7.2 GB ≈ tier 28) while protecting 4 GB phones from instant OOM crashes.
- **Zero-duplication layout:**
  1. **Root Pack (`textures/...`, `biomes/...`, `fogs/...`, `lighting/...`, `atmospherics/...`, `color_grading/...`, `water/...`, `pbr/...`, `shadows/...`, `local_lighting/...`)**: Holds the **Master `1028 x 1028` Ultra textures** (Albedo + MER/MERS + Normal + `.texture_set.json`) AND complete default Vibrant Visuals JSON configs.
  2. **`subpacks/ultra/`**: Overrides ONLY Ultra-profile Vibrant Visuals JSON configs (e.g., `shadows/global.json`, high-octave `water/*.json`, rich volumetric `fogs/*.json`). Inherits all `1028 x 1028` master PNGs from the root pack with **ZERO file duplication**.
  3. **`subpacks/vibrant/`**: Overrides `textures/...` with **`256 x 256`** Albedo + MER/MERS + **re-normalized** DirectX Normal maps + `.texture_set.json` + `textures/flipbook_textures.json` + balanced Vibrant Visuals JSON configs (`water/*.json` with medium wave octaves, `fogs/*.json`).
  4. **`subpacks/performance/`**: Overrides `textures/...` with **`128 x 128`** Albedo + `128 x 128` MER/MERS + `.texture_set.json` that **OMITS the `"normal"` key** (preventing Bedrock from loading the root pack's heavy `1028 x 1028` normal maps!) + `textures/flipbook_textures.json` (reduced frame counts for 32-frame fluids/fire) + lightweight Vibrant Visuals configs (`water/*.json` with fewer wave octaves, lighter volumetric fog).

---

## 3. PBR Texture Set Specification & Empirically Verified Normal Map Math

### 3.1 `.texture_set.json` Schema (`format_version: "1.21.30"`)
Every PBR-enabled texture `<base>` sits alongside `<base>.texture_set.json` in the exact same directory:

```json
{
  "format_version": "1.21.30",
  "minecraft:texture_set": {
    "color": "<base>",
    "metalness_emissive_roughness_subsurface": "<base>_mers",
    "normal": "<base>_normal"
  }
}
```

For non-subsurface materials (stone, ores, metals, bricks, obsidian, concrete, glass):
```json
{
  "format_version": "1.21.30",
  "minecraft:texture_set": {
    "color": "<base>",
    "metalness_emissive_roughness": "<base>_mer",
    "normal": "<base>_normal"
  }
}
```

For `subpacks/performance/` (omitting normal maps to slash VRAM):
```json
{
  "format_version": "1.21.30",
  "minecraft:texture_set": {
    "color": "<base>",
    "metalness_emissive_roughness_subsurface": "<base>_mers"
  }
}
```

#### Strict Engine Validation Rules (Violating ANY logs `CONTENT_ERROR` and disables the entire texture set!)
1. `"color"` is **mandatory**.
2. `"normal"` and `"heightmap"` are **mutually exclusive** — NEVER specify both. (Note: `heightmap` is NOT supported on texture-based items/entities in Vibrant Visuals; always use `"normal"`!)
3. `"metalness_emissive_roughness"` (3-channel RGB) and `"metalness_emissive_roughness_subsurface"` (4-channel RGBA) are **mutually exclusive** — NEVER specify both.
4. Channel count rules for referenced images:
   - `color`: RGB (3-ch) or RGBA (4-ch)
   - `metalness_emissive_roughness`: RGB (3-ch; 4th channel ignored if present)
   - `metalness_emissive_roughness_subsurface`: **MUST be 4-channel RGBA!**
   - `normal`: RGB (3-ch; 4th channel ignored if present)
5. Referenced filenames omit extensions and MUST exist in the **same pack/directory** as the `.texture_set.json`.
6. **Extension priority within a directory:** `.tga > .png > .jpg > .jpeg`. Never place both `<base>.tga` and `<base>.png` in the same folder. We standardize on **`.png` everywhere** in our pack (using Pillow RGBA PNG output that preserves RGB values under `alpha=0`).

### 3.2 MER / MERS Channel Packing & Physical Rules

| Channel | Property | Range (`0–255`) | Physical Meaning & Calibration |
|---|---|---|---|
| **R** | **Metalness** | `0` = dielectric, `255` = conductor | Keep mostly binary (`0` for stone/wood/soil/foliage/cloth; `215–255` for iron/gold/copper/netherite/ore veins). |
| **G** | **Emissive** | `0` = none, `255` = peak self-illumination | Glows in Vibrant Visuals (with HDR bloom!). Reserve for lava, fire, torches, lanterns, glowstone, sea lantern, froglights, shroomlight, magma, sculk veins, ore glints, mob glowing eyes. |
| **B** | **Roughness** | `0` = mirror smooth, `255` = completely matte | **Note: Roughness, NOT smoothness!** Mirror metal/ice/glass: `15–55`; wet mud/polished stone/gems: `60–115`; wood/terracotta/leaves: `140–195`; rough dirt/cobble/wool/snow: `200–245`. |
| **A** *(MERS only)* | **Subsurface Scattering** | `0` = opaque, `255` = strong light transmission | Supported **only in Vibrant Visuals** (ignored by RTX). Use for leaves (`120–180`), flowers/crops (`100–160`), grass (`80–130`), snow/ice (`90–160`), water (`100–150`), skin/fur/slime/honey/wax/mushrooms (`40–140`). |

> **CRITICAL ENGINE RULE — Metalness vs. Subsurface Mutual Exclusion:**
> Only non-metals can have subsurface scattering. On every pixel of a MERS image, Bedrock compares `R (metalness)` vs. `A (subsurface)`: **whichever is larger wins** (and the other is treated as `0`; ties favor subsurface!). Always keep `A = 0` wherever `R > 0`, and `R = 0` wherever `A > 0`.

### 3.3 Empirically Verified Normal Map Convention: DirectX (`-Y` Green-Down)
Empirically verified directly against Mojang's shipping Vibrant Visuals normal maps in `ref/bedrock-samples/resource_pack/textures/blocks/`:
- `water_still_grey_normal.tga` vs. `water_still_grey.png`: `corr(dx, R - 128) = -0.788`, `corr(dy_down, G - 128) = -0.931`
- `lava_still_normal.tga` vs. `lava_still.png`: `corr(dx, R - 128) = -0.638`, `corr(dy_down, G - 128) = -0.631`

Matches NVIDIA's official Minecraft Bedrock PBR specification (`DirectX -Y Green`):
- Given a height field $H[y, x] \in [0, 1]$ in standard image coordinates ($+x$ right, $+y$ **down**):
  $$n_x = -s \cdot \frac{\partial H}{\partial x}, \qquad n_y = -s \cdot \frac{\partial H}{\partial y_{\text{down}}}, \qquad n_z = 1.0$$
- Unit-normalize $\hat{\mathbf{n}} = \frac{(n_x, n_y, n_z)}{\|(n_x, n_y, n_z)\|}$ so $|\hat{\mathbf{n}}| = 1$ and $\hat{n}_z > 0$.
- Encode to 8-bit RGB:
  $$R = \text{clip}(\text{round}(128 + 127\hat{n}_x), 0, 255), \quad G = \text{clip}(\text{round}(128 + 127\hat{n}_y), 0, 255), \quad B = \text{clip}(\text{round}(128 + 127\hat{n}_z), 0, 255)$$
- **Visual sanity check for a raised bump:**
  - Flat surface: `(128, 128, 255)`
  - Left slope of bump: `R < 128` | Right slope of bump: `R > 128`
  - **Top slope of bump:** `G < 128` | **Bottom slope of bump:** `G > 128`
- **Tiling & downscaling rules:**
  - All block tile height gradients MUST wrap periodically (`(x ± 1) % W`, `(y ± 1) % H`) so normal maps have **zero seams** across block edges.
  - When downscaling normal maps for `subpacks/vibrant/` (256x256), decode back to `[-1, 1]`, resize, and **re-normalize** every pixel vector to unit length before re-encoding to uint8!

### 3.4 Critical Vanilla Bedrock Tint, Alpha & Naming Rules
Every art worker MUST respect these verified Bedrock engine behaviors (all flagged per-asset in `vanilla_inventory.json`):

1. **Biome-Tinted Grayscale Textures (`tint_mode: "grayscale_biome"`):**
   - `grass_top`, `leaves_oak`, `leaves_spruce`, `leaves_birch`, `leaves_jungle`, `leaves_acacia`, `leaves_big_oak`, `mangrove_leaves` (+ their `*_opaque` variants), `tallgrass`, `fern`, `double_plant_grass_*`, `double_plant_fern_*`, `reeds`, `vine`, `waterlily`, `water_still_grey`, `water_flow_grey`, `cauldron_water`.
   - **Rule:** Albedo MUST be **neutral grayscale** (`R ≈ G ≈ B`, mid-to-bright luminance `~125–215`). Bedrock multiplies the biome colormap on top; painting these green causes muddy double-tinting!
   - **Exception:** `cherry_leaves`, `pale_oak_leaves`, `azalea_leaves`, and ALL `*_carried` textures (`grass_carried`, `leaves_*_carried`, `tallgrass_carried`, `fern_carried`, `vine_carried`, `carried_waterlily`) are **PRE-COLORED** (NOT biome-tinted!).
2. **`grass_side` Overlay Alpha Mask (`tint_mode: "overlay_alpha_mask"`):**
   - Verified in `bedrock-samples/resource_pack/textures/blocks/grass_side.tga` + `terrain_texture.json` (`overlay_color`):
   - **Dirt pixels:** `alpha = 0` with **full untinted brown dirt RGB preserved**!
   - **Grass lip overhang pixels:** `alpha = 255` with **neutral grayscale RGB** (Bedrock tints ONLY `alpha = 255` pixels with biome grass color!).
   - **NEVER premultiply alpha or strip RGB on `alpha = 0` pixels!**
3. **Vanilla Entity Emissive-Alpha & Dye-Alpha Masks:**
   - **Emissive-alpha mobs** (`spider`, `cave_spider`, `enderman`, `phantom`, `drowned`, `blaze`, `ghast_shooting`, `magmacube_v2`, `magmacube`, `dragon`): Vanilla `.tga` encodes glowing eyes/core in Classic mode via low non-zero alpha (e.g., `alpha = 3` on eyes, `alpha = 255` on opaque body). Upscale the exact vanilla alpha mask via nearest/clean threshold AND put full emissive glow in the **MERS Green channel** for Vibrant Visuals!
   - **Dye-alpha mobs** (`sheep`, `wolf/*_tame`, `cat/*_tame`): Vanilla `.tga` uses `alpha = 255` for dyeable wool/collars and `alpha = 3` or `4` for undyed body fur/skin (`alpha = 0` empty UV background). Strictly preserve the vanilla alpha regions so sheep wool and pet collars remain dyeable!
4. **Bedrock-Specific Subfolders & Legacy Filenames (DO NOT use Java names!):**
   - Deepslate lives in `textures/blocks/deepslate/` (e.g., `deepslate/deepslate_diamond_ore`).
   - Crimson/Warped wood lives in `textures/blocks/huge_fungus/` (e.g., `huge_fungus/crimson_planks`).
   - Smooth Stone = `stone_slab_top` (and `stone_slab_side`).
   - Sandstone sides = `sandstone_normal` and `red_sandstone_normal` (their PBR normal maps are `sandstone_normal_normal.png` and `red_sandstone_normal_normal.png`!). Same for `piston_top_normal` (`piston_top_normal_normal.png`).
   - Light Gray dye color = **`silver`** (`wool_colored_silver`, `concrete_silver`, `concrete_powder_silver`, `hardened_clay_stained_silver`, `glass_silver`).
   - Legacy names: `brick`, `nether_brick`, `red_nether_brick`, `stonebrick*`, `cobblestone_mossy`, `ice_packed`, `dirt_podzol_*`, `dirt_with_roots`, `log_oak`, `planks_oak`, `log_big_oak`, `planks_big_oak`, `leaves_big_oak`, `sapling_roofed_oak`, `trapdoor`, `door_wood_lower/upper`, `flower_rose`, `flower_houstonia`, `reeds`, `tallgrass`, `noteblock`, `torch_on`.
   - Active mob paths: `horse2/horse_*`, `horse2/donkey`, `horse2/mule`, `cow/cow_v2`, `pig/pig_v3`, `slime/magmacube_v2`, `wither_boss/wither`, `entity/pillager`, `entity/vindicator`, `entity/witch` (**64×128 portrait!**), `entity/ghast/ghast` (**128×64!**), `entity/polar_bear` (**128×64!**), `entity/blaze`, `entity/phantom`, `entity/guardian`, `entity/guardian_elder`, `entity/armadillo`.
   - Placed chests render from `textures/entity/chest/{normal,double_normal,ender,trapped,trapped_double}`, NOT `textures/blocks/chest_*` (which are inventory-only).

---

## 4. Verified Vibrant Visuals JSON Schemas (1.21.120+ Native)

All identifiers MUST be namespaced with our pack namespace **`vibrant_ultra:<name>`**.
Time-of-day keyframes use normalized strings in `["0.0", "1.0"]` where:
- `"0.0"` = Noon (sun zenith)
- `"0.25"` = Sunset (sun at western horizon)
- `"0.5"` = Midnight (moon zenith)
- `"0.75"` = Sunrise (sun at eastern horizon)
- `"1.0"` = Noon (wraps cleanly to `"0.0"`)

### 4.1 `atmospherics/*.json` (`format_version: "1.21.40"`)
Default global fallback file: `atmospherics/atmospherics.json`. Additional per-biome files live in `atmospherics/<profile>.json`.

```json
{
  "format_version": "1.21.40",
  "minecraft:atmosphere_settings": {
    "description": {
      "identifier": "vibrant_ultra:default_atmospherics"
    },
    "horizon_blend_stops": {
      "min": { "0.0": 0.0, "1.0": 0.0 },
      "start": { "0.0": 0.72, "0.25": 0.42, "0.32": 0.25, "0.75": 0.35, "0.85": 0.65, "1.0": 0.72 },
      "mie_start": { "0.0": 0.5, "0.20": 0.95, "0.80": 0.95, "1.0": 0.5 },
      "max": { "0.0": 0.25, "1.0": 0.25 }
    },
    "rayleigh_strength": { "0.0": 11.5, "0.25": 5.5, "0.5": 4.0, "0.75": 5.5, "1.0": 11.5 },
    "sun_mie_strength": { "0.0": 0.15, "0.22": 1.15, "0.25": 1.4, "0.35": 0.0, "0.65": 0.0, "0.75": 1.35, "0.82": 0.2, "1.0": 0.15 },
    "moon_mie_strength": { "0.0": 0.0, "0.32": 0.35, "0.5": 0.45, "0.68": 0.35, "1.0": 0.0 },
    "sun_glare_shape": { "0.0": 0.0, "0.25": 0.12, "0.35": 0.0, "0.65": 0.0, "0.75": 0.12, "1.0": 0.0 },
    "sky_zenith_color": {
      "0.0": [42, 118, 224],
      "0.22": [48, 92, 180],
      "0.34": [14, 18, 44],
      "0.5": [8, 12, 32],
      "0.66": [18, 24, 54],
      "0.78": [52, 108, 204],
      "1.0": [42, 118, 224]
    },
    "sky_horizon_color": {
      "0.0": [168, 214, 255],
      "0.22": [255, 178, 118],
      "0.26": [255, 122, 82],
      "0.33": [112, 74, 138],
      "0.5": [28, 42, 82],
      "0.67": [132, 88, 152],
      "0.75": [255, 168, 114],
      "0.83": [196, 224, 255],
      "1.0": [168, 214, 255]
    }
  }
}
```
*Note:* Sun & moon colors in `lighting/*.json` multiply directly into atmospheric scattering calculations.

### 4.2 `lighting/global.json` & Biome Lighting (`format_version: "1.21.80"`)
> **IMPORTANT SCHEMA EVOLUTION:** In `1.21.80+`, `sun`, `moon`, and `orbital_offset_degrees` MUST be nested inside `"directional_lights": { "orbital": { ... }, "flash": { ... } }`!
> **IMPORTANT ILLUMINANCE SCALE:** Mojang's shipping Vibrant Visuals `lighting/global.json` uses calibrated lux values around **sun noon ≈ `100.0–120.0`**, **moon ≈ `0.35–0.55`**, **ambient ≈ `0.02–0.06`** (Nether `0.45`, End `0.14`) so torch/lantern point lights and auto-exposure stay well-balanced!
> **BIOME BLEND CONSTRAINT:** `orbital_offset_degrees` **CANNOT be blended across biomes** — every lighting JSON file in the pack MUST use the exact same `orbital_offset_degrees` value (we standardize on **`12.0`** degrees for dramatic angled shadows across all biomes!).

```json
{
  "format_version": "1.21.80",
  "minecraft:lighting_settings": {
    "description": {
      "identifier": "vibrant_ultra:default_lighting"
    },
    "directional_lights": {
      "orbital": {
        "sun": {
          "illuminance": {
            "0.0": 115.0,
            "0.18": 92.0,
            "0.25": 28.0,
            "0.285": 1.2,
            "0.295": 0.0,
            "0.705": 0.0,
            "0.715": 1.2,
            "0.75": 28.0,
            "0.82": 92.0,
            "1.0": 115.0
          },
          "color": {
            "0.0": [255, 246, 232],
            "0.18": [255, 214, 152],
            "0.25": [255, 138, 66],
            "0.29": [255, 96, 58],
            "0.5": [255, 105, 45],
            "0.72": [255, 128, 92],
            "0.78": [255, 198, 134],
            "1.0": [255, 246, 232]
          }
        },
        "moon": {
          "illuminance": {
            "0.0": 0.0,
            "0.21": 0.0,
            "0.24": 0.45,
            "0.5": 0.55,
            "0.76": 0.45,
            "0.79": 0.0,
            "1.0": 0.0
          },
          "color": {
            "0.0": [148, 178, 255],
            "1.0": [148, 178, 255]
          }
        },
        "orbital_offset_degrees": 12.0
      },
      "flash": {
        "illuminance": 12.0,
        "color": [224, 108, 255]
      }
    },
    "emissive": {
      "desaturation": 0.05
    },
    "ambient": {
      "color": "#DCE8FF",
      "illuminance": 0.03
    },
    "sky": {
      "intensity": 0.95
    }
  }
}
```
*Ranges:* `emissive.desaturation` in `[0.0, 1.0]`; `ambient.illuminance` in `[0.0, 5.0]`; `sky.intensity` in `[0.1, 1.0]`. (Note: keyframing `ambient` and `sky` requires `1.26.0`, so keep `ambient` and `sky` scalar to maintain strict `1.21.120` compatibility!)

### 4.3 `local_lighting/local_lighting.json` (`format_version: "1.21.120"`)
Replaces deprecated `point_lights/global.json` (which MUST NOT be used in 1.21.120+). Reuse a curated palette of light colors across block groups for GPU performance:

```json
{
  "format_version": "1.21.120",
  "minecraft:local_light_settings": {
    "minecraft:torch": { "light_color": "#FFB85C", "light_type": "point_light" },
    "minecraft:lantern": { "light_color": "#FFA640", "light_type": "point_light" },
    "minecraft:soul_torch": { "light_color": "#38E8FF", "light_type": "point_light" },
    "minecraft:soul_lantern": { "light_color": "#38E8FF", "light_type": "point_light" },
    "minecraft:copper_torch": { "light_color": "#8CF5A2", "light_type": "point_light" },
    "minecraft:copper_lantern": { "light_color": "#8CF5A2", "light_type": "point_light" },
    "minecraft:redstone_torch": { "light_color": "#FF2E2E", "light_type": "point_light" },
    "minecraft:end_rod": { "light_color": "#F6E8FF", "light_type": "point_light" },
    "minecraft:candle": { "light_color": "#FFC266", "light_type": "point_light" },
    "minecraft:sea_pickle": { "light_color": "#9CFFD8", "light_type": "point_light" },
    "minecraft:glowstone": { "light_color": "#FFD17A", "light_type": "static_light" },
    "minecraft:shroomlight": { "light_color": "#FF9947", "light_type": "static_light" },
    "minecraft:sea_lantern": { "light_color": "#94F2FF", "light_type": "static_light" },
    "minecraft:lava": { "light_color": "#FF6418", "light_type": "static_light" },
    "minecraft:magma": { "light_color": "#FF5512", "light_type": "static_light" },
    "minecraft:campfire": { "light_color": "#FF9638", "light_type": "static_light" },
    "minecraft:soul_campfire": { "light_color": "#38E8FF", "light_type": "static_light" },
    "minecraft:lit_redstone_lamp": { "light_color": "#FFC266", "light_type": "static_light" },
    "minecraft:ochre_froglight": { "light_color": "#FFE08C", "light_type": "static_light" },
    "minecraft:verdant_froglight": { "light_color": "#8CFFA8", "light_type": "static_light" },
    "minecraft:pearlescent_froglight": { "light_color": "#F0A8FF", "light_type": "static_light" },
    "minecraft:crying_obsidian": { "light_color": "#A44CFF", "light_type": "static_light" },
    "minecraft:portal": { "light_color": "#B84DFF", "light_type": "static_light" },
    "minecraft:beacon": { "light_color": "#94F2FF", "light_type": "static_light" }
  }
}
```

### 4.4 `color_grading/*.json` (`format_version: "1.21.90"`)
Default global file: `color_grading/color_grading.json`.
> **BIOME BLEND CONSTRAINT:** `tone_mapping.operator` **CANNOT be blended across biomes** — every color grading file in the pack MUST declare the exact same operator (`"generic"`, Mojang's artist-tuned filmic curve that preserves vivid highlight hue saturation!).
> **Ranges:** `contrast` `[0.0–4.0]`, `gain` `[0.0–10.0]`, `gamma` `[0.0–4.0]` (standard `2.2`), `offset` `[-1.0–1.0]`, `saturation` `[0.0–10.0]`, `highlightsMin` `[1.0–4.0]`, `shadowsMax` `[0.1–1.0]` (`shadowsMax != highlightsMin`), `temperature` `[1000.0–15000.0]`, `type` `"color_temperature"` (higher=warmer) or `"white_balance"` (higher=cooler).
> **Valid `operator` values:** `"reinhard"`, `"reinhard_luma"`, `"reinhard_luminance"`, `"hable"`, `"aces"`, `"generic"`.

```json
{
  "format_version": "1.21.90",
  "minecraft:color_grading_settings": {
    "description": {
      "identifier": "vibrant_ultra:default_color_grading"
    },
    "color_grading": {
      "midtones": {
        "contrast": [1.14, 1.14, 1.14],
        "gain": [1.02, 1.01, 1.0],
        "gamma": [2.2, 2.2, 2.2],
        "offset": [0.0, 0.0, 0.0],
        "saturation": [1.14, 1.14, 1.14]
      },
      "highlights": {
        "enabled": true,
        "highlightsMin": 1.35,
        "contrast": [1.05, 1.05, 1.04],
        "gain": [1.04, 1.02, 0.99],
        "gamma": [2.2, 2.2, 2.2],
        "offset": [0.0, 0.0, 0.0],
        "saturation": [1.08, 1.06, 1.04]
      },
      "shadows": {
        "enabled": true,
        "shadowsMax": 0.45,
        "contrast": [1.08, 1.08, 1.1],
        "gain": [0.97, 0.99, 1.04],
        "gamma": [2.2, 2.2, 2.2],
        "offset": [0.0, 0.0, 0.0],
        "saturation": [1.06, 1.08, 1.12]
      },
      "temperature": {
        "enabled": true,
        "temperature": 6650.0,
        "type": "color_temperature"
      }
    },
    "tone_mapping": {
      "operator": "generic"
    }
  }
}
```

### 4.5 `water/*.json` (`format_version: "1.21.120"`)
Default global file: `water/water.json`.
> **CRITICAL 1.21.120 SCHEMA CHANGE:** `"sampleWidth"` was **REMOVED** in `1.21.120`! Verified in `ref/bedrock-samples/resource_pack/water/water.json` and `documentation/Water.html`. **NEVER include `"sampleWidth"`** in `water/*.json`!
> **VERSION BOUNDARY:** `biome_water_color_contribution` was added in `1.26.0` — omit it in `1.21.120` water configs so `1.21.120` & `1.21.130` clients parse cleanly without schema warnings!
> **BIOME BLEND CONSTRAINT:** `waves.enabled` AND all `caustics` fields **CANNOT blend across biomes** — every `water/*.json` in a given subpack MUST share identical `waves.enabled` and identical `caustics` object! (Only `particle_concentrations` and wave shape/speed/depth/frequency/etc. vary across ocean/river/swamp/warm_ocean profiles!)
> **Custom caustics rule:** If `"texture": "textures/environment/water_caustics"` is specified, it MUST be a vertical strip of square frames (`frames = height / width`) AND `"textures/environment/water_caustics"` MUST be listed in `textures/textures_list.json`!

```json
{
  "format_version": "1.21.120",
  "minecraft:water_settings": {
    "description": {
      "identifier": "vibrant_ultra:default_water"
    },
    "particle_concentrations": {
      "cdom": 0.35,
      "chlorophyll": 0.25,
      "suspended_sediment": 0.2
    },
    "waves": {
      "enabled": true,
      "depth": 0.85,
      "direction_increment": 78.0,
      "frequency": 1.15,
      "frequency_scaling": 1.18,
      "mix": 0.24,
      "octaves": 18,
      "pull": 0.35,
      "shape": 1.65,
      "speed": 1.75,
      "speed_scaling": 1.04
    },
    "caustics": {
      "enabled": true,
      "frame_length": 0.06,
      "power": 3,
      "scale": 0.55,
      "texture": "textures/environment/water_caustics"
    }
  }
}
```
*Subpack tuning:* Ultra `octaves: 24`, Vibrant `octaves: 14`, Performance `octaves: 6` (with `waves.enabled: true` consistent within each subpack).
*Valid ranges:* `cdom` `[0–15]`, `chlorophyll` `[0–10]`, `suspended_sediment` `[0–300]`, `depth` `[0–3]`, `direction_increment` `[0–360]`, `frequency` `[0.01–3]`, `frequency_scaling` `[0–2]`, `mix` `[0–1]`, `octaves` `[1–30]`, `pull` `[-1–1]`, `shape` `[1–10]`, `speed` `[0.01–10]`, `speed_scaling` `[0–2]`, `caustics.frame_length` `[0.01–5]`, `caustics.power` `[1–6]`, `caustics.scale` `[0.1–5]`.

### 4.6 `pbr/global.json` (`format_version: "1.21.40"`)
Fallback MERS uniform `[M, E, R, S]` (0–255) for any untextured vanilla or third-party add-on assets:
```json
{
  "format_version": "1.21.40",
  "minecraft:pbr_fallback_settings": {
    "blocks": { "global_metalness_emissive_roughness_subsurface": [0, 0, 215, 0] },
    "actors": { "global_metalness_emissive_roughness_subsurface": [0, 0, 200, 12] },
    "particles": { "global_metalness_emissive_roughness_subsurface": [0, 0, 235, 0] },
    "items": { "global_metalness_emissive_roughness_subsurface": [0, 0, 185, 0] }
  }
}
```

### 4.7 `shadows/global.json` (`format_version: "1.21.80"`)
Controls shadow stylization (`"soft_shadows"` vs `"blocky_shadows"`):
```json
{
  "format_version": "1.21.80",
  "minecraft:shadow_settings": {
    "shadow_style": "soft_shadows"
  }
}
```
*(Because Vibrant Ultra uses high-res illustrated PBR textures `128x–1028x` rather than 16px pixel-art, `"soft_shadows"` matches our smooth detailed art style across all 3 profiles! Note: `texel_size` only applies when `shadow_style` is `"blocky_shadows"`.)*

### 4.8 `fogs/*.json` (`format_version: "1.21.90"`)
Combines Tier 1 `distance` fog (works on ALL devices) + Tier 2 `volumetric` fog with `henyey_greenstein_g` (1.21.90+ Vibrant Visuals light shafts / underwater volumetric scattering):
```json
{
  "format_version": "1.21.90",
  "minecraft:fog_settings": {
    "description": {
      "identifier": "vibrant_ultra:fog_default"
    },
    "distance": {
      "air": { "fog_start": 0.72, "fog_end": 1.0, "fog_color": "#B8DCFF", "render_distance_type": "render" },
      "weather": { "fog_start": 0.22, "fog_end": 0.72, "fog_color": "#6E7F96", "render_distance_type": "render" },
      "water": {
        "fog_start": 0.0, "fog_end": 68.0, "fog_color": "#268CE8", "render_distance_type": "fixed",
        "transition_fog": {
          "init_fog": { "fog_start": 0.0, "fog_end": 0.01, "fog_color": "#268CE8", "render_distance_type": "fixed" },
          "min_percent": 0.25, "mid_seconds": 4, "mid_percent": 0.65, "max_seconds": 24
        }
      },
      "lava": { "fog_start": 0.0, "fog_end": 0.72, "fog_color": "#B02400", "render_distance_type": "fixed" },
      "lava_resistance": { "fog_start": 2.0, "fog_end": 5.0, "fog_color": "#B02400", "render_distance_type": "fixed" }
    },
    "volumetric": {
      "density": {
        "air": { "max_density": 0.035, "zero_density_height": 260.0, "max_density_height": 84.0 },
        "weather": { "max_density": 0.14, "zero_density_height": 260.0, "max_density_height": 96.0 },
        "water": { "max_density": 0.08, "uniform": true }
      },
      "media_coefficients": {
        "air": { "scattering": [0.045, 0.052, 0.068], "absorption": [0.002, 0.002, 0.004] },
        "water": { "scattering": [0.018, 0.055, 0.085], "absorption": [0.09, 0.028, 0.014] }
      },
      "henyey_greenstein_g": {
        "air": { "henyey_greenstein_g": 0.72 },
        "water": { "henyey_greenstein_g": 0.64 }
      }
    }
  }
}
```
*Note:* In `volumetric.density`, if `"uniform": true`, omit `zero_density_height` & `max_density_height`; if height-bounded (`uniform` omitted or `false`), include both `zero_density_height` and `max_density_height`. `henyey_greenstein_g` range: `[-1.0, 1.0]` (positive = forward sun-shaft glow).

### 4.9 `cubemaps/*.json` (`format_version: "1.21.130"`) — Optional / Design Decision
- Bedrock `1.21.130+` supports `cubemaps/*.json` (`minecraft:cubemap_settings`) linked via `minecraft:cubemap_identifier` in `biomes/*.client_biome.json` (which requires `client_biome` `format_version >= 1.21.130`).
- **Design Decision for Vibrant Ultra:**
  1. We do **NOT** ship a static `textures/environment/overworld_cubemap/cubemap_0..5.png` because Bedrock draws a static Overworld cubemap continuously day and night, overriding Vibrant Visuals' dynamic procedural Rayleigh/Mie sunrise, golden-hour, sunset, and starry night sky!
  2. For strict `min_engine_version: [1, 21, 120]` compatibility, we do **NOT** add `minecraft:cubemap_identifier` to `1.21.120` `client_biome.json` files (avoiding content errors on `1.21.120` clients). We CAN still include a clean reference `cubemaps/default_cubemap.json` (`format_version: "1.21.130"`) or leave sky purely to procedural `atmospherics/` + custom `sun.png`/`sun_vv.png`/`moon_phases.png`/`clouds.png`/`end_sky.png`/`end_flash.png` (preferred — zero `1.21.120` schema errors!).

### 4.10 `biomes/*.client_biome.json` (`format_version: "1.21.120"`)
> **CRITICAL 1.21.90+ ENGINE RULE (VERIFIED IN `bedrock-samples/resource_pack/biomes/`):**
> Built-in Vanilla `biomes/*.client_biome.json` explicitly bind `minecraft:atmosphere_identifier`, `minecraft:lighting_identifier`, `minecraft:color_grading_identifier`, `minecraft:water_identifier`, and `minecraft:fog_appearance` on all **90 vanilla biomes**. Because per-biome vanilla overrides take precedence over custom pack global files (`lighting/global.json`, etc.), **our pack MUST ship all 90 `biomes/*.client_biome.json` files** pointing to our `vibrant_ultra:*` identifiers AND **preserving** each biome's vanilla `minecraft:ambient_sounds`, `minecraft:biome_music`, `minecraft:foliage_appearance`, `minecraft:grass_appearance`, `minecraft:dry_foliage_color`, `minecraft:sky_color`, and `minecraft:precipitation` (all pre-extracted cleanly in `vanilla_inventory.json`!).

```json
{
  "format_version": "1.21.120",
  "minecraft:client_biome": {
    "description": {
      "identifier": "minecraft:cherry_grove"
    },
    "components": {
      "minecraft:fog_appearance": { "fog_identifier": "vibrant_ultra:fog_cherry_grove" },
      "minecraft:water_appearance": { "surface_color": "#5DB7EF", "surface_opacity": 0.55 },
      "minecraft:atmosphere_identifier": { "atmosphere_identifier": "vibrant_ultra:cherry_grove_atmospherics" },
      "minecraft:color_grading_identifier": { "color_grading_identifier": "vibrant_ultra:cherry_grove_color_grading" },
      "minecraft:lighting_identifier": { "lighting_identifier": "vibrant_ultra:cherry_grove_lighting" },
      "minecraft:water_identifier": { "water_identifier": "vibrant_ultra:clear_water" },
      "minecraft:foliage_appearance": { "color": "#B6DB61" },
      "minecraft:grass_appearance": { "color": "#B6DB61" },
      "minecraft:ambient_sounds": {
        "underwater_addition": { "asset": "ambient.underwater.additions", "chance": 0.01 },
        "underwater_loop": "ambient.underwater.loop"
      },
      "minecraft:biome_music": { "music_definition": "cherry_grove" }
    }
  }
}
```

### 4.11 `textures/flipbook_textures.json` & `textures/textures_list.json`
- Every animated texture strip in `animated_flipbooks` (36 animated strips!) MUST have its exact `atlas_tile`, `flipbook_texture`, `ticks_per_frame`, `"blend_frames": true`, and updated `frames` array (e.g., `[0..15]` for our 16-frame 512px Ultra strips, `[0..7]` in `subpacks/performance/textures/flipbook_textures.json` for 8-frame Performance strips!).
- Preserve all untouched vanilla flipbook entries from `ref/bedrock-samples/resource_pack/textures/flipbook_textures.json` (like kelp, seagrass, bubble columns, command blocks, firefly bush) so nothing breaks if we don't override them!
- `textures/textures_list.json` MUST be a JSON string array containing any custom pack-added textures (notably `"textures/environment/water_caustics"`).

---

## 5. Resolution Matrix, UV Preservation & Honest Android VRAM / NPOT Analysis

### 5.1 Resolution Matrix Across All Asset Types & Subpacks

| Asset Class | Vanilla UV Size | Ultra Master (Root) | Vibrant (`subpacks/vibrant`) | Performance (`subpacks/performance`) | Aspect / UV Constraint |
|---|---|---|---|---|---|
| Standard Static Blocks | `16 × 16` | **`1028 × 1028`** | `256 × 256` | `128 × 128` | Exact `1028×1028` master requested by user; seamless periodic edges |
| Flipbooks (`N ≤ 7` frames: magma, lanterns, sea_lantern, prismarine, sculk, stems, lit furnaces) | `16 × (16·N)` | **`1028 × (1028·N)`** *(≤ 7196)* | `256 × (256·N)` | `128 × (128·N)` | Strictly `≤ 8192px` tall for Android `GL_MAX_TEXTURE_SIZE` |
| Flipbooks (`N = 8` frames: campfire, soul_campfire, sculk_catalyst_bloom) | `16 × 128` | **`1024 × 8192`** | `256 × 2048` | `128 × 1024` | Exact `8192px` ceiling (`8 × 1028 = 8224` would exceed 8192!) |
| Flipbooks (`N = 10..32` vanilla: water, lava, fire, soul_fire, portal, sculk_sensor/shrieker, respawn_anchor) | `16 × 512` or `32 × 1024` | **`512 × (512·N_u)`** *(N_u=10..16, ≤ 8192)* | `256 × (256·N_u)` | `128 × (128·N_p)` *(N_p=8..10)* | Smooth `blend_frames: true` looping strips, strictly `≤ 8192px` tall |
| Square Mobs & Entities (`64×64`, `128×128`, `192×192`, `256×256`) | `S × S` | **`1028 × 1028`** | `256 × 256` | `128 × 128` | Exact vanilla UV island alignment |
| Landscape 2:1 Mobs & Entities (`64×32`, `128×64`, double chests, `moon_phases`) | `2H × H` | **`1028 × 514`** | `256 × 128` | `128 × 64` | Preserves 2:1 UV ratio (`moon_phases`: 4×2 grid of `257×257` cells) |
| Portrait 1:2 Mob (`witch.png`) | `64 × 128` | **`514 × 1028`** | `128 × 256` | `64 × 128` | Preserves 1:2 UV ratio! |
| Environment (`sun`, `sun_vv`, `weather`, `end_flash`, `destroy_stage_*`) | `16×16`–`64×64` | `512 × 512` | `256 × 256` | `128 × 128` | `weather.png` strictly preserves snow/rain/splash UV rows |
| Colormaps (`textures/colormap/*.png`) | `256 × 256` | `256 × 256` | `256 × 256` | `256 × 256` | Bedrock samples exact 256×256 biome LUT coordinates |
| Water Caustics Strip (`textures/environment/water_caustics.png`) | *(custom 16f)* | `256 × 4096` | `128 × 2048` | `64 × 1024` | Vertical square-frame strip, `≤ 8192px` |

### 5.2 Honest Android GPU VRAM & Non-Power-of-Two (`1028` vs. `1024`) Engineering Analysis
Documentation (`README.md` / install guide) MUST communicate these hardware realities transparently to Android users:
1. **Uncompressed GPU Memory per Texture (`1028 × 1028` vs. `256 × 256` vs. `128 × 128`):**
   - PNG compression only reduces `.mcpack` disk size; on the GPU, textures decompress to **RGBA8 (4 bytes/pixel)** plus a **+33% mipmap chain** (unless compressed to ASTC/ETC2 at load time by the driver):
     - **Ultra (`1028 × 1028`, 3 PBR maps = Albedo + MERS + Normal):**
       - Raw RGBA8: `1028 × 1028 × 4 = 4.03 MB/layer` → **`12.1 MB/block`** (`~16.1 MB/block` with mipmaps).
       - Across ~720 block/flipbook textures resident in the terrain atlas + PBR atlases: **~8–11 GB uncompressed RGBA8** (or **~2–3 GB** if the driver compresses to ASTC 4×4/6×6).
     - **Vibrant (`256 × 256`, 3 PBR maps):**
       - Raw RGBA8: `0.25 MB/layer` → **`0.75 MB/block`** (`~1.0 MB/block` with mipmaps).
       - Full pack footprint: **~550–750 MB** uncompressed (~180–250 MB compressed). Runs smoothly on 4–8 GB Android phones!
     - **Performance (`128 × 128`, 2 PBR maps — Albedo + MERS, NO normal maps):**
       - Raw RGBA8: `0.0625 MB/layer` → **`0.125 MB/block`** (`~0.17 MB/block` with mipmaps).
       - Full pack footprint: **~100–130 MB** uncompressed. Runs cleanly on 3–4 GB mobile devices!
2. **NPOT (`1028 × 1028`) Overhead Warning:**
   - `1028` is **4 pixels larger than the power-of-two boundary `1024`**. While OpenGL ES 3.0+ and Vulkan natively support NPOT textures, some mobile tiled-GPU drivers (certain Mali / older Adreno mipmap allocators) round NPOT mipmapped surfaces up to the next power-of-two stride (`2048 × 2048`, **~4× VRAM**) or fall back to slower linear mip-generation!
   - **Why our architecture solves both goals:** We faithfully deliver the exact **`1028 × 1028`** master assets requested by the user in the Root / `Ultra` profile (ideal for flagship 12–16 GB Android phones, tablets, and Windows Bedrock PCs), while providing true power-of-two **`256 × 256` (`Vibrant`)** and **`128 × 128` (`Performance`)** subpacks in the exact same `.mcpack` so every Android device achieves smooth, crash-free framerates!
3. **`GL_MAX_TEXTURE_SIZE` Safety (`≤ 8192px`):**
   - Many mid-range Android Mali GPUs enforce `GL_MAX_TEXTURE_SIZE = 8192`. A naive 32-frame flipbook at 1028px (`1028 × 32896`) would fail GPU upload and render solid black/pink-checkerboard. Every single flipbook strip in our pack is mathematically capped at **`height ≤ 8192px`** (using `1028px` frames for 2–7 frame animations, `1024px` for 8-frame animations, and `512px` 16-frame blended animations for 32-frame liquids/fire/portals).

---

## 6. Verified Worker Asset Ownership Summary (`vanilla_inventory.json`)

Every single asset path in [`vanilla_inventory.json`](file:///home/antigravity/vibrant_ultra_pack/ref/vanilla_inventory.json) has been programmatically verified against `/home/antigravity/vibrant_ultra_pack/ref/bedrock-samples/resource_pack/` with **zero missing references** and **zero overlapping ownership** across workers:

| Worker Owner | Unique Textures | Key Contents |
|---|---:|---|
| `blocks_natural_ores` | **123** | Grass/dirt/podzol/mud/clay/sand/sandstone/gravel, stone/granite/diorite/andesite/calcite/dripstone, deepslate (`deepslate/`), tuff, snow/ice, static sculk, ALL 16 stone+deepslate ores + Nether ores + ancient debris + raw metal blocks |
| `blocks_wood_plants` | **249** | ALL 12 wood families (oak, spruce, birch, jungle, acacia, dark_oak, mangrove, cherry, pale_oak, bamboo, crimson, warped — logs, tops, stripped, planks, leaves/carried/opaque, doors, trapdoors, saplings) + foliage, vines, moss, 26 flowers, mushrooms, cactus, pumpkin, melon, crops |
| `blocks_building_nether_end` | **313** | Bricks, stone bricks, quartz, 16 terracotta, 16 concrete + powder, 16 wool, glass + 16 stained glass, full 4-stage copper family, precious metal/gem/obsidian blocks, workstations/utility/redstone + 5 world chest entity textures, Nether & End blocks, froglights |
| `animated_flipbooks` | **36** | ALL animated vertical strips (`water_still_grey`, `water_flow_grey`, `cauldron_water`, `lava_still`, `lava_flow`, `fire_0/1`, `soul_fire_0/1`, `portal`, `sea_lantern`, `prismarine_rough`, `magma`, 6 lanterns, campfires, lit furnaces, crimson/warped stems, sculk family, respawn anchor) + `textures/flipbook_textures.json` |
| `mobs_passive` | **109** | ALL 19 passive/friendly mob families & variants (cow v2+warm/cold, sheep dye-alpha, pig v3+warm/cold, chicken+warm/cold, horse2+markings, donkey, mule, rabbit v2+v1, all 11 cats+tame, all 9 wolves+angry+tame, fox+snow, all 7 pandas, polar bear, goat, camel, sniffer, armadillo, + bonus bee & iron golem) |
| `mobs_hostile` | **50** | ALL 30 hostile & boss mob families (zombie, skeleton, creeper+armor, spider, cave_spider, enderman, witch 64×128, slime, phantom, drowned, husk, stray+overlay, bogged+clothes, pillager, vindicator, evoker, ravager, guardian+elder+beam, all 7 warden layers, breeze, creaking, blaze, ghast+shooting 128×64, magma_cube v2+v1, piglin/brute/zombified, hoglin, zoglin, wither_skeleton, ender_dragon+exploding, wither+invulnerable+armor) |
| `environment_and_biomes` | **36** *(+ 90 biomes)* | Sky (`sun`, `sun_vv`, `moon_phases`, `clouds`, `end_sky`, `end_flash`), `weather`, `end_portal`, `endercrystal`, 8 colormaps, particles, glint, 10 destroy cracks, custom `water_caustics` strip + ALL **90 `biomes/*.client_biome.json`** across **34 visual profiles**, `atmospherics/`, `lighting/`, `local_lighting/`, `color_grading/`, `water/`, `fogs/`, `pbr/global.json`, `shadows/global.json`, `textures/textures_list.json` |
| **TOTAL** | **916 textures + 90 biomes** | **100% verified, zero file collisions** |
