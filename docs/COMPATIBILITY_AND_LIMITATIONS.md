# Compatibility, Technical Standards & Honest Limitations

**Vibrant Ultra** is engineered with strict technical honesty: every single file in the pack uses **documented, verified native Minecraft: Bedrock Edition (`1.21.120+`) schemas**. We never ship fake, non-functional, or mod-only shader files, and we clearly separate what works natively on unmodded Android from what requires third-party rendering mods.

---

## Strict 3-Tier Honesty Classification

### Tier 1 — Standard Minecraft: Bedrock Edition Resource Pack Features
**Compatibility:** Works natively on **ALL Android devices** running Minecraft Bedrock `1.21.120+` in **Simple**, **Fancy**, and **Vibrant Visuals** graphics modes.

- High-resolution illustrated-HD textures for **916 unique assets**: terrain blocks, ores, all 12 wood families, plants/flowers, building/Nether/End blocks, 5 world chest entities, 109 passive mob variants, 50 hostile & boss mob textures, particles, enchantment glints, and 10 progressive block `destroy_stage` crack overlays.
- **36 smoothly looping vertical flipbook animations** (`textures/flipbook_textures.json` with `blend_frames: true`) for water, lava, fire, soul fire, portals, sea lanterns, prismarine, magma, 6 lantern types, campfires, lit furnaces, crimson/warped stems, sculk, and respawn anchors.
- Enhanced sky & weather textures (`sun.png`, `moon_phases.png` 4×2 cratered phases, `clouds.png`, `weather.png`, `end_sky.png`, `end_portal.png`, `endercrystal.png`).
- **8 calibrated `256 × 256` biome tint colormaps** (`grass`, `foliage`, `birch`, `evergreen`, `swamp_grass`, `swamp_foliage`, `mangrove_swamp_foliage`, `dry_foliage`).
- Distance-based biome & dimension fog (`fogs/*.json` `distance` block) and biome water/grass/foliage appearance (`biomes/*.client_biome.json`).
- Native multi-resolution quality switching via `manifest.json` `subpacks` (`Ultra`, `Vibrant`, `Performance`).

---

### Tier 2 — Native Vibrant Visuals / PBR Features
**Compatibility:** Works natively on **unmodded Minecraft: Bedrock Edition (`1.21.120+`, `1.21.130`, `1.26.x`)** with **Settings → Video → Graphics Mode → Vibrant Visuals** enabled (`"capabilities": ["pbr"]`, zero experimental toggles).

**Supported Android GPUs (Mojang Vibrant Visuals Hardware Requirements):**
- **Qualcomm Adreno:** Adreno 640 and newer (Snapdragon 855, 865, 888, 8 Gen 1/2/3, 8 Elite, 7+ Gen 2/3, 7 Gen 3)
- **ARM Mali / Immortalis:** Mali-G68, Mali-G77, Mali-G78, Mali-G610/G710, Immortalis-G715/G720/G925 (Vulkan / OpenGL ES 3.1+)
- **Samsung Xclipse:** Xclipse 530 / 920 / 940 / 950 (Exynos 2200 / 2400 / 1480+)
- **Non-Android Platforms:** Also fully compatible with iOS/iPadOS (Apple A12+), Windows Bedrock (DX12), and current-gen consoles supporting Vibrant Visuals.

**Verified Native Vibrant Visuals Systems Included:**

| System | Pack Path | Verified `format_version` | What It Delivers |
|---|---|---:|---|
| **PBR Texture Sets** | `textures/**/*.texture_set.json` | `"1.21.30"` | Per-pixel Albedo + **MER** (RGB: Metalness, Emissive, Roughness) or **MERS** (RGBA: + Subsurface Scattering for foliage, skin, fur, snow, ice, water, slime, wool, froglights) + **DirectX (`-Y` green-down)** tangent-space Normal maps. |
| **Atmospheric Scattering** | `atmospherics/*.json` *(22 profiles)* | `"1.21.40"` | Keyframed Rayleigh scattering, Sun & Moon Mie scattering, solar glare lobe shape, and rich zenith/horizon gradients across dawn, noon, golden-hour sunset, twilight, and moonlit night. |
| **Directional & Ambient Lighting** | `lighting/*.json` *(14 profiles)* | `"1.21.80"` | Calibrated lux illuminance (`directional_lights.orbital.sun` / `moon`, uniform `orbital_offset_degrees: 12.0` across all biomes for smooth cross-biome blending), End cosmic flash (`directional_lights.flash`), emissive desaturation, indirect sky bounce, and dark cave ambient. |
| **Custom Local / Point Lighting** | `local_lighting/local_lighting.json` | `"1.21.120"` | 36 curated RGB `point_light` and `static_light` block emitters (warm torches/lanterns/campfires, cyan soul fire/lanterns, verdigris copper torches/lanterns, ruby redstone, sea lanterns, shroomlight, froglights, lava/magma, crying obsidian, portals, beacons). Replaces deprecated `point_lights/global.json`. |
| **HDR Color Grading & Tone Mapping** | `color_grading/*.json` *(12 profiles)* | `"1.21.90"` | Filmic HDR `"generic"` tone mapping (uniform across all biomes to prevent blend snaps) + tuned Shadows/Midtones/Highlights contrast, gain, saturation, and Kelvin color temperature per biome. |
| **Physically-Modeled Water** | `water/*.json` *(11 profiles)* | `"1.21.120"` | Optical water absorption via CDOM, Chlorophyll, and Suspended Sediment concentrations, multi-octave procedural waves (24 / 14 / 6 octaves by subpack), screen-space reflections (SSR), IBL, and custom 16-frame animated underwater caustics (`textures/environment/water_caustics`). Strictly omits removed `sampleWidth` key! |
| **Volumetric Fog & Light Shafts** | `fogs/*.json` *(33 profiles)* | `"1.21.90"` | Combines Tier 1 distance fog with Tier 2 height-bounded volumetric density, RGB media scattering/absorption, and forward-scattering `henyey_greenstein_g` for sunbeams and underwater depth shafts. |
| **Global PBR Fallbacks** | `pbr/global.json` | `"1.21.40"` | Calibrated fallback MERS values for any untextured vanilla or add-on blocks, actors, particles, and items. |
| **Shadow Stylization** | `shadows/global.json` | `"1.21.80"` | Native `"soft_shadows"` matching our illustrated-HD art style across all 3 profiles. |
| **All 90 Vanilla Client Biomes** | `biomes/*.client_biome.json` *(90 files)* | `"1.21.120"` | Overrides all 90 vanilla biomes across **34 visual profiles** (required since 1.21.90+ so per-biome vanilla defaults don't shadow pack globals) while faithfully preserving every vanilla sound, music, foliage, grass, dry foliage, and precipitation component. |

---

### Tier 3 — Features Requiring External Rendering Modifications (NOT Supported Natively & NOT Included)

On **unmodded Minecraft: Bedrock Edition for Android**, Mojang's RenderDragon engine **does not load custom user shaders**. The following effects are **NOT** possible in a standard `.mcpack` and are **NOT claimed or faked** by Vibrant Ultra:

- Custom RenderDragon compiled shaders (`.material.bin`) or custom **GLSL / HLSL / BGFX** vertex/fragment shader programs (`.glsl`, `.fsh`, `.vsh`, `.hlsl`).
- Physically **waving vertex-displaced grass, leaves, or crops** (requires custom vertex shaders).
- **Parallax Occlusion Mapping (POM)** ray-marched height displacement (Vibrant Visuals uses tangent-space normal mapping; `heightmap` is not supported on entities/items and is mutually exclusive with `normal`).
- **Screen-Space Global Illumination (SSGI)**, custom depth-of-field (DoF), motion blur, lens flares, or Java Edition **OptiFine / Iris / Complementary / SEUS** custom post-processing pipelines.
- Achieving Tier 3 effects on Android requires third-party patched APKs or external RenderDragon injectors (e.g., MB Loader / BetterRenderDragon), which are unsupported by Mojang and outside the scope of a safe, unmodded resource pack.

**Zero Fake Shader Guarantee:** Programmatically verified (`generator/validate.py --all`) that **0** `.glsl`, `.fsh`, `.vsh`, `.hlsl`, or `.material.bin` files exist anywhere in Vibrant Ultra.

---

## Verified Bedrock Version & Engine Compatibility Matrix

| Minecraft: Bedrock Version | Compatibility Status | Notes |
|---|---|---|
| **1.21.120** *(Minimum)* | **Full Native Support** | `manifest.json` sets `"min_engine_version": [1, 21, 120]`, `format_version: 2`, `"capabilities": ["pbr"]`. Zero `1.26.0`-only keys (omits `biome_water_color_contribution` and scalar-keeps `ambient`/`sky` in lighting JSONs so `1.21.120` parses cleanly without warnings!). |
| **1.21.130** | **Full Native Support** | All schemas forward-compatible; procedural Rayleigh/Mie sky preserved (no static Overworld cubemap overriding dynamic sunsets). |
| **1.26.x** *(Verified against `bedrock-samples v1.26.70.3`)* | **Full Native Support** | Verified 100% file path, UV layout, entity geometry, and Vibrant Visuals schema parity against official `v1.26.70.3` vanilla assets. |
| **1.21.0 – 1.21.11x** | Not Targeted | Older clients predate `local_lighting` (`1.21.120`) and the `1.21.120` `water` schema removal of `sampleWidth`; update Minecraft to `1.21.120+`. |

---

## Critical Bedrock Engine Invariants Verified by QA

To guarantee zero `CONTENT_ERROR` log warnings and zero visual regressions in-game, every single asset passes automated validation (`ref/validation_report.json`) for these verified Bedrock behaviors:

1. **DirectX (`-Y` Green-Down) Normal Convention:** Empirically calibrated against Mojang's shipping `water_still_grey_normal.tga` and `lava_still_normal.tga` — flat = `(128, 128, 255)`, top slope `G < 128`, bottom slope `G > 128`, unit-normalized across Ultra and re-normalized after downscaling to Vibrant.
2. **MERS Metalness vs. Subsurface Mutual Exclusion:** Bedrock compares `R (Metalness)` vs. `A (Subsurface)` per pixel and discards the smaller value; every MERS texture enforces `R = 0` wherever `A > 0` and `A = 0` wherever `R > 0` across all 3 subpack resolutions (using channel-independent resizing to prevent Pillow RGBA alpha-premultiplication from zeroing Roughness/Metalness when `A = 0`).
3. **Biome-Tinted Grayscale & Overlay Masks:** All biome-tinted foliage/grass/water textures (`grass_top`, `leaves_oak/spruce/birch/jungle/acacia/big_oak/mangrove`, `tallgrass`, `fern`, `vine`, `waterlily`, `water_still_grey`, etc.) are strictly neutral grayscale (`R ≈ G ≈ B`) so Bedrock's biome tint never double-muddies them, while `*_carried`, `cherry_leaves`, `pale_oak_leaves`, and `azalea_leaves` remain pre-colored. `grass_side.png` preserves full untinted brown dirt RGB under `alpha = 0` and neutral grayscale grass overhang at `alpha = 255`.
4. **Entity Emissive-Alpha & Dye-Alpha Semantics:**
   - **Emissive-alpha hostile mobs:** Discrete vanilla alpha masks preserved strictly across all 3 resolutions (`spider` / `cave_spider` / `enderman` `alpha = 3`, `phantom` `alpha = 18`, `magmacube` `alpha = 29 / 126`, `blaze` `alpha = 90`, `drowned` `alpha = 191..208`, and `ghast_shooting` `alpha = 0` fullbright crimson eyes/mouth with full RGB preserved!) alongside MERS Green-channel glow for Vibrant Visuals.
   - **Dye-alpha passive mobs:** Exact discrete alpha masks preserved on `sheep` (`0 / 3 / 255`), all 11 tame `cat/*_tame` (`0 / 4 / 255`), and all 9 tame `wolf/*_tame` (including `alpha = 1` on 1.20.5+ wolf variants) with neutral grayscale dyeable wool/collars.
5. **Cross-Biome Blend Invariants:** Every lighting JSON uses identical `orbital_offset_degrees` (`12.0`), every color grading JSON uses identical `tone_mapping.operator` (`"generic"`), and every water JSON within a subpack uses identical `waves.enabled` (`true`) and identical `caustics` settings — preventing abrupt visual snaps when walking across biome borders.
