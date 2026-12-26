# Vibrant Ultra — PBR & Vibrant Visuals for Minecraft: Bedrock Edition

**Vibrant Ultra** is a complete, schema-verified **Illustrated-HD PBR & Vibrant Visuals Resource Pack** engineered specifically for **Minecraft: Bedrock Edition (`1.21.120+`, `1.21.130`, and `1.26.x`)** on Android, iOS, Windows, and Consoles — with **zero experimental toggles** and **zero fake or unsupported shader files**.

Built from scratch against official `Mojang/bedrock-samples` (`v1.26.70.3`), the pack delivers **916 unique PBR-enabled textures** across 3 Android-ready quality tiers (**2,748 tier texture sets** total), **36 seamlessly looping animated flipbooks**, **159 UV-exact passive, hostile, and boss mob overhauls**, and **90 per-biome Vibrant Visuals configurations** spanning **34 distinct Overworld, Ocean, Cave, Nether, and End visual profiles**.

---

## Visual Showcase Previews

All preview renders below are generated directly from the pack's actual Albedo, MER/MERS, and DirectX tangent-space Normal maps:

| Showcase | Preview |
|---|---|
| **Overworld Blocks & PBR Breakdown** *(Grass, Deepslate, Ores, Copper, Woods, Sculk + Albedo / Normal / MER / Lit strip)* | ![Overworld Blocks PBR Showcase](previews/01_overworld_blocks_pbr_showcase.png) |
| **Water, Sky & Day/Night Cycle** *(Rayleigh/Mie dawn, noon, sunset, 4×2 cratered moon, clouds, waves & underwater caustics)* | ![Water Sky Day Night Showcase](previews/02_water_sky_day_night_showcase.png) |
| **Nether & End Dimensions** *(Crimson/Warped Nylium, Gilded Blackstone, Lava, Soul Fire, End Stone, Purpur, Obsidian, End Portal)* | ![Nether and End Dimensions Showcase](previews/03_nether_end_dimensions_showcase.png) |
| **Passive, Hostile & Boss Mobs** *(Ender Dragon, Wither, Warden bioluminescence, Creeper, Enderman, Blaze, Wolf, Fox, Sniffer, Armadillo)* | ![Mobs Overhaul Showcase](previews/04_mobs_overhaul_showcase.png) |
| **12 Wood Families, Plants & Building Palette** *(Oak through Pale Oak, Bamboo, Crimson, Warped, Flowers, Stained Glass, Wool, Metals)* | ![Wood Plants Building Showcase](previews/05_wood_plants_building_showcase.png) |
| **Quality Subpack Comparison** *(Ultra 1028×1028 vs. Vibrant 256×256 Recommended Mobile vs. Performance 128×128 Lightweight)* | ![Quality Profiles Comparison](previews/06_quality_profiles_comparison.png) |

---

## Key Features & Verified Scope

- **916 Verified Unique Textures** (`format_version: "1.21.30"` `.texture_set.json`):
  - **123 Natural Terrain & Ore Blocks**: Biome-tinted grayscale grass (`grass_side` overlay alpha mask preserved), wet glossy mud/farmland, wind-rippled quartz sand, carved sandstones, deepslate & tuff families, high-SSS crystalline snow/ice, dripstone, sculk, and all 18 Overworld/Deepslate/Nether ores + Ancient Debris + raw metal blocks.
  - **249 Wood & Botanical Textures**: All 12 wood families (Oak, Spruce, Birch, Jungle, Acacia, Dark Oak, Mangrove, Cherry, Pale Oak, Bamboo, Crimson, Warped — logs, tops, stripped, planks, leaves/carried/opaque, doors, trapdoors, saplings), 26 flowers, crops, foliage, moss, vines, and mushrooms.
  - **313 Building, Nether, End & Chest Textures**: Masonry, stone bricks, Carrara quartz, all 16 terracotta/concrete/concrete powder/woven wool/stained glass colors, 4-stage physically oxidizing Copper (44 variants including grates & emissive bulbs), precious metals & gems, workstations & redstone, all 5 UV-exact world Chest entity textures, full Nether & End overhauls, and 6 MERS Froglights.
  - **36 Animated Flipbook Strips**: 3D-periodic seamlessly looping water, lava, fire, soul fire, Nether portal, sea lantern, prismarine, magma, 6 lantern types, campfires, lit furnaces, crimson/warped stems, sculk sensors/catalysts/shriekers, and respawn anchor (`blend_frames: true`).
  - **109 Passive & Friendly Mob Textures**: All 19 families (Cow, Sheep dye-alpha, Pig, Chicken, 11 Horses/markings, Donkey, Mule, 14 Rabbits, 22 Cats+tame, 27 Wolves+angry+tame, Fox/Arctic Fox, 7 Pandas, Polar Bear, Goat, Camel, Sniffer, Armadillo, 4 Bees, Iron Golem).
  - **50 Hostile & Boss Mob Textures**: All 30+ families including UV-exact **Ender Dragon** (interlocking obsidian Voronoi scales, veined wings, metallic spine spikes, glowing magenta eyes + crystalline dissolve), **Wither** (+ invulnerable & armor shield), **Warden** (+ all 6 bioluminescent heart/tendril/ear/pulsating-spot layers), **Ghast / Ghast Shooting** (`1028×514` exact with `alpha=0` fullbright crimson eyes/mouth), **Witch** (`514×1028` portrait with brass buckle & glowing emerald gem), **Guardian / Elder Guardian**, **Breeze**, **Creaking**, **Ravager**, **Illagers**, **Piglins / Hoglins**, **Blaze**, **Magma Cube**, **Slime**, **Phantom**, **Spider / Cave Spider**, **Enderman**, **Creeper**, **Skeleton / Stray / Bogged / Wither Skeleton**, and **Zombie / Husk / Drowned**.
  - **36 Environment, Sky, Colormap, Particle & Caustic Assets**: `sun`, `sun_vv`, 4×2 cratered `moon_phases`, seamless `clouds`, UV-aligned `weather`, `end_sky`, `end_flash`, `end_portal`, `endercrystal`, 8 enhanced `256×256` biome colormaps, 4 PBR particle sheets, enchantment glints, 10 `destroy_stage` crack overlays, and a custom 16-frame 3D Voronoi `water_caustics` strip.
- **Native Vibrant Visuals Suite (`min_engine_version: [1, 21, 120]`)**:
  - **90/90 `biomes/*.client_biome.json`** across **34 visual profiles** (preserving every vanilla sound, music, foliage, grass, and precipitation component).
  - **22** atmospheric scattering profiles (`1.21.40`), **14** directional/ambient lighting profiles (`1.21.80`, uniform `12.0°` orbital shadow angle), **12** filmic HDR color-grading profiles (`1.21.90`, uniform `generic` tone mapper), **11** physically modeled optical water profiles (`1.21.120`, zero deprecated `sampleWidth`), **33** distance + volumetric fog profiles (`1.21.90` with `henyey_greenstein_g` god-rays), **36** curated local point/static light colors (`1.21.120`), global PBR fallbacks (`1.21.40`), and `soft_shadows` (`1.21.80`).
- **Empirically Verified DirectX Normal & MERS Standards**:
  - Tangent-space normal maps use Bedrock's verified **DirectX (`-Y` green-down)** convention, unit-normalized with periodic wrapping on tileable blocks and EDT border height-bleeding on entity UV islands.
  - 4-channel **MERS** textures enforce Bedrock's per-pixel Metalness vs. Subsurface Scattering mutual exclusion across all 3 subpack resolutions using channel-independent resizing (preventing RGBA alpha-premultiplication corruption).

---

## Texture Resolution Architecture

Vibrant Ultra ships **three subpack tiers** in one zero-duplication layout (Root pack holds `Ultra` masters; `subpacks/ultra/` overrides only Vibrant Visuals JSON configs):

| Asset Class | Vanilla UV Size | **Ultra (Root Master)** `memory_tier: 24` | **Vibrant (Mobile Recommended)** `memory_tier: 12` | **Performance (Lightweight)** `memory_tier: 4` | Aspect / GPU Safety Constraint |
|---|---:|---:|---:|---:|---|
| Standard Static Blocks | `16 × 16` | **`1028 × 1028`** | `256 × 256` | `128 × 128` | Exact `1028×1028` master; seamless periodic edges |
| Short Flipbooks (`2–7` frames) | `16 × 16N` | **`1028 × 1028N`** *(≤ 7196px)* | `256 × 256N` | `128 × 128N` | Strictly `≤ 8192px` tall (`GL_MAX_TEXTURE_SIZE`) |
| 8-Frame Flipbooks *(Campfires, Sculk Catalyst)* | `16 × 128` | **`1024 × 8192`** | `256 × 2048` | `128 × 1024` | Exact `8192px` GPU texture ceiling |
| Long Flipbooks *(Water, Lava, Fire, Portal, Sculk)* | `16 × 512` / `32 × 1024` | **`512 × 512N`** *(10–16f, ≤ 8192px)* | `256 × 256N` | `128 × 128N` *(8–10f)* | Smooth `blend_frames: true` loop, strictly `≤ 8192px` |
| Square Mobs & Entities | `64×64` – `256×256` | **`1028 × 1028`** *(32×32 → `512×512`)* | `256 × 256` | `128 × 128` | Exact vanilla UV island alignment |
| Landscape 2:1 Mobs, Double Chests & `moon_phases` | `64×32` / `128×64` | **`1028 × 514`** | `256 × 128` | `128 × 64` | Preserves 2:1 UV aspect ratio (`moon_phases`: 4×2 grid) |
| Portrait 1:2 Mob (`witch.png`) | `64 × 128` | **`514 × 1028`** | `128 × 256` | `64 × 128` | Preserves exact 1:2 UV aspect ratio |
| Environment & Destroy Overlays | `16×16` – `64×64` | `512 × 512` *(or aspect)* | `256 × 256` | `128 × 128` | Exact UV grid alignment (`weather.png`, `sun`, etc.) |
| Biome Colormaps (`textures/colormap/*.png`) | `256 × 256` | `256 × 256` | `256 × 256` | `256 × 256` | Fixed 256×256 Bedrock biome LUT coordinates |
| Custom Water Caustics Strip | *(custom 16f)* | `256 × 4096` | `128 × 2048` | `64 × 1024` | Vertical square-frame strip (`textures_list.json`) |
| **Tangent-Space Normal Maps** | — | **Enabled (`1028px`)** | **Enabled (`256px`, re-normalized)** | **Omitted** *(saves ~40–50% VRAM)* | DirectX `-Y` green-down; omitted cleanly in `.texture_set.json` |

> **Honest Android Hardware Note:** `1028 × 1028` full-PBR textures are **not lightweight** (~16.9 MB uncompressed RGBA8 + mipmaps per 3-map block texture, with minor NPOT padding overhead on some mobile drivers). For mainstream 4–8 GB Android phones, select the **Vibrant (`256 × 256`)** subpack or install the lightweight **`VibrantUltra_Bedrock_Mobile_Vibrant_256x.mcpack`** package. See [`docs/PERFORMANCE_PROFILES.md`](docs/PERFORMANCE_PROFILES.md) for the complete VRAM breakdown.

---

## Honest 3-Tier Compatibility Summary

| Tier | Category | Unmodded Bedrock Android (`1.21.120+`)? | Included in Vibrant Ultra? |
|---|---|---|---|
| **Tier 1** | Standard Resource Pack (HD textures, animated flipbooks, sky/moon/clouds/weather, biome colormaps, distance fog, subpacks) | **Yes — ALL devices** (Simple, Fancy, or Vibrant Visuals) | **Yes (100%)** |
| **Tier 2** | Native Vibrant Visuals / PBR (MER/MERS + DirectX normals, atmospheric scattering, volumetric fog/god-rays, soft shadows, 36 colored local lights, animated water waves/reflections/caustics, HDR color grading, 90 biome profiles) | **Yes — Supported Android GPUs** (Adreno 640+, Mali-G68/G77+, Immortalis, Xclipse) with Vibrant Visuals enabled | **Yes (100%)** |
| **Tier 3** | External Mod Shaders (custom `.material.bin` / `.glsl` / `.hlsl` waving grass vertex shaders, SSGI, POM ray-marching, Java OptiFine/Iris post-processing) | **No** (requires third-party patched APKs / loaders) | **No — ZERO fake shader files shipped** |

---

## Quick-Start Installation & Deliverables

Packaged deliverables live in `dist/`:

1. **`dist/VibrantUltra_Bedrock_Full_1028x.mcpack`** — Complete master `.mcpack` containing `Ultra` (`1028×1028` root) + `Vibrant` (`256×256` subpack) + `Performance` (`128×128` subpack). Recommended for flagship 12–16 GB Android phones/tablets and Windows Bedrock PCs.
2. **`dist/VibrantUltra_Bedrock_Mobile_Vibrant_256x.mcpack`** — Streamlined Android-friendly `.mcpack` (independent UUID v4) promoting `Vibrant` (`256×256`) as root with the `Performance` (`128×128`) subpack and 100% identical Vibrant Visuals lighting, water, fog, and biome configs. Recommended for 4–8 GB Android devices.
3. **`dist/VibrantUltra_Bedrock_Complete_Project.zip`** — Full project archive containing the unpacked resource pack (`VibrantUltraBedrock/`), procedural Python/C generator sources (`generator/`), rendered showcases (`previews/`), documentation (`README.md`, `docs/`), and QA audit report (`ref/validation_report.json`).

**Quick Android Steps:**
1. Tap the `.mcpack` file on Android and choose **Open with Minecraft** (or extract manually — see guide below).
2. Go to **Settings → Video → Graphics Mode** and select **Vibrant Visuals**.
3. Go to **Settings → Global Resources → My Packs**, activate **Vibrant Ultra**, move it to the **top** of Active Packs, tap the **gear icon** to pick your quality tier (**Ultra**, **Vibrant**, or **Performance**), and restart Minecraft.

---

## Detailed Documentation

- [**Android Installation Guide (`docs/INSTALLATION_ANDROID.md`)**](docs/INSTALLATION_ANDROID.md) — Direct `.mcpack` import, Android 11–16 Scoped Storage manual installation, enabling Vibrant Visuals, switching subpacks, and troubleshooting.
- [**Compatibility & Technical Limitations (`docs/COMPATIBILITY_AND_LIMITATIONS.md`)**](docs/COMPATIBILITY_AND_LIMITATIONS.md) — Full 3-Tier honesty classification, Bedrock `1.21.120+`–`1.26.x` schema compatibility, supported Android GPUs, and engine constraints.
- [**Performance Profiles & Android VRAM Analysis (`docs/PERFORMANCE_PROFILES.md`)**](docs/PERFORMANCE_PROFILES.md) — Ultra vs. Vibrant vs. Performance tuning, honest `1028 × 1028` VRAM & NPOT (`1028` vs `1024`) math, `GL_MAX_TEXTURE_SIZE ≤ 8192px` flipbook safety, and device recommendations.
- [**Complete Asset & Biome Catalog (`docs/ASSET_CATALOG.md`)**](docs/ASSET_CATALOG.md) — Complete inventory of all 916 PBR textures across 7 categories, 34 biome visual profiles covering all 90 vanilla biomes, 36 local light emitters, and release package overview.
