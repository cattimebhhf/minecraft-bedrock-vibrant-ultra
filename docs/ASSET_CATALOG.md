# Complete Asset & Biome Catalog — Vibrant Ultra

Every asset path, UV dimension, PBR mode (`MER` vs. `MERS`), tint/alpha semantic flag, and client biome identifier in **Vibrant Ultra** is verified against official `Mojang/bedrock-samples` (`v1.26.70.3`) in [`ref/vanilla_inventory.json`](../ref/vanilla_inventory.json) with **zero missing vanilla references** and **zero overlapping paths**.

---

## Master Inventory Summary

| # | Category | Unique Textures | Tier Sets *(Ultra + Vibrant + Perf)* | PBR Mode Breakdown | Key Highlights |
|---:|---|---:|---:|---|---|
| 1 | **Natural Terrain & Ores** | **123** | 369 | 34 MERS / 89 MER *(13 emissive)* | Grayscale biome grass + `grass_side` overlay mask, wet mud/farmland, sand/sandstone, stone/deepslate/tuff, snow/ice SSS, dripstone, sculk, all 18 ores + Ancient Debris + raw metals |
| 2 | **Wood Families & Plants** | **249** | 747 | 152 MERS / 97 MER *(6 emissive)* | All 12 wood families (Oak through Pale Oak, Bamboo, Crimson, Warped), biome-tinted & pre-colored leaves, 26 flowers, crops, foliage, moss, vines, mushrooms |
| 3 | **Building, Nether, End & Chests** | **313** | 939 | 60 MERS / 253 MER *(46 emissive)* | Masonry, quartz, 16× terracotta/concrete/powder/wool/stained glass, 44 4-stage Copper variants, precious metals/gems, 99 utility/workstations, 5 world Chest entities, Nether & End blocks, 6 Froglights |
| 4 | **Animated Flipbooks** | **36** | 108 | 16 MERS / 20 MER *(32 emissive)* | 3D-periodic looping water, lava, fire, soul fire, portal, sea lantern, prismarine, magma, 6 lanterns, campfires, lit furnaces, crimson/warped stems, sculk, respawn anchor (`≤ 8192px`) |
| 5 | **Passive & Friendly Mobs** | **109** | 327 | 108 MERS / 1 MER | All 19 families: Cow, Sheep (dye-alpha), Pig, Chicken, Horses/Donkey/Mule, 14 Rabbits, 22 Cats, 27 Wolves, Foxes, 7 Pandas, Polar Bear, Goat, Camel, Sniffer, Armadillo, Bees, Iron Golem |
| 6 | **Hostile & Boss Mobs** | **50** | 150 | 24 MERS / 26 MER *(26 emissive)* | All 30+ families incl. Ender Dragon + exploding, Wither + invulnerable + armor, Warden + all 6 bioluminescent layers, Ghast + shooting, Witch `514×1028`, Guardians, Breeze, Creaking, Illagers, Ravager, Piglins, Blaze, Magma Cube, Slime, Phantom, Spiders, Enderman, Creeper, Skeletons, Zombies |
| 7 | **Environment, Sky, Colormaps & Particles** | **36** | 108 | 35 vanilla env + 1 custom `water_caustics` | Sun (`sun`, `sun_vv`), 4×2 cratered Moon, Clouds, Weather, End Sky/Flash/Portal/Crystal, 8 `256×256` colormaps, 4 PBR particle sheets, 2 glints, 10 destroy cracks, 16-frame `water_caustics` |
| — | **Vibrant Visuals Configs & Biomes** | **90 Biomes + 94 VV JSONs** | Tuned across all 3 subpacks | Native `1.21.120+` VV | 90 `biomes/*.client_biome.json` mapped to **34 visual profiles**, 22 atmospherics, 14 lighting, 12 color grading, 11 water, 33 volumetric fogs, 36 local light emitters, `pbr/global.json`, `shadows/global.json` |
| | **GRAND TOTAL** | **916 Textures + 90 Biomes** | **2,748 Tier Texture Sets** | **0 fake shader files** | **100% Native Bedrock `1.21.120+` Compliant** |

---

## Detailed Breakdown by Category

### 1. Natural Terrain & Ores (`123` textures — `1028 × 1028` Ultra)

| Subcategory | Count | Representative Textures & PBR Materials |
|---|---:|---|
| **Stone & Cave Strata** | 24 | `stone`, `cobblestone`, `cobblestone_mossy`, `stone_slab_top` (smooth stone), granite/diorite/andesite (+ polished), calcite, bedrock, 10 cutout `pointed_dripstone_*`, dripstone block |
| **Ores** | 20 | Coal, Iron, Copper, Gold, Redstone (emissive), Emerald, Diamond, Lapis (both stone + `deepslate/deepslate_*_ore`), `quartz_ore`, `nether_gold_ore`, `ancient_debris_side/top` (faceted crystal clusters + metallic veins) |
| **Grass, Dirt & Soils** | 17 | Neutral grayscale `grass_top`, `grass_side` (`overlay_alpha_mask` preserving dirt RGB under `alpha=0` + grayscale overhang at `alpha=255`), `grass_carried`, `dirt`, `coarse_dirt`, `dirt_podzol_*`, `dirt_with_roots`, `mycelium_*`, `farmland_dry/wet` (glossy wet roughness) |
| **Deepslate Family** | 12 | `deepslate/deepslate`, `deepslate_top`, `cobbled_deepslate`, `polished_deepslate`, `deepslate_bricks`, `cracked_deepslate_bricks`, `deepslate_tiles`, `cracked_deepslate_tiles`, `chiseled_deepslate`, `reinforced_deepslate_*` |
| **Static Sculk** | 12 | `sculk_catalyst_*`, `sculk_sensor_*`, `sculk_shrieker_*`, `calibrated_sculk_sensor_*` (deep organic sculk gloss + bioluminescent cyan emissive accents) |
| **Sandstone Family** | 10 | Regular & Red `sandstone_top`, `bottom`, `normal` (side), `smooth`, `carved` (Creeper/Wither relief) |
| **Snow & Ice (MERS SSS)** | 9 | `snow`, `powder_snow`, `ice`, `ice_packed`, `blue_ice`, `frosted_ice_0..3` (high subsurface scattering + crystalline specular micro-facets) |
| **Tuff Family** | 7 | `tuff`, `polished_tuff`, `tuff_bricks`, `chiseled_tuff`, `chiseled_tuff_top`, `chiseled_tuff_bricks` |
| **Mud & Clay** | 6 | `mud` (wet glossy), `packed_mud`, `mud_bricks`, `muddy_mangrove_roots_*`, `clay` |
| **Sand & Gravel** | 3 | Wind-rippled sparkling quartz `sand`, `red_sand`, faceted river-pebble `gravel` |
| **Raw Metal Blocks** | 3 | `raw_iron_block`, `raw_copper_block`, `raw_gold_block` (high metallic nuggets embedded in rocky matrix) |

---

### 2. Wood Families & Botanical Plants (`249` textures — `1028 × 1028` Ultra)

- **All 12 Wood Families (`137` textures):**
  - **Overworld Trees (10 families):** `wood_oak` (12), `wood_spruce` (12), `wood_birch` (12), `wood_jungle` (12), `wood_acacia` (12), `wood_dark_oak` (12), `wood_mangrove` (15, incl. roots), `wood_cherry` (11, pre-colored blossom leaves), `wood_pale_oak` (11, pre-colored pale leaves), `wood_bamboo` (14, mosaic + stalks).
  - **Nether Huge Fungi (2 families under `huge_fungus/`):** `wood_crimson` (7), `wood_warped` (7) — paired with animated glowing stems in Category 4.
  - Each family features anisotropic bark fissures, concentric heartwood log rings, hand-planed plank grain, beveled doors/trapdoors, saplings, and MERS leaf subsurface scattering (strictly neutral grayscale on biome-tinted leaves like `leaves_oak`, `leaves_spruce`, `leaves_birch`, `leaves_jungle`, `leaves_acacia`, `leaves_big_oak`, `mangrove_leaves` + `_opaque`).
- **Foliage, Moss, Vines & Azalea (`39` textures):** `tallgrass`, `fern`, `double_plant_*`, `reeds`, `vine`, `waterlily` (+ `_carried` pre-colored variants), `moss_block`, `pale_moss_block`, `pale_hanging_moss*`, `azalea_*`, `glow_lichen` (emissive), `big_dripleaf_*`, `spore_blossom`, `pink_petals`.
- **Crops (`30` textures):** Multi-stage `wheat_stage_0..7`, `carrots_stage_0..3`, `potatoes_stage_0..3`, `beetroots_stage_0..3`, `sweet_berry_bush_stage0..3`, `nether_wart_stage_0..2`, `cocoa_stage_0..2`, `torchflower_crop_*`.
- **Flowers (`26` textures):** Complete Overworld wildflower suite (`flower_dandelion`, `flower_rose`, `flower_blue_orchid`, `flower_allium`, `flower_houstonia`, 4 tulips, `flower_oxeye_daisy`, `flower_cornflower`, `flower_lily_of_the_valley`, `flower_wither_rose`, `torchflower`, `eyeblossom` open/closed, 2-block sunflowers/lilacs/peonies/rose bushes).
- **Produce & Mushrooms (`17` textures):** `cactus_*`, `pumpkin_*`, `carved_pumpkin`, `jack_o_lantern` (emissive), `melon_*`, `hay_block_*`, `mushroom_red/brown`, giant mushroom caps & stems.

---

### 3. Building, Nether, End & World Chests (`313` textures — `1028 × 1028` / `1028 × 514` Ultra)

| Subcategory | Count | Representative Textures & PBR Materials |
|---|---:|---|
| **Utility, Workstations & Redstone** | 99 | `crafting_table_*`, `furnace_*`, `blast_furnace_*`, `smoker_*`, `bookshelf` (gold-leaf spines), `chiseled_bookshelf_*`, `enchanting_table_*` (velvet + diamond corners), `anvil_*`, `smithing_table_*`, `barrel_*`, `lectern_*`, `loom_*`, `cartography_table_*`, `stonecutter_*`, `grindstone_*`, `cauldron_*`, `bell_*`, `tnt_*`, `beehive_*`, `honeycomb_block`, `honey_block` / `slime` (MERS), `sponge`, `bone_block_*`, `torch_on`, `soul_torch`, `copper_torch`, `redstone_torch_*`, `redstone_lamp_*`, `piston_*`, `observer_*`, `dispenser/dropper`, `repeater/comparator`, `rail_*`, `iron_bars`, `chain`, `ladder` |
| **4-Stage Physically Oxidizing Copper** | 44 | All 4 stages (`copper`, `exposed`, `weathered`, `oxidized`) across solid blocks, `cut_copper`, `chiseled_copper`, cutout `copper_grate`, `copper_door_*`, `copper_trapdoor`, and 4-state emissive `copper_bulb*` — physically transitioning from high-metal polished copper (`M≈0.94, R≈0.27`) to matte verdigris patina (`M≈0.04, R≈0.83`) |
| **Nether Overhaul** | 34 | `netherrack` (ember micro-fissures), `soul_sand`, `soul_soil`, `basalt_*`, `polished_basalt_*`, `blackstone*`, `gilded_blackstone` (metallic gold nuggets), `chiseled_polished_blackstone`, `nether_brick`, `red_nether_brick`, `chiseled_nether_bricks`, `cracked_nether_bricks`, `shroomlight` (emissive), `crimson/warped_nylium_*`, `nether_wart_block`, `warped_wart_block`, Nether roots/fungi/sprouts |
| **End & Luminous Blocks** | 19 | `end_stone`, `end_bricks`, `purpur_block`, `purpur_pillar*`, `chorus_plant/flower*`, `dragon_egg` (scaled), `end_rod` (emissive), `endframe_*` (+ glowing eye), `ochre/verdant/pearlescent_froglight_*` (6 emissive MERS faces) |
| **Glass & Stained Glass** | 18 | Clear `glass`, `tinted_glass`, plus all 16 stained glass colors (mirror-glossy `R≈0.06`, clean beveled leaded frames) |
| **Terracotta, Concrete, Powder & Wool** | 65 | `hardened_clay` + 16 glazed/stained terracotta (17), 16 `concrete_*`, 16 `concrete_powder_*`, 16 woven MERS `wool_colored_*` (using Bedrock's verified `silver` name for Light Gray) |
| **Precious Metals, Gems & Minerals** | 16 | `iron_block`, `gold_block`, `diamond_block`, `emerald_block`, `lapis_block` (pyrite flecks), `redstone_block` (emissive), `coal_block`, `netherite_block`, `amethyst_block`, `budding_amethyst`, 4 amethyst buds/cluster, `obsidian`, `crying_obsidian` (emissive violet tears), `glowstone`, `prismarine_bricks`, `prismarine_dark` |
| **Quartz & Masonry** | 13 | Fluted Carrara marble `quartz_block_*` (8) + `brick`, `stonebrick` (+ mossy, cracked, carved) (5) |
| **World Chest Entities** | 5 | UV-exact `entity/chest/normal`, `trapped`, `ender` (`1028×1028`), plus `double_normal` & `trapped_double` (`1028×514` 2:1 aspect ratio) |

---

### 4. Animated Flipbooks (`36` vertical strips — all `≤ 8192px` tall)

All 36 strips use 3D periodic noise for mathematically seamless temporal loops (`wrap_rmse / mean_step_rmse ≈ 1.0–1.17×`) and per-frame periodic DirectX normal generation prior to stacking:

- **16-Frame Fluids, Fire, Portal & Sculk (`512 × 8192` Ultra / `256 × 4096` Vibrant / `128 × 1024` 8f Perf):** `water_still_grey`, `water_flow_grey`, `cauldron_water` (neutral grayscale biome-tinted MERS), `lava_still`, `lava_flow`, `fire_0`, `fire_1`, `soul_fire_0`, `soul_fire_1`, `portal`, `sculk_sensor_tendril_active`, `sculk_sensor_tendril_inactive`, `respawn_anchor_top`.
- **10-Frame Sculk Shriekers (`512 × 5120` Ultra / `256 × 2560` Vibrant / `128 × 1280` Perf):** `sculk_shrieker_inner_top`, `sculk_shrieker_can_summon_inner_top`.
- **8-Frame Campfires & Sculk Catalyst Bloom (`1024 × 8192` Ultra / `256 × 2048` Vibrant / `128 × 1024` Perf):** `campfire`, `soul_campfire`, `sculk_catalyst_side_bloom`, `sculk_catalyst_top_bloom`.
- **2–5 Frame Master `1028px` Strips (`1028 × 2056` to `1028 × 5140` Ultra):** `sea_lantern` (5f), `huge_fungus/crimson_log_side` (5f), `huge_fungus/warped_stem_side` (5f), `prismarine_rough` (4f), `campfire_log_lit` (4f), `soul_campfire_log_lit` (4f), `sculk` (4f), `sculk_vein` (4f), `magma` (3f), `lantern` (3f), `soul_lantern` (3f), 4 copper lanterns (`copper/exposed/weathered/oxidized_copper_lantern`, 3f), `smoker_front_on` (3f), `blast_furnace_front_on` (2f).

---

### 5. Passive & Friendly Mobs (`109` textures — 19 families)

Every passive mob preserves exact vanilla UV islands, dyeable alpha masks (`sheep`, `cat/*_tame`, `wolf/*_tame`), and biological MERS subsurface scattering:

- **Wolves (`27`):** All 9 biome coats (Pale, Ashen, Black, Chestnut, Rusty, Snowy, Spotted, Striped, Woods) × 3 states (default, `_angry`, `_tame` with exact discrete `alpha = 1` collar dye mask).
- **Cats (`22`):** All 11 breeds (White, Tuxedo, Red Tabby, Siamese, British Shorthair, Calico, Persian, Ragdoll, Tabby, Jellie, All Black) × 2 states (wild + `_tame` `alpha = 4` collar dye mask).
- **Rabbits (`14`):** All 7 coats (Brown, White, Black, White Splotched, Gold, Salt, Toast) in both modern v2 and legacy v1 layouts.
- **Equines (`13`):** 7 Horse coats + 4 feathered `horse_markings_*` overlays + `donkey` + `mule` (`horse2/`).
- **Pandas (`7`):** Default, Lazy, Worried, Playful, Brown, Sneezy, Aggressive (`1028×1028`).
- **Farm & Biome Mobs (`26`):** `pig` (5: v3, warm, cold, saddle, legacy), `cow` (4: v2, warm, cold, legacy), `chicken` (4: temperate, warm, cold, legacy), `bee` (4: default, angry, nectar, angry_nectar), `fox` (2: red + arctic), `sheep` (1: `0/3/255` dye-alpha wool), `polar_bear` (`1028×514`), `goat`, `camel` (`1028×1028`), `sniffer` (`1028×1028` mossy hide), `armadillo` (keratin scutes), `iron_golem` (`1028×1028` forged iron + raised vines MER).

---

### 6. Hostile & Boss Mobs (`50` textures — 30+ families)

- **The Bosses (Crown Jewels):**
  - **Ender Dragon (`2`):** `dragon/dragon` (`1028×1028` — interlocking obsidian Voronoi scales with violet iridescence, veined leathery wings, metallic charcoal spine spikes, radiant glowing magenta eyes) + `dragon/dragon_exploding` (`1028×1028` HD crystalline plasma dissolve alpha).
  - **Wither (`3`):** `wither_boss/wither` (`1028×1028` — charred necrotic triple-skull & ribcage bone with haunted blue-white glowing core/eyes), `wither_invulnerable` (`1028×1028`), `wither_armor_blue` (`1028×514` crackling soul-blue energy shield).
- **Deep Dark, Ocean & Trial Chamber:**
  - **Warden (`7`, all `1028×1028`):** `warden` (ribbed sculk carapace + ivory ribcage) + ALL 6 glowing cyan-turquoise layers (`warden_bioluminescent_layer`, `warden_ears`, `warden_heart`, `warden_pulsating_spots_1`, `warden_pulsating_spots_2`, `warden_tendrils`).
  - **Ocean Monument (`3`):** `guardian` (`1028×1028`), `guardian_elder` (`1028×1028`) with iridescent Voronoi prismarine scales & glowing cyclops eye, plus `guardian_beam` (`512×512`).
  - **Breeze & Creaking (`4`):** `breeze` + `breeze_eyes` (`512×512` swirling wind ribbons + luminous eyes); `creaking` + `creaking_eyes` (`1028×1028` furrowed pale-oak bark + incandescent amber resin eyes).
- **Overworld Undead, Illagers & Classic Hostiles (`20`):** `zombie`, `husk`, `drowned` (glowing cyan coral veins), `skeleton`, `stray` + `stray_overlay`, `bogged` + `bogged_clothes`, `creeper` + `creeper_armor` (electric plasma arcs), `spider` + `cave_spider` (`alpha=3` ruby cluster eyes), `enderman` (`alpha=3` magenta eyes), `witch` (**portrait `514×1028`**, purple felt hat, brass buckle, glowing emerald hat gem), `slime` (`alpha=180/255` glossy wet emerald jelly with internal bubbles), `phantom` (`alpha=18` emerald eyes + veined wings), `pillager`, `vindicator`, `evoker` (24k metallic gold robe embroidery), `ravager` (forged riveted dark-iron war armor over scarred hide).
- **Nether Hostiles (`11`):** `blaze` (`1028×514`, incandescent golden rods + fiery core), `ghast` & `ghast_shooting` (`1028×514` exact; `ghast_shooting` preserves `alpha=0` fullbright crimson eyes/mouth + MERS glow), `magmacube_v2` (`1028×1028`) & `magmacube` (`1028×514`), `piglin`, `piglin_brute` (gleaming 24k metallic gold arm bracer), `zombie_piglin`, `hoglin`, `zoglin`, `wither_skeleton`.

---

### 7. Environment, Sky, Colormaps, Particles & Water Caustics (`36` textures)

- **Sky & Weather (`7`):** `environment/sun` (`512×512`), `sun_vv` (`512×512`), `moon_phases` (`1028×514` 4×2 cratered grid), `clouds` (`1028×1028`), `weather` (`512×512`), `end_sky` (`1028×1028`), `end_flash` (`512×512`).
- **End Entities (`4`):** `end_portal_colors` (`16×16`), `entity/end_portal` (`1028×1028`), `endercrystal` (`1028×514`), `endercrystal_beam` (`128×2048`).
- **Biome Colormaps (`8`, all `256×256`):** `grass`, `foliage`, `birch`, `evergreen`, `swamp_grass`, `swamp_foliage`, `mangrove_swamp_foliage`, `dry_foliage`.
- **Particles, Glints, Cracks & Caustics (`17`):** `particle/particles` (`1028×1028`), `campfire_smoke` (`128×1536`), `soul` (`128×1408`), `sculk_soul` (`128×1408`), `enchanted_item_glint` & `enchanted_actor_glint` (`512×512`), `destroy_stage_0..9` (`512×512`), and custom 16-frame 3D Voronoi `environment/water_caustics` (`256×4096` Ultra / `128×2048` Vibrant / `64×1024` Perf).

---

## All 34 Vibrant Visuals Biome Profiles (Covering All 90 Vanilla Biomes)

| Dimension / Realm | Visual Profile | Biomes Covered (90 Total) |
|---|---|---|
| **Overworld Surface (19 profiles)** | `overworld_temperate` (3) | `plains`, `stone_beach`, `sunflower_plains` |
| | `overworld_forest` (7) | `forest`, `forest_hills`, `birch_forest`, `birch_forest_hills`, `birch_forest_mutated`, `birch_forest_hills_mutated`, `dappled_forest` |
| | `overworld_meadow` (2) | `meadow`, `flower_forest` |
| | `overworld_cherry_grove` (1) | `cherry_grove` |
| | `overworld_dark_forest` (2) | `roofed_forest`, `roofed_forest_mutated` |
| | `overworld_pale_garden` (1) | `pale_garden` |
| | `overworld_taiga` (7) | `taiga`, `taiga_hills`, `taiga_mutated`, `mega_taiga`, `mega_taiga_hills`, `redwood_taiga_mutated`, `redwood_taiga_hills_mutated` |
| | `overworld_snowy` (10) | `ice_plains`, `ice_mountains`, `cold_beach`, `cold_taiga`, `cold_taiga_hills`, `cold_taiga_mutated`, `frozen_peaks`, `frozen_river`, `grove`, `snowy_slopes` |
| | `overworld_ice_spikes` (2) | `ice_plains_spikes`, `ice_caves` |
| | `overworld_mountains` (7) | `extreme_hills`, `extreme_hills_edge`, `extreme_hills_mutated`, `extreme_hills_plus_trees`, `extreme_hills_plus_trees_mutated`, `jagged_peaks`, `stony_peaks` |
| | `overworld_jungle` (7) | `jungle`, `jungle_hills`, `jungle_edge`, `jungle_edge_mutated`, `jungle_mutated`, `bamboo_jungle`, `bamboo_jungle_hills` |
| | `overworld_savanna` (4) | `savanna`, `savanna_mutated`, `savanna_plateau`, `savanna_plateau_mutated` |
| | `overworld_desert` (3) | `desert`, `desert_hills`, `desert_mutated` |
| | `overworld_badlands` (6) | `mesa`, `mesa_bryce`, `mesa_plateau`, `mesa_plateau_mutated`, `mesa_plateau_stone`, `mesa_plateau_stone_mutated` |
| | `overworld_swamp` (2) | `swampland`, `swampland_mutated` |
| | `overworld_mangrove_swamp` (1) | `mangrove_swamp` |
| | `overworld_mushroom` (2) | `mushroom_island`, `mushroom_island_shore` |
| | `overworld_beach` (1) | `beach` |
| | `overworld_river` (1) | `river` |
| **Overworld Underground (3 profiles)** | `overworld_caves` (2) | `dripstone_caves`, `sulfur_caves` |
| | `overworld_lush_caves` (1) | `lush_caves` |
| | `overworld_deep_dark` (1) | `deep_dark` |
| **Oceans (6 profiles)** | `ocean_warm` (2) | `warm_ocean`, `deep_warm_ocean` |
| | `ocean_lukewarm` (2) | `lukewarm_ocean`, `deep_lukewarm_ocean` |
| | `ocean_temperate` (1) | `ocean` |
| | `ocean_deep` (1) | `deep_ocean` |
| | `ocean_cold` (2) | `cold_ocean`, `deep_cold_ocean` |
| | `ocean_frozen` (3) | `frozen_ocean`, `deep_frozen_ocean`, `legacy_frozen_ocean` |
| **The Nether (5 profiles)** | `nether_wastes` (1) | `hell` |
| | `nether_crimson` (1) | `crimson_forest` |
| | `nether_warped` (1) | `warped_forest` |
| | `nether_soulsand` (1) | `soulsand_valley` |
| | `nether_basalt` (1) | `basalt_deltas` |
| **The End (1 profile)** | `the_end` (1) | `the_end` *(dramatic cosmic flash lighting + deep void atmosphere)* |

---

## Release Deliverables Summary

Final verified build artifacts produced by `generator/preview/package_pack.py` into `dist/` (all verified with `zipfile.testzip() is None` and `generator/validate.py --all` with 0 errors):

| Artifact | Path | Contents |
|---|---|---|
| **Full Master `.mcpack`** | `dist/VibrantUltra_Bedrock_Full_1028x.mcpack` | Complete pack with `Ultra` (`1028×1028`) root + `subpacks/ultra/`, `subpacks/vibrant/` (`256×256`), and `subpacks/performance/` (`128×128`). |
| **Mobile Recommended `.mcpack`** | `dist/VibrantUltra_Bedrock_Mobile_Vibrant_256x.mcpack` | Android-streamlined installer (independent UUID v4) with `Vibrant` (`256×256`) promoted to root + `subpacks/performance/` (`128×128`) + full Vibrant Visuals configs. |
| **Complete Project Bundle** | `dist/VibrantUltra_Bedrock_Complete_Project.zip` | Unpacked `VibrantUltraBedrock/` pack folder + `generator/` source scripts + 6 rendered `previews/` + `README.md` + `docs/` + `ref/validation_report.json`. |
