# Performance Profiles & Honest Android VRAM / NPOT Analysis

**Vibrant Ultra** is designed to scale cleanly from budget 3–4 GB Android smartphones all the way up to 16 GB flagship Android tablets and Windows Bedrock PCs via Bedrock's native **Subpack** system (`Ultra`, `Vibrant`, and `Performance`).

This document provides **brutally honest GPU memory, VRAM, and NPOT engineering numbers** so you can choose the best profile for your hardware without guesswork or out-of-memory crashes.

---

## Side-by-Side Subpack Comparison

| Setting / Resource | **Ultra** *(Root Master)* | **Vibrant** *(Recommended Mobile)* | **Performance** *(Lightweight)* |
|---|---|---|---|
| **Subpack Folder** | `subpacks/ultra/` *(JSON overrides only; inherits root master PNGs — zero duplication)* | `subpacks/vibrant/` | `subpacks/performance/` |
| **`manifest.json` `memory_tier`** | **`24`** *(auto-selected only on ≥ 6 GB usable RAM / 8–16 GB devices)* | **`12`** *(auto-selected on mainstream 4–6 GB devices)* | **`4`** *(accessible on all 2–4 GB devices)* |
| **Static Block Resolution** | **`1028 × 1028`** *(NPOT master)* | **`256 × 256`** *(Power-of-Two)* | **`128 × 128`** *(Power-of-Two)* |
| **Entity / Mob Max Dimension** | `1028px` *(aspect-preserved: `1028×514`, `514×1028`, `1028×1028`)* | `256px` *(aspect-preserved)* | `128px` *(aspect-preserved)* |
| **Fluid / Fire / Portal Flipbooks** | `512 × 8192` *(16 blended frames)* | `256 × 4096` *(16 blended frames)* | `128 × 1024` *(8 blended frames)* |
| **Water Caustics Strip (16f)** | `256 × 4096` | `128 × 2048` | `64 × 1024` |
| **PBR Maps Loaded per Block** | **3 maps** *(Albedo + MER/MERS + Normal)* | **3 maps** *(Albedo + MER/MERS + re-normalized Normal)* | **2 maps** *(Albedo + MER/MERS; **NO normal maps**)* |
| **Normal Maps in `.texture_set.json`** | Included (`1028px` DirectX `-Y`) | Included (`256px` DirectX `-Y`, re-normalized) | **Explicitly omitted** *(prevents engine from loading root `1028px` normals!)* |
| **Water Wave Octaves (`water/*.json`)** | **`24`** octaves *(richest ripples)* | **`14`** octaves *(balanced clarity & FPS)* | **`6`** octaves *(fast fragment shader)* |
| **Volumetric Air Fog `max_density`** | `0.0368` *(deep atmospheric god-rays)* | `0.0320` *(crisp balanced atmosphere)* | `0.0176` *(lightweight volumetric pass)* |
| **Volumetric Water Fog `max_density`** | `0.08625` | `0.0750` | `0.04125` |
| **Shadow Style (`shadows/global.json`)** | `soft_shadows` | `soft_shadows` | `soft_shadows` |
| **Target Hardware** | 12–16 GB Flagship Android / Windows PC | 4–8 GB Mainstream Android Phones | 3–4 GB Budget Android / Max FPS |

---

## Honest Android Memory & VRAM Analysis (`1028 × 1028` Is NOT Lightweight!)

A common misconception about Minecraft texture packs is that PNG file size on disk equals RAM usage in-game. **It does not.** PNG zlib compression shrinks `.mcpack` download size, but when Minecraft uploads textures to the mobile GPU (Adreno / Mali / Xclipse), they decompress into **uncompressed RGBA8 (4 bytes per pixel)** plus a **+33% mipmap pyramid** (unless the driver transcodes them to ASTC/ETC2 at load time, which still takes significant peak decompression RAM!).

### Exact Per-Texture GPU Memory Math

| Resolution & PBR Profile | Single Layer (RGBA8) | Base PBR Set (All Maps) | With Mipmaps (+33%) | Estimated Full Terrain + Flipbook Atlas Footprint (Uncompressed RGBA8) | Estimated Driver-Compressed Footprint (ASTC 4×4 / 6×6) |
|---|---:|---:|---:|---:|---:|
| **Ultra (`1028 × 1028`, 3 maps)** | `4.23 MB` *(4.03 MiB)* | `12.68 MB` *(12.09 MiB)* | **`~16.9 MB`** *(16.1 MiB)* | **`~8.5 – 12.0 GB`** *(can exceed 8 GB Android RAM!)* | `~2.2 – 3.5 GB` |
| **Vibrant (`256 × 256`, 3 maps)** | `0.26 MB` *(0.25 MiB)* | `0.79 MB` *(0.75 MiB)* | **`~1.05 MB`** *(1.00 MiB)* | **`~550 – 750 MB`** *(smooth on 4–8 GB phones!)* | `~150 – 230 MB` |
| **Performance (`128 × 128`, 2 maps, no normals)** | `0.066 MB` *(0.0625 MiB)* | `0.131 MB` *(0.125 MiB)* | **`~0.175 MB`** *(0.167 MiB)* | **`~95 – 130 MB`** *(smooth on 3–4 GB phones!)* | `~30 – 45 MB` |

> **Critical Takeaway:**
> - **1028 × 1028 full-PBR (`Ultra`) consumes ~16× more GPU memory than `256 × 256` (`Vibrant`) and ~96× more GPU memory than `128 × 128` (`Performance`)!**
> - On Android phones, CPU and GPU share the same unified LPDDR RAM pool, and the Android OS + background services reserve 2–3 GB before Minecraft even launches.
> - **Never run `Ultra (1028x)` on a 4–6 GB Android phone** — the OS Low Memory Killer (LMK) will terminate Minecraft while building the terrain atlas. Use **Vibrant (`256x`)** or install **`VibrantUltra_Bedrock_Mobile_Vibrant_256x.mcpack`** instead!

---

## Honest NPOT (`1028 × 1028` vs. `1024 × 1024`) Engineering Trade-Off

`1028` is **4 pixels larger than the power-of-two boundary `1024` (`2¹⁰`)**. While **OpenGL ES 3.0+ and Vulkan** (used by RenderDragon on all modern Android devices) natively support Non-Power-of-Two (NPOT) textures, there are real GPU engineering trade-offs worth understanding transparently:

1. **Driver Stride & Mipmap Padding:** Certain mobile tiled-GPU drivers (notably some ARM Mali and older Adreno mipmap allocators) round NPOT mipmapped texture allocations up to the next power-of-two pitch (`2048 × 2048`), which can multiply memory overhead by up to **~4×** compared to `1024 × 1024` and fall back to slower non-aligned box-filter mipmap generation (`1028 → 514 → 257 → 128 → 64...` has an odd mip level at `257`!).
2. **Terrain Atlas Packing Efficiency:** Packing `1028 × 1028` tiles into fixed power-of-two GPU atlas pages (e.g., `4096 × 4096` or `8192 × 8192`) leaves small unusable margin strips compared to `1024 × 1024` (`3×3 = 9` tiles of `1028` fit in `4096`, versus `4×4 = 16` tiles of `1024` — nearly **44% fewer blocks per atlas page**!).
3. **How Vibrant Ultra Solves Both Goals:**
   - **Root / `Ultra`:** Faithfully delivers the exact **`1028 × 1028`** master square textures requested for showcase/flagship/PC quality.
   - **`Vibrant` (`256 × 256`) & `Performance` (`128 × 128`):** Strictly **power-of-two (`2⁸` and `2⁷`)** with crisp Lanczos downscaling, gentle RGB-only unsharp masking, and exact tangent-space normal re-normalization — giving Android devices zero NPOT overhead, optimal atlas packing, and native hardware mipmap chains!

---

## Android `GL_MAX_TEXTURE_SIZE ≤ 8192px` Flipbook Safety Cap

Many mid-range Android Mali and Adreno GPUs enforce a hard hardware limit of **`GL_MAX_TEXTURE_SIZE = 8192`** pixels on either axis. A naive 32-frame animated liquid/fire strip rendered at `1028px` per frame would measure **`1028 × 32,896`**, exceeding `8192px` by 4× and failing GPU texture upload (rendering solid black or pink-and-black checkerboard in-game!).

Vibrant Ultra mathematically enforces **`height ≤ 8192px`** on every single one of its 36 animated flipbooks:
- **2–7 frame animations** (magma, lanterns, sea lantern, prismarine, sculk, lit furnaces, crimson/warped stems): full **`1028 × (1028 · N)`** *(max `7196px` tall)*.
- **8 frame animations** (campfires, soul campfires, sculk catalyst bloom): **`1024 × 8192`** *(exact `8192px` ceiling; `8 × 1028 = 8224` would have broken Mali GPUs!)*.
- **Long 10–32 frame animations** (water, lava, fire, soul fire, Nether portal, sculk sensor/shrieker, respawn anchor): **`512 × (512 · N)`** *(10–16 smooth 3D-periodic frames with `"blend_frames": true`, max `8192px` tall)* in Ultra, **`256px`** in Vibrant, and **`128px` (8–10 frames)** in Performance!

---

## Recommended Settings by Device Tier

| Device Tier | Example Hardware | Recommended Package | Recommended Subpack | Recommended In-Game Vibrant Visuals Sliders |
|---|---|---|---|---|
| **Flagship Android / Tablet (12–16 GB RAM)** | Snapdragon 8 Gen 3 / 8 Elite, Dimensity 9300/9400, Galaxy S24/S25 Ultra, RedMagic 9/10, Windows Bedrock PC | `Full_1028x.mcpack` | **`Ultra (1028x)`** *(or `Vibrant (256x)` for locked 60–120 FPS)* | Shadows: High, Volumetric Fog: High, Reflections: High, Resolution: 80–100%, Render Distance: 12–16 chunks |
| **Upper / Mainstream Android (6–8 GB RAM)** | Snapdragon 870 / 8 Gen 1 / 7+ Gen 2 / 7 Gen 3, Pixel 7/8/9, Dimensity 8200/8300 | **`Mobile_Vibrant_256x.mcpack`** | **`Vibrant (256x)`** *(Recommended)* | Shadows: Medium, Volumetric Fog: Medium, Reflections: Medium, Resolution: 66–75%, Render Distance: 8–12 chunks |
| **Budget / Entry Android (3–4 GB RAM)** | Snapdragon 685 / 6 Gen 1, Helio G99, Mali-G57/G68 (4 GB RAM) | **`Mobile_Vibrant_256x.mcpack`** | **`Performance (128x)`** | Shadows: Low, Volumetric Fog: Low, Reflections: Low (or Fancy mode on non-VV GPUs), Render Distance: 6–8 chunks |

> **Battery & Thermals Tip:** Even on a flagship phone capable of `Ultra (1028x)`, switching to **`Vibrant (256x)`** during long survival sessions cuts GPU bandwidth dramatically, reduces thermal throttling, and keeps frame times silky smooth while preserving 100% of the pack's lighting, water waves, caustics, volumetric god-rays, and direct normal-mapped surface depth.
