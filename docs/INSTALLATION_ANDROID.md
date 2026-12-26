# Android Installation Guide — Vibrant Ultra (Minecraft: Bedrock Edition)

This guide covers step-by-step installation of **Vibrant Ultra** on unmodded **Minecraft: Bedrock Edition (`1.21.120+`, `1.21.130`, `1.26.x`)** for Android — no root, no patched APK, and no experimental toggles required.

---

## Step 1: Choose the Right `.mcpack` for Your Android Device

Before installing, pick the package that matches your phone's RAM and storage:

| Package | Root Resolution | Included Subpacks | Best For |
|---|---|---|---|
| **`VibrantUltra_Bedrock_Mobile_Vibrant_256x.mcpack`** *(Recommended for Most Phones)* | `256 × 256` Full PBR | `Vibrant (256x)` + `Performance (128x)` | **4–8 GB Android phones** (fast import, crisp PBR normals/MERS, identical Vibrant Visuals lighting, water, sky, fog & 90 biomes) |
| **`VibrantUltra_Bedrock_Full_1028x.mcpack`** *(Master Archive)* | `1028 × 1028` Master PBR | `Ultra (1028x)` + `Vibrant (256x)` + `Performance (128x)` | **12–16 GB flagship Android devices**, tablets, and **Windows Bedrock PCs** (requires ample free storage & RAM to decompress/import) |

> **Note:** Both packages carry distinct valid v4 UUIDs in `manifest.json`, so you can even keep both installed side-by-side without conflicts (only activate **one** at a time in Global Resources).

---

## Step 2: Install the Resource Pack on Android

### Method A — Direct `.mcpack` Import (Easiest)

1. Download your chosen `.mcpack` file (`VibrantUltra_Bedrock_Mobile_Vibrant_256x.mcpack` or `VibrantUltra_Bedrock_Full_1028x.mcpack`) to your phone's **Downloads** folder.
2. Open a file manager that properly passes `.mcpack` intents to Minecraft:
   - Recommended: **ZArchiver**, **Solid Explorer**, or **FX File Explorer** (note: Google's stock *Files* app sometimes treats `.mcpack` as an unknown binary or `.zip` — if tapping doesn't offer Minecraft, use ZArchiver).
3. Tap the `.mcpack` file → tap **View / Open** (in ZArchiver, tap the arrow icon next to *View*) → select **Minecraft**.
4. Minecraft will launch and display:
   - `Import started...`
   - `Successfully imported Vibrant Ultra — PBR & Vibrant Visuals`
   *(For the large `Full_1028x.mcpack`, allow 30–90 seconds for Android to unpack all assets without minimizing the app.)*

---

### Method B — Manual Extraction (Android 11–16 Scoped Storage Guide)

If direct `.mcpack` import fails or times out (common on some Android 13–16 ROMs or with large archives), extract the pack manually into Minecraft's `resource_packs` folder:

1. **Ensure Minecraft uses External Storage:**
   - Open Minecraft → **Settings → Storage → File Storage Location** → set to **External** (required so the `com.mojang` folder is accessible under `Android/data/`).
2. **Locate the target folder:**
   ```text
   /storage/emulated/0/Android/data/com.mojang.minecraftpe/files/games/com.mojang/resource_packs/
   ```
3. **Access `Android/data/` on Android 11–16 (Scoped Storage):**
   - **Option 1 — ZArchiver (Android 11–13):** Grant ZArchiver folder permission when prompted, navigate to `Android/data/com.mojang.minecraftpe/files/games/com.mojang/resource_packs/`, and extract directly.
   - **Option 2 — Android 14–16 (restricted `Android/data`):** Android 14+ restricts third-party file managers from writing to `Android/data/` unless you use either:
     - **AOSP built-in Files launcher** (open the system *Files* app via *Marc Files* shortcut, side-by-side drag & drop), **or**
     - **ZArchiver + Shizuku** (wireless ADB debugging, no root needed), **or**
     - **USB cable to a PC/Mac (MTP)**: Connect your phone via USB in *File Transfer* mode — PC file browsers have direct read/write access to `Android/data/com.mojang.minecraftpe/files/games/com.mojang/resource_packs/`.
4. **Extract without double-nesting folders!**
   - Rename `.mcpack` to `.zip` (or extract the `VibrantUltraBedrock/` folder from `VibrantUltra_Bedrock_Complete_Project.zip`).
   - Extract into a single folder named `VibrantUltraBedrock/` inside `resource_packs/`.
   - **Verify the folder structure** — `manifest.json` MUST sit directly inside `VibrantUltraBedrock/`, NOT inside a nested subfolder:
     ```text
     resource_packs/
       VibrantUltraBedrock/
         manifest.json          <-- MUST be right here!
         pack_icon.png
         atmospherics/
         biomes/
         color_grading/
         fogs/
         lighting/
         local_lighting/
         pbr/
         shadows/
         subpacks/
         textures/
         water/
     ```

---

## Step 3: Enable Vibrant Visuals & Activate the Pack

1. **Enable Vibrant Visuals (Native PBR Engine):**
   - Launch Minecraft: Bedrock Edition (`1.21.120+`).
   - Go to **Settings → Video**.
   - Scroll to **Graphics Mode** and select **Vibrant Visuals**.
   - *(Tip: Inside Vibrant Visuals options, you can independently tune Shadow Quality, Volumetric Fog Quality, Reflections, and Resolution Scaling for your device's target FPS.)*
2. **Activate Vibrant Ultra in Global Resources:**
   - Go to **Settings → Global Resources → My Packs**.
   - Tap **Vibrant Ultra — PBR & Vibrant Visuals** → tap **Activate**.
   - Open the **Active** tab and verify **Vibrant Ultra** sits at the **very top** of the pack stack (above any other texture packs so its PBR `.texture_set.json` and `biomes/*.client_biome.json` configs take priority).
3. **Select Your Subpack Quality Profile:**
   - In the **Active** tab, tap **Vibrant Ultra** → tap the **gear (⚙) icon** to open the Subpack Resolution Slider:
     - **Performance (`128x Lightweight PBR`)** — `memory_tier: 4` (1 GB+): Best for budget 3–4 GB devices; omits normal maps to slash VRAM.
     - **Vibrant (`256x Recommended Mobile PBR`)** — `memory_tier: 12` (3 GB+): Best balance of sharp illustrated-HD detail, full re-normalized DirectX normals, and smooth 60 FPS on mainstream Android phones.
     - **Ultra (`1028x Master PBR + Max Visuals`)** — `memory_tier: 24` (6 GB+): Full `1028 × 1028` master textures + 24-octave water waves + richest volumetric fog. For flagship 12–16 GB Android phones/tablets and PCs only!
   - *(Bedrock automatically selects the highest subpack whose `memory_tier` fits your device's reported RAM, and you can manually override it anytime using the gear slider.)*
4. **Restart Minecraft Cleanly:**
   - Exit Settings (wait for `Loading Resource Packs...` to finish), then **fully close and relaunch Minecraft** after changing subpack tiers or toggling Vibrant Visuals so GPU texture atlases and normal maps rebuild cleanly.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| **Import failed / Minecraft crashes during import of `Full_1028x.mcpack`** | Android ran out of heap RAM decompressing a large 1028×1028 archive, or insufficient free storage. | Install **`VibrantUltra_Bedrock_Mobile_Vibrant_256x.mcpack`** instead (much smaller footprint, identical Vibrant Visuals lighting/water/biomes), or use **Method B (USB PC extraction)**. |
| **Crash or freeze on world load in `Ultra (1028x)`** | Uncompressed `1028 × 1028` 3-map PBR atlases exceeded your phone's GPU/RAM budget. | Tap the gear (⚙) icon on the pack in **Global Resources**, move slider to **Vibrant (256x)** or **Performance (128x)**, then fully restart Minecraft. |
| **"Vibrant Visuals" option is greyed out or missing** | Either your Minecraft version is older than `1.21.120`, or your phone's GPU is below Mojang's official Vibrant Visuals GPU whitelist (e.g., older Mali-G52/G57 or Adreno 5xx/610). | Update Minecraft to `1.21.120+` (or `1.21.130` / `1.26.x`). On unsupported GPUs, **Tier 1** HD textures, flipbooks, sky, colormaps, and distance fog still work cleanly in **Fancy** mode! |
| **Pack looks vanilla or lighting didn't change** | Another resource pack sits above Vibrant Ultra, or Vibrant Visuals wasn't enabled before entering the world. | Move Vibrant Ultra to the **top** of Global Resources (and check World-specific Resource Packs too). Enable **Vibrant Visuals** from the **Main Menu → Settings → Video** (not while inside a world). |
| **Stale textures or weird seams after switching subpacks** | Bedrock cached old atlas mipmaps across subpack switches. | Fully force-close and restart Minecraft; optionally clear **Settings → Storage → Cached Data** (this only clears temporary cache, never your worlds). |
| **Double-nested folder not showing in My Packs** | Manual extraction created `resource_packs/VibrantUltra/VibrantUltra/manifest.json`. | Move inner files up one level so `manifest.json` is directly inside `resource_packs/VibrantUltraBedrock/`. |
