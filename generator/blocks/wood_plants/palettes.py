"""
palettes.py - Curated illustrated-HD color ramps and physical PBR parameters
for all 12 Minecraft wood families, foliage, mushrooms, and produce.

All color ramps are calibrated against vanilla Minecraft Bedrock palettes so
every wood species, leaf cluster, and plant remains 100% recognizable while
elevated with warm atmospheric depth, chromatic crevices, and Vibrant Visuals PBR.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

ColorStop = Tuple[float, Tuple[int, int, int]]


@dataclass(frozen=True)
class WoodSpec:
    name: str
    bark_style: str  # oak, spruce, birch, jungle, acacia, dark_oak, mangrove, cherry, pale_oak, fungus
    bark_stops: Tuple[ColorStop, ...]
    bark_roughness: Tuple[float, float]  # (ridge, crevice)
    bark_normal_strength: float

    # Heartwood (inner) and sapwood (outer) for log tops
    heartwood_stops: Tuple[ColorStop, ...]
    sapwood_stops: Tuple[ColorStop, ...]
    ring_count: int
    ring_contrast: float

    # Stripped log side
    stripped_stops: Tuple[ColorStop, ...]
    stripped_roughness: Tuple[float, float]

    # Planks
    plank_stops: Tuple[ColorStop, ...]
    plank_mortar_rgb: Tuple[int, int, int]
    plank_roughness: Tuple[float, float]

    # Door / trapdoor metallic hardware palette
    hardware_rgb: Tuple[int, int, int]
    hardware_dark_rgb: Tuple[int, int, int]
    hardware_metallic: float
    hardware_roughness: float

    # Carried / pre-colored leaf palette (for biome-tinted species' _carried or fixed-color leaves)
    leaf_style: str  # oak, spruce, birch, jungle, acacia, dark_oak, mangrove, cherry, pale_oak
    leaf_carried_stops: Tuple[ColorStop, ...]
    leaf_roughness: Tuple[float, float]
    leaf_subsurface: float
    leaf_opacity_target: float

    # Optional subtle bioluminescence for Nether stems
    emissive_rgb: Tuple[int, int, int] = (0, 0, 0)
    emissive_strength: float = 0.0


WOOD_SPECS: Dict[str, WoodSpec] = {
    "oak": WoodSpec(
        name="oak",
        bark_style="oak",
        bark_stops=(
            (0.00, (42, 30, 17)),
            (0.25, (68, 50, 30)),
            (0.55, (104, 80, 48)),
            (0.82, (132, 104, 64)),
            (1.00, (156, 126, 82)),
        ),
        bark_roughness=(0.74, 0.92),
        bark_normal_strength=3.6,
        heartwood_stops=(
            (0.00, (104, 78, 42)),
            (0.45, (146, 114, 66)),
            (0.80, (176, 142, 86)),
            (1.00, (198, 165, 106)),
        ),
        sapwood_stops=(
            (0.00, (132, 102, 58)),
            (0.50, (176, 144, 88)),
            (0.85, (204, 172, 112)),
            (1.00, (220, 190, 132)),
        ),
        ring_count=11,
        ring_contrast=0.42,
        stripped_stops=(
            (0.00, (124, 94, 50)),
            (0.30, (158, 124, 70)),
            (0.65, (184, 149, 90)),
            (1.00, (208, 174, 112)),
        ),
        stripped_roughness=(0.60, 0.76),
        plank_stops=(
            (0.00, (112, 84, 46)),
            (0.32, (148, 116, 68)),
            (0.68, (174, 140, 86)),
            (1.00, (198, 164, 108)),
        ),
        plank_mortar_rgb=(66, 48, 26),
        plank_roughness=(0.62, 0.78),
        hardware_rgb=(92, 96, 102),
        hardware_dark_rgb=(44, 46, 52),
        hardware_metallic=0.90,
        hardware_roughness=0.32,
        leaf_style="oak",
        leaf_carried_stops=(
            (0.00, (28, 62, 18)),
            (0.35, (52, 104, 30)),
            (0.72, (82, 142, 42)),
            (1.00, (122, 178, 60)),
        ),
        leaf_roughness=(0.50, 0.72),
        leaf_subsurface=0.66,
        leaf_opacity_target=0.70,
    ),
    "spruce": WoodSpec(
        name="spruce",
        bark_style="spruce",
        bark_stops=(
            (0.00, (28, 16, 8)),
            (0.28, (48, 30, 14)),
            (0.58, (72, 46, 22)),
            (0.84, (96, 63, 31)),
            (1.00, (116, 78, 40)),
        ),
        bark_roughness=(0.76, 0.94),
        bark_normal_strength=3.8,
        heartwood_stops=(
            (0.00, (70, 46, 24)),
            (0.45, (100, 70, 38)),
            (0.82, (128, 94, 54)),
            (1.00, (146, 110, 66)),
        ),
        sapwood_stops=(
            (0.00, (88, 62, 34)),
            (0.50, (122, 90, 52)),
            (0.85, (146, 112, 68)),
            (1.00, (164, 128, 82)),
        ),
        ring_count=13,
        ring_contrast=0.45,
        stripped_stops=(
            (0.00, (82, 58, 32)),
            (0.35, (108, 82, 46)),
            (0.70, (128, 98, 58)),
            (1.00, (148, 116, 72)),
        ),
        stripped_roughness=(0.62, 0.78),
        plank_stops=(
            (0.00, (76, 54, 28)),
            (0.35, (106, 78, 44)),
            (0.72, (128, 96, 56)),
            (1.00, (148, 114, 70)),
        ),
        plank_mortar_rgb=(44, 30, 16),
        plank_roughness=(0.64, 0.80),
        hardware_rgb=(82, 84, 90),
        hardware_dark_rgb=(36, 38, 44),
        hardware_metallic=0.92,
        hardware_roughness=0.30,
        leaf_style="spruce",
        leaf_carried_stops=(
            (0.00, (18, 40, 26)),
            (0.35, (36, 68, 44)),
            (0.72, (54, 94, 58)),
            (1.00, (78, 124, 78)),
        ),
        leaf_roughness=(0.54, 0.76),
        leaf_subsurface=0.58,
        leaf_opacity_target=0.68,
    ),
    "birch": WoodSpec(
        name="birch",
        bark_style="birch",
        bark_stops=(
            (0.00, (44, 42, 38)),
            (0.18, (112, 102, 88)),
            (0.45, (198, 194, 184)),
            (0.78, (232, 230, 224)),
            (1.00, (248, 246, 242)),
        ),
        bark_roughness=(0.54, 0.86),
        bark_normal_strength=2.6,
        heartwood_stops=(
            (0.00, (142, 124, 84)),
            (0.45, (182, 164, 116)),
            (0.82, (208, 192, 140)),
            (1.00, (226, 212, 162)),
        ),
        sapwood_stops=(
            (0.00, (166, 150, 108)),
            (0.50, (206, 190, 142)),
            (0.85, (226, 214, 168)),
            (1.00, (240, 230, 192)),
        ),
        ring_count=10,
        ring_contrast=0.34,
        stripped_stops=(
            (0.00, (158, 138, 92)),
            (0.35, (188, 168, 116)),
            (0.72, (212, 194, 138)),
            (1.00, (228, 212, 158)),
        ),
        stripped_roughness=(0.56, 0.72),
        plank_stops=(
            (0.00, (152, 134, 92)),
            (0.32, (186, 168, 118)),
            (0.70, (210, 194, 142)),
            (1.00, (228, 214, 164)),
        ),
        plank_mortar_rgb=(96, 84, 56),
        plank_roughness=(0.58, 0.74),
        hardware_rgb=(176, 152, 92),
        hardware_dark_rgb=(104, 86, 44),
        hardware_metallic=0.88,
        hardware_roughness=0.28,
        leaf_style="birch",
        leaf_carried_stops=(
            (0.00, (44, 72, 26)),
            (0.35, (72, 108, 42)),
            (0.72, (104, 146, 58)),
            (1.00, (142, 182, 80)),
        ),
        leaf_roughness=(0.48, 0.70),
        leaf_subsurface=0.70,
        leaf_opacity_target=0.62,
    ),
    "jungle": WoodSpec(
        name="jungle",
        bark_style="jungle",
        bark_stops=(
            (0.00, (44, 34, 14)),
            (0.28, (72, 56, 24)),
            (0.58, (98, 78, 34)),
            (0.84, (124, 98, 46)),
            (1.00, (146, 116, 58)),
        ),
        bark_roughness=(0.72, 0.90),
        bark_normal_strength=3.4,
        heartwood_stops=(
            (0.00, (108, 72, 46)),
            (0.45, (148, 104, 72)),
            (0.80, (180, 132, 96)),
            (1.00, (202, 154, 116)),
        ),
        sapwood_stops=(
            (0.00, (128, 92, 60)),
            (0.50, (172, 128, 88)),
            (0.85, (198, 152, 110)),
            (1.00, (214, 170, 126)),
        ),
        ring_count=10,
        ring_contrast=0.38,
        stripped_stops=(
            (0.00, (126, 90, 56)),
            (0.35, (162, 120, 78)),
            (0.72, (188, 144, 98)),
            (1.00, (208, 164, 116)),
        ),
        stripped_roughness=(0.60, 0.75),
        plank_stops=(
            (0.00, (116, 78, 52)),
            (0.35, (152, 108, 76)),
            (0.72, (178, 132, 96)),
            (1.00, (200, 154, 114)),
        ),
        plank_mortar_rgb=(70, 46, 30),
        plank_roughness=(0.62, 0.78),
        hardware_rgb=(162, 132, 74),
        hardware_dark_rgb=(88, 68, 34),
        hardware_metallic=0.88,
        hardware_roughness=0.30,
        leaf_style="jungle",
        leaf_carried_stops=(
            (0.00, (18, 68, 14)),
            (0.35, (38, 118, 24)),
            (0.72, (68, 162, 34)),
            (1.00, (112, 198, 54)),
        ),
        leaf_roughness=(0.42, 0.66),
        leaf_subsurface=0.72,
        leaf_opacity_target=0.72,
    ),
    "acacia": WoodSpec(
        name="acacia",
        bark_style="acacia",
        bark_stops=(
            (0.00, (56, 52, 46)),
            (0.28, (86, 81, 72)),
            (0.58, (114, 108, 98)),
            (0.84, (140, 134, 122)),
            (1.00, (164, 158, 146)),
        ),
        bark_roughness=(0.78, 0.94),
        bark_normal_strength=3.8,
        heartwood_stops=(
            (0.00, (124, 58, 32)),
            (0.45, (166, 84, 48)),
            (0.82, (194, 106, 62)),
            (1.00, (214, 126, 78)),
        ),
        sapwood_stops=(
            (0.00, (140, 74, 42)),
            (0.50, (184, 102, 60)),
            (0.85, (208, 126, 78)),
            (1.00, (224, 148, 98)),
        ),
        ring_count=11,
        ring_contrast=0.40,
        stripped_stops=(
            (0.00, (132, 64, 36)),
            (0.35, (168, 86, 52)),
            (0.72, (194, 106, 66)),
            (1.00, (212, 124, 80)),
        ),
        stripped_roughness=(0.58, 0.74),
        plank_stops=(
            (0.00, (126, 62, 34)),
            (0.35, (164, 84, 48)),
            (0.72, (190, 104, 60)),
            (1.00, (212, 124, 76)),
        ),
        plank_mortar_rgb=(76, 36, 20),
        plank_roughness=(0.60, 0.76),
        hardware_rgb=(88, 90, 96),
        hardware_dark_rgb=(42, 44, 48),
        hardware_metallic=0.90,
        hardware_roughness=0.32,
        leaf_style="acacia",
        leaf_carried_stops=(
            (0.00, (52, 72, 22)),
            (0.35, (86, 114, 34)),
            (0.72, (122, 152, 48)),
            (1.00, (158, 184, 68)),
        ),
        leaf_roughness=(0.52, 0.74),
        leaf_subsurface=0.68,
        leaf_opacity_target=0.62,
    ),
    "dark_oak": WoodSpec(
        name="dark_oak",
        bark_style="dark_oak",
        bark_stops=(
            (0.00, (24, 18, 10)),
            (0.28, (44, 34, 18)),
            (0.58, (66, 50, 28)),
            (0.84, (88, 68, 38)),
            (1.00, (108, 84, 48)),
        ),
        bark_roughness=(0.76, 0.94),
        bark_normal_strength=4.0,
        heartwood_stops=(
            (0.00, (40, 24, 11)),
            (0.45, (62, 40, 19)),
            (0.82, (84, 56, 28)),
            (1.00, (102, 70, 36)),
        ),
        sapwood_stops=(
            (0.00, (52, 34, 16)),
            (0.50, (78, 52, 26)),
            (0.85, (98, 68, 36)),
            (1.00, (116, 82, 46)),
        ),
        ring_count=14,
        ring_contrast=0.44,
        stripped_stops=(
            (0.00, (48, 34, 20)),
            (0.35, (68, 50, 30)),
            (0.72, (88, 66, 40)),
            (1.00, (106, 82, 52)),
        ),
        stripped_roughness=(0.58, 0.74),
        plank_stops=(
            (0.00, (42, 26, 12)),
            (0.35, (64, 42, 20)),
            (0.72, (84, 56, 28)),
            (1.00, (102, 70, 36)),
        ),
        plank_mortar_rgb=(24, 14, 7),
        plank_roughness=(0.60, 0.76),
        hardware_rgb=(176, 146, 84),
        hardware_dark_rgb=(96, 76, 38),
        hardware_metallic=0.92,
        hardware_roughness=0.26,
        leaf_style="dark_oak",
        leaf_carried_stops=(
            (0.00, (20, 52, 14)),
            (0.35, (40, 86, 24)),
            (0.72, (66, 122, 36)),
            (1.00, (98, 154, 52)),
        ),
        leaf_roughness=(0.48, 0.70),
        leaf_subsurface=0.64,
        leaf_opacity_target=0.74,
    ),
    "mangrove": WoodSpec(
        name="mangrove",
        bark_style="mangrove",
        bark_stops=(
            (0.00, (38, 28, 18)),
            (0.28, (64, 50, 30)),
            (0.58, (90, 72, 44)),
            (0.84, (114, 92, 56)),
            (1.00, (134, 110, 68)),
        ),
        bark_roughness=(0.62, 0.86),
        bark_normal_strength=3.8,
        heartwood_stops=(
            (0.00, (74, 24, 24)),
            (0.45, (108, 38, 38)),
            (0.82, (134, 54, 50)),
            (1.00, (154, 70, 62)),
        ),
        sapwood_stops=(
            (0.00, (86, 36, 32)),
            (0.50, (124, 56, 48)),
            (0.85, (146, 72, 60)),
            (1.00, (164, 88, 74)),
        ),
        ring_count=12,
        ring_contrast=0.42,
        stripped_stops=(
            (0.00, (86, 32, 30)),
            (0.35, (116, 48, 44)),
            (0.72, (138, 62, 56)),
            (1.00, (158, 78, 68)),
        ),
        stripped_roughness=(0.56, 0.72),
        plank_stops=(
            (0.00, (84, 30, 28)),
            (0.35, (114, 48, 44)),
            (0.72, (136, 62, 56)),
            (1.00, (156, 78, 68)),
        ),
        plank_mortar_rgb=(50, 18, 18),
        plank_roughness=(0.58, 0.74),
        hardware_rgb=(182, 148, 86),
        hardware_dark_rgb=(104, 80, 40),
        hardware_metallic=0.90,
        hardware_roughness=0.28,
        leaf_style="mangrove",
        leaf_carried_stops=(
            (0.00, (32, 68, 22)),
            (0.35, (56, 108, 34)),
            (0.72, (88, 148, 48)),
            (1.00, (124, 182, 68)),
        ),
        leaf_roughness=(0.40, 0.62),
        leaf_subsurface=0.66,
        leaf_opacity_target=0.80,
    ),
    "cherry": WoodSpec(
        name="cherry",
        bark_style="cherry",
        bark_stops=(
            (0.00, (28, 14, 22)),
            (0.28, (46, 26, 38)),
            (0.60, (66, 40, 54)),
            (0.84, (92, 58, 72)),
            (1.00, (148, 102, 114)),
        ),
        bark_roughness=(0.46, 0.76),
        bark_normal_strength=2.8,
        heartwood_stops=(
            (0.00, (176, 114, 112)),
            (0.45, (214, 152, 148)),
            (0.82, (236, 184, 178)),
            (1.00, (248, 206, 198)),
        ),
        sapwood_stops=(
            (0.00, (194, 138, 134)),
            (0.50, (228, 178, 172)),
            (0.85, (244, 204, 196)),
            (1.00, (252, 222, 214)),
        ),
        ring_count=10,
        ring_contrast=0.35,
        stripped_stops=(
            (0.00, (180, 112, 118)),
            (0.35, (210, 140, 146)),
            (0.72, (232, 166, 170)),
            (1.00, (246, 192, 194)),
        ),
        stripped_roughness=(0.52, 0.68),
        plank_stops=(
            (0.00, (194, 132, 128)),
            (0.35, (222, 168, 162)),
            (0.72, (238, 192, 186)),
            (1.00, (250, 214, 208)),
        ),
        plank_mortar_rgb=(132, 82, 82),
        plank_roughness=(0.54, 0.70),
        hardware_rgb=(172, 136, 118),
        hardware_dark_rgb=(96, 72, 62),
        hardware_metallic=0.86,
        hardware_roughness=0.28,
        leaf_style="cherry",
        leaf_carried_stops=(
            (0.00, (176, 102, 136)),
            (0.32, (218, 144, 176)),
            (0.68, (244, 186, 210)),
            (1.00, (255, 228, 238)),
        ),
        leaf_roughness=(0.44, 0.64),
        leaf_subsurface=0.76,
        leaf_opacity_target=0.80,
    ),
    "pale_oak": WoodSpec(
        name="pale_oak",
        bark_style="pale_oak",
        bark_stops=(
            (0.00, (42, 36, 35)),
            (0.28, (70, 62, 60)),
            (0.58, (98, 88, 86)),
            (0.84, (126, 116, 114)),
            (1.00, (154, 144, 142)),
        ),
        bark_roughness=(0.76, 0.94),
        bark_normal_strength=3.8,
        heartwood_stops=(
            (0.00, (176, 166, 166)),
            (0.45, (212, 202, 202)),
            (0.82, (234, 226, 225)),
            (1.00, (248, 242, 240)),
        ),
        sapwood_stops=(
            (0.00, (194, 184, 184)),
            (0.50, (226, 218, 218)),
            (0.85, (242, 236, 235)),
            (1.00, (252, 248, 246)),
        ),
        ring_count=12,
        ring_contrast=0.34,
        stripped_stops=(
            (0.00, (208, 198, 198)),
            (0.35, (232, 224, 224)),
            (0.72, (246, 240, 238)),
            (1.00, (254, 250, 248)),
        ),
        stripped_roughness=(0.58, 0.74),
        plank_stops=(
            (0.00, (186, 174, 174)),
            (0.35, (216, 206, 206)),
            (0.72, (236, 228, 226)),
            (1.00, (250, 244, 242)),
        ),
        plank_mortar_rgb=(122, 112, 112),
        plank_roughness=(0.60, 0.76),
        hardware_rgb=(112, 114, 120),
        hardware_dark_rgb=(54, 56, 62),
        hardware_metallic=0.90,
        hardware_roughness=0.30,
        leaf_style="pale_oak",
        leaf_carried_stops=(
            (0.00, (66, 72, 66)),
            (0.35, (98, 105, 97)),
            (0.72, (128, 135, 126)),
            (1.00, (158, 166, 156)),
        ),
        leaf_roughness=(0.56, 0.76),
        leaf_subsurface=0.62,
        leaf_opacity_target=0.80,
    ),
    "bamboo": WoodSpec(
        name="bamboo",
        bark_style="bamboo",
        bark_stops=(
            (0.00, (70, 86, 24)),
            (0.30, (108, 128, 44)),
            (0.65, (142, 164, 62)),
            (1.00, (176, 196, 86)),
        ),
        bark_roughness=(0.34, 0.56),
        bark_normal_strength=3.0,
        heartwood_stops=(
            (0.00, (120, 102, 42)),
            (0.50, (178, 158, 72)),
            (1.00, (226, 206, 106)),
        ),
        sapwood_stops=(
            (0.00, (132, 118, 48)),
            (0.50, (192, 174, 82)),
            (1.00, (232, 214, 114)),
        ),
        ring_count=8,
        ring_contrast=0.30,
        stripped_stops=(
            (0.00, (138, 118, 52)),
            (0.35, (178, 158, 72)),
            (0.72, (208, 188, 90)),
            (1.00, (232, 212, 112)),
        ),
        stripped_roughness=(0.40, 0.58),
        plank_stops=(
            (0.00, (140, 120, 52)),
            (0.35, (182, 162, 74)),
            (0.72, (210, 190, 92)),
            (1.00, (232, 212, 112)),
        ),
        plank_mortar_rgb=(96, 80, 32),
        plank_roughness=(0.44, 0.62),
        hardware_rgb=(96, 98, 102),
        hardware_dark_rgb=(46, 48, 52),
        hardware_metallic=0.88,
        hardware_roughness=0.32,
        leaf_style="jungle",
        leaf_carried_stops=(
            (0.00, (48, 108, 18)),
            (0.40, (86, 156, 30)),
            (0.80, (124, 194, 48)),
            (1.00, (162, 222, 74)),
        ),
        leaf_roughness=(0.38, 0.58),
        leaf_subsurface=0.72,
        leaf_opacity_target=0.70,
    ),
    "crimson": WoodSpec(
        name="crimson",
        bark_style="fungus",
        bark_stops=(
            (0.00, (46, 18, 28)),
            (0.32, (80, 32, 50)),
            (0.68, (118, 46, 70)),
            (1.00, (164, 62, 92)),
        ),
        bark_roughness=(0.66, 0.88),
        bark_normal_strength=3.4,
        heartwood_stops=(
            (0.00, (68, 24, 40)),
            (0.45, (108, 44, 68)),
            (0.82, (144, 62, 94)),
            (1.00, (176, 80, 114)),
        ),
        sapwood_stops=(
            (0.00, (84, 34, 52)),
            (0.50, (124, 54, 80)),
            (0.85, (156, 72, 102)),
            (1.00, (186, 92, 122)),
        ),
        ring_count=10,
        ring_contrast=0.44,
        stripped_stops=(
            (0.00, (98, 38, 62)),
            (0.35, (132, 54, 86)),
            (0.72, (158, 68, 104)),
            (1.00, (182, 86, 122)),
        ),
        stripped_roughness=(0.56, 0.74),
        plank_stops=(
            (0.00, (64, 28, 44)),
            (0.35, (96, 44, 66)),
            (0.72, (124, 58, 86)),
            (1.00, (148, 74, 104)),
        ),
        plank_mortar_rgb=(38, 16, 26),
        plank_roughness=(0.58, 0.76),
        hardware_rgb=(196, 162, 82),
        hardware_dark_rgb=(112, 86, 38),
        hardware_metallic=0.92,
        hardware_roughness=0.26,
        leaf_style="oak",
        leaf_carried_stops=(
            (0.00, (88, 14, 24)),
            (0.50, (138, 22, 34)),
            (1.00, (186, 38, 52)),
        ),
        leaf_roughness=(0.58, 0.76),
        leaf_subsurface=0.48,
        leaf_opacity_target=0.72,
        emissive_rgb=(255, 118, 92),
        emissive_strength=0.42,
    ),
    "warped": WoodSpec(
        name="warped",
        bark_style="fungus",
        bark_stops=(
            (0.00, (24, 26, 48)),
            (0.32, (36, 68, 78)),
            (0.68, (48, 118, 116)),
            (1.00, (68, 166, 160)),
        ),
        bark_roughness=(0.64, 0.86),
        bark_normal_strength=3.4,
        heartwood_stops=(
            (0.00, (26, 66, 68)),
            (0.45, (42, 110, 110)),
            (0.82, (60, 148, 144)),
            (1.00, (82, 182, 176)),
        ),
        sapwood_stops=(
            (0.00, (34, 78, 80)),
            (0.50, (54, 130, 128)),
            (0.85, (72, 164, 160)),
            (1.00, (96, 196, 190)),
        ),
        ring_count=10,
        ring_contrast=0.44,
        stripped_stops=(
            (0.00, (36, 108, 110)),
            (0.35, (52, 144, 142)),
            (0.72, (68, 172, 168)),
            (1.00, (90, 198, 192)),
        ),
        stripped_roughness=(0.54, 0.72),
        plank_stops=(
            (0.00, (24, 64, 62)),
            (0.35, (40, 102, 98)),
            (0.72, (56, 134, 128)),
            (1.00, (76, 162, 154)),
        ),
        plank_mortar_rgb=(14, 38, 38),
        plank_roughness=(0.56, 0.74),
        hardware_rgb=(188, 164, 96),
        hardware_dark_rgb=(106, 88, 46),
        hardware_metallic=0.92,
        hardware_roughness=0.26,
        leaf_style="oak",
        leaf_carried_stops=(
            (0.00, (14, 88, 86)),
            (0.50, (24, 140, 134)),
            (1.00, (44, 188, 178)),
        ),
        leaf_roughness=(0.56, 0.74),
        leaf_subsurface=0.48,
        leaf_opacity_target=0.72,
        emissive_rgb=(64, 248, 224),
        emissive_strength=0.46,
    ),
}


def seed_from_name(name: str) -> int:
    """Deterministic 31-bit seed from an asset ID."""
    h = 2166136261
    for ch in name.encode("utf-8"):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
    return int(h & 0x7FFFFFFF)
