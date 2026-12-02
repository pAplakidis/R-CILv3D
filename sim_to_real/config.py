"""Mounted segmentation dataset locations."""

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get(
    "TESLAPILOT_DATA_ROOT",
    "/media/koxlis/1df33668-18ec-4921-9ad7-15336ad99069/Datasets/TeslaPilot"
)).expanduser()

# comma10k
COMMA10K_PATH = DATA_ROOT / "comma10k"
COMMA10K_CONVERTED_PATH = DATA_ROOT / "comma10k-converted"

# Audi A2D2
AUDI_A2D2_PATH = DATA_ROOT / "audi-A2D2"
AUDI_A2D2_CONVERTED_PATH = DATA_ROOT / "audi-A2D2-converted"

# BDD100K
BDD100K_PATH = DATA_ROOT / "BDD100K" / "extracted"
BDD100K_CONVERTED_PATH = DATA_ROOT / "BDD100K-converted"

# Cityscapes
CITYSCAPES_PATH = DATA_ROOT / "cityscapes"

# Waymo
WAYMO_PATH = DATA_ROOT / "waymo"

# KITTI-360
KITTI360_PATH = DATA_ROOT / "KITTI-360"
KITTI360_CONVERTED_PATH = DATA_ROOT / "KITTI-360-converted"
KITTI360_CAMERAS = ("00",)
