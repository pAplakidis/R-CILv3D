"""Mounted segmentation dataset locations."""

from pathlib import Path


COMMA10K_PATH = Path("/media/pavlos/HDD1/Datasets/comma10k")
AUDI_A2D2_PATH = Path("/media/pavlos/HDD1/Datasets/audi-A2D2")
CITYSCAPES_PATH = Path("/media/pavlos/HDD1/Datasets/TeslaPilot/cityscapes")
WAYMO_PATH = Path("/media/pavlos/HDD1/Datasets/TeslaPilot/waymo")
KITTI360_PATH = Path("/home/pavlos/Dev/CILv3D/data/KITTI-360")
KITTI360_CAMERAS = ("00",)  # Change to ("00", "01") after camera 01 annotations are extracted.
