#!/usr/bin/env python3
"""Batch-convert KITTI-360 semantic IDs to raw Cityscapes label IDs."""

from converter_common import run_kitti360


if __name__ == "__main__":
    raise SystemExit(run_kitti360())
