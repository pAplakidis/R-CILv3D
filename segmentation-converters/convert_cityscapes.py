#!/usr/bin/env python3
"""Validate Cityscapes raw labelIds in place.

Example: convert_cityscapes.py --source-root /data/cityscapes --splits train val
"""
from converter_common import DEFAULT_CITYSCAPES_ROOT, run_identity


if __name__ == "__main__":
    raise SystemExit(run_identity(
        "cityscapes", DEFAULT_CITYSCAPES_ROOT, ("leftImg8bit_trainvaltest", "leftImg8bit"),
        ("gtFine_trainvaltest", "gtFine"),
    ))
