#!/usr/bin/env python3
"""Batch-convert A2D2 palette masks.

Example: convert_a2d2.py --source-root /data/audi-A2D2 --output-root /exports/a2d2
"""
from converter_common import run_a2d2


if __name__ == "__main__":
    raise SystemExit(run_a2d2())
