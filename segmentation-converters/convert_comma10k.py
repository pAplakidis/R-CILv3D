#!/usr/bin/env python3
"""Batch-convert comma10k masks.

Example: convert_comma10k.py --source-root /data/comma10k --output-root /exports/comma10k
"""
from converter_common import run_comma


if __name__ == "__main__":
    raise SystemExit(run_comma())
