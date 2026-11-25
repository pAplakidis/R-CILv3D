#!/usr/bin/env python3
"""Validate local Waymo raw labelIds in place.

Example: convert_waymo.py --source-root /data/waymo --splits train val
"""
from converter_common import DEFAULT_WAYMO_ROOT, run_identity


if __name__ == "__main__":
    raise SystemExit(run_identity("waymo", DEFAULT_WAYMO_ROOT, ("leftImg8bit",), ("gtFine",)))
