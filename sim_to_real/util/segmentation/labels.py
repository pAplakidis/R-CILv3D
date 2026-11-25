"""Exact source-label conversion to raw Cityscapes-style IDs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

TARGET_IDS = frozenset(range(35)) | {255}
COMMA_MAPPING_VERSION = "comma10k-policy-v1"
A2D2_MAPPING_VERSION = "a2d2-class-list-policy-v1"
KITTI360_MAPPING_VERSION = "kitti360-labelids-policy-v1"
KITTI360_SOURCE_TO_TARGET = {
    **{source_id: source_id for source_id in range(34)},
    34: 11, 35: 13, 36: 16, 37: 17,
    **{source_id: 255 for source_id in range(38, 45)},
    255: 255,
}
COMMA_MAPPING = {
    "#402020": 7, "#ff0000": 34, "#808060": 0,
    "#00ff66": 26, "#cc00ff": 1, "#00ccff": 0,
}
A2D2_NAMES = {
    "Car 1": 26, "Car 2": 26, "Car 3": 26, "Car 4": 26,
    "Bicycle 1": 33, "Bicycle 2": 33, "Bicycle 3": 33, "Bicycle 4": 33,
    "Pedestrian 1": 24, "Pedestrian 2": 24, "Pedestrian 3": 24,
    "Truck 1": 27, "Truck 2": 27, "Truck 3": 27,
    "Small vehicles 1": 255, "Small vehicles 2": 255, "Small vehicles 3": 255,
    "Traffic signal 1": 19, "Traffic signal 2": 19, "Traffic signal 3": 19,
    "Traffic sign 1": 20, "Traffic sign 2": 20, "Traffic sign 3": 20,
    "Utility vehicle 1": 255, "Utility vehicle 2": 255, "Sidebars": 255,
    "Speed bumper": 7, "Curbstone": 255, "Solid line": 34,
    "Irrelevant signs": 255, "Road blocks": 255, "Tractor": 255,
    "Non-drivable street": 0, "Zebra crossing": 34, "Obstacles / trash": 255,
    "Poles": 17, "RD restricted area": 255, "Animals": 255,
    "Grid structure": 255, "Signal corpus": 255, "Drivable cobblestone": 7,
    "Electronic traffic": 255, "Slow drive area": 7, "Nature object": 21,
    "Parking area": 9, "Sidewalk": 8, "Ego car": 1,
    "Painted driv. instr.": 34, "Traffic guide obj.": 255, "Dashed line": 34,
    "RD normal street": 7, "Sky": 23, "Buildings": 11,
    "Blurred area": 255, "Rain dirt": 255,
}


class LabelError(RuntimeError):
    """Malformed source annotation or target IDs."""


def _rgb(color: str, context: str) -> tuple[int, int, int]:
    if not isinstance(color, str) or len(color) != 7 or not color.startswith("#"):
        raise LabelError(f"invalid {context} color: {color!r}")
    try:
        return tuple(int(color[index:index + 2], 16) for index in (1, 3, 5))  # type: ignore[return-value]
    except ValueError as exc:
        raise LabelError(f"invalid {context} color: {color!r}") from exc


def load_a2d2_mapping(class_list: str | Path) -> dict[str, int]:
    """Read textual A2D2 color metadata; never opens an image."""
    path = Path(class_list)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LabelError(f"cannot load A2D2 class_list.json: {path}: {exc}") from exc
    if not isinstance(payload, dict) or set(payload.values()) != set(A2D2_NAMES):
        actual = set(payload.values()) if isinstance(payload, dict) else set()
        raise LabelError(
            "A2D2 class mapping mismatch: "
            f"missing policy names={sorted(set(A2D2_NAMES) - actual)}; "
            f"unhandled source names={sorted(actual - set(A2D2_NAMES))}"
        )
    result: dict[str, int] = {}
    for color, name in payload.items():
        if not isinstance(name, str):
            raise LabelError(f"A2D2 class name must be text for color {color!r}")
        _rgb(color, f"A2D2 class {name}")
        result[color.lower()] = A2D2_NAMES[name]
    return result


def convert_palette(image: Image.Image, mapping: dict[str, int], context: str) -> np.ndarray:
    """Convert exact opaque RGBA colors. Unknown and transparent pixels ignore."""
    rgba = np.asarray(image.convert("RGBA"))
    output = np.full(rgba.shape[:2], 255, dtype=np.uint8)
    opaque = rgba[..., 3] == 255
    for color, target in mapping.items():
        red, green, blue = _rgb(color, context)
        hit = opaque & (rgba[..., 0] == red) & (rgba[..., 1] == green) & (rgba[..., 2] == blue)
        output[hit] = target
    return output


def read_identity_mask(image: Image.Image, context: str) -> np.ndarray:
    if image.mode not in {"1", "L", "P", "I", "I;16", "I;16B", "I;16L"}:
        raise LabelError(f"label must be single-channel integer PNG, got {image.mode}: {context}")
    values = np.asarray(image)
    if values.ndim != 2 or values.dtype.kind not in "ui":
        raise LabelError(f"label must contain integer single-channel values: {context}")
    invalid = sorted({int(value) for value in np.unique(values)} - TARGET_IDS)
    if invalid:
        raise LabelError(f"invalid target IDs in {context}: {', '.join(map(str, invalid[:12]))}")
    return values.astype(np.uint8, copy=False)


def convert_kitti360_mask(image: Image.Image, context: str = "KITTI-360") -> np.ndarray:
    """Map native KITTI-360 semantic IDs after validating source vocabulary."""
    if image.mode not in {"1", "L", "P", "I", "I;16", "I;16B", "I;16L"}:
        raise LabelError(f"KITTI-360 label must be single-channel integer PNG, got {image.mode}: {context}")
    values = np.asarray(image)
    if values.ndim != 2 or values.dtype.kind not in "ui":
        raise LabelError(f"KITTI-360 label must contain integer single-channel values: {context}")
    invalid = sorted({int(value) for value in np.unique(values)} - set(KITTI360_SOURCE_TO_TARGET))
    if invalid:
        raise LabelError(f"unknown KITTI-360 source IDs in {context}: {', '.join(map(str, invalid[:12]))}")
    output = np.full(values.shape, 255, dtype=np.uint8)
    for source_id, target_id in KITTI360_SOURCE_TO_TARGET.items():
        output[values == source_id] = target_id
    return output


def labels_to_one_hot(labels: torch.Tensor, num_classes: int = 35) -> torch.Tensor:
    """One-hot raw IDs 0..34; ignore (255) becomes all-zero channels.

    Labels may include one singleton channel before spatial dimensions, for
    example ``[B, 1, H, W]``. Returned channels occupy that same position.
    """
    if num_classes != 35:
        raise ValueError("raw vocabulary is exactly classes 0..34; num_classes must be 35")
    if labels.dtype != torch.int64:
        raise TypeError("labels must be int64 raw IDs")
    values = labels.squeeze(-3) if labels.ndim >= 3 and labels.shape[-3] == 1 else labels
    valid = (values >= 0) & (values < num_classes)
    safe = values.clamp(0, num_classes - 1)
    one_hot = torch.nn.functional.one_hot(safe, num_classes=num_classes).float()
    return (one_hot * valid.unsqueeze(-1)).movedim(-1, -3)
