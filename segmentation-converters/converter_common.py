"""Standalone helpers for raw-Cityscapes segmentation batch converters.

This module deliberately has no project imports.  Converter scripts beside it
can therefore be called from any working directory.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Iterable

import os
import re
import json
import argparse
import tempfile
import numpy as np
from tqdm import tqdm
from PIL import Image
from pathlib import Path
from collections import Counter


DATA_ROOT = "/media/koxlis/1df33668-18ec-4921-9ad7-15336ad99069/Datasets/TeslaPilot"
DEFAULT_BDD100K_ROOT = f"{DATA_ROOT}/BDD100K/extracted"
BDD100K_MAPPING_VERSION = "bdd100k-trainid-to-cityscapes-labelid-v1"
BDD100K_TRAIN_TO_LABEL = {
    0: 7, 1: 8, 2: 11, 3: 12, 4: 13, 5: 17, 6: 19,
    7: 20, 8: 21, 9: 22, 10: 23, 11: 24, 12: 25,
    13: 26, 14: 27, 15: 28, 16: 31, 17: 32, 18: 33,
    255: 255,
}
DEFAULT_COMMA_ROOT = f"{DATA_ROOT}/comma10k"
DEFAULT_A2D2_ROOT = f"{DATA_ROOT}/audi-A2D2"
DEFAULT_CITYSCAPES_ROOT = f"{DATA_ROOT}/TeslaPilot/cityscapes"
DEFAULT_WAYMO_ROOT = f"{DATA_ROOT}/TeslaPilot/waymo"
DEFAULT_KITTI360_ROOT = f"{DATA_ROOT}/KITTI-360"
KITTI360_MAPPING_VERSION = f"kitti360-labelids-policy-v1"

TARGET_IDS = frozenset(range(35)) | {255}
COMMA_MAPPING = {
    "#402020": 7,
    "#ff0000": 34,
    "#808060": 0,
    "#00ff66": 26,
    "#cc00ff": 1,
    "#00ccff": 0,
}
COMMA_FAMILIES = {
    "road": ("imgs", "masks"),
    "second": ("imgs2", "masks2"),
    "driver": ("imgsd", "masksd"),
}
KITTI360_SOURCE_TO_TARGET = {
    **{source_id: source_id for source_id in range(34)},
    34: 11, 35: 13, 36: 16, 37: 17,
    **{source_id: 255 for source_id in range(38, 45)},
    255: 255,
}
A2D2_MAPPING = {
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


class ConverterError(RuntimeError):
    """Expected input, contract, or preflight failure."""


class DimensionMismatchError(ConverterError):
    """An RGB image and segmentation mask have different pixel dimensions."""


@dataclass(frozen=True)
class Pair:
    key: str
    image: Path
    mask: Path


@dataclass(frozen=True)
class Plan:
    pair: Pair
    destination: Path | None
    status: str
    diagnostics: dict


def resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def relative_or_error(path: Path, root: Path, description: str) -> Path:
    try:
        return path.relative_to(root)
    except ValueError as exc:
        raise ConverterError(f"{description} is outside root: {path}") from exc


def require_existing_dir(path: str | Path, label: str) -> Path:
    result = resolved(path)
    if not result.is_dir():
        raise ConverterError(f"{label} is not a directory: {result}")
    return result


def pngs(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.rglob("*.png") if path.is_file())


def discover_pairs(
    images: Iterable[tuple[str, Path]], masks: Iterable[tuple[str, Path]]
) -> tuple[list[Pair], list[dict]]:
    """Build maps independently, reject duplicate keys, retain both gaps."""
    def indexed(entries: Iterable[tuple[str, Path]], kind: str) -> dict[str, Path]:
        result: dict[str, Path] = {}
        for key, path in entries:
            prior = result.get(key)
            if prior is not None:
                raise ConverterError(
                    f"duplicate {kind} pairing key {key}: {prior} and {path}"
                )
            result[key] = path
        return result

    image_map = indexed(images, "RGB")
    mask_map = indexed(masks, "mask")
    image_keys, mask_keys = set(image_map), set(mask_map)
    skipped = [
        {"key": key, "status": "skipped", "reason": "missing-mask", "image": str(image_map[key])}
        for key in sorted(image_keys - mask_keys)
    ] + [
        {"key": key, "status": "skipped", "reason": "missing-rgb", "mask": str(mask_map[key])}
        for key in sorted(mask_keys - image_keys)
    ]
    pairs = [Pair(key, image_map[key], mask_map[key]) for key in sorted(image_keys & mask_keys)]
    return pairs, skipped


def enforce_pairing(skipped: list[dict], skip_unpaired: bool) -> None:
    if skipped and not skip_unpaired:
        counts = Counter(record["reason"] for record in skipped)
        text = ", ".join(f"{reason}={count}" for reason, count in sorted(counts.items()))
        raise ConverterError(f"unpaired inputs ({text}); use --skip-unpaired to exclude them")


def validate_label(path: Path, expected_size: tuple[int, int] | None = None) -> np.ndarray:
    """Read an integer, semantically single-channel target-ID PNG without casting."""
    try:
        with Image.open(path) as image:
            if expected_size is not None and image.size != expected_size:
                raise ConverterError(
                    f"dimension mismatch: {path} is {image.size}, expected {expected_size}"
                )
            if image.mode not in {"1", "L", "P", "I", "I;16", "I;16B", "I;16L"}:
                raise ConverterError(f"label must be a single-channel integer PNG, got {image.mode}: {path}")
            values = np.asarray(image)
    except OSError as exc:
        raise ConverterError(f"cannot read PNG: {path}: {exc}") from exc
    if values.ndim != 2 or values.dtype.kind not in "ui":
        raise ConverterError(f"label must contain integer single-channel values: {path}")
    unique = np.unique(values)
    invalid = [int(value) for value in unique if int(value) not in TARGET_IDS]
    if invalid:
        rendered = ", ".join(str(value) for value in invalid[:12])
        suffix = " ..." if len(invalid) > 12 else ""
        raise ConverterError(f"invalid target IDs in {path}: {rendered}{suffix}")
    return values.astype(np.uint8, copy=False)


def load_rgba(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGBA"))
    except OSError as exc:
        raise ConverterError(f"cannot read source mask PNG: {path}: {exc}") from exc


def color_to_rgb(color: str, source: str) -> tuple[int, int, int]:
    if not isinstance(color, str) or len(color) != 7 or not color.startswith("#"):
        raise ConverterError(f"invalid {source} color: {color!r}")
    try:
        return tuple(int(color[index:index + 2], 16) for index in (1, 3, 5))  # type: ignore[return-value]
    except ValueError as exc:
        raise ConverterError(f"invalid {source} color: {color!r}") from exc


def convert_rgba(path: Path, mapping: dict[str, int], mapping_version: str) -> tuple[np.ndarray, dict]:
    """Exact-color conversion. Transparent and unmatched pixels remain ignore."""
    rgba = load_rgba(path)
    rgb = rgba[..., :3]
    opaque = rgba[..., 3] == 255
    output = np.full(rgba.shape[:2], 255, dtype=np.uint8)
    matched = np.zeros(output.shape, dtype=bool)
    for color, target_id in mapping.items():
        red, green, blue = color_to_rgb(color, mapping_version)
        hit = opaque & (rgb[..., 0] == red) & (rgb[..., 1] == green) & (rgb[..., 2] == blue)
        output[hit] = target_id
        matched |= hit
    unknown = opaque & ~matched
    unknown_values = np.unique(rgb[unknown].reshape(-1, 3), axis=0) if np.any(unknown) else np.empty((0, 3), dtype=np.uint8)
    return output, {
        "ignored_pixels": int(np.count_nonzero(output == 255)),
        "transparent_pixels": int(np.count_nonzero(~opaque)),
        "unknown_color_pixels": int(np.count_nonzero(unknown)),
        "unknown_colors": ["#{:02x}{:02x}{:02x}".format(*value) for value in unknown_values],
        "mapping_version": mapping_version,
    }


def convert_kitti360_label(path: Path) -> tuple[np.ndarray, dict]:
    """Map KITTI-360 semantic IDs after rejecting every unknown source ID."""
    try:
        with Image.open(path) as image:
            if image.mode not in {"1", "L", "P", "I", "I;16", "I;16B", "I;16L"}:
                raise ConverterError(f"KITTI-360 label must be single-channel integer PNG, got {image.mode}: {path}")
            values = np.asarray(image)
    except OSError as exc:
        raise ConverterError(f"cannot read KITTI-360 source mask PNG: {path}: {exc}") from exc
    if values.ndim != 2 or values.dtype.kind not in "ui":
        raise ConverterError(f"KITTI-360 label must contain integer single-channel values: {path}")
    source_ids = {int(value) for value in np.unique(values)}
    invalid = sorted(source_ids - set(KITTI360_SOURCE_TO_TARGET))
    if invalid:
        rendered = ", ".join(map(str, invalid[:12]))
        suffix = " ..." if len(invalid) > 12 else ""
        raise ConverterError(f"unknown KITTI-360 source IDs in {path}: {rendered}{suffix}")
    output = np.full(values.shape, 255, dtype=np.uint8)
    for source_id, target_id in KITTI360_SOURCE_TO_TARGET.items():
        output[values == source_id] = target_id
    invalid_target = {int(value) for value in np.unique(output)} - TARGET_IDS
    if invalid_target:
        raise ConverterError(f"KITTI-360 policy produced invalid target IDs: {sorted(invalid_target)}")
    return output, {
        "mapping_version": KITTI360_MAPPING_VERSION,
        "ignored_pixels": int(np.count_nonzero(output == 255)),
        "source_ignored_pixels": int(np.count_nonzero(np.isin(values, list(range(38, 45)) + [255]))),
        "transparent_pixels": 0,
        "unknown_color_pixels": 0,
        "unknown_colors": [],
    }


def kitti360_partition_frames(partition_file: Path) -> list[tuple[str, str]]:
    """Extract official-list drive/frame records without trusting path column order."""
    try:
        lines = partition_file.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ConverterError(f"cannot read KITTI-360 partition list: {partition_file}: {exc}") from exc
    frames: list[tuple[str, str]] = []
    drive_pattern = re.compile(r"2013_05_28_drive_\d+_sync")
    frame_pattern = re.compile(r"(?<!\d)(\d{10})(?!\d)")
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        drive_match = drive_pattern.search(line)
        frame_match = frame_pattern.search(line)
        if drive_match is None or frame_match is None:
            raise ConverterError(f"malformed KITTI-360 partition record {partition_file}:{line_number}: {line!r}")
        frames.append((drive_match.group(0), frame_match.group(1)))
    return frames


def kitti360_entries(
    root: Path,
    partitions: Iterable[str],
    cameras: Iterable[str],
    drives: Iterable[str] | None = None,
    image_01_annotations: Path | None = None,
) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """Build independent KITTI-360 RGB and semantic maps from official lists."""
    semantics_train = root / "data_2d_semantics" / "train"
    require_existing_dir(semantics_train, "KITTI-360 semantic partition directory")
    selected_drives = None if drives is None else set(drives)
    images: list[tuple[str, Path]] = []
    masks: list[tuple[str, Path]] = []
    annotation_roots = {
        "00": semantics_train,
        "01": image_01_annotations or root / "data_2d_semantics_image_01" / "data_2d_semantics" / "train",
    }
    for partition in partitions:
        partition_file = semantics_train / f"2013_05_28_drive_{partition}_frames.txt"
        for drive, frame in kitti360_partition_frames(partition_file):
            if selected_drives is not None and drive not in selected_drives:
                continue
            for camera in cameras:
                key = f"kitti360/{partition}/{drive}/image_{camera}/{frame}"
                image = root / "data_2d_raw" / drive / f"image_{camera}" / "data_rect" / f"{frame}.png"
                mask = annotation_roots[camera] / drive / f"image_{camera}" / "semantic" / f"{frame}.png"
                if image.is_file():
                    images.append((key, image))
                if mask.is_file():
                    masks.append((key, mask))
    return images, masks


def parse_kitti360(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse KITTI-360 conversion scope and output options."""
    parser = argparse.ArgumentParser(description="Convert KITTI-360 semantic IDs to raw Cityscapes labelIds.")
    parser.add_argument("--source-root", default=DEFAULT_KITTI360_ROOT, help="KITTI-360 root")
    parser.add_argument("--output-root", required=True, help="new labels-only root outside source root")
    parser.add_argument("--partitions", nargs="+", choices=("train", "val"), default=["train", "val"])
    parser.add_argument("--cameras", nargs="+", choices=("00", "01"), default=["00"])
    parser.add_argument("--drives", nargs="+", help="only official-list drive names")
    parser.add_argument("--image-01-annotations", help="camera 01 semantic train root override")
    parser.add_argument("--skip-unpaired", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", help="JSONL provenance path; default OUTPUT_ROOT/manifest.jsonl")
    return parser.parse_args(argv)


def run_kitti360(argv: list[str] | None = None) -> int:
    """Convert selected official KITTI-360 partition-list entries."""
    try:
        args = parse_kitti360(argv)
        root = require_existing_dir(args.source_root, "source root")
        image_01_annotations = resolved(args.image_01_annotations) if args.image_01_annotations else None
        images, masks = kitti360_entries(root, args.partitions, args.cameras, args.drives, image_01_annotations)
        pairs, skipped = discover_pairs(images, masks)
        enforce_pairing(skipped, args.skip_unpaired)
        output_root = resolved(args.output_root)
        manifest = resolved(args.manifest) if args.manifest else output_root / "manifest.jsonl"
        scope = {"partitions": args.partitions, "cameras": args.cameras, "drives": args.drives}
        convert_dataset(pairs, skipped, "kitti360", root, scope, output_root,
                        convert_kitti360_label, KITTI360_MAPPING_VERSION, args.dry_run, manifest)
        return 0
    except (ConverterError, OSError) as exc:
        print(f"error: {exc}")
        return 2


def load_a2d2_mapping(class_list: Path) -> dict[str, int]:
    try:
        payload = json.loads(class_list.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConverterError(f"cannot load A2D2 class_list.json: {class_list}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConverterError(f"A2D2 class_list.json must be object: {class_list}")
    source_names = set(payload.values())
    expected_names = set(A2D2_MAPPING)
    if source_names != expected_names:
        missing = sorted(expected_names - source_names)
        stale = sorted(source_names - expected_names)
        raise ConverterError(
            "A2D2 class mapping mismatch: "
            f"missing policy names={missing}; unhandled source names={stale}"
        )
    colors: dict[str, int] = {}
    for color, name in payload.items():
        if not isinstance(name, str):
            raise ConverterError(f"A2D2 class name must be text for color {color!r}")
        target_id = A2D2_MAPPING[name]
        colors[color] = target_id
        color_to_rgb(color, f"A2D2 class {name}")
    if len(colors) != len(payload):
        raise ConverterError("A2D2 class_list.json has duplicate class colors")
    return colors


def check_image_dimensions(pair: Pair) -> tuple[int, int]:
    try:
        with Image.open(pair.image) as image:
            image_size = image.size
        with Image.open(pair.mask) as mask:
            mask_size = mask.size
    except OSError as exc:
        raise ConverterError(f"cannot read pair {pair.key}: {exc}") from exc
    if image_size != mask_size:
        raise DimensionMismatchError(
            f"dimension mismatch for {pair.key}: RGB {image_size}, mask {mask_size}"
        )
    return image_size


def atomic_write_png(destination: Path, values: np.ndarray) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".segmentation-", suffix=".png", dir=destination.parent)
    try:
        os.close(descriptor)
        Image.fromarray(values, mode="L").save(temporary_name, format="PNG")
        # Link publication fails atomically if another process created the target
        # after preflight, unlike os.replace() which would silently overwrite it.
        try:
            os.link(temporary_name, destination)
        except FileExistsError as exc:
            raise ConverterError(f"destination appeared after preflight: {destination}") from exc
        os.unlink(temporary_name)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def ensure_external(path: Path, source_root: Path, label: str) -> None:
    try:
        path.relative_to(source_root)
    except ValueError:
        return
    raise ConverterError(f"{label} must be outside source root: {path}")


def manifest_record(plan: Plan, dataset: str, source_root: Path, scope: dict) -> dict:
    pair = plan.pair
    record = {
        "dataset": dataset,
        "source_root": str(source_root),
        "scope": scope,
        "pair_key": pair.key,
        "rgb": str(pair.image),
        "source_mask": str(pair.mask),
        "destination": str(plan.destination) if plan.destination else None,
        "status": plan.status,
        **plan.diagnostics,
    }
    return record


def skipped_manifest_record(record: dict, dataset: str, source_root: Path, scope: dict, mapping_version: str) -> dict:
    return {
        "dataset": dataset,
        "source_root": str(source_root),
        "scope": scope,
        "pair_key": record["key"],
        "rgb": record.get("image"),
        "source_mask": record.get("mask"),
        "destination": None,
        "mapping_version": mapping_version,
        "status": "skipped",
        "reason": record["reason"],
        "ignored_pixels": 0,
        "transparent_pixels": 0,
        "unknown_color_pixels": 0,
        "unknown_colors": [],
    }


def write_manifest(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".segmentation-manifest-", suffix=".jsonl", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def report(plans: list[Plan], skipped: list[dict], dry_run: bool) -> None:
    counts = Counter(plan.status for plan in plans)
    counts.update(record["status"] for record in skipped)
    suffix = " (dry run)" if dry_run else ""
    print("summary" + suffix + ": " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    for record in skipped:
        print(f"skipped {record['reason']}: {record['key']}")


def convert_dataset(
    pairs: list[Pair],
    skipped: list[dict],
    dataset: str,
    source_root: Path,
    scope: dict,
    output_root: Path,
    converter: Callable[[Path], tuple[np.ndarray, dict]],
    mapping_version: str,
    dry_run: bool,
    manifest: Path | None,
    skip_dimension_mismatch: bool = False,
) -> None:
    """Preflight every source/destination before creating any output directory."""
    ensure_external(output_root, source_root, "output root")
    if manifest is not None:
        ensure_external(manifest, source_root, "manifest")
    plans: list[Plan] = []
    destinations: set[Path] = set()
    for pair in tqdm(pairs, desc=f"{dataset}: preflight", unit="mask"):
        try:
            image_size = check_image_dimensions(pair)
        except DimensionMismatchError:
            if not skip_dimension_mismatch:
                raise
            skipped.append({
                "key": pair.key,
                "status": "skipped",
                "reason": "dimension-mismatch",
                "image": str(pair.image),
                "mask": str(pair.mask),
            })
            continue
        expected, diagnostics = converter(pair.mask)
        if expected.shape[::-1] != image_size:
            raise ConverterError(f"converted label dimension mismatch: {pair.mask}")
        destination = output_root / relative_or_error(pair.mask, source_root, "source mask")
        destination = destination.resolve()
        if destination in destinations:
            raise ConverterError(f"output destination collision: {destination}")
        destinations.add(destination)
        if destination.exists():
            actual = validate_label(destination, image_size)
            if not np.array_equal(actual, expected):
                raise ConverterError(f"existing destination differs from conversion: {destination}")
            status = "reused"
        else:
            status = "converted"
        plans.append(Plan(pair, destination, status, diagnostics))

    if manifest is not None and manifest in destinations:
        raise ConverterError(f"manifest collides with label destination: {manifest}")

    # All source conversion, dimensions, and existing output checks passed.
    if not dry_run:
        pending = [plan for plan in plans if plan.status == "converted"]
        for plan in tqdm(pending, desc=f"{dataset}: writing", unit="mask"):
            expected, _ = converter(plan.pair.mask)
            atomic_write_png(plan.destination, expected)  # type: ignore[arg-type]
        if manifest is not None:
            records = [manifest_record(plan, dataset, source_root, scope) for plan in plans]
            records.extend(skipped_manifest_record(record, dataset, source_root, scope, mapping_version) for record in skipped)
            write_manifest(manifest, records)
    report(plans, skipped, dry_run)


def validate_identity_dataset(
    pairs: list[Pair],
    skipped: list[dict],
    dataset: str,
    source_root: Path,
    scope: dict,
    manifest: Path | None,
) -> None:
    """Validate source raw labelIds in place; no output masks are created."""
    if manifest is not None:
        ensure_external(manifest, source_root, "manifest")
    plans: list[Plan] = []
    for pair in pairs:
        image_size = check_image_dimensions(pair)
        values = validate_label(pair.mask, image_size)
        plans.append(Plan(pair, None, "validated", {
            "mapping_version": "raw-cityscapes-labelids-v1",
            "ignored_pixels": int(np.count_nonzero(values == 255)),
            "transparent_pixels": 0,
            "unknown_color_pixels": 0,
            "unknown_colors": [],
        }))
    if manifest is not None:
        records = [manifest_record(plan, dataset, source_root, scope) for plan in plans]
        records.extend(skipped_manifest_record(record, dataset, source_root, scope, "raw-cityscapes-labelids-v1") for record in skipped)
        write_manifest(manifest, records)
    report(plans, skipped, False)


def parse_comma(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert comma10k exact-color masks to raw Cityscapes labelIds.",
        epilog="Example: convert_comma10k.py --source-root /data/comma10k --output-root /exports/comma10k",
    )
    parser.add_argument("--source-root", default=DEFAULT_COMMA_ROOT, help="comma10k root")
    parser.add_argument("--output-root", required=True, help="new labels-only root outside source root")
    parser.add_argument("--family", choices=sorted(COMMA_FAMILIES), default="road")
    parser.add_argument("--skip-unpaired", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", help="JSONL provenance path; default OUTPUT_ROOT/manifest.jsonl")
    return parser.parse_args(argv)


def run_comma(argv: list[str] | None = None) -> int:
    try:
        args = parse_comma(argv)
        root = require_existing_dir(args.source_root, "source root")
        image_dir, mask_dir = (root / part for part in COMMA_FAMILIES[args.family])
        require_existing_dir(image_dir, f"comma10k {args.family} RGB directory")
        require_existing_dir(mask_dir, f"comma10k {args.family} mask directory")
        image_entries = [(f"comma10k/{args.family}/{path.stem}", path) for path in pngs(image_dir)]
        mask_entries = [(f"comma10k/{args.family}/{path.stem}", path) for path in pngs(mask_dir)]
        pairs, skipped = discover_pairs(image_entries, mask_entries)
        enforce_pairing(skipped, args.skip_unpaired)
        output_root = resolved(args.output_root)
        manifest = resolved(args.manifest) if args.manifest else output_root / "manifest.jsonl"
        convert_dataset(pairs, skipped, "comma10k", root, {"family": args.family}, output_root,
                        lambda path: convert_rgba(path, COMMA_MAPPING, "comma10k-policy-v1"), "comma10k-policy-v1", args.dry_run,
                        manifest)
        return 0
    except (ConverterError, OSError) as exc:
        print(f"error: {exc}")
        return 2


def parse_a2d2(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert A2D2 class-list palette masks to raw Cityscapes labelIds.",
        epilog="Example: convert_a2d2.py --source-root /data/audi-A2D2 --output-root /exports/a2d2",
    )
    parser.add_argument("--source-root", default=DEFAULT_A2D2_ROOT, help="A2D2 root containing scene directories")
    parser.add_argument("--output-root", required=True, help="new labels-only root outside source root")
    parser.add_argument("--class-list", help="class_list.json; default SOURCE_ROOT/class_list.json")
    parser.add_argument("--scenes", nargs="+", help="only named scene directories")
    parser.add_argument("--cameras", nargs="+", help="only camera directory names")
    parser.add_argument("--skip-unpaired", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", help="JSONL provenance path; default OUTPUT_ROOT/manifest.jsonl")
    return parser.parse_args(argv)


def _a2d2_key(root: Path, path: Path, token: str) -> str | None:
    relative = relative_or_error(path, root, "A2D2 input")
    parts = relative.parts
    if len(parts) != 4 or parts[1] != token:
        return None
    stem = path.stem
    marker = "_camera_" if token == "camera" else "_label_"
    if marker not in stem:
        return None
    before, after = stem.split(marker, 1)
    after_parts = after.split("_", 1)
    if len(after_parts) != 2:
        return None
    return f"a2d2/{parts[0]}/{parts[2]}/{before}_{after_parts[1]}"


def run_a2d2(argv: list[str] | None = None) -> int:
    try:
        args = parse_a2d2(argv)
        root = require_existing_dir(args.source_root, "source root")
        mapping = load_a2d2_mapping(resolved(args.class_list) if args.class_list else root / "class_list.json")
        scenes = set(args.scenes or [path.name for path in root.iterdir() if path.is_dir()])
        cameras = set(args.cameras or [])
        image_entries, mask_entries = [], []
        for scene in sorted(scenes):
            scene_root = require_existing_dir(root / scene, f"A2D2 scene")
            camera_root = require_existing_dir(scene_root / "camera", f"A2D2 RGB directory for {scene}")
            label_root = require_existing_dir(scene_root / "label", f"A2D2 mask directory for {scene}")
            for path in pngs(camera_root):
                key = _a2d2_key(root, path, "camera")
                if key is None:
                    raise ConverterError(f"malformed A2D2 RGB path: {path}")
                if not cameras or path.parent.name in cameras:
                    image_entries.append((key, path))
            for path in pngs(label_root):
                key = _a2d2_key(root, path, "label")
                if key is None:
                    raise ConverterError(f"malformed A2D2 mask path: {path}")
                if not cameras or path.parent.name in cameras:
                    mask_entries.append((key, path))
        pairs, skipped = discover_pairs(image_entries, mask_entries)
        enforce_pairing(skipped, args.skip_unpaired)
        output_root = resolved(args.output_root)
        manifest = resolved(args.manifest) if args.manifest else output_root / "manifest.jsonl"
        convert_dataset(pairs, skipped, "a2d2", root,
                        {"scenes": sorted(scenes), "cameras": sorted(cameras)}, output_root,
                        lambda path: convert_rgba(path, mapping, "a2d2-class-list-policy-v1"), "a2d2-class-list-policy-v1", args.dry_run,
                        manifest)
        return 0
    except (ConverterError, OSError) as exc:
        print(f"error: {exc}")
        return 2


def parse_identity(dataset: str, default_root: str, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Validate {dataset} raw Cityscapes labelIds in place; writes no labels.",
        epilog=f"Example: convert_{dataset}.py --source-root /data/{dataset} --splits train val",
    )
    parser.add_argument("--source-root", default=default_root)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val"])
    parser.add_argument("--skip-unpaired", action="store_true")
    parser.add_argument("--manifest", help="optional JSONL provenance path outside source root")
    return parser.parse_args(argv)


def identity_entries(root: Path, image_base: Path, mask_base: Path, dataset: str, splits: list[str]) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    images, masks = [], []
    for split in splits:
        for path in pngs(image_base / split):
            suffix = "_leftImg8bit"
            if not path.stem.endswith(suffix):
                continue
            city = relative_or_error(path, image_base / split, "RGB input").parent.as_posix()
            frame = path.stem.removesuffix(suffix)
            images.append((f"{dataset}/{split}/{city}/{frame}", path))
        for path in pngs(mask_base / split):
            suffix = "_gtFine_labelIds"
            if not path.stem.endswith(suffix):
                continue
            city = relative_or_error(path, mask_base / split, "mask input").parent.as_posix()
            frame = path.stem.removesuffix(suffix)
            masks.append((f"{dataset}/{split}/{city}/{frame}", path))
    return images, masks


def run_identity(
    dataset: str,
    default_root: str,
    image_parts: tuple[str, ...],
    mask_parts: tuple[str, ...],
    argv: list[str] | None = None,
) -> int:
    try:
        args = parse_identity(dataset, default_root, argv)
        root = require_existing_dir(args.source_root, "source root")
        image_base = require_existing_dir(root.joinpath(*image_parts), f"{dataset} RGB root")
        mask_base = require_existing_dir(root.joinpath(*mask_parts), f"{dataset} mask root")
        for split in args.splits:
            require_existing_dir(image_base / split, f"{dataset} RGB split {split}")
            require_existing_dir(mask_base / split, f"{dataset} mask split {split}")
        images, masks = identity_entries(root, image_base, mask_base, dataset, args.splits)
        pairs, skipped = discover_pairs(images, masks)
        enforce_pairing(skipped, args.skip_unpaired)
        manifest = resolved(args.manifest) if args.manifest else None
        validate_identity_dataset(pairs, skipped, dataset, root, {"splits": args.splits}, manifest)
        return 0
    except (ConverterError, OSError) as exc:
        print(f"error: {exc}")
        return 2


def convert_bdd100k_label(path: Path) -> tuple[np.ndarray, dict]:
    """Convert official BDD100K semantic train-ID masks to raw Cityscapes labelIds.

    Source must be a single-channel integer PNG with values 0..18 or 255.
    Palette ('P') PNGs are read as indices, never RGB colors.
    """
    try:
        with Image.open(path) as image:
            if image.mode not in {"L", "P", "I", "I;16", "I;16B", "I;16L"}:
                raise ConverterError(f"BDD100K label must be single-channel integer PNG, got {image.mode}: {path}")
            source = np.asarray(image)
    except OSError as exc:
        raise ConverterError(f"cannot read BDD100K mask: {path}: {exc}") from exc

    if source.ndim != 2 or source.dtype.kind not in "ui":
        raise ConverterError(f"BDD100K mask must be a single-channel integer array: {path}")
    invalid = sorted({int(x) for x in np.unique(source)} - set(BDD100K_TRAIN_TO_LABEL))
    if invalid:
        raise ConverterError(f"unknown BDD100K train IDs in {path}: {invalid[:12]}")

    # Only use a lookup table after validating source IDs to avoid silent ID truncation.
    lut = np.full(256, 255, dtype=np.uint8)
    for train_id, label_id in BDD100K_TRAIN_TO_LABEL.items():
        lut[train_id] = label_id
    output = lut[source.astype(np.uint8)]
    return output, {
        "mapping_version": BDD100K_MAPPING_VERSION,
        "ignored_pixels": int(np.count_nonzero(output == 255)),
        "transparent_pixels": 0,
        "unknown_color_pixels": 0,
        "unknown_colors": [],
    }


def parse_bdd100k(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert BDD100K semantic train IDs to raw Cityscapes labelIds.")
    parser.add_argument("--source-root", default=DEFAULT_BDD100K_ROOT,
                        help="BDD100K extracted root containing 10k/ and labels/")
    parser.add_argument("--output-root", required=True, help="labels-only output root outside source root")
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=["train", "val"])
    parser.add_argument("--skip-unpaired", action="store_true")
    parser.add_argument("--skip-size-mismatch", action="store_true",
                        help="skip RGB/mask pairs with differing dimensions and record them in the manifest")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", help="JSONL provenance path; default OUTPUT_ROOT/manifest.jsonl")
    return parser.parse_args(argv)


def run_bdd100k(argv: list[str] | None = None) -> int:
    try:
        args = parse_bdd100k(argv)
        root = require_existing_dir(args.source_root, "BDD100K extracted root")
        images, masks = [], []
        for split in dict.fromkeys(args.splits):
            image_dir = require_existing_dir(root / "10k" / split, f"BDD100K RGB split {split}")
            mask_dir = require_existing_dir(root / "labels" / split, f"BDD100K semantic split {split}")
            # Original JPEGs match <stem>_train_id.png masks, not color_labels PNGs.
            for path in sorted(image_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}:
                    images.append((f"bdd100k/{split}/{path.stem}", path))
            for path in pngs(mask_dir):
                # Other BDD100K tasks can share this directory. Only semantic
                # train-ID masks can be mapped to raw Cityscapes labelIds.
                if not path.stem.endswith("_train_id"):
                    continue
                stem = path.stem.removesuffix("_train_id")
                masks.append((f"bdd100k/{split}/{stem}", path))

        if not images:
            raise ConverterError(f"no BDD100K JPEG images found under {root / '10k'}")
        if not masks:
            raise ConverterError(
                "no BDD100K semantic *_train_id.png masks found under "
                f"{root / 'labels'}; *_drivable_id.png files are drivable-area "
                "annotations and cannot produce 19-class semantic labels. "
                "Download/extract the BDD100K semantic segmentation masks."
            )
        pairs, skipped = discover_pairs(images, masks)
        enforce_pairing(skipped, args.skip_unpaired)
        if not pairs:
            raise ConverterError("no matching BDD100K RGB/mask pairs found")
        output_root = resolved(args.output_root)
        manifest = resolved(args.manifest) if args.manifest else output_root / "manifest.jsonl"
        convert_dataset(pairs, skipped, "bdd100k", root, {"splits": list(dict.fromkeys(args.splits))},
                        output_root, convert_bdd100k_label, BDD100K_MAPPING_VERSION,
                        args.dry_run, manifest, skip_dimension_mismatch=args.skip_size_mismatch)
        return 0
    except (ConverterError, OSError) as exc:
        print(f"error: {exc}")
        return 2

