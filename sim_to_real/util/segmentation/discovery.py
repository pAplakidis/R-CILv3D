"""Filesystem-only source discovery. No image bytes are read here."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

from ...config import (
    AUDI_A2D2_PATH,
    CITYSCAPES_PATH,
    COMMA10K_PATH,
    KITTI360_CAMERAS,
    KITTI360_PATH,
    WAYMO_PATH,
)
from .labels import A2D2_MAPPING_VERSION, COMMA_MAPPING_VERSION, load_a2d2_mapping


class DiscoveryError(RuntimeError):
    """Selected source layout does not meet loader contract."""


@dataclass(frozen=True)
class SegmentationSource:
    """Selected subset of one mounted segmentation dataset."""

    kind: str
    root: str | Path
    name: str | None = None
    family: str = "road"
    splits: tuple[str, ...] | None = None
    scenes: tuple[str, ...] | None = None
    cameras: tuple[str, ...] | None = None
    annotation_root: str | Path | None = None
    label_root: str | Path | None = None
    manifest: str | Path | None = None
    temporal_manifest: str | Path | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"comma", "a2d2", "cityscapes", "waymo", "kitti360"}:
            raise ValueError(f"unknown segmentation source kind: {self.kind}")
        if self.kind == "kitti360" and self.cameras is not None and any(camera not in {"00", "01"} for camera in self.cameras):
            raise ValueError("KITTI-360 cameras must be '00' or '01'")
        if self.family not in {"road", "second", "driver"}:
            raise ValueError(f"unknown comma family: {self.family}")

    @property
    def source_name(self) -> str:
        return self.name or self.kind

    def config(self) -> dict[str, Any]:
        value = asdict(self)
        return {key: (str(item) if isinstance(item, Path) else item) for key, item in value.items()}


def default_sources() -> tuple[SegmentationSource, ...]:
    """Mounted-root metadata; callers explicitly select sources to load."""
    return (
        SegmentationSource("comma", COMMA10K_PATH, name="comma10k"),
        SegmentationSource("a2d2", AUDI_A2D2_PATH, name="a2d2"),
        SegmentationSource("cityscapes", CITYSCAPES_PATH, name="cityscapes"),
        SegmentationSource("waymo", WAYMO_PATH, name="waymo"),
        SegmentationSource("kitti360", KITTI360_PATH, name="kitti360", cameras=KITTI360_CAMERAS),
    )


def coerce_source(value: SegmentationSource | Mapping[str, Any]) -> SegmentationSource:
    if isinstance(value, SegmentationSource):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("sources must contain SegmentationSource values or mappings")
    return SegmentationSource(**dict(value))


def source_fingerprint(sources: Iterable[SegmentationSource]) -> list[dict[str, Any]]:
    """Name/size/mtime inventory catches layout additions, removals, and renames."""
    result = []
    for source in sources:
        roots = [Path(source.root).expanduser().resolve()]
        if source.label_root is not None:
            roots.append(Path(source.label_root).expanduser().resolve())
        if source.annotation_root is not None:
            roots.append(Path(source.annotation_root).expanduser().resolve())
        for extra in (source.manifest, source.temporal_manifest):
            if extra is not None:
                roots.append(Path(extra).expanduser().resolve())
        files: list[str] = []
        for root in roots:
            if not root.exists():
                files.append(f"MISSING:{root}")
                continue
            if root.is_file():
                stat = root.stat()
                files.append(f"FILE:{root}:{stat.st_size}:{stat.st_mtime_ns}")
                continue
            for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
                stat = path.stat()
                files.append(f"{path.relative_to(root)}:{stat.st_size}:{stat.st_mtime_ns}")
        result.append({"source": source.config(), "files": files})
    return result


def _require_dir(path: Path, context: str) -> Path:
    if not path.is_dir():
        raise DiscoveryError(f"{context} is not a directory: {path}")
    return path


def _pngs(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*.png") if path.is_file())


def _index(entries: Iterable[tuple[str, Path]], kind: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for key, path in entries:
        if key in result:
            raise DiscoveryError(f"duplicate {kind} pairing key {key}: {result[key]} and {path}")
        result[key] = path
    return result


def _pairs(
    source: SegmentationSource, images: Iterable[tuple[str, Path]], masks: Iterable[tuple[str, Path]],
    label_kind: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    image_map, mask_map = _index(images, "RGB"), _index(masks, "mask")
    image_keys, mask_keys = set(image_map), set(mask_map)
    skipped = ([{"key": key, "reason": "missing-mask", "image": str(image_map[key])}
                for key in sorted(image_keys - mask_keys)] +
               [{"key": key, "reason": "missing-rgb", "mask": str(mask_map[key])}
                for key in sorted(mask_keys - image_keys)])
    records = [{
        "dataset": source.source_name, "kind": source.kind, "key": key,
        "image": str(image_map[key]), "mask": str(mask_map[key]), "label_kind": label_kind,
    } for key in sorted(image_keys & mask_keys)]
    return records, skipped


def _selected_mask(path: Path, root: Path, label_root: Path | None) -> Path:
    return path if label_root is None else label_root / path.relative_to(root)


def _kitti360_partition_frames(partition_file: Path) -> list[tuple[str, str]]:
    """Read drive/frame values from official lists without assuming column order."""
    try:
        lines = partition_file.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DiscoveryError(f"cannot read KITTI-360 partition list: {partition_file}: {exc}") from exc
    drives_and_frames: list[tuple[str, str]] = []
    drive_pattern = re.compile(r"2013_05_28_drive_\d+_sync")
    frame_pattern = re.compile(r"(?<!\d)(\d{10})(?!\d)")
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        drive_match, frame_match = drive_pattern.search(line), frame_pattern.search(line)
        if drive_match is None or frame_match is None:
            raise DiscoveryError(f"malformed KITTI-360 partition record {partition_file}:{line_number}: {line!r}")
        drives_and_frames.append((drive_match.group(0), frame_match.group(1)))
    return drives_and_frames


def _kitti360_annotation_root(source: SegmentationSource, root: Path, camera: str) -> Path:
    if source.annotation_root is not None:
        return _require_dir(Path(source.annotation_root).expanduser().resolve(), "KITTI-360 annotation_root")
    if camera == "00":
        return _require_dir(root / "data_2d_semantics" / "train", "KITTI-360 camera 00 semantic root")
    return _require_dir(root / "data_2d_semantics_image_01" / "data_2d_semantics" / "train", "KITTI-360 camera 01 semantic root")


def _a2d2_key(root: Path, path: Path, token: str) -> tuple[str, int] | None:
    relative = path.relative_to(root)
    parts = relative.parts
    if len(parts) != 4 or parts[1] != token:
        return None
    marker = "_camera_" if token == "camera" else "_label_"
    if marker not in path.stem:
        return None
    before, after = path.stem.split(marker, 1)
    suffix = after.split("_", 1)
    if len(suffix) != 2 or not suffix[1].isdigit():
        return None
    return f"a2d2/{parts[0]}/{parts[2]}/{before}_{suffix[1]}", int(suffix[1])


def _manifest_pairs(source: SegmentationSource, root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    path = Path(source.manifest).expanduser().resolve()  # type: ignore[arg-type]
    if not path.is_file():
        raise DiscoveryError(f"manifest is not a file: {path}")
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DiscoveryError(f"invalid JSONL manifest {path}:{line_number}: {exc}") from exc
        if not isinstance(item, dict):
            continue
        if item.get("status") == "skipped":
            key = item.get("key") or item.get("pair_key")
            reason = item.get("reason")
            if not isinstance(key, str) or not isinstance(reason, str):
                raise DiscoveryError(f"skipped manifest record missing key/reason: {path}:{line_number}")
            skipped.append({"key": key, "reason": reason, "image": str(item.get("rgb", "")),
                            "mask": str(item.get("source_mask", ""))})
            continue
        if item.get("status") not in {"converted", "reused", "validated"}:
            continue
        stated = item.get("dataset")
        if stated is not None and stated not in {source.kind, source.source_name, "comma10k"}:
            raise DiscoveryError(f"manifest source mismatch at {path}:{line_number}: {stated!r}")
        key = item.get("key") or item.get("pair_key")
        image = item.get("image") or item.get("rgb") or item.get("source_rgb")
        raw_mask = item.get("mask") or item.get("source_mask")
        destination = item.get("destination") or raw_mask
        if not all(isinstance(value, str) and value for value in (key, image, destination)):
            raise DiscoveryError(f"manifest record missing key/image/destination: {path}:{line_number}")
        image_path = Path(image)
        mask_path = Path(destination)
        if not image_path.is_absolute(): image_path = root / image_path
        if not mask_path.is_absolute(): mask_path = root / mask_path
        if not image_path.is_file() or not mask_path.is_file():
            raise DiscoveryError(f"manifest record paths missing for {key}: {image_path}, {mask_path}")
        records.append({"dataset": source.source_name, "kind": source.kind, "key": key,
                        "image": str(image_path), "mask": str(mask_path), "label_kind": "identity"})
    _index(((record["key"], Path(record["image"])) for record in records), "manifest RGB")
    _index(((record["key"], Path(record["mask"])) for record in records), "manifest mask")
    return records, skipped


def discover(source: SegmentationSource) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, int], dict[str, int]]:
    """Return primitive records, pairing exclusions, counts, A2D2 frame ordinals."""
    root = _require_dir(Path(source.root).expanduser().resolve(), f"{source.source_name} root")
    if source.manifest is not None:
        records, skipped = _manifest_pairs(source, root)
        return records, skipped, {"pairs": len(records), "skipped": len(skipped)}, {}
    label_root = None if source.label_root is None else _require_dir(
        Path(source.label_root).expanduser().resolve(), f"{source.source_name} label_root"
    )
    ordinals: dict[str, int] = {}
    if source.kind == "comma":
        directories = {"road": ("imgs", "masks"), "second": ("imgs2", "masks2"), "driver": ("imgsd", "masksd")}
        image_dir, mask_dir = (root / part for part in directories[source.family])
        _require_dir(image_dir, "comma RGB directory")
        _require_dir(mask_dir, "comma mask directory")
        images = [(f"comma10k/{source.family}/{path.stem}", path) for path in _pngs(image_dir)]
        masks = [(f"comma10k/{source.family}/{path.stem}", _selected_mask(path, root, label_root))
                 for path in _pngs(mask_dir) if _selected_mask(path, root, label_root).is_file()]
        records, skipped = _pairs(source, images, masks, "identity" if label_root is not None else "palette")
    elif source.kind == "a2d2":
        mapping = load_a2d2_mapping(root / "class_list.json")
        del mapping  # Validate policy metadata during discovery; pixels remain lazy.
        scenes = list(source.scenes) if source.scenes is not None else sorted(path.name for path in root.iterdir() if path.is_dir())
        images: list[tuple[str, Path]] = []
        masks: list[tuple[str, Path]] = []
        for scene in scenes:
            camera_dir = _require_dir(root / scene / "camera", f"A2D2 RGB directory for {scene}")
            mask_dir = _require_dir(root / scene / "label", f"A2D2 mask directory for {scene}")
            for path in _pngs(camera_dir):
                parsed = _a2d2_key(root, path, "camera")
                if parsed is None: raise DiscoveryError(f"malformed A2D2 RGB path: {path}")
                if source.cameras is None or path.parent.name in source.cameras:
                    images.append((parsed[0], path)); ordinals[parsed[0]] = parsed[1]
            for path in _pngs(mask_dir):
                parsed = _a2d2_key(root, path, "label")
                if parsed is None: raise DiscoveryError(f"malformed A2D2 mask path: {path}")
                selected = _selected_mask(path, root, label_root)
                if (source.cameras is None or path.parent.name in source.cameras) and selected.is_file():
                    masks.append((parsed[0], selected))
        records, skipped = _pairs(source, images, masks, "identity" if label_root is not None else "palette")
    elif source.kind == "kitti360":
        list_root = _require_dir(root / "data_2d_semantics" / "train", "KITTI-360 semantic partition directory")
        partitions = source.splits or ("train", "val")
        cameras = source.cameras or ("00",)
        selected_drives = None if source.scenes is None else set(source.scenes)
        images = []
        masks = []
        for partition in partitions:
            if partition not in {"train", "val"}:
                raise DiscoveryError(f"unknown KITTI-360 partition: {partition}")
            partition_file = list_root / f"2013_05_28_drive_{partition}_frames.txt"
            for drive, frame in _kitti360_partition_frames(partition_file):
                if selected_drives is not None and drive not in selected_drives:
                    continue
                for camera in cameras:
                    key = f"kitti360/{partition}/{drive}/image_{camera}/{frame}"
                    image = root / "data_2d_raw" / drive / f"image_{camera}" / "data_rect" / f"{frame}.png"
                    native_mask = _kitti360_annotation_root(source, root, camera) / drive / f"image_{camera}" / "semantic" / f"{frame}.png"
                    selected = _selected_mask(native_mask, root, label_root)
                    if image.is_file():
                        images.append((key, image))
                    if selected.is_file():
                        masks.append((key, selected))
        records, skipped = _pairs(source, images, masks, "identity" if label_root is not None else "kitti360")
    else:
        if source.kind == "cityscapes":
            image_base, mask_base, defaults = (root / "leftImg8bit_trainvaltest" / "leftImg8bit",
                                                root / "gtFine_trainvaltest" / "gtFine", ("train", "val"))
            image_suffix, mask_suffix = "_leftImg8bit.png", "_gtFine_labelIds.png"
        else:
            image_base, mask_base, defaults = root / "leftImg8bit", root / "gtFine", ("train",)
            image_suffix, mask_suffix = "_leftImg8bit.png", "_gtFine_labelIds.png"
        splits = source.splits or defaults
        images = []
        masks = []
        for split in splits:
            image_dir = _require_dir(image_base / split, f"{source.kind} RGB split {split}")
            mask_dir = _require_dir(mask_base / split, f"{source.kind} mask split {split}")
            for path in _pngs(image_dir):
                if not path.name.endswith(image_suffix): continue
                frame = path.name.removesuffix(image_suffix)
                key = f"{source.kind}/{split}/{path.parent.name}/{frame}"
                images.append((key, path))
            for path in _pngs(mask_dir):
                if not path.name.endswith(mask_suffix): continue
                frame = path.name.removesuffix(mask_suffix)
                key = f"{source.kind}/{split}/{path.parent.name}/{frame}"
                selected = _selected_mask(path, root, label_root)
                if selected.is_file(): masks.append((key, selected))
        records, skipped = _pairs(source, images, masks, "identity")
    return records, skipped, {"pairs": len(records), "skipped": len(skipped)}, ordinals
