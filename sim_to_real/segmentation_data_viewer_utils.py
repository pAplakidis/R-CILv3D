"""On-demand, persistent statistics for the Streamlit segmentation viewer.

Does not modify IntegratedSegmentationDataset. Uses its indexed single-frame records
(_items) and the SAME mask decoders as the dataset, without decoding RGB pixels or
resizing segmentation masks. Statistics therefore describe ORIGINAL image/mask
resolution, not the model's training-size transforms.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations_with_replacement
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from sim_to_real.util.segmentation.labels import (
    A2D2_MAPPING_VERSION,
    COMMA_MAPPING,
    COMMA_MAPPING_VERSION,
    KITTI360_MAPPING_VERSION,
    convert_kitti360_mask,
    convert_palette,
    read_identity_mask,
)

ANALYSIS_VERSION = 4

# Mirrors the *raw ID* palette used by IntegratedSegmentationDataset.
RAW_ID_LABELS: tuple[tuple[int, str, tuple[int, int, int]], ...] = (
    (0, "unlabeled", (0, 0, 0)),
    (1, "ego vehicle", (0, 0, 0)),
    (2, "rectification border", (0, 0, 0)),
    (3, "out of roi", (0, 0, 0)),
    (4, "static", (0, 0, 0)),
    (5, "dynamic", (111, 74, 0)),
    (6, "ground", (81, 0, 81)),
    (7, "road", (128, 64, 128)),
    (8, "sidewalk", (244, 35, 232)),
    (9, "parking", (250, 170, 160)),
    (10, "rail track", (230, 150, 140)),
    (11, "building", (70, 70, 70)),
    (12, "wall", (102, 102, 156)),
    (13, "fence", (190, 153, 153)),
    (14, "guard rail", (180, 165, 180)),
    (15, "bridge", (150, 100, 100)),
    (16, "tunnel", (150, 120, 90)),
    (17, "pole", (153, 153, 153)),
    (18, "polegroup", (153, 153, 153)),
    (19, "traffic light", (250, 170, 30)),
    (20, "traffic sign", (220, 220, 0)),
    (21, "vegetation", (107, 142, 35)),
    (22, "terrain", (152, 251, 152)),
    (23, "sky", (70, 130, 180)),
    (24, "person", (220, 20, 60)),
    (25, "rider", (255, 0, 0)),
    (26, "car", (0, 0, 142)),
    (27, "truck", (0, 0, 70)),
    (28, "bus", (0, 60, 100)),
    (29, "caravan", (0, 0, 90)),
    (30, "trailer", (0, 0, 110)),
    (31, "train", (0, 80, 100)),
    (32, "motorcycle", (0, 0, 230)),
    (33, "bicycle", (119, 11, 32)),
    (34, "roadline", (255, 0, 0)),
    (255, "ignore", (128, 128, 128)),
)
RAW_ID_NAMES = {i: name for i, name, _ in RAW_ID_LABELS}
RAW_ID_COLORS = {i: color for i, _, color in RAW_ID_LABELS}


def colorize_raw_ids(labels: np.ndarray) -> np.ndarray:
    """Color an HxW mask containing the project's unified raw IDs."""
    if labels.ndim != 2:
        raise ValueError(f"Expected HxW raw IDs, got {labels.shape}")
    present = set(int(i) for i in np.unique(labels))
    unknown = present - RAW_ID_COLORS.keys()
    if unknown:
        raise ValueError(f"Unknown raw IDs: {sorted(unknown)}")
    rgb = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for i in present:
        rgb[labels == i] = RAW_ID_COLORS[i]
    return rgb


def source_cache_key(source: Any) -> str:
    return json.dumps(source.config(), sort_keys=True, default=str)


def _index_stamp(dataset: Any) -> dict[str, Any]:
    """Invalidate viewer statistics whenever the index is replaced/refreshed."""
    index_file = Path(dataset.cache_path)
    try:
        stat = index_file.stat()
        return {"index_file": str(index_file), "mtime_ns": stat.st_mtime_ns, "bytes": stat.st_size}
    except OSError:
        return {"index_file": str(index_file), "mtime_ns": None, "bytes": None}


def analysis_cache_path(dataset: Any, limit: int) -> Path:
    if limit < 0:
        raise ValueError("sample limit must be nonnegative (0 means all)")
    key = {
        "schema": ANALYSIS_VERSION,
        "sources": [source.config() for source in dataset.sources],
        "index": _index_stamp(dataset),
        "limit": limit,
        "decoders": [A2D2_MAPPING_VERSION, COMMA_MAPPING_VERSION, KITTI360_MAPPING_VERSION],
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:24]
    return Path(dataset.cache_path).parent / f"viewer-analysis-{digest}.json"


def load_analysis(dataset: Any, limit: int) -> dict[str, Any] | None:
    cache = analysis_cache_path(dataset, limit)
    if not cache.is_file():
        return None
    try:
        with cache.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if data.get("schema") != ANALYSIS_VERSION or data.get("indexed_pairs") != len(dataset):
            return None
        return data
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def write_analysis(dataset: Any, limit: int, data: dict[str, Any]) -> Path:
    target = analysis_cache_path(dataset, limit)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, separators=(",", ":"))
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def evenly_spaced_indices(n: int, limit: int) -> list[int] | range:
    """Deterministic spread over the index to reduce early-record sampling bias."""
    if limit <= 0 or limit >= n:
        return range(n)
    if limit == 1:
        return [n // 2]
    return [(i * (n - 1)) // (limit - 1) for i in range(limit)]


def _decode_original_raw_mask(dataset: Any, record: dict[str, Any], mask: Image.Image) -> np.ndarray:
    context = f"source={record['dataset']} key={record['key']} mask={record['mask']}"
    if record["label_kind"] == "identity":
        converted = read_identity_mask(mask, context)
    elif record["label_kind"] == "kitti360":
        converted = convert_kitti360_mask(mask, context)
    else:
        if record["kind"] == "comma":
            mapping = COMMA_MAPPING
        else:
            mapping = dataset._a2d2_mappings[record["dataset"]]
        converted = convert_palette(mask, mapping, context)
    result = np.asarray(converted)
    if result.ndim != 2:
        raise ValueError(f"Expected a 2D raw-ID mask, got {result.shape}")
    return result


def _scan_record(dataset: Any, record: dict[str, Any], index: int) -> dict[str, Any]:
    image_path, mask_path = Path(record["image"]), Path(record["mask"])
    with Image.open(image_path) as image:
        width, height = image.size
        image_format = (image.format or image_path.suffix.lstrip(".")).upper()
    with Image.open(mask_path) as mask:
        if mask.size != (width, height):
            raise ValueError(f"RGB/mask size mismatch: {(width, height)} vs {mask.size}")
        ids = _decode_original_raw_mask(dataset, record, mask)
    if ids.shape != (height, width):
        raise ValueError(f"Decoded mask shape mismatch: {ids.shape} vs {(height, width)}")
    # Unified raw IDs are small nonnegative integers (0-34 and 255): bincount
    # is far faster than sorting every pixel of large native-resolution masks.
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"Raw labels must be integers, got {ids.dtype}")
    if ids.size == 0:
        raise ValueError("Empty segmentation mask")
    minimum, maximum = int(ids.min()), int(ids.max())
    if minimum < 0 or maximum > 255:
        raise ValueError(f"Raw label outside supported range [0, 255]: {minimum}..{maximum}")
    histogram = np.bincount(ids.reshape(-1).astype(np.int32, copy=False), minlength=256)
    present_ids = np.flatnonzero(histogram)
    unknown = set(map(int, present_ids)) - RAW_ID_NAMES.keys()
    if unknown:
        raise ValueError(f"Unknown raw labels: {sorted(unknown)}")
    id_counts = {str(int(i)): int(histogram[i]) for i in present_ids}
    valid = width * height - id_counts.get("255", 0)
    return {
        "index": index,
        "key": record["key"],
        "width": width,
        "height": height,
        "image_format": image_format,
        "rgb_bytes": image_path.stat().st_size,
        "mask_bytes": mask_path.stat().st_size,
        "class_count": sum(int(k) not in (0, 255) for k in id_counts),
        "valid_pixels": valid,
        "pixels": width * height,
        "class_pixels": id_counts,
    }


def analyze_dataset(
    dataset: Any,
    *,
    limit: int = 0,
    progress: Callable[[int, int], None] | None = None,
    save: bool = True,
) -> dict[str, Any]:
    """Scan native mask pixels; RGB images only read headers / filesystem sizes.

    Errors are counted, not mistaken for absent labels. Results carry both
    attempted and successfully analyzed image counts and per-record failures.
    """
    if dataset.mode != "single":
        raise ValueError("Viewer analysis requires mode='single' so units are images, not temporal clips")
    indices = evenly_spaced_indices(len(dataset), limit)
    total = len(indices)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    present_counts: Counter[int] = Counter()
    pixel_counts: Counter[int] = Counter()
    cooccurrence: Counter[str] = Counter()
    area_fraction_sums: Counter[int] = Counter()
    total_pixels = valid_pixels = 0
    for done, index in enumerate(indices, start=1):
        record = dataset._items[index]
        try:
            row = _scan_record(dataset, record, index)
        except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
            errors.append({"index": int(index), "key": record.get("key", "?"), "error": str(exc)})
        else:
            rows.append(row)
            total_pixels += row["pixels"]
            valid_pixels += row["valid_pixels"]
            labels_present = sorted(map(int, row["class_pixels"].keys()))
            present_counts.update(labels_present)
            pixel_counts.update({int(k): v for k, v in row["class_pixels"].items()})
            # Equal weight for each image, unlike the global pixel aggregation
            # which gives more weight to high-resolution source datasets.
            for k, count in row["class_pixels"].items():
                area_fraction_sums[int(k)] += count / row["pixels"]
            cooccurrence.update(f"{a}|{b}" for a, b in combinations_with_replacement(labels_present, 2))
        if progress is not None and (done == 1 or done == total or done % max(1, total // 100) == 0):
            progress(done, total)
    data = {
        "schema": ANALYSIS_VERSION,
        "source": dataset.sources[0].source_name,
        "indexed_pairs": len(dataset),
        "sample_limit": limit,
        "attempted": total,
        "analyzed_images": len(rows),
        "failed_images": len(errors),
        "total_pixels": total_pixels,
        "valid_pixels": valid_pixels,
        "label_images": {str(k): int(v) for k, v in present_counts.items()},
        "label_pixels": {str(k): int(v) for k, v in pixel_counts.items()},
        "area_fraction_sums": {str(k): float(v) for k, v in area_fraction_sums.items()},
        "cooccurrence": dict(cooccurrence),
        "images": rows,
        "errors": errors,
        "method": "original-resolution RGB header + native raw-ID mask conversion; no training resize",
    }
    if save:
        write_analysis(dataset, limit, data)
    return data


def label_summary(analyses: list[dict[str, Any]], *, include_zero: bool = True) -> list[dict[str, Any]]:
    total_images = sum(a["analyzed_images"] for a in analyses)
    total_pixels = sum(a["total_pixels"] for a in analyses)
    valid_pixels = sum(a["valid_pixels"] for a in analyses)
    present: Counter[int] = Counter()
    pixels: Counter[int] = Counter()
    mean_area_numerators: Counter[int] = Counter()
    for analysis in analyses:
        present.update({int(i): count for i, count in analysis["label_images"].items()})
        pixels.update({int(i): count for i, count in analysis["label_pixels"].items()})
        mean_area_numerators.update({int(i): share for i, share in analysis["area_fraction_sums"].items()})
    result = []
    for label_id, name, _ in RAW_ID_LABELS:
        if not include_zero and not present[label_id]:
            continue
        result.append({
            "ID": label_id, "Label": name,
            "Images containing label": present[label_id],
            "Image prevalence (%)": round(100 * present[label_id] / total_images, 3) if total_images else 0.0,
            "Pixels": pixels[label_id],
            "All-pixel share (%)": round(100 * pixels[label_id] / total_pixels, 3) if total_pixels else 0.0,
            "Valid-pixel share (%)": round(100 * pixels[label_id] / valid_pixels, 3) if valid_pixels and label_id != 255 else 0.0,
            "Mean image area (%)": round(100 * mean_area_numerators[label_id] / total_images, 3) if total_images else 0.0,
        })
    return result


def image_summary(analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for a in analyses:
        images = a["images"]
        n = len(images)
        widths = np.array([i["width"] for i in images], dtype=float)
        heights = np.array([i["height"] for i in images], dtype=float)
        mb = np.array([i["rgb_bytes"] / (1024 ** 2) for i in images], dtype=float)
        valid = np.array([i["valid_pixels"] / i["pixels"] for i in images], dtype=float)
        unique_classes = np.array([i["class_count"] for i in images], dtype=float)
        resolution_counter = Counter(f"{i['width']}×{i['height']}" for i in images)
        result.append({
            "Dataset": a["source"], "Indexed pairs": a["indexed_pairs"],
            "Attempted": a["attempted"], "Analyzed": n,
            "Scan coverage (%)": round(100 * n / a["indexed_pairs"], 2) if a["indexed_pairs"] else 0.0,
            "Failed": a["failed_images"],
            "Most common resolution": resolution_counter.most_common(1)[0][0] if n else "—",
            "Median width": round(float(np.median(widths)), 1) if n else 0,
            "Median height": round(float(np.median(heights)), 1) if n else 0,
            "Median RGB file (MiB)": round(float(np.median(mb)), 3) if n else 0,
            "Mean classes / image": round(float(np.mean(unique_classes)), 2) if n else 0,
            "Mean valid pixels (%)": round(100 * float(np.mean(valid)), 2) if n else 0,
        })
    return result


def image_distribution(analyses: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    categories: Counter[str] = Counter()
    for analysis in analyses:
        for image in analysis["images"]:
            w, h = image["width"], image["height"]
            if metric == "Resolution (W×H)":
                name = f"{w}×{h}"
            elif metric == "Aspect ratio":
                ratio = w / h
                name = ("<1.0" if ratio < 1 else "1.0–1.3" if ratio < 1.3 else
                        "1.3–1.6" if ratio < 1.6 else "1.6–1.9" if ratio < 1.9 else
                        "1.9–2.2" if ratio < 2.2 else "≥2.2")
            elif metric == "RGB file size":
                mib = image["rgb_bytes"] / (1024 ** 2)
                name = ("<0.25 MiB" if mib < .25 else "0.25–0.5 MiB" if mib < .5 else
                        "0.5–1 MiB" if mib < 1 else "1–2 MiB" if mib < 2 else
                        "2–4 MiB" if mib < 4 else "≥4 MiB")
            elif metric == "Pixel resolution":
                megapixels = w * h / 1e6
                name = ("<0.5 MP" if megapixels < .5 else "0.5–1 MP" if megapixels < 1 else
                        "1–2 MP" if megapixels < 2 else "2–4 MP" if megapixels < 4 else
                        "4–8 MP" if megapixels < 8 else "≥8 MP")
            elif metric == "Image format":
                name = image["image_format"]
            elif metric == "Number of semantic labels":
                name = str(image["class_count"])
            elif metric == "Valid-pixel percentage":
                pct = 100 * image["valid_pixels"] / image["pixels"]
                name = ("<50%" if pct < 50 else "50–75%" if pct < 75 else
                        "75–90%" if pct < 90 else "90–99%" if pct < 99 else "99–100%")
            else:
                raise ValueError(f"Unknown distribution metric: {metric}")
            categories[name] += 1
    numeric_bins = {
        "Aspect ratio": ["<1.0", "1.0–1.3", "1.3–1.6", "1.6–1.9", "1.9–2.2", "≥2.2"],
        "RGB file size": ["<0.25 MiB", "0.25–0.5 MiB", "0.5–1 MiB", "1–2 MiB", "2–4 MiB", "≥4 MiB"],
        "Pixel resolution": ["<0.5 MP", "0.5–1 MP", "1–2 MP", "2–4 MP", "4–8 MP", "≥8 MP"],
        "Valid-pixel percentage": ["<50%", "50–75%", "75–90%", "90–99%", "99–100%"],
    }
    if metric in numeric_bins:
        ordered = numeric_bins[metric]
    elif metric == "Number of semantic labels":
        ordered = sorted(categories, key=int)
    else:
        ordered = [name for name, _ in categories.most_common()]
    return [{"Category": name, "Images": categories[name]} for name in ordered]


def cooccurrence_summary(analyses: list[dict[str, Any]], labels: list[int]) -> list[dict[str, Any]]:
    cooccurrence: Counter[str] = Counter()
    n = sum(a["analyzed_images"] for a in analyses)
    for a in analyses:
        cooccurrence.update(a["cooccurrence"])
    result = []
    for i in labels:
        for j in labels:
            key = f"{min(i,j)}|{max(i,j)}"
            count = cooccurrence[key]
            result.append({
                "Label X": f"{i}: {RAW_ID_NAMES[i]}",
                "Label Y": f"{j}: {RAW_ID_NAMES[j]}",
                "Images": count,
                "Image prevalence (%)": round(100 * count / n, 2) if n else 0.0,
            })
    return result


# RGB analysis is deliberately independent of the (native-mask) semantic analysis.
# Full RGB decoding is only performed when an individual histogram chunk is requested.
RGB_HISTOGRAM_VERSION = 1
RGB_HISTOGRAM_CHANNELS = ("Red", "Green", "Blue", "Luma (BT.709)")


def rgb_chunk_count(dataset: Any, *, chunk_size: int, limit: int = 0) -> int:
    """Number of nonoverlapping chunks of the deterministically sampled RGB index."""
    if chunk_size <= 0 or limit < 0:
        raise ValueError("chunk_size must be positive and limit must be nonnegative")
    n = min(len(dataset), limit) if limit else len(dataset)
    return (n + chunk_size - 1) // chunk_size


def rgb_chunk_cache_path(
    dataset: Any, chunk_index: int, *, chunk_size: int, pixel_stride: int, limit: int = 0,
) -> Path:
    if chunk_size <= 0 or pixel_stride <= 0 or limit < 0:
        raise ValueError("chunk size/stride must be positive; limit >= 0")
    if chunk_index < 0 or chunk_index >= rgb_chunk_count(dataset, chunk_size=chunk_size, limit=limit):
        raise IndexError(f"RGB chunk index out of bounds: {chunk_index}")
    config = {
        "version": RGB_HISTOGRAM_VERSION,
        "sources": [source.config() for source in dataset.sources],
        "index": _index_stamp(dataset),
        "length": len(dataset), "chunk_size": chunk_size, "pixel_stride": pixel_stride,
        "limit": limit,
    }
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:24]
    return Path(dataset.cache_path).parent / f"viewer-rgb-{digest}-chunk-{chunk_index:06d}.json"


def load_rgb_chunk(
    dataset: Any, chunk_index: int, *, chunk_size: int, pixel_stride: int, limit: int = 0,
) -> dict[str, Any] | None:
    """Load a previously analyzed chunk, without opening any RGB image."""
    path = rgb_chunk_cache_path(dataset, chunk_index, chunk_size=chunk_size,
                                pixel_stride=pixel_stride, limit=limit)
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if (data.get("schema") != RGB_HISTOGRAM_VERSION
                or data.get("chunk") != chunk_index
                or data.get("indexed_pairs") != len(dataset)
                or data.get("pixel_stride") != pixel_stride
                or data.get("chunk_size") != chunk_size
                or data.get("sample_limit") != limit
                or set(data.get("histograms", {})) != set(RGB_HISTOGRAM_CHANNELS)
                or any(len(values) != 256 for values in data.get("histograms", {}).values())
                or set(data.get("image_density_sums", {})) != set(RGB_HISTOGRAM_CHANNELS)
                or any(len(values) != 256 for values in data.get("image_density_sums", {}).values())):
            return None
        return data
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _rgb_histogram(image_path: Path, pixel_stride: int) -> tuple[np.ndarray, int]:
    """Count RGB and BT.709 luma byte values using a regular native-pixel grid.

    No interpolation or resizing is performed. pixel_stride=1 measures every pixel.
    Other strides subsample the image from its top-left pixel at fixed intervals.
    """
    with Image.open(image_path) as file:
        rgb = np.asarray(file.convert("RGB"))
    sampled = rgb[::pixel_stride, ::pixel_stride]
    pixels = sampled.shape[0] * sampled.shape[1]
    if not pixels:
        raise ValueError("Empty RGB image")
    r, g, b = (sampled[:, :, channel].reshape(-1) for channel in range(3))
    # ITU-R BT.709 coefficients, computed in integers to avoid float round-off.
    # This is luma of gamma-encoded RGB, NOT linear-light photometric luminance.
    luma = ((2126 * r.astype(np.uint32) + 7152 * g.astype(np.uint32)
             + 722 * b.astype(np.uint32) + 5000) // 10000).astype(np.uint8)
    result = np.stack([np.bincount(values, minlength=256) for values in (r, g, b, luma)])
    return result, int(pixels)


def analyze_rgb_chunk(
    dataset: Any, chunk_index: int, *, chunk_size: int = 250, pixel_stride: int = 4,
    limit: int = 0, progress: Callable[[int, int], None] | None = None,
    save: bool = True,
) -> dict[str, Any]:
    """Analyze one RGB chunk with bounded RAM and persist 4 x 256-bin statistics.

    This independent scan never reads/decodes segmentation masks and does not
    require an existing mask-analysis cache. Read errors are reported explicitly.
    """
    if dataset.mode != "single":
        raise ValueError("RGB histogram analysis requires single-frame mode")
    count = rgb_chunk_count(dataset, chunk_size=chunk_size, limit=limit)
    if chunk_index < 0 or chunk_index >= count:
        raise IndexError(f"RGB chunk {chunk_index} outside [0, {count})")
    indices = evenly_spaced_indices(len(dataset), limit)
    start = chunk_index * chunk_size
    selected_indices = indices[start:start + chunk_size]
    histograms = np.zeros((4, 256), dtype=np.int64)
    image_densities = np.zeros((4, 256), dtype=np.float64)
    attempted = len(selected_indices)
    good = 0
    sampled_pixels = 0
    errors: list[dict[str, Any]] = []
    for done, index in enumerate(selected_indices, 1):
        record = dataset._items[index]
        try:
            bins, pixels = _rgb_histogram(Path(record["image"]), pixel_stride)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            if len(errors) < 100:
                errors.append({"index": int(index), "key": record.get("key", "?"), "error": str(exc)})
        else:
            histograms += bins
            image_densities += bins / pixels  # Every image has equal total weight.
            sampled_pixels += pixels
            good += 1
        if progress and (done == 1 or done == attempted or done % max(1, attempted // 50) == 0):
            progress(done, attempted)
    data = {
        "schema": RGB_HISTOGRAM_VERSION,
        "source": dataset.sources[0].source_name,
        "indexed_pairs": len(dataset), "sample_limit": limit,
        "chunk": chunk_index, "chunk_size": chunk_size, "pixel_stride": pixel_stride,
        "range_start": start, "range_end": start + attempted,  # exclusive, sampled-index positions
        "attempted": attempted, "images": good, "failed": attempted - good,
        "sampled_pixels": sampled_pixels,
        "histograms": {channel: histograms[k].tolist() for k, channel in enumerate(RGB_HISTOGRAM_CHANNELS)},
        "image_density_sums": {
            channel: image_densities[k].tolist() for k, channel in enumerate(RGB_HISTOGRAM_CHANNELS)
        },
        "errors": errors,
        "method": "Native-resolution RGB, regular grid subsampling; no mask decoding or training resize",
    }
    if save:
        path = rgb_chunk_cache_path(dataset, chunk_index, chunk_size=chunk_size,
                                    pixel_stride=pixel_stride, limit=limit)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            with temp.open("w", encoding="utf-8") as file:
                json.dump(data, file, separators=(",", ":"), ensure_ascii=False)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return data


def rgb_histogram_summary(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine cached chunks without rereading images; expose paper-oriented metrics."""
    if not chunks:
        return {"Chunks": 0, "Attempted images": 0, "Analyzed images": 0,
                "Failed images": 0, "Sampled pixels": 0, "Mean luma": 0.0,
                "Dark pixels (%)": 0.0, "Bright pixels (%)": 0.0}
    attempted = sum(c["attempted"] for c in chunks)
    analyzed = sum(c["images"] for c in chunks)
    pixels = sum(c["sampled_pixels"] for c in chunks)
    lum = np.sum([np.asarray(c["histograms"]["Luma (BT.709)"], dtype=np.float64)
                  for c in chunks], axis=0)
    intensity = np.arange(256)
    return {
        "Chunks": len(chunks), "Attempted images": attempted,
        "Analyzed images": analyzed, "Failed images": attempted - analyzed,
        "Sampled pixels": pixels,
        "Mean luma": round(float(np.dot(lum, intensity) / pixels), 2) if pixels else 0.0,
        "Dark pixels (%)": round(float(100 * lum[:64].sum() / pixels), 2) if pixels else 0.0,
        "Bright pixels (%)": round(float(100 * lum[192:].sum() / pixels), 2) if pixels else 0.0,
    }


def rgb_histogram_chart_rows(
    grouped_chunks: dict[str, list[dict[str, Any]]], *, channels: tuple[str, ...],
    bin_width: int = 1, weighting: str = "Pixel-weighted",
) -> list[dict[str, Any]]:
    """Percentage of RGB intensity per bin, normalized *per series and channel*.

    Comparing datasets or chunks is therefore meaningful even with unequal sample
    counts and different image resolutions. Equal-image weights reduce resolution bias.
    """
    if bin_width not in (1, 2, 4, 8, 16, 32) or weighting not in ("Pixel-weighted", "Equal-image-weighted"):
        raise ValueError("Unsupported histogram bin width or weighting")
    if not set(channels).issubset(RGB_HISTOGRAM_CHANNELS):
        raise ValueError("Unknown RGB histogram channel")
    rows = []
    for series, chunks in grouped_chunks.items():
        if not chunks:
            continue
        for channel in channels:
            if weighting == "Pixel-weighted":
                counts = np.sum([np.asarray(c["histograms"][channel], dtype=np.float64)
                                 for c in chunks], axis=0)
                denominator = counts.sum()
            else:
                counts = np.sum([np.asarray(c["image_density_sums"][channel], dtype=np.float64)
                                 for c in chunks], axis=0)
                denominator = sum(c["images"] for c in chunks)
            if not denominator:
                continue
            # Always report raw counts independently of the selected weighting.
            raw = np.sum([np.asarray(c["histograms"][channel], dtype=np.int64)
                          for c in chunks], axis=0)
            for start in range(0, 256, bin_width):
                end = start + bin_width
                rows.append({
                    "Series": f"{series} · {channel}" if len(grouped_chunks) > 1 else channel,
                    "Group": series, "Channel": channel,
                    "Intensity": start, "Bin": str(start) if bin_width == 1 else f"{start}–{end - 1}",
                    "Sampled pixels": int(raw[start:end].sum()),
                    "Share (%)": round(100 * float(counts[start:end].sum()) / denominator, 8),
                })
    return rows

