"""Strict temporal clip construction from discovered pair records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .discovery import DiscoveryError, SegmentationSource


def _timestamp_sidecar(path: Path) -> int:
    sidecar = path.with_suffix(".json")
    try:
        value = json.loads(sidecar.read_text(encoding="utf-8")).get("cam_tstamp")
    except (OSError, json.JSONDecodeError, AttributeError) as exc:
        raise DiscoveryError(f"cannot read A2D2 timestamp sidecar: {sidecar}: {exc}") from exc
    if not isinstance(value, int) or value <= 0:
        raise DiscoveryError(f"A2D2 cam_tstamp must be positive integer: {sidecar}")
    return value


def temporal_fields(source: SegmentationSource, records: list[dict[str, Any]], ordinals: dict[str, int]) -> dict[str, tuple[str, int, int]]:
    """Return key -> sequence ID, ordinal, timestamp; unsupported sources return empty."""
    if source.temporal_manifest is not None:
        path = Path(source.temporal_manifest).expanduser().resolve()
        if not path.is_file(): raise DiscoveryError(f"temporal_manifest is not a file: {path}")
        valid = {record["key"] for record in records}
        result: dict[str, tuple[str, int, int]] = {}
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip(): continue
            try: item = json.loads(line)
            except json.JSONDecodeError as exc: raise DiscoveryError(f"invalid temporal JSONL {path}:{line_number}: {exc}") from exc
            if not isinstance(item, dict) or item.get("pair_key") not in valid:
                raise DiscoveryError(f"temporal record does not match selected pair: {path}:{line_number}")
            stated_source = item.get("source", item.get("dataset"))
            if stated_source is not None and stated_source not in {source.source_name, source.kind, "comma10k"}:
                raise DiscoveryError(f"temporal record source mismatch: {path}:{line_number}")
            key = item["pair_key"]
            sequence, camera, frame, timestamp = (item.get("sequence_id"), item.get("camera_id"),
                                                   item.get("frame_index"), item.get("timestamp_us"))
            if not isinstance(sequence, str) or not isinstance(camera, str) or not isinstance(frame, int) or not isinstance(timestamp, int) or timestamp <= 0:
                raise DiscoveryError(f"invalid temporal fields: {path}:{line_number}")
            if key in result: raise DiscoveryError(f"duplicate temporal pair key: {key}")
            result[key] = (f"{sequence}/{camera}", frame, timestamp)
        return result
    if source.kind != "a2d2": return {}
    result = {}
    for record in records:
        key = record["key"]
        if key not in ordinals: continue
        parts = key.split("/")
        result[key] = (f"{parts[1]}/{parts[2]}", ordinals[key], _timestamp_sidecar(Path(record["image"])))
    return result


def build_clips(records: list[dict[str, Any]], fields: dict[str, tuple[str, int, int]], clip_length: int,
                frame_stride: int, clip_stride: int, max_timestamp_gap_us: int) -> tuple[list[list[dict[str, Any]]], int]:
    by_group: dict[tuple[str, str], dict[int, tuple[dict[str, Any], int]]] = {}
    rejected = 0
    for record in records:
        value = fields.get(record["key"])
        if value is None: continue
        group, ordinal, timestamp = value
        bucket = by_group.setdefault((record["dataset"], group), {})
        if ordinal in bucket:
            rejected += 1
        else:
            bucket[ordinal] = (record, timestamp)
    clips: list[list[dict[str, Any]]] = []
    for bucket in by_group.values():
        for start in sorted(bucket)[::clip_stride]:
            needed = [start + offset * frame_stride for offset in range(clip_length)]
            if any(frame not in bucket for frame in needed):
                rejected += 1
                continue
            clip = [bucket[frame] for frame in needed]
            if any(clip[index + 1][1] <= clip[index][1] or clip[index + 1][1] - clip[index][1] > max_timestamp_gap_us * frame_stride
                   for index in range(len(clip) - 1)):
                rejected += 1
                continue
            clips.append([item[0] for item in clip])
    return clips, rejected
