"""Lazy, standalone multi-source semantic segmentation dataset."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .util.segmentation import index_cache
from .util.segmentation.discovery import (
    DiscoveryError,
    SegmentationSource,
    coerce_source,
    discover,
    source_fingerprint,
)
from .util.segmentation.labels import (
    A2D2_MAPPING_VERSION,
    COMMA_MAPPING,
    COMMA_MAPPING_VERSION,
    KITTI360_MAPPING_VERSION,
    LabelError,
    convert_kitti360_mask,
    convert_palette,
    load_a2d2_mapping,
    read_identity_mask,
)
from .util.segmentation.temporal import build_clips, temporal_fields
from .util.segmentation.transforms import transform_pair


class DatasetError(RuntimeError):
    """Pairing, cache, or lazy sample validation failure."""


class IntegratedSegmentationDataset(Dataset[dict[str, Any]]):
    """Path-indexed raw-ID segmentation data.

    Construction reads filenames, filesystem metadata, JSON, and cache JSON only.
    RGB and label image decoding happens exclusively in ``__getitem__``.
    """

    def __init__(
        self,
        sources: Sequence[SegmentationSource | Mapping[str, Any]],
        *,
        mode: str = "single",
        clip_length: int = 3,
        frame_stride: int = 1,
        clip_stride: int = 1,
        image_size: tuple[int, int] = (256, 512),
        skip_unpaired: bool = False,
        cache_dir: str | Path | None = None,
        cache_mode: str = "auto",
        horizontal_flip: bool = False,
        normalization: str = "minus_one_to_one",
        max_timestamp_gap_us: int = 100_000,
    ) -> None:
        if not sources: raise ValueError("sources must explicitly select at least one source")
        if mode not in {"single", "temporal"}: raise ValueError("mode must be 'single' or 'temporal'")
        if cache_mode not in {"auto", "refresh", "trust"}: raise ValueError("cache_mode must be auto, refresh, or trust")
        if normalization != "minus_one_to_one": raise ValueError("only normalization='minus_one_to_one' is supported")
        if len(image_size) != 2 or min(image_size) <= 0: raise ValueError("image_size is positive (H, W)")
        if min(clip_length, frame_stride, clip_stride, max_timestamp_gap_us) <= 0:
            raise ValueError("clip and timestamp settings must be positive")
        self.sources = tuple(coerce_source(value) for value in sources)
        names = [source.source_name for source in self.sources]
        if len(names) != len(set(names)): raise ValueError("source names must be unique")
        self.mode, self.clip_length = mode, clip_length
        self.frame_stride, self.clip_stride = frame_stride, clip_stride
        self.image_size, self.horizontal_flip = tuple(image_size), horizontal_flip
        self.max_timestamp_gap_us = max_timestamp_gap_us
        self._skip_unpaired = skip_unpaired
        self._a2d2_mappings = {
            source.source_name: load_a2d2_mapping(Path(source.root).expanduser().resolve() / "class_list.json")
            for source in self.sources
            if source.kind == "a2d2" and source.label_root is None and source.manifest is None
        }
        config = {
            "sources": [source.config() for source in self.sources], "mode": mode,
            "clip_length": clip_length, "frame_stride": frame_stride, "clip_stride": clip_stride,
            "max_timestamp_gap_us": max_timestamp_gap_us,
            "policy_versions": [COMMA_MAPPING_VERSION, A2D2_MAPPING_VERSION, KITTI360_MAPPING_VERSION],
            "schema": 3,
        }
        cache_root = Path(cache_dir) if cache_dir is not None else Path(__file__).resolve().parent / ".cache"
        self.cache_path = cache_root.expanduser().resolve() / f"segmentation-index-{index_cache.stable_hash(config)}.json"
        current_fingerprint = None if cache_mode == "trust" else source_fingerprint(self.sources)
        cached = None if cache_mode == "refresh" else index_cache.load(self.cache_path)
        if cached is not None and (cache_mode == "trust" or cached.get("fingerprint") == current_fingerprint):
            payload = cached
        else:
            payload = self._build_index(current_fingerprint)
            index_cache.write(self.cache_path, payload)
        self._enforce_pairing(payload["skipped"])
        self.source_stats = payload["source_stats"]
        self.skipped = payload["skipped"]
        self._items: list[dict[str, Any] | list[dict[str, Any]]] = (
            payload["clips"] if mode == "temporal" else payload["records"]
        )

    def _build_index(self, fingerprint: Any) -> dict[str, Any]:
        records_by_source: dict[str, list[dict[str, Any]]] = {}
        all_records: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        source_stats: dict[str, dict[str, int]] = {}
        ordinals_by_source: dict[str, dict[str, int]] = {}
        try:
            for source in self.sources:
                records, excluded, stats, ordinals = discover(source)
                records_by_source[source.source_name] = records
                all_records.extend(records)
                skipped.extend([{**item, "dataset": source.source_name} for item in excluded])
                source_stats[source.source_name] = stats
                ordinals_by_source[source.source_name] = ordinals
        except (DiscoveryError, LabelError, OSError) as exc:
            raise DatasetError(str(exc)) from exc
        duplicate_keys = [key for key, count in Counter(record["key"] for record in all_records).items() if count > 1]
        if duplicate_keys:
            raise DatasetError(f"duplicate selected pair key: {sorted(duplicate_keys)[0]}")
        self._enforce_pairing(skipped)
        if self.mode == "single":
            clips: list[list[dict[str, Any]]] = []
        else:
            clips: list[list[dict[str, Any]]] = []
            for source in self.sources:
                records = records_by_source[source.source_name]
                fields = temporal_fields(source, records, ordinals_by_source[source.source_name])
                source_clips, rejected = build_clips(records, fields, self.clip_length, self.frame_stride,
                                                      self.clip_stride, self.max_timestamp_gap_us)
                source_stats[source.source_name]["temporal_clips"] = len(source_clips)
                source_stats[source.source_name]["temporal_excluded"] = rejected
                clips.extend(source_clips)
            if not clips:
                raise DatasetError("temporal mode found no valid clips in selected sources")
        return {"version": index_cache.CACHE_VERSION, "fingerprint": fingerprint,
                "records": all_records, "clips": clips, "source_stats": source_stats,
                "source_keys": {name: [record["key"] for record in records]
                                for name, records in records_by_source.items()}, "skipped": skipped}

    def _enforce_pairing(self, skipped: list[dict[str, Any]]) -> None:
        if skipped and not self._skip_unpaired:
            counts = Counter(record["reason"] for record in skipped)
            rendered = ", ".join(f"{kind}={count}" for kind, count in sorted(counts.items()))
            raise DatasetError(f"unpaired inputs ({rendered}); use skip_unpaired=True to exclude them")

    @property
    def _skip_unpaired(self) -> bool:
        # Kept as property so cache construction remains primitive-only state.
        return self.__skip_unpaired

    @_skip_unpaired.setter
    def _skip_unpaired(self, value: bool) -> None:
        self.__skip_unpaired = value

    def __len__(self) -> int:
        return len(self._items)

    def _load_record(self, record: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        context = f"source={record['dataset']} key={record['key']}"
        image_path, mask_path = Path(record["image"]), Path(record["mask"])
        try:
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
                image_values = np.asarray(image).copy()
                image_size = image.size
            with Image.open(mask_path) as mask_file:
                if mask_file.size != image_size:
                    raise DatasetError(f"dimension mismatch {context}: RGB {image_path} is {image_size}, mask {mask_path} is {mask_file.size}")
                if record["label_kind"] == "identity":
                    label_values = read_identity_mask(mask_file, f"{context} path={mask_path}")
                elif record["label_kind"] == "kitti360":
                    label_values = convert_kitti360_mask(mask_file, f"{context} path={mask_path}")
                else:
                    mapping = COMMA_MAPPING if record["kind"] == "comma" else self._a2d2_mappings[record["dataset"]]
                    label_values = convert_palette(mask_file, mapping, f"{context} path={mask_path}")
        except (OSError, LabelError) as exc:
            raise DatasetError(f"cannot load {context}: image={image_path} mask={mask_path}: {exc}") from exc
        image_tensor = torch.from_numpy(image_values).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        label_tensor = torch.from_numpy(label_values.copy()).unsqueeze(0).to(torch.int64)
        image_tensor, label_tensor = transform_pair(image_tensor, label_tensor, self.image_size, self.horizontal_flip)
        return image_tensor, label_tensor

    # TODO: preprocess images (based on model)
    def preprocess(self, image: np.ndarray):
        pass

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self._items[index]
        records = item if isinstance(item, list) else [item]
        loaded = [self._load_record(record) for record in records]
        images, labels = zip(*loaded)
        if self.mode == "single":
            image, label = images[0], labels[0]
            name: str | list[str] = records[0]["key"]
            metadata: dict[str, Any] = {"dataset": records[0]["dataset"], "key": records[0]["key"],
                                        "path": records[0]["image"]}
        else:
            image, label = torch.stack(images), torch.stack(labels)
            name = [record["key"] for record in records]
            metadata = {"dataset": [record["dataset"] for record in records],
                        "key": [record["key"] for record in records],
                        "path": [record["image"] for record in records]}
        return {"image": image, "label": label, "valid_mask": label != 255, "name": name, "metadata": metadata}
