# Integrated Segmentation Dataset

`sim_to_real` is standalone training-data package. It does not import RCILv3D policy code or `segmentation-converters`. `IntegratedSegmentationDataset` combines explicitly selected mounted sources into lazy samples with RGB normalized to float32 `[-1, 1]`, raw target label int64, and `valid_mask = label != 255`.

Raw target vocabulary is exactly Cityscapes-style IDs `0..34` plus ignore `255`. ID `34` is project roadline. `valid_mask` excludes only `255`; it does not select semantic training classes. `labels_to_one_hot(labels)` creates 35 channels for IDs `0..34`; ignore pixels are all zero.

## Selection

No roots are opened by default. `default_sources()` provides mounted-root metadata; pass selected source objects explicitly.

```python
from sim_to_real import IntegratedSegmentationDataset, SegmentationSource

dataset = IntegratedSegmentationDataset([
    SegmentationSource("comma", "/media/pavlos/HDD1/Datasets/comma10k", name="comma10k"),
    SegmentationSource(
        "cityscapes", "/media/pavlos/HDD1/Datasets/TeslaPilot/cityscapes",
        splits=("train", "val"),
    ),
], image_size=(256, 512), skip_unpaired=False)
sample = dataset[0]
# sample["image"]: [3, 256, 512], sample["label"]: [1, 256, 512]
```

Sources also accept equivalent mappings. `name` must be unique when selecting same kind twice. `label_root` is optional converted-label root. It mirrors raw mask paths relative to source root and never falls back silently: every missing selected converted label is an unpaired mask. Without `label_root`, comma and A2D2 palettes convert in memory during `__getitem__`; Cityscapes and Waymo raw `labelIds` stay identity labels; KITTI-360 native semantic IDs convert in memory. `annotation_root` optionally replaces KITTI-360's camera annotation root, while `label_root` remains converted raw target labels.

Default layouts: comma `imgs/masks` (`family="road"`; `second` is `imgs2/masks2`, `driver` is `imgsd/masksd`); A2D2 scene `camera`/`label`; Cityscapes train and val under `leftImg8bit_trainvaltest`/`gtFine_trainvaltest`; Waymo train only under `leftImg8bit`/`gtFine`; KITTI-360 official `train`/`val` lists under `data_2d_semantics/train`, raw RGB under `data_2d_raw`, and semantic camera 00/01 roots documented in `RCILv3D/docs/segmentation-datasets.md`. KITTI-360 `splits` means official partitions, `scenes` means drives, and `cameras` defaults to `("00",)`. Missing selected directories fail. Keys include source family or split and scene/city, never independent sorted pairing.

Comma mapping version is `comma10k-policy-v1`; A2D2 version is `a2d2-class-list-policy-v1`; KITTI-360 version is `kitti360-labelids-policy-v1`. KITTI-360 validates native single-channel source IDs before mapping `0..33` unchanged, `34->11`, `35->13`, `36->16`, `37->17`, and `38..44`/`255` to `255`; unknown source IDs fail. Comma and A2D2 use exact-color, opaque-only policy documented in `RCILv3D/docs/segmentation-datasets.md`: transparent and unknown colors map to `255`; no nearest-color matching.

## Pairing And Cache

RGB and label maps build independently. Duplicates and missing counterparts fail by default. Set `skip_unpaired=True` to retain intersection; exclusions remain in `dataset.skipped` and cache metadata. Optional converter manifest JSONL is authoritative: records with statuses `converted`, `reused`, or `validated` use `destination` when supplied, otherwise source mask.

Constructor never opens or decodes RGB/mask images. It only scans paths/stats, reads cache JSON, A2D2 `class_list.json`, manifests, and temporal JSON metadata. Decoding, source dimension checks, source mapping, raw-ID validation, tensor construction, resizing, and flipping happen in `__getitem__`.

Default cache path is `sim_to_real/.cache`; only primitive index records and metadata live there. `cache_mode="auto"` fingerprints selected root inventories using relative path, size, and `mtime_ns`, detecting nested add/remove/rename and normal file modifications. It cannot detect byte changes that preserve both size and timestamp. `refresh` rebuilds. `trust` uses matching configuration cache without inventory scan; use only when paths/index are known current. Cache publication uses atomic rename but has no cross-process lock.

## Temporal Clips

```python
dataset = IntegratedSegmentationDataset(
    [SegmentationSource("a2d2", "/data/audi-A2D2", scenes=("20180810_142822",))],
    mode="temporal", clip_length=3, frame_stride=1, clip_stride=1,
)
# image: [3, 3, H, W], label/valid_mask: [3, 1, H, W]
```

Native temporal support is A2D2 only. Each image's adjacent `.json` sidecar must contain positive integer `cam_tstamp`; clips group by scene/camera, require exact ordinal increments, strictly increasing timestamps, and each adjacent gap no greater than `max_timestamp_gap_us * frame_stride` (default `100000`). Clips never cross gaps. Comma consists of selected stills, Cityscapes is sparse, local Waymo names lack reliable segment IDs, and native KITTI-360 has no temporal policy, so they do not enter temporal mode by default.

Other sources can provide `temporal_manifest` JSONL. Every line must identify an already selected `pair_key` plus `sequence_id`, `camera_id`, integer `frame_index`, and positive integer `timestamp_us`. Temporal mode allows unsupported selected sources but fails if no valid clip remains. `source_stats` includes temporal clip and exclusion counts.

Resize always changes samples exactly to `(H, W)`: RGB uses antialiased bicubic; labels nearest-neighbor. `horizontal_flip=True` flips every sample/frame, so transform is deterministic and synchronized across temporal clips.
