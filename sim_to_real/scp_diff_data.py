"""SCP-Diff input adapter for IntegratedSegmentationDataset (single-frame only).

The native dataset remains the source of truth for decoded RGB and raw IDs.
The viewer's color palette is imported rather than copied.  No train-ID
remapping is applied: upstream SCP-Diff uses *raw* label IDs for its priors.
"""
from __future__ import annotations

from hashlib import sha256
from typing import Any

import numpy as np
import torch

from .segmentation_data_viewer_utils import RAW_ID_COLORS

# SCP-Diff's Cityscapes training loader uses RGB *color* masks as hints,
# normalized to [0,1], not raw integer IDs or one-hot tensors.
# For 255 (void/ignore) we use black rather than the gray diagnostic color
# used by the existing dataset viewer. Non-Cityscapes class 34 is OOD.
CONTROL_COLORS = {**RAW_ID_COLORS, 255: (0, 0, 0)}
CONTROL_LUT = np.zeros((256, 3), dtype=np.uint8)
for _id, _color in CONTROL_COLORS.items():
    CONTROL_LUT[_id] = _color
VALID_IDS = set(CONTROL_COLORS)


def as_scp_diff_sample(sample: dict[str, Any], *, hint: torch.Tensor | None = None) -> dict[str, Any]:
    """Add upstream `jpg`/`hint`/`txt` fields without changing native fields.

    - image: float32 CHW [-1,1] -> jpg: float32 HWC [-1,1]
    - label: int64 1HW raw IDs -> unchanged for the existing viewer
    - hint: float32 HWC [0,1] from the Cityscapes color-coded palette
    - txt: empty string; OpenCLIP still receives an empty caption internally.
    """
    image, label = sample['image'], sample['label']
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError('SCP-Diff supports single RGB frames only (CHW)')
    if label.ndim != 3 or label.shape[0] != 1:
        raise ValueError('SCP-Diff expects single-frame labels [1,H,W]')
    if image.shape[-2:] != label.shape[-2:]:
        raise ValueError('RGB/mask resolution mismatch')
    ids = label[0].detach().cpu().numpy()
    observed = set(int(x) for x in np.unique(ids))
    if not observed <= VALID_IDS:
        raise ValueError(f'Unsupported raw IDs: {sorted(observed - VALID_IDS)}')
    if hint is None:
        # Fallback for callers constructing samples manually. The integrated
        # loader passes a more accurate hint resized from *native* RGB colors.
        hint = torch.from_numpy(CONTROL_LUT[ids].copy()).float().div_(255.0)
    if hint.shape != (*ids.shape, 3):
        raise ValueError(f'Expected HWC semantic hint, got {tuple(hint.shape)}')
    converted = dict(sample)
    converted.update({
        'jpg': image.permute(1, 2, 0).contiguous(),
        'hint': hint, 'txt': '',
        'orig_img_path': sample['metadata']['path'],
        # The original mask is not exposed by the existing native sample;
        # leave a clear placeholder rather than confusing RGB with a mask.
    })
    return converted


def official_or_hash_split(record: dict[str, Any], *, seed: int = 1337,
                           holdout_fraction: float = 0.1) -> tuple[str, str]:
    """Return (train/val, provenance). Never claim hashed splits are official.

    Official splits are identified from keys like cityscapes/train/... or
    bdd100k/val/.... Otherwise use stable hash partition of sample *key*.
    This partition is project-defined, not proof of pretrained membership.
    """
    parts = str(record['key']).lower().split('/')
    # The Cityscapes/BDD/KITTI-360 loaders expose source-defined partitions.
    # Waymo's converter currently places every image under a `train` folder:
    # that does NOT establish a held-out val split, so use hash partitioning.
    if record.get('kind') in {'cityscapes', 'bdd100k', 'kitti360'}:
        matches = [token for token in parts if token in ('train', 'val')]
        if matches:
            return matches[0], 'official'
    if not (0 < holdout_fraction < 1):
        raise ValueError('holdout_fraction must be between 0 and 1')
    token = f"{seed}|{record['dataset']}|{record['key']}".encode('utf-8')
    r = int.from_bytes(sha256(token).digest()[:8], 'big') / 2**64
    return ('val' if r < holdout_fraction else 'train'), 'hash'


def indexed_splits(dataset: Any, *, seed: int = 1337,
                   holdout_fraction: float = 0.1) -> dict[str, list[int]]:
    """Partition an indexed native or SCP dataset without loading images."""
    if dataset.mode != 'single':
        raise ValueError('SCP-Diff requires mode="single"')
    result: dict[str, list[int]] = {'train': [], 'val': []}
    for i, record in enumerate(dataset._items):
        split, _ = official_or_hash_split(record, seed=seed, holdout_fraction=holdout_fraction)
        result[split].append(i)
    return result


def describe_pretrained_membership(record: dict[str, Any], split: str,
                                   split_type: str) -> str:
    """Label only what we know; upstream per-image training manifests are absent."""
    if record.get('kind') == 'cityscapes' and split_type == 'official':
        if split == 'train':
            return 'Cityscapes official train: likely in pretrained training distribution; exact membership unverified'
        return 'Cityscapes official val: held-out split; checkpoint-specific membership unverified'
    return ('Other domain: not part of Cityscapes split. ' +
            ('Project hash-based holdout (not official).' if split_type == 'hash'
             else 'Dataset-defined split.'))


def rgb_from_image(image: torch.Tensor) -> np.ndarray:
    """Convert native normalized CHW to display uint8 HWC."""
    return (image.detach().cpu().permute(1, 2, 0).float().clamp(-1, 1)
            .add(1).mul(127.5).round().byte().numpy())


def control_from_sample(sample: dict[str, Any]) -> np.ndarray:
    """Display the *actual* SCP-Diff RGB hint (including resized color edges)."""
    if 'hint' in sample:
        hint = sample['hint']
        if hint.ndim != 3 or hint.shape[-1] != 3:
            raise ValueError(f'SCP-Diff hint should be HWC RGB, got {tuple(hint.shape)}')
        return hint.detach().cpu().float().clamp(0, 1).mul(255).round().byte().numpy()
    ids = sample['label'][0].detach().cpu().numpy()
    return CONTROL_LUT[ids].copy()
