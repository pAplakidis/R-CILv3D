"""Optional evaluation for generated single-frame RGB images.

FID is a *distribution* metric over real/generated sets; not per-image.
mIoU and pixel accuracy require an EXTERNAL pretrained segmenter; SCP-Diff
itself does not predict semantic classes. No fake proxy scores are logged.
"""
from __future__ import annotations

from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F

# Cityscapes's official 19 train IDs in raw-ID order; everything else ignores.
CITYSCAPES_RAW_TO_TRAIN = {
    7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5,
    19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11,
    25: 12, 26: 13, 27: 14, 28: 15, 31: 16,
    32: 17, 33: 18,
}


def labels_to_train_ids(raw: np.ndarray) -> np.ndarray:
    mapped = np.full(raw.shape, 255, dtype=np.uint8)
    for raw_id, train_id in CITYSCAPES_RAW_TO_TRAIN.items():
        mapped[raw == raw_id] = train_id
    return mapped


class OptionalImageMetrics:
    def __init__(self, *, use_fid: bool = False, use_semantic: bool = False,
                 segmenter: str = 'nvidia/segformer-b5-finetuned-cityscapes-1024-1024',
                 segmenter_device: str = 'cpu'):
        self.fid = None
        self.image_processor = None
        self.segmenter = None
        self.segmenter_device = torch.device(segmenter_device)
        self.confusion = torch.zeros((19, 19), dtype=torch.int64)
        if use_fid:
            try:
                from torchmetrics.image.fid import FrechetInceptionDistance
                self.fid = FrechetInceptionDistance(feature=2048, normalize=False).cpu()
            except Exception as exc:
                raise RuntimeError('FID needs torchmetrics[image] and torch-fidelity; '
                                   'set metrics.fid=false or install dependencies') from exc
        if use_semantic:
            from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
            self.image_processor = AutoImageProcessor.from_pretrained(segmenter)
            self.segmenter = AutoModelForSemanticSegmentation.from_pretrained(segmenter)
            self.segmenter.eval().to(self.segmenter_device)
            if int(self.segmenter.config.num_labels) != 19:
                raise ValueError(f'Semantic model must output Cityscapes 19 classes; '
                                 f'got {self.segmenter.config.num_labels}')
        self.samples = 0

    @torch.no_grad()
    def update(self, real: np.ndarray, generated: np.ndarray, raw_labels: np.ndarray) -> None:
        if real.shape != generated.shape or real.shape[:2] != raw_labels.shape:
            raise ValueError('Metric image/mask shape mismatch')
        if self.fid is not None:
            rt = torch.from_numpy(real.copy()).permute(2, 0, 1)[None].byte()
            gt = torch.from_numpy(generated.copy()).permute(2, 0, 1)[None].byte()
            self.fid.update(rt, real=True)
            self.fid.update(gt, real=False)
        if self.segmenter is not None:
            inp = self.image_processor(images=Image.fromarray(generated), return_tensors='pt')
            inp = {k: v.to(self.segmenter_device) for k, v in inp.items()}
            logits = self.segmenter(**inp).logits
            logits = F.interpolate(logits, size=raw_labels.shape,
                                   mode='bilinear', align_corners=False)
            pred = logits.argmax(1)[0].detach().cpu().long()
            truth = torch.from_numpy(labels_to_train_ids(raw_labels).copy()).long()
            valid = truth != 255
            if bool(valid.any()):
                combined = truth[valid] * 19 + pred[valid]
                self.confusion += torch.bincount(combined, minlength=361).view(19, 19)
        self.samples += 1

    def compute(self) -> dict[str, float]:
        result: dict[str, float] = {}
        if self.fid is not None:
            if self.samples < 2:
                raise ValueError('FID requires at least two generated and real images')
            result['fid'] = float(self.fid.compute())
        if self.segmenter is not None:
            matrix = self.confusion.double()
            total = matrix.sum()
            if total > 0:
                tp = matrix.diag()
                union = matrix.sum(0) + matrix.sum(1) - tp
                present = union > 0
                result['miou'] = float((tp[present] / union[present]).mean() * 100)
                result['pixel_accuracy'] = float(tp.sum() / total * 100)
                result['classes_evaluated'] = float(present.sum())
        return result
