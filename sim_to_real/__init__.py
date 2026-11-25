"""Standalone semantic-map-to-RGB training datasets."""

from .integrated_segmentation_dataset import IntegratedSegmentationDataset
from .util.segmentation.discovery import SegmentationSource, default_sources
from .util.segmentation.labels import labels_to_one_hot

__all__ = [
    "IntegratedSegmentationDataset",
    "SegmentationSource",
    "default_sources",
    "labels_to_one_hot",
]
