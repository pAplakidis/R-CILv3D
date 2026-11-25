"""Synchronized RGB/label tensor transforms."""

from __future__ import annotations

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as transforms


def transform_pair(
    image: torch.Tensor, label: torch.Tensor, image_size: tuple[int, int], flip: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    image = transforms.resize(image, list(image_size), InterpolationMode.BICUBIC, antialias=True)
    image = image.clamp(-1.0, 1.0)
    label = transforms.resize(label, list(image_size), InterpolationMode.NEAREST)
    if flip:
        image = torch.flip(image, dims=(-1,))
        label = torch.flip(label, dims=(-1,))
    return image, label
