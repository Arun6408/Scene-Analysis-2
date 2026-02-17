from __future__ import annotations

from typing import Callable, Dict, Tuple

import torch
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_frame_transform(
    train: bool,
    resize_hw: Tuple[int, int] = (224, 224),
    aug_cfg: Dict[str, bool] | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Input: uint8 tensor (C,H,W) in [0,255]
    Output: float tensor normalized.
    """
    aug_cfg = aug_cfg or {}
    h, w = resize_hw

    ops = []
    # convert to float [0,1]
    ops.append(T.ConvertImageDtype(torch.float32))

    if train and aug_cfg.get("random_resized_crop", True):
        ops.append(
            T.RandomResizedCrop((h, w), scale=(0.7, 1.0), ratio=(0.75, 1.333), interpolation=InterpolationMode.BILINEAR)
        )
    else:
        ops.append(T.Resize((h, w), interpolation=InterpolationMode.BILINEAR, antialias=True))

    if train and aug_cfg.get("horizontal_flip", True):
        ops.append(T.RandomHorizontalFlip(p=0.5))
    if train and aug_cfg.get("color_jitter", True):
        ops.append(T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05))
    if train and aug_cfg.get("random_grayscale", True):
        ops.append(T.RandomGrayscale(p=0.1))
    if train and aug_cfg.get("gaussian_blur", True):
        ops.append(T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)))

    ops.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return T.Compose(ops)

