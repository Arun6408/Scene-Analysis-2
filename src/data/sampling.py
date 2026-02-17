from __future__ import annotations

from collections import Counter
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from .dataset import Sample


def compute_class_counts(samples: Sequence[Sample], num_classes: int) -> np.ndarray:
    c = Counter(int(s.label) for s in samples)
    return np.array([c.get(i, 0) for i in range(num_classes)], dtype=np.int64)


def make_balanced_sampler(samples: Sequence[Sample], num_classes: int) -> WeightedRandomSampler:
    counts = compute_class_counts(samples, num_classes=num_classes).astype(np.float32)
    counts = np.clip(counts, 1.0, None)
    class_w = 1.0 / counts
    weights = torch.tensor([class_w[int(s.label)] for s in samples], dtype=torch.float)
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def make_class_weights(samples: Sequence[Sample], num_classes: int) -> torch.Tensor:
    counts = compute_class_counts(samples, num_classes=num_classes).astype(np.float32)
    counts = np.clip(counts, 1.0, None)
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)

