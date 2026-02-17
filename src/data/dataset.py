from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset

from .labels import LabelSpace, hbd21_default_label_space
from .transforms import build_frame_transform
from .video import load_video_frames


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int


def scan_hbd21(root_dir: str | Path, label_space: LabelSpace | None = None) -> List[Sample]:
    root_dir = Path(root_dir)
    label_space = label_space or hbd21_default_label_space()

    samples: List[Sample] = []
    for folder, idx in label_space.class_to_idx.items():
        d = root_dir / folder
        if not d.exists():
            continue
        for p in sorted(d.glob("*.mp4")):
            samples.append(Sample(path=p, label=idx))
    if len(samples) == 0:
        raise FileNotFoundError(f"No .mp4 files found under: {root_dir}")
    return samples


def stratified_split(
    samples: Sequence[Sample],
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    assert abs((train_frac + val_frac + test_frac) - 1.0) < 1e-6
    y = np.array([s.label for s in samples], dtype=np.int64)
    idx = np.arange(len(samples))

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_frac + test_frac), random_state=seed)
    train_idx, temp_idx = next(sss1.split(idx, y))

    temp_y = y[temp_idx]
    test_size = test_frac / (val_frac + test_frac)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    val_rel_idx, test_rel_idx = next(sss2.split(temp_idx, temp_y))

    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]

    def take(ii: np.ndarray) -> List[Sample]:
        return [samples[int(i)] for i in ii.tolist()]

    return take(train_idx), take(val_idx), take(test_idx)


class VideoDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Sample],
        num_frames: int,
        train: bool,
        resize_hw: Tuple[int, int] = (224, 224),
        aug_cfg: Dict[str, bool] | None = None,
    ) -> None:
        self.samples = list(samples)
        self.num_frames = int(num_frames)
        self.train = bool(train)
        self.frame_tf = build_frame_transform(train=train, resize_hw=resize_hw, aug_cfg=aug_cfg)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        out = load_video_frames(s.path, num_frames=self.num_frames)
        frames = out.frames  # (T,H,W,C) uint8

        # to torch: (T,C,H,W) uint8
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
        x = x.to(torch.uint8)

        # apply frame transform independently
        x = torch.stack([self.frame_tf(f) for f in x], dim=0)  # (T,C,H,W) float32 normalized
        y = torch.tensor(s.label, dtype=torch.long)
        return x, y

