from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


def uniform_frame_indices(num_total: int, num_frames: int) -> np.ndarray:
    if num_total <= 0:
        return np.zeros((num_frames,), dtype=np.int64)
    if num_frames <= 1:
        return np.array([num_total // 2], dtype=np.int64)
    return np.linspace(0, num_total - 1, num=num_frames).round().astype(np.int64)


@dataclass(frozen=True)
class VideoLoadResult:
    frames: np.ndarray  # (T, H, W, C), uint8


def _load_with_decord(path: Path, indices: np.ndarray) -> Optional[VideoLoadResult]:
    try:
        from decord import VideoReader  # type: ignore
        from decord import cpu  # type: ignore
    except Exception:
        return None

    vr = VideoReader(str(path), ctx=cpu(0))
    n = len(vr)
    if n <= 0:
        return VideoLoadResult(frames=np.zeros((len(indices), 224, 224, 3), dtype=np.uint8))
    idx = np.clip(indices, 0, n - 1)
    batch = vr.get_batch(idx).asnumpy()  # (T,H,W,C), uint8
    return VideoLoadResult(frames=batch)


def _load_with_opencv(path: Path, indices: np.ndarray) -> Optional[VideoLoadResult]:
    try:
        import cv2  # type: ignore
    except Exception:
        return None

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None

    frames: List[np.ndarray] = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    idx = np.clip(indices, 0, max(total - 1, 0))
    want = set(int(i) for i in idx.tolist())

    fi = 0
    ok = True
    while ok and fi <= (max(want) if want else -1):
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if fi in want:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        fi += 1

    cap.release()
    if len(frames) == 0:
        return None
    return VideoLoadResult(frames=np.stack(frames, axis=0))


def load_video_frames(
    path: str | Path,
    num_frames: int,
    backend_priority: Tuple[str, ...] = ("decord", "opencv"),
) -> VideoLoadResult:
    """
    Returns uint8 RGB frames as (T,H,W,C).
    """
    path = Path(path)
    # compute indices with a cheap probe using decord if available, otherwise opencv frame_count.
    indices = None
    if "decord" in backend_priority:
        try:
            from decord import VideoReader  # type: ignore
            from decord import cpu  # type: ignore

            vr = VideoReader(str(path), ctx=cpu(0))
            indices = uniform_frame_indices(len(vr), num_frames)
        except Exception:
            indices = None
    if indices is None and "opencv" in backend_priority:
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(str(path))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            cap.release()
            indices = uniform_frame_indices(total, num_frames)
        except Exception:
            indices = None
    if indices is None:
        indices = np.zeros((num_frames,), dtype=np.int64)

    for backend in backend_priority:
        if backend == "decord":
            out = _load_with_decord(path, indices)
            if out is not None:
                return out
        if backend == "opencv":
            out = _load_with_opencv(path, indices)
            if out is not None:
                # if opencv returned fewer frames than requested (due to early stop), pad by last frame
                if out.frames.shape[0] < num_frames:
                    last = out.frames[-1:]
                    pad = np.repeat(last, repeats=(num_frames - out.frames.shape[0]), axis=0)
                    return VideoLoadResult(frames=np.concatenate([out.frames, pad], axis=0))
                return out

    raise RuntimeError(
        "Failed to load video. Install `decord` or `opencv-python`, and ensure the MP4 is readable."
    )

