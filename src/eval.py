from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as F
from torchvision.transforms import InterpolationMode
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import VideoDataset, scan_hbd21, stratified_split
from src.models.video_classifier import BackboneSpec, VideoClassifier
from src.utils.config import deep_get, load_yaml
from src.utils.metrics import compute_confusion, compute_metrics


def _device(cfg: Dict[str, Any]) -> torch.device:
    dev = deep_get(cfg, "training.device", "cuda")
    if dev == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(dev)


def _make_test_loader(cfg: Dict[str, Any]) -> DataLoader:
    train_dir = Path(deep_get(cfg, "paths.train_dir", "HBD21 Dataset/Train"))
    test_dir = Path(deep_get(cfg, "paths.test_dir", "HBD21 Dataset/Test"))
    all_samples = scan_hbd21(train_dir) + scan_hbd21(test_dir)
    seed = int(deep_get(cfg, "dataset.split.seed", 42))
    _, _, test_s = stratified_split(
        all_samples,
        train_frac=float(deep_get(cfg, "dataset.split.train", 0.7)),
        val_frac=float(deep_get(cfg, "dataset.split.val", 0.15)),
        test_frac=float(deep_get(cfg, "dataset.split.test", 0.15)),
        seed=seed,
    )
    num_frames = int(deep_get(cfg, "dataset.frame_sampling.num_frames", 8))
    resize = tuple(deep_get(cfg, "dataset.preprocessing.resize", [224, 224]))
    aug_cfg = deep_get(cfg, "dataset.preprocessing.augmentation", {}) or {}
    ds = VideoDataset(test_s, num_frames=num_frames, train=False, resize_hw=resize, aug_cfg=aug_cfg)
    bs = int(deep_get(cfg, "training.batch_size", 2))
    nw = int(deep_get(cfg, "training.num_workers", 2))
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=torch.cuda.is_available())


def _load_model_from_ckpt(cfg: Dict[str, Any], ckpt_path: str | Path) -> VideoClassifier:
    bb = BackboneSpec(name=deep_get(cfg, "model.backbone.name", "efficientnet_b0"), pretrained=False)
    model = VideoClassifier(
        backbone=bb,
        num_classes=int(deep_get(cfg, "project.num_classes", 4)),
        hidden_dim=int(deep_get(cfg, "model.classifier.hidden_dim", 512)),
        dropout=float(deep_get(cfg, "model.classifier.dropout", 0.5)),
    )
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    model.load_state_dict(ckpt["model"])
    return model


def _tta_views(x: torch.Tensor, methods: Sequence[str]) -> List[torch.Tensor]:
    """
    x: (B,T,C,H,W) normalized float tensor.
    Returns list of augmented views (including original).
    """
    views = [x]
    if "horizontal_flip" in methods:
        views.append(torch.flip(x, dims=[-1]))
    if "multi_crop" in methods:
        b, t, c, h, w = x.shape
        crop = int(round(min(h, w) * 0.85))
        crop = max(1, min(crop, h, w))
        top = (h - crop) // 2
        lefts = [0, (w - crop) // 2, w - crop]
        for left in lefts:
            xc = x.reshape(b * t, c, h, w)
            xc = F.resized_crop(
                xc,
                top=top,
                left=left,
                height=crop,
                width=crop,
                size=[h, w],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            views.append(xc.reshape(b, t, c, h, w))
    return views


@torch.no_grad()
def _predict_probs(model: torch.nn.Module, loader: DataLoader, device: torch.device, amp: bool) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys: List[int] = []
    probs: List[np.ndarray] = []
    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(device, non_blocking=True)
        with autocast(enabled=amp and device.type == "cuda"):
            logits = model(x)
            p = torch.softmax(logits, dim=1)
        ys.extend(y.numpy().tolist())
        probs.append(p.detach().cpu().numpy())
    return np.array(ys, dtype=np.int64), np.concatenate(probs, axis=0)


@torch.no_grad()
def _predict_probs_tta(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
    methods: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys: List[int] = []
    probs: List[np.ndarray] = []
    for x, y in tqdm(loader, desc="eval+tta", leave=False):
        x = x.to(device, non_blocking=True)
        views = _tta_views(x, methods=methods)
        pv = []
        for xv in views:
            with autocast(enabled=amp and device.type == "cuda"):
                pv.append(torch.softmax(model(xv), dim=1))
        p = torch.stack(pv, dim=0).mean(dim=0)
        ys.extend(y.numpy().tolist())
        probs.append(p.detach().cpu().numpy())
    return np.array(ys, dtype=np.int64), np.concatenate(probs, axis=0)


@torch.no_grad()
def _predict_probs_ensemble(
    models: Sequence[torch.nn.Module],
    loader: DataLoader,
    device: torch.device,
    amp: bool,
    tta_methods: Sequence[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    for m in models:
        m.eval()
    ys: List[int] = []
    probs: List[np.ndarray] = []
    for x, y in tqdm(loader, desc="eval+ensemble", leave=False):
        x = x.to(device, non_blocking=True)
        views = _tta_views(x, methods=tta_methods) if tta_methods else [x]
        p_models = []
        for m in models:
            pv = []
            for xv in views:
                with autocast(enabled=amp and device.type == "cuda"):
                    pv.append(torch.softmax(m(xv), dim=1))
            p_models.append(torch.stack(pv, dim=0).mean(dim=0))
        p = torch.stack(p_models, dim=0).mean(dim=0)
        ys.extend(y.numpy().tolist())
        probs.append(p.detach().cpu().numpy())
    return np.array(ys, dtype=np.int64), np.concatenate(probs, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--ensemble_ckpts", type=str, nargs="*", default=[])
    ap.add_argument("--tta", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    device = _device(cfg)
    amp = bool(deep_get(cfg, "training.mixed_precision", True)) and device.type == "cuda"

    loader = _make_test_loader(cfg)

    tta_cfg = deep_get(cfg, "advanced_accuracy_boosters.test_time_augmentation", {}) or {}
    tta_methods = tta_cfg.get("methods", ["horizontal_flip"]) if args.tta else []

    if args.ensemble_ckpts:
        models = [_load_model_from_ckpt(cfg, p).to(device) for p in args.ensemble_ckpts]
        y_true, y_prob = _predict_probs_ensemble(models, loader, device=device, amp=amp, tta_methods=tta_methods)
    else:
        if not args.ckpt:
            raise SystemExit("Provide --ckpt or --ensemble_ckpts")
        model = _load_model_from_ckpt(cfg, args.ckpt).to(device)
        if tta_methods:
            y_true, y_prob = _predict_probs_tta(model, loader, device=device, amp=amp, methods=tta_methods)
        else:
            y_true, y_prob = _predict_probs(model, loader, device=device, amp=amp)

    m = compute_metrics(y_true, y_prob, average="macro")
    y_pred = y_prob.argmax(axis=1)

    out: Dict[str, Any] = {"metrics": m.as_dict()}
    if bool(deep_get(cfg, "evaluation.confusion_matrix", True)):
        out["confusion_matrix"] = compute_confusion(
            y_true=y_true, y_pred=y_pred, num_classes=int(deep_get(cfg, "project.num_classes", 4))
        ).tolist()

    print(out)


if __name__ == "__main__":
    main()

