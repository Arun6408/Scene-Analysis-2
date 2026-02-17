from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import Sample, VideoDataset, scan_hbd21, stratified_split
from src.data.sampling import make_balanced_sampler, make_class_weights
from src.models.video_classifier import BackboneSpec, VideoClassifier, set_backbone_trainable, unfreeze_last_n_blocks
from src.utils.config import deep_get, load_yaml
from src.utils.io import ensure_dir, save_json
from src.utils.metrics import compute_metrics
from src.utils.seed import seed_everything


@dataclass
class StageCfg:
    name: str
    epochs: int
    freeze_backbone: bool = False
    unfreeze_last_backbone_blocks: Optional[int] = None
    unfreeze_entire_backbone: bool = False


def _device(cfg: Dict[str, Any]) -> torch.device:
    dev = deep_get(cfg, "training.device", "cuda")
    if dev == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(dev)


def _build_model(cfg: Dict[str, Any]) -> VideoClassifier:
    bb = BackboneSpec(
        name=deep_get(cfg, "model.backbone.name", "efficientnet_b0"),
        pretrained=bool(deep_get(cfg, "model.backbone.pretrained", True)),
    )
    num_classes = int(deep_get(cfg, "project.num_classes", 4))
    hidden = int(deep_get(cfg, "model.classifier.hidden_dim", 512))
    dropout = float(deep_get(cfg, "model.classifier.dropout", 0.5))
    return VideoClassifier(backbone=bb, num_classes=num_classes, hidden_dim=hidden, dropout=dropout)


def _make_loaders(
    cfg: Dict[str, Any],
    train_s: Sequence[Sample],
    val_s: Sequence[Sample],
    test_s: Sequence[Sample],
) -> Tuple[DataLoader, DataLoader, DataLoader, Optional[torch.Tensor]]:
    num_frames = int(deep_get(cfg, "dataset.frame_sampling.num_frames", 8))
    resize = tuple(deep_get(cfg, "dataset.preprocessing.resize", [224, 224]))
    aug_cfg = deep_get(cfg, "dataset.preprocessing.augmentation", {}) or {}

    train_ds = VideoDataset(train_s, num_frames=num_frames, train=True, resize_hw=resize, aug_cfg=aug_cfg)
    val_ds = VideoDataset(val_s, num_frames=num_frames, train=False, resize_hw=resize, aug_cfg=aug_cfg)
    test_ds = VideoDataset(test_s, num_frames=num_frames, train=False, resize_hw=resize, aug_cfg=aug_cfg)

    bs = int(deep_get(cfg, "training.batch_size", 2))
    nw = int(deep_get(cfg, "training.num_workers", 2))
    pin = torch.cuda.is_available()

    sampler = None
    if bool(deep_get(cfg, "advanced_accuracy_boosters.balanced_sampler", True)):
        sampler = make_balanced_sampler(train_s, num_classes=int(deep_get(cfg, "project.num_classes", 4)))

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=nw,
        pin_memory=pin,
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)

    class_w = None
    if bool(deep_get(cfg, "advanced_accuracy_boosters.class_weighting", True)):
        class_w = make_class_weights(train_s, num_classes=int(deep_get(cfg, "project.num_classes", 4)))

    return train_loader, val_loader, test_loader, class_w


def _param_groups(model: VideoClassifier, lr_backbone: float, lr_head: float, wd: float):
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in list(model.temporal.parameters()) + list(model.head.parameters()) if p.requires_grad]
    groups = []
    if lr_backbone > 0 and len(bb_params) > 0:
        groups.append({"params": bb_params, "lr": lr_backbone, "weight_decay": wd})
    if len(head_params) > 0:
        groups.append({"params": head_params, "lr": lr_head, "weight_decay": wd})
    return groups


def _make_scheduler(cfg: Dict[str, Any], optimizer: torch.optim.Optimizer, total_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_epochs = int(deep_get(cfg, "training.scheduler.warmup_epochs", 3))
    # convert epochs to steps with a conservative assumption; train() updates per step with current epoch fraction
    warmup_steps = max(1, int(total_steps * (warmup_epochs / max(1, int(deep_get(cfg, "training.total_epochs", 40))))))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        # cosine from 1.0 -> 0.0
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.no_grad()
def _run_eval(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool) -> Dict[str, float]:
    model.eval()
    y_true: List[int] = []
    y_prob: List[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(x)
            prob = torch.softmax(logits, dim=1)
        y_true.extend(y.numpy().tolist())
        y_prob.append(prob.detach().cpu().numpy())
    y_true_a = np.array(y_true, dtype=np.int64)
    y_prob_a = np.concatenate(y_prob, axis=0) if len(y_prob) else np.zeros((0, 1), dtype=np.float32)
    m = compute_metrics(y_true_a, y_prob_a, average="macro")
    return m.as_dict()


def _train_one_fold(cfg: Dict[str, Any], fold_dir: Path, train_s: Sequence[Sample], val_s: Sequence[Sample], test_s: Sequence[Sample]) -> Dict[str, Any]:
    device = _device(cfg)
    amp = bool(deep_get(cfg, "training.mixed_precision", True)) and device.type == "cuda"
    accum = int(deep_get(cfg, "training.gradient_accumulation_steps", 4))

    model = _build_model(cfg).to(device)
    train_loader, val_loader, test_loader, class_w = _make_loaders(cfg, train_s, val_s, test_s)

    if class_w is not None:
        class_w = class_w.to(device)
    label_smoothing = float(deep_get(cfg, "training.loss_function.label_smoothing", 0.1))
    loss_fn = nn.CrossEntropyLoss(weight=class_w, label_smoothing=label_smoothing)

    wd = float(deep_get(cfg, "training.optimizer.weight_decay", 1e-4))

    # stages
    stages = [
        StageCfg("stage1", int(deep_get(cfg, "training.stages.stage1_feature_extraction.epochs", 8)), freeze_backbone=True),
        StageCfg(
            "stage2",
            int(deep_get(cfg, "training.stages.stage2_partial_finetuning.epochs", 12)),
            unfreeze_last_backbone_blocks=int(deep_get(cfg, "training.stages.stage2_partial_finetuning.unfreeze_last_backbone_blocks", 2)),
        ),
        StageCfg("stage3", int(deep_get(cfg, "training.stages.stage3_full_finetuning.epochs", 20)), unfreeze_entire_backbone=True),
    ]

    total_epochs = sum(s.epochs for s in stages)
    max_epochs_cfg = int(deep_get(cfg, "training.total_epochs", total_epochs))
    if max_epochs_cfg != total_epochs:
        # keep config as source of truth
        total_epochs = max_epochs_cfg
        # proportionally scale stage lengths
        base = sum(s.epochs for s in stages)
        for s in stages:
            s.epochs = max(1, int(round(s.epochs * total_epochs / max(1, base))))
        # fix rounding drift
        drift = total_epochs - sum(s.epochs for s in stages)
        stages[-1].epochs += drift

    steps_per_epoch = max(1, len(train_loader) // max(1, accum))
    total_steps = steps_per_epoch * total_epochs

    scaler = GradScaler("cuda", enabled=amp) if device.type == "cuda" else None
    best = {"val_f1": -1.0, "epoch": -1}
    patience = int(deep_get(cfg, "training.regularization.early_stopping.patience", 7))
    epochs_no_improve = 0

    global_step = 0
    cur_epoch = 0

    for stage in stages:
        # Reset early stopping counter at start of each stage
        # Only apply early stopping in final stage (stage3) to allow all stages to complete
        epochs_no_improve = 0
        # freeze/unfreeze policy
        if stage.freeze_backbone:
            set_backbone_trainable(model, False)
        elif stage.unfreeze_entire_backbone:
            set_backbone_trainable(model, True)
        elif stage.unfreeze_last_backbone_blocks is not None:
            unfreeze_last_n_blocks(model, stage.unfreeze_last_backbone_blocks)
        else:
            set_backbone_trainable(model, True)

        lr_bb = float(deep_get(cfg, f"training.optimizer.learning_rates.{stage.name}.backbone", 0.0))
        lr_head = float(deep_get(cfg, f"training.optimizer.learning_rates.{stage.name}.head", 1e-3))
        optimizer = torch.optim.AdamW(_param_groups(model, lr_bb, lr_head, wd), betas=(0.9, 0.999))
        scheduler = _make_scheduler(cfg, optimizer, total_steps=total_steps)

        for _ in range(stage.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_meter = 0.0

            pbar = tqdm(train_loader, desc=f"train e{cur_epoch+1}/{total_epochs} [{stage.name}]", leave=False)
            for i, (x, y) in enumerate(pbar):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with autocast("cuda", enabled=amp):
                    logits = model(x)
                    loss = loss_fn(logits, y) / float(accum)

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                loss_meter += float(loss.detach().cpu().item()) * float(accum)

                if (i + 1) % accum == 0:
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1

                pbar.set_postfix(loss=f"{loss_meter / max(1, i+1):.4f}")

            val_metrics = _run_eval(model, val_loader, device=device, amp=amp)
            fold_metrics_path = fold_dir / "metrics.json"
            hist = {}
            if fold_metrics_path.exists():
                try:
                    import json

                    hist = json.loads(fold_metrics_path.read_text(encoding="utf-8"))
                except Exception:
                    hist = {}
            hist[str(cur_epoch)] = {"train_loss": loss_meter / max(1, len(train_loader)), "val": val_metrics}
            save_json(fold_metrics_path, hist)

            if val_metrics.get("f1", -1.0) > best["val_f1"]:
                best["val_f1"] = float(val_metrics["f1"])
                best["epoch"] = cur_epoch
                epochs_no_improve = 0
                torch.save(
                    {
                        "model": model.state_dict(),
                        "cfg": cfg,
                        "best": best,
                    },
                    fold_dir / "best.pt",
                )
            else:
                epochs_no_improve += 1

            if bool(deep_get(cfg, "memory_optimizations.clear_cuda_cache", True)) and device.type == "cuda":
                torch.cuda.empty_cache()

            cur_epoch += 1
            # Only apply early stopping in final stage (stage3) to ensure all stages complete
            if stage.name == "stage3" and epochs_no_improve >= patience:
                print(f"\nEarly stopping triggered at epoch {cur_epoch} (no improvement for {patience} epochs)")
                break

    # load best and test
    ckpt = torch.load(fold_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_metrics = _run_eval(model, test_loader, device=device, amp=amp)
    out = {"best": best, "test": test_metrics}
    save_json(fold_dir / "summary.json", out)
    return out


def _single_split_samples(cfg: Dict[str, Any]) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    train_dir = Path(deep_get(cfg, "paths.train_dir", "HBD21 Dataset/Train"))
    test_dir = Path(deep_get(cfg, "paths.test_dir", "HBD21 Dataset/Test"))
    all_samples = scan_hbd21(train_dir) + scan_hbd21(test_dir)
    seed = int(deep_get(cfg, "dataset.split.seed", 42))
    tr, va, te = stratified_split(
        all_samples,
        train_frac=float(deep_get(cfg, "dataset.split.train", 0.7)),
        val_frac=float(deep_get(cfg, "dataset.split.val", 0.15)),
        test_frac=float(deep_get(cfg, "dataset.split.test", 0.15)),
        seed=seed,
    )
    return tr, va, te


def _cv_splits(cfg: Dict[str, Any], folds: int) -> Iterable[Tuple[int, List[Sample], List[Sample], List[Sample]]]:
    train_dir = Path(deep_get(cfg, "paths.train_dir", "HBD21 Dataset/Train"))
    test_dir = Path(deep_get(cfg, "paths.test_dir", "HBD21 Dataset/Test"))
    all_samples = scan_hbd21(train_dir) + scan_hbd21(test_dir)
    y = np.array([s.label for s in all_samples], dtype=np.int64)
    seed = int(deep_get(cfg, "dataset.split.seed", 42))

    kf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    idx = np.arange(len(all_samples))
    for fold, (tr_idx, te_idx) in enumerate(kf.split(idx, y)):
        # split fold-train into train/val
        tr_y = y[tr_idx]
        sss = StratifiedShuffleSplit(n_splits=1, test_size=float(deep_get(cfg, "dataset.split.val", 0.15)), random_state=seed)
        tr2_rel, va_rel = next(sss.split(tr_idx, tr_y))
        tr2_idx = tr_idx[tr2_rel]
        va_idx = tr_idx[va_rel]

        def take(ii: np.ndarray) -> List[Sample]:
            return [all_samples[int(i)] for i in ii.tolist()]

        yield fold, take(tr2_idx), take(va_idx), take(te_idx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--cv_folds", type=int, default=0)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    seed_everything(int(deep_get(cfg, "training.seed", 42)))

    if bool(deep_get(cfg, "memory_optimizations.cudnn_benchmark", True)):
        cudnn.benchmark = True

    runs_dir = ensure_dir(deep_get(cfg, "paths.runs_dir", "runs"))
    run_name = time.strftime("%Y%m%d-%H%M%S")
    run_dir = ensure_dir(runs_dir / run_name)
    (run_dir / "config.yaml").write_text(Path(args.config).read_text(encoding="utf-8"), encoding="utf-8")

    if args.cv_folds and args.cv_folds > 1:
        fold_summaries = []
        for fold, tr, va, te in _cv_splits(cfg, args.cv_folds):
            fold_dir = ensure_dir(run_dir / f"fold_{fold}")
            summary = _train_one_fold(cfg, fold_dir, tr, va, te)
            fold_summaries.append({"fold": fold, **summary})
        save_json(run_dir / "cv_summary.json", {"folds": fold_summaries})
    else:
        tr, va, te = _single_split_samples(cfg)
        summary = _train_one_fold(cfg, run_dir, tr, va, te)
        save_json(run_dir / "summary.json", summary)

    # convenience pointer
    latest = ensure_dir(runs_dir / "latest")
    (latest / "path.txt").write_text(str(run_dir), encoding="utf-8")


if __name__ == "__main__":
    main()

