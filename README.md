## HBD21 Crime Detection – High Accuracy Setup

Video classification on the **HBD21** dataset with **EfficientNet-B0 + Temporal Attention** (and optional ensemble/TTA), designed to run on a **4GB GPU** using AMP + gradient accumulation.

### Dataset layout (expected)

This repo assumes your current folder structure:

- `HBD21 Dataset/Train/{assault_violence, gun_violence, sabotage_violence, normal_actions}/*.mp4`
- `HBD21 Dataset/Test/{assault_violence, gun_violence, sabotage_violence, normal_actions}/*.mp4`

### Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Train (single split or cross-validation)

```bash
python train.py --config configs/hbd21_high_accuracy.yaml
```

Cross-validation:

```bash
python train.py --config configs/hbd21_high_accuracy.yaml --cv_folds 5
```

### Evaluate a checkpoint

```bash
python eval.py --config configs/hbd21_high_accuracy.yaml --ckpt runs/latest/best.pt
```

### Notes

- **99% accuracy** on HBD21 is not guaranteed and can indicate **overfitting/data leakage**. This code reports metrics on strictly held-out data per split/fold.
- If `decord` video loading fails on your machine, install a compatible build or switch loader to OpenCV (supported in `src/data/video.py`).
