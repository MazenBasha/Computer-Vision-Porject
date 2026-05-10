"""Fine-tune YOLOv8 on the bowling dataset (4 classes: ball, car, fallen-pins, standing-pins).

Strategy
--------
The previous run was 5 epochs on CPU with default settings. mAP50=0.91 overall but
fallen-pins still has many false positives against background (~0.63 background->fallen-pins
in the confusion matrix). This script:

  * Resumes from the existing models/yolov8n.pt (your fine-tuned weights) so we keep
    the 5 epochs of progress instead of starting from COCO again.
  * Uses cos_lr + lower lr0 because we're fine-tuning, not training from scratch.
  * Bumps cls loss weight slightly to help separate fallen-pins from background.
  * Uses early stopping (patience=8) so we don't waste CPU time once it plateaus.
  * Caches images in RAM for the second epoch onward (much faster on CPU).
  * Auto-detects GPU; uses CPU otherwise.

Run:
    python train.py
"""
from pathlib import Path

import torch
from ultralytics import YOLO

import config

DATA_YAML = Path("dataset/data.yaml")

EPOCHS = 60
PATIENCE = 12
IMG_SIZE = 640
BATCH = 16
WORKERS = 4

# Freeze the backbone (layers 0-9) and only fine-tune the neck+head.
# This is the biggest CPU-training speedup (~40-50%) and safe here because:
#   * The dataset is small enough that the COCO-pretrained backbone is already a
#     strong feature extractor for "object-shaped things" like pins/balls/cars.
#   * Most of the remaining accuracy headroom is in the detection head learning
#     fallen-pins vs background, not in low-level features.
FREEZE = 10

LR0 = 0.005
LRF = 0.01
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 2.0
CLS_GAIN = 0.7
BOX_GAIN = 7.5
DFL_GAIN = 1.5

HSV_H = 0.015
HSV_S = 0.6
HSV_V = 0.4
DEGREES = 5.0
TRANSLATE = 0.1
SCALE = 0.5
FLIPUD = 0.0
FLIPLR = 0.5
MOSAIC = 1.0
MIXUP = 0.05
CLOSE_MOSAIC = 10
ERASING = 0.4


def pick_starting_weights() -> str:
    fine_tuned = config.MODEL_WEIGHTS
    if fine_tuned.exists():
        print(f"Resuming fine-tune from existing weights: {fine_tuned}")
        return str(fine_tuned)
    base = Path("yolov8n.pt")
    if base.exists():
        print(f"No fine-tuned weights found. Starting from base: {base}")
        return str(base)
    print("No local weights; Ultralytics will download yolov8n.pt")
    return "yolov8n.pt"


def main():
    if not DATA_YAML.exists():
        raise SystemExit(
            f"Dataset config not found at {DATA_YAML}\n"
            "Place the dataset under E:/CV_Project/dataset/ with data.yaml at its root."
        )

    device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: training on CPU. ~12-15 min/epoch with this dataset.")
    else:
        print(f"Training on GPU: {torch.cuda.get_device_name(0)}")

    weights = pick_starting_weights()
    model = YOLO(weights)

    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMG_SIZE,
        batch=BATCH,
        workers=WORKERS,
        device=device,
        cache=True,
        freeze=FREEZE,
        project="runs/train",
        name="bowling_pins",
        exist_ok=True,

        optimizer="auto",
        cos_lr=True,
        lr0=LR0,
        lrf=LRF,
        weight_decay=WEIGHT_DECAY,
        warmup_epochs=WARMUP_EPOCHS,

        box=BOX_GAIN,
        cls=CLS_GAIN,
        dfl=DFL_GAIN,

        hsv_h=HSV_H,
        hsv_s=HSV_S,
        hsv_v=HSV_V,
        degrees=DEGREES,
        translate=TRANSLATE,
        scale=SCALE,
        flipud=FLIPUD,
        fliplr=FLIPLR,
        mosaic=MOSAIC,
        mixup=MIXUP,
        close_mosaic=CLOSE_MOSAIC,
        erasing=ERASING,

        plots=True,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    if best.exists():
        target = config.MODELS_DIR / "yolov8n.pt"
        target.write_bytes(best.read_bytes())
        print(f"Best weights copied to: {target}")
    else:
        print(f"Training finished. Look in: {save_dir}")


if __name__ == "__main__":
    main()
