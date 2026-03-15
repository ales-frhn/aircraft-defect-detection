"""
Training pipeline for Aircraft Defect Detection using YOLOv8.

Usage:
    python src/train.py
    python src/train.py --model yolov8s --epochs 50 --batch 8
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))
from config import (
    MODEL_SIZE, EPOCHS, BATCH_SIZE, IMAGE_SIZE,
    LEARNING_RATE, WEIGHT_DECAY, PATIENCE,
    DATASET_YAML, MODELS_DIR, DEVICE, SEED,
    CONFIDENCE_THRESHOLD, IOU_THRESHOLD,
)


# ─── Training ─────────────────────────────────────────────────────────────────

def train(
    model_size: str = MODEL_SIZE,
    epochs: int = EPOCHS,
    batch: int = BATCH_SIZE,
    imgsz: int = IMAGE_SIZE,
    data_yaml: str = str(DATASET_YAML),
    resume: bool = False,
    pretrained_weights: str = None,
) -> dict:
    """
    Fine-tune YOLOv8 on the aircraft defect dataset.

    Args:
        model_size: YOLOv8 variant (n/s/m/l/x)
        epochs: Number of training epochs
        batch: Batch size (-1 = auto)
        imgsz: Input image size
        data_yaml: Path to dataset YAML
        resume: Resume from last checkpoint
        pretrained_weights: Path to custom pretrained weights

    Returns:
        dict with training results and best model path
    """
    from ultralytics import YOLO

    print("=" * 60)
    print("  ✈️  Aircraft Defect Detection — Training")
    print("=" * 60)

    # ── Device check ──────────────────────────────────────────────
    device = _get_device()
    print(f"\n🖥️  Device  : {device}")
    print(f"📦 Model   : {model_size}.pt")
    print(f"📊 Data    : {data_yaml}")
    print(f"🔄 Epochs  : {epochs}")
    print(f"📐 Img size: {imgsz}px")
    print(f"🎯 Batch   : {batch}\n")

    # ── Load model ────────────────────────────────────────────────
    if pretrained_weights and Path(pretrained_weights).exists():
        print(f"🔁 Resuming from: {pretrained_weights}")
        model = YOLO(pretrained_weights)
    elif resume:
        model = YOLO("runs/detect/train/weights/last.pt")
    else:
        model = YOLO(f"{model_size}.pt")   # Auto-downloads COCO pretrained

    # ── Train ─────────────────────────────────────────────────────
    start_time = time.time()

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        lr0=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
        seed=SEED,
        pretrained=True,
        optimizer="AdamW",
        cos_lr=True,             # Cosine LR schedule
        augment=True,            # YOLOv8 built-in mosaic + mixup
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        degrees=10,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        project="runs/detect",
        name="aircraft_defect",
        save=True,
        save_period=10,          # Save checkpoint every 10 epochs
        plots=True,              # Save training curves
        verbose=True,
    )

    elapsed = time.time() - start_time
    print(f"\n⏱️  Training completed in {elapsed/3600:.1f}h")

    # ── Save best model ───────────────────────────────────────────
    best_weights = Path("runs/detect/aircraft_defect/weights/best.pt")
    if best_weights.exists():
        MODELS_DIR.mkdir(exist_ok=True)
        import shutil
        dest = MODELS_DIR / "best.pt"
        shutil.copy(best_weights, dest)
        print(f"💾 Best model saved to: {dest}")

    # ── Print metrics ─────────────────────────────────────────────
    metrics = results.results_dict
    print("\n📈 Final Metrics:")
    print(f"   mAP@50    : {metrics.get('metrics/mAP50(B)', 0):.4f}")
    print(f"   mAP@50-95 : {metrics.get('metrics/mAP50-95(B)', 0):.4f}")
    print(f"   Precision : {metrics.get('metrics/precision(B)', 0):.4f}")
    print(f"   Recall    : {metrics.get('metrics/recall(B)', 0):.4f}")

    return {
        "metrics": metrics,
        "best_model": str(MODELS_DIR / "best.pt"),
        "training_time_hours": elapsed / 3600,
    }


# ─── Validation ───────────────────────────────────────────────────────────────

def validate(
    model_path: str = str(MODELS_DIR / "best.pt"),
    data_yaml: str = str(DATASET_YAML),
    split: str = "val",
) -> dict:
    """
    Run validation/test evaluation on a trained model.

    Args:
        model_path: Path to .pt weights
        data_yaml: Path to dataset YAML
        split: "val" or "test"

    Returns:
        dict with evaluation metrics
    """
    from ultralytics import YOLO

    print(f"\n🔍 Evaluating on [{split}] split...")
    model = YOLO(model_path)

    results = model.val(
        data=data_yaml,
        split=split,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        plots=True,
        save_json=True,
    )

    metrics = {
        "mAP50":     results.box.map50,
        "mAP50-95":  results.box.map,
        "precision": results.box.mp,
        "recall":    results.box.mr,
    }

    print("\n📊 Evaluation Results:")
    for k, v in metrics.items():
        print(f"   {k:12s}: {v:.4f}")

    return metrics


# ─── Export ───────────────────────────────────────────────────────────────────

def export_model(
    model_path: str = str(MODELS_DIR / "best.pt"),
    formats: list = None,
) -> list:
    """
    Export model to ONNX, TensorRT, CoreML, etc.

    Args:
        model_path: Path to .pt weights
        formats: List of export formats ["onnx", "torchscript", "coreml"]
    """
    from ultralytics import YOLO

    if formats is None:
        formats = ["onnx"]

    model = YOLO(model_path)
    exported = []

    for fmt in formats:
        print(f"📤 Exporting to {fmt.upper()}...")
        path = model.export(format=fmt, imgsz=IMAGE_SIZE, optimize=True)
        exported.append(path)
        print(f"   ✅ Saved: {path}")

    return exported


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _get_device() -> str:
    """Auto-detect best available device."""
    if DEVICE != "cuda":
        return DEVICE
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"   GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        return "0"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("   Using Apple MPS (M1/M2)")
        return "mps"
    else:
        print("   ⚠️  No GPU found — using CPU (will be slow)")
        return "cpu"


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train Aircraft Defect Detector")
    p.add_argument("--model",    default=MODEL_SIZE, help="YOLOv8 variant: n/s/m/l/x")
    p.add_argument("--epochs",   type=int, default=EPOCHS)
    p.add_argument("--batch",    type=int, default=BATCH_SIZE)
    p.add_argument("--imgsz",    type=int, default=IMAGE_SIZE)
    p.add_argument("--data",     default=str(DATASET_YAML), help="Path to data.yaml")
    p.add_argument("--resume",   action="store_true", help="Resume from last checkpoint")
    p.add_argument("--validate", action="store_true", help="Run validation after training")
    p.add_argument("--export",   nargs="*", help="Export formats: onnx torchscript coreml")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    results = train(
        model_size=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        data_yaml=args.data,
        resume=args.resume,
    )

    if args.validate:
        validate(results["best_model"], args.data, split="test")

    if args.export is not None:
        fmts = args.export if args.export else ["onnx"]
        export_model(results["best_model"], fmts)
