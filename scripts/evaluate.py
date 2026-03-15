"""
Full evaluation script: metrics, confusion matrix, PR curves, GradCAM samples.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --split test --gradcam
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from train import validate
from utils import plot_training_curves, gradcam_visualization
from config import MODELS_DIR, DATASET_YAML


def main(args):
    print("=" * 55)
    print("  ✈️  Aircraft Defect Detector — Evaluation")
    print("=" * 55)

    # Metrics
    print(f"\n📊 Running evaluation on [{args.split}] split...")
    metrics = validate(
        model_path=args.model,
        data_yaml=args.data,
        split=args.split,
    )

    # Training curves
    results_csv = Path("runs/detect/aircraft_defect/results.csv")
    if results_csv.exists():
        print("\n📈 Plotting training curves...")
        plot_training_curves(
            str(results_csv),
            save_path="assets/training_curves.png"
        )
        print("   Saved: assets/training_curves.png")

    # GradCAM
    if args.gradcam and args.sample_image:
        print(f"\n🔥 Generating GradCAM for: {args.sample_image}")
        Path("assets").mkdir(exist_ok=True)
        gradcam_visualization(
            model_path=args.model,
            image_path=args.sample_image,
            save_path="assets/gradcam_sample.png"
        )

    print("\n✅ Evaluation complete.")
    print("   Results saved to: runs/detect/aircraft_defect/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",        default=str(MODELS_DIR / "best.pt"))
    p.add_argument("--data",         default=str(DATASET_YAML))
    p.add_argument("--split",        default="val", choices=["val", "test"])
    p.add_argument("--gradcam",      action="store_true")
    p.add_argument("--sample-image", default=None, help="Path to image for GradCAM")
    main(p.parse_args())
