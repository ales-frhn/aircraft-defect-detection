"""
Download and prepare the aircraft defect dataset from Roboflow.

Usage:
    python scripts/download_data.py --api-key YOUR_API_KEY

Or set env variable:
    export ROBOFLOW_API_KEY=your_key
    python scripts/download_data.py
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from dataset import download_roboflow, create_dataset_yaml, compute_dataset_stats
from config import RAW_DIR, PROCESSED_DIR


def main(api_key: str):
    print("=" * 55)
    print("  ✈️  Aircraft Defect Dataset Setup")
    print("=" * 55)

    # 1. Download
    print("\n📥 Step 1: Downloading dataset from Roboflow...")
    dataset_path = download_roboflow(api_key, output_dir=RAW_DIR)

    # 2. Dataset YAML (YOLOv8 auto-generates one on Roboflow download)
    yaml_candidates = list(dataset_path.glob("*.yaml")) + list(dataset_path.rglob("data.yaml"))
    if yaml_candidates:
        print(f"\n✅ Found dataset YAML: {yaml_candidates[0]}")
    else:
        print("\n⚠️  No YAML found. Creating from scratch...")
        create_dataset_yaml(
            train_path=str(dataset_path / "train" / "images"),
            val_path=str(dataset_path / "valid" / "images"),
            test_path=str(dataset_path / "test" / "images"),
        )

    # 3. Stats
    print("\n📊 Step 2: Computing dataset statistics...")
    try:
        stats = compute_dataset_stats(yaml_candidates[0] if yaml_candidates else None)
        for split, info in stats.items():
            print(f"\n  [{split.upper()}]")
            print(f"    Images : {info['images']}")
            print(f"    Boxes  : {info['boxes']}")
            if "class_distribution" in info:
                print("    Classes:")
                for cls, cnt in info["class_distribution"].items():
                    bar = "█" * min(cnt // 5, 30)
                    print(f"      {cls:18s} {cnt:4d}  {bar}")
    except Exception as e:
        print(f"  ⚠️  Could not compute stats: {e}")

    print("\n✅ Dataset ready. Run training with:")
    print("   python src/train.py\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--api-key", default=os.getenv("ROBOFLOW_API_KEY", ""))
    args = p.parse_args()

    if not args.api_key:
        print("❌ Roboflow API key required.")
        print("   Get yours at https://app.roboflow.com → Settings → Roboflow API")
        print("   Usage: python scripts/download_data.py --api-key YOUR_KEY")
        sys.exit(1)

    main(args.api_key)
