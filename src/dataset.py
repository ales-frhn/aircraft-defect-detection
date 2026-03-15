"""
Dataset utilities: download from Roboflow, split, augment.
"""

import os
import shutil
import random
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False

from config import (
    RAW_DIR, PROCESSED_DIR, DATASET_YAML,
    CLASS_NAMES, IMAGE_SIZE, SEED,
    AUG_FLIP_PROB, AUG_ROTATE_LIMIT,
    AUG_BRIGHTNESS_LIMIT, AUG_CONTRAST_LIMIT,
    ROBOFLOW_WORKSPACE, ROBOFLOW_PROJECT, ROBOFLOW_VERSION,
)


# ─── Download ─────────────────────────────────────────────────────────────────

def download_roboflow(api_key: str, output_dir: Path = RAW_DIR) -> Path:
    """
    Download dataset from Roboflow in YOLOv8 format.

    Args:
        api_key: Your Roboflow API key (https://app.roboflow.com)
        output_dir: Where to save the dataset

    Returns:
        Path to the downloaded dataset
    """
    try:
        from roboflow import Roboflow
    except ImportError:
        raise ImportError("pip install roboflow")

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    dataset = project.version(ROBOFLOW_VERSION).download("yolov8", location=str(output_dir))
    print(f"✅ Dataset downloaded to: {output_dir}")
    return Path(dataset.location)


def use_local_dataset(image_dir: str, annotation_dir: str = None) -> dict:
    """
    Use a local dataset. Expects YOLOv8 format or a folder of images.
    Returns dataset statistics.
    """
    image_dir = Path(image_dir)
    images = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
    print(f"📁 Found {len(images)} images in {image_dir}")

    stats = {"total": len(images), "path": str(image_dir)}

    if annotation_dir:
        ann_dir = Path(annotation_dir)
        labels = list(ann_dir.glob("*.txt"))
        stats["annotations"] = len(labels)
        print(f"📋 Found {len(labels)} annotation files")

    return stats


# ─── Dataset YAML ─────────────────────────────────────────────────────────────

def create_dataset_yaml(
    train_path: str,
    val_path: str,
    test_path: str = None,
    output_path: Path = DATASET_YAML,
) -> Path:
    """
    Create the data.yaml file required by YOLOv8.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config = {
        "path": str(PROCESSED_DIR),
        "train": train_path,
        "val":   val_path,
        "nc":    len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    if test_path:
        config["test"] = test_path

    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"✅ Dataset YAML saved to: {output_path}")
    return output_path


# ─── Split ────────────────────────────────────────────────────────────────────

def split_dataset(
    source_dir: Path,
    output_dir: Path = PROCESSED_DIR,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    # test_ratio = 1 - train - val
) -> dict:
    """
    Split a flat image/label dataset into train/val/test.
    Expects source_dir/images/ and source_dir/labels/ subfolders.
    """
    random.seed(SEED)

    images_dir = source_dir / "images"
    labels_dir = source_dir / "labels"

    images = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    splits = {
        "train": images[:n_train],
        "val":   images[n_train:n_train + n_val],
        "test":  images[n_train + n_val:],
    }

    for split, imgs in splits.items():
        for folder in ["images", "labels"]:
            (output_dir / split / folder).mkdir(parents=True, exist_ok=True)

        for img_path in tqdm(imgs, desc=f"Copying {split}"):
            shutil.copy(img_path, output_dir / split / "images" / img_path.name)
            label_path = labels_dir / (img_path.stem + ".txt")
            if label_path.exists():
                shutil.copy(label_path, output_dir / split / "labels" / label_path.name)

    print(f"\n📊 Split summary:")
    for split, imgs in splits.items():
        print(f"   {split:5s}: {len(imgs):4d} images")

    return {k: len(v) for k, v in splits.items()}


# ─── Augmentation ─────────────────────────────────────────────────────────────

def get_train_transforms(image_size: int = IMAGE_SIZE) -> "A.Compose":
    """Returns Albumentations augmentation pipeline for training."""
    if not ALBUMENTATIONS_AVAILABLE:
        raise ImportError("pip install albumentations")

    return A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(image_size, image_size, border_mode=cv2.BORDER_CONSTANT),
        A.HorizontalFlip(p=AUG_FLIP_PROB),
        A.VerticalFlip(p=0.1),
        A.Rotate(limit=AUG_ROTATE_LIMIT, p=0.3),
        A.RandomBrightnessContrast(
            brightness_limit=AUG_BRIGHTNESS_LIMIT,
            contrast_limit=AUG_CONTRAST_LIMIT,
            p=0.4
        ),
        A.GaussNoise(var_limit=(10, 50), p=0.2),
        A.MotionBlur(blur_limit=3, p=0.1),
        A.CLAHE(p=0.2),           # good for surface defect contrast
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))


def get_val_transforms(image_size: int = IMAGE_SIZE) -> "A.Compose":
    """Returns Albumentations transforms for validation (no augmentation)."""
    if not ALBUMENTATIONS_AVAILABLE:
        raise ImportError("pip install albumentations")

    return A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(image_size, image_size, border_mode=cv2.BORDER_CONSTANT),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))


# ─── Stats ────────────────────────────────────────────────────────────────────

def compute_dataset_stats(yaml_path: Path = DATASET_YAML) -> dict:
    """Compute class distribution and basic dataset statistics."""
    with open(yaml_path) as f:
        config = yaml.safe_load(f)

    stats = {}
    for split in ["train", "val", "test"]:
        split_path = Path(config["path"]) / split / "labels"
        if not split_path.exists():
            continue

        class_counts = {i: 0 for i in range(config["nc"])}
        total_boxes = 0

        for label_file in split_path.glob("*.txt"):
            with open(label_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        cls = int(parts[0])
                        class_counts[cls] = class_counts.get(cls, 0) + 1
                        total_boxes += 1

        stats[split] = {
            "images": len(list(split_path.parent.glob("images/*"))),
            "boxes":  total_boxes,
            "class_distribution": {
                config["names"][i]: count
                for i, count in class_counts.items()
            }
        }

    return stats
