"""
Utility functions: visualizations, metrics plots, GradCAM, etc.
"""

import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).parent))
from config import CLASS_NAMES, MODELS_DIR


# ─── Metrics visualization ────────────────────────────────────────────────────

def plot_training_curves(results_csv: str, save_path: str = None) -> plt.Figure:
    """
    Plot loss and metric curves from YOLOv8's results.csv.

    Args:
        results_csv: Path to runs/detect/.../results.csv
        save_path: Optional path to save the figure
    """
    import pandas as pd

    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Aircraft Defect Detector — Training Curves", fontsize=14, fontweight="bold")
    fig.patch.set_facecolor("#0d1117")

    plots = [
        ("train/box_loss",   "Train Box Loss",    "#4fc3f7"),
        ("train/cls_loss",   "Train Class Loss",  "#81c784"),
        ("val/box_loss",     "Val Box Loss",      "#ffb74d"),
        ("metrics/mAP50(B)", "mAP@50",            "#ba68c8"),
        ("metrics/precision(B)", "Precision",     "#f06292"),
        ("metrics/recall(B)",    "Recall",        "#4db6ac"),
    ]

    for ax, (col, title, color) in zip(axes.flat, plots):
        if col in df.columns:
            ax.plot(df["epoch"], df[col], color=color, linewidth=2)
            ax.set_title(title, color="white", fontsize=11)
            ax.set_xlabel("Epoch", color="grey")
            ax.tick_params(colors="grey")
            ax.set_facecolor("#161b22")
            for spine in ax.spines.values():
                spine.set_color("#30363d")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"📈 Training curves saved: {save_path}")

    return fig


def plot_confusion_matrix(
    y_true: list,
    y_pred: list,
    save_path: str = None,
) -> plt.Figure:
    """Plot a styled confusion matrix."""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", color="white")
    ax.set_yticklabels(CLASS_NAMES, color="white")
    ax.set_xlabel("Predicted", color="white")
    ax.set_ylabel("True", color="white")
    ax.set_title("Confusion Matrix (Normalized)", color="white", fontsize=13)

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            text = f"{cm[i,j]}\n({cm_norm[i,j]:.0%})"
            color = "white" if cm_norm[i, j] < 0.5 else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"📊 Confusion matrix saved: {save_path}")

    return fig


def plot_class_distribution(stats: dict, save_path: str = None) -> plt.Figure:
    """Bar chart of class distribution across train/val/test splits."""
    splits = list(stats.keys())
    classes = CLASS_NAMES

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    x = np.arange(len(classes))
    width = 0.25
    colors = ["#4fc3f7", "#81c784", "#ffb74d"]

    for i, (split, color) in enumerate(zip(splits, colors)):
        dist = stats[split].get("class_distribution", {})
        counts = [dist.get(c, 0) for c in classes]
        ax.bar(x + i * width, counts, width, label=split.capitalize(), color=color, alpha=0.85)

    ax.set_xticks(x + width)
    ax.set_xticklabels(classes, rotation=25, ha="right", color="white")
    ax.tick_params(axis="y", colors="grey")
    ax.set_ylabel("Annotations", color="grey")
    ax.set_title("Class Distribution per Split", color="white", fontsize=13)
    ax.legend(facecolor="#21262d", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_color("#30363d")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())

    return fig


# ─── GradCAM ──────────────────────────────────────────────────────────────────

def gradcam_visualization(
    model_path: str,
    image_path: str,
    target_layer: str = None,
    save_path: str = None,
) -> Optional[np.ndarray]:
    """
    Generate GradCAM heatmap to show what the model focuses on.
    Requires: pip install grad-cam

    Args:
        model_path: Path to .pt weights
        image_path: Path to input image
        target_layer: Layer name (auto-detects last conv if None)
        save_path: Optional save path

    Returns:
        Heatmap overlay as numpy array (BGR)
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from ultralytics import YOLO
        import torch
    except ImportError:
        print("⚠️  pip install grad-cam")
        return None

    model = YOLO(model_path)
    pytorch_model = model.model

    # Auto-detect target layer
    if target_layer is None:
        target_layers = [pytorch_model.model[-2]]
    else:
        target_layers = [dict(pytorch_model.named_modules())[target_layer]]

    image = cv2.imread(image_path)
    rgb   = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (640, 640))
    input_tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0

    cam = GradCAM(model=pytorch_model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=input_tensor)[0]

    overlay = show_cam_on_image(resized / 255.0, grayscale_cam, use_rgb=True)
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)

    if save_path:
        cv2.imwrite(save_path, overlay_bgr)
        print(f"🔥 GradCAM saved: {save_path}")

    return overlay_bgr


# ─── Misc ─────────────────────────────────────────────────────────────────────

def draw_legend(image: np.ndarray, class_colors: dict) -> np.ndarray:
    """Overlay a small legend on the image."""
    annotated = image.copy()
    x, y = 10, image.shape[0] - 10 - len(class_colors) * 22

    for cls_name, color in class_colors.items():
        cv2.rectangle(annotated, (x, y), (x + 16, y + 16), color, -1)
        cv2.putText(annotated, cls_name, (x + 22, y + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 22

    return annotated


def resize_with_padding(image: np.ndarray, target: int = 640) -> np.ndarray:
    """Letterbox resize maintaining aspect ratio."""
    h, w = image.shape[:2]
    scale = target / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h))
    canvas = np.zeros((target, target, 3), dtype=np.uint8)
    y0 = (target - new_h) // 2
    x0 = (target - new_w) // 2
    canvas[y0:y0+new_h, x0:x0+new_w] = resized
    return canvas


def compute_iou(box1: list, box2: list) -> float:
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    xi1 = max(box1[0], box2[0])
    yi1 = max(box1[1], box2[1])
    xi2 = min(box1[2], box2[2])
    yi2 = min(box1[3], box2[3])

    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0
