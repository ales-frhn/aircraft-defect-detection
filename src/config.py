"""
Central configuration for Aircraft Defect Detection project.
Modify these parameters to adapt to your dataset and hardware.
"""

from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).parent.parent
DATA_DIR    = ROOT_DIR / "data"
RAW_DIR     = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR  = ROOT_DIR / "models"
ASSETS_DIR  = ROOT_DIR / "assets"

# ─── Dataset ──────────────────────────────────────────────────────────────────
# Roboflow dataset info (aircraft damage detection)
ROBOFLOW_WORKSPACE = "defect-detection-pmykt"
ROBOFLOW_PROJECT   = "aircraft-damage-yaked"
ROBOFLOW_VERSION   = 1

DATASET_YAML = PROCESSED_DIR / "data.yaml"

# Class names
CLASS_NAMES = [
    "Crack",
    "Dent",
    "Missing rivet",
    "Paint-off",
]

NUM_CLASSES = len(CLASS_NAMES)

# ─── Model ────────────────────────────────────────────────────────────────────
MODEL_SIZE   = "yolov8m"          # n / s / m / l / x
PRETRAINED   = True               # Start from COCO weights
MODEL_PATH   = MODELS_DIR / "best.pt"

# ─── Training ─────────────────────────────────────────────────────────────────
EPOCHS       = 100
BATCH_SIZE   = 16
IMAGE_SIZE   = 640
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 5e-4
PATIENCE      = 20                # Early stopping

# Augmentation (Albumentations)
AUGMENTATION = True
AUG_FLIP_PROB      = 0.5
AUG_ROTATE_LIMIT   = 15
AUG_BRIGHTNESS_LIMIT = 0.2
AUG_CONTRAST_LIMIT   = 0.2

# ─── Inference ────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.15
IOU_THRESHOLD        = 0.45
MAX_DETECTIONS       = 50

# Severity thresholds (based on confidence score)
SEVERITY_THRESHOLDS = {
    "critical":  0.85,
    "high":      0.65,
    "medium":    0.45,
}

# ─── Evaluation ───────────────────────────────────────────────────────────────
METRICS = ["mAP50", "mAP50-95", "precision", "recall"]

# ─── Misc ─────────────────────────────────────────────────────────────────────
SEED         = 42
DEVICE       = "cuda"             # "cuda" | "cpu" | "mps" (Apple Silicon)
NUM_WORKERS  = 4
