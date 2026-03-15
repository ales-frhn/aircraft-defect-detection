"""
Inference module — run defect detection on images, videos or folders.

Usage:
    python src/inference.py --source path/to/image.jpg
    python src/inference.py --source path/to/folder/ --save
    python src/inference.py --source 0  # webcam
"""

import argparse
import sys
from pathlib import Path
from typing import Union

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    MODEL_PATH, CONFIDENCE_THRESHOLD, IOU_THRESHOLD,
    MAX_DETECTIONS, CLASS_NAMES, SEVERITY_THRESHOLDS,
    IMAGE_SIZE,
)


# ─── Severity ─────────────────────────────────────────────────────────────────

# Color palette per defect class (BGR for OpenCV)
CLASS_COLORS = {
    "crack":         (0,   50,  255),   # Red
    "corrosion":     (0,   165, 255),   # Orange
    "dent":          (0,   255, 255),   # Yellow
    "delamination":  (255, 0,   150),   # Magenta
    "impact_damage": (0,   0,   200),   # Dark red
    "scratch":       (200, 200, 0  ),   # Cyan-ish
}

SEVERITY_COLORS = {
    "critical": (0,   0,   255),
    "high":     (0,   100, 255),
    "medium":   (0,   200, 255),
    "low":      (0,   255, 100),
}


def get_severity(confidence: float) -> str:
    """Map confidence score to severity level."""
    if confidence >= SEVERITY_THRESHOLDS["critical"]:
        return "critical"
    elif confidence >= SEVERITY_THRESHOLDS["high"]:
        return "high"
    elif confidence >= SEVERITY_THRESHOLDS["medium"]:
        return "medium"
    return "low"


# ─── Detector ─────────────────────────────────────────────────────────────────

class AircraftDefectDetector:
    """
    Wraps YOLOv8 inference with aerospace-specific post-processing.
    """

    def __init__(
        self,
        model_path: str = str(MODEL_PATH),
        conf: float = CONFIDENCE_THRESHOLD,
        iou: float = IOU_THRESHOLD,
        device: str = "cpu",
    ):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.conf  = conf
        self.iou   = iou
        self.device = device
        self.class_names = CLASS_NAMES
        print(f"✅ Model loaded: {model_path}")

    # ── Predict ───────────────────────────────────────────────────

    def predict(
        self,
        source: Union[str, np.ndarray],
        save_dir: str = None,
    ) -> list[dict]:
        """
        Run inference on an image (path or numpy array).

        Returns list of detections:
            [{
                "class": "crack",
                "confidence": 0.91,
                "severity": "critical",
                "bbox": [x1, y1, x2, y2],  # pixels
                "bbox_norm": [cx, cy, w, h], # normalized YOLO format
            }]
        """
        results = self.model.predict(
            source,
            conf=self.conf,
            iou=self.iou,
            max_det=MAX_DETECTIONS,
            device=self.device,
            verbose=False,
        )

        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy, w, h   = box.xywhn[0].tolist()

                cls_name = (
                    self.class_names[cls_id]
                    if cls_id < len(self.class_names)
                    else f"class_{cls_id}"
                )

                detections.append({
                    "class":      cls_name,
                    "confidence": round(conf, 4),
                    "severity":   get_severity(conf),
                    "bbox":       [int(x1), int(y1), int(x2), int(y2)],
                    "bbox_norm":  [round(cx, 4), round(cy, 4),
                                   round(w, 4),  round(h, 4)],
                })

        return detections

    # ── Annotate ──────────────────────────────────────────────────

    def annotate(
        self,
        image: np.ndarray,
        detections: list[dict],
        show_severity: bool = True,
    ) -> np.ndarray:
        """
        Draw bounding boxes, labels and a severity badge on the image.

        Args:
            image: BGR numpy array
            detections: Output of predict()
            show_severity: Whether to show severity colour coding

        Returns:
            Annotated BGR numpy array
        """
        annotated = image.copy()
        h, w = annotated.shape[:2]

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cls_name   = det["class"]
            conf       = det["confidence"]
            severity   = det["severity"]

            # Choose color
            color = (
                SEVERITY_COLORS[severity]
                if show_severity
                else CLASS_COLORS.get(cls_name, (255, 255, 255))
            )

            # Bounding box
            thickness = 2 if severity == "low" else 3
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Label background
            label = f"{cls_name} {conf:.0%}"
            (lw, lh), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            label_y = max(y1 - 5, lh + 5)
            cv2.rectangle(
                annotated,
                (x1, label_y - lh - baseline - 2),
                (x1 + lw, label_y + baseline - 2),
                color, -1
            )
            cv2.putText(
                annotated, label,
                (x1, label_y - baseline),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
            )

        # Overlay: detection count + worst severity
        if detections:
            worst = max(detections, key=lambda d: d["confidence"])
            banner_color = SEVERITY_COLORS[worst["severity"]]
            cv2.rectangle(annotated, (0, 0), (w, 38), banner_color, -1)
            cv2.putText(
                annotated,
                f"  {len(detections)} defect(s) detected  |  "
                f"Worst: {worst['severity'].upper()} ({worst['class']})",
                (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
            )
        else:
            cv2.rectangle(annotated, (0, 0), (w, 38), (0, 180, 0), -1)
            cv2.putText(
                annotated, "  ✓ No defects detected",
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
            )

        return annotated

    # ── Report ────────────────────────────────────────────────────

    def generate_report(self, detections: list[dict], image_name: str = "") -> str:
        """Generate a plain-text inspection report."""
        lines = [
            "=" * 55,
            "  AIRCRAFT VISUAL INSPECTION REPORT",
            "=" * 55,
            f"  Image   : {image_name or 'N/A'}",
            f"  Model   : YOLOv8 Aircraft Defect Detector",
            f"  Defects : {len(detections)}",
            "-" * 55,
        ]

        if not detections:
            lines.append("  ✓ No structural defects detected.")
        else:
            for i, d in enumerate(detections, 1):
                lines.append(
                    f"  [{i}] {d['class'].upper():15s} | "
                    f"conf={d['confidence']:.0%} | "
                    f"severity={d['severity'].upper()}"
                )

        lines.append("=" * 55)
        return "\n".join(lines)


# ─── Batch / video ────────────────────────────────────────────────────────────

def process_folder(
    source_dir: str,
    model_path: str = str(MODEL_PATH),
    output_dir: str = "outputs",
    extensions: tuple = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"),
) -> list:
    """
    Run inference on all images in a folder.

    Returns:
        List of (image_path, detections) tuples
    """
    detector   = AircraftDefectDetector(model_path=model_path)
    source_dir = Path(source_dir)
    out_dir    = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = [p for p in source_dir.rglob("*") if p.suffix.lower() in extensions]
    print(f"🖼️  Processing {len(images)} images from {source_dir}...\n")

    all_results = []

    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  ⚠️  Could not read: {img_path.name}")
            continue

        detections = detector.predict(image)
        annotated  = detector.annotate(image, detections)
        report     = detector.generate_report(detections, img_path.name)

        # Save annotated image
        out_path = out_dir / f"annotated_{img_path.name}"
        cv2.imwrite(str(out_path), annotated)

        print(report)
        all_results.append((img_path, detections))

    print(f"\n✅ Results saved to: {out_dir}")
    return all_results


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Aircraft Defect Inference")
    p.add_argument("--source",  required=True, help="Image path, folder, or 0 for webcam")
    p.add_argument("--model",   default=str(MODEL_PATH), help="Path to .pt weights")
    p.add_argument("--conf",    type=float, default=CONFIDENCE_THRESHOLD)
    p.add_argument("--iou",     type=float, default=IOU_THRESHOLD)
    p.add_argument("--save",    action="store_true", help="Save annotated output")
    p.add_argument("--output",  default="outputs", help="Output directory")
    p.add_argument("--report",  action="store_true", help="Print inspection report")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    source = Path(args.source)

    if source.is_dir():
        process_folder(str(source), args.model, args.output)
    else:
        detector  = AircraftDefectDetector(args.model, args.conf, args.iou)
        image     = cv2.imread(str(source))
        detections = detector.predict(image)
        annotated  = detector.annotate(image, detections)

        if args.report:
            print(detector.generate_report(detections, source.name))

        if args.save:
            out = Path(args.output) / f"annotated_{source.name}"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), annotated)
            print(f"💾 Saved to {out}")
        else:
            cv2.imshow("Aircraft Defect Detection", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
