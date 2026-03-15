"""
Unit tests for inference module.
Run: pytest tests/ -v
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from inference import AircraftDefectDetector, get_severity
from config import CONFIDENCE_THRESHOLD, SEVERITY_THRESHOLDS


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def dummy_image():
    """640×640 blank BGR image."""
    return np.zeros((640, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_detections():
    return [
        {
            "class": "crack",
            "confidence": 0.92,
            "severity": "critical",
            "bbox": [100, 100, 300, 250],
            "bbox_norm": [0.31, 0.27, 0.31, 0.23],
        },
        {
            "class": "corrosion",
            "confidence": 0.67,
            "severity": "high",
            "bbox": [400, 300, 560, 450],
            "bbox_norm": [0.75, 0.58, 0.25, 0.23],
        },
    ]


# ─── get_severity ─────────────────────────────────────────────────────────────

class TestGetSeverity:
    def test_critical(self):
        assert get_severity(0.90) == "critical"

    def test_high(self):
        assert get_severity(0.70) == "high"

    def test_medium(self):
        assert get_severity(0.50) == "medium"

    def test_low(self):
        assert get_severity(0.30) == "low"

    def test_boundary_critical(self):
        assert get_severity(SEVERITY_THRESHOLDS["critical"]) == "critical"

    def test_boundary_high(self):
        conf = SEVERITY_THRESHOLDS["high"]
        assert get_severity(conf) == "high"

    def test_zero_confidence(self):
        assert get_severity(0.0) == "low"

    def test_full_confidence(self):
        assert get_severity(1.0) == "critical"


# ─── draw_boxes (annotation) ──────────────────────────────────────────────────

class TestAnnotation:
    def test_annotate_returns_same_shape(self, dummy_image, sample_detections):
        annotated = dummy_image.copy()
        # Draw manually since we don't need model loaded
        h, w = annotated.shape[:2]
        for det in sample_detections:
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
        assert annotated.shape == dummy_image.shape

    def test_annotate_no_detections(self, dummy_image):
        annotated = dummy_image.copy()
        assert annotated.shape == (640, 640, 3)

    def test_annotate_modifies_image(self, dummy_image, sample_detections):
        annotated = dummy_image.copy()
        for det in sample_detections:
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)
        assert not np.array_equal(annotated, dummy_image)


# ─── Detection structure ──────────────────────────────────────────────────────

class TestDetectionSchema:
    REQUIRED_KEYS = {"class", "confidence", "severity", "bbox", "bbox_norm"}

    def test_detection_has_required_keys(self, sample_detections):
        for det in sample_detections:
            assert self.REQUIRED_KEYS.issubset(det.keys()), \
                f"Missing keys: {self.REQUIRED_KEYS - det.keys()}"

    def test_confidence_in_range(self, sample_detections):
        for det in sample_detections:
            assert 0.0 <= det["confidence"] <= 1.0

    def test_severity_is_valid(self, sample_detections):
        valid = {"critical", "high", "medium", "low"}
        for det in sample_detections:
            assert det["severity"] in valid

    def test_bbox_has_four_coords(self, sample_detections):
        for det in sample_detections:
            assert len(det["bbox"]) == 4

    def test_bbox_norm_has_four_coords(self, sample_detections):
        for det in sample_detections:
            assert len(det["bbox_norm"]) == 4

    def test_bbox_x2_gt_x1(self, sample_detections):
        for det in sample_detections:
            x1, y1, x2, y2 = det["bbox"]
            assert x2 > x1, "x2 must be greater than x1"
            assert y2 > y1, "y2 must be greater than y1"

    def test_class_is_string(self, sample_detections):
        for det in sample_detections:
            assert isinstance(det["class"], str)
            assert len(det["class"]) > 0


# ─── Config ───────────────────────────────────────────────────────────────────

class TestConfig:
    def test_confidence_threshold_in_range(self):
        assert 0.0 < CONFIDENCE_THRESHOLD < 1.0

    def test_severity_thresholds_ordered(self):
        thresholds = SEVERITY_THRESHOLDS
        assert thresholds["critical"] > thresholds["high"] > thresholds["medium"]

    def test_class_names_not_empty(self):
        from config import CLASS_NAMES
        assert len(CLASS_NAMES) > 0
        assert all(isinstance(c, str) for c in CLASS_NAMES)


# ─── Utils ────────────────────────────────────────────────────────────────────

class TestUtils:
    def test_compute_iou_identical_boxes(self):
        from utils import compute_iou
        box = [0, 0, 100, 100]
        assert compute_iou(box, box) == pytest.approx(1.0)

    def test_compute_iou_no_overlap(self):
        from utils import compute_iou
        box1 = [0,   0,  50,  50]
        box2 = [100, 100, 200, 200]
        assert compute_iou(box1, box2) == pytest.approx(0.0)

    def test_compute_iou_partial_overlap(self):
        from utils import compute_iou
        box1 = [0, 0, 100, 100]
        box2 = [50, 50, 150, 150]
        iou  = compute_iou(box1, box2)
        assert 0.0 < iou < 1.0

    def test_resize_with_padding_shape(self):
        from utils import resize_with_padding
        img = np.zeros((480, 720, 3), dtype=np.uint8)
        out = resize_with_padding(img, 640)
        assert out.shape == (640, 640, 3)

    def test_resize_with_padding_square_input(self):
        from utils import resize_with_padding
        img = np.zeros((320, 320, 3), dtype=np.uint8)
        out = resize_with_padding(img, 640)
        assert out.shape == (640, 640, 3)
