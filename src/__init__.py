"""
aircraft-defect-detection
~~~~~~~~~~~~~~~~~~~~~~~~~
Real-time structural defect detection on aircraft surfaces using YOLOv8.
"""

__version__ = "1.0.0"
__author__  = "Your Name"

from .inference import AircraftDefectDetector
from .config import CLASS_NAMES, CONFIDENCE_THRESHOLD

__all__ = ["AircraftDefectDetector", "CLASS_NAMES", "CONFIDENCE_THRESHOLD"]
