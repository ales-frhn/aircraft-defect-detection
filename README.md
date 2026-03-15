# ✈️ Aircraft Defect Detection

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776ab?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00d4ff?style=for-the-badge&logo=pytorch&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Demo-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Real-time structural defect detection on aircraft surfaces using YOLOv8**

[🚀 Live Demo](#demo) · [📦 Installation](#installation) · [🏋️ Training](#training) · [📊 Results](#results)

</div>

---

## 🎯 Overview

This project implements an **automated visual inspection system** for aircraft structural defects using state-of-the-art object detection. The system can identify and localize 4 types of defects in real time, outputting severity assessments suitable for maintenance decision support.

> **Industry context:** Visual inspection accounts for ~80% of all aircraft maintenance checks. Automating it with computer vision reduces inspection time by orders of magnitude while maintaining or exceeding human accuracy.

### 🔍 Detectable Defects

| Class | Description | Severity Impact |
|---|---|---|
| `Crack` | Structural fractures in metal/composite | ⚠️ Critical |
| `Dent` | Impact deformations on fuselage/wings | 🟠 Medium-High |
| `Missing rivet` | Missing fasteners on aircraft panels | 🔴 High |
| `Paint-off` | Surface paint degradation/peeling | 🟡 Low-Medium |

---

## 🏗️ Architecture

```
aircraft-defect-detection/
├── src/
│   ├── config.py        # Central configuration (paths, hyperparams)
│   ├── dataset.py       # Roboflow download, split, augmentation
│   ├── train.py         # YOLOv8 fine-tuning pipeline
│   ├── inference.py     # AircraftDefectDetector class + batch processing
│   └── utils.py         # Metrics plots, GradCAM, helpers
├── scripts/
│   ├── download_data.py # One-command dataset setup
│   ├── evaluate.py      # Full evaluation + GradCAM samples
│   └── demo_synthetic.py # Synthetic demo (no model needed)
├── notebooks/
│   └── exploration.ipynb # EDA, training analysis, predictions
├── tests/               # Unit tests (26 passing)
├── models/              # Saved .pt weights (git-ignored)
├── data/                # Raw + processed datasets (git-ignored)
├── assets/              # Training curves, demo images
├── app.py               # Streamlit demo application
├── Dockerfile           # Containerized deployment
└── requirements.txt
```

**Model:** YOLOv8n fine-tuned on [Aircraft Damage Detection (Roboflow)](https://universe.roboflow.com/defect-detection-pmykt/aircraft-damage-yaked)
**Backbone:** CSPDarknet + C2f modules
**Head:** Decoupled detection head with DFL loss
**Dataset:** 4,100 images · 4 classes · YOLOv8 format

---

## 📊 Results <a name="results"></a>

> *Metrics obtained after 30 epochs on the held-out validation set — trained on CPU (Intel Core i5-1135G7).*

| Metric | Score |
|---|---|
| **mAP@50** | **0.405** |
| **mAP@50-95** | **0.194** |
| Precision | 0.760 |
| Recall | 0.389 |
| Inference (CPU) | ~106 ms/image |
| Training time | ~7.9h (CPU) |

### Per-class Results

| Class | mAP@50 | Notes |
|---|---|---|
| **Paint-off** | 0.679 | ✅ Best detected class |
| **Dent** | 0.673 | ✅ Well detected |
| **Crack** | 0.265 | ⚠️ Improvable with more data |
| **Missing rivet** | ~0.001 | ❌ Underrepresented (7 instances only) |

> 💡 **Note:** The Missing rivet class has near-zero performance due to only 7 annotated instances in the dataset. Collecting more annotated samples would significantly improve detection for this class.

---

## 🚀 Installation <a name="installation"></a>

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/aircraft-defect-detection
cd aircraft-defect-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

---

## 📥 Dataset Setup

This project uses the [Aircraft Damage Computer Vision Dataset](https://universe.roboflow.com/defect-detection-pmykt/aircraft-damage-yaked) from Roboflow Universe (annotated in YOLOv8 format).

```bash
# Set your Roboflow API key (free at roboflow.com)
export ROBOFLOW_API_KEY=your_api_key_here  # Windows: $env:ROBOFLOW_API_KEY="your_key"

# Download and prepare dataset
python scripts/download_data.py
```

Dataset stats:
```
[TRAIN]  ~3,300 images
[VAL]      ~495 images · 837 annotations
[TEST]     ~250 images
```

---

## 🏋️ Training <a name="training"></a>

```bash
# Quick start — CPU friendly (~8h)
python src/train.py --model yolov8n --epochs 30 --batch 8 --imgsz 480

# Better quality — if you have a GPU (~1h)
python src/train.py --model yolov8s --epochs 50 --batch 16 --imgsz 640

# Resume interrupted training
python src/train.py --resume
```

Training runs are saved to `runs/detect/aircraft_defect/`.
The best checkpoint is automatically copied to `models/best.pt`.

### Key training choices

- **YOLOv8n** — lightweight, optimized for CPU inference
- **AdamW + Cosine LR** — stable convergence, avoids sharp minima
- **Mosaic + MixUp augmentation** — critical for small defect detection
- **CLAHE preprocessing** — improves contrast on worn/dirty surfaces
- **Early stopping (patience=20)** — avoids overfitting

---

## 🔍 Inference

```python
from src.inference import AircraftDefectDetector

detector = AircraftDefectDetector(
    model_path="models/best.pt",
    conf=0.15,  # Lower threshold recommended for CPU-trained model
    iou=0.45,
)

detections = detector.predict("path/to/aircraft_image.jpg")
# [{"class": "Dent", "confidence": 0.72, "severity": "high", "bbox": [...]}]

annotated = detector.annotate(image, detections)
print(detector.generate_report(detections, "wing_section_A"))
```

**Batch processing:**
```bash
python src/inference.py --source data/raw/test/images/ --save --report
```

---

## 🖥️ Demo App <a name="demo"></a>

```bash
streamlit run app.py
```

Features:
- 📤 Drag & drop image upload
- 🎛️ Live confidence / IoU threshold sliders
- 🎨 Severity color coding (Critical → High → Medium → Low)
- 📋 Auto-generated inspection report
- ⬇️ Download annotated result

> 💡 **Tip:** Lower the confidence threshold to ~0.20 for best results with this model.

![Demo Screenshot](assets/demo_screenshot.png)

---

## 🧪 Tests

```bash
# Run all unit tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src --cov-report=term-missing
```

26 tests passing ✅

---

## 🐳 Docker

```bash
docker build -t aircraft-defect-detection .
docker run -p 8501:8501 aircraft-defect-detection
```

---

## 🛣️ Roadmap

- [x] YOLOv8n training pipeline
- [x] Streamlit demo
- [x] Severity scoring (Critical / High / Medium / Low)
- [x] Unit tests (26 passing)
- [x] Docker containerization
- [x] Synthetic demo (no model needed)
- [ ] Retrain with more Missing rivet samples
- [ ] GPU training for better accuracy
- [ ] ONNX edge deployment
- [ ] REST API (FastAPI)
- [ ] HuggingFace Spaces deployment
- [ ] Instance segmentation (YOLOv8-seg)

---

## 🧠 Technical Notes

**Why YOLOv8 over Faster R-CNN?**
Real-time inspection requires fast inference. YOLOv8's single-stage architecture delivers ~106ms/image on CPU at comparable accuracy to two-stage detectors on our defect scale.

**Handling class imbalance:**
Paint-off and Dent are heavily overrepresented vs Missing rivet (342 vs 7 instances). This explains the performance gap between classes. Future work: data collection or synthetic augmentation for underrepresented classes.

**CPU vs GPU training:**
Training on CPU (i5-1135G7) took 7.9h for 30 epochs. A GPU would reduce this to ~20 minutes and allow more epochs, likely pushing mAP@50 above 0.6.

---

## 📚 References

- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com)
- [Aircraft Damage Dataset — Roboflow Universe](https://universe.roboflow.com/defect-detection-pmykt/aircraft-damage-yaked)
- [Glenn Jocher et al. — YOLOv8 (2023)](https://github.com/ultralytics/ultralytics)
- [Albumentations Augmentation Library](https://albumentations.ai)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
<sub>Built in one night · Computer Vision · Aéronautique · YOLOv8n · CPU Training</sub>
</div>