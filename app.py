"""
Streamlit demo — Aircraft Defect Detection
Run: streamlit run app.py
"""

import io
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, "src")
from config import (
    CLASS_NAMES, CONFIDENCE_THRESHOLD, IOU_THRESHOLD,
    MODEL_PATH, SEVERITY_THRESHOLDS,
)

# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Aircraft Defect Detection",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;700&family=Inter:wght@300;400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main { background: #0a0e1a; }
    .block-container { padding: 2rem 3rem; }

    h1, h2, h3 {
        font-family: 'Rajdhani', sans-serif !important;
        letter-spacing: 0.05em;
    }

    .hero-title {
        font-family: 'Rajdhani', sans-serif;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00d4ff, #0066ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
        margin-bottom: 0;
    }

    .hero-sub {
        color: #8892a4;
        font-size: 0.95rem;
        font-weight: 300;
        margin-top: 0.3rem;
    }

    .metric-card {
        background: #111827;
        border: 1px solid #1e2d3d;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }

    .metric-val {
        font-family: 'Rajdhani', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #00d4ff;
    }

    .metric-label {
        font-size: 0.75rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .severity-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    .severity-critical { background: #7f1d1d; color: #fca5a5; }
    .severity-high     { background: #78350f; color: #fcd34d; }
    .severity-medium   { background: #1e3a5f; color: #93c5fd; }
    .severity-low      { background: #14532d; color: #86efac; }

    .detection-row {
        background: #111827;
        border-left: 3px solid #1e2d3d;
        border-radius: 6px;
        padding: 0.6rem 0.9rem;
        margin: 0.3rem 0;
        font-size: 0.88rem;
    }

    .stButton > button {
        background: linear-gradient(135deg, #0066ff, #00d4ff);
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'Rajdhani', sans-serif;
        font-weight: 600;
        letter-spacing: 0.05em;
        font-size: 1rem;
        padding: 0.5rem 2rem;
        width: 100%;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #0052cc, #00aadd);
    }

    div[data-testid="stSidebar"] {
        background: #060d1a;
        border-right: 1px solid #1e2d3d;
    }
</style>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.divider()

    conf_thresh = st.slider(
        "Confidence Threshold",
        min_value=0.1, max_value=0.95, value=CONFIDENCE_THRESHOLD, step=0.05,
        help="Minimum confidence to display a detection"
    )
    iou_thresh = st.slider(
        "IoU Threshold (NMS)",
        min_value=0.1, max_value=0.9, value=IOU_THRESHOLD, step=0.05,
        help="Non-Maximum Suppression threshold"
    )

    st.divider()
    st.markdown("### 🔍 Display")
    show_severity_colors = st.toggle("Color by Severity", value=True)
    show_confidence      = st.toggle("Show Confidence", value=True)
    show_report          = st.toggle("Show Inspection Report", value=True)

    st.divider()
    st.markdown("### 📦 Defect Classes")
    severity_colors_css = {
        "crack":         "#e74c3c",
        "corrosion":     "#e67e22",
        "dent":          "#f1c40f",
        "delamination":  "#9b59b6",
        "impact_damage": "#e74c3c",
        "scratch":       "#3498db",
    }
    for cls in CLASS_NAMES:
        color = severity_colors_css.get(cls, "#888")
        st.markdown(
            f'<span style="display:inline-block;width:10px;height:10px;'
            f'background:{color};border-radius:2px;margin-right:6px"></span>'
            f'<span style="font-size:0.85rem">{cls}</span>',
            unsafe_allow_html=True
        )

    st.divider()
    st.markdown(
        '<p style="color:#4b5563;font-size:0.75rem;text-align:center">'
        'YOLOv8 · PyTorch · OpenCV<br>© 2024 Aircraft Defect Detector</p>',
        unsafe_allow_html=True
    )


# ─── Header ───────────────────────────────────────────────────────────────────

col_title, col_badge = st.columns([4, 1])
with col_title:
    st.markdown(
        '<h1 class="hero-title">✈️ AIRCRAFT DEFECT DETECTION</h1>'
        '<p class="hero-sub">Computer Vision · YOLOv8 · Structural Inspection AI</p>',
        unsafe_allow_html=True
    )
with col_badge:
    st.markdown(
        '<div style="text-align:right;padding-top:1.2rem">'
        '<span style="background:#0d1f33;border:1px solid #0066ff;color:#00d4ff;'
        'padding:4px 12px;border-radius:20px;font-size:0.75rem;font-weight:600;'
        'letter-spacing:0.05em">LIVE DEMO</span></div>',
        unsafe_allow_html=True
    )

st.divider()


# ─── Upload ───────────────────────────────────────────────────────────────────

col_upload, col_info = st.columns([2, 1])

with col_upload:
    uploaded_file = st.file_uploader(
        "Upload an aircraft image",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        help="Upload a photo of an aircraft surface for automated defect detection"
    )

with col_info:
    st.markdown("""
    <div style='background:#0d1f33;border:1px solid #1e2d3d;border-radius:10px;padding:1rem;'>
    <p style='color:#8892a4;font-size:0.82rem;margin:0'>
    <b style='color:#00d4ff'>Detectable defects:</b><br>
    • Cracks & fractures<br>
    • Corrosion & oxidation<br>
    • Dents & deformations<br>
    • Delamination (composites)<br>
    • Impact damage<br>
    • Surface scratches
    </p>
    </div>
    """, unsafe_allow_html=True)


# ─── Inference ────────────────────────────────────────────────────────────────

@st.cache_resource
def load_detector(model_path: str, conf: float, iou: float):
    """Load detector (cached)."""
    try:
        from inference import AircraftDefectDetector
        return AircraftDefectDetector(model_path=model_path, conf=conf, iou=iou)
    except Exception as e:
        return None


def run_inference(image_np: np.ndarray, conf: float, iou: float):
    """Run detection on a BGR image array."""
    detector = load_detector(str(MODEL_PATH), conf, iou)

    if detector is None:
        # Demo mode: return mock detections when model is not available
        h, w = image_np.shape[:2]
        mock_detections = [
            {
                "class": "crack",
                "confidence": 0.91,
                "severity": "critical",
                "bbox": [int(w*0.2), int(h*0.3), int(w*0.45), int(h*0.55)],
                "bbox_norm": [0.32, 0.42, 0.25, 0.25],
            },
            {
                "class": "corrosion",
                "confidence": 0.74,
                "severity": "high",
                "bbox": [int(w*0.6), int(h*0.1), int(w*0.85), int(h*0.4)],
                "bbox_norm": [0.72, 0.25, 0.25, 0.30],
            },
        ]
        return mock_detections, True  # True = demo mode

    detections = detector.predict(image_np)
    return detections, False


def draw_boxes(image_np: np.ndarray, detections: list, show_sev: bool) -> np.ndarray:
    """Draw bounding boxes manually (fallback when model not loaded)."""
    annotated = image_np.copy()
    h, w = annotated.shape[:2]

    severity_bgr = {
        "critical": (0,   0,   230),
        "high":     (0,   120, 255),
        "medium":   (0,   200, 255),
        "low":      (0,   220, 100),
    }
    class_bgr = {
        "crack":         (50,  50,  255),
        "corrosion":     (30,  140, 255),
        "dent":          (0,   230, 230),
        "delamination":  (200, 50,  200),
        "impact_damage": (0,   30,  200),
        "scratch":       (200, 180, 30),
    }

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cls_name = det["class"]
        conf_val = det["confidence"]
        severity = det["severity"]

        color = severity_bgr[severity] if show_sev else class_bgr.get(cls_name, (255,255,255))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        label = f"{cls_name} {conf_val:.0%}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, y1-lh-8), (x1+lw+4, y1), color, -1)
        cv2.putText(annotated, label, (x1+2, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    if detections:
        worst = max(detections, key=lambda d: d["confidence"])
        bcolor = severity_bgr[worst["severity"]]
        cv2.rectangle(annotated, (0, 0), (w, 40), bcolor, -1)
        cv2.putText(annotated,
            f"  {len(detections)} defect(s) | Worst: {worst['severity'].upper()} ({worst['class']})",
            (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
    else:
        cv2.rectangle(annotated, (0, 0), (w, 40), (0, 160, 60), -1)
        cv2.putText(annotated, "  No defects detected",
            (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

    return annotated


# ─── Main ─────────────────────────────────────────────────────────────────────

if uploaded_file:
    # Load image
    pil_image = Image.open(uploaded_file).convert("RGB")
    image_np  = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    st.markdown("---")
    col_orig, col_result = st.columns(2)

    with col_orig:
        st.markdown("**📷 Original Image**")
        st.image(pil_image, use_column_width=True)

    with st.spinner("🔍 Analyzing structural integrity..."):
        start = time.time()
        detections, demo_mode = run_inference(image_np, conf_thresh, iou_thresh)
        elapsed = time.time() - start

    annotated_bgr = draw_boxes(image_np, detections, show_severity_colors)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    with col_result:
        st.markdown("**🎯 Detection Result**")
        st.image(annotated_rgb, use_column_width=True)

    if demo_mode:
        st.info("⚠️ Demo mode — model weights not found. Showing mock detections. "
                "Place your `best.pt` in the `models/` folder.")

    # ── Metrics ───────────────────────────────────────────────────
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)

    severity_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for d in detections:
        severity_counts[d["severity"]] += 1

    worst_severity = (
        max(detections, key=lambda d: d["confidence"])["severity"]
        if detections else "—"
    )
    avg_conf = (
        sum(d["confidence"] for d in detections) / len(detections)
        if detections else 0
    )

    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{len(detections)}</div>
            <div class="metric-label">Defects Found</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val" style="color:{'#ef4444' if worst_severity == 'critical' else '#00d4ff'}">
                {worst_severity.upper()}
            </div>
            <div class="metric-label">Worst Severity</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{avg_conf:.0%}</div>
            <div class="metric-label">Avg Confidence</div>
        </div>""", unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{elapsed*1000:.0f}ms</div>
            <div class="metric-label">Inference Time</div>
        </div>""", unsafe_allow_html=True)

    # ── Detection list ────────────────────────────────────────────
    if detections:
        st.markdown("#### 🔎 Detected Defects")
        for i, det in enumerate(detections, 1):
            sev = det["severity"]
            badge_class = f"severity-{sev}"
            st.markdown(
                f'<div class="detection-row">'
                f'<b>#{i}</b> &nbsp; <b>{det["class"].replace("_"," ").title()}</b>'
                f' &nbsp; <span class="severity-badge {badge_class}">{sev}</span>'
                f' &nbsp;&nbsp; confidence: <b>{det["confidence"]:.0%}</b>'
                f' &nbsp; bbox: {det["bbox"]}'
                f'</div>',
                unsafe_allow_html=True
            )

    # ── Inspection report ─────────────────────────────────────────
    if show_report:
        st.markdown("#### 📋 Inspection Report")
        report_lines = [
            "=" * 52,
            "  AIRCRAFT VISUAL INSPECTION REPORT",
            "=" * 52,
            f"  File     : {uploaded_file.name}",
            f"  Model    : YOLOv8 Aircraft Defect Detector",
            f"  Defects  : {len(detections)}",
            f"  Time     : {elapsed*1000:.1f} ms",
            "-" * 52,
        ]
        if not detections:
            report_lines.append("  ✓ No structural defects detected.")
        else:
            for i, d in enumerate(detections, 1):
                report_lines.append(
                    f"  [{i}] {d['class'].upper():15s} | "
                    f"conf={d['confidence']:.0%} | "
                    f"severity={d['severity'].upper()}"
                )
        report_lines.append("=" * 52)
        st.code("\n".join(report_lines), language="text")

    # ── Download ──────────────────────────────────────────────────
    st.markdown("---")
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        buf = io.BytesIO()
        Image.fromarray(annotated_rgb).save(buf, format="PNG")
        st.download_button(
            "⬇️ Download Annotated Image",
            data=buf.getvalue(),
            file_name=f"detection_{uploaded_file.name}",
            mime="image/png",
        )

else:
    # Empty state
    st.markdown("""
    <div style='text-align:center;padding:4rem 2rem;'>
        <div style='font-size:4rem;margin-bottom:1rem'>✈️</div>
        <h3 style='color:#374151;font-family:Rajdhani,sans-serif;letter-spacing:0.05em'>
            UPLOAD AN AIRCRAFT IMAGE TO BEGIN
        </h3>
        <p style='color:#4b5563;font-size:0.9rem'>
            Supports JPG, PNG, BMP, TIFF · Max 200MB
        </p>
    </div>
    """, unsafe_allow_html=True)
