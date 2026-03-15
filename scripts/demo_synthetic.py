"""
Quick demo using synthetic images — no dataset or trained model required.
Generates realistic-looking aircraft surface images with simulated defects,
then runs inference in DEMO MODE (mock detections).

Usage:
    python scripts/demo_synthetic.py
    python scripts/demo_synthetic.py --n 12 --save
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from config import CLASS_NAMES
from inference import get_severity

# ─── Synthetic image generation ───────────────────────────────────────────────

DEFECT_COLORS = {
    "crack":         (50,  50,  40),
    "corrosion":     (30,  80,  120),
    "dent":          (140, 140, 130),
    "delamination":  (160, 140, 100),
    "impact_damage": (30,  30,  25),
    "scratch":       (80,  80,  75),
}


def generate_aircraft_surface(size: int = 640) -> np.ndarray:
    """
    Procedurally generate a realistic aircraft panel surface texture
    (brushed aluminum / composite).
    """
    # Base: grey brushed aluminum
    base = np.ones((size, size, 3), dtype=np.uint8) * 180

    # Add directional brushing noise
    noise = np.random.normal(0, 8, (size, size)).astype(np.int16)
    noise = cv2.GaussianBlur(noise.astype(np.float32), (1, 21), 0)
    base = np.clip(base.astype(np.int16) + noise[..., np.newaxis], 0, 255).astype(np.uint8)

    # Add subtle rivet holes
    for _ in range(random.randint(4, 10)):
        cx, cy = random.randint(30, size-30), random.randint(30, size-30)
        cv2.circle(base, (cx, cy), random.randint(4, 8), (100, 100, 95), -1)
        cv2.circle(base, (cx, cy), random.randint(4, 8), (200, 200, 195), 1)

    # Panel edges
    cv2.rectangle(base, (0, 0), (size-1, size-1), (160, 160, 155), 3)

    # Convert to BGR
    return cv2.cvtColor(base, cv2.COLOR_GRAY2BGR) if len(base.shape) == 2 else base


def add_crack(img: np.ndarray) -> tuple:
    """Draw a crack and return its bbox."""
    h, w = img.shape[:2]
    x1 = random.randint(50, w - 150)
    y1 = random.randint(50, h - 100)
    length = random.randint(60, 160)
    angle  = random.uniform(-30, 30)

    pts = [(x1, y1)]
    for i in range(1, random.randint(5, 10)):
        dx = int(length / 8 * np.cos(np.radians(angle + random.uniform(-15, 15))))
        dy = int(length / 8 * np.sin(np.radians(angle + random.uniform(-10, 10))))
        pts.append((pts[-1][0] + dx, pts[-1][1] + dy))

    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i+1], (20, 18, 15), random.randint(1, 3))
        # Hairline shadow
        cv2.line(img, (pts[i][0]+1, pts[i][1]+1),
                 (pts[i+1][0]+1, pts[i+1][1]+1), (80, 78, 75), 1)

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs)-5, min(ys)-5, max(xs)+5, max(ys)+5)


def add_corrosion(img: np.ndarray) -> tuple:
    """Draw a corrosion patch."""
    h, w = img.shape[:2]
    cx, cy = random.randint(80, w-80), random.randint(80, h-80)
    rx, ry = random.randint(25, 70), random.randint(20, 55)

    mask = np.zeros_like(img)
    cv2.ellipse(mask, (cx, cy), (rx, ry), random.uniform(0, 360), 0, 360,
                (255, 255, 255), -1)
    mask = cv2.GaussianBlur(mask, (21, 21), 0)

    rust_color = np.array([
        random.randint(20, 60),   # B
        random.randint(60, 100),  # G
        random.randint(120, 180), # R
    ], dtype=np.float32)

    rust = np.full_like(img, rust_color.astype(np.uint8))
    rust_noise = np.random.randint(-20, 20, img.shape).astype(np.int16)
    rust = np.clip(rust.astype(np.int16) + rust_noise, 0, 255).astype(np.uint8)

    alpha = mask.astype(np.float32) / 255.0
    img[:] = (img * (1 - alpha) + rust * alpha).astype(np.uint8)

    return (cx - rx - 5, cy - ry - 5, cx + rx + 5, cy + ry + 5)


def add_dent(img: np.ndarray) -> tuple:
    """Draw a dent (shadow ellipse)."""
    h, w = img.shape[:2]
    cx, cy = random.randint(80, w-80), random.randint(80, h-80)
    rx, ry = random.randint(20, 60), random.randint(15, 45)

    overlay = img.copy()
    cv2.ellipse(overlay, (cx, cy), (rx, ry), random.uniform(0, 360), 0, 360,
                (100, 100, 95), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    # Highlight edge
    cv2.ellipse(img, (cx-2, cy-2), (rx, ry), 0, 200, 340, (220, 220, 215), 1)

    return (cx - rx - 4, cy - ry - 4, cx + rx + 4, cy + ry + 4)


def add_scratch(img: np.ndarray) -> tuple:
    """Draw a scratch."""
    h, w = img.shape[:2]
    x1, y1 = random.randint(40, w-100), random.randint(40, h-40)
    length = random.randint(50, 200)
    angle  = random.uniform(0, 360)
    x2 = int(x1 + length * np.cos(np.radians(angle)))
    y2 = int(y1 + length * np.sin(np.radians(angle)))
    x2 = max(0, min(x2, w-1))
    y2 = max(0, min(y2, h-1))

    cv2.line(img, (x1, y1), (x2, y2), (60, 58, 55), 1)
    cv2.line(img, (x1+1, y1), (x2+1, y2), (210, 210, 205), 1)

    return (min(x1, x2)-3, min(y1, y2)-3, max(x1, x2)+3, max(y1, y2)+3)


DEFECT_GENERATORS = {
    "crack":        add_crack,
    "corrosion":    add_corrosion,
    "dent":         add_dent,
    "scratch":      add_scratch,
}


def generate_sample(num_defects: int = None) -> tuple:
    """
    Generate one synthetic aircraft panel image with random defects.

    Returns:
        (image_bgr, list_of_detections)
    """
    img = generate_aircraft_surface(640)

    n = num_defects if num_defects else random.randint(0, 3)
    defect_types = random.choices(list(DEFECT_GENERATORS.keys()), k=n)

    detections = []
    for defect_type in defect_types:
        try:
            x1, y1, x2, y2 = DEFECT_GENERATORS[defect_type](img)
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(639, x2); y2 = min(639, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            conf = round(random.uniform(0.48, 0.97), 3)
            detections.append({
                "class":      defect_type,
                "confidence": conf,
                "severity":   get_severity(conf),
                "bbox":       [x1, y1, x2, y2],
                "bbox_norm":  [
                    round((x1+x2)/(2*640), 4),
                    round((y1+y2)/(2*640), 4),
                    round((x2-x1)/640, 4),
                    round((y2-y1)/640, 4),
                ],
            })
        except Exception:
            pass

    return img, detections


def annotate(image: np.ndarray, detections: list) -> np.ndarray:
    """Draw bounding boxes + severity banner."""
    annotated = image.copy()
    h, w = annotated.shape[:2]

    sev_colors = {
        "critical": (0, 0, 230),
        "high":     (0, 120, 255),
        "medium":   (0, 200, 255),
        "low":      (0, 220, 100),
    }

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = sev_colors[det["severity"]]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{det['class']} {det['confidence']:.0%}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.rectangle(annotated, (x1, y1-lh-6), (x1+lw+4, y1), color, -1)
        cv2.putText(annotated, label, (x1+2, y1-3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 1)

    if detections:
        worst = max(detections, key=lambda d: d["confidence"])
        bcolor = sev_colors[worst["severity"]]
        cv2.rectangle(annotated, (0,0), (w, 36), bcolor, -1)
        cv2.putText(annotated,
            f"  {len(detections)} defect(s) | Worst: {worst['severity'].upper()} ({worst['class']})",
            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    else:
        cv2.rectangle(annotated, (0,0), (w,36), (0,160,60), -1)
        cv2.putText(annotated, "  No defects detected",
            (8,24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    return annotated


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(n: int, save: bool, output_dir: str):
    import matplotlib.pyplot as plt

    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flat if rows > 1 else [axes] if cols == 1 else axes.flat

    out_dir = Path(output_dir)
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)

    for i, ax in enumerate(axes):
        if i >= n:
            ax.axis("off")
            continue

        img, detections = generate_sample()
        annotated = annotate(img, detections)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        ax.imshow(annotated_rgb)
        ax.set_title(
            f"Sample {i+1} · {len(detections)} defect(s)",
            fontsize=8, color="#8b949e"
        )
        ax.axis("off")

        if save:
            cv2.imwrite(str(out_dir / f"synthetic_{i+1:02d}.jpg"), annotated)

        # Print report
        print(f"\nSample {i+1}:")
        for det in detections:
            print(f"  [{det['severity'].upper():8s}] {det['class']:15s} conf={det['confidence']:.0%}")

    fig.suptitle(
        "✈️  Aircraft Defect Detection — Synthetic Demo",
        fontsize=14, color="white"
    )
    fig.patch.set_facecolor("#0d1117")
    plt.tight_layout()

    if save:
        fig_path = out_dir / "demo_grid.png"
        plt.savefig(str(fig_path), dpi=130, bbox_inches="tight",
                    facecolor="#0d1117")
        print(f"\n✅ Grid saved to: {fig_path}")

    plt.show()
    print("\n🚀 Demo complete. Run `streamlit run app.py` for the interactive demo.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Synthetic demo — no model needed")
    p.add_argument("--n",      type=int, default=8,       help="Number of samples")
    p.add_argument("--save",   action="store_true",        help="Save images")
    p.add_argument("--output", default="assets/synthetic", help="Output folder")
    args = p.parse_args()
    main(args.n, args.save, args.output)
