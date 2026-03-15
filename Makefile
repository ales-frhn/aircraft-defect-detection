# ─────────────────────────────────────────────────────────────────────────────
#  Aircraft Defect Detection — Makefile
#  Usage: make <target>
# ─────────────────────────────────────────────────────────────────────────────

.PHONY: help install data train demo test lint docker clean

PYTHON     := python
PIP        := pip
MODEL_SIZE := yolov8s
EPOCHS     := 50
BATCH      := 16

# ── Default ───────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  ✈️  Aircraft Defect Detection"
	@echo " ────────────────────────────────────────"
	@echo "  make install      Install dependencies"
	@echo "  make data         Download dataset (needs ROBOFLOW_API_KEY)"
	@echo "  make train        Train YOLOv8 model"
	@echo "  make demo         Launch Streamlit demo"
	@echo "  make demo-synth   Run synthetic demo (no model needed)"
	@echo "  make test         Run unit tests"
	@echo "  make lint         Run flake8"
	@echo "  make docker       Build Docker image"
	@echo "  make clean        Remove generated files"
	@echo ""

# ── Install ───────────────────────────────────────────────────────────────────
install:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "✅ Dependencies installed"

# ── Data ──────────────────────────────────────────────────────────────────────
data:
	@if [ -z "$$ROBOFLOW_API_KEY" ]; then \
		echo "❌ Set ROBOFLOW_API_KEY first: export ROBOFLOW_API_KEY=your_key"; \
		exit 1; \
	fi
	$(PYTHON) scripts/download_data.py --api-key $$ROBOFLOW_API_KEY

# ── Train ─────────────────────────────────────────────────────────────────────
train:
	$(PYTHON) src/train.py --model $(MODEL_SIZE) --epochs $(EPOCHS) --batch $(BATCH)

train-fast:
	$(PYTHON) src/train.py --model yolov8n --epochs 20 --batch 8

train-full:
	$(PYTHON) src/train.py --model yolov8m --epochs 100 --batch 16 --validate

# ── Evaluate ──────────────────────────────────────────────────────────────────
eval:
	$(PYTHON) scripts/evaluate.py --split test

# ── Demo ──────────────────────────────────────────────────────────────────────
demo:
	streamlit run app.py

demo-synth:
	$(PYTHON) scripts/demo_synthetic.py --n 8 --save

# ── Tests ─────────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=html

# ── Lint ──────────────────────────────────────────────────────────────────────
lint:
	flake8 src/ tests/ scripts/ --max-line-length=100 --extend-ignore=E203,W503

# ── Docker ────────────────────────────────────────────────────────────────────
docker:
	docker build -t aircraft-defect-detection:latest .

docker-run:
	docker run -p 8501:8501 aircraft-defect-detection:latest

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache htmlcov coverage.xml
	@echo "✅ Cleaned"

clean-all: clean
	rm -rf runs/ models/*.pt
	@echo "✅ Deep clean done"
