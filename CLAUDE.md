# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**PlateTruth** is a license plate/cloned vehicle detection system that uses contrastive learning with a ResNet-based feature extractor. The system compares vehicle images by cosine similarity to determine if they belong to the same vehicle (same license plate).

### Core Architecture

```
Training Pipeline (PyTorch)           →    Inference Pipeline (ONNX)
────────────────────────────────────────────────────────────────────
data/raw/{plate_id}/images.jpg      →    models/export/platetruth.onnx
         ↓                                    ↓
prepare_data.py (80/10/10 split)    →    ONNXInferencer (CPU/GPU)
         ↓                                    ↓
PlateDataset (pair generation)      →    FastAPI / inference_onnx.py
         ↓                                    ↓
PlateEncoder (ResNet18/34/50)       →    Feature: 512-dim vector
         ↓                                    ↓
ContrastiveLoss (margin=0.5)        →    Similarity: cosine(a,b)
         ↓                                    ↓
best_model.pth (~247MB)             →    Threshold: 0.85
```

**Key architectural decisions:**
- **Training**: Uses PyTorch with ResNet backbone pretrained on ImageNet
- **Inference**: Exports to ONNX for production deployment (faster, no torch dependency)
- **Pair generation**: Dynamic positive/negative pair creation in `PlateDataset` (no pre-computed pairs)
- **Data split**: By `plate_id` folder, not by image — ensures no data leakage across splits

## Development Commands

### Package Management (uv)

```bash
# Install all dependencies
uv sync

# Install with extras (dev, export, etc.)
uv sync --extra dev
uv sync --extra export
```

### Data Preparation

```bash
# Split data into train/val/test (80/10/10) by plate_id
python prepare_data.py --raw-dir data/raw --output-dir data/processed
```

### Training

```bash
# Train from scratch (ignores existing checkpoints)
python train.py --no-resume --epochs 50 --batch-size 8 --lr 1e-4

# Resume training from checkpoint (default behavior)
python train.py
```

Training automatically:
- Saves best model to `models/best_model.pth` (by val_loss)
- Saves periodic checkpoints to `models/checkpoints/` every `SAVE_INTERVAL` epochs (default: 2)

### Evaluation

```bash
# Evaluate on test set
python eval.py --data-dir data/processed/test --threshold 0.85
```

### Model Export (ONNX)

```bash
# Export PyTorch model to ONNX
python export_onnx.py --model-path models/best_model.pth --output models/export/platetruth.onnx
```

### Inference

```bash
# PyTorch inference (requires best_model.pth)
python inference_test.py img1.jpg img2.jpg

# ONNX inference (requires platetruth.onnx)
python inference_onnx.py models/export/platetruth.onnx img1.jpg img2.jpg --threshold 0.85
```

### API Server

```bash
# Start FastAPI with ONNX model
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

API endpoints:
- `GET /api/v1/health` - Health check with model info
- `POST /api/v1/extract` - Extract features from single image
- `POST /api/v1/compare` - Compare two images
- `POST /api/v1/batch-compare` - Batch comparison

### Testing & Linting

```bash
# Run tests
pytest tests/

# Code formatting
black .

# Linting
ruff check .
```

### Docker

```bash
# Build and run
docker build -t platetruth-onnx .
docker run -p 8000:8000 platetruth-onnx

# Or use docker-compose
docker-compose up
```

## Configuration

All configuration is centralized in `src/config.py`:

```python
MODEL_NAME = "resnet34"        # ResNet variant: resnet18/34/50
FEATURE_DIM = 512              # Output feature dimension
IMAGE_SIZE = (224, 224)        # Input image size
BATCH_SIZE = 8                 # Training batch size
NUM_EPOCHS = 50                # Training epochs
LEARNING_RATE = 1e-4           # Initial learning rate
MARGIN = 0.5                   # Contrastive loss margin
SIMILARITY_THRESHOLD = 0.85    # Decision threshold for similarity
SEED = 42                      # Random seed for reproducibility
```

## Data Organization

```
data/raw/
├── plate_id_001/
│   ├── image1.jpg
│   └── image2.jpg
└── plate_id_002/
    └── image3.jpg
```

**Important**: Images are grouped by `plate_id` folder. `prepare_data.py` splits by these folders, not individual images, to prevent the same vehicle appearing in both train and test sets.

## Code Organization

### Core ML Components (`src/`)

- `model.py`: `PlateEncoder` (ResNet + feature head) and `ContrastiveLoss`
- `dataset.py`: `PlateDataset` — dynamic positive/negative pair generation
- `trainer.py`: `Trainer` class with parallel batch inference
- `inferencer.py`: PyTorch inference wrapper
- `onnx_inferencer.py`: ONNX Runtime inference wrapper
- `transforms.py`: Image preprocessing and augmentation pipeline
- `export.py`: PyTorch → ONNX export utilities

### API Layer (`api/`)

- `main.py`: FastAPI app with lifespan management (model loading on startup)
- `routes.py`: API endpoint implementations
- `schemas.py`: Pydantic request/response models
- `static/index.html`: Simple web UI for testing

### Entry Points

- `train.py`: Training CLI entry point
- `eval.py`: Evaluation CLI entry point
- `prepare_data.py`: Data splitting CLI entry point
- `inference_test.py`: PyTorch inference demo
- `inference_onnx.py`: ONNX inference demo
- `export_onnx.py`: Model export CLI entry point

## Author Information

- **Name**: noimank (康康)
- **Email**: noimank@163.com
