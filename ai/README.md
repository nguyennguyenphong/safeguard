# SafeGuard AI — Image Authentication & Deepfake Detection

A production-grade deep learning system for detecting deepfake and manipulated images using a **4-branch multi-modal fusion architecture**. The system combines forensic image analysis, frequency-domain features, and vision transformers to achieve state-of-the-art detection performance.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Model Architecture](#model-architecture)
3. [Project Structure](#project-structure)
4. [AI Module Documentation](#ai-module-documentation)
5. [FastAPI Module Documentation](#fastapi-module-documentation)
6. [System Architecture](#system-architecture)
7. [Prerequisites](#prerequisites)
8. [Installation Guide](#installation-guide)
9. [Getting Started](#getting-started)
10. [Usage Instructions](#usage-instructions)
11. [Deployment](#deployment)
12. [Troubleshooting](#troubleshooting)
13. [Contributing](#contributing)
14. [License](#license)

---

## Project Overview

SafeGuard AI is an end-to-end solution for image authentication, targeting **deepfake detection**, **photoshop forgery**, and **AI-generated image identification**. The system processes each image through four specialized neural network branches, then fuses their outputs using cross-branch attention to produce a final real/fake verdict.

### Key Features

- **4-Branch Fusion Model**: EfficientNet-B2 (RGB) + EfficientNet-B2 (ELA) + Swin Transformer-Tiny + SRM-Noise CNN
- **Cross-Branch Attention Fusion**: Learnable inter-branch attention instead of simple concatenation
- **5-Dataset Support**: Celeb-DF, FaceForensics++, DFDC, PS-Battles, GenImage
- **Forensic Analysis**: Error Level Analysis (ELA) + SRM noise residual extraction
- **Production Training**: Mixed-precision (AMP), gradient accumulation, MixUp, early stopping
- **Structured JSON Logging**: Per-epoch metrics saved as JSON for easy visualization
- **REST API**: FastAPI backend for real-time inference with TTA support
- **Docker Support**: Containerized deployment for cloud platforms

---

## Model Architecture

The core model combines four independent branches, each extracting a different type of evidence from the input image.

```
Input Image
     │
     ├──────────────────────────────────────────────────────┐
     │                                                      │
     ▼                                                      ▼
[ELA Preprocessing]                               [SRM Filter Bank]
(JPEG re-encoding diff)                           (30 forensic filters)
     │                                                      │
     ▼                                                      ▼
┌─────────────────────┐   ┌─────────────────────┐   ┌─────────────────────┐   ┌─────────────────────┐
│  EfficientNet-B2    │   │  EfficientNet-B2    │   │  Swin Transformer   │   │   SRM-Noise CNN     │
│  (RGB Image)        │   │  (ELA Image)        │   │  Tiny               │   │   (30-ch Forensic)  │
│                     │   │                     │   │                     │   │                     │
│  Local texture &    │   │  JPEG compression   │   │  Global patterns &  │   │  Statistical noise  │
│  content features   │   │  artifact features  │   │  long-range deps    │   │  residual features  │
└────────┬────────────┘   └────────┬────────────┘   └────────┬────────────┘   └────────┬────────────┘
         │  (B, 256)               │  (B, 256)               │  (B, 256)               │  (B, 256)
         └────────────────────────┴─────────────────────────┴─────────────────────────┘
                                                   │
                                                   ▼
                                   ┌───────────────────────────────┐
                                   │  Cross-Branch Attention Fusion │
                                   │  Multi-head Self-Attention     │
                                   │  Learnable branch weights      │
                                   │  (4 × 256) → (B, 512)         │
                                   └───────────────┬───────────────┘
                                                   │
                                                   ▼
                                   ┌───────────────────────────────┐
                                   │       MLP Classifier           │
                                   │   512 → 256 → 2 (real/fake)   │
                                   └───────────────┬───────────────┘
                                                   │
                                                   ▼
                                          REAL  │  FAKE
                                         (prob) │ (prob)
```

### Branch Details

| Branch | Input | Backbone | Output Dim | Detects |
|--------|-------|----------|-----------|---------|
| EfficientNet-B2 (RGB) | (B, 3, 224, 224) | EfficientNet-B2 | 256 | Local texture, blending boundaries |
| EfficientNet-B2 (ELA) | (B, 3, 224, 224) | EfficientNet-B2 | 256 | JPEG re-compression artifacts |
| Swin Transformer-Tiny | (B, 3, 224, 224) | Swin-T | 256 | Global inconsistencies, lighting |
| SRM-Noise CNN | (B, 30, 224, 224) | Custom ResNet-style | 256 | Forensic noise statistics |

### Fusion: Cross-Branch Attention

Instead of a simple concatenation, the four feature vectors are treated as a sequence and processed by **multi-head self-attention**, allowing each branch to attend to information from the other branches:

```
[RGB_feat, ELA_feat, Swin_feat, SRM_feat]  →  Attention  →  Weighted Sum  →  MLP
(B, 4, 256)                                                  (B, 4, 256)     (B, 512)
```

Learnable `branch_weights` parameters further scale each branch's contribution during training.

---

## Project Structure

```
safeguard_ai/
├── configs/
│   └── config.yaml                  # All hyperparameters & paths
│
├── data/
│   ├── raw/                         # Original unprocessed datasets
│   │   ├── celeb_df/
│   │   ├── faceforensics/
│   │   ├── dfdc/
│   │   ├── ps_battles/
│   │   └── genimage/
│   ├── processed/                   # After preprocessing (face-crop, resize)
│   │   ├── train/
│   │   │   ├── real/
│   │   │   └── fake/
│   │   ├── val/
│   │   │   ├── real/
│   │   │   └── fake/
│   │   └── test/
│   │       ├── real/
│   │       └── fake/
│   └── splits/                      # CSV index files
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py               # DeepfakeDataset — multi-branch loader
│   │   ├── preprocessing.py         # ELA generation, SRM extraction, face crop
│   │   └── augmentation.py          # Albumentations pipeline (synced RGB+ELA)
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── efficientnet_branch.py   # EfficientNet-B2 for RGB & ELA branches
│   │   ├── swin_branch.py           # Swin Transformer-Tiny branch
│   │   ├── srm_branch.py            # SRM-Noise CNN branch
│   │   └── safeguard_model.py       # Main fusion model
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py               # Full training loop (AMP, MixUp, EarlyStopping)
│   │   ├── losses.py                # FocalLoss, LabelSmoothing, CombinedLoss
│   │   └── metrics.py               # AUC-ROC, F1, Precision, Recall, AP
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logger.py                # Color console logger + JSON file logger + EpochLogger
│       ├── checkpoint.py            # Top-k checkpoint manager
│       └── ela.py                   # Error Level Analysis implementation
│
├── scripts/
│   ├── prepare_data.py              # Scan raw datasets → train/val/test CSVs
│   ├── train.py                     # Training entry point
│   ├── evaluate.py                  # Full evaluation on test set
│   └── inference.py                 # Single image or batch inference
│
├── logs/
│   ├── training/                    # JSON epoch logs + JSONL event logs
│   │   ├── epochs_YYYYMMDD_HHMMSS.json
│   │   └── run_YYYYMMDD_HHMMSS.jsonl
│   └── inference/
│
├── checkpoints/                     # Saved model weights (.pt)
│   ├── best_model.pt
│   ├── epoch_025_auc_roc_0.9512.pt
│   └── checkpoint_history.json
│
├── requirements.txt
└── README.md
```

---

## AI Module Documentation

### `src/data/` — Data Pipeline

#### `dataset.py` — `DeepfakeDataset`

The main PyTorch Dataset class. Each `__getitem__` call returns a dict of three tensors for the three different input types:

```python
{
    "rgb":   torch.Tensor,   # (3, 224, 224)  — normalized RGB image
    "ela":   torch.Tensor,   # (3, 224, 224)  — ELA image
    "srm":   torch.Tensor,   # (30, 224, 224) — SRM noise feature maps
    "label": torch.Tensor,   # scalar long: 0=real, 1=fake
    "meta":  dict            # path, source dataset, split
}
```

Key features:
- Supports all 5 datasets via a unified CSV format
- `WeightedRandomSampler` for automatic class balancing
- Lazy ELA computation per sample (no pre-caching needed)

#### `preprocessing.py` — Image Preprocessing

| Function / Class | Description |
|---|---|
| `compute_ela(image, quality, scale)` | Re-encodes image as JPEG and computes pixel-level difference |
| `extract_srm_noise(image)` | Applies 30 SRM filter kernels, returns `(30, H, W)` noise maps |
| `FaceDetector` | OpenCV Haar Cascade face crop with configurable margin |
| `ImagePreprocessor` | Full pipeline: face crop → ELA → SRM → normalize |

#### `augmentation.py` — Augmentation Pipeline

Built with **Albumentations**. RGB and ELA images receive **identical geometric transforms** using `additional_targets`, ensuring spatial consistency between the two branches.

```
Train augmentations:
  HorizontalFlip → Rotate → ShiftScaleRotate
  → BrightnessContrast → HueSaturation → GaussNoise
  → ImageCompression → CoarseDropout → Normalize
```

---

### `src/models/` — Model Components

#### `efficientnet_branch.py` — EfficientNet-B2 Branch

```
Input  (B, 3, 224, 224)
  → EfficientNet-B2 backbone (ImageNet pretrained)
  → Global Average Pool  →  (B, 1408)
  → Dropout
  → Linear + LayerNorm + ReLU  →  (B, 256)
```

`DualEfficientNetBranch` wraps two independent instances — one for RGB, one for ELA — with separate weights to allow each to specialize.

#### `swin_branch.py` — Swin Transformer Branch

```
Input  (B, 3, 224, 224)
  → Swin-T backbone (7×7 window attention, 4 stages)
  → Global Average Pool  →  (B, 768)
  → Dropout
  → Linear + LayerNorm + GELU  →  (B, 256)
```

Uses GELU activation (matching transformer convention) rather than ReLU.

#### `srm_branch.py` — SRM-Noise CNN

A custom lightweight ResNet-style CNN operating on 30-channel SRM feature maps:

```
Input  (B, 30, 224, 224)
  → Stem Conv (stride 2)     →  (B, 32, 112, 112)
  → ResBlock×2 + Downsample  →  (B, 64, 56, 56)
  → ResBlock×2 + Downsample  →  (B, 128, 28, 28)
  → ResBlock×2 + Downsample  →  (B, 256, 14, 14)
  → ResBlock×1
  → Global Avg Pool + Linear →  (B, 256)
```

Each `SRMResBlock` includes **Squeeze-and-Excitation (SE)** channel attention.

#### `safeguard_model.py` — Fusion Model

The main model assembling all branches and the fusion module:

```python
output = model(rgb, ela, srm, return_features=True)
# output keys:
#   "logits"           (B, 2)
#   "probs"            (B, 2)   — softmax
#   "pred"             (B,)     — argmax
#   "features"         (B, 512) — pre-classifier fused features
#   "branch_features"  dict     — per-branch (B, 256) tensors
```

---

### `src/training/` — Training Components

#### `trainer.py` — `Trainer`

Production training loop with:

| Feature | Details |
|---|---|
| **Mixed Precision (AMP)** | `torch.cuda.amp.autocast` + `GradScaler` |
| **Gradient Accumulation** | Configurable `gradient_accum_steps` |
| **Gradient Clipping** | `clip_grad_norm_` with configurable max norm |
| **MixUp** | Applied with 50% probability per batch |
| **Early Stopping** | Patience-based on val AUC-ROC |
| **Checkpointing** | Top-k checkpoint saving via `CheckpointManager` |
| **TensorBoard** | All train/val metrics logged per epoch |
| **JSON Epoch Log** | Full structured log saved via `EpochLogger` |

#### `losses.py` — Loss Functions

| Class | Description |
|---|---|
| `FocalLoss` | `FL = -α(1−p)^γ · log(p)`, with label smoothing |
| `LabelSmoothingCrossEntropy` | Standard CE with smoothing |
| `CombinedLoss` | Weighted sum of Focal + CE (default 70/30) |

#### `metrics.py` — `MetricsAccumulator`

Accumulates batch-level predictions across an epoch, then computes full metrics at `compute()`:

```
Accuracy | AUC-ROC | F1 (binary) | Precision | Recall | Average Precision | Confusion Matrix
```

---

### `src/utils/` — Utilities

#### `logger.py` — Logging System

Two complementary logging components:

**`get_logger(name, log_dir)`** — Standard Python logger with:
- Color-coded console output (per log level)
- JSON Lines (`.jsonl`) file output for machine parsing

**`EpochLogger`** — Structured per-epoch JSON recorder:
```json
{
  "project": "SafeGuard_AI",
  "run_id": "20250315_143000",
  "started_at": "...",
  "config_snapshot": { ... },
  "epochs": [
    {
      "epoch": 1,
      "timestamp": "...",
      "duration_sec": 124.5,
      "train": { "loss": 0.4512, "accuracy": 0.7823, "auc_roc": 0.8401 },
      "val":   { "loss": 0.3811, "accuracy": 0.8340, "auc_roc": 0.9102 },
      "lr": 0.0001,
      "best_metric": "auc_roc",
      "is_best": true
    }
  ]
}
```

#### `checkpoint.py` — `CheckpointManager`

- Saves checkpoint with full state: model weights, optimizer, scheduler, epoch, metrics, config
- Maintains a **top-k** leaderboard — automatically deletes worst checkpoints
- Saves `best_model.pt` separately whenever a new best is found
- Persists history to `checkpoint_history.json` for resumable training

#### `ela.py` — Error Level Analysis

```python
ela_array = compute_ela(image, quality=92, scale=15.0)
# Regions that were digitally manipulated show higher error values
# because they have not undergone the full JPEG compression cycle
```

---

## FastAPI Module Documentation

> **Note**: The FastAPI backend serves the trained `best_model.pt` via a REST API.

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Health check |
| `GET` | `/health` | Model status & metadata |
| `POST` | `/predict` | Classify a single uploaded image |
| `POST` | `/predict/batch` | Classify multiple images |

### Prediction Flow

```
POST /predict  (multipart/form-data: file)
       │
       ▼
Image Validation (format, size, dimensions)
       │
       ▼
Preprocessing Pipeline
  Face detection & crop → ELA generation → SRM extraction
       │
       ▼
SafeGuardModel.forward(rgb, ela, srm)
       │
       ▼
Optional TTA (average over N augmented views)
       │
       ▼
JSON Response
```

### Response Format

```json
{
    "prediction": "FAKE",
    "is_fake": true,
    "fake_probability": 0.9341,
    "real_probability": 0.0659,
    "confidence": 0.9341,
    "threshold": 0.5,
    "inference_time_ms": 48.2,
    "image_path": "upload_20250315_143001.jpg"
}
```

### `app/` Directory Structure

```
fastapi/
├── app/
│   ├── main.py          # FastAPI app, route definitions, CORS, error handling
│   ├── predict.py       # Prediction logic, TTA orchestration
│   ├── models.py        # Model loading, caching, device management
│   └── utils.py         # Image validation, format conversion, tensor prep
├── config/
│   └── config.yaml      # Port, model path, upload limits, CORS settings
├── Dockerfile
└── requirements.txt
```

---

## System Architecture

### Training Pipeline

```
Raw Datasets (celeb_df / faceforensics / dfdc / ps_battles / genimage)
         │
         ▼
prepare_data.py  →  train.csv / val.csv / test.csv
         │
         ▼
DeepfakeDataset  →  (rgb, ela, srm, label) batches
         │
         ▼
SafeGuardModel
  ├── EfficientNet-B2 (RGB)
  ├── EfficientNet-B2 (ELA)
  ├── Swin Transformer-Tiny
  └── SRM-Noise CNN
  └─→ Cross-Branch Attention Fusion
  └─→ MLP Classifier
         │
         ▼
Trainer  (AMP + MixUp + EarlyStopping)
  ├── FocalLoss
  ├── MetricsAccumulator  →  AUC / F1 / Precision / Recall
  ├── EpochLogger         →  logs/training/epochs_*.json
  └── CheckpointManager   →  checkpoints/best_model.pt
```

### Inference Pipeline

```
Input Image
     │
     ▼
SafeGuardInference
  ├── ImagePreprocessor (face crop → ELA → SRM)
  ├── SyncedTransform (val transforms)
  ├── SafeGuardModel.forward()
  └── Optional TTA (N augmented views → average probs)
     │
     ▼
{ prediction, fake_probability, confidence, inference_time_ms }
```

---

## Prerequisites

### System Requirements

- **Python**: 3.9 or higher
- **OS**: Windows, macOS, or Linux
- **RAM**: Minimum 16GB (32GB recommended for full datasets)
- **GPU**: CUDA-capable GPU strongly recommended (RTX 3080 or higher)
  - VRAM: Minimum 8GB (16GB for batch_size=32 with all branches)
- **Storage**: Minimum 100GB free (datasets are large)

### Software Requirements

- Python 3.9+
- pip
- CUDA Toolkit 11.8+ (for GPU training)
- Docker (optional, for deployment)

---

## Installation Guide

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-org/safeguard-ai.git
cd safeguard-ai
```

### Step 2: Create and Activate Virtual Environment

```bash
# Create
python -m venv venv

# Activate — macOS/Linux
source venv/bin/activate

# Activate — Windows (PowerShell)
venv\Scripts\Activate

# Activate — Windows (CMD)
venv\Scripts\activate.bat
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

For GPU support (CUDA 11.8):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Step 4: Verify Installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
python -c "import timm; print('timm:', timm.__version__)"
python -c "import albumentations; print('albumentations OK')"
```

### Step 5: Install FastAPI Dependencies (optional)

```bash
cd fastapi
pip install -r requirements.txt
cd ..
```

---

## Getting Started

### 1. Place Raw Data

Organize your raw datasets under `data/raw/`:

```
data/raw/
├── celeb_df/
│   ├── Celeb-real/        # real face videos/frames
│   ├── YouTube-real/      # real YouTube frames
│   └── Celeb-synthesis/   # fake frames
├── faceforensics/
│   ├── original_sequences/youtube/c23/frames/
│   └── manipulated_sequences/
│       ├── Deepfakes/c23/frames/
│       ├── Face2Face/c23/frames/
│       ├── FaceSwap/c23/frames/
│       └── NeuralTextures/c23/frames/
├── dfdc/
│   └── dfdc_train_part_00/frames/{real,fake}/
├── ps_battles/
│   ├── original/
│   └── fake/
└── genimage/
    ├── train/{real,fake}/
    └── val/{real,fake}/
```

### 2. Review Configuration

Edit `configs/config.yaml` to match your environment:

```yaml
training:
  batch_size: 32          # Reduce to 16 if GPU OOM
  epochs: 50
  num_workers: 8          # Set to 0 on Windows if issues arise

model:
  fusion:
    method: "attention"   # "attention" or "concat"
```

### 3. Prepare Data Splits

```bash
python scripts/prepare_data.py --config configs/config.yaml

# Optional: limit samples per dataset during development
python scripts/prepare_data.py --config configs/config.yaml --max-per-dataset 5000
```

This generates `data/splits/train.csv`, `val.csv`, `test.csv`.

### 4. Train the Model

```bash
# Full training
python scripts/train.py --config configs/config.yaml

# Quick debug run (2 small batches only)
python scripts/train.py --config configs/config.yaml --debug

# Override config from CLI
python scripts/train.py --config configs/config.yaml \
    --batch-size 16 --epochs 30 --lr 5e-5

# Resume from checkpoint
python scripts/train.py --config configs/config.yaml \
    --resume checkpoints/epoch_020_auc_roc_0.9234.pt
```

Training logs are saved to `logs/training/epochs_YYYYMMDD_HHMMSS.json`.

### 5. Run Inference

```bash
# Single image
python scripts/inference.py \
    --image path/to/image.jpg \
    --checkpoint checkpoints/best_model.pt \
    --output result.json

# With Test-Time Augmentation (more accurate)
python scripts/inference.py \
    --image path/to/image.jpg \
    --checkpoint checkpoints/best_model.pt \
    --tta --output result.json

# Batch inference on a folder
python scripts/inference.py \
    --image-dir path/to/images/ \
    --checkpoint checkpoints/best_model.pt \
    --output results/batch_results.json
```

---

## Usage Instructions

### Training from Python

```python
from src.models.safeguard_model import SafeGuardModel
from src.data.dataset import build_dataloaders
from src.training.trainer import Trainer
import yaml

with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)

loaders = build_dataloaders(
    train_csv="data/splits/train.csv",
    val_csv="data/splits/val.csv",
    batch_size=32,
)

model = SafeGuardModel(
    feature_dim=256,
    hidden_dim=512,
    fusion="attention",
    pretrained=True,
)

trainer = Trainer(model, config["training"], device="cuda")
trainer.fit(loaders["train"], loaders["val"], epochs=50)
```

### Inference from Python

```python
from scripts.inference import SafeGuardInference

engine = SafeGuardInference(
    checkpoint_path="checkpoints/best_model.pt",
    device="cuda",
    threshold=0.5,
    tta=True,
)

result = engine.predict_single("path/to/image.jpg")
print(result["prediction"])       # "REAL" or "FAKE"
print(result["fake_probability"]) # 0.0 – 1.0
print(result["confidence"])       # confidence of winning class
```

### Reading Epoch Logs

```python
import json

with open("logs/training/epochs_20250315_143000.json") as f:
    log = json.load(f)

for epoch in log["epochs"]:
    print(
        f"Epoch {epoch['epoch']:03d} | "
        f"val_auc={epoch['val']['auc_roc']:.4f} | "
        f"val_f1={epoch['val']['f1']:.4f} | "
        f"best={epoch['is_best']}"
    )
```

### Running the FastAPI Server

```bash
cd fastapi
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs available at `http://localhost:8000/docs`

#### Making a Prediction via API

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@/path/to/image.jpg"
```

```python
import requests

with open("image.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/predict",
        files={"file": f}
    )
print(response.json())
```

---

## Deployment

### Docker

```bash
# Build
cd fastapi
docker build -t safeguard-ai:latest .

# Run (mount model checkpoint)
docker run -p 8000:8000 \
  -v $(pwd)/checkpoints:/app/checkpoints \
  safeguard-ai:latest
```

#### Docker Compose

```yaml
version: '3.9'

services:
  api:
    build: ./fastapi
    ports:
      - "8000:8000"
    volumes:
      - ./checkpoints:/app/checkpoints
    environment:
      - MODEL_PATH=/app/checkpoints/best_model.pt
      - DEVICE=cpu
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

```bash
docker-compose up -d
```

### Cloud Deployment

| Platform | Recommended Service | Notes |
|---|---|---|
| AWS | EC2 (g4dn.xlarge) or SageMaker | Use GPU instance for production |
| GCP | Cloud Run or Vertex AI | Cloud Run for stateless inference |
| Azure | Container Instances | Mount model from Azure Blob Storage |

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'timm'` | `pip install timm` |
| `CUDA out of memory` | Reduce `batch_size` in `config.yaml`, or set `--batch-size 8` |
| `No faces found` warnings | Set `face_detection: false` in config if images are already cropped |
| `train.csv not found` | Run `python scripts/prepare_data.py` first |
| `Port 8000 already in use` | `uvicorn app.main:app --port 8001` |
| Slow data loading | Increase `num_workers` (Linux/macOS); set to `0` on Windows |
| `albumentations.CoarseDropout` error | Upgrade: `pip install --upgrade albumentations` |

---

## Project Maintenance

```bash
# Update all dependencies
pip install --upgrade -r requirements.txt

# Clean Python cache
find . -type d -name __pycache__ -exec rm -rf {} +

# Format code
pip install black && black src/ scripts/

# Lint
pip install flake8 && flake8 src/ scripts/ --max-line-length 100

# Run tests
pytest tests/ -v
```

---

## Contributing

1. Fork the repository and create a feature branch
2. Follow PEP 8 style (`black` formatter enforced)
3. Add or update tests for new functionality
4. Ensure all tests pass: `pytest tests/ -v`
5. Submit a pull request with a clear description

---

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.

---

## Acknowledgments

- [EfficientNet](https://arxiv.org/abs/1905.11946) — Tan & Le, Google Brain
- [Swin Transformer](https://arxiv.org/abs/2103.14030) — Liu et al., Microsoft Research
- [SRM Filters](https://ieeexplore.ieee.org/document/6197267) — Fridrich & Kodovsky
- [Focal Loss](https://arxiv.org/abs/1708.02002) — Lin et al., Facebook AI
- [timm](https://github.com/huggingface/pytorch-image-models) — Ross Wightman
- [Albumentations](https://albumentations.ai/) — Buslaev et al.

---

**Version**: 1.0.0 | **Status**: Active Development | **Last Updated**: March 2026