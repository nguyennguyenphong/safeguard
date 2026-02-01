# SafeGradual - AI-Powered Image Authentication System

A comprehensive deep learning project that uses AI models to authenticate images, determining whether images are real or fake. The system consists of a training pipeline in PyTorch and a FastAPI backend for serving predictions.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Structure](#project-structure)
3. [AI Module Documentation](#ai-module-documentation)
4. [FastAPI Module Documentation](#fastapi-module-documentation)
5. [System Architecture](#system-architecture)
6. [Prerequisites](#prerequisites)
7. [Installation Guide](#installation-guide)
8. [Getting Started](#getting-started)
9. [Usage Instructions](#usage-instructions)
10. [Deployment](#deployment)
11. [Contributing](#contributing)
12. [License](#license)

---

## Project Overview

SafeGradual is an end-to-end solution for image authentication using deep learning. The project includes:

- **AI Module**: Responsible for training, preprocessing, and evaluating deep learning models (EfficientNet-B2 or custom architectures)
- **FastAPI Module**: Serves the trained model via a REST API for real-time image authentication
- **Docker Support**: Containerized deployment for easy integration into cloud platforms

### Key Features

- Data preprocessing, augmentation, and splitting pipelines
- Flexible model architecture (EfficientNet-B2 compatible)
- Comprehensive training, evaluation, and logging systems
- REST API for image authentication
- Docker containerization for deployment
- Configuration-driven approach for easy customization

---

## Project Structure

```
safegradual/
│
├── ai/                                  # AI: Deep Learning Models and Training
│   ├── data/                            # Data for training and processing
│   │   ├── raw/                         # Raw, unprocessed data
│   │   ├── processed/                   # Preprocessed data (resized, normalized)
│   │   ├── augmented/                   # Augmented data (rotated, flipped)
│   │   └── split/                       # Train, validation, test splits
│   ├── models/                          # Trained AI models
│   │   └── model.pth                    # Trained deep learning model weights
│   ├── logs/                            # Training and evaluation logs
│   ├── src/                             # AI source code
│   │   ├── preprocessing.py             # Data preprocessing functions
│   │   ├── model.py                     # Model architecture definition
│   │   ├── trainer.py                   # Training loop implementation
│   │   ├── evaluator.py                 # Model evaluation metrics
│   │   └── utils.py                     # Helper functions
│   ├── notebooks/                       # Jupyter notebooks for experiments
│   ├── requirements.txt                 # AI-specific dependencies
│   └── config/                          # Configuration files
│       ├── config.yaml                  # Training hyperparameters
│       └── model_config.yaml            # Model architecture configurations
│
├── fastapi/                             # FastAPI: Image Authentication API
│   ├── app/                             # FastAPI application code
│   │   ├── main.py                      # Main FastAPI application
│   │   ├── predict.py                   # Image prediction logic
│   │   ├── models.py                    # Model loading and inference
│   │   └── utils.py                     # Helper functions for image processing
│   ├── requirements.txt                 # FastAPI dependencies
│   ├── Dockerfile                       # Docker container configuration
│   └── config/                          # FastAPI configuration
│       └── config.yaml                  # API settings and model path
│
└── README.md                            # Project documentation
```

---

## AI Module Documentation

The `ai/` module handles all deep learning operations including data preparation, model training, and evaluation.

### Directory Descriptions

#### `data/` - Data Management

- **raw/**: Stores original, unprocessed images in their native format
- **processed/**: Contains preprocessed images (resized, normalized, standardized)
- **augmented/**: Contains artificially augmented data (rotations, flips, brightness adjustments)
- **split/**: Organized train/validation/test sets ready for model training

#### `models/` - Model Storage

- **model.pth**: PyTorch checkpoint file containing:
  - Learned model weights
  - Architecture parameters
  - Training metadata

#### `src/` - Source Code

**preprocessing.py**
```
Responsibilities:
- Image resizing to standard dimensions
- Pixel value normalization
- Data format conversion
- Batch processing utilities
```

**model.py**
```
Responsibilities:
- Define model architecture (e.g., EfficientNet-B2)
- Custom layer implementations
- Model initialization
- Architecture flexibility for different use cases
```

**trainer.py**
```
Responsibilities:
- Implement training loops
- Handle loss calculations
- Manage backpropagation and optimization
- Save checkpoints and best models
- Implement early stopping
```

**evaluator.py**
```
Responsibilities:
- Calculate accuracy metrics
- Compute precision, recall, F1-score
- Generate confusion matrices
- Analyze model performance
- Export evaluation reports
```

**utils.py**
```
Responsibilities:
- Logging utilities
- Model checkpoint management
- Data loading helpers
- Visualization functions
```

#### `config/` - Configuration Management

- **config.yaml**: Global training parameters
  - Learning rate
  - Batch size
  - Number of epochs
  - Optimizer settings
  - Data paths

- **model_config.yaml**: Architecture-specific settings
  - Model type and variant
  - Layer configurations
  - Dropout rates
  - Activation functions

---

## FastAPI Module Documentation

The `fastapi/` module provides a REST API for serving the trained model and handling image authentication requests.

### Directory Descriptions

#### `app/` - Application Code

**main.py**
```
Responsibilities:
- Initialize FastAPI application
- Define API routes and endpoints
- Handle HTTP requests
- Manage request/response lifecycle
- Error handling and logging
```

**predict.py**
```
Responsibilities:
- Implement prediction logic
- Process incoming images
- Coordinate between API and model
- Format prediction results
```

**models.py**
```
Responsibilities:
- Load pre-trained model from model.pth
- Manage model inference
- Handle batch predictions
- Cache model for performance
```

**utils.py**
```
Responsibilities:
- Image format conversion
- Tensor preparation
- File upload handling
- Image preprocessing for inference
- Data validation
```

#### `config/` - API Configuration

**config.yaml**
```
Example settings:
- API server port (default: 8000)
- Model path: /path/to/ai/models/model.pth
- Upload size limits
- API logging level
- CORS settings
```

#### Dockerfile

Containerization configuration:
- Base Python image selection
- Dependency installation
- Application setup
- Port exposure
- Startup command

---

## System Architecture

### Data Flow Diagram

```
User Request
    ↓
FastAPI Endpoint (/predict)
    ↓
Image Validation & Preprocessing
    ↓
Model Inference (model.pth)
    ↓
Post-processing & Confidence Scoring
    ↓
JSON Response (Real/Fake Classification)
```

### Training Pipeline

```
Raw Images (raw/)
    ↓
Preprocessing (preprocessing.py)
    ↓
Processed Images (processed/)
    ↓
Data Augmentation (augmented/)
    ↓
Train/Val/Test Split (split/)
    ↓
Model Training (trainer.py)
    ↓
Trained Model (model.pth)
    ↓
Evaluation (evaluator.py)
    ↓
Performance Metrics & Reports
```

---

## Prerequisites

### System Requirements

- **Python**: 3.8 or higher
- **Operating System**: Windows, macOS, or Linux
- **RAM**: Minimum 8GB (16GB recommended)
- **GPU**: Optional (CUDA-capable GPU for faster training)
- **Storage**: Minimum 20GB free space

### Software Requirements

- Python 3.8+
- pip (Python package installer)
- virtualenv or venv (for environment management)
- Docker (optional, for containerization)

---

## Installation Guide

### Step 1: Check Python Version

```bash
python --version
# or
python3 --version
```

Ensure you have Python 3.8 or higher.

### Step 2: Create Virtual Environment

```bash
# Windows and macOS
python -m venv venv

# Linux
python3 -m venv venv
```

### Step 3: Activate Virtual Environment

**On macOS/Linux:**
```bash
source venv/bin/activate
```

**On Windows (PowerShell):**
```powershell
venv\Scripts\Activate
```

**On Windows (Command Prompt):**
```cmd
venv\Scripts\activate.bat
```

Upon successful activation, your prompt will show: `(venv) $`

### Step 4: Install AI Dependencies

```bash
cd ai
pip install -r requirements.txt
cd ..
```

### Step 5: Install FastAPI Dependencies

```bash
cd fastapi
pip install -r requirements.txt
cd ..
```

### Step 6: Verify Installation

```bash
python -c "import torch; print(torch.__version__)"
python -c "import fastapi; print(fastapi.__version__)"
```

### Step 7: Exit Virtual Environment (When Done)

```bash
deactivate
```

---

## Getting Started

### 1. Prepare Your Data

Place your raw images in `ai/data/raw/`:

```bash
# Create data directory structure if it doesn't exist
mkdir -p ai/data/{raw,processed,augmented,split}
```

### 2. Configure Training Parameters

Edit `ai/config/config.yaml`:

```yaml
learning_rate: 0.001
batch_size: 32
epochs: 50
validation_split: 0.2
test_split: 0.1
image_size: [224, 224]
```

Edit `ai/config/model_config.yaml`:

```yaml
model_type: "efficientnet_b2"
pretrained: true
num_classes: 2
dropout_rate: 0.5
```

### 3. Train the Model

```bash
cd ai
python src/trainer.py
```

The trained model will be saved to `models/model.pth`.

### 4: Evaluate the Model

```bash
python src/evaluator.py
```

Check the evaluation metrics in the generated report.

---

## Usage Instructions

### Running the FastAPI Server

#### Local Development

```bash
cd fastapi
python -m uvicorn app.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`

#### API Documentation

Interactive API documentation is available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Making Predictions

#### Using cURL

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@/path/to/image.jpg"
```

#### Using Python Requests

```python
import requests

with open('image.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8000/predict', files=files)
    print(response.json())
```

#### Expected Response

```json
{
    "prediction": "Real",
    "confidence": 0.95,
    "timestamp": "2024-01-15T10:30:00Z"
}
```

### Using Jupyter Notebooks

```bash
cd ai
jupyter notebook
```

Open `notebooks/` to explore experiments and data analysis.

---

## Deployment

### Docker Deployment

#### Build Docker Image

```bash
cd fastapi
docker build -t safeguardual-api:latest .
```

#### Run Docker Container

```bash
docker run -p 8000:8000 \
  -v /path/to/models:/app/models \
  safeguardual-api:latest
```

#### Docker Compose (Optional)

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  api:
    build: ./fastapi
    ports:
      - "8000:8000"
    volumes:
      - ./ai/models:/app/models
    environment:
      - MODEL_PATH=/app/models/model.pth
```

Run with:
```bash
docker-compose up -d
```

### Cloud Deployment

#### AWS EC2

1. Launch an EC2 instance with Ubuntu 20.04 LTS
2. Install Docker and Docker Compose
3. Clone the repository
4. Build and run the Docker container
5. Configure security groups to allow port 8000

#### Google Cloud Platform

1. Create a Cloud Run service
2. Deploy the Docker image
3. Set environment variables for model path
4. Configure authentication as needed

#### Azure

1. Create a Container Instance
2. Push Docker image to Azure Container Registry
3. Deploy the container
4. Configure networking and storage

---

## Virtual Environment Management

### Save Current Dependencies

```bash
pip freeze > requirements.txt
```

### Recreate Environment from Requirements

```bash
pip install -r requirements.txt
```

### Update a Specific Package

```bash
pip install --upgrade package_name
```

### List Installed Packages

```bash
pip list
```

---

## Troubleshooting

### Common Issues

**Issue**: `ModuleNotFoundError: No module named 'torch'`
```bash
# Solution: Install PyTorch
pip install torch torchvision
```

**Issue**: `CUDA out of memory`
```bash
# Solution: Reduce batch size in config.yaml
# or use CPU: export CUDA_VISIBLE_DEVICES=""
```

**Issue**: Model file not found
```bash
# Solution: Ensure model.pth exists in ai/models/
# or train the model first
```

**Issue**: Port 8000 already in use
```bash
# Solution: Use a different port
python -m uvicorn app.main:app --port 8001
```

---

## Project Maintenance

### Regular Tasks

- **Update Dependencies**: `pip install --upgrade -r requirements.txt`
- **Clean Cache**: `find . -type d -name __pycache__ -exec rm -rf {} +`
- **Backup Model**: Maintain backups of `model.pth` before retraining
- **Monitor Logs**: Regularly check logs in `ai/logs/`

---

## Contributing

### Contributing Guidelines

1. Create a new branch for your feature
2. Follow PEP 8 code style guidelines
3. Add tests for new functionality
4. Submit a pull request with detailed description
5. Ensure all tests pass before merging

### Code Style

```bash
# Format code with Black
pip install black
black ai/ fastapi/

# Lint code with Flake8
pip install flake8
flake8 ai/ fastapi/
```

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## Contact & Support

For issues, questions, or contributions:
- Open an issue on GitHub
- Contact the development team
- Check documentation at project repository

---

## Changelog

### Version 1.0.0
- Initial project setup
- AI training pipeline implementation
- FastAPI backend development
- Docker containerization
- Comprehensive documentation

---

## Acknowledgments

- EfficientNet architecture by Google Brain
- PyTorch framework
- FastAPI framework
- Community contributors

---

**Last Updated**: February 2026  
**Status**: Active Development