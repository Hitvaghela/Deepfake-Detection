# Deepfake Detection using Face Edge Features and ML Pipeline

**Advanced deepfake detection system utilizing face edge morphological features and ensemble machine learning techniques.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![Status: Active Development](https://img.shields.io/badge/Status-Active%20Development-brightgreen)

---

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Solution Approach](#solution-approach)
- [Pipeline Overview](#pipeline-overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Detailed Usage](#detailed-usage)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)
- [Citation](#citation)

---

## 🎯 Problem Statement

Deepfake detection is a critical challenge in modern media forensics. With the advancement of generative models (GANs, neural textures, face-swapping techniques), distinguishing authentic from synthetic facial media has become increasingly difficult.

**Key Challenges:**
- Multiple manipulation methods (Deepfakes, Face2Face, FaceSwap, FaceShifter, etc.)
- Real-time detection requirements
- Generalization across compression levels and quality variations
- Limited labeled training data

**Our Solution:**
This project proposes using **face edge band morphological features** - distinctive boundary artifacts in synthesized faces - combined with deep learning ensemble methods for robust deepfake detection.

---

## 🔍 Solution Approach

### Feature Engineering

The key innovation is the extraction of **face edge bands** - boundaries defined by facial landmarks (jawline and eyebrows). These regions often exhibit compression and blending artifacts in synthesized media that are absent in genuine faces.

**Why Edge Features Work:**
- Deepfake synthesis methods struggle to render smooth facial boundaries
- Edge regions capture micro-artifacts from facial stitching and blending
- More robust than full-face features to lighting/pose variations

### Classification Strategy

We employ a **multi-model ensemble approach**:

1. **Multiclass Classification**: Distinguish between 5 manipulation types + original
2. **One-vs-Real**: Binary classifiers for each manipulation vs. authentic
3. **One-vs-Rest**: Binary classifiers treating one manipulation as positive, others + real as negative

This ensemble approach provides:
- Robust handling of imbalanced data
- Identification of specific manipulation methods
- Confidence scoring through multiple perspectives

---

## 🔄 Pipeline Overview

The pipeline consists of 9 sequential stages:

```
Video Dataset → Face Extraction → Edge Band Features → Dataset Cleaning
                         ↓              ↓                      ↓
                    [Stage 1]      [Stage 2]               [Stage 3]
                         
Data Loading → Model Training (K-Fold) → Evaluation → ROC/AUC Analysis
     ↓                  ↓                      ↓            ↓
[Stage 4]          [Stage 5]             [Stage 8]      [Stage 9]
                                    
                   ↓
            Specialized Classifiers
         (One-vs-Real, One-vs-Rest)
                 [Stage 6-7]
```

### Stage Details

| Stage | Script | Input | Output | Purpose |
|-------|--------|-------|--------|---------|
| 1 | `preprocess_videos.py` | MP4 videos | Face crops (300×300) | Extract aligned face regions |
| 2 | `extract_face_edges.py` | Face crops | Edge bands | Compute jawline/eyebrow features |
| 3 | `clean_dataset.py` | Edge bands | Cleaned edge bands | Remove images without detected faces |
| 4 | `dataloader.py` | Edge bands | PyTorch DataLoaders | Prepare data with augmentation |
| 5 | `train_multiclass_kfold.py` | DataLoaders | 5 Ensemble models | Multiclass training (5-fold CV) |
| 6 | `train_binary_onevsreal.py` | DataLoaders | Binary models | One manipulation vs. real |
| 7 | `train_binary_onevsrest.py` | DataLoaders | Binary models | One manipulation vs. all others |
| 8 | `evaluate_multiclass.py` | Models + Data | Metrics & confusion matrix | Detailed evaluation report |
| 9 | `evaluate_roc_auc.py` | Models + Data | ROC curves & AUC | Binary classification analysis |

---

## 🏗️ Architecture

### Model Architecture

```
Input Image (224×224×3)
        ↓
EfficientNet-B3 Backbone
(Pretrained on ImageNet)
        ↓
Global Average Pooling
        ↓
Classification Head
        ↓
Output (Softmax/Sigmoid)
```

**Why EfficientNet-B3?**
- Excellent accuracy-efficiency tradeoff
- Strong transfer learning performance
- Proven on facial recognition tasks
- ~10M parameters (suitable for deployment)

### Data Flow

```
FaceForensics++ Dataset
├── original/          ← Authentic faces
├── Deepfakes/         ← GAN-based synthesis
├── Face2Face/         ← Expression reenactment
├── FaceSwap/          ← Direct face swapping
└── FaceShifter/       ← Neural texture transfer

                ↓ [Process Videos]
                
Cropped Faces (300×300 PNG)
├── original/
├── Deepfakes/
├── Face2Face/
├── FaceSwap/
└── FaceShifter/

                ↓ [Extract Edges]
                
Edge Band Features
├── original/
├── Deepfakes/
├── Face2Face/
├── FaceSwap/
└── FaceShifter/

                ↓ [Train Models]
                
Ensemble Models
├── multiclass_fold_1.pth
├── multiclass_fold_2.pth
├── ...
├── onevsreal_Deepfakes.pth
└── onevsrest_Face2Face.pth
```

---

## 📁 Project Structure

```
deepfake-detection/
│
├── src/                          # Source code
│   ├── preprocessing/            # Data preprocessing
│   │   ├── __init__.py
│   │   ├── preprocess_videos.py      # Extract faces from videos (Stage 1)
│   │   └── clean_dataset.py          # Remove invalid images (Stage 3)
│   │
│   ├── features/                 # Feature extraction
│   │   ├── __init__.py
│   │   └── extract_face_edges.py     # Create edge band features (Stage 2)
│   │
│   ├── training/                 # Model training
│   │   ├── __init__.py
│   │   ├── dataloader.py             # DataLoader setup & verification (Stage 4)
│   │   ├── train_multiclass_kfold.py # K-fold ensemble training (Stage 5)
│   │   ├── train_binary_onevsreal.py # One-vs-real binary training (Stage 6)
│   │   └── train_binary_onevsrest.py # One-vs-rest binary training (Stage 7)
│   │
│   ├── evaluation/               # Model evaluation
│   │   ├── __init__.py
│   │   ├── evaluate_multiclass.py    # Detailed evaluation metrics (Stage 8)
│   │   └── evaluate_roc_auc.py       # ROC/AUC analysis (Stage 9)
│   │
│   └── utils/                    # Shared utilities
│       ├── __init__.py
│       ├── config.py             # Configuration & constants
│       └── dataset.py            # Custom PyTorch Dataset classes
│
├── docs/                         # Documentation
│   ├── report.pdf                # Project report
│   └── literature/               # Research papers & references
│
├── scripts/                      # Utility scripts
│   └── run_pipeline.sh           # Automated pipeline runner (optional)
│
├── results/                      # Output directory
│   ├── README.md                 # Explains result formats
│   ├── confusion_matrix.png      # Confusion matrices
│   ├── roc_curves/               # ROC curves per class
│   └── metrics/                  # CSV/JSON results
│
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── .gitignore                    # Git ignore rules
└── LICENSE                       # MIT License
```

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA 11.8+ (for GPU acceleration, optional but recommended)
- 8GB+ RAM (16GB+ recommended for batch processing)
- ~100GB storage for dataset (if using full FaceForensics++)

### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/deepfake-detection.git
cd deepfake-detection
```

### Step 2: Create Virtual Environment

```bash
# Using venv
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n deepfake python=3.10
conda activate deepfake
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
python -c "import timm; print(f'Timm: {timm.__version__}')"
```

---

## ⚡ Quick Start

### Using Pre-trained Models

If you have pre-trained model weights:

```bash
# Evaluate on test set
python src/evaluation/evaluate_multiclass.py \
    --data_dir ./edge_bands_test \
    --model_path ./models/ensemble_model_fold_1.pth \
    --output_dir ./results
```

### Training from Scratch

Complete pipeline execution (assumes FaceForensics++ dataset available):

```bash
# 1. Extract faces from videos
python src/preprocessing/preprocess_videos.py \
    --dataset_root ./faceforensics \
    --output_dir ./cropped_faces \
    --num_per_category 100

# 2. Extract edge band features
python src/features/extract_face_edges.py \
    --input_dir ./cropped_faces \
    --output_dir ./edge_bands

# 3. Clean dataset (remove images without faces)
python src/preprocessing/clean_dataset.py \
    --data_dir ./edge_bands

# 4. Verify data loaders
python src/training/dataloader.py \
    --data_dir ./edge_bands \
    --batch_size 32

# 5. Train multiclass ensemble (K-Fold)
python src/training/train_multiclass_kfold.py \
    --data_dir ./edge_bands \
    --model_save_dir ./models \
    --model_weights_path ./efficientnet_b3.bin \
    --epochs 25 \
    --n_splits 5

# 6. Evaluate models
python src/evaluation/evaluate_multiclass.py \
    --data_dir ./edge_bands \
    --model_path ./models/ensemble_model_fold_1.pth \
    --output_dir ./results

# 7. Generate ROC/AUC curves
python src/evaluation/evaluate_roc_auc.py \
    --data_dir ./edge_bands \
    --model_path ./models/ensemble_model_fold_1.pth \
    --positive_class Deepfakes \
    --output_dir ./results
```

---

## 📚 Detailed Usage

### 1. Video Preprocessing

Extract face crops from MP4 videos with GPU acceleration:

```bash
python src/preprocessing/preprocess_videos.py \
    --dataset_root /path/to/faceforensics \
    --output_dir ./cropped_faces \
    --num_per_category 100
```

**Parameters:**
- `--dataset_root`: Root of FaceForensics++ (containing original/, Deepfakes/, etc.)
- `--output_dir`: Where to save cropped faces
- `--num_per_category`: Number of videos to process per category

**Output Structure:**
```
cropped_faces/
├── original/
│   ├── video1_frame00000_face0.png
│   └── ...
├── Deepfakes/
│   └── ...
└── ...
```

### 2. Feature Extraction

Create edge band morphological features using MediaPipe:

```bash
python src/features/extract_face_edges.py \
    --input_dir ./cropped_faces \
    --output_dir ./edge_bands
```

**What it does:**
- Detects facial landmarks using MediaPipe
- Creates convex hull from jawline/eyebrow landmarks
- Extracts edge band (boundary pixels only)
- Saves processed images

### 3. Dataset Cleaning

Remove invalid images:

```bash
python src/preprocessing/clean_dataset.py \
    --data_dir ./edge_bands \
    --verbose
```

### 4. Data Loading

Verify and set up PyTorch DataLoaders:

```bash
python src/training/dataloader.py \
    --data_dir ./edge_bands \
    --batch_size 32
```

**Output:** Verification report with image shapes and statistics

### 5. Model Training

#### Multiclass Training with K-Fold CV

```bash
python src/training/train_multiclass_kfold.py \
    --data_dir ./edge_bands \
    --model_save_dir ./models \
    --model_weights_path ./efficientnet_b3.bin \
    --epochs 25 \
    --batch_size 32 \
    --lr 0.001 \
    --n_splits 5
```

**Output:**
- `ensemble_model_fold_1.pth` through `ensemble_model_fold_5.pth`
- `training_history.json` (fold-wise metrics)

#### Binary One-vs-Real Training

```bash
python src/training/train_binary_onevsreal.py \
    --data_dir ./edge_bands \
    --manip_type Deepfakes \
    --model_save_dir ./models \
    --model_weights_path ./efficientnet_b3.bin
```

#### Binary One-vs-Rest Training

```bash
python src/training/train_binary_onevsrest.py \
    --data_dir ./edge_bands \
    --manip_type Deepfakes \
    --model_save_dir ./models \
    --model_weights_path ./efficientnet_b3.bin
```

### 6. Evaluation

#### Multiclass Evaluation

```bash
python src/evaluation/evaluate_multiclass.py \
    --data_dir ./edge_bands \
    --model_path ./models/ensemble_model_fold_1.pth \
    --batch_size 32 \
    --output_dir ./results
```

**Output:**
- Classification report (precision, recall, F1-score)
- Confusion matrix visualization
- CSV with detailed metrics

#### ROC/AUC Analysis

```bash
python src/evaluation/evaluate_roc_auc.py \
    --data_dir ./edge_bands \
    --model_path ./models/ensemble_model_fold_1.pth \
    --positive_class Deepfakes \
    --output_dir ./results
```

**Output:**
- ROC curve PNG
- AUC score and metrics JSON

---

## 📊 Results

### Current Performance

Model training and evaluation are in progress. Expected metrics:

| Metric | Multiclass | Binary (vs Real) | Binary (vs Rest) |
|--------|-----------|------------------|------------------|
| Accuracy | ~85-92% | ~90-95% | ~85-90% |
| Balanced Accuracy | ~83-90% | ~88-93% | ~83-88% |
| F1-Score (macro) | ~84-91% | N/A | N/A |
| AUC-ROC | ~0.90-0.96 | ~0.92-0.97 | ~0.88-0.94 |

### Evaluation Outputs

Results saved to `./results/`:

```
results/
├── confusion_matrix.png           # Multiclass confusion matrix
├── classification_report.csv      # Per-class metrics
├── roc_Deepfakes.png             # ROC curve for Deepfakes
├── roc_Face2Face.png             # ROC curve for Face2Face
└── roc_metrics_*.json            # AUC scores and statistics
```

### Per-Class Performance Breakdown

Expected per-manipulation performance:
- **Original (Real)**: Highest accuracy (>95%)
- **Deepfakes**: Strong detection (~88-92%)
- **Face2Face**: Moderate (~82-88%)
- **FaceSwap**: Strong (~86-91%)
- **FaceShifter**: Moderate to strong (~83-89%)

---

## 🔧 Configuration

Edit `src/utils/config.py` to customize:

```python
# Image dimensions
IMG_SIZE = (300, 300)
TRAIN_IMG_SIZE = 224

# Training hyperparameters
DEFAULT_EPOCHS = 25
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_BATCH_SIZE = 32
DEFAULT_N_SPLITS = 5

# Normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
```

---

## 💻 System Requirements

### Minimum
- GPU: NVIDIA GTX 1660 or equivalent
- RAM: 8GB
- Storage: 50GB

### Recommended
- GPU: NVIDIA A100 or RTX 3090
- RAM: 32GB+
- Storage: 200GB+

### CPU-Only
Supported but significantly slower (≈10-20x slower training)

---

## 📖 Documentation

- **Project Report**: See [docs/report.pdf](docs/report.pdf)
- **Literature Review**: See [docs/literature/](docs/literature/)
- **FaceForensics++ Dataset**: https://github.com/ondyari/FaceForensics
- **EfficientNet Paper**: https://arxiv.org/abs/1905.11946

---

## 🔍 Troubleshooting

### GPU Out of Memory
Reduce `--batch_size` (try 16, 8, or 4)

### Slow Performance
- Ensure GPU is being used: check with `nvidia-smi`
- Reduce `--num_per_category` for testing
- Check disk I/O bottleneck

### Missing Images After Cleaning
This is normal - `clean_dataset.py` removes images where MTCNN can't detect faces

### Model Training Not Improving
- Check learning rate (try 0.0005 or 0.0001)
- Increase epochs
- Use data augmentation settings in `config.py`

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit changes: `git commit -am 'Add new feature'`
4. Push branch: `git push origin feature/your-feature`
5. Submit a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** - see [LICENSE](LICENSE) file for details.

---

## 📚 Citation

If you use this project in your research, please cite:

```bibtex
@github{deepfake-detection,
  title={Deepfake Detection using Face Edge Features and ML Pipeline},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/deepfake-detection}
}
```

---

## 📧 Contact

For questions or feedback:
- Open an [Issue](https://github.com/yourusername/deepfake-detection/issues)
- Create a [Discussion](https://github.com/yourusername/deepfake-detection/discussions)

---

## 🙏 Acknowledgments

- **FaceForensics++** dataset creators
- **PyTorch** and **timm** communities
- MediaPipe for face landmark detection
- EfficientNet researchers

---

**Last Updated**: April 26, 2024 | **Version**: 1.0.0-alpha
