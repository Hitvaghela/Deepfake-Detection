"""
Configuration and constants for the deepfake detection project.
"""

# ============================================================================
# PREPROCESSING & FEATURE EXTRACTION
# ============================================================================

# Video processing
IMG_SIZE = (300, 300)
ENLARGE_FACTOR = 1.3
FRAMES_PER_SEC = 1

# Supported manipulation types in FaceForensics++ dataset
MANIPULATION_TYPES = ['original', 'Deepfakes', 'Face2Face', 'FaceSwap', 'FaceShifter']

# Face mesh landmark indices for edge band extraction (jawline + eyebrows)
LANDMARK_INDICES = [
    # Jawline and Cheeks
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    # Eyebrows
    55, 65, 52, 53, 46, 105, 63, 70, 107, 285, 295, 282, 283, 276,
    334, 293, 300, 336
]

EROSION_KERNEL_RATIO = 0.16

# ============================================================================
# DATA LOADING & TRAINING
# ============================================================================

# Image dimensions after preprocessing
TRAIN_IMG_SIZE = 224
VALIDATION_SPLIT = 0.2

# Batch sizes
DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_WORKERS = 2

# Normalization parameters (ImageNet statistics)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ============================================================================
# MODEL TRAINING
# ============================================================================

# K-Fold cross-validation
DEFAULT_N_SPLITS = 5
DEFAULT_RANDOM_SEED = 42

# Training hyperparameters
DEFAULT_EPOCHS = 25
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_MODEL_NAME = 'efficientnet_b3'
NUM_CLASSES_MULTICLASS = 5  # 'original' + 4 manipulation types
NUM_CLASSES_BINARY = 1  # For binary classification with BCEWithLogitsLoss

# ============================================================================
# EVALUATION
# ============================================================================

# Balanced accuracy real class name (for attribution analysis)
REAL_CLASS_NAME = 'original'
