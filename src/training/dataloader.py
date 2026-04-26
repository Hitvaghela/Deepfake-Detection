#!/usr/bin/env python3
"""
Data Loading: Create and verify PyTorch DataLoaders for multiclass training.

This script sets up data loaders with proper transformations and train/validation splits
for multiclass deepfake detection. It verifies that the data pipeline works correctly.

Usage:
    python dataloader.py \
        --data_dir /path/to/edge_bands \
        --batch_size 32
"""

import torch
import cv2
import os
import glob
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import numpy as np
import argparse
import sys

# Configuration
IMG_SIZE = 224
VALIDATION_SPLIT = 0.2

# Normalization using ImageNet statistics
TRAIN_TRANSFORMS = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

VAL_TRANSFORMS = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class MulticlassFaceDataset(Dataset):
    """PyTorch Dataset for multiclass face edge band images."""
    
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (str): Root directory containing class subfolders with PNG images
            transform (callable, optional): Image transformation pipeline
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # Auto-detect classes from subdirectory names
        self.class_names = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        self.files = self._get_files()
        
        if not self.files:
            raise RuntimeError(
                f"No images found in {root_dir}. "
                "Please ensure preprocessing ran correctly."
            )
    
    def _get_files(self):
        """Build list of (image_path, class_index) tuples."""
        all_files = []
        for class_name in self.class_names:
            class_idx = self.class_to_idx[class_name]
            class_path = os.path.join(self.root_dir, class_name)
            for img_file in glob.glob(os.path.join(class_path, '*.png')):
                all_files.append((img_file, class_idx))
        return all_files
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        img_path, label = self.files[idx]
        
        # Read image in BGR (OpenCV)
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Failed to load image: {img_path}")
        
        # Convert to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Return as long tensor for CrossEntropyLoss
        return image, torch.tensor(label, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(
        description="Setup and verify PyTorch DataLoaders for multiclass training.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Create loaders with default batch size:
    python dataloader.py --data_dir ./edge_bands

  Create loaders with custom batch size:
    python dataloader.py \\
        --data_dir ./edge_bands \\
        --batch_size 64
        """
    )
    
    parser.add_argument('--data_dir', type=str, required=True,
                       help="Root directory of edge band images")
    parser.add_argument('--batch_size', type=int, default=32,
                       help="Batch size for DataLoader (default: 32)")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.isdir(args.data_dir):
        print(f"Error: data_dir '{args.data_dir}' not found")
        sys.exit(1)
    
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    # Create dataset
    print(f"\nLoading dataset from: {args.data_dir}")
    full_dataset = MulticlassFaceDataset(root_dir=args.data_dir)
    print(f"Detected classes: {full_dataset.class_names}")
    print(f"Number of classes: {len(full_dataset.class_names)}")
    
    dataset_size = len(full_dataset)
    val_size = int(VALIDATION_SPLIT * dataset_size)
    train_size = dataset_size - val_size
    
    print(f"\nDataset Statistics:")
    print(f"  Total images: {dataset_size}")
    print(f"  Training split: {train_size} ({VALIDATION_SPLIT*100:.1f}%)")
    print(f"  Validation split: {val_size} ({(1-VALIDATION_SPLIT)*100:.1f}%)")
    
    # Split dataset
    train_subset, val_subset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Apply transforms to subsets
    train_subset.dataset.transform = TRAIN_TRANSFORMS
    val_subset.dataset.transform = VAL_TRANSFORMS
    
    # Create DataLoaders
    train_loader = DataLoader(
        dataset=train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2
    )
    
    val_loader = DataLoader(
        dataset=val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2
    )
    
    print(f"\nDataLoader Configuration:")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    
    # Verification
    print(f"\nVerifying DataLoader...")
    try:
        images, labels = next(iter(train_loader))
        print(f"✓ DataLoader created successfully!")
        print(f"  Batch image shape: {images.shape}")
        print(f"  Image dtype: {images.dtype}")
        print(f"  Batch labels shape: {labels.shape}")
        print(f"  Label dtype: {labels.dtype}")
        print(f"  Label values: {labels.unique().tolist()}")
        
        # Show image statistics
        print(f"\nImage Statistics (first batch):")
        print(f"  Min value: {images.min():.4f}")
        print(f"  Max value: {images.max():.4f}")
        print(f"  Mean: {images.mean():.4f}")
        print(f"  Std: {images.std():.4f}")
        
    except Exception as e:
        print(f"✗ Error during verification: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
