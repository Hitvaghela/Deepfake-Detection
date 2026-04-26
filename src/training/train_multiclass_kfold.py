#!/usr/bin/env python3
"""
Training: Multiclass K-Fold Cross-Validation Training.

This script trains an ensemble of models using K-Fold cross-validation on the
deepfake detection task. Each fold trains a separate model for improved generalization.

Usage:
    python train_multiclass_kfold.py \
        --data_dir /path/to/edge_bands \
        --model_save_dir ./models \
        --model_weights_path /path/to/pretrained_weights.bin \
        --epochs 25 \
        --batch_size 32 \
        --n_splits 5
"""

import torch
import torch.nn as nn
import torch.optim as optim
import timm
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
from torchvision import transforms
import glob
import os
import cv2
from tqdm import tqdm
from sklearn.model_selection import KFold
import numpy as np
import argparse
import sys
import json

# Configuration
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
        self.root_dir = root_dir
        self.transform = transform
        self.class_names = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        self.idx_to_class = {i: name for name, i in self.class_to_idx.items()}
        self.files = self._get_files()
    
    def _get_files(self):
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
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Failed to load: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    for images, labels in tqdm(dataloader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Metrics
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct_predictions += (preds == labels).sum().item()
        total_samples += labels.size(0)
    
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples
    return epoch_loss, epoch_acc


def validate_one_epoch(model, dataloader, criterion, device):
    """Validate for one epoch."""
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validating", leave=False):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct_predictions += (preds == labels).sum().item()
            total_samples += labels.size(0)
    
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples
    return epoch_loss, epoch_acc


def main():
    parser = argparse.ArgumentParser(
        description="K-Fold Cross-Validation Training for Multiclass Deepfake Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Train with default settings:
    python train_multiclass_kfold.py \\
        --data_dir ./edge_bands \\
        --model_save_dir ./models \\
        --model_weights_path ./efficientnet_b3_weights.bin

  Train with custom hyperparameters:
    python train_multiclass_kfold.py \\
        --data_dir ./edge_bands \\
        --model_save_dir ./models \\
        --model_weights_path ./weights.bin \\
        --epochs 50 \\
        --batch_size 64 \\
        --lr 0.0005 \\
        --n_splits 10
        """
    )
    
    parser.add_argument('--data_dir', type=str, required=True,
                       help="Root directory of edge band images")
    parser.add_argument('--model_save_dir', type=str, required=True,
                       help="Directory to save trained models")
    parser.add_argument('--model_weights_path', type=str, required=True,
                       help="Path to pretrained model weights .bin file")
    parser.add_argument('--epochs', type=int, default=25,
                       help="Number of training epochs per fold (default: 25)")
    parser.add_argument('--batch_size', type=int, default=32,
                       help="Batch size (default: 32)")
    parser.add_argument('--lr', type=float, default=0.001,
                       help="Learning rate (default: 0.001)")
    parser.add_argument('--n_splits', type=int, default=5,
                       help="Number of K-Fold splits (default: 5)")
    parser.add_argument('--model_name', type=str, default='efficientnet_b3',
                       help="Model architecture from timm (default: efficientnet_b3)")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.isdir(args.data_dir):
        print(f"Error: data_dir '{args.data_dir}' not found")
        sys.exit(1)
    
    if not os.path.isfile(args.model_weights_path):
        print(f"Error: model_weights_path '{args.model_weights_path}' not found")
        sys.exit(1)
    
    # Setup
    os.makedirs(args.model_save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    
    # Load dataset
    print(f"\nLoading dataset from: {args.data_dir}")
    dataset = MulticlassFaceDataset(root_dir=args.data_dir)
    NUM_CLASSES = len(dataset.class_names)
    print(f"Classes detected: {dataset.class_names}")
    print(f"Total images: {len(dataset)}")
    print(f"Number of classes: {NUM_CLASSES}")
    
    # Setup loss and K-Fold
    criterion = nn.CrossEntropyLoss()
    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=42)
    
    # Training history
    training_history = {
        'folds': [],
        'hyperparameters': {
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'lr': args.lr,
            'n_splits': args.n_splits,
            'model': args.model_name,
        }
    }
    
    # K-Fold Cross-Validation
    print(f"\n{'='*70}")
    print(f"Starting {args.n_splits}-Fold Cross-Validation Training")
    print(f"{'='*70}")
    
    for fold, (train_indices, val_indices) in enumerate(kf.split(dataset)):
        print(f"\n{'='*70}")
        print(f"FOLD {fold+1}/{args.n_splits}")
        print(f"{'='*70}")
        
        fold_history = {'fold': fold + 1, 'epochs': []}
        
        # Create samplers
        train_sampler = SubsetRandomSampler(train_indices)
        val_sampler = SubsetRandomSampler(val_indices)
        
        # Create data loaders
        dataset.transform = TRAIN_TRANSFORMS
        train_loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=train_sampler,
            num_workers=2
        )
        
        val_dataset = MulticlassFaceDataset(root_dir=args.data_dir, transform=VAL_TRANSFORMS)
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            sampler=val_sampler,
            num_workers=2
        )
        
        print(f"Train samples: {len(train_indices)} | Val samples: {len(val_indices)}")
        
        # Create and load model
        model = timm.create_model(args.model_name, pretrained=False, num_classes=NUM_CLASSES)
        model.load_state_dict(torch.load(args.model_weights_path, map_location=device))
        model.to(device)
        print(f"Model '{args.model_name}' loaded with pretrained weights")
        
        # Optimizer
        optimizer = optim.AdamW(model.parameters(), lr=args.lr)
        
        # Training loop
        best_val_accuracy = 0.0
        best_model_path = os.path.join(args.model_save_dir, f"ensemble_model_fold_{fold+1}.pth")
        
        for epoch in range(args.epochs):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)
            
            epoch_info = {
                'epoch': epoch + 1,
                'train_loss': float(train_loss),
                'train_acc': float(train_acc),
                'val_loss': float(val_loss),
                'val_acc': float(val_acc),
            }
            fold_history['epochs'].append(epoch_info)
            
            print(f"Epoch {epoch+1:2d}/{args.epochs} | "
                  f"Train Acc: {train_acc*100:6.2f}% | "
                  f"Val Acc: {val_acc*100:6.2f}%", end="")
            
            # Save best model
            if val_acc > best_val_accuracy:
                best_val_accuracy = val_acc
                torch.save(model.state_dict(), best_model_path)
                print(f" → Saved (best: {best_val_accuracy*100:.2f}%)")
            else:
                print()
        
        fold_history['best_val_accuracy'] = float(best_val_accuracy)
        fold_history['best_model_path'] = best_model_path
        training_history['folds'].append(fold_history)
        
        print(f"Fold {fold+1} complete. Best validation accuracy: {best_val_accuracy*100:.2f}%")
    
    # Save training history
    history_path = os.path.join(args.model_save_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"K-Fold Training Complete!")
    print(f"{'='*70}")
    print(f"Models saved to: {args.model_save_dir}")
    print(f"Training history saved to: {history_path}")
    
    # Summary statistics
    fold_accuracies = [f['best_val_accuracy'] for f in training_history['folds']]
    print(f"\nFold Accuracies: {[f'{a*100:.2f}%' for a in fold_accuracies]}")
    print(f"Mean Accuracy: {np.mean(fold_accuracies)*100:.2f}% ± {np.std(fold_accuracies)*100:.2f}%")


if __name__ == '__main__':
    main()
