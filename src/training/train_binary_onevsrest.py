#!/usr/bin/env python3
"""
Training: Binary One-vs-Rest Classification.

Train binary classifiers to distinguish one manipulation type from all others
(real images + other manipulation types). This approach is useful for identifying
specific manipulation methods in an ensemble.

Usage:
    python train_binary_onevsrest.py \
        --data_dir /path/to/edge_bands \
        --manip_type Deepfakes \
        --model_save_dir ./models \
        --model_weights_path /path/to/pretrained_weights.bin
"""

import torch
import torch.nn as nn
import torch.optim as optim
import timm
import glob
import os
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm
import argparse
import sys

# Transformation pipelines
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


class OneVsRestDataset(Dataset):
    """Binary dataset: one manipulation type vs. all others."""
    
    def __init__(self, root_dir, positive_manip_type, all_manip_types, 
                 real_folder_name='original', transform=None):
        """
        Args:
            root_dir (str): Root directory with class subfolders
            positive_manip_type (str): Manipulation type as positive class
            all_manip_types (list): List of all manipulation types
            real_folder_name (str): Folder name for real images
            transform (callable, optional): Image transformation
        """
        self.transform = transform
        
        # Positive class: specific manipulation (label 1)
        positive_paths = glob.glob(os.path.join(root_dir, positive_manip_type, '*.png'))
        if not positive_paths:
            raise RuntimeError(f"No images found for '{positive_manip_type}'")
        
        # Negative class: real + all other manipulations (label 0)
        rest_paths = []
        rest_paths.extend(glob.glob(os.path.join(root_dir, real_folder_name, '*.png')))
        for manip in all_manip_types:
            if manip != positive_manip_type:
                rest_paths.extend(glob.glob(os.path.join(root_dir, manip, '*.png')))
        
        print(f"Positive ({positive_manip_type}): {len(positive_paths)} images")
        print(f"Negative (real + others): {len(rest_paths)} images")
        
        # Combine with labels
        self.files = [(path, 1) for path in positive_paths] + [(path, 0) for path in rest_paths]
    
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
        # Float for BCEWithLogitsLoss
        return image, torch.tensor(label, dtype=torch.float32)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    for images, labels in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        all_preds.extend((outputs.sigmoid() > 0.5).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    return total_loss / len(dataloader.dataset), accuracy


def validate_one_epoch(model, dataloader, criterion, device):
    """Validate for one epoch."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validating", leave=False):
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item() * images.size(0)
            all_preds.extend((outputs.sigmoid() > 0.5).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    return total_loss / len(dataloader.dataset), accuracy


def main():
    parser = argparse.ArgumentParser(
        description="Binary One-vs-Rest Classification Training",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--data_dir', type=str, required=True,
                       help="Root directory of edge band images")
    parser.add_argument('--manip_type', type=str, required=True,
                       help="Manipulation type to classify (positive class)")
    parser.add_argument('--model_save_dir', type=str, required=True,
                       help="Directory to save trained models")
    parser.add_argument('--model_weights_path', type=str, required=True,
                       help="Path to pretrained model weights")
    parser.add_argument('--epochs', type=int, default=25,
                       help="Number of epochs (default: 25)")
    parser.add_argument('--batch_size', type=int, default=32,
                       help="Batch size (default: 32)")
    parser.add_argument('--lr', type=float, default=0.001,
                       help="Learning rate (default: 0.001)")
    parser.add_argument('--val_split', type=float, default=0.2,
                       help="Validation split ratio (default: 0.2)")
    
    args = parser.parse_args()
    
    # Validate
    if not os.path.isdir(args.data_dir):
        print(f"Error: data_dir not found: {args.data_dir}")
        sys.exit(1)
    
    if not os.path.isfile(args.model_weights_path):
        print(f"Error: model_weights_path not found: {args.model_weights_path}")
        sys.exit(1)
    
    os.makedirs(args.model_save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Detect all manipulation types
    all_classes = sorted([
        d for d in os.listdir(args.data_dir)
        if os.path.isdir(os.path.join(args.data_dir, d))
    ])
    print(f"Detected classes: {all_classes}")
    
    # Create dataset
    print(f"\nCreating One-vs-Rest dataset for '{args.manip_type}'...")
    dataset = OneVsRestDataset(
        root_dir=args.data_dir,
        positive_manip_type=args.manip_type,
        all_manip_types=all_classes,
        transform=TRAIN_TRANSFORMS
    )
    
    # Train/val split
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
    
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_dataset.dataset.transform = TRAIN_TRANSFORMS
    val_dataset.dataset.transform = VAL_TRANSFORMS
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    
    print(f"Training samples: {train_size} | Validation samples: {val_size}")
    
    # Model
    model = timm.create_model('efficientnet_b3', pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(args.model_weights_path, map_location=device))
    model.to(device)
    print(f"Model loaded with pretrained weights")
    
    # Training setup
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    
    print(f"\n{'='*60}")
    print(f"Training One-vs-Rest: {args.manip_type}")
    print(f"{'='*60}\n")
    
    best_val_accuracy = 0.0
    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1:2d}/{args.epochs} | Train Acc: {train_acc*100:6.2f}% | Val Acc: {val_acc*100:6.2f}%", end="")
        
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            model_path = os.path.join(args.model_save_dir, f"onevsrest_{args.manip_type}.pth")
            torch.save(model.state_dict(), model_path)
            print(f" → Saved (best: {best_val_accuracy*100:.2f}%)")
        else:
            print()
    
    print(f"\n{'='*60}")
    print(f"Training complete! Best accuracy: {best_val_accuracy*100:.2f}%")
    print(f"Model saved to: {args.model_save_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
