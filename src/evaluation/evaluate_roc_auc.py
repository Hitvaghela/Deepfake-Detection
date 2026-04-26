#!/usr/bin/env python3
"""
Evaluation: ROC/AUC Analysis for Binary Classification.

Generate ROC curves and compute AUC scores for binary classification models.
Useful for analyzing one-vs-real or one-vs-rest models.

Usage:
    python evaluate_roc_auc.py \
        --data_dir /path/to/edge_bands \
        --model_path ./models/onevsreal_Deepfakes.pth \
        --positive_class Deepfakes
"""

import torch
import timm
import os
import glob
from torchvision import transforms
import cv2
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import argparse
import sys

# Set matplotlib backend for headless servers
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, roc_auc_score

# Normalization
VAL_TRANSFORMS = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class MulticlassFaceDataset(Dataset):
    """Dataset for loading multiclass images."""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.class_names = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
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


def get_scores_and_labels(model, dataloader, device, positive_class_idx):
    """
    Get probability scores and binary labels for ROC analysis.
    
    For multiclass models, positive class receives label 1, all others get 0.
    """
    model.eval()
    all_scores = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Computing scores"):
            images = images.to(device)
            outputs = model(images)
            
            # Get probability for positive class
            if outputs.shape[1] > 1:  # Multiclass output
                probs = torch.softmax(outputs, dim=1)
                scores = probs[:, positive_class_idx]
            else:  # Binary output (single neuron with sigmoid)
                scores = torch.sigmoid(outputs).squeeze()
            
            all_scores.extend(scores.cpu().numpy())
            
            # Create binary labels: positive class = 1, others = 0
            binary_labels = (labels == positive_class_idx).int()
            all_labels.extend(binary_labels.cpu().numpy())
    
    return np.array(all_scores), np.array(all_labels)


def plot_roc_curve(fpr, tpr, auc_score, save_path, title="ROC Curve"):
    """Plot and save ROC curve."""
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"ROC curve saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate ROC/AUC analysis for binary classification",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--data_dir', type=str, required=True,
                       help="Root directory of images")
    parser.add_argument('--model_path', type=str, required=True,
                       help="Path to trained model weights")
    parser.add_argument('--positive_class', type=str, required=True,
                       help="Name of positive class (e.g., 'Deepfakes')")
    parser.add_argument('--batch_size', type=int, default=32,
                       help="Batch size (default: 32)")
    parser.add_argument('--output_dir', type=str, default='./results',
                       help="Directory to save ROC curves (default: ./results)")
    
    args = parser.parse_args()
    
    # Validate
    if not os.path.isdir(args.data_dir):
        print(f"Error: data_dir not found: {args.data_dir}")
        sys.exit(1)
    
    if not os.path.isfile(args.model_path):
        print(f"Error: model_path not found: {args.model_path}")
        sys.exit(1)
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"\nLoading dataset from: {args.data_dir}")
    dataset = MulticlassFaceDataset(root_dir=args.data_dir, transform=VAL_TRANSFORMS)
    print(f"Classes: {dataset.class_names}")
    print(f"Total samples: {len(dataset)}")
    
    # Get positive class index
    if args.positive_class not in dataset.class_to_idx:
        print(f"Error: positive_class '{args.positive_class}' not found in classes")
        print(f"Available classes: {dataset.class_names}")
        sys.exit(1)
    
    positive_class_idx = dataset.class_to_idx[args.positive_class]
    print(f"Positive class: {args.positive_class} (index {positive_class_idx})")
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2
    )
    
    # Load model
    print(f"\nLoading model from: {args.model_path}")
    model = timm.create_model('efficientnet_b3', pretrained=False,
                             num_classes=len(dataset.class_names))
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    print("Model loaded successfully")
    
    # Compute scores
    print(f"\n{'='*60}")
    print(f"Computing ROC/AUC for {args.positive_class}")
    print(f"{'='*60}\n")
    
    scores, labels = get_scores_and_labels(model, dataloader, device, positive_class_idx)
    
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    
    print(f"AUC Score: {roc_auc:.4f}")
    print(f"Positive samples: {(labels == 1).sum()}")
    print(f"Negative samples: {(labels == 0).sum()}")
    
    # Plot ROC curve
    roc_path = os.path.join(args.output_dir, f"roc_{args.positive_class}.png")
    plot_roc_curve(fpr, tpr, roc_auc, roc_path, 
                  title=f"ROC Curve: {args.positive_class}")
    
    # Save metrics
    metrics = {
        'positive_class': args.positive_class,
        'auc': float(roc_auc),
        'positive_samples': int((labels == 1).sum()),
        'negative_samples': int((labels == 0).sum()),
    }
    
    import json
    metrics_path = os.path.join(args.output_dir, f"roc_metrics_{args.positive_class}.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to: {metrics_path}")
    
    print(f"\n{'='*60}")
    print(f"ROC/AUC analysis complete!")
    print(f"Results saved to: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
