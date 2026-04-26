#!/usr/bin/env python3
"""
Evaluation: Comprehensive Multiclass Model Evaluation.

Evaluate trained multiclass models with detailed metrics including:
- Accuracy, Precision, Recall, F1-Score per class
- Confusion Matrix
- Balanced Accuracy Attribution

Usage:
    python evaluate_multiclass.py \
        --data_dir /path/to/edge_bands \
        --model_path ./models/ensemble_model_fold_1.pth \
        --batch_size 32
"""

import torch
import torch.nn as nn
import timm
import os
import glob
from torchvision import transforms
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.metrics import (
    classification_report, balanced_accuracy_score, confusion_matrix
)
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import argparse
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# Normalization
VAL_TRANSFORMS = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class MulticlassFaceDataset(Dataset):
    """Multiclass face dataset for evaluation."""
    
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


def evaluate_model(model, dataloader, device, class_names):
    """Evaluate model and return predictions/labels."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            
            all_probabilities.extend(probs.cpu().numpy())
            all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probabilities = np.array(all_probabilities)
    
    return all_preds, all_labels, all_probabilities


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate multiclass deepfake detection model",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--data_dir', type=str, required=True,
                       help="Root directory of test images")
    parser.add_argument('--model_path', type=str, required=True,
                       help="Path to trained model weights")
    parser.add_argument('--batch_size', type=int, default=32,
                       help="Batch size for evaluation (default: 32)")
    parser.add_argument('--output_dir', type=str, default='./results',
                       help="Directory to save evaluation results (default: ./results)")
    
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
    
    # Evaluate
    print(f"\n{'='*60}")
    print(f"Evaluating Model")
    print(f"{'='*60}\n")
    
    preds, labels, probabilities = evaluate_model(model, dataloader, device, dataset.class_names)
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=dataset.class_names))
    
    # Balanced Accuracy
    balanced_acc = balanced_accuracy_score(labels, preds)
    print(f"Balanced Accuracy: {balanced_acc*100:.2f}%")
    
    # Save confusion matrix
    cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(labels, preds, dataset.class_names, cm_path)
    
    # Save detailed report
    report_dict = classification_report(labels, preds, target_names=dataset.class_names, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    report_csv = os.path.join(args.output_dir, 'classification_report.csv')
    report_df.to_csv(report_csv)
    print(f"\nClassification report saved to: {report_csv}")
    
    print(f"\n{'='*60}")
    print(f"Evaluation complete! Results saved to: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
