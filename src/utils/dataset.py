"""
Shared dataset classes for deepfake detection project.

This module contains reusable PyTorch Dataset classes for loading and transforming
face edge band images with various classification tasks.
"""

import torch
import cv2
import os
import glob
from torch.utils.data import Dataset
import numpy as np


class MulticlassFaceDataset(Dataset):
    """
    Dataset for multiclass face edge band classification.
    
    Automatically detects classes from folder structure where each subfolder
    represents a class (e.g., 'original', 'Deepfakes', 'Face2Face', etc.).
    """
    
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (str): Root directory containing class subfolders with PNG images.
            transform (callable, optional): Optional image transformation pipeline.
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # Auto-detect classes from folder structure
        self.class_names = sorted([
            d for d in os.listdir(root_dir) 
            if os.path.isdir(os.path.join(root_dir, d))
        ])
        
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        self.idx_to_class = {i: name for name, i in self.class_to_idx.items()}
        self.files = self._get_files()
        
        if not self.files:
            raise RuntimeError(
                f"No images found in {self.root_dir}. "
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
        
        # Load image in BGR format (OpenCV default)
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Failed to load image: {img_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transformations if provided
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)


class OneVsRealDataset(Dataset):
    """
    Binary classification dataset: One manipulation type vs. real (original) images.
    
    Useful for one-vs-real binary classification tasks.
    """
    
    def __init__(self, root_dir, manip_type, real_folder_name='original', transform=None):
        """
        Args:
            root_dir (str): Root directory containing class subfolders.
            manip_type (str): Name of the manipulation type to classify against real.
            real_folder_name (str): Name of the real/original images folder.
            transform (callable, optional): Optional image transformation pipeline.
        """
        self.transform = transform
        
        # Load real images (label 0)
        real_paths = glob.glob(os.path.join(root_dir, real_folder_name, '*.png'))
        if not real_paths:
            raise RuntimeError(
                f"No real images found in {os.path.join(root_dir, real_folder_name)}"
            )
        
        # Load manipulation images (label 1)
        manip_paths = glob.glob(os.path.join(root_dir, manip_type, '*.png'))
        if not manip_paths:
            raise RuntimeError(
                f"No images found for '{manip_type}' in {os.path.join(root_dir, manip_type)}"
            )
        
        # Combine: real images get label 0, manipulation images get label 1
        self.files = [(path, 0) for path in real_paths] + [(path, 1) for path in manip_paths]
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        img_path, label = self.files[idx]
        
        # Load and convert image
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Failed to load image: {img_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            image = self.transform(image)
        
        # Return as float for BCEWithLogitsLoss
        return image, torch.tensor(label, dtype=torch.float32)


class OneVsRestDataset(Dataset):
    """
    Binary classification dataset: One manipulation type vs. all others (real + other manipulations).
    
    Useful for one-vs-rest binary classification tasks.
    """
    
    def __init__(self, root_dir, positive_manip_type, all_manip_types, 
                 real_folder_name='original', transform=None):
        """
        Args:
            root_dir (str): Root directory containing class subfolders.
            positive_manip_type (str): Manipulation type to treat as positive class (label 1).
            all_manip_types (list): List of all manipulation types in dataset.
            real_folder_name (str): Name of the real/original images folder.
            transform (callable, optional): Optional image transformation pipeline.
        """
        self.transform = transform
        
        # Positive class: specific manipulation type (label 1)
        positive_paths = glob.glob(os.path.join(root_dir, positive_manip_type, '*.png'))
        if not positive_paths:
            raise RuntimeError(
                f"No images found for '{positive_manip_type}' in {os.path.join(root_dir, positive_manip_type)}"
            )
        
        # Negative class: real images + all other manipulation types (label 0)
        rest_paths = []
        rest_paths.extend(glob.glob(os.path.join(root_dir, real_folder_name, '*.png')))
        for manip in all_manip_types:
            if manip != positive_manip_type:
                rest_paths.extend(glob.glob(os.path.join(root_dir, manip, '*.png')))
        
        # Combine: positive class gets 1, rest get 0
        self.files = [(path, 1) for path in positive_paths] + [(path, 0) for path in rest_paths]
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        img_path, label = self.files[idx]
        
        # Load and convert image
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Failed to load image: {img_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            image = self.transform(image)
        
        # Return as float for BCEWithLogitsLoss
        return image, torch.tensor(label, dtype=torch.float32)
