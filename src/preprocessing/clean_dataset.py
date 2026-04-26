#!/usr/bin/env python3
"""
Preprocessing: Clean dataset by removing images with no detected faces.

This script validates the dataset by attempting to detect faces in each image.
Images where no face can be detected are removed, ensuring a clean training set.

Usage:
    python clean_dataset.py --data_dir /path/to/dataset
"""

import torch
from facenet_pytorch import MTCNN
import os
import glob
from tqdm import tqdm
import argparse
from PIL import Image
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Clean dataset by removing images where no face is detected.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Clean edge band dataset:
    python clean_dataset.py \\
        --data_dir ./edge_bands

  Clean with verbose output:
    python clean_dataset.py \\
        --data_dir ./cropped_faces \\
        --verbose
        """
    )
    
    parser.add_argument('--data_dir', type=str, required=True,
                       help="Root directory of images to clean")
    parser.add_argument('--verbose', action='store_true',
                       help="Print details of deleted files")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.isdir(args.data_dir):
        print(f"Error: data_dir '{args.data_dir}' not found")
        sys.exit(1)
    
    print("Initializing GPU-based face detector for dataset cleaning...")
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Running on device: {device}')
    
    # Initialize MTCNN detector
    mtcnn = MTCNN(keep_all=False, device=device)
    
    # Find all PNG images recursively
    print(f"Searching for images in: {args.data_dir}")
    image_paths = glob.glob(os.path.join(args.data_dir, '**', '*.png'), recursive=True)
    print(f"Found {len(image_paths)} total images to validate.\n")
    
    if not image_paths:
        print("No images found. Nothing to clean.")
        sys.exit(0)
    
    # Process images
    deleted_count = 0
    error_count = 0
    pbar = tqdm(image_paths, desc="Cleaning dataset")
    
    for img_path in pbar:
        try:
            img_pil = Image.open(img_path).convert('RGB')
            
            # Attempt to detect a face
            boxes, _ = mtcnn.detect(img_pil)
            
            # If no boxes returned, no face was detected
            if boxes is None:
                deleted_count += 1
                if args.verbose:
                    pbar.set_postfix_str(f"Deleting: {os.path.basename(img_path)}")
                
                # Close image before deletion
                img_pil.close()
                os.remove(img_path)
            else:
                img_pil.close()
        
        except Exception as e:
            error_count += 1
            if args.verbose:
                pbar.set_postfix_str(f"Error processing {os.path.basename(img_path)}")
            continue
    
    print(f"\n{'='*60}")
    print(f"Dataset cleaning complete!")
    print(f"Deleted: {deleted_count} images with no detected faces")
    print(f"Errors: {error_count} images that couldn't be processed")
    print(f"Retained: {len(image_paths) - deleted_count - error_count} valid images")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
