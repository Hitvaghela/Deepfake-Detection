#!/usr/bin/env python3
"""
Feature Extraction: Create face edge band features using MediaPipe.

This script extracts jawline and eyebrow edge features from face crops using
MediaPipe's face mesh detector. The edge bands are morphological features that
help distinguish real from synthesized faces.

Usage:
    python extract_face_edges.py \
        --input_dir /path/to/cropped_faces \
        --output_dir /path/to/edge_bands
"""

import cv2
import mediapipe as mp
import os
import glob
import numpy as np
from tqdm import tqdm
import argparse
import sys

# Configuration
IMG_SIZE = (300, 300)
EROSION_KERNEL_RATIO = 0.16

# MediaPipe landmark indices for jawline and eyebrows
LANDMARK_INDICES = [
    # Jawline and Cheeks
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    # Eyebrows
    55, 65, 52, 53, 46, 105, 63, 70, 107, 285, 295, 282, 283, 276,
    334, 293, 300, 336
]


def create_edge_band(face_image, face_mesh, erosion_kernel):
    """
    Extract edge band feature from a face image.
    
    The edge band captures the boundary of the face region defined by jawline
    and eyebrow landmarks. This feature is useful for detecting face synthetics
    which often have artifacts in these regions.
    
    Args:
        face_image (np.ndarray): Face crop image in BGR format
        face_mesh: MediaPipe face mesh detector
        erosion_kernel: Morphological erosion kernel
    
    Returns:
        np.ndarray or None: Edge band image in BGR format, or None if landmarks not found
    """
    # Process image to get face landmarks
    results = face_mesh.process(cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB))
    
    if not results.multi_face_landmarks:
        return None
    
    # Extract landmarks for this face
    face_landmarks = results.multi_face_landmarks[0]
    rh, rw, _ = face_image.shape
    
    # Convert landmark coordinates to pixel coordinates
    points = np.array([
        (face_landmarks.landmark[i].x * rw,
         face_landmarks.landmark[i].y * rh)
        for i in LANDMARK_INDICES
    ], dtype=np.int32)
    
    # Create convex hull from landmarks
    hull = cv2.convexHull(points)
    
    # Create masks
    outer_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillConvexPoly(outer_mask, hull, 255)
    
    # Erode outer mask to create edge band
    eroded_mask = cv2.erode(outer_mask, erosion_kernel, iterations=1)
    
    # Invert to get edge band (pixels outside eroded but inside outer)
    edge_mask = cv2.bitwise_not(eroded_mask)
    
    # Apply mask to original image
    edge_band_image = cv2.bitwise_and(face_image, face_image, mask=edge_mask)
    
    return edge_band_image


def process_category(input_dir, output_dir, face_mesh, erosion_kernel, category_name):
    """
    Process all face images in a category directory.
    
    Args:
        input_dir (str): Input directory with face images
        output_dir (str): Output directory for edge band images
        face_mesh: MediaPipe face mesh detector
        erosion_kernel: Morphological erosion kernel
        category_name (str): Name of category being processed
    
    Returns:
        int: Number of successfully processed images
    """
    os.makedirs(output_dir, exist_ok=True)
    
    face_images = glob.glob(os.path.join(input_dir, '*.png'))
    if not face_images:
        print(f"Warning: No images found in {input_dir}. Skipping.")
        return 0
    
    processed_count = 0
    skipped_count = 0
    
    pbar = tqdm(face_images, desc=f"Processing {category_name}")
    for img_path in pbar:
        output_filename = os.path.basename(img_path)
        save_path = os.path.join(output_dir, output_filename)
        
        # Skip if already processed
        if os.path.exists(save_path):
            skipped_count += 1
            continue
        
        # Load image
        face_image = cv2.imread(img_path)
        if face_image is None:
            pbar.set_postfix_str(f"Failed to load")
            continue
        
        # Create edge band
        edge_band = create_edge_band(face_image, face_mesh, erosion_kernel)
        
        if edge_band is not None:
            cv2.imwrite(save_path, edge_band)
            processed_count += 1
        
        pbar.update()
    
    print(f"  {category_name}: {processed_count} processed, {skipped_count} already existing")
    return processed_count


def main():
    parser = argparse.ArgumentParser(
        description="Extract face edge band features using MediaPipe.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Extract edge bands from cropped faces:
    python extract_face_edges.py \\
        --input_dir ./cropped_faces \\
        --output_dir ./edge_bands
        """
    )
    
    parser.add_argument('--input_dir', type=str, required=True,
                       help="Root directory of cropped face images")
    parser.add_argument('--output_dir', type=str, required=True,
                       help="Directory to save edge band images")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.isdir(args.input_dir):
        print(f"Error: input_dir '{args.input_dir}' not found")
        sys.exit(1)
    
    print("Initializing MediaPipe face mesh detector...")
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        min_detection_confidence=0.5
    )
    
    # Prepare erosion kernel
    erosion_k_size = int(IMG_SIZE[0] * EROSION_KERNEL_RATIO)
    if erosion_k_size % 2 == 0:
        erosion_k_size += 1
    erosion_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (erosion_k_size, erosion_k_size))
    print(f"Using erosion kernel size: {erosion_k_size}x{erosion_k_size}")
    
    # Find all category folders
    class_folders = [
        d for d in os.listdir(args.input_dir)
        if os.path.isdir(os.path.join(args.input_dir, d))
    ]
    
    if not class_folders:
        print(f"Error: No subdirectories found in {args.input_dir}")
        sys.exit(1)
    
    print(f"Found {len(class_folders)} categories: {class_folders}")
    
    # Process each category
    print(f"\n{'='*60}")
    print(f"Processing Edge Band Extraction")
    print(f"{'='*60}\n")
    
    total_processed = 0
    for class_name in class_folders:
        input_class_dir = os.path.join(args.input_dir, class_name)
        output_class_dir = os.path.join(args.output_dir, class_name)
        
        count = process_category(
            input_class_dir,
            output_class_dir,
            face_mesh,
            erosion_kernel,
            class_name
        )
        total_processed += count
    
    face_mesh.close()
    
    print(f"\n{'='*60}")
    print(f"Edge band extraction complete!")
    print(f"Total images processed: {total_processed}")
    print(f"Saved to: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
