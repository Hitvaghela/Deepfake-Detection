#!/usr/bin/env python3
"""
Preprocessing: Extract faces from videos using GPU-accelerated detection.

This script processes video files from the FaceForensics++ dataset and extracts
face crops using MTCNN face detector on GPU. It handles multiple manipulation types
and saves crops as PNG images for feature extraction.

Usage:
    python preprocess_videos.py \
        --dataset_root /path/to/faceforensics \
        --output_dir /path/to/output \
        --num_per_category 100
"""

import cv2
import torch
from facenet_pytorch import MTCNN
import os
import glob
from tqdm import tqdm
import argparse
from PIL import Image
import sys

# Configuration
IMG_SIZE = (300, 300)
ENLARGE_FACTOR = 1.3
FRAMES_PER_SEC = 1
MANIPULATION_TYPES = ['original', 'Deepfakes', 'Face2Face', 'FaceSwap', 'FaceShifter']


def extract_faces_from_video(video_path, mtcnn, output_dir, video_name):
    """
    Extract faces from a single video file.
    
    Args:
        video_path (str): Path to the video file
        mtcnn: MTCNN detector (GPU-accelerated)
        output_dir (str): Directory to save extracted faces
        video_name (str): Base name for output files
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Warning: Could not open video {video_path}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_step = int(fps / FRAMES_PER_SEC) if fps > 0 and FRAMES_PER_SEC > 0 else 1
    frame_count = 0
    faces_extracted = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_step == 0:
            # Convert BGR (OpenCV) to RGB (PIL/MTCNN)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            
            # Detect faces using GPU-accelerated MTCNN
            boxes, _ = mtcnn.detect(frame_pil)

            if boxes is not None:
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = [int(coord) for coord in box]
                    w, h = x2 - x1, y2 - y1

                    if w <= 0 or h <= 0:
                        continue
                    
                    # Enlarge crop to capture face context
                    center_x, center_y = x1 + w // 2, y1 + h // 2
                    new_w, new_h = int(w * ENLARGE_FACTOR), int(h * ENLARGE_FACTOR)
                    new_x1 = max(0, center_x - new_w // 2)
                    new_y1 = max(0, center_y - new_h // 2)
                    new_x2 = min(frame.shape[1], center_x + new_w // 2)
                    new_y2 = min(frame.shape[0], center_y + new_h // 2)

                    cropped_face = frame[new_y1:new_y2, new_x1:new_x2]
                    if cropped_face.size == 0:
                        continue
                    
                    # Resize to standard size
                    resized_face = cv2.resize(cropped_face, IMG_SIZE, interpolation=cv2.INTER_AREA)
                    
                    # Save with descriptive filename
                    output_filename = f"{video_name}_frame{frame_count:05d}_face{i}.png"
                    save_path = os.path.join(output_dir, output_filename)
                    cv2.imwrite(save_path, resized_face)
                    faces_extracted += 1

        frame_count += 1
    
    cap.release()
    return faces_extracted


def main():
    parser = argparse.ArgumentParser(
        description="GPU-accelerated face extraction from videos.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Extract 100 videos per category:
    python preprocess_videos.py \\
        --dataset_root ./faceforensics \\
        --output_dir ./cropped_faces \\
        --num_per_category 100

  Extract all videos:
    python preprocess_videos.py \\
        --dataset_root ./faceforensics \\
        --output_dir ./cropped_faces \\
        --num_per_category 999999
        """
    )
    
    parser.add_argument('--dataset_root', type=str, required=True,
                       help="Root directory of FaceForensics++ dataset")
    parser.add_argument('--output_dir', type=str, required=True,
                       help="Directory to save cropped face images")
    parser.add_argument('--num_per_category', type=int, default=100,
                       help="Number of videos to process per category (default: 100)")
    
    args = parser.parse_args()

    # Validate inputs
    if not os.path.isdir(args.dataset_root):
        print(f"Error: dataset_root '{args.dataset_root}' not found")
        sys.exit(1)

    # Setup GPU
    print("Initializing GPU-based face detector...")
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Running on device: {device}')

    mtcnn = MTCNN(keep_all=True, device=device)

    # Process each manipulation type
    total_faces = 0
    for manip_type in MANIPULATION_TYPES:
        print(f"\n{'='*60}")
        print(f"Processing Category: {manip_type}")
        print(f"{'='*60}")
        
        video_path_pattern = os.path.join(args.dataset_root, manip_type, '*.mp4')
        all_category_videos = glob.glob(video_path_pattern)
        
        if not all_category_videos:
            print(f"Warning: No videos found for '{manip_type}'. Skipping.")
            continue

        videos_to_process = all_category_videos[:args.num_per_category]
        print(f"Found {len(all_category_videos)} total videos. "
              f"Processing {len(videos_to_process)}.")

        # Create output directory for this category
        final_output_dir = os.path.join(args.output_dir, manip_type)
        os.makedirs(final_output_dir, exist_ok=True)

        # Process videos with progress bar
        pbar = tqdm(videos_to_process, desc=f"Processing {manip_type}")
        category_faces = 0
        for video_path in pbar:
            video_name = os.path.basename(video_path).split('.')[0]
            
            # Skip if already processed
            if any(video_name in f for f in os.listdir(final_output_dir)):
                continue

            faces = extract_faces_from_video(video_path, mtcnn, final_output_dir, video_name)
            category_faces += faces if faces else 0
            pbar.set_postfix_str(f"Faces: {category_faces}")
        
        print(f"Category '{manip_type}': Extracted {category_faces} faces")
        total_faces += category_faces

    print(f"\n{'='*60}")
    print(f"GPU-accelerated face extraction complete!")
    print(f"Total faces extracted: {total_faces}")
    print(f"Saved to: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
