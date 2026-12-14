import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from collections import defaultdict

# Path to the folder containing images
IMAGE_FOLDER = "../../DeepLabV3Plus-Pytorch/datasets/data/cholec_seg8k/VOCdevkit/VOC2007/JPEGImages"

# Function to extract video name and frame number from filename
def parse_filename(filename):
    parts = filename.split('_')
    video_name = parts[0]  # Example: "video01"
    frame_number = int(parts[2])  # Example: "80" from "video01_frame_80_endo.png"
    return video_name, frame_number

# Load all images and group them by video
video_frames = defaultdict(list)

for filename in sorted(os.listdir(IMAGE_FOLDER)):
    if filename.endswith('.png'):  # Ensure it's an image file
        video_name, frame_number = parse_filename(filename)
        video_frames[video_name].append((frame_number, filename))

# Compute SSIM for consecutive frames in each video
video_ssim_scores = {}

for video, frames in video_frames.items():
    frames.sort()  # Sort by frame number
    ssim_scores = []

    for i in range(len(frames) - 1):
        _, img1_name = frames[i]
        _, img2_name = frames[i + 1]

        # Read images in grayscale
        img1 = cv2.imread(os.path.join(IMAGE_FOLDER, img1_name), cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(os.path.join(IMAGE_FOLDER, img2_name), cv2.IMREAD_GRAYSCALE)

        if img1 is None or img2 is None:
            continue  # Skip if any image is missing or unreadable

        # Compute SSIM
        score, _ = ssim(img1, img2, full=True)
        ssim_scores.append(score)

    if ssim_scores:
        video_ssim_scores[video] = np.mean(ssim_scores)  # Average SSIM per video

# Compute final similarity score across all videos
if video_ssim_scores:
    final_similarity_score = np.mean(list(video_ssim_scores.values()))
else:
    final_similarity_score = None

# Print results
for video, score in video_ssim_scores.items():
    print(f"Average SSIM for {video}: {score:.4f}")

if final_similarity_score is not None:
    print(f"\nFinal Average SSIM across all videos: {final_similarity_score:.4f}")
else:
    print("\nNo valid SSIM scores computed.")
