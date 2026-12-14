import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from collections import defaultdict

# Path to the folder containing images
IMAGE_FOLDER = "../../DeepLabV3Plus-Pytorch/datasets/data/robotic/VOCdevkit/VOC2007/JPEGImages"

# Dictionary to group frames by sequence (video)
sequences = defaultdict(list)

# Iterate over the image files in the folder
for filename in sorted(os.listdir(IMAGE_FOLDER)):
    if not filename.endswith('.png'):
        continue

    # Check if filename follows the expected pattern: "seq_X_frameYYY.png"
    if "_frame" not in filename:
        continue

    # Split the filename into sequence name and frame part.
    # For example, "seq_1_frame000.png" becomes: video_name = "seq_1", frame_part = "000.png"
    video_name, frame_part = filename.split("_frame", 1)
    
    # Remove the file extension and convert the frame number to integer
    frame_str = frame_part.split('.')[0]
    try:
        frame_number = int(frame_str)
    except ValueError:
        continue  # Skip if the frame number is not a valid integer

    # Group frames by video/sequence name
    sequences[video_name].append((frame_number, filename))

# Compute SSIM for consecutive frames in each sequence
sequence_ssim_scores = {}

for seq_name, frames in sequences.items():
    # Sort frames based on frame number
    frames.sort(key=lambda x: x[0])
    ssim_scores = []
    
    # Compute SSIM for each consecutive frame pair
    for i in range(len(frames) - 1):
        _, file1 = frames[i]
        _, file2 = frames[i + 1]
        
        # Full paths for the images
        path1 = os.path.join(IMAGE_FOLDER, file1)
        path2 = os.path.join(IMAGE_FOLDER, file2)
        
        # Read images in grayscale
        img1 = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(path2, cv2.IMREAD_GRAYSCALE)
        if img1 is None or img2 is None:
            continue  # Skip if either image cannot be read
        
        # Calculate SSIM between the two images
        score, _ = ssim(img1, img2, full=True)
        ssim_scores.append(score)
    
    # Average the SSIM scores for this sequence if any valid pairs were computed
    if ssim_scores:
        sequence_ssim_scores[seq_name] = np.mean(ssim_scores)

# Compute the overall average SSIM score across all sequences
if sequence_ssim_scores:
    overall_ssim = np.mean(list(sequence_ssim_scores.values()))
else:
    overall_ssim = None

# Display the results
print("SSIM Scores per Sequence:")
for seq, score in sequence_ssim_scores.items():
    print(f"{seq}: {score:.4f}")

if overall_ssim is not None:
    print(f"\nOverall Average SSIM across all sequences: {overall_ssim:.4f}")
else:
    print("\nNo valid SSIM scores computed.")
