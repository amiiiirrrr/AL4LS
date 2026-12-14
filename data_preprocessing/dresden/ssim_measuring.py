import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from collections import defaultdict

# Path to the folder containing images
IMAGE_FOLDER = "../../DeepLabV3Plus-Pytorch/datasets/data/dresden/VOCdevkit/VOC2007/JPEGImages"

# List of classes (note: some classes have underscores in their names)
classes = [
    'abdominal_wall', 'colon', 'inferior_mesenteric_artery', 'intestinal_veins', 'liver',
    'pancreas', 'small_intestine', 'spleen', 'stomach', 'ureter', 'vesicular_glands'
]

# Dictionary to group images by (class, video_id) e.g. ("abdominal_wall", "03")
video_groups = defaultdict(list)

# Iterate over the images in the folder
for filename in sorted(os.listdir(IMAGE_FOLDER)):
    if not filename.endswith('.png'):
        continue

    matched_class = None
    # Identify which class the filename belongs to by checking the prefix
    for cls in classes:
        if filename.startswith(cls + '_'):
            matched_class = cls
            break
    if matched_class is None:
        continue  # Skip files that don't belong to any of the classes

    # Remove the class prefix and the underscore.
    # The remaining format should be: <video_id>_image<frame_number>.png
    remaining = filename[len(matched_class) + 1:]
    parts = remaining.split('_')
    if len(parts) < 2:
        continue

    video_id = parts[0]  # e.g., "03" in "abdominal_wall_03_image03.png"
    
    # Process the frame part, which should be like "image03.png"
    frame_part = parts[1]
    if frame_part.startswith("image"):
        frame_str = frame_part[len("image"):]  # remove the "image" prefix
    else:
        frame_str = frame_part
    frame_str = frame_str.split('.')[0]  # remove file extension
    try:
        frame_num = int(frame_str)
    except ValueError:
        continue  # skip if frame number cannot be parsed

    # Group by (class, video_id)
    key = (matched_class, video_id)
    video_groups[key].append((frame_num, filename))

# Compute SSIM for consecutive frames in each video group
group_ssim_scores = {}
for key, frames in video_groups.items():
    # Sort frames by their frame number
    frames.sort(key=lambda x: x[0])
    scores = []
    for i in range(len(frames) - 1):
        _, file1 = frames[i]
        _, file2 = frames[i + 1]
        path1 = os.path.join(IMAGE_FOLDER, file1)
        path2 = os.path.join(IMAGE_FOLDER, file2)
        
        # Read images in grayscale
        img1 = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(path2, cv2.IMREAD_GRAYSCALE)
        if img1 is None or img2 is None:
            continue

        # Compute SSIM between the two images
        score, _ = ssim(img1, img2, full=True)
        scores.append(score)

    if scores:
        # Average SSIM for the current video group (e.g., abdominal_wall_03)
        group_ssim_scores[key] = np.mean(scores)

# Now group the video sequences by class and average the scores per class
class_ssim_scores = defaultdict(list)
for (cls, video_id), score in group_ssim_scores.items():
    class_ssim_scores[cls].append(score)

final_class_scores = {}
for cls, scores in class_ssim_scores.items():
    if scores:
        final_class_scores[cls] = np.mean(scores)

# Finally, compute an overall average SSIM across all classes
if final_class_scores:
    overall_score = np.mean(list(final_class_scores.values()))
else:
    overall_score = None

# Display the results
# print("SSIM Scores per Video Group:")
# for (cls, video_id), score in group_ssim_scores.items():
#     print(f"{cls}_{video_id}: {score:.4f}")

print("\nAverage SSIM per Class:")
for cls, score in final_class_scores.items():
    print(f"{cls}: {score:.4f}")

if overall_score is not None:
    print(f"\nOverall Average SSIM across all classes: {overall_score:.4f}")
else:
    print("\nNo valid SSIM scores computed.")
