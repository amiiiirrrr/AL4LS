import os
import json
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def analyze_class_distribution(dataset_root, labels_json_path, save_fig_path=None):
    """
    Parses the dataset to see which classes appear in each sequence (video).
    Then creates (and optionally saves) a heatmap of class presence/absence or counts.

    Args:
        dataset_root (str): Path to the root directory 
                            (e.g. 'endovis2018_robotic_scene_seg').
        labels_json_path (str): Path to 'labels.json'.
        save_fig_path (str): File path to save the figure (e.g. 'class_presence_heatmap.png').
                             If None, the figure won't be saved.
    """

    # 1. Load label definitions (color -> class_id).
    with open(labels_json_path, 'r') as f:
        label_defs = json.load(f)

    color_to_class_id = {}
    for label_def in label_defs:
        color_tuple = tuple(label_def["color"])  # e.g. (R, G, B)
        class_id = label_def["classid"]
        color_to_class_id[color_tuple] = class_id

    num_classes = len(label_defs)  # e.g. 12 total classes

    # 2. Gather all sequences
    seq_paths = []
    for release_folder in sorted(os.listdir(dataset_root)):
        if not release_folder.startswith("miccai_challenge_release_"):
            continue
        release_path = os.path.join(dataset_root, release_folder)
        if not os.path.isdir(release_path):
            continue
        
        for seq_folder in sorted(os.listdir(release_path)):
            if not seq_folder.startswith("seq_"):
                continue
            seq_path = os.path.join(release_path, seq_folder)
            if os.path.isdir(seq_path):
                seq_paths.append(seq_path)

    # 3. Count class occurrences per sequence
    seq2class_count = {}
    seq_names = []

    for seq_path in seq_paths:
        seq_name = os.path.basename(seq_path)  # e.g. "seq_1"
        seq_names.append(seq_name)

        labels_dir = os.path.join(seq_path, "labels")
        if not os.path.isdir(labels_dir):
            # If there's no labels folder, skip
            seq2class_count[seq_name] = np.zeros(num_classes, dtype=int)
            continue

        class_count = np.zeros(num_classes, dtype=int)

        for label_file in sorted(os.listdir(labels_dir)):
            if not label_file.lower().endswith(".png"):
                continue

            label_path = os.path.join(labels_dir, label_file)
            seg_img = Image.open(label_path).convert("RGB")
            seg_array = np.array(seg_img, dtype=np.uint8)

            # Convert color-coded mask to class IDs
            for color_tuple, c_id in color_to_class_id.items():
                r, g, b = color_tuple
                mask = (
                    (seg_array[:, :, 0] == r) &
                    (seg_array[:, :, 1] == g) &
                    (seg_array[:, :, 2] == b)
                )
                # If at least one pixel matches, count that frame for this class
                if mask.any():
                    class_count[c_id] += 1

        seq2class_count[seq_name] = class_count

    # 4. Build presence/absence matrix
    seq_names_sorted = sorted(seq2class_count.keys())
    data_matrix = []
    for s in seq_names_sorted:
        counts = seq2class_count[s]
        presence = (counts > 0).astype(int)
        data_matrix.append(presence)

    data_matrix = np.array(data_matrix, dtype=int)  # shape = (num_seqs, num_classes)

    # 5. Plot the heatmap
    plt.figure(figsize=(8, 6))
    plt.imshow(data_matrix, cmap='Greens', aspect='auto')

    plt.title("Class Presence in Each Sequence")
    plt.xlabel("Class ID")
    plt.ylabel("Sequence")

    # Label x-axis with class IDs
    plt.xticks(ticks=range(num_classes), labels=[str(i) for i in range(num_classes)])
    # Label y-axis with seq names
    plt.yticks(ticks=range(len(seq_names_sorted)), labels=seq_names_sorted)

    cbar = plt.colorbar(label="1 = present, 0 = absent", fraction=0.046, pad=0.04)

    plt.tight_layout()

    # 6. Save figure (if a path is provided)
    if save_fig_path:
        plt.savefig(save_fig_path, dpi=200, bbox_inches='tight')
        print(f"Figure saved to {save_fig_path}")

    # 7. Show the figure
    plt.show()

    # 8. Print a simple summary
    print("\nClass Presence per Sequence:")
    for s in seq_names_sorted:
        counts = seq2class_count[s]
        present_classes = [idx for idx, c_val in enumerate(counts) if c_val > 0]
        print(f" - {s} has classes: {present_classes}")


if __name__ == "__main__":
    # Example usage
    dataset_root = "/media/data2/amir/Seg_data/endovis2018_robotic_scene_seg"  
    labels_json_path = os.path.join(dataset_root, "labels.json")

    analyze_class_distribution(
        dataset_root=dataset_root,
        labels_json_path=labels_json_path,
        save_fig_path="class_presence_heatmap.png"  # or None if you don't want to save
    )
