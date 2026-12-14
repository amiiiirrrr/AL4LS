import os
import random
import shutil
import json
from PIL import Image
import numpy as np
from scipy.ndimage import label  # used for connected component analysis

def main(
    dataset_root, 
    voc_root, 
    labels_json_path, 
    init_ratio=0.2,   # 20% of the non-val sequences
    val_ratio=0.3,    # (ignored since val is fixed)
    seed=42
):
    """
    Convert the EndoVis2018 (robotic_scene_seg) style dataset into 
    a PASCAL VOC 2007 style dataset with colored segmentation masks.

    We will:
      - Use a FIXED list of sequences for validation: ['seq_4', 'seq_14', 'seq_2', 'seq_3']
      - Split the rest into init (20%) and cycles (80%)
      - Remap classes from original 0..11 to new 0..9, merging 8 and 11 into 0, 
        and shifting 9->8, 10->9. The final dataset has 10 classes total.

    Args:
        dataset_root (str): Path to 'endovis2018_robotic_scene_seg' directory.
        voc_root (str): Path where the new VOC2007 folder will be created.
        labels_json_path (str): Path to 'labels.json'.
        init_ratio (float): Fraction of non-validation sequences for init set.
        val_ratio (float): Ignored because we have a fixed val set.
        seed (int): Random seed for reproducibility.
    """
    random.seed(seed)

    # 1. Define the reindexing dict: old_class -> new_class
    #    This merges 8 and 11 -> 0, shifts 9->8, 10->9.
    #    => final classes are 0..9
    remap_dict = {
        0: 0,
        1: 1,
        2: 2,
        3: 3,
        4: 4,
        5: 5,
        6: 6,
        7: 7,
        8: 0,   # merged into background
        9: 8,
        10: 9,
        11: 0   # merged into background
    }

    # 2. Load label definitions (just to build color->class_id)
    with open(labels_json_path, 'r') as f:
        label_defs = json.load(f)

    color_to_class_id = {}
    for label_def in label_defs:
        color_tuple = tuple(label_def["color"])  # (R, G, B)
        class_id = label_def["classid"]
        color_to_class_id[color_tuple] = class_id

    # 3. Prepare PASCAL VOC folder structure
    voc_dir = os.path.join(voc_root, "VOC2007")
    jpegimages_dir = os.path.join(voc_dir, "JPEGImages")
    segclass_dir = os.path.join(voc_dir, "SegmentationClass")
    imagesets_seg_dir = os.path.join(voc_dir, "ImageSets", "Segmentation")

    os.makedirs(jpegimages_dir, exist_ok=True)
    os.makedirs(segclass_dir, exist_ok=True)
    os.makedirs(imagesets_seg_dir, exist_ok=True)

    # 4. Gather all sequences
    all_seq_paths = []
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
                all_seq_paths.append(seq_path)

    # 5. Fixed val set
    fixed_val_names = ['seq_4', 'seq_14', 'seq_2', 'seq_3']

    val_seqs = []
    other_seqs = []
    for seq_path in all_seq_paths:
        seq_basename = os.path.basename(seq_path)
        if seq_basename in fixed_val_names:
            val_seqs.append(seq_path)
        else:
            other_seqs.append(seq_path)

    # Shuffle the "other" sequences
    random.shuffle(other_seqs)

    total_other = len(other_seqs)
    init_count = int(round(total_other * init_ratio))

    init_seqs = other_seqs[:init_count]
    cycles_seqs = other_seqs[init_count:]

    init_list = []
    val_list = []
    cycles_list = []

    # 6. Create palette (still a 256-entry VOC palette, though we only use 10 real classes now)
    palette = create_voc_palette()

    # 7. Helper function to process sequences
    def process_sequence_list(seq_paths, subset_list):
        for seq_path in seq_paths:
            seq_name = os.path.basename(seq_path)
            labels_dir = os.path.join(seq_path, "labels")
            frames_dir = os.path.join(seq_path, "left_frames")

            if not os.path.isdir(frames_dir):
                continue

            frame_files = sorted(os.listdir(frames_dir))
            for frame_file in frame_files:
                if not frame_file.lower().endswith(".png"):
                    continue

                base_name = f"{seq_name}_{os.path.splitext(frame_file)[0]}"
                src_img_path = os.path.join(frames_dir, frame_file)
                dst_img_path = os.path.join(jpegimages_dir, base_name + ".png")
                shutil.copyfile(src_img_path, dst_img_path)

                label_file_path = os.path.join(labels_dir, frame_file)
                if os.path.exists(label_file_path):
                    seg_img = Image.open(label_file_path).convert("RGB")
                    seg_array = np.array(seg_img, dtype=np.uint8)

                    # Build the class map
                    class_map = np.zeros(seg_array.shape[:2], dtype=np.uint8)
                    for c_tuple, old_c_id in color_to_class_id.items():
                        mask = (
                            (seg_array[:, :, 0] == c_tuple[0]) &
                            (seg_array[:, :, 1] == c_tuple[1]) &
                            (seg_array[:, :, 2] == c_tuple[2])
                        )
                        # Reindex old_c_id -> new_c_id
                        new_c_id = remap_dict[old_c_id]
                        class_map[mask] = new_c_id

                    class_map_pil = Image.fromarray(class_map, mode='P')
                    class_map_pil.putpalette(palette)

                    dst_seg_path = os.path.join(segclass_dir, base_name + ".png")
                    class_map_pil.save(dst_seg_path, format="PNG")
                else:
                    # No label => create empty background
                    w, h = Image.open(src_img_path).size
                    empty_label = Image.new("P", (w, h), color=0)
                    empty_label.putpalette(palette)
                    dst_seg_path = os.path.join(segclass_dir, base_name + ".png")
                    empty_label.save(dst_seg_path, format="PNG")

                subset_list.append(base_name)

    # Process init, val, cycles
    process_sequence_list(init_seqs, init_list)
    process_sequence_list(val_seqs, val_list)
    process_sequence_list(cycles_seqs, cycles_list)

    # 8. Write out splits
    with open(os.path.join(imagesets_seg_dir, "init.txt"), "w") as f:
        f.write("\n".join(init_list))
    with open(os.path.join(imagesets_seg_dir, "val.txt"), "w") as f:
        f.write("\n".join(val_list))
    with open(os.path.join(imagesets_seg_dir, "cycles.txt"), "w") as f:
        f.write("\n".join(cycles_list))

    print("\nConversion complete!")
    print(f"init count: {len(init_list)}")
    print(f"val count: {len(val_list)}  (fixed val: {fixed_val_names})")
    print(f"cycles count: {len(cycles_list)}")
    print("Final label IDs are now 0..9. Make sure your model is configured with num_classes=10!")

def create_voc_palette():
    """Create a standard VOC palette (256*3)."""
    palette_size = 256 * 3
    palette = [0] * palette_size
    cmap = voc_cmap()  
    for i in range(256):
        palette[i*3+0] = cmap[i][0]
        palette[i*3+1] = cmap[i][1]
        palette[i*3+2] = cmap[i][2]
    return palette

def voc_cmap():
    """PASCAL VOC colormap (256 x 3)."""
    cmap = np.zeros((256, 3), dtype=int)
    for i in range(256):
        r = g = b = 0
        c = i
        for j in range(8):
            r |= ((c & 1) << (7 - j))
            g |= (((c >> 1) & 1) << (7 - j))
            b |= (((c >> 2) & 1) << (7 - j))
            c >>= 3
        cmap[i] = [r, g, b]
    return cmap

def count_objects_per_class(segmentation_dir, count_background=False):
    """
    Count the number of objects per class in the segmentation masks by 
    performing connected component analysis on each mask image.

    Args:
        segmentation_dir (str): Path to the directory containing segmentation mask images.
        count_background (bool): Whether to count background (class 0) as an object.
                                  (Default: False)

    Returns:
        dict: A dictionary mapping class IDs (int) to the total count of objects.
    """
    object_counts = {}
    # Loop over all PNG segmentation masks
    for filename in os.listdir(segmentation_dir):
        if not filename.lower().endswith(".png"):
            continue
        mask_path = os.path.join(segmentation_dir, filename)
        mask_img = Image.open(mask_path)
        mask_array = np.array(mask_img)
        # Get unique classes present in this mask
        unique_classes = np.unique(mask_array)
        # Use an 8-connected neighborhood (note: using `int` instead of deprecated `np.int`)
        structure = np.ones((3, 3), dtype=int)
        for cls in unique_classes:
            if (cls == 0) and (not count_background):
                continue
            binary_mask = (mask_array == cls)
            # Label connected components
            labeled_array, num_features = label(binary_mask, structure=structure)
            object_counts[cls] = object_counts.get(cls, 0) + num_features
    return object_counts

if __name__ == "__main__":
    dataset_root = "/media/data2/amir/Seg_data/endovis2018_robotic_scene_seg"  # <-- change as needed
    voc_root = "VOCdevkit"  # <-- change as needed
    labels_json_path = os.path.join(dataset_root, "labels.json")
    
    # Convert the dataset into VOC format
    main(
        dataset_root=dataset_root,
        voc_root=voc_root,
        labels_json_path=labels_json_path,
        init_ratio=0.2,  # 20% of non-val sequences
        val_ratio=0.3,   # fixed val is used
        seed=42
    )
    
    # After conversion, count the number of objects per class from the segmentation masks.
    segclass_dir = os.path.join(voc_root, "VOC2007", "SegmentationClass")
    counts = count_objects_per_class(segclass_dir, count_background=False)
    print("\nNumber of objects per class (excluding background):")
    for cls_id, count in sorted(counts.items()):
        print(f"Class {cls_id}: {count}")
