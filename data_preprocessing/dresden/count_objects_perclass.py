import os
import shutil
import random
import numpy as np
from PIL import Image
from collections import defaultdict

def create_palette(num_classes):
    """Creates a color palette for the segmentation masks."""
    # Generate a color palette with num_classes colors
    palette = [0] * 768  # 256 * 3
    cmap = voc_cmap()  # Use the VOC colormap or define your own
    for i in range(num_classes):
        palette[i * 3 + 0] = cmap[i][0]
        palette[i * 3 + 1] = cmap[i][1]
        palette[i * 3 + 2] = cmap[i][2]
    return palette

def voc_cmap():
    """Creates the PASCAL VOC colormap."""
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

def merge_multilabel_masks(mask_paths, class_to_index):
    """
    Merges multiple binary masks into a single mask with class indices.
    Returns a PIL Image object instead of writing to a file.
    """
    merged_mask = None
    for mask_path in mask_paths:
        filename = os.path.basename(mask_path)  # e.g., 'mask00_small_intestine.png'
        # Remove 'mask' and split by '_'
        name_without_prefix = filename.replace('mask', '', 1)  # '00_small_intestine.png'
        name_parts = name_without_prefix.split('_')
        if len(name_parts) < 2:
            print(f"Unexpected mask filename format: {filename}")
            continue
        # The class name is everything after the image number, joined by '_'
        class_name_with_ext = '_'.join(name_parts[1:])  # 'small_intestine.png'
        class_name = os.path.splitext(class_name_with_ext)[0]  # 'small_intestine'
        class_idx = class_to_index.get(class_name)
        if class_idx is None:
            print(f"Unknown class {class_name} in {mask_path}")
            continue
        mask = Image.open(mask_path).convert('L')
        mask = np.array(mask)
        mask = np.where(mask > 0, class_idx, 0)
        if merged_mask is None:
            merged_mask = mask
        else:
            merged_mask = np.maximum(merged_mask, mask)
    if merged_mask is None:
        print(f"No masks were merged.")
        return None
    merged_mask = Image.fromarray(merged_mask.astype(np.uint8))
    return merged_mask

def process_dataset(root_dir, output_dir):
    # Define the list of classes
    classes = [
        'abdominal_wall', 'colon', 'inferior_mesenteric_artery', 'intestinal_veins', 'liver',
        'pancreas', 'small_intestine', 'spleen', 'stomach', 'ureter', 'vesicular_glands'
    ]
    # Map each class to an index (starting at 1) and define background as 0
    class_to_index = {cls_name: idx + 1 for idx, cls_name in enumerate(classes)}
    class_to_index['background'] = 0  # Background class
    num_classes = len(class_to_index)

    palette = create_palette(num_classes)

    # Create VOC directories
    voc_dirs = ['JPEGImages', 'SegmentationClass', 'ImageSets/Segmentation']
    for dir_name in voc_dirs:
        os.makedirs(os.path.join(output_dir, dir_name), exist_ok=True)

    image_id_list = []
    video_to_images = defaultdict(list)

    # Initialize object counts for each class (including background if desired)
    # (In this case, only the classes defined in class_to_index will be counted.)
    object_counts = {cls: 0 for cls in class_to_index.keys()}

    # Process each class directory in the root dataset
    for cls_name in os.listdir(root_dir):
        cls_dir = os.path.join(root_dir, cls_name)
        if not os.path.isdir(cls_dir):
            continue

        for video_name in os.listdir(cls_dir):
            video_dir = os.path.join(cls_dir, video_name)
            if not os.path.isdir(video_dir):
                continue

            images = sorted([f for f in os.listdir(video_dir) if f.startswith('image') and f.endswith('.png')])
            # Note: The 'masks' list is not used further because we lookup mask files per image.
            for image_name in images:
                image_id = f"{cls_name}_{video_name}_{image_name.split('.')[0]}"
                image_path = os.path.join(video_dir, image_name)
                dest_image_path = os.path.join(output_dir, 'JPEGImages', f"{image_id}.png")

                # Resize image to 720x576
                with Image.open(image_path) as img:
                    resized_img = img.resize((720, 576), Image.ANTIALIAS)
                    resized_img.save(dest_image_path)

                if cls_name != 'multilabel':
                    # Single-class mask
                    mask_name = image_name.replace('image', 'mask')
                    mask_path = os.path.join(video_dir, mask_name)
                    if not os.path.exists(mask_path):
                        print(f"Mask not found for image {image_name} in {video_dir}")
                        continue
                    # Count this object for the current class
                    object_counts[cls_name] += 1

                    mask = Image.open(mask_path).convert('L')
                    mask = np.array(mask)
                    mask = np.where(mask > 0, class_to_index[cls_name], 0).astype(np.uint8)
                    mask_img = Image.fromarray(mask)
                else:
                    # Multilabel masks: there may be several mask files per image.
                    base_name = image_name.replace('image', 'mask').split('.')[0]
                    mask_paths = [os.path.join(video_dir, f) for f in os.listdir(video_dir)
                                  if f.startswith(f"{base_name}_") and f.endswith('.png')]
                    if not mask_paths:
                        print(f"No masks found for image {image_name} in {video_dir}")
                        continue

                    # For each mask file, extract its class name and update the count.
                    for mp in mask_paths:
                        filename = os.path.basename(mp)  # e.g., 'mask00_small_intestine.png'
                        name_without_prefix = filename.replace('mask', '', 1)
                        name_parts = name_without_prefix.split('_')
                        if len(name_parts) < 2:
                            print(f"Unexpected mask filename format: {filename}")
                            continue
                        class_name_with_ext = '_'.join(name_parts[1:])
                        class_name_extracted = os.path.splitext(class_name_with_ext)[0]
                        if class_name_extracted in class_to_index:
                            object_counts[class_name_extracted] += 1
                        else:
                            print(f"Unknown class {class_name_extracted} in {mp}")

                    mask_img = merge_multilabel_masks(mask_paths, class_to_index)
                    if mask_img is None:
                        continue

                # Apply palette and resize mask to 720x576
                mask_img = mask_img.convert('P')
                mask_img.putpalette(palette)
                mask_img = mask_img.resize((720, 576), Image.NEAREST)
                mask_img.save(os.path.join(output_dir, 'SegmentationClass', f"{image_id}.png"))

                image_id_list.append((video_name, image_id))
                video_to_images[video_name].append(image_id)

    # Split data based on videos
    videos = list(video_to_images.keys())
    random.shuffle(videos)
    total_videos = len(videos)
    init_count = max(1, int(0.1 * total_videos))
    val_count = max(1, int(0.3 * total_videos))

    init_videos = videos[:init_count]
    val_videos = videos[init_count:init_count + val_count]
    cycles_videos = videos[init_count + val_count:]

    # Write to text files for each split
    splits = {
        'init.txt': init_videos,
        'val.txt': val_videos,
        'cycles.txt': cycles_videos
    }

    for split_name, video_list in splits.items():
        with open(os.path.join(output_dir, 'ImageSets', 'Segmentation', split_name), 'w') as f:
            for video in video_list:
                for image_id in video_to_images[video]:
                    f.write(f"{image_id}\n")

    # Print the number of objects per class
    print("\nNumber of objects per class:")
    for cls, count in sorted(object_counts.items()):
        print(f"{cls}: {count}")

if __name__ == '__main__':
    root_dir = '/media/data2/amir/Seg_data/Dresden'  # Your dataset path
    output_dir = 'VOCdevkit/VOC2007'                # Desired output path
    process_dataset(root_dir, output_dir)
