import os
import json
import base64
import random
import zlib
from io import BytesIO

import numpy as np
from PIL import Image

def create_palette(num_classes):
    """Creates a color palette for the segmentation masks."""
    # Generate a color palette with num_classes colors
    palette = [0] * 768  # 256 * 3
    cmap = voc_cmap()  # Use the VOC colormap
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

def print_object_counts(object_counts):
    """Prints the number of objects per class."""
    print("\nNumber of objects per class:")
    for class_title, count in sorted(object_counts.items()):
        print(f"{class_title}: {count}")

def convert_to_voc2007_format(input_dir, output_dir):
    # Define input directories
    ann_dir = os.path.join(input_dir, 'ann')
    img_dir = os.path.join(input_dir, 'img')
    
    # Define output directories
    voc2007_dir = os.path.join(output_dir, 'VOCdevkit', 'VOC2007')
    jpeg_images_dir = os.path.join(voc2007_dir, 'JPEGImages')
    segmentation_class_dir = os.path.join(voc2007_dir, 'SegmentationClass')
    image_sets_segmentation_dir = os.path.join(voc2007_dir, 'ImageSets', 'Segmentation')
    
    # Create necessary directories
    os.makedirs(jpeg_images_dir, exist_ok=True)
    os.makedirs(segmentation_class_dir, exist_ok=True)
    os.makedirs(image_sets_segmentation_dir, exist_ok=True)
    
    # Read meta.json to get class mappings
    with open(os.path.join(os.path.dirname(input_dir), 'meta.json')) as f:
        meta = json.load(f)

    classes = meta['classes']

    # Classes to consider as background
    classes_to_bg = {'black background', 'liver ligament', 'hepatic vein', 'cystic duct', 'blood', 'connective tissue'}

    # Create mappings from class IDs to labels and titles
    class_ids_to_labels = {}
    class_ids_to_titles = {}
    label_counter = 1  # Start labels from 1
    for cls in classes:
        class_id = cls['id']
        title = cls['title']
        class_ids_to_titles[class_id] = title
        if title in classes_to_bg:
            # Assign label 0 to these classes
            class_ids_to_labels[class_id] = 0
        else:
            # Assign labels starting from 1 to other classes
            class_ids_to_labels[class_id] = label_counter
            label_counter += 1
    print('class_ids_to_labels', class_ids_to_labels)
    num_classes = label_counter  # Total number of classes including background
    palette = create_palette(num_classes)
    
    # Initialize a dictionary to count objects per class (for all classes)
    object_counts = {cls['title']: 0 for cls in classes}

    # Get list of image files
    image_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]
    print(f'Found {len(image_files)} images.')

    image_ids = []
    video_to_images = {}
    # Dictionary to track objects per video
    video_to_objects = {}

    for img_filename in image_files:
        img_id = os.path.splitext(img_filename)[0]
        image_ids.append(img_id)
        img_path = os.path.join(img_dir, img_filename)
        ann_path = os.path.join(ann_dir, img_filename + '.json')

        # Extract video ID from the filename (e.g., 'video01_frame_YY_endo.png')
        video_id = img_filename.split('_')[0]  # 'video01'
        if video_id not in video_to_images:
            video_to_images[video_id] = []
        video_to_images[video_id].append(img_id)

        # Initialize the set for objects if not existing
        if video_id not in video_to_objects:
            video_to_objects[video_id] = set()

        # Open image to get dimensions
        with Image.open(img_path) as img:
            width, height = img.size

            # Initialize the mask image
            mask = np.zeros((height, width), dtype=np.uint8)

            # Save image to JPEGImages
            img.save(os.path.join(jpeg_images_dir, img_filename))

        # Check if annotation file exists
        if not os.path.exists(ann_path):
            print(f'Annotation file not found for {img_filename}')
            continue

        # Read annotation file
        with open(ann_path) as f:
            ann = json.load(f)

        # Process each object in the annotation
        for obj in ann['objects']:
            class_id = obj['classId']
            label = class_ids_to_labels.get(class_id)
            if label is None:
                print(f'Unknown class_id {class_id} in {ann_path}')
                continue

            # Update object count for the class
            # (this counts all objects, even those considered as background)
            object_counts[class_ids_to_titles[class_id]] += 1

            # Add object title to video_to_objects
            video_to_objects[video_id].add(class_ids_to_titles[class_id])

            # Get bitmap data
            bitmap = obj['bitmap']
            data = bitmap['data']
            origin = bitmap['origin']
            x0, y0 = map(int, origin)

            # Decode base64 data and decompress using zlib
            try:
                img_data = base64.b64decode(data)
                decompressed_data = zlib.decompress(img_data)
                bitmap_img = Image.open(BytesIO(decompressed_data))
            except Exception as e:
                print(f'Error processing bitmap in {ann_path}: {e}')
                continue

            bitmap_arr = np.array(bitmap_img)

            # Create mask from bitmap
            if bitmap_arr.ndim == 2:
                bitmap_mask = bitmap_arr > 0
            elif bitmap_arr.ndim == 3:
                if bitmap_arr.shape[2] == 4:
                    alpha_channel = bitmap_arr[:, :, 3]
                    bitmap_mask = alpha_channel > 0
                else:
                    bitmap_mask = np.any(bitmap_arr[:, :, :3] > 0, axis=2)
            else:
                print(f'Unexpected bitmap shape: {bitmap_arr.shape} in {ann_path}')
                continue

            h_mask, w_mask = bitmap_mask.shape
            x1 = min(x0 + w_mask, width)
            y1 = min(y0 + h_mask, height)
            x0 = max(x0, 0)
            y0 = max(y0, 0)

            # Apply bitmap to mask
            mask_region = mask[y0:y1, x0:x1]
            bitmap_region = bitmap_mask[0:(y1 - y0), 0:(x1 - x0)]

            if label == 0:
                # For background, ensure we don't overwrite existing labels
                mask_region[bitmap_region & (mask_region == 0)] = 0
            else:
                # For other classes, overwrite background and lower priority classes
                mask_region[bitmap_region] = label

            mask[y0:y1, x0:x1] = mask_region

        # Save mask image with palette
        mask_img = Image.fromarray(mask, mode='P')
        mask_img.putpalette(palette)
        mask_img.save(os.path.join(segmentation_class_dir, img_filename))

    # Fixed val videos
    fixed_val_videos = ['video12', 'video17', 'video48', 'video55']

    video_ids = list(video_to_images.keys())
    # Remove fixed val videos from the pool
    fixed_val_set = [v for v in fixed_val_videos if v in video_ids]
    for v in fixed_val_set:
        video_ids.remove(v)

    random.shuffle(video_ids)
    total_videos = len(video_ids)
    # Now 10% init from remaining videos, and rest cycles
    init_split = int(0.1 * total_videos)
    init_videos = video_ids[:init_split]
    cycles_videos = video_ids[init_split:]
    val_videos = fixed_val_set

    # Collect image IDs for each split
    init_image_ids = []
    for vid in init_videos:
        init_image_ids.extend(video_to_images[vid])

    val_image_ids = []
    for vid in val_videos:
        val_image_ids.extend(video_to_images[vid])

    cycles_image_ids = []
    for vid in cycles_videos:
        cycles_image_ids.extend(video_to_images[vid])

    # Write init.txt, val.txt, and cycles.txt
    with open(os.path.join(image_sets_segmentation_dir, 'init.txt'), 'w') as f:
        for img_id in init_image_ids:
            f.write(img_id + '\n')

    with open(os.path.join(image_sets_segmentation_dir, 'val.txt'), 'w') as f:
        for img_id in val_image_ids:
            f.write(img_id + '\n')

    with open(os.path.join(image_sets_segmentation_dir, 'cycles.txt'), 'w') as f:
        for img_id in cycles_image_ids:
            f.write(img_id + '\n')

    print('Conversion to VOC2007 format completed.')
    print(f'Init set: {len(init_videos)} videos, {len(init_image_ids)} images.')
    print(f'Validation set: {len(val_videos)} videos, {len(val_image_ids)} images.')
    print(f'Cycles set: {len(cycles_videos)} videos, {len(cycles_image_ids)} images.')

    # Print the objects per video
    for vid in sorted(video_to_objects.keys()):
        print(f"Video {vid}: {', '.join(sorted(video_to_objects[vid]))}")

    # Print the overall object counts per class
    print_object_counts(object_counts)

# Usage
input_dataset_dir = '/media/data2/amir/Seg_data/cholec_seg8k/ds'
output_dataset_dir = '.'  # Current directory

convert_to_voc2007_format(input_dataset_dir, output_dataset_dir)
