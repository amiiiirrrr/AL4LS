import os
import shutil
import random
from PIL import Image
import numpy as np

def create_palette(num_classes):
    """Creates a color palette for the segmentation masks."""
    # Although we have fewer classes, we keep the standard 256-color palette for VOC.
    palette = [0] * 768  # 256 * 3
    cmap = voc_cmap()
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

def main():
    # Paths
    dataset_dir = '/media/data2/amir/Seg_data/endoscapes'
    images_dir = os.path.join(dataset_dir, 'all')
    masks_dir = os.path.join(dataset_dir, 'semseg')
    seg_label_map_path = os.path.join(dataset_dir, 'seg_label_map.txt')
    
    voc_dir = 'VOCdevkit/VOC2007'
    voc_images_dir = os.path.join(voc_dir, 'JPEGImages')
    voc_masks_dir = os.path.join(voc_dir, 'SegmentationClass')
    voc_image_sets_dir = os.path.join(voc_dir, 'ImageSets/Segmentation')

    # Create directories if they don't exist
    os.makedirs(voc_images_dir, exist_ok=True)
    os.makedirs(voc_masks_dir, exist_ok=True)
    os.makedirs(voc_image_sets_dir, exist_ok=True)

    # Read the class names
    with open(seg_label_map_path, 'r') as f:
        classes = [line.strip() for line in f.readlines()]
    num_classes = len(classes)  # Should be 7

    # Create the palette
    palette = create_palette(num_classes)

    # Get list of mask filenames (only these will be processed)
    mask_filenames = [f for f in os.listdir(masks_dir) if f.endswith('.png')]
    image_filenames = [os.path.splitext(f)[0] + '.jpg' for f in mask_filenames if os.path.splitext(f)[0] + '.jpg' in os.listdir(images_dir)]

    # Build a mapping from video numbers to filenames
    video_to_files = {}
    for filename in mask_filenames:
        base_filename = os.path.splitext(filename)[0]
        video_num = base_filename.split('_')[0]
        image_filename = base_filename + '.jpg'
        if image_filename in os.listdir(images_dir):
            video_to_files.setdefault(video_num, []).append(base_filename)

    # Get the unique video numbers
    video_numbers = list(video_to_files.keys())
    random.shuffle(video_numbers)

    num_videos = len(video_numbers)
    num_init = max(1, int(0.2 * num_videos))
    num_val = max(1, int(0.3 * num_videos))
    num_cycles = num_videos - num_init - num_val

    init_videos = video_numbers[:num_init]
    val_videos = video_numbers[num_init:num_init+num_val]
    cycles_videos = video_numbers[num_init+num_val:]

    # For each set, collect the filenames
    init_filenames = []
    val_filenames = []
    cycles_filenames = []

    for video_num in init_videos:
        init_filenames.extend(video_to_files[video_num])
    for video_num in val_videos:
        val_filenames.extend(video_to_files[video_num])
    for video_num in cycles_videos:
        cycles_filenames.extend(video_to_files[video_num])

    # A global set to hold all pixel values found in mask images after conversion
    global_pixel_values = set()

    # Process images and masks
    all_filenames = init_filenames + val_filenames + cycles_filenames
    for base_filename in all_filenames:
        image_filename_jpg = base_filename + '.jpg'
        image_filename_png = base_filename + '.png'
        mask_filename = base_filename + '.png'
        image_path_jpg = os.path.join(images_dir, image_filename_jpg)
        mask_path = os.path.join(masks_dir, mask_filename)

        if not os.path.exists(image_path_jpg) or not os.path.exists(mask_path):
            continue

        # Open image and save as PNG
        image = Image.open(image_path_jpg)
        image_save_path = os.path.join(voc_images_dir, image_filename_png)
        image.save(image_save_path)

        # Process mask
        mask = Image.open(mask_path)
        mask_np = np.array(mask)

        # Any pixel not in [0..6] is considered background and set to 0
        mask_np[mask_np >= num_classes] = 0

        # Now gather unique pixel values after conversion
        unique_vals = np.unique(mask_np)
        global_pixel_values.update(unique_vals.tolist())

        # Convert back to PIL Image in 'P' mode and save
        mask = Image.fromarray(mask_np.astype(np.uint8), mode='P')
        mask.putpalette(palette)
        mask_save_path = os.path.join(voc_masks_dir, mask_filename)
        mask.save(mask_save_path)

    def save_filenames(filenames, txt_path):
        names = sorted(filenames)
        with open(txt_path, 'w') as f:
            for name in names:
                f.write(name + '\n')

    save_filenames(init_filenames, os.path.join(voc_image_sets_dir, 'init.txt'))
    save_filenames(val_filenames, os.path.join(voc_image_sets_dir, 'val.txt'))
    save_filenames(cycles_filenames, os.path.join(voc_image_sets_dir, 'cycles.txt'))

    # Print the unique pixel values from the converted masks
    global_pixel_values_list = sorted(global_pixel_values)
    print("Unique pixel values found in the converted masks:", global_pixel_values_list)

if __name__ == '__main__':
    main()
