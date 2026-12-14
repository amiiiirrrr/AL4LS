import os
import argparse
import random
import numpy as np
from glob import glob

import torch
import torch.nn as nn
from torchvision import transforms as T
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm

import network
import utils
from datasets import VOCSegmentation  # adjust as needed
from metrics import StreamSegMetrics

# Use scikit-learn's TSNE under a different name to avoid collision
from sklearn.manifold import TSNE as SKTSNE


# ------------------------------------------------------------------------------
# Utility Functions
# ------------------------------------------------------------------------------
def read_image_list(txt_path):
    """
    Read a text file where each line is the image name (without extension or partial extension).
    Return a list of strings.
    """
    lines = []
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line)
    return lines

def write_image_list(txt_path, image_list):
    """
    Write the list of image names (one per line) to a text file.
    """
    with open(txt_path, 'w') as f:
        for name in image_list:
            f.write(name + '\n')

def get_full_image_paths(image_names, root_jpeg):
    """
    Return the full path (root_jpeg + image_name + .png) for each image in image_names.
    If your dataset uses .jpg, adjust accordingly.
    """
    return [os.path.join(root_jpeg, name + '.png') for name in image_names]


# ------------------------------------------------------------------------------
# TSNE_Extractor Class
# ------------------------------------------------------------------------------
class TSNE_Extractor:
    def __init__(self, args):
        self.args = args

    def extract_features(self, ckpt_path, unlabeled_paths, labeled_paths,
                         save_dir, num_classes):
        """
        Extract ASPP features for unlabeled and labeled images, saving them (and image paths) as .npz
        in save_dir. We do not overwrite 'results/'; we only read from the checkpoint.
        """
        os.makedirs(save_dir, exist_ok=True)

        # Output .npz paths
        unlabeled_npz = os.path.join(save_dir, 'unlabeled_features.npz')
        labeled_npz = os.path.join(save_dir, 'labeled_features.npz')

        # Setup model
        os.environ['CUDA_VISIBLE_DEVICES'] = self.args.gpu_id
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        model = network.modeling.__dict__[self.args.model](
            num_classes=num_classes,
            output_stride=self.args.output_stride
        )
        if self.args.separable_conv and 'plus' in self.args.model:
            network.convert_to_separable_conv(model.classifier)
        utils.set_bn_momentum(model.backbone, momentum=0.01)

        # Load checkpoint
        checkpoint = torch.load(ckpt_path, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint["model_state"])
        model = nn.DataParallel(model)
        model.to(device)
        model.eval()
        del checkpoint

        # Transform
        if self.args.crop_val:
            transform = T.Compose([
                T.Resize(self.args.crop_size),
                T.CenterCrop(self.args.crop_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])
        else:
            transform = T.Compose([
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])

        # Hook to capture ASPP features
        features_dict = {}
        def get_features_hook(module, input, output):
            features_dict['aspp_concat'] = module.res

        aspp_module = model.module.classifier.aspp
        hook_handle = aspp_module.register_forward_hook(get_features_hook)

        # Prepare lists
        unlabeled_feats = []
        unlabeled_imgs = []
        labeled_feats = []
        labeled_imgs = []

        decode_fn = VOCSegmentation.decode_target  # If you want to save colorized predictions

        # Process Unlabeled
        if len(unlabeled_paths) > 0:
            print(f"Extracting features (unlabeled): {len(unlabeled_paths)} images")
            with torch.no_grad():
                for path_ in tqdm(unlabeled_paths, desc='Unlabeled'):
                    img = Image.open(path_).convert('RGB')
                    img = transform(img).unsqueeze(0).to(device)

                    pred = model(img).max(1)[1].cpu().numpy()[0]
                    feats_ = features_dict['aspp_concat']  # [N,C,H,W]
                    feats_ = torch.mean(feats_, dim=(2,3))  # [N,C]
                    feats_ = feats_.cpu().numpy()          # [1,C]

                    unlabeled_feats.append(feats_)
                    unlabeled_imgs.append(path_)

        # Process Labeled
        if len(labeled_paths) > 0:
            print(f"Extracting features (labeled): {len(labeled_paths)} images")
            with torch.no_grad():
                for path_ in tqdm(labeled_paths, desc='Labeled'):
                    img = Image.open(path_).convert('RGB')
                    img = transform(img).unsqueeze(0).to(device)

                    pred = model(img).max(1)[1].cpu().numpy()[0]
                    feats_ = features_dict['aspp_concat']  # [N,C,H,W]
                    feats_ = torch.mean(feats_, dim=(2,3))  # [N,C]
                    feats_ = feats_.cpu().numpy()

                    labeled_feats.append(feats_)
                    labeled_imgs.append(path_)

        # Save .npz
        if len(unlabeled_feats) > 0:
            unlabeled_feats = np.concatenate(unlabeled_feats, axis=0)
            np.savez(unlabeled_npz, features=unlabeled_feats, image_paths=unlabeled_imgs)
        else:
            # Save an empty array if needed
            np.savez(unlabeled_npz, features=np.array([]), image_paths=[])

        if len(labeled_feats) > 0:
            labeled_feats = np.concatenate(labeled_feats, axis=0)
            np.savez(labeled_npz, features=labeled_feats, image_paths=labeled_imgs)
        else:
            np.savez(labeled_npz, features=np.array([]), image_paths=[])

        hook_handle.remove()

    def plot_tsne(self, save_dir, cycle_num):
        """
        Load unlabeled_features.npz and labeled_features.npz from save_dir, run t-SNE,
        and produce a scatter plot: blue = unlabeled, red = labeled.
        """
        unlabeled_npz = os.path.join(save_dir, 'unlabeled_features.npz')
        labeled_npz = os.path.join(save_dir, 'labeled_features.npz')
        if not os.path.exists(unlabeled_npz) or not os.path.exists(labeled_npz):
            print(f"[ERROR] Missing .npz files in {save_dir}. Skipping t-SNE.")
            return

        data_u = np.load(unlabeled_npz, allow_pickle=True)
        data_l = np.load(labeled_npz, allow_pickle=True)

        feats_unl = data_u['features']
        feats_lab = data_l['features']

        if feats_unl.shape[0] == 0 and feats_lab.shape[0] == 0:
            print("[INFO] Both unlabeled and labeled feature arrays are empty. No plot.")
            return

        # Combine
        feats_all = np.concatenate([feats_unl, feats_lab], axis=0)
        total_samples = feats_all.shape[0]
        unl_indices = np.arange(feats_unl.shape[0])
        lab_indices = np.arange(feats_unl.shape[0], total_samples)

        print(f"Running t-SNE on {save_dir} (cycle={cycle_num})...")
        tsne = SKTSNE(n_components=2, random_state=42, verbose=1)
        feats_2d = tsne.fit_transform(feats_all)

        # Plot
        plt.figure(figsize=(10, 8))
        if len(unl_indices) > 0:
            plt.scatter(
                feats_2d[unl_indices, 0],
                feats_2d[unl_indices, 1],
                c='blue', alpha=0.5, s=20, label='Unlabeled'
            )
        if len(lab_indices) > 0:
            plt.scatter(
                feats_2d[lab_indices, 0],
                feats_2d[lab_indices, 1],
                c='red', alpha=0.6, s=20, label='Cycle1 Selected'
            )
        folder_name = os.path.basename(save_dir)
        plt.title(f'TSNE {folder_name} - Cycle {cycle_num}')
        plt.xlabel('TSNE Dim1')
        plt.ylabel('TSNE Dim2')
        plt.legend()
        plt.grid(True)

        plot_path = os.path.join(save_dir, f'tsne_plot_cycle_{cycle_num}.png')
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Saved t-SNE plot to: {plot_path}")


# ------------------------------------------------------------------------------
# Argparser
# ------------------------------------------------------------------------------
def get_argparser():
    parser = argparse.ArgumentParser()
    # Basic config (model, data, etc.)
    parser.add_argument("--data_root", type=str, default='./datasets/data')
    parser.add_argument("--results_root", type=str, default='./results')
    parser.add_argument("--dataset", type=str, default='cholec_seg8k')
    parser.add_argument("--chosen_repeat", type=int, default=5)
    parser.add_argument("--gpu_id", type=str, default='0')

    # DeepLab and other hyperparams
    parser.add_argument("--model", type=str, default='deeplabv3plus_resnet50')
    parser.add_argument("--output_stride", type=int, default=16)
    parser.add_argument("--separable_conv", action='store_true', default=False)
    parser.add_argument("--crop_val", action='store_true', default=False)
    parser.add_argument("--crop_size", type=int, default=513)
    parser.add_argument("--save_val_results", action='store_true', default=False)
    parser.add_argument("--save_val_results_to", type=str, default='./tsne_preds')
    parser.add_argument("--num_classes", type=int, default=8)

    return parser


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    opts = get_argparser().parse_args()
    tsne_obj = TSNE_Extractor(opts)

    # The results folder for your dataset & repeat:
    # e.g. ./results/cholec_seg8k_5
    dataset_dir = os.path.join(opts.results_root, f"{opts.dataset}_{opts.chosen_repeat}")

    # We'll do it for cycle_1:
    cycle_num = 1
    cycle_folder = f"cycle_{cycle_num}"

    # The methods we want to process:
    methods = ["BADGE", "BALD", "coreset", "coreset_MCD", "kmeans", 
               "kmeans_MCD", "MCD", "random", "softmax_entropy"]

    # Where images live, e.g. ./datasets/data/cholec_seg8k/VOCdevkit/VOC2007/JPEGImages
    jpeg_root = os.path.join(
        opts.data_root, opts.dataset, "VOCdevkit", "VOC2007", "JPEGImages"
    )

    for method in methods:
        print("="*50)
        print(f"Method: {method}, Cycle: {cycle_num}")

        method_dir = os.path.join(dataset_dir, method)
        cycle_dir = os.path.join(method_dir, cycle_folder)
        ckpt_path = os.path.join(cycle_dir, "best_deeplabv3plus_resnet50_cholec_seg8k_os16.pth")
        if not os.path.exists(ckpt_path):
            print(f"[WARN] No checkpoint found for {method} at cycle_1. Skipping.")
            continue

        # ----------------------------------------------------------------------
        # 1) Build unlabeled set for cycle_1
        #    It's the union of (init.txt + cycle2_.txt + cycle3_.txt + cycle4_.txt + cycle5_.txt)
        # ----------------------------------------------------------------------
        init_txt = os.path.join(method_dir, "init.txt")
        c2_txt   = os.path.join(method_dir, f"cycle2_{method}.txt")
        c3_txt   = os.path.join(method_dir, f"cycle3_{method}.txt")
        c4_txt   = os.path.join(method_dir, f"cycle4_{method}.txt")
        c5_txt   = os.path.join(method_dir, f"cycle5_{method}.txt")

        if not all(os.path.exists(x) for x in [init_txt, c2_txt, c3_txt, c4_txt, c5_txt]):
            print(f"[WARN] Missing one of init.txt or cycle2..5_{method}.txt. Skipping.")
            continue

        # Read & combine
        names_init = set(read_image_list(init_txt))
        names_c2 = set(read_image_list(c2_txt))
        names_c3 = set(read_image_list(c3_txt))
        names_c4 = set(read_image_list(c4_txt))
        names_c5 = set(read_image_list(c5_txt))

        unlabeled_set = names_init | names_c2 | names_c3 | names_c4 | names_c5
        unlabeled_list = sorted(list(unlabeled_set))

        # We can save this as unlabeled_pool_cycle1_{method}.txt if you want
        unlabeled_pool_txt = os.path.join(method_dir, f"unlabeled_pool_cycle1_{method}.txt")
        write_image_list(unlabeled_pool_txt, unlabeled_list)
        print(f"[INFO] Created unlabeled_pool_cycle1_{method}.txt with {len(unlabeled_list)} images.")

        # ----------------------------------------------------------------------
        # 2) Labeled set for cycle_1: cycle1_{method}.txt
        # ----------------------------------------------------------------------
        cycle1_txt = os.path.join(method_dir, f"cycle1_{method}.txt")
        if not os.path.exists(cycle1_txt):
            print(f"[WARN] Missing cycle1_{method}.txt. Skipping method.")
            continue

        labeled_list = read_image_list(cycle1_txt)

        # ----------------------------------------------------------------------
        # 3) Convert these lists to full paths
        # ----------------------------------------------------------------------
        unlabeled_paths = get_full_image_paths(unlabeled_list, jpeg_root)
        labeled_paths   = get_full_image_paths(labeled_list,   jpeg_root)

        # ----------------------------------------------------------------------
        # 4) Extract features & run t-SNE
        #    We'll store them in: tsne_plots/<dataset>_cycle1/<METHOD>/
        # ----------------------------------------------------------------------
        save_dir = os.path.join("tsne_plots", f"{opts.dataset}_cycle{cycle_num}", method)
        os.makedirs(save_dir, exist_ok=True)

        tsne_obj.extract_features(
            ckpt_path=ckpt_path,
            unlabeled_paths=unlabeled_paths,
            labeled_paths=labeled_paths,
            save_dir=save_dir,
            num_classes=opts.num_classes
        )

        # Plot
        tsne_obj.plot_tsne(save_dir=save_dir, cycle_num=cycle_num)

    print("All done generating t-SNE for cycle_1 of each method!")
