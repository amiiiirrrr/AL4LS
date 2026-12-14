from torch.utils.data import dataset
from tqdm import tqdm
import network
import utils
import os
import random
import argparse
import numpy as np
import json
from torch.utils import data
from datasets import VOCSegmentation, Cityscapes, cityscapes
from torchvision import transforms as T
from metrics import StreamSegMetrics

import torch
import torch.nn as nn

from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
from glob import glob

class FeatureExtarctor:
    def __init__(self, args):
        self.args = args

    def extract(self, current_ckpt, image_files_unlabeled, image_files_labeled, method_dir, dataset_name, num_classes):

        decode_fn = VOCSegmentation.decode_target

        os.environ['CUDA_VISIBLE_DEVICES'] = self.args.gpu_id
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # print("Device: %s" % device)

        # Setup dataloader
        # image_files_unlabeled = []
        # if os.path.isdir(input_unlabeled):
        #     for ext in ['png', 'jpeg', 'jpg', 'JPEG']:
        #         files = glob(os.path.join(input_unlabeled, '**/*.%s'%(ext)), recursive=True)
        #         if len(files)>0:
        #             image_files_unlabeled.extend(files)
        # elif os.path.isfile(input_unlabeled):
        #     image_files_unlabeled.append(input_unlabeled)

        # Setup dataloader
        # image_files_labeled = []
        # if os.path.isdir(input_labeled):
        #     for ext in ['png', 'jpeg', 'jpg', 'JPEG']:
        #         files = glob(os.path.join(input_labeled, '**/*.%s'%(ext)), recursive=True)
        #         if len(files)>0:
        #             image_files_labeled.extend(files)
        # elif os.path.isfile(input_labeled):
        #     image_files_labeled.append(input_labeled)

        # Set up model (all models are 'constructed at network.modeling)
        model = network.modeling.__dict__[self.args.model](num_classes=num_classes, output_stride=self.args.output_stride)
        if self.args.separable_conv and 'plus' in self.args.model:
            network.convert_to_separable_conv(model.classifier)
        utils.set_bn_momentum(model.backbone, momentum=0.01)

        # Load checkpoint
        checkpoint = torch.load(current_ckpt, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint["model_state"])
        model = nn.DataParallel(model)
        model.to(device)
        # print("Resume model from %s" % current_ckpt)
        del checkpoint

        # print(model)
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
        if self.args.save_val_results:
            os.makedirs(self.args.save_val_results_to, exist_ok=True)

        # Initialize the dictionary to store features
        features = {}
        # Define the hook function
        def get_features(module, input, output):
            # module.res contains the concatenated features before projection
            features['aspp_concat'] = module.res

        # Access the ASPP module
        aspp_module = model.module.classifier.aspp  # Adjust based on your model's structure
        # Register the forward hook
        hook_handle = aspp_module.register_forward_hook(get_features)

        # # Initialize the dictionary to store features
        # features = {}

        # def get_backbone_features(module, input, output):
        #     # Store the output in the 'features' dictionary
        #     features['backbone_output'] = output
        
        # # Register the forward hook on the backbone
        # model.module.backbone.register_forward_hook(get_backbone_features)

        all_features_unlabeled = []
        all_image_names_unlabeled = []

        all_features_labeled = []
        all_image_names_labeled = []
        
        root_path_dataset = f'datasets/data/{dataset_name}/VOCdevkit/VOC2007/JPEGImages/'
        image_files_unlabeled = [os.path.join(root_path_dataset, name + '.png') for name in image_files_unlabeled]
        image_files_labeled = [os.path.join(root_path_dataset, name + '.png') for name in image_files_labeled]

        with torch.no_grad():
            model = model.eval()
            # Process unlabeled images
            for img_path in tqdm(image_files_unlabeled, desc='Processing Unlabeled Images'):
                ext = os.path.basename(img_path).split('.')[-1]
                img_name = os.path.basename(img_path)[:-len(ext)-1]
                img = Image.open(img_path).convert('RGB')
                img = transform(img).unsqueeze(0) # To tensor of NCHW
                img = img.to(device)
                
                pred = model(img).max(1)[1].cpu().numpy()[0] # HW

                aspp_features = features['aspp_concat']
                # backbone_output = features['backbone_output']  # Output from the backbone
                # # print('backbone_output', backbone_output)
                # if isinstance(backbone_output, dict):
                #     backbone_features = backbone_output['out']  # Adjust the key if necessary
                # else:
                #     backbone_features = backbone_output  # If it's a single tensor
                # print('aspp_features', aspp_features.shape)
                aspp_features = torch.mean(aspp_features, dim=(2, 3))  # Shape: [batch_size, channels]
                pooled_features = aspp_features.cpu().numpy()  # Shape: [1, feature_dim]

                # Store the features and image names
                all_features_unlabeled.append(pooled_features)
                all_image_names_unlabeled.append(img_path)

                colorized_preds = decode_fn(pred).astype('uint8')
                colorized_preds = Image.fromarray(colorized_preds)
                if self.args.save_val_results:
                    colorized_preds.save(os.path.join(self.args.save_val_results_to, img_name+'.png'))

            # Process labeled images
            for img_path in tqdm(image_files_labeled, desc='Processing Labeled Images'):
                ext = os.path.basename(img_path).split('.')[-1]
                img_name = os.path.basename(img_path)[:-len(ext)-1]
                img = Image.open(img_path).convert('RGB')
                img = transform(img).unsqueeze(0) # To tensor of NCHW
                img = img.to(device)
                
                pred = model(img).max(1)[1].cpu().numpy()[0] # HW

                aspp_features = features['aspp_concat']
                # backbone_output = features['backbone_output']  # Output from the backbone
                
                # if isinstance(backbone_output, dict):
                #     backbone_features = backbone_output['out']  # Adjust the key if necessary
                # else:
                #     backbone_features = backbone_output  # If it's a single tensor
                # print('backbone_features', backbone_features.shape)
                aspp_features = torch.mean(aspp_features, dim=(2, 3))  # Shape: [batch_size, channels]
                pooled_features = aspp_features.cpu().numpy()  # Shape: [1, feature_dim]

                # Store the features and image names
                all_features_labeled.append(pooled_features)
                all_image_names_labeled.append(img_path)

                colorized_preds = decode_fn(pred).astype('uint8')
                colorized_preds = Image.fromarray(colorized_preds)
                if self.args.save_val_results:
                    colorized_preds.save(os.path.join(self.args.save_val_results_to, img_name+'.png'))

        # Concatenate all features
        if len(all_features_labeled) > 0:
            all_features_labeled = np.concatenate(all_features_labeled, axis=0)  # Shape: [num_labeled_images, feature_dim]
        all_features_unlabeled = np.concatenate(all_features_unlabeled, axis=0)  # Shape: [num_unlabeled_images, feature_dim]

        # Ensure the 'extracted_features' directory exists
        os.makedirs(f'{method_dir}', exist_ok=True)

        # Save the features and image paths
        np.savez(f'{method_dir}/labeled_features.npz', features=all_features_labeled, image_paths=all_image_names_labeled)
        np.savez(f'{method_dir}/unlabeled_features.npz', features=all_features_unlabeled, image_paths=all_image_names_unlabeled)

        # print(f'Saved labeled features to {method_dir}/labeled_features.npz')
        # print(f'Saved unlabeled features to {method_dir}/unlabeled_features.npz')

        # Remove the hook
        hook_handle.remove()

def get_argparser():
    parser = argparse.ArgumentParser()

    # Dataset Options
    parser.add_argument("--data_root", type=str, default='./datasets/data',
                        help="path to Dataset")
    parser.add_argument("--dataset", type=str, default='voc',
                        choices=['voc', 'cityscapes'], help='Name of dataset')
    parser.add_argument("--num_classes", type=int, default=9,
                        help="num classes (default: None)")

    parser.add_argument("--save_val_results_to", default='save_val_results')

    # Deeplab Options
    available_models = sorted(name for name in network.modeling.__dict__ if name.islower() and
                              not (name.startswith("__") or name.startswith('_')) and callable(
                                  network.modeling.__dict__[name])
                              )

    parser.add_argument("--model", type=str, default='deeplabv3plus_resnet50',
                        choices=available_models, help='model name')
    parser.add_argument("--separable_conv", action='store_true', default=False,
                        help="apply separable conv to decoder and aspp")
    parser.add_argument("--output_stride", type=int, default=16, choices=[8, 16])

    # Active Learning options
    parser.add_argument("--sampling_method", type=str, default='softmax_entropy',
                        choices=['coreset', 'random', 'softmax_entropy'], help='Sampling method: coreset, random, or softmax_entropy')
    parser.add_argument("--num_cycles", type=int, default=5, help="Number of active learning cycles")
    parser.add_argument("--num_epochs_per_cycle", type=int, default=1, help="Number of epochs per cycle")

    # Active learning (Coreset) options
    parser.add_argument("--input_unlabeled", type=str, default='coreset/input_unlabeled',
                        help="path to unlabeled data directory")
    parser.add_argument("--input_labeled", type=str, default='coreset/input_labeled',
                        help="path to labeled data directory")
    parser.add_argument("--use_imagenet_pretrained", default=False)

    # Train Options
    parser.add_argument("--test_only", action='store_true', default=False)

    parser.add_argument("--lr", type=float, default=0.01,
                        help="learning rate (default: 0.01)")
    parser.add_argument("--lr_policy", type=str, default='step', choices=['poly', 'step', 'cosine'],
                        help="learning rate scheduler policy")
    parser.add_argument("--step_size", type=int, default=10)
    parser.add_argument("--crop_val", action='store_true', default=True,
                        help='crop validation (default: False)')
    parser.add_argument("--batch_size", type=int, default=48,
                        help='batch size (default: 16)')
    parser.add_argument("--num_worker", type=int, default=16)
    parser.add_argument("--val_batch_size", type=int, default=16,
                        help='batch size for validation (default: 4)')
    parser.add_argument("--crop_size", type=int, default=513)

    parser.add_argument("--ckpt", default='pretrained/best_deeplabv3plus_resnet50_voc_os16.pth', type=str,
                        help="restore from checkpoint")
    parser.add_argument("--continue_training", action='store_true', default=False)

    parser.add_argument("--loss_type", type=str, default='cross_entropy',
                        choices=['cross_entropy', 'focal_loss'], help="loss type (default: False)")
    parser.add_argument("--gpu_id", type=str, default='0,1,2,3',
                        help="GPU ID")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                        help='weight decay (default: 1e-4)')
    parser.add_argument("--random_seed", type=int, default=1,
                        help="random seed (default: 1)")
    parser.add_argument("--download", action='store_true', default=False,
                        help="download datasets")

    # PASCAL VOC Options
    parser.add_argument("--year", type=str, default='2007',
                        choices=['2012_aug', '2012', '2011', '2009', '2008', '2007'], help='year of VOC')

    return parser
if __name__ == '__main__':
        opts = get_argparser().parse_args()
        obj_extractor = FeatureExtarctor(opts)
        obj_extractor.extract(current_ckpt = 'random/cycle_15/best_deeplabv3plus_resnet50_os16.pth')
