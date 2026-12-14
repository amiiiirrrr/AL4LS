import os
import random
import argparse
import numpy as np
from tqdm import tqdm
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
import shutil

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import network
import utils
from datasets import VOCSegmentation
from utils import ext_transforms as et
from metrics import StreamSegMetrics, StreamSegMetrics_perclass

import warnings
warnings.filterwarnings("ignore")

from active_methods.uncertainty import Uncertainty
from active_methods.extract_features import FeatureExtarctor
from active_methods.coreset_sampling import deploy_coreset
# from active_methods.coreset_sampling2 import deploy_coreset
from active_methods.kmeans_clustering import KmeasnClustering
from active_methods.kmeansPlus_MCD import KMeansMCD
from active_methods.BADGE import BADGE_kmeans

def get_argparser():
    parser = argparse.ArgumentParser()

    # Dataset Options
    parser.add_argument("--data_root", type=str, default='./datasets/data',
                        help="path to Dataset")
    # Deeplab Options
    available_models = sorted(name for name in network.modeling.__dict__ if name.islower() and
                              not (name.startswith("__") or name.startswith('_')) and callable(
                                  network.modeling.__dict__[name])
                              )
                              
    parser.add_argument("--model", type=str, default='deeplabv3plus_resnet50',
                        choices=available_models, help='deeplabv3plus_resnet18')
    parser.add_argument("--ckpt_imagenet", default='pretrained/resnet50-19c8e357.pth', type=str,
                        help="resnet18-5c106cde.pth")
    parser.add_argument("--full_training", action='store_true', default=True)
    # IF dresden: deeplabv3plus_resnet18, validate_every=5, early_stopping=5, batch_size=16,
    # IF other datasets: deeplabv3plus_resnet50, validate_every=1, early_stopping=20, batch_size=8, 
    parser.add_argument("--validate_every", type=int, default=1)
    parser.add_argument("--early_stopping", type=int, default=20)
    parser.add_argument("--dataset", type=str, default='robotic',choices=['pipac', 'dresden', 'cholec_seg8k', 'endoscapes', 'robotic'])
    parser.add_argument("--gpu_id", default='4', type=str,)
    # Active Learning options
    parser.add_argument("--num_epochs_per_cycle", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8,
                        help='batch size (default: 16)')
    parser.add_argument("--num_worker", type=int, default=2)
    parser.add_argument("--val_batch_size", type=int, default=1,
                        help='batch size for validation (default: 4)')
    # Active learning (Kmeans) options
    parser.add_argument("--test_val_same", default=True)
    parser.add_argument("--use_imagenet_pretrained", default=True)
    parser.add_argument("--ckpt", default=None, type=str)

    parser.add_argument("--separable_conv", action='store_true', default=False)
    parser.add_argument("--output_stride", type=int, default=16, choices=[8, 16])

    # Train Options
    
    parser.add_argument("--save_val_results", action='store_true', default=False,
                        help="save segmentation results to \"./results\"")
    parser.add_argument("--lr", type=float, default=0.01,
                        help="learning rate (default: 0.01)")
    parser.add_argument("--lr_policy", type=str, default='poly', choices=['poly', 'step', 'cosine'],
                        help="learning rate scheduler policy")
    parser.add_argument("--step_size", type=int, default=10)
    parser.add_argument("--crop_val", action='store_true', default=False,
                        help='crop validation (default: False)')

    parser.add_argument("--crop_size", type=int, default=513)

    parser.add_argument("--loss_type", type=str, default='cross_entropy',
                        choices=['cross_entropy', 'focal_loss'], help="loss type (default: False)")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                        help='weight decay (default: 1e-4)')
    parser.add_argument("--random_seed", type=int, default=42,
                        help="random seed (default: 1)")
    parser.add_argument("--download", default=False,
                        help="download datasets")

    # PASCAL VOC Options
    parser.add_argument("--year", type=str, default='2007',
                        choices=['2012_aug', '2012', '2011', '2009', '2008', '2007'], help='year of VOC')

    return parser


class AlPIPAC:
    def __init__(self):
        self.opts = get_argparser().parse_args()

    def get_dataset(self, image_set, transform):
        """ Dataset And Augmentation """
        train_transform = et.ExtCompose([
            et.ExtRandomScale((0.5, 2.0)),
            et.ExtRandomCrop(size=(self.opts.crop_size, self.opts.crop_size), pad_if_needed=True),
            et.ExtRandomHorizontalFlip(),
            et.ExtToTensor(),
            et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
        ])
        if self.opts.crop_val:
            val_transform = et.ExtCompose([
                et.ExtResize(self.opts.crop_size),
                et.ExtCenterCrop(self.opts.crop_size),
                et.ExtToTensor(),
                et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225]),
            ])
        else:
            val_transform = et.ExtCompose([
                et.ExtToTensor(),
                et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225]),
            ])

        if transform == 'train_type':
            transform_ = train_transform
        elif transform == 'val_type':
            transform_ = val_transform
        else:
            raise ValueError("Invalid transform type")

        loaded_dst = VOCSegmentation(root=self.opts.data_root, dataset_name=self.opts.dataset, year=self.opts.year,
                                     image_set=image_set, download=self.opts.download, transform=transform_)

        return loaded_dst

    def log(self, message):
        print(message)
        if hasattr(self, 'log_file'):
            self.log_file.write(message + '\n')
            self.log_file.flush()

    def validate(self, model, loader, device, metrics):
        """Do validation and return specified samples"""
        metrics.reset()

        model.eval()
        with torch.no_grad():
            for i, (images, labels) in tqdm(enumerate(loader), total=len(loader)):

                images = images.to(device, dtype=torch.float32)
                labels = labels.to(device, dtype=torch.long)

                outputs = model(images)
                preds = outputs.detach().max(dim=1)[1].cpu().numpy()
                targets = labels.cpu().numpy()

                metrics.update(targets, preds)

                # Save validation results if needed
                if self.opts.save_val_results:
                    # Implement saving logic here if required
                    pass

            score = metrics.get_results()
        return score

    def test(self, model_path, loader, device, metrics):
        """Do validation and return specified samples"""
        metrics.reset()

        model = self.load_trained_model(model_path, device)

        model.eval()
        with torch.no_grad():
            for i, (images, labels) in tqdm(enumerate(loader), total=len(loader)):
                images = images.to(device, dtype=torch.float32)
                labels = labels.to(device, dtype=torch.long)

                outputs = model(images)
                preds = outputs.detach().max(dim=1)[1].cpu().numpy()
                targets = labels.cpu().numpy()

                metrics.update(targets, preds)

            score = metrics.get_results()
        return score

    def save_ckpt(self, path, model, best_score, optimizer, scheduler, epoch):
        """ save current model """
        if isinstance(model, torch.nn.DataParallel):
            state_dict = model.module.state_dict()
        else:
            state_dict = model.state_dict()

        torch.save({
            "epoch": epoch,
            "model_state": state_dict,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_score": best_score,
        }, path)
        # self.log("Model saved as %s" % path)

    def train(self, model, train_loader, optimizer, scheduler, criterion, val_loader, metrics, best_score, device, cycle_number):
        num_epochs = self.opts.num_epochs_per_cycle
        patience = self.opts.early_stopping  # Number of epochs to wait for improvement
        validate_every = self.opts.validate_every  # Define how often to validate (in epochs)
        wait = 0  # Counter for epochs without improvement

        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0.0
            for (images, labels) in train_loader:
                images = images.to(device, dtype=torch.float32)
                labels = labels.to(device, dtype=torch.long)
                optimizer.zero_grad()
                outputs = model(images)

                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                np_loss = loss.detach().cpu().numpy()
                epoch_loss += np_loss

            scheduler.step()
            # Compute average loss over the epoch
            epoch_loss /= len(train_loader)
            self.log("Cycle %d, Epoch %d/%d, Loss=%f" %
                    (cycle_number, epoch+1, num_epochs, epoch_loss))

            # Validate every `validate_every` epochs
            if (epoch + 1) % validate_every == 0 or (epoch + 1) == num_epochs:  # Ensure validation at the last epoch
                # self.log(f"Validation after epoch {epoch + 1}...")
                val_score = self.validate(model=model, loader=val_loader, device=device, metrics=metrics)
                self.log(metrics.to_str(val_score))

                current_score = val_score['Mean IoU']
                if current_score > best_score:
                    best_score = current_score
                    wait = 0  # Reset wait counter
                    # Save the best model
                    self.save_ckpt(os.path.join(self.cycle_dir, 'best_%s_%s_os%d.pth' %
                                                (self.opts.model, self.opts.dataset, self.opts.output_stride)), model, best_score, optimizer, scheduler, epoch)
                    # self.log("Saved best model at epoch %d with Mean IoU: %f" % (epoch+1, best_score))
                else:
                    wait += 1
                    # self.log(f"No improvement in validation score for {wait} epochs.")
                    if wait >= patience:
                        # self.log(f"Early stopping at epoch {epoch + 1} after {patience} epochs without improvement.")
                        break  # Exit the training loop

        return best_score

    def load_trained_model(self, model_path, device):
        # Set up model
        model = network.modeling.__dict__[self.opts.model](num_classes=self.num_classes, output_stride=self.opts.output_stride)
        if self.opts.separable_conv and 'plus' in self.opts.model:
            network.convert_to_separable_conv(model.classifier)
        utils.set_bn_momentum(model.backbone, momentum=0.01)

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint["model_state"])
        model = nn.DataParallel(model)
        model.to(device)
        del checkpoint

        return model

    def get_model(self, device):
        # Set up model
        model = network.modeling.__dict__[self.opts.model](num_classes=self.num_classes, output_stride=self.opts.output_stride)
        if self.opts.separable_conv and 'plus' in self.opts.model:
            network.convert_to_separable_conv(model.classifier)
        utils.set_bn_momentum(model.backbone, momentum=0.01)

        # Set up criterion
        if self.opts.loss_type == 'focal_loss':
            criterion = utils.FocalLoss(ignore_index=255, size_average=True)
        elif self.opts.loss_type == 'cross_entropy':
            criterion = nn.CrossEntropyLoss(ignore_index=255, reduction='mean')

        # Set up optimizer and scheduler for initial training
        optimizer = torch.optim.SGD(params=[
            {'params': model.backbone.parameters(), 'lr': 0.1 * self.opts.lr},
            {'params': model.classifier.parameters(), 'lr': self.opts.lr},
        ], lr=self.opts.lr, momentum=0.9, weight_decay=self.opts.weight_decay)

        if self.opts.lr_policy == 'step':
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.opts.step_size, gamma=0.1)
        elif self.opts.lr_policy == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.opts.num_epochs_per_cycle)
        else:
            # PolyLR adapted to epochs
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: (1 - epoch / self.opts.num_epochs_per_cycle) ** 0.9)

        # Load model weights if available
        if self.opts.use_imagenet_pretrained:
            # Load the backbone trained on ImageNet from ckpt_imagenet path
            backbone_state_dict = torch.load(self.opts.ckpt_imagenet, map_location=torch.device('cpu'))
            new_backbone_state_dict = {}
            for k, v in backbone_state_dict.items():
                if k.startswith('module.'):
                    k = k[7:]  # remove 'module.' if present
                new_key = 'backbone.' + k
                if new_key in model.state_dict():
                    new_backbone_state_dict[new_key] = v
            model.load_state_dict(new_backbone_state_dict, strict=False)
            model = nn.DataParallel(model)
            model.to(device)
            # self.log("Backbone weights loaded from %s" % self.opts.ckpt_imagenet)
        elif self.opts.ckpt is not None and os.path.isfile(self.opts.ckpt):
            # Load checkpoint
            checkpoint = torch.load(self.opts.ckpt, map_location=torch.device('cpu'))
            state_dict = checkpoint["model_state"]

            # Exclude classifier weights
            filtered_state_dict = {k: v for k, v in state_dict.items() if 'classifier' not in k}

            # Load the state dict into the model
            model.load_state_dict(filtered_state_dict, strict=False)

            model = nn.DataParallel(model)
            model.to(device)

            # self.log("Backbone weights loaded from %s" % self.opts.ckpt)
            del checkpoint  # free memory
        else:
            # No pre-trained weights provided, initialize model weights randomly
            model = nn.DataParallel(model)
            model.to(device)
            # self.log("No pre-trained weights provided, initializing model randomly")

        return model, scheduler, optimizer, criterion

    def main(self):
        os.environ['CUDA_VISIBLE_DEVICES'] = self.opts.gpu_id
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Setup random seed
        torch.manual_seed(self.opts.random_seed)
        np.random.seed(self.opts.random_seed)
        random.seed(self.opts.random_seed)

        # Setup dataloader
        if not self.opts.crop_val:
            self.opts.val_batch_size = 1

        train_dst = self.get_dataset(image_set='full_train', transform='train_type')

        if (self.opts.test_val_same) and (self.opts.dataset != 'pipac'):
            test_dst = self.get_dataset(image_set='val', transform='val_type')
        else:
            test_dst = self.get_dataset(image_set='test', transform='val_type')

        val_dst = self.get_dataset(image_set='val', transform='val_type')

        val_loader = DataLoader(
            val_dst, batch_size=self.opts.val_batch_size, shuffle=False, num_workers=self.opts.num_worker, drop_last=False)

        test_loader = DataLoader(
            test_dst, batch_size=self.opts.val_batch_size, shuffle=False, num_workers=self.opts.num_worker, drop_last=False)

        # Create method directory
        utils.mkdir('./results_full_training')
        results_dir = os.path.join('./results_full_training', self.opts.dataset)
        utils.mkdir(results_dir)
        self.method_dir = results_dir

        self.cycle_dir = self.method_dir
        utils.mkdir(self.cycle_dir)

        # Set up log file for 'init'
        self.log_file = open(os.path.join(self.cycle_dir, 'log.txt'), 'w')

        # Set up metrics
        if self.opts.dataset == 'dresden':
            # classes for dresden dataset
            classes = [
            'background', 'abdominal_wall', 'colon', 'inferior_mesenteric_artery', 'intestinal_veins', 'liver',
            'pancreas', 'small_intestine', 'spleen', 'stomach', 'ureter', 'vesicular_glands'
            ]
            self.num_classes = 12

        if self.opts.dataset == 'endoscapes':
            classes = [
            'background', 'cystic_plate', 'calot_triangle', 'cystic_artery', 'cystic_duct',
             'gallbladder', 'tool',
            ]
            self.num_classes = 7
            
        if self.opts.dataset == 'cholec_seg8k':
            classes = [
            'background', 'abdominal wall', 'fat', 'gallbladder', 'gastrointestinal tract',
            'grasper', 'l-hook electrocautery', 'liver'
            ]
            self.num_classes = 8

        if self.opts.dataset == 'pipac':
            classes = [
            'background', "AW","CC","FL","GB","GO","LHD","LL","RHD","RL", "SI", "SPL", "ST", "UJ"
            ]
            self.num_classes = 14
        
        if self.opts.dataset == 'robotic':
            classes = [
            'background-tissue', "instrument-shaft","instrument-clasper","instrument-wrist","kidney-parenchyma",
            "covered-kidney","thread","clamps","suction-instrument", "small-intestine"
            ]
            self.num_classes = 10

        metrics = StreamSegMetrics_perclass(self.num_classes, classes)

        # Initialize training on the initial dataset
        # self.log("\n==================== Starting initial training ====================")
        current_train_dst = train_dst
        train_loader = DataLoader(
            current_train_dst, batch_size=self.opts.batch_size, shuffle=True, num_workers=self.opts.num_worker, drop_last=True)

        model, scheduler, optimizer, criterion = self.get_model(device)

        # Reset training variables
        best_score = 0.0

        # Train the model on initial training set
        best_score = self.train(model, train_loader, optimizer, scheduler, criterion,
                                val_loader, metrics, best_score, device, cycle_number=0)

        # Evaluate the model on the test set after initial training
        self.log("Evaluating on test set after initial training...")
        model_path_test = os.path.join(self.cycle_dir, 'best_%s_%s_os%d.pth' %
                                        (self.opts.model, self.opts.dataset, self.opts.output_stride))
        test_score = self.test(model_path=model_path_test, loader=test_loader, device=device, metrics=metrics)
        self.log(metrics.to_str(test_score))


if __name__ == '__main__':
    al_pipac_obj = AlPIPAC()
    al_pipac_obj.main()
