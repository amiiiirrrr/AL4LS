import os
from glob import glob
from tqdm import tqdm
import torch.nn.functional as F
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as T
import network
import utils
from datasets import VOCSegmentation

class Uncertainty:
    def __init__(self, args):
        self.args = args

        # Set the GPU device
        os.environ['CUDA_VISIBLE_DEVICES'] = self.args.gpu_id
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # print(f"Device: {device}")

        # Create directory to save results if needed
        # if self.args.save_val_results_to:
        #     os.makedirs(self.args.save_val_results, exist_ok=True)

    # def load_unlabeled_set(self, path):

    #     image_files_unlabeled = []
    #     if os.path.isdir(path):
    #         for ext in ['png', 'jpeg', 'jpg', 'JPEG']:
    #             pattern = os.path.join(path, f'*.{ext}')
    #             files = glob(pattern)  # Non-recursive search
    #             image_files_unlabeled.extend(files)
                    
    #     return image_files_unlabeled
    
    def transformation(self):
        # Define transformations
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
        
        return transform
    
    def load_model(self, current_ckpt, num_classes):

        # Initialize the model
        model = network.modeling.__dict__[self.args.model](num_classes=num_classes, output_stride=self.args.output_stride)
        if self.args.separable_conv and 'plus' in self.args.model:
            network.convert_to_separable_conv(model.classifier)
        utils.set_bn_momentum(model.backbone, momentum=0.01)

        # Load the model checkpoint
        checkpoint = torch.load(current_ckpt, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint["model_state"])
        model = nn.DataParallel(model)
        model.to(self.device)
        # print(f"Model loaded from checkpoint: {current_ckpt}")
        del checkpoint  # Free up memory

        return model

    def visualize(self, output, img_name, number_inference):

        # decode_fn is not used in entropy sampling, so it's commented out
        decode_fn = VOCSegmentation.decode_target
        # Optional: Save colorized predictions if needed
        # Uncomment the following lines if you want to save the predictions
        pred = output.max(1)[1].cpu().numpy()[0]  # Shape: [H, W]
        colorized_preds = decode_fn(pred).astype('uint8')
        colorized_preds = Image.fromarray(colorized_preds)
        # if self.args.save_val_results_to:
        #     colorized_preds.save(os.path.join(self.args.save_val_results, f'{img_name}_{number_inference}.png'))

    def softmax_entropy_sampling(self, current_ckpt, unlabeled_image_paths, num_samples, num_classes, dataset_name):
        """
        Selects the top N most uncertain images based on softmax entropy.

        Args:
            current_ckpt (str): Path to the current model checkpoint.
            num_samples (int): Number of images to select.

        Returns:
            List[str]: List of selected image names (without extensions).
        """

        # image_files_unlabeled = self.load_unlabeled_set(os.path.join(self.args.dataset, self.args.input_unlabeled_softmax_entropy))
        root_path_dataset = f'datasets/data/{dataset_name}/VOCdevkit/VOC2007/JPEGImages/'
        image_files_unlabeled = [os.path.join(root_path_dataset, name + '.png') for name in unlabeled_image_paths]
        # image_files_labeled = [os.path.join(root_path_dataset, name + '.png') for name in image_files_labeled]

        model = self.load_model(current_ckpt, num_classes)
        transform = self.transformation()

        entropy_scores = []
        # Disable gradient computation for efficiency
        with torch.no_grad():
            model.eval()
            # Iterate over all unlabeled images to compute entropy
            for img_path in tqdm(image_files_unlabeled, desc='Processing Unlabeled Images'):
                # Extract image name without extension
                ext = os.path.basename(img_path).split('.')[-1]
                img_name = os.path.basename(img_path)[:-len(ext)-1]
                
                # Load and preprocess the image
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0)  # Shape: [1, C, H, W]
                img_tensor = img_tensor.to(self.device)
                
                # Forward pass to get logits
                output = model(img_tensor)  # Shape: [1, C, H, W]
                
                # Compute softmax probabilities
                probabilities = F.softmax(output, dim=1)  # Shape: [1, C, H, W]
                
                # Compute per-pixel entropy
                entropy_map = -torch.sum(probabilities * torch.log(probabilities + 1e-6), dim=1)  # Shape: [1, H, W]
                
                # Aggregate entropy to get image-level uncertainty
                avg_entropy = torch.mean(entropy_map).item()
                
                # Append the image name and its entropy score
                entropy_scores.append((img_name, avg_entropy))

        # Sort images by entropy in descending order
        # print('entropy_scores', entropy_scores)
        entropy_scores.sort(key=lambda x: x[1], reverse=True)
        # print('entropy_scores', entropy_scores)

        # Select top N images with highest entropy
        selected_images = [img_name for img_name, _ in entropy_scores[:num_samples]]
        
        # print(f"Selected {len(selected_images)} most uncertain images based on softmax entropy.")
        return selected_images
    
    def mcd_sampling(self, current_ckpt, unlabeled_image_paths, num_samples, num_classes, mcd_type, dataset_name):
        """
        Selects the top N most uncertain images based on Monte Carlo Dropout.

        Args:
            current_ckpt (str): Path to the current model checkpoint.
            num_samples (int): Number of images to select.

        Returns:
            List[str]: List of selected image names (without extensions).
        """
        
        def enable_dropout(model):
            """Function to enable the dropout layers during test-time"""
            for m in model.modules():
                if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                    m.train()

        root_path_dataset = f'datasets/data/{dataset_name}/VOCdevkit/VOC2007/JPEGImages/'
        image_files_unlabeled = [os.path.join(root_path_dataset, name + '.png') for name in unlabeled_image_paths]
        # image_files_labeled = [os.path.join(root_path_dataset, name + '.png') for name in image_files_labeled]

        model = self.load_model(current_ckpt, num_classes)
        transform = self.transformation()

        entropy_scores = []
        # Disable gradient computation for efficiency
        with torch.no_grad():
            model.eval()
            enable_dropout(model)
            n_samples = getattr(self.args, 'mc_dropout_iter', self.args.mcd_iter)  # Number of stochastic forward passes
            # Iterate over all unlabeled images to compute uncertainty
            for img_path in tqdm(image_files_unlabeled, desc='Processing Unlabeled Images'):
                # Extract image name without extension
                ext = os.path.basename(img_path).split('.')[-1]
                img_name = os.path.basename(img_path)[:-len(ext)-1]
                
                # Load and preprocess the image
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0)  # Shape: [1, C, H, W]
                img_tensor = img_tensor.to(self.device)
                
                outputs = []
                for num_inference in range(n_samples):
                    output = model(img_tensor)  # Shape: [1, num_classes, H, W]
                    # self.visualize(output, img_name, num_inference)
                    probs = F.softmax(output, dim=1)  # Shape: [1, num_classes, H, W]
                    outputs.append(probs)
                
                # Stack outputs: Shape: [n_samples, 1, num_classes, H, W]
                outputs = torch.stack(outputs)  # Shape: [n_samples, 1, num_classes, H, W]
                outputs = outputs.squeeze(1)  # Shape: [n_samples, num_classes, H, W]
                
                if mcd_type == 'BALD':
                    # Compute mean of probabilities: Shape: [num_classes, H, W]
                    # print('BALDBALDBALDBALDBALDBALDBALDBALDBALDBALD')
                    mean_probs = outputs.mean(dim=0)
                    
                    # Compute predictive entropy H(y|x): Shape: [H, W]
                    eps = 1e-6  # Small constant to avoid log(0)
                    predictive_entropy = -torch.sum(mean_probs * torch.log(mean_probs + eps), dim=0)
                    
                    # Compute per-sample entropies and then expected entropy E_p[H(y|x,w)]: Shape: [H, W]
                    per_sample_entropies = -torch.sum(outputs * torch.log(outputs + eps), dim=1)  # Shape: [n_samples, H, W]
                    expected_entropy = per_sample_entropies.mean(dim=0)
                    
                    # Compute mutual information I[y, w|x] = H(y|x) - E_p[H(y|x,w)]: Shape: [H, W]
                    mutual_information = predictive_entropy - expected_entropy
                    
                    # Aggregate mutual information to get a scalar uncertainty score for the image
                    avg_mi = mutual_information.mean().item()
                    
                    # Append the image name and its uncertainty score
                    entropy_scores.append((img_name, avg_mi))

                elif mcd_type == 'mean_std':
                    # print('mean_stdmean_stdmean_stdmean_stdmean_stdmean_stdmean_std')
                    # Compute variance over the samples: Shape: [num_classes, H, W]
                    variance = outputs.var(dim=0)  # Variance over the samples dimension
                    
                    # Compute mean variance over classes: Shape: [H, W]
                    mean_variance = variance.mean(dim=0)
                    
                    # Aggregate mean variance over pixels to get scalar uncertainty score
                    avg_variance = mean_variance.mean().item()
                    
                    # Append the image name and its uncertainty score
                    entropy_scores.append((img_name, avg_variance))

        # Sort images by uncertainty in descending order
        entropy_scores.sort(key=lambda x: x[1], reverse=True)

        # print('entropy_scores', entropy_scores)
        # Select top N images with highest uncertainty
        selected_images = [img_name for img_name, _ in entropy_scores[:num_samples]]
        
        # print(f"Selected {len(selected_images)} most uncertain images based on Monte Carlo Dropout.")
        return selected_images, entropy_scores