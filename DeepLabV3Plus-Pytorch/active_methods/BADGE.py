import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as T
import matplotlib.pyplot as plt
import network
import utils
from datasets import VOCSegmentation

class BADGE_kmeans:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def run_badge_selection(self, current_ckpt, unlabeled_image_paths, n_select, method_dir, num_classes, dataset_name):
        # 1. Get model outputs
        model = self.load_model(current_ckpt, num_classes)

        root_path_dataset = f'datasets/data/{dataset_name}/VOCdevkit/VOC2007/JPEGImages/'
        unlabeled_image_paths = [os.path.join(root_path_dataset, name + '.png') for name in unlabeled_image_paths]
        # image_files_labeled = [os.path.join(root_path_dataset, name + '.png') for name in image_files_labeled]

        unlabeled_data = self.get_model_outputs_for_unlabeled(model, unlabeled_image_paths)

        grad_embeddings = []
        for (softmax_output, embedding) in unlabeled_data:
            one_hot_labels, flat_probs = self.sample_pseudo_label(softmax_output)
            g = self.compute_gradient_embedding(embedding, one_hot_labels, flat_probs)
            grad_embeddings.append(g)

        grad_embeddings = np.vstack(grad_embeddings)  # shape (num_unlabeled, F*C)

        # 2. K-means++ initialization-like selection
        # We will select n_select points by a procedure similar to k-means++ seeding:
        selected_indices = []
        # Start by choosing one point uniformly at random
        idx = np.random.randint(len(grad_embeddings))
        selected_indices.append(idx)

        # Distances of each point to the nearest selected center
        dist = np.full(len(grad_embeddings), np.inf)
        for _ in range(n_select - 1):
            # Update distances
            selected_embed = grad_embeddings[selected_indices[-1]]
            dist = np.minimum(dist, np.linalg.norm(grad_embeddings - selected_embed, axis=1))

            # Choose new point weighted by squared distance
            probs = dist**2
            probs /= probs.sum()
            new_idx = np.random.choice(len(grad_embeddings), p=probs)
            selected_indices.append(new_idx)

        return [unlabeled_image_paths[i] for i in selected_indices]

    def get_model_outputs_for_unlabeled(self, model, image_files_unlabeled):
        """
        Placeholder function:
        Returns a list of tuples (softmax_output, embedding) for each unlabeled image.
        softmax_output: np.array of shape (H, W, C) with predicted class probabilities
        embedding: np.array of shape (F,) for the image-level feature embedding
        """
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

        transform = self.transformation()
        outputs = []
        with torch.no_grad():
            model.eval()
            # Iterate over all candidate images to compute uncertainty
            for img_path in tqdm(image_files_unlabeled, desc='Processing unlabeled Images'):
                # Load and preprocess the image
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0)  # Shape: [1, C, H, W]
                img_tensor = img_tensor.to(self.device)
                output = model(img_tensor) 
                # print('output shape', output.shape)
                softmax_output = F.softmax(output, dim=1)
                # Convert softmax_output to [H, W, C]
                softmax_output = softmax_output.squeeze(0)       # [C, H, W]
                softmax_output = softmax_output.permute(1, 2, 0) # [H, W, C]
                softmax_output = softmax_output.cpu().numpy()

                aspp_features = features['aspp_concat']
                aspp_features = torch.mean(aspp_features, dim=(2, 3))  # Shape: [batch_size, channels]
                embedding = aspp_features.cpu().numpy()  # Shape: [1, feature_dim]

                outputs.append((softmax_output, embedding))

        return outputs

    def sample_pseudo_label(self, prob_map):
        """
        Given a probability map for an image (H, W, C), we create a pseudo-label.
        One simple approach:
        - Flatten the probability map to shape (N_pixels, C)
        - For each pixel, pick argmax class as pseudo-label
        """
        # print('prob_map shape', prob_map.shape)
        H, W, C = prob_map.shape
        flat_probs = prob_map.reshape(-1, C)  # (N_pixels, C)
        # Get argmax label per pixel
        pixel_labels = np.argmax(flat_probs, axis=1)
        # Convert to one-hot: shape (N_pixels, C)
        one_hot_labels = np.zeros_like(flat_probs)
        one_hot_labels[np.arange(flat_probs.shape[0]), pixel_labels] = 1
        return one_hot_labels, flat_probs

    def compute_gradient_embedding(self, embedding, one_hot_labels, flat_probs):
        """
        Compute the gradient embedding g = f(x) * (sum_of(y-p) over all pixels).
        embedding: shape (F,)
        one_hot_labels: shape (N_pixels, C)
        flat_probs: shape (N_pixels, C)
        """
        # Sum (y-p) over all pixels
        diff = one_hot_labels - flat_probs  # shape (N_pixels, C)
        diff_sum = diff.sum(axis=0)  # shape (C,)

        # Combine embedding and diff_sum
        # If the last layer is linear with dimension (F x C), gradient w.r.t. weights 
        # for that sample is embedding[:, None] * diff_sum[None, :], 
        # Flattening gives a shape of (F*C,). For simplicity, just concatenate.
        grad_embedding = np.outer(embedding, diff_sum).flatten()  # shape (F*C,)

        return grad_embedding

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

# if __name__ == '__main__':
