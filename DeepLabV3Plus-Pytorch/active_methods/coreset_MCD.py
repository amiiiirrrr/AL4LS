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
from sklearn.metrics.pairwise import pairwise_distances

class kCenterGreedy:
    def __init__(self, all_pts):
        # print('all_pts', len(all_pts))
        self.all_pts = np.array(all_pts)
        self.dset_size = len(all_pts)
        self.min_distances = None
        self.already_selected = []

        # reshape
        # print('self.all_pts', self.all_pts.shape)
        feature_len = self.all_pts.shape[1]
        # print('feature_len', feature_len)
        self.all_pts = self.all_pts.reshape(-1,feature_len)

    def update_dist(self, centers, only_new=True, reset_dist=False):
        if reset_dist:
            self.min_distances = None
        if only_new:
            centers = [p for p in centers if p not in self.already_selected]
        
        if len(centers) > 0:
            x = self.all_pts[centers] # pick only centers
            dist = pairwise_distances(self.all_pts, x, metric='euclidean')

            if self.min_distances is None:
                self.min_distances = np.min(dist, axis=1).reshape(-1,1)
            else:
                self.min_distances = np.minimum(self.min_distances, dist)
    
    def sample(self, already_selected, sample_size):

        # initially updating the distances
        # print('already_selected', already_selected)
        self.update_dist(already_selected, only_new=False, reset_dist=True)
        self.already_selected = already_selected

        # epdb.set_trace()

        new_batch = []
        # pdb.set_trace()
        for _ in range(sample_size):
            if self.already_selected == []:
                ind = np.random.choice(np.arange(self.dset_size))
            else:
                ind = np.argmax(self.min_distances)
            
            assert ind not in already_selected
            self.update_dist([ind],only_new=True, reset_dist=False)
            new_batch.append(ind)
        
        max_distance = max(self.min_distances)
        # print("Max distance from cluster : %0.2f" % max_distance)

        return new_batch, max_distance

class CoresetMCD:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def deploy_coresetMCD(self, current_trained_model, N_candidates, N_samples, method_dir, num_classes):
        # First, select the most diverse frames using K-Means++
        candidate_paths = self.deploy_coreset(method_dir, N_candidates)
        # Then, select the most uncertain among them using MCD
        selected_image_paths = self.deploy_mcd(candidate_paths, current_trained_model, N_samples, num_classes)
        return selected_image_paths

    def deploy_coreset(self, method_dir, N):
        # Load features and image paths
        path_npz = os.path.join(method_dir, 'labeled_features.npz')
        data_labeled = np.load(path_npz, allow_pickle=True)
        features_labeled = data_labeled['features'].tolist()
        # features_labeled = data_labeled['features']
        image_paths_labeled = data_labeled['image_paths'].tolist()
        # print('features_labeled', len(features_labeled))
        path_npz = os.path.join(method_dir, 'unlabeled_features.npz')
        data_unlabeled = np.load(path_npz, allow_pickle=True)
        features_unlabeled = data_unlabeled['features'].tolist()
        # features_unlabeled = data_unlabeled['features']
        image_paths_unlabeled = data_unlabeled['image_paths'].tolist()

        image_paths_all = image_paths_labeled + image_paths_unlabeled
        labeled_indices = np.arange(0, len(features_labeled))
        # print('labeled_indices', labeled_indices)

        # Now features_labeled and features_unlabeled are lists, so you can concatenate them
        features_all = features_labeled + features_unlabeled

        # Initialize kCenterGreedy with combined features
        kcg = kCenterGreedy(features_all)

        # Perform selection
        print('Selecting samples using k-Center Greedy...')
        # new_batch_indices, max_distance_ = kcg.sample(already_selected=labeled_indices, sample_size=N)
        new_batch_indices, max_distance_ = kcg.sample(already_selected=labeled_indices, sample_size=N)

        # Get the selected image paths
        # Adjust indices for unlabeled data
        selected_indices_in_unlabeled = [i - len(features_labeled) for i in new_batch_indices]
        selected_image_paths = [image_paths_unlabeled[i] for i in selected_indices_in_unlabeled]

        return selected_image_paths

    def deploy_mcd(self, candidate_paths, current_ckpt, num_samples, num_classes):
        def enable_dropout(model):
            """Function to enable the dropout layers during test-time"""
            for m in model.modules():
                if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                    m.train()

        image_files_unlabeled = candidate_paths
        model = self.load_model(current_ckpt, num_classes)
        transform = self.transformation()

        entropy_scores = []
        # Disable gradient computation for efficiency
        with torch.no_grad():
            model.eval()
            enable_dropout(model)
            n_samples = getattr(self.args, 'mc_dropout_iter', self.args.mcd_iter)  # Number of stochastic forward passes

            # Iterate over all candidate images to compute uncertainty
            for img_path in tqdm(image_files_unlabeled, desc='Processing Candidate Images'):
                # Load and preprocess the image
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0)  # Shape: [1, C, H, W]
                img_tensor = img_tensor.to(self.device)
                
                outputs = []
                for _ in range(n_samples):
                    output = model(img_tensor)  # Shape: [1, num_classes]
                    probs = F.softmax(output, dim=1)  # Shape: [1, num_classes]
                    outputs.append(probs)
                
                # Stack outputs: Shape: [n_samples, 1, num_classes]
                outputs = torch.stack(outputs)  # Shape: [n_samples, 1, num_classes]
                outputs = outputs.squeeze(1)  # Shape: [n_samples, num_classes]
                
                if self.args.mcd_type == 'BALD':
                    # Compute mean of probabilities: Shape: [num_classes]
                    eps = 1e-6  # Small constant to avoid log(0)
                    mean_probs = outputs.mean(dim=0)  # Shape: [num_classes]
                    
                    # Compute predictive entropy H(y|x): scalar
                    predictive_entropy = -torch.sum(mean_probs * torch.log(mean_probs + eps))
                    
                    # Compute per-sample entropies and then expected entropy E_p[H(y|x,w)]: Shape: [n_samples]
                    per_sample_entropies = -torch.sum(outputs * torch.log(outputs + eps), dim=1)
                    expected_entropy = per_sample_entropies.mean()
                    
                    # Compute mutual information I[y, w|x] = H(y|x) - E_p[H(y|x,w)]: scalar
                    mutual_information = predictive_entropy - expected_entropy
                    
                    # Append the image path and its uncertainty score
                    entropy_scores.append((img_path, mutual_information.item()))

                elif self.args.mcd_type == 'mean_std':
                    # Compute variance over the samples: Shape: [num_classes]
                    variance = outputs.var(dim=0)
                    
                    # Aggregate variance over classes to get scalar uncertainty score
                    avg_variance = variance.mean().item()
                    
                    # Append the image path and its uncertainty score
                    entropy_scores.append((img_path, avg_variance))

        # Sort images by uncertainty in descending order
        entropy_scores.sort(key=lambda x: x[1], reverse=True)

        # Select top num_samples images with highest uncertainty
        selected_images = [img_path for img_path, _ in entropy_scores[:num_samples]]
        
        # print(f"Selected {len(selected_images)} most uncertain images based on Monte Carlo Dropout.")
        return selected_images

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

    def visualize_tsne_clustering(self, cycle_num, features, labels, selected_indices, image_paths_unlabeled, applied_pca):
        """
        Visualize features using t-SNE, color-coding clusters and highlighting selected samples.
        """
        from sklearn.manifold import TSNE

        print('Performing t-SNE for visualization...')
        tsne = TSNE(n_components=2, random_state=42, verbose=1)
        features_tsne = tsne.fit_transform(features)

        total_samples = features_tsne.shape[0]
        all_indices = np.arange(total_samples)

        # Prepare color mapping for clusters
        unique_labels = np.unique(labels)
        num_clusters = len(unique_labels)
        colors = plt.cm.get_cmap('tab20', num_clusters)

        # Plotting
        plt.figure(figsize=(12, 8))
        for i, label in enumerate(unique_labels):
            cluster_indices = np.where(labels == label)[0]
            plt.scatter(features_tsne[cluster_indices, 0], features_tsne[cluster_indices, 1],
                        c=np.array(colors(i)).reshape(1, -1), label=f'Cluster {label}', alpha=0.6, s=20)
        
        # Highlight selected samples
        plt.scatter(features_tsne[selected_indices, 0], features_tsne[selected_indices, 1],
                    c='red', label='Selected Samples', edgecolors='black', linewidths=0.5, s=60)

        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.title(f't-SNE Visualization of Clusters - Cycle {cycle_num}')
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.grid(True)
        plt.tight_layout()

        # Ensure the directory exists
        output_dir = os.path.join('clustering', f'cycle_{cycle_num}')
        os.makedirs(output_dir, exist_ok=True)

        # Save the plot
        plt.savefig(os.path.join(output_dir, 'tsne_clusters.png'), dpi=300)
        plt.close()  # Close the plot to free memory

    # Include other methods as needed

if __name__ == '__main__':
    class Args:
        apply_pca = True
        pca_components = 50
        current_ckpt = 'path_to_current_checkpoint.pth'  # Replace with the path to your model checkpoint
        mcd_type = 'BALD'  # Options: 'BALD' or 'mean_std'
        mcd_iter = 10  # Number of stochastic forward passes in MCD

    args = Args()
    N_candidates = 1000  # Number of candidates to select using K-Means++
    N_samples = 200  # Number of samples to select using MCD
    cycle_num = 1  # Specify the cycle number

    kmeans_mcd = KMeansMCD(args)
    selected_image_paths = kmeans_mcd.deploy_kmeansMCD(N_candidates, N_samples, cycle_num)

    # Print or save the selected image paths as needed
    # print(f'Selected {len(selected_image_paths)} images for training:')
    # for path in selected_image_paths:
    #     print(path)
