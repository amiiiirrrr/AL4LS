import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import os

class KmeasnClustering:
    def __init__(self, args):
        self.args = args

    def deploy_clustering(self, method_dir, N, cycle_num):
        # Load features and image paths
        path_npz = os.path.join(method_dir, 'unlabeled_features.npz')
        data_unlabeled = np.load(path_npz, allow_pickle=True)
        features_unlabeled = data_unlabeled['features'].tolist()
        image_paths_unlabeled = data_unlabeled['image_paths'].tolist()

        # Convert features to numpy array
        features_unlabeled = np.array(features_unlabeled)
        total_samples = features_unlabeled.shape[0]

        # Optional: Apply PCA for dimensionality reduction
        if self.args.apply_pca:
            print('Applying PCA for dimensionality reduction...')
            pca_components = self.args.pca_components
            if pca_components > total_samples:
                pca_components = total_samples
            pca = PCA(n_components=pca_components, random_state=42)
            features_reduced = pca.fit_transform(features_unlabeled)
        else:
            features_reduced = features_unlabeled

        # K-Means Clustering
        # print(f'Performing K-Means clustering with {N} clusters...')
        kmeans = KMeans(n_clusters=N, random_state=42)
        kmeans.fit(features_reduced)
        labels = kmeans.labels_
        cluster_centers = kmeans.cluster_centers_

        # Select Representative Images
        print('Selecting representative images from each cluster...')
        selected_indices = []
        for i in range(N):
            cluster_indices = np.where(labels == i)[0]
            cluster_features = features_reduced[cluster_indices]
            centroid = cluster_centers[i]
            distances = np.linalg.norm(cluster_features - centroid, axis=1)
            closest_index = cluster_indices[np.argmin(distances)]
            selected_indices.append(closest_index)

        # Get the selected image paths
        selected_image_paths = [image_paths_unlabeled[i] for i in selected_indices]

        # t-SNE Visualization
        self.visualize_tsne_clustering(cycle_num, features_reduced, labels, selected_indices, image_paths_unlabeled, self.args.apply_pca, method_dir)

        # Return the selected image paths
        return selected_image_paths

    def visualize_tsne_clustering(self, cycle_num, features, labels, selected_indices, image_paths_unlabeled, applied_pca, method_dir):
        """
        Visualize features using t-SNE, color-coding clusters and highlighting selected samples.
        """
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
        output_dir = os.path.join(method_dir, f'cycle_{cycle_num}')
        # output_dir = os.path.join('clustering', f'cycle_{cycle_num}')
        os.makedirs(output_dir, exist_ok=True)

        # Save the plot
        plt.savefig(os.path.join(output_dir, 'tsne_clusters.png'), dpi=300)
        plt.close()  # Close the plot to free memory

    def find_close_pairs(self, features_tsne, image_paths, threshold, max_pairs=10):
        """
        Find pairs of samples whose t-SNE embeddings are closer than the threshold.

        Parameters:
        - features_tsne: np.array of shape (n_samples, 2)
        - image_paths: list of image paths corresponding to samples
        - threshold: float, distance threshold
        - max_pairs: int, maximum number of pairs to find

        Returns:
        - close_pairs: list of tuples (image_path1, image_path2, distance)
        """
        from scipy.spatial.distance import pdist, squareform

        # Compute pairwise distances
        distances = pdist(features_tsne, metric='euclidean')
        distance_matrix = squareform(distances)

        # Find indices where distance is less than threshold
        indices = np.argwhere(distance_matrix < threshold)
        # Remove pairs with the same index and duplicate pairs
        indices = indices[indices[:, 0] < indices[:, 1]]

        # Collect pairs and distances
        pairs = []
        for idx1, idx2 in indices:
            dist = distance_matrix[idx1, idx2]
            pairs.append((idx1, idx2, dist))

        # Sort pairs by distance
        pairs.sort(key=lambda x: x[2])

        # Limit to max_pairs
        pairs = pairs[:max_pairs]

        # Retrieve image paths
        close_pairs = []
        for idx1, idx2, dist in pairs:
            img1 = image_paths[idx1]
            img2 = image_paths[idx2]
            close_pairs.append((img1, img2, dist))

        return close_pairs

if __name__ == '__main__':
    N = 200  # Number of clusters and samples to select; adjust as needed
    cycle_num = 1  # Specify the cycle number
    selected_image_paths = deploy_clustering(N, cycle_num)
    # Print or save the selected image paths as needed
    # print(f'Selected {len(selected_image_paths)} images for training:')
    # for path in selected_image_paths:
    #     print(path)
