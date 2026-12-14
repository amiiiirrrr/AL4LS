import numpy as np
from sklearn.metrics.pairwise import pairwise_distances
from tqdm import tqdm
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import os  # Import os for directory operations

class kCenterGreedy:
    def __init__(self, all_pts):
        self.all_pts = np.array(all_pts)
        self.dset_size = len(all_pts)
        self.min_distances = None
        self.already_selected = []

        # reshape if necessary
        if len(self.all_pts.shape) == 1:
            self.all_pts = self.all_pts.reshape(-1, 1)

    def update_dist(self, centers, only_new=True, reset_dist=False):
        if reset_dist:
            self.min_distances = None
        if only_new:
            centers = [p for p in centers if p not in self.already_selected]

        if len(centers) > 0:
            x = self.all_pts[centers]  # pick only centers
            dist = pairwise_distances(self.all_pts, x, metric='euclidean')

            if self.min_distances is None:
                self.min_distances = np.min(dist, axis=1).reshape(-1, 1)
            else:
                self.min_distances = np.minimum(self.min_distances, dist)

    def sample(self, already_selected, sample_size):
        # initially updating the distances
        self.update_dist(already_selected, only_new=False, reset_dist=True)
        self.already_selected = already_selected

        new_batch = []
        for _ in range(sample_size):
            if len(self.already_selected) == 0:
                ind = np.random.choice(np.arange(self.dset_size))
            else:
                ind = np.argmax(self.min_distances)

            assert ind not in already_selected
            self.update_dist([ind], only_new=True, reset_dist=False)
            new_batch.append(ind)
            self.already_selected.append(ind)

        max_distance = max(self.min_distances)
        # print("Max distance from cluster : %0.2f" % max_distance)

        return new_batch, max_distance

def deploy_coreset(N, cycle_num):
    # Load features and image paths
    data_labeled = np.load('coreset/labeled_features.npz', allow_pickle=True)
    features_labeled = data_labeled['features'].tolist()
    image_paths_labeled = data_labeled['image_paths'].tolist()

    data_unlabeled = np.load('coreset/unlabeled_features.npz', allow_pickle=True)
    features_unlabeled = data_unlabeled['features'].tolist()
    image_paths_unlabeled = data_unlabeled['image_paths'].tolist()

    # Combine features and image paths
    features_all = features_labeled + features_unlabeled
    image_paths_all = image_paths_labeled + image_paths_unlabeled

    # Convert features to numpy array
    features_all = np.array(features_all)
    total_samples = features_all.shape[0]

    # Perform t-SNE dimensionality reduction
    print('Performing t-SNE dimensionality reduction...')
    tsne = TSNE(n_components=2, random_state=42, verbose=1)
    features_tsne = tsne.fit_transform(features_all)

    # Update features_all with reduced features
    features_all_reduced = features_tsne

    # Prepare indices
    labeled_indices = np.arange(0, len(features_labeled))
    unlabeled_indices = np.arange(len(features_labeled), total_samples)

    # Initialize kCenterGreedy with reduced features
    kcg = kCenterGreedy(features_all_reduced)

    # Perform selection
    print('Selecting samples using k-Center Greedy on t-SNE reduced features...')
    new_batch_indices, max_distance_ = kcg.sample(already_selected=list(labeled_indices), sample_size=N)

    # Get the selected image paths
    selected_indices_in_unlabeled = [i - len(features_labeled) for i in new_batch_indices if i >= len(features_labeled)]
    selected_image_paths = [image_paths_unlabeled[i] for i in selected_indices_in_unlabeled]

    # t-SNE visualization
    visualize_tsne(cycle_num, features_all_reduced, labeled_indices, new_batch_indices, image_paths_all)

    # Return the selected image paths
    return selected_image_paths

def visualize_tsne(cycle_num, features_tsne, indices_labeled, selected_indices, image_paths_all):
    """
    Visualize features using t-SNE, color-coding labeled, unlabeled, and selected samples.
    """
    total_samples = features_tsne.shape[0]
    all_indices = np.arange(total_samples)

    # Prepare color mapping
    color_map = np.array(['blue'] * total_samples)  # Default color for unlabeled samples
    color_map[indices_labeled] = 'red'  # Labeled samples in red
    color_map[selected_indices] = 'green'  # Selected samples in green

    # Prepare labels for legend
    labels = np.array(['Unlabeled'] * total_samples)
    labels[indices_labeled] = 'Labeled'
    labels[selected_indices] = 'Selected'

    # Plotting
    plt.figure(figsize=(12, 8))
    for label, color in [('Unlabeled', 'blue'), ('Labeled', 'red'), ('Selected', 'green')]:
        idx = np.where(labels == label)
        plt.scatter(features_tsne[idx, 0], features_tsne[idx, 1], c=color, label=label, alpha=0.6, s=20)
    plt.legend()
    plt.title(f't-SNE Visualization of Features - Cycle {cycle_num}')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.grid(True)
    plt.tight_layout()

    # Ensure the directory exists
    output_dir = os.path.join('coreset', f'cycle_{cycle_num}')
    os.makedirs(output_dir, exist_ok=True)

    # Save the plot
    plt.savefig(os.path.join(output_dir, 'tsne_plot.png'), dpi=300)
    plt.close()  # Close the plot to free memory

def find_close_pairs(features_tsne, image_paths, threshold, max_pairs=10):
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
    N = 50  # Number of samples to select; adjust as needed
    cycle_num = 1  # Specify the cycle number
    selected_image_paths = deploy_coreset(N, cycle_num)
