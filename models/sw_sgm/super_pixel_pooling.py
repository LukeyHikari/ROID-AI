import numpy as np
import torch
from torch_scatter import scatter_mean
from torch_scatter import scatter_add

def superpixel_count (label_map):
    _, pixel_counts = np.unique(label_map, return_counts=True)

    # Simple util function to count the number of pixel per superpixel
    return pixel_counts

def superpixel_pooling(label_map, feature_map, use_gpu = False):
    fC, fH, fW = feature_map.shape
    lH, lW = label_map.shape

    if fH != lH or fW != lW:
        print("Error: feature map and label map dimensions do not match.")
        return ValueError("Dimension mismatch between feature map and label map.")

    # Flatten both labels and features to 2D (C, H*W) and 1D (H*W) respectively
    flattened_features = feature_map.reshape([fC, fH * fW]) 
    flattened_labels = torch.tensor(label_map.reshape(fH*fW), dtype=torch.long)

    if use_gpu:
        flattened_features = flattened_features.cuda()
        flattened_labels = flattened_labels.cuda()

    # Superpixel pooling using scatter_mean; mean features are assigned to each superpixel label (along pixel dimensions)
    poolMean = scatter_mean(flattened_features, flattened_labels, dim=1)

    return poolMean