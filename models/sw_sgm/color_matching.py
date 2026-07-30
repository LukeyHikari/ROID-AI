import numpy as np
import torch
from torch_scatter import scatter_mean

def get_affinity_metric(feat_pool0, feat_pool1):
    feat_pool0_tmp = feat_pool0 - feat_pool0.min(dim=0)[0]
    feat_pool0_normalized = feat_pool0_tmp / feat_pool0_tmp.sum(dim=0)
    feat_pool1_tmp = feat_pool1 - feat_pool1.min(dim=0)[0]
    feat_pool1_normalized = feat_pool1_tmp / feat_pool1_tmp.sum(dim=0)

    out = [feat_pool0_normalized, feat_pool1_normalized]
    return out

def get_centroids(label_map0, label_map1, use_gpu):
    lH, lW = label_map0.shape
    gridX, gridY = np.meshgrid(np.arange(lW), np.arange(lH))

    # Flatten the grids and label maps
    gridX_flattened = torch.tensor(gridX.astype(np.float32), requires_grad=False).reshape(lH*lW)
    gridY_flattened = torch.tensor(gridY.astype(np.float32), requires_grad=False).reshape(lH*lW)
    label_map0_flattened = torch.tensor(label_map0.reshape(lH*lW), dtype=torch.long)
    label_map1_flattened = torch.tensor(label_map1.reshape(lH*lW), dtype=torch.long)

    if use_gpu:
        gridX_flattened = gridX_flattened.cuda()
        gridY_flattened = gridY_flattened.cuda()
        label_map0_flattened = label_map0_flattened.cuda()
        label_map1_flattened = label_map1_flattened.cuda()
    
    # Get the centroids of each superpixel via scatter mean of the pixel coordinates weighted by the superpixel labels
    centroid0_X = scatter_mean(gridX_flattened, label_map0_flattened).cpu().numpy()
    centroid0_Y = scatter_mean(gridY_flattened, label_map0_flattened).cpu().numpy()
    centroid1_X = scatter_mean(gridX_flattened, label_map1_flattened).cpu().numpy()
    centroid1_Y = scatter_mean(gridY_flattened, label_map1_flattened).cpu().numpy()

    out = [centroid0_X, centroid0_Y, centroid1_X, centroid1_Y]
    return out

def get_matching_degree_matrix(label_map0, label_map1, affinity_metric0, affinity_metric1, centroid0_X, centroid0_Y,
                                    centroid1_X, centroid1_Y, superpixel_count0, superpixel_count1):
    
    # Get the number of color pieces from the label map
    # color_piece_count0 = len(np.unique(label_map0))
    # color_piece_count1 = len(np.unique(label_map1))
    color_piece_count0 = superpixel_count0
    color_piece_count1 = superpixel_count1

    # Initialize the matching degree matrix and penalties requirements
    lH, lW = label_map0.shape
    maxDistance = np.linalg.norm([lH, lW])
    # maxSizeDenominator = lH*lW

    label_num0 = len(np.unique(label_map0))
    label_num1 = len(np.unique(label_map1))
    
    matching_degree_matrix = torch.zeros(len(np.unique(label_map0)), len(np.unique(label_map1)))

    # Get the matching degree matrix
    for x in range(label_num0):
        for y in range(label_num1):
            matching_degree_matrix[x,y] = torch.sum(torch.min(affinity_metric0[:, x], affinity_metric1[:, y]))

            # Size Penalty
            num_pixels0 = float(superpixel_count0[x])
            num_pixels1 = float(superpixel_count1[y])

            # AnimeInterp Repo version
            size_difference = max(num_pixels0/num_pixels1, num_pixels1/num_pixels0)
            if size_difference > 3:
                matching_degree_matrix[x,y] -= size_difference / 20

            # AnimeInterp Paper version
            # size_difference = abs(num_pixels0 - num_pixels1) / maxSizeDenominator
            # matching_degree_matrix[x,y] -= 0.05 * size_difference

            # Distance penalty 
            distance = np.linalg.norm([centroid0_X[x] - centroid1_X[y], centroid0_Y[x] - centroid1_Y[y]])/maxDistance
            if distance > 0.14:
                matching_degree_matrix[x,y] -= distance / 5

    return matching_degree_matrix

def get_directional_map_metadata(matching_degree_matrix, descending = True):
    # Sort the matching degree matrix along both axes
    sorted_correlation_map0, ranks_0 = matching_degree_matrix.sort(dim=1, descending=descending)
    sorted_correlation_map1, ranks_1 = matching_degree_matrix.sort(dim=0, descending=descending)

    # Find the rank of a color piece as a candidate (this pixel corressponds to this pixel?)
    _, piece_rank0 = ranks_0.sort(dim=1, descending=False)
    _, piece_rank1 = ranks_1.sort(dim=0, descending=False)

    # Check whether candidate pieces are mutually the best match (this pixel corresponds to this pixel, and vice versa?)
    mutual_piece_ranking = piece_rank0 + piece_rank1
    piece_rank_0to1, matching_direction_0to1 = mutual_piece_ranking.min(dim=1)
    piece_rank_1to0, matching_direction_1to0 = mutual_piece_ranking.min(dim=0)

    out = [piece_rank_0to1, matching_direction_0to1, sorted_correlation_map0,
                piece_rank_1to0, matching_direction_1to0, sorted_correlation_map1]

    return out