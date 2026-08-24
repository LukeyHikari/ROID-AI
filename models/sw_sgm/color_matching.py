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
                                    centroid1_X, centroid1_Y, superpixel_count0, superpixel_count1,
                                    chunk_size=150):
    # chunk_size: max number of K0 rows processed per batch. Lower this if
    # you still OOM on a particular triplet, raise it for more speed on
    # triplets with low piece counts where the full matrix would fit fine.

    device = affinity_metric0.device

    lH, lW = label_map0.shape
    maxDistance = np.linalg.norm([lH, lW])

    label_num0 = len(np.unique(label_map0))
    label_num1 = len(np.unique(label_map1))

    counts0 = torch.as_tensor(superpixel_count0, dtype=torch.float32, device=device)  # (K0,)
    counts1 = torch.as_tensor(superpixel_count1, dtype=torch.float32, device=device)  # (K1,)

    cx0 = torch.as_tensor(centroid0_X, dtype=torch.float32, device=device)
    cy0 = torch.as_tensor(centroid0_Y, dtype=torch.float32, device=device)
    cx1 = torch.as_tensor(centroid1_X, dtype=torch.float32, device=device)
    cy1 = torch.as_tensor(centroid1_Y, dtype=torch.float32, device=device)

    matching_degree_matrix = torch.zeros(label_num0, label_num1, device=device)

    # ── Process K0 in chunks so we never build the full (N, K0, K1) tensor ──
    for start in range(0, label_num0, chunk_size):
        end = min(start + chunk_size, label_num0)

        a0_chunk = affinity_metric0[:, start:end].unsqueeze(2)   # (N, chunk, 1)
        a1 = affinity_metric1.unsqueeze(1)                        # (N, 1, K1)
        sim_chunk = torch.minimum(a0_chunk, a1).sum(dim=0)        # (chunk, K1)

        # Size penalty for this chunk
        ratio_a = counts0[start:end, None] / counts1[None, :]
        ratio_b = counts1[None, :] / counts0[start:end, None]
        size_difference = torch.maximum(ratio_a, ratio_b)
        size_mask = size_difference > 3
        sim_chunk = sim_chunk - size_mask.float() * (size_difference / 20)

        # Distance penalty for this chunk
        dx = cx0[start:end, None] - cx1[None, :]
        dy = cy0[start:end, None] - cy1[None, :]
        distance = torch.sqrt(dx**2 + dy**2) / maxDistance
        dist_mask = distance > 0.14
        sim_chunk = sim_chunk - dist_mask.float() * (distance / 5)

        matching_degree_matrix[start:end, :] = sim_chunk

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