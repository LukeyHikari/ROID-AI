from shared_vgg import createSharedVGG19
from fpn_connector import FPN
import super_pixel_pooling as spp
import color_segmentation as cs
import color_matching as cm
import coarse_flow as cf

import torch
import torchvision.transforms as transforms
import cv2
import numpy as np

def run_sgm(img0_bgr, img1_bgr, tar_size=(1280, 720), rank_sum_thr=10, use_gpu=True):
    """
    Runs the full SGM pipeline on two BGR numpy images.
    Returns (coarse_flow_0to1, coarse_flow_1to0) as CHW float numpy arrays.
    """
    shared_vgg19 = createSharedVGG19()
    if use_gpu:
        shared_vgg19 = shared_vgg19.cuda()

    toTensor = transforms.ToTensor()
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    # ── Resize ────────────────────────────────────────────────────────────────
    img0_rs = cv2.resize(img0_bgr, tar_size)
    img1_rs = cv2.resize(img1_bgr, tar_size)

    # ── Color piece segmentation ──────────────────────────────────────────────
    frame0_contour = cs.get_contour(img0_rs, 2, 20, [10, 10, 10]).astype(np.uint8)
    frame1_contour = cs.get_contour(img1_rs, 2, 20, [10, 10, 10]).astype(np.uint8)

    _, binMap0 = cv2.threshold(frame0_contour, 220, 255, cv2.THRESH_BINARY)
    _, binMap1 = cv2.threshold(frame1_contour, 220, 255, cv2.THRESH_BINARY)

    label_map0 = cs.squeeze_label_map(cs.trapped_ball_processed(binMap0, img0_rs))
    label_map1 = cs.squeeze_label_map(cs.trapped_ball_processed(binMap1, img1_rs))

    # ── VGG19 feature extraction ──────────────────────────────────────────────
    frame0_rgb = cv2.cvtColor(img0_rs, cv2.COLOR_BGR2RGB)
    frame1_rgb = cv2.cvtColor(img1_rs, cv2.COLOR_BGR2RGB)

    frame0_t = normalize(toTensor((frame0_rgb / 255.).astype(np.float32))).unsqueeze(0)
    frame1_t = normalize(toTensor((frame1_rgb / 255.).astype(np.float32))).unsqueeze(0)

    if use_gpu:
        frame0_t = frame0_t.cuda()
        frame1_t = frame1_t.cuda()

    with torch.no_grad():
        featx1_0, featx2_0, featx4_0, featx8_0, featx16_0 = shared_vgg19(frame0_t)
        featx1_1, featx2_1, featx4_1, featx8_1, featx16_1 = shared_vgg19(frame1_t)

    vgg_features_0 = [featx1_0, featx2_0, featx4_0, featx8_0, featx16_0]
    vgg_features_1 = [featx1_1, featx2_1, featx4_1, featx8_1, featx16_1]

    # ── FPN Connection ──────────────────────────────────────────────
    fpn = FPN(out_channels=256)
    if use_gpu:
        fpn = fpn.cuda()

    fpn_features_0 = fpn(vgg_features_0)
    fpn_features_1 = fpn(vgg_features_1)
    # For debugging: check the shapes of the FPN features
    # print("Printing shapes of FPN features for both images:")
    # for i, (f0, f1) in enumerate(zip(fpn_features_0, fpn_features_1), start=1):
    #     print(f"  p{i} (frame0): {f0.shape}, dtype={f0.dtype}, device={f0.device}")
    #     print(f"  p{i} (frame1): {f1.shape}, dtype={f1.dtype}, device={f1.device}")
    
    # ── Superpixel pooling ────────────────────────────────────────────────────
    lm0_x2 = label_map0[1::2, 1::2]
    lm0_x4 = lm0_x2[1::2, 1::2]
    lm0_x8 = lm0_x4[1::2, 1::2]
    lm1_x2 = label_map1[1::2, 1::2]
    lm1_x4 = lm1_x2[1::2, 1::2]
    lm1_x8 = lm1_x4[1::2, 1::2]

    feat_pool0 = torch.cat([
        spp.superpixel_pooling(featx1_0[0], label_map0, use_gpu),
        spp.superpixel_pooling(featx2_0[0], lm0_x2,    use_gpu),
        spp.superpixel_pooling(featx4_0[0], lm0_x4,    use_gpu),
        spp.superpixel_pooling(featx8_0[0], lm0_x8,    use_gpu),
    ], dim=0)

    feat_pool1 = torch.cat([
        spp.superpixel_pooling(featx1_1[0], label_map1, use_gpu),
        spp.superpixel_pooling(featx2_1[0], lm1_x2,    use_gpu),
        spp.superpixel_pooling(featx4_1[0], lm1_x4,    use_gpu),
        spp.superpixel_pooling(featx8_1[0], lm1_x8,    use_gpu),
    ], dim=0)

    # ── Color piece matching ──────────────────────────────────────────────────
    affinity_metric0, affinity_metric1 = cm.get_affinity_metric(feat_pool0, feat_pool1)
    centroid0_X, centroid0_Y, centroid1_X, centroid1_Y = cm.get_centroids(label_map0, label_map1, use_gpu)
    superpixel_count0 = spp.superpixel_count(label_map0)
    superpixel_count1 = spp.superpixel_count(label_map1)

    matching_degree_matrix = cm.get_matching_degree_matrix(
        label_map0, label_map1,
        affinity_metric0, affinity_metric1,
        centroid0_X, centroid0_Y, centroid1_X, centroid1_Y,
        superpixel_count0, superpixel_count1
    )

    meta = cm.get_directional_map_metadata(matching_degree_matrix)
    piece_rank_0to1, matching_direction_0to1, sorted_corrmap0 = meta[:3]
    piece_rank_1to0, matching_direction_1to0, sorted_corrmap1 = meta[3:]

    # ── Coarse flow ───────────────────────────────────────────────────────────
    coarse_flow_0to1, _ = cf.get_coarse_flow(
        label_map0, label_map1, img0_rs, img1_rs,
        piece_rank_0to1, matching_direction_0to1, sorted_corrmap0,
        centroid0_X, centroid0_Y, centroid1_X, centroid1_Y,
        rank_sum_thr=rank_sum_thr, use_gpu=use_gpu
    )
    coarse_flow_1to0, _ = cf.get_coarse_flow(
        label_map1, label_map0, img1_rs, img0_rs,
        piece_rank_1to0, matching_direction_1to0, sorted_corrmap1.transpose(1, 0),
        centroid1_X, centroid1_Y, centroid0_X, centroid0_Y,
        rank_sum_thr=rank_sum_thr, use_gpu=use_gpu
    )

    return coarse_flow_0to1, coarse_flow_1to0, fpn_features_0, fpn_features_1

if __name__ == "__main__":
    # Arguments. Placeholders for now; to replace with argument input
    use_gpu = True
    target_size = (1280, 720) 
    ranking_sum_threshold = 10

    # Create the shared VGG19 model
    shared_vgg19 = createSharedVGG19()
    if use_gpu:
        shared_vgg19 = shared_vgg19.cuda()
    toTensor = transforms.ToTensor()
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                        std=[0.229, 0.224, 0.225])

    # Create the FPN connector
    fpn = FPN(out_channels=256)

    # Load the images
    # TODO: Add actual image path loading from dataset
    input_frame_0 = cv2.imread("placeholder1.jpg") # Placeholder path for the first image
    input_frame_1 = cv2.imread("placeholder2.jpg") # Placeholder path for the second image

    # Resize the images to the target size for VGG19 input
    input_frame_0_resized = cv2.resize(input_frame_0, target_size)
    input_frame_1_resized = cv2.resize(input_frame_1, target_size)

    # --- Color piece segmentation --- #
    # Get the contours
    frame0_contour = cs.get_contour(input_frame_0_resized, 2, 20, [10,10,10]).astype(np.uint8)
    frame1_contour = cs.get_contour(input_frame_1_resized, 2, 20, [10,10,10]).astype(np.uint8)
    # frame0_contour = cs.get_contour(input_frame_0_resized, 1, 20, [30,40,30]).astype(np.uint8)
    # frame1_contour = cs.get_contour(input_frame_1_resized, 1, 20, [30,40,30]).astype(np.uint8)

    ret, binaryMap0 = cv2.threshold(frame0_contour, 220, 255, cv2.THRESH_BINARY)
    ret, binaryMap1 = cv2.threshold(frame1_contour, 220, 255, cv2.THRESH_BINARY)

    # Fill the contours and squeeze the segmentation map to get final color piece labels 
    segmentation_map0 = cs.trapped_ball_processed(binaryMap0, input_frame_0_resized)
    segmentation_map1 = cs.trapped_ball_processed(binaryMap1, input_frame_1_resized)
    label_map0 = cs.squeeze_label_map(segmentation_map0)
    label_map1 = cs.squeeze_label_map(segmentation_map1)

    # Extract features from the Gengas and create the FPN feature maps
    frame0_rgb = cv2.cvtColor(input_frame_0_resized, cv2.COLOR_BGR2RGB)
    frame1_rgb = cv2.cvtColor(input_frame_1_resized, cv2.COLOR_BGR2RGB)
    frame0_tensor = normalize(toTensor(frame0_rgb/255), dtype=torch.float)
    frame0_tensor = frame0_tensor.unsqueeze(0)
    frame1_tensor = normalize(toTensor(frame1_rgb/255), dtype=torch.float)
    frame1_tensor = frame1_tensor.unsqueeze(0)

    if use_gpu:
        frame0_tensor = frame0_tensor.cuda()
        frame1_tensor = frame1_tensor.cuda()

    # --- Shared weight VGG19 feature extraction --- #
    featx1_0, featx2_0, featx4_0, featx8_0, featx16_0 = shared_vgg19(frame0_tensor)
    featx1_1, featx2_1, featx4_1, featx8_1, featx16_1 = shared_vgg19(frame1_tensor)

    # --- FPN Creation --- #
    fpn0 = fpn([featx1_0, featx2_0, featx4_0, featx8_0, featx16_0])
    fpn1 = fpn([featx1_1, featx2_1, featx4_1, featx8_1, featx16_1])

    # --- Super pixel pooling --- #
    # Downsample the label maps
    label_map0_x2 = label_map0[1::2, 1::2]
    label_map0_x4 = label_map0_x2[1::2, 1::2]
    label_map0_x8 = label_map0_x4[1::2, 1::2]
    label_map1_x2 = label_map1[1::2, 1::2]
    label_map1_x4 = label_map1_x2[1::2, 1::2]
    label_map1_x8 = label_map1_x4[1::2, 1::2]

    # Perform super pixel pooling
    featx1_pool0 = spp.superpixel_pooling(featx1_0[0], label_map0, use_gpu)
    featx2_pool0 = spp.superpixel_pooling(featx2_0[0], label_map0_x2, use_gpu)
    featx4_pool0 = spp.superpixel_pooling(featx4_0[0], label_map0_x4, use_gpu)
    featx8_pool0 = spp.superpixel_pooling(featx8_0[0], label_map0_x8, use_gpu)
    featx1_pool1 = spp.superpixel_pooling(featx1_1[0], label_map1, use_gpu)
    featx2_pool1 = spp.superpixel_pooling(featx2_1[0], label_map1_x2, use_gpu)
    featx4_pool1 = spp.superpixel_pooling(featx4_1[0], label_map1_x4, use_gpu)
    featx8_pool1 = spp.superpixel_pooling(featx8_1[0], label_map1_x8, use_gpu)

    feat_pool0 = torch.cat([featx1_pool0, featx2_pool0, featx4_pool0, featx8_pool0], dim=0)
    feat_pool1 = torch.cat([featx1_pool1, featx2_pool1, featx4_pool1, featx8_pool1], dim=0)

    # --- Color piece matching --- #
    # Get prerequisites for color piece matching: affinity metrics, centroids, superpixel counts
    affinity_metric0, affinity_metric1 = cm.get_affinity_metric(feat_pool0, feat_pool1)
    centroid0_X, centroid0_Y, centroid1_X, centroid1_Y = cm.get_centroids(label_map0, label_map1, use_gpu)
    superpixel_count0 = spp.superpixel_count(label_map0)
    superpixel_count1 = spp.superpixel_count(label_map1)

    # Get the matching degree matrix
    matching_degree_matrix = cm.get_matching_degree_matrix(label_map0, label_map1,
                                                            affinity_metric0, affinity_metric1,
                                                            centroid0_X, centroid0_Y, centroid1_X, centroid1_Y,
                                                            superpixel_count0, superpixel_count1)
    
    # Get the forward and backward map
    matching_metadata = cm.get_directional_map_metadata(matching_degree_matrix)
    piece_rank_0to1, matching_direction_0to1, sorted_correlation_map0 = matching_metadata[:3] 
    piece_rank_1to0, matching_direction_1to0, sorted_correlation_map1 = matching_metadata[3:]

    # Get the number of reliable matches in the bidirectional maps based on the ranking sum threshold
    matched_pixel_count_0to1 = (piece_rank_0to1 < ranking_sum_threshold).sum()
    matched_pixel_count_1to0 = (piece_rank_1to0 < ranking_sum_threshold).sum()
    total_matches = (matched_pixel_count_0to1 + matched_pixel_count_1to0) / 2

    # --- Coarse flow computation --- #
    coarse_guidance_flow_0to1 = cf.get_coarse_flow(label_map0, label_map1,
                                                    input_frame_0_resized, input_frame_1_resized,
                                                    piece_rank_0to1, matching_direction_0to1, sorted_correlation_map0,
                                                    centroid0_X, centroid0_Y, centroid1_X, centroid1_Y,
                                                    rank_sum_thr=ranking_sum_threshold, use_gpu=use_gpu)
    coarse_guidance_flow_1to0 = cf.get_coarse_flow(label_map1, label_map0,
                                                    input_frame_1_resized, input_frame_0_resized,
                                                    piece_rank_1to0, matching_direction_1to0, sorted_correlation_map1.transpose(1,0),
                                                    centroid1_X, centroid1_Y, centroid0_X, centroid0_Y,
                                                    rank_sum_thr=ranking_sum_threshold, use_gpu=use_gpu)