import numpy as np
import cv2
import torch
from utils.softsplat import softsplat
from utils.alternative_warp import ForwardWarp
from super_pixel_pooling import superpixel_count
from color_segmentation_util.trapped_ball import show_fill_map

def get_bounding_rect(points):
    """Get a bounding rect of points.

    # Arguments
        points: array of points.
    # Returns
        rect coord
    """
    x1, y1, x2, y2 = np.min(points[1]), np.min(points[0]), np.max(points[1]), np.max(points[0])
    return x1, y1, x2, y2

def get_deformable_flow(flowObj, frame0, label_mask_0, box_1, 
                                frame1, label_mask_1, box_2, 
                                warp_func=None, use_gpu=False):
    # Crop the boolean masks to the bounding box
    mask0_patch = label_mask_0[box_1[1]:box_1[3]+1, box_1[0]:box_1[2] +1]
    mask1_patch = label_mask_1[box_2[1]:box_2[3]+1, box_2[0]:box_2[2] +1]

    # Preprocess the patches to target the specific superpixel for flow estimation using DIS
    # Grayscale; Crop the patch to the bounding box; Zero out non-superpixel regions; Increase brightness if needed
    gray0 =  cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    frame0_patch = gray0[box_1[1]:box_1[3]+1, box_1[0]:box_1[2]+1]
    frame0_patch[np.invert(mask0_patch)] = 0

    gray1 =  cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    frame1_patch = gray1[box_2[1]:box_2[3]+1, box_2[0]:box_2[2]+1 ]
    frame1_patch[np.invert(mask1_patch)] = 0

    if np.mean(frame0_patch[mask0_patch]) < 20:
        frame0_patch[mask0_patch] = 0.8*frame0_patch[mask0_patch] + 0.2*200

    if np.mean(frame1_patch[mask1_patch]) < 20:
        frame1_patch[mask1_patch] = 0.8*frame1_patch[mask1_patch] + 0.2*200

    # Get the target padding size and enforce 16px min size and add 10px padding to prevent border effect in DIS flow estimation
    tarH = max(frame0_patch.shape[0], frame1_patch.shape[0], 16) + 10
    tarW = max(frame0_patch.shape[1], frame1_patch.shape[1], 16) + 10

    # Compute the patch padding; center the patches for symmetry in DIS flow estimation
    H0_front_pad = int((tarH - frame0_patch.shape[0])//2)
    H0_back_pad = tarH - H0_front_pad -frame0_patch.shape[0]
    W0_front_pad = int((tarW - frame0_patch.shape[1])//2)
    W0_back_pad = tarW - W0_front_pad - frame0_patch.shape[1]

    H1_front_pad = int((tarH - frame1_patch.shape[0])//2)
    H1_back_pad = tarH - H1_front_pad -frame1_patch.shape[0]
    W1_front_pad = int((tarW - frame1_patch.shape[1])//2)
    W1_back_pad = tarW - W1_front_pad - frame1_patch.shape[1]
    
    # Apply the padding to the patch and its mask
    frame0_patch_pad = np.pad(frame0_patch, ([H0_front_pad, H0_back_pad], [W0_front_pad, W0_back_pad]), mode='constant')
    mask0_patch_pad =  np.pad(mask0_patch.astype(np.uint8), ([H0_front_pad, H0_back_pad], [W0_front_pad, W0_back_pad]), mode='constant')
    
    frame1_patch_pad = np.pad(frame1_patch, ([H1_front_pad, H1_back_pad], [W1_front_pad, W1_back_pad]), mode='constant')
    mask1_patch_pad =  np.pad(mask1_patch.astype(np.uint8), ([H1_front_pad, H1_back_pad], [W1_front_pad, W1_back_pad]), mode='constant')
    
    # Compute flow between patches using DIS
    patch_flow = flowObj.calc(frame0_patch_pad,  frame1_patch_pad,  None)
    
    # Trust flow (=1) if warp_func is None
    union_rate = 1
    if warp_func is not None:
        # Convert the patch flow and mask to tensors for warping
        patch_flow_tensor = torch.Tensor(patch_flow.transpose([2,0,1])).unsqueeze(0).contiguous() # -> (1, 2, H, W)
        fwarp_mask_tensor = torch.Tensor(mask1_patch_pad).unsqueeze(0).unsqueeze(0).contiguous() # -> (1, 1, H, W)

        # Forward warp the mask to get union rate for reliability verification of the flow estimation
        # Use softsplat forward warp if GPU is available for better warping quality; otherwise, use the alternative forward warp
        if use_gpu:
            fwarp_mask_tensor = warp_func(fwarp_mask_tensor.cuda(), patch_flow_tensor.cuda())
        else:
            fwarp_mask_tensor, norm = warp_func(fwarp_mask_tensor, patch_flow_tensor)
            fwarp_mask_tensor[norm > 0] = fwarp_mask_tensor[norm > 0] / norm[norm > 0]
        
        # Convert the warped masks back to numpy & remove very small values caused by warping artifacts
        fwarp_mask = fwarp_mask_tensor[0][0].cpu().numpy()
        kernel = np.ones((5,5), np.uint8)
#         fwarp_mask_close = cv2.morphologyEx(fwarp_mask, cv2.MORPH_CLOSE, kernel)
        fwarp_mask_close = fwarp_mask
        fwarp_mask_close[fwarp_mask_close<0.05] = 0
        
        # Compute the union rate by calculating the ratio of the overlap between the warped and target mask
        union_region = np.logical_and(fwarp_mask_close.astype(np.bool), mask1_patch_pad.astype(np.bool))
        union_rate = np.sum(union_region.astype(np.bool))/np.sum(fwarp_mask_close.astype(np.bool))

    ###
    mask0_patch_pad = np.pad(mask0_patch, ([H0_front_pad, H0_back_pad], [W0_front_pad, W0_back_pad]), mode='constant')
    mask_tmp = np.repeat(mask0_patch_pad[:,:,np.newaxis], 2, axis=2)
    points_in_patch = np.where(mask0_patch_pad)
    
    # Return the raw DIS patch flow, pixel coordinates of patch pixels, and union rate for reliability verification
    return patch_flow, points_in_patch, union_rate

def get_coarse_flow(label_map0, label_map1, frame0, frame1,
                        rank_sum, matching, sorted_corrMap, 
                        mean_X_A, mean_Y_A, mean_X_B, mean_Y_B, 
                        rank_sum_thr=0, use_gpu=False):
    # Get the spatial dimensions of the label map, the number of unique superpixels, and the pixels counts of each superpixel
    lH, lW = label_map0.shape
    max_pixelno = lH*lW
    labelNum = len(np.unique(label_map0))
    pixelCounts0 = superpixel_count(label_map0)
    pixelCounts1 = superpixel_count(label_map1)
    
    # Initialize the guidance flow to 0
    guideflow_X = np.zeros([lH, lW])
    guideflow_Y = np.zeros([lH, lW])

    # Create color patches for visualization of the matching results
    color_patch1 = show_fill_map(label_map0)
    color_patch2 = show_fill_map(label_map1)

    # Initialize the optical flow estimation object (DIS) and set its parameters
    flowObj = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flowObj.setVariationalRefinementIterations(25)
    flowObj.setFinestScale(0) # max 6
    flowObj.setGradientDescentIterations(50)

    # Determine the forward warping function to use based on GPU availability
    if use_gpu:
        func_fwarp2 = softsplat.ModuleSoftsplat('average')
    else:
        func_fwarp2 = ForwardWarp()
 
    # 
    for label_map0_superpixel_id in range(labelNum):
        # Get the number of pixels in the current superpixel
        # labelMask = (label_map1 == l_id_1)
        pixel_num0 = pixelCounts0[label_map0_superpixel_id]

        # Get the corresponding superpixel in the second frame based on the matching results
        label_map1_superpixel_id = matching[label_map0_superpixel_id].item()

        # Get the flow vectors of the current superpixel centroids and its Euclidean magnitude displacement (np.linalg.norm)
        curFlowX = mean_X_B[label_map1_superpixel_id] - mean_X_A[label_map0_superpixel_id]
        curFlowY = mean_Y_B[label_map1_superpixel_id] - mean_Y_A[label_map0_superpixel_id]
        flowLen = np.linalg.norm([curFlowX, curFlowY])

        # Create a boolean mask for the pixels if it belongs to the current pixel
        label_mask0 = (label_map0 == label_map0_superpixel_id)
        label_mask1 = (label_map1 == label_map1_superpixel_id)

        # Check if superpixel is not 3x larger than its matched counterpart to prevent unreliable matches
        pixel_num_1 = pixelCounts1[label_map1_superpixel_id]
        isAreaValid = (max(pixel_num0/pixel_num_1, pixel_num_1/pixel_num0) < 3)

        # Check superpixel validity based on match confidence, flow magnitude, superpixel size, and area validity to prevent unreliable matches
        isValidPatch = (rank_sum[label_map0_superpixel_id] <= rank_sum_thr
                        and flowLen <= 250
                        and pixel_num0 < max_pixelno*0.12
                        and pixel_num0 > 50
                        and isAreaValid)


        if not isValidPatch: # Set invalid superpixel flow vectors to 0 and its flow visualization to white
            guideflow_X[label_mask0] = 0
            guideflow_Y[label_mask0] = 0
            for cc in range(3):
                color_patch1[:, :, cc][label_mask0] = 255
        else:
            # Get the bounding boxes of the superpixels in the two frames and crop the patches accordingly for flow estimation
            points_1 = np.where(label_mask0)
            points_2 = np.where(label_mask1)
            box_0 = get_bounding_rect(points_1)
            box_1 = get_bounding_rect(points_2)

            # Compute the deformable flow, the coordinates of the pixels in the patch, and patches' warped mask union rate
            patch_flow, points_in_patch, union_rate = get_deformable_flow(flowObj, 
                                                        frame0, label_mask0, box_0, 
                                                        frame1, label_mask1, box_1,
                                                        warp_func=func_fwarp2, 
                                                        use_gpu=use_gpu)
               
            if union_rate > 0.8: # Check the union rate to prevent unreliable matches with low overlap in the warped mask
                # Unpack the last dimension of the patch flow
                patch_flow_X = patch_flow[:,:,0]
                patch_flow_Y = patch_flow[:,:,1]

                # Add the shift base centroid displacement to the deformable flow to get the final coarse flow
                guideflow_X[points_1] = (box_1[0] + box_1[2] - box_0[0] - box_0[2])/2 + patch_flow_X[points_in_patch]
                guideflow_Y[points_1] = (box_1[1] + box_1[3] - box_0[1] - box_0[3])/2 + patch_flow_Y[points_in_patch]

                # Match the color of the superpixels if they match for visual verification of the matching results
                for cc in range(3):
                    color_patch1[:, :, cc][label_mask0] = color_patch2[:, :, cc][label_mask1][0]
            else: # Set invalid superpixel flow vectors to 0 and its flow visualization to white
                guideflow_X[label_mask0] = 0
                guideflow_Y[label_mask0] = 0
                for cc in range(3):
                    color_patch1[:, :, cc][label_mask0] = 255

    # Concatenate the X and Y into a single tensor
    guideflow = np.concatenate((guideflow_X[np.newaxis,:,:], guideflow_Y[np.newaxis,:,:]), axis=0)
    # Get the color patch for visualization of the matching results by concatenating the two color patches of the two frames
    matching_color_patch = np.hstack((color_patch1, color_patch2)).astype(np.uint8)

    return guideflow, matching_color_patch