"""
metric_evaluation.py -- ATD-12K test metrics for ROIDAI.

Adapted from AnimeInterp's evaluation, extended with LPIPS and Chamfer Distance.
Reports PSNR / SSIM / IE / LPIPS / CD on the whole frame, on the annotated
motion RoI, and per difficulty level.

    python metric_evaluation.py --ckpt checkpoints/ATD12K/best.pth

Checkpoints must come from the option 3 architecture (commit 10b2ddf onward).
Earlier ones, such as roidai_final_v2.pth, need that older code to load.

Resuming
--------
A full 2000-clip pass takes hours on one laptop GPU, so the run is designed to
be interrupted. Each clip's scores are appended to ``<store_path>/results.csv``
as soon as they exist; re-running the same command skips every clip already in
that file and carries on. Ctrl-C costs at most the clip in flight.

The checkpoint's SHA-256 prefix is stored on every row, so resuming into a
store written by a *different* checkpoint aborts rather than silently blending
two models' numbers into one table. ``--restart`` throws the CSV away and starts
over; ``--summary_only`` reprints the statistics from the CSV without loading
the model at all.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch  
import torchvision.transforms as TF
import kornia
import lpips as lpips_lib
import scipy.ndimage
from skimage.metrics import peak_signal_noise_ratio as compare_psnr, structural_similarity as compare_ssim 

from train.atd_12k import AniTripletWithSGMFlow, FIXED_T, MEAN, TRAIN_SIZE  # dataset class, fixed interpolation time t, per-channel mean to add back, and the 960x540 working resolution
from train.checkpoint import extract_state  # pulls the model state_dict out of whatever wrapper the checkpoint was saved in
from models.ROIDAI import ROIDAI  # the interpolation model under test

# CSV filename, fields, and annotation map
CSV_NAME = 'results.csv'
CSV_FIELDS = ['clip', 'level', 'ckpt_sha',
              'psnr', 'ssim', 'ie', 'lpips', 'chamfer',  # whole-frame metrics
              'psnr_roi', 'ssim_roi', 'lpips_roi', 'chamfer_roi', 'time']  # motion-RoI metrics plus forward-pass time
LEVELS = {0: 'easy', 1: 'mid', 2: 'hard'} 

#   Helper function to compute the edge map of a batch of images using Difference of Gaussians (DoG)
#   Parameters:
#   img = input image tensor (B, 3, H, W) in [0, 1]; t = edge sharpness gain; sigma = base blur
#   k = blur ratio between the two Gaussians; epsilon = threshold offset
#   kernel_factor = how many sigmas to cover with the Gaussian kernel size
#   clip = whether to clamp the output to [0, 1] or leave it raw
def batch_dog(img, t=2.0, sigma=1.0, k=1.6, epsilon=0.01, kernel_factor=4, clip=False):
    """Difference of Gaussians edge extractor.
    Input : (B, 3, H, W)  float32  [0, 1]
    Output: (B, 1, H, W)  float32        – edge response
    """
    # Unpack the image, but only check the channel count; batch size, height, and width are unused here
    # Drop the alpha channel and convert to grayscale if the input has 3 or 4 channels
    bs, ch, h, w = img.shape
    if ch in [3, 4]:
        img = kornia.color.rgb_to_grayscale(img[:, :3])
    else:  
        assert ch == 1  # must already be grayscale, otherwise fail loudly
    # Compute the kernel sizes for the narrow and wide Gaussian blurs based on sigma and k, ensuring they are odd and at least 3
    # The narrow Gaussian covers ~kernel_factor sigmas on each side, while the wide Gaussian uses sigma scaled by k
    kern0 = max(2 * int(sigma * kernel_factor) + 1, 3)
    kern1 = max(2 * int(sigma * k * kernel_factor) + 1, 3)

    # Apply the two Gaussian blurs to the image using kornia's gaussian_blur2d, with border replication to avoid edge artifacts
    # The narrow blur uses the base sigma, while the wide blur uses sigma scaled by k
    g0 = kornia.filters.gaussian_blur2d(img, (kern0, kern0), (sigma, sigma),     border_type='replicate')
    g1 = kornia.filters.gaussian_blur2d(img, (kern1, kern1), (sigma*k, sigma*k), border_type='replicate')  

    # Compute the Difference of Gaussians response, amplify it by t, center it around 0.5, and shift down by epsilon
    ans = 0.5 + t * (g1 - g0) - epsilon
    return ans.clip(0, 1) if clip else ans  # optionally clamp to [0, 1], otherwise return the raw response

#  Helper function to create a distance map from a batch of binary edge maps using Euclidean Distance Transform (EDT)
def batch_edt(img):
    """Euclidean Distance Transform (CPU/scipy).
    Input : (B, H, W)  float32  binary
    Output: (B, H, W)  float32  distance map
    """
    # Remove channel dimension if present
    if len(img.shape) == 4:
        img = img.squeeze(1)

    # Compute the distance transform for each image in the batch using the heigh and width
    # of the image to calculate the maximum possible distance (the diagonal of the image)
    bs, h, w = img.shape
    diam2  = h**2 + w**2
    odtype = img.dtype
    sums   = img.sum(dim=(1, 2))  # Detect empty edge maps by summing each image's pixels; if the sum is zero, the image has no edges

    # Compute the distance transform using scipy.ndimage.distance_transform_edt for each image
    # in the batch and then stack the results into a single tensor.
    ans = torch.tensor(np.stack([
        # If the image has at least one edge pixel, compute the distance transform;
        # otherwise, fill with the image diagonal as the worst-case distance
        scipy.ndimage.distance_transform_edt(i.cpu().numpy())
        if s != 0 
        else np.ones((h, w)) * np.sqrt(diam2)
        for i, s in zip(1 - img.cpu(), sums)  # iterate over inverted maps (edges become 0) paired with their edge counts
    ]), dtype=odtype)  # cast the result to the original dtype
    return ans  # (B, H, W) distance maps, on CPU

# Helper function to compute the symmetric Chamfer distance between two batches of binary edge maps
# The Chamfer distance measures how far the predicted edges are from the ground truth edges and vice versa, averaged over the batch.
def batch_chamfer_distance(gt, pred):
    """Symmetric Chamfer Distance.
    Input : (B, H, W)  float32  binary edge maps
    Output: (B,)       float32  per-image scores
    """
    # Get the height and width of the edge maps to normalize the distances by the image diagonal
    h, w = gt.shape[-2], gt.shape[-1]  
    dgt   = batch_edt(gt)  # distance of every pixel to the nearest ground-truth edge
    dpred = batch_edt(pred)  # distance of every pixel to the nearest predicted edge

    # Compute the Chamfer distance in both directions: from GT to prediction and from prediction to GT
    t = (gt   * dpred.to(gt.device)).float().mean((-2, -1)) / np.sqrt(h**2 + w**2)  
    p = (pred * dgt.to(pred.device)).float().mean((-2, -1)) / np.sqrt(h**2 + w**2)
    return (t + p) / 2  # average the two directions to make the metric symmetric

#   Helper function to convert a numpy image to a model-style tensor
def to_metric_tensor(img_np, device):
    """Convert (H, W, 3) numpy [0,1] → (1, 3, H, W) float tensor."""
    return torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float().to(device)  # HWC -> CHW, add batch dim, cast to float32, move to device

#  Helper function to format mean and std of an array for reporting
def fmt_mean_std(arr, fmt='f'):
    """Return 'mean: X  std: Y' string. Use fmt='E' for scientific notation."""
    # Print mean and std of an array, optionally in scientific notation. Default is full-precision floats.
    if fmt == 'E':  
        return 'mean: {:.4E}  std: {:.4E}'.format(np.mean(arr), np.std(arr))
    return 'mean: {}  std: {}'.format(np.mean(arr), np.std(arr))

#   Helper function to compute the SHA-256 hash of a file for checkpoint fingerprinting using the first 12 hex digits
def ckpt_sha(path):
    """First 12 hex digits of the checkpoint's SHA-256 -- the run's identity."""
    h = hashlib.sha256()  # create the hash object
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):  # read 1 MiB at a time until EOF (empty bytes) so large files don't load into RAM
            h.update(chunk)
    return h.hexdigest()[:12]

#   Helper function to read already scored clips and skipping them for resuming evaluation
def read_done(csv_path, sha):  # loads previously scored clips from results.csv
    """Load already-scored clips as {clip: row}.

    A kill mid-write leaves a half-written final line; DictReader hands that
    back with missing values, and it is dropped so the clip is simply redone.
    """
    if not os.path.exists(csv_path):  # no CSV yet means a fresh run
        return {}
    done = {}  # clip name -> row dict
    with open(csv_path, newline='') as f:  # open for reading; newline='' is the csv module's required setting
        for row in csv.DictReader(f):  # iterate rows as dicts keyed by header names
            # Skip malformed rows (e.g. half-written by a Ctrl-C mid-write). They will be rescored.
            if any(row.get(k) in (None, '') for k in CSV_FIELDS):
                continue  
            # Aborth if checkpoint fingerprint does not match; avoids mixing two models' scores into one table.
            if row['ckpt_sha'] != sha:  
                raise SystemExit(
                    "{} was written by checkpoint {}, but this run uses {}.\n"
                    "Mixing two models' scores into one table would go unnoticed, so "
                    "point --store_path somewhere else or pass --restart."
                    .format(csv_path, row['ckpt_sha'], sha))
            # Record already scored clips in a dict for quick skipping
            done[row['clip']] = row  
    return done  # dict of completed clips

# Core loop: runs the model and metrics over the unscored clips
def score_clips(args, testset, clips, todo, sha, writer, handle, done):
    """Run the model over `todo` indices, appending one CSV row per clip."""
    # Use the GPU if available, otherwise CPU, load the model onto that device, and switch it to evaluation mode
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = ROIDAI(None).to(device).eval()
    # Load the checkpoint file onto the device and unwrap its state_dict.
    # The `weights_only=False` argument allows non-tensor contents to be included in the state.
    state = extract_state(torch.load(args.ckpt, map_location=device, weights_only=False))

    # Check that the checkpoint has the expected keys for the synthesis architecture because it was
    # trained with that architecture. If not, abort with an explanation instead of a confusing load_state_dict error.
    if 'ai_feat.conv1.weight' not in state: 
        raise SystemExit(
            "{} predates the option 3 synthesis rewrite (no ai_feat weights), so it "
            "does not load into the current model. Evaluate it from commit af0e5a2."
            .format(args.ckpt))

    # Load the model weights from the checkpoint into the model, using strict=True to ensure that all expected keys are present
    # and no unexpected keys are in the state_dict. This prevents silent mismatches between the model architecture and the checkpoint.
    model.load_state_dict(state, strict=True)  

    # Create a tensor for the per-channel mean to add back to the model's output, reshaped to (1, 3, 1, 1)
    # for broadcasting over the batch and spatial dimensions, and move it to the same device as the model
    # This is done because the datasetloader normalizes the input frames by subtracting the mean. Which is common for
    # training stability.Adding it back restores the original pixel values for metric evaluation.
    mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(device)

    # Create the LPIPS metric functionusing ALexNet backbone (from pytorch-lpips), move to same device as the model, set to eval
    lpips_fn = lpips_lib.LPIPS(net='alex').to(device)
    lpips_fn.eval()

    # Create a converter from a CHW float tensor to a PIL image for saving the predicted middle frame
    to_img = TF.ToPILImage()

    print('Everything prepared. Ready to test...')
    sys.stdout.flush()

    with torch.no_grad():  # Save memory and computation by disabling gradient tracking since we are only doing inference
        # Iterate over the indices of clips that still need scoring, keeping track of how many have been completed
        for done_count, i in enumerate(todo): 
            # Get the clip name for this index and print a progress message immediately.
            clip = clips[i]
            print('Testing {}/{}-th group ({} of {} left)...'.format(
                i, len(clips), len(todo) - done_count, len(todo)))
            sys.stdout.flush()        

            # Read the sample dict for this index using the testset's _read_sample method,
            # which returns a dictionary of tensors to avoid any data augmentation or preprocessing
            # that __getitem__ might apply. Add a batch dimension to each tensor and move them to the device.
            # [GT SOURCE] s['IT'] is the ground-truth middle frame; s['I0'] / s['I1'] are the key frames
            s = {k: v.unsqueeze(0).to(device) for k, v in testset._read_sample(i).items()}
            # Synchronize around the forward pass: CUDA runs async, so without it
            # the timer would stop before the GPU finished.
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t_start = time.perf_counter()

            # Generate the Douga using the model's forward pass and is still mean-subtracted. Utilize the key frames and SGM flows and keep the
            # interpolation time, and ROI texture map. The output is a tuple where the first element is the interpolated frame tensor.
            out = model(s['I0'], s['I1'], s['F12i'], s['F21i'], FIXED_T, roi_texture_map=s['roi'])[0]
            if device.type == 'cuda': 
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start  # inference time in seconds

            # ── EVALUATED TENSORS ──
            # Add the mean back to the generated douga (pred_t) and GT(gt_t), then clamp them to [0, 1]
            # since the input to LPIPS and CD are expected to be in that range.
            pred_t = (out     + mean).clamp(0.0, 1.0)
            gt_t   = (s['IT'] + mean).clamp(0.0, 1.0) 

            # Save the predicted middle frame as a PNG in the per-clip output folder, creating it if necessary
            os.makedirs(os.path.join(args.store_path, clip), exist_ok=True)
            to_img(pred_t[0].cpu()).save(os.path.join(args.store_path, clip, 'frame2.png'))

            # Create HWC numpy arrays for the predicted and ground-truth frames, which are used for PSNR, SSIM, and IE calculations
            estimated = pred_t[0].cpu().numpy().transpose(1, 2, 0)  
            gt        = gt_t[0].cpu().numpy().transpose(1, 2, 0)

            # ── whole-frame LPIPS ─────────────────────────────────────────
            # Compute the LPIPS between the douga and ground-truth frames,
            # rescaling them to [-1, 1] and averaging over the batch to get a single float value
            lp_val = lpips_fn(pred_t * 2 - 1, gt_t * 2 - 1).mean().item()

            # ── whole-frame Chamfer ───────────────────────────────────────
            # Compute the CD by computing the binary edge maps for both the douga and ground-truth and
            # then calculating using the CD helper function and return the mean as a float value
            pred_edges = (batch_dog(pred_t) > 0.5).float().squeeze(1)  # binary edge map of the prediction (DoG response thresholded at 0.5), channel dim removed
            gt_edges   = (batch_dog(gt_t)   > 0.5).float().squeeze(1)  # binary edge map of the ground truth, same procedure
            ch_val = batch_chamfer_distance(gt_edges, pred_edges).mean().item()  # symmetric Chamfer distance between the edge maps as a float

            # ── ROI ───────────────────────────────────────────────────────
            # Get the path to the annotation JSON file for this clip, open it, and parse it into a dictionary
            labelFilePath = os.path.join(args.annotation_root, clip, '%s.json' % clip)
            with open(labelFilePath, 'r') as f:
                jsonObj = json.load(f)
            level = jsonObj["level"]  

            # Rescale the image size and motion ROI coordinates from the annotation file to the
            # working resolution (TRAIN_SIZE) used for the model. The original annotated image size is stored in the JSON as [width, height].
            tempSize = jsonObj["image_size"]  # original annotated image size as [width, height]
            scaleH   = float(tempSize[1]) / TRAIN_SIZE[1]  # vertical scale between annotation resolution and working resolution
            scaleW   = float(tempSize[0]) / TRAIN_SIZE[0]  # horizontal scale between annotation resolution and working resolution
            RoI_x = int(jsonObj["motion_RoI"]['x']      // scaleW)  # RoI left edge, rescaled to working resolution
            RoI_y = int(jsonObj["motion_RoI"]['y']      // scaleH)  # RoI top edge, rescaled
            RoI_W = int(jsonObj["motion_RoI"]['width']  // scaleW)  # RoI width, rescaled
            RoI_H = int(jsonObj["motion_RoI"]['height'] // scaleH)  # RoI height, rescaled

            print('RoI: %f, %f, %f, %f' % (RoI_x, RoI_y, RoI_W, RoI_H))  # log the rescaled RoI box for debugging

            # Crop the RoI from the predicted and ground-truth frames using the rescaled coordinates.
            # The slicing is done in (row, column) order, which corresponds to (y, x) in image coordinates.
            estimated_roi = estimated[RoI_y:RoI_y+RoI_H, RoI_x:RoI_x+RoI_W, :]
            gt_roi        = gt[RoI_y:RoI_y+RoI_H,        RoI_x:RoI_x+RoI_W, :]

            # ── ROI tensors: motion-RoI crops of the generated douga and GT ──
            # Convert the cropped ROI images to model-style tensors using the helper function,
            # and move them to the same device as the model for LPIPS and Chamfer calculations.
            pred_roi_t = to_metric_tensor(estimated_roi, device)
            gt_roi_t   = to_metric_tensor(gt_roi,        device)

            # ── ROI LPIPS ─────────────────────────────────────────────────
            # Same computation as the whole-frame LPIPS, but on the cropped RoI tensors, rescaled to [-1, 1] and averaged over the batch
            roi_lp_val = lpips_fn(pred_roi_t * 2 - 1, gt_roi_t * 2 - 1).mean().item()  # LPIPS on the RoI crops, rescaled to [-1, 1]

            # ── ROI Chamfer ───────────────────────────────────────────────
            # Same computation as the whole-frame Chamfer, but on the cropped RoI tensors.
            # Compute the binary edge maps and then the Chamfer distance, returning the mean as a float value.
            pred_roi_edges = (batch_dog(pred_roi_t) > 0.5).float().squeeze(1)  # binary edge map of the predicted RoI crop
            gt_roi_edges   = (batch_dog(gt_roi_t)   > 0.5).float().squeeze(1)  # binary edge map of the GT RoI crop
            roi_ch_val = batch_chamfer_distance(gt_roi_edges, pred_roi_edges).mean().item()  # Chamfer distance on the RoI edge maps

            # ── Original pixel metrics ────────────────────────────────────
            # Compute the original metrics (PSNR, SSIM, IE) on the whole frame and the RoI crop. The PSNR and SSIM use skimage's functions,
            # while IE is computed as the mean Euclidean distance in RGB space scaled to [0, 255].
            this_psnr = compare_psnr(estimated, gt)  # whole-frame PSNR (data_range defaults from dtype; float inputs assume 1.0)
            this_ssim = compare_ssim(estimated, gt, channel_axis=-1, win_size=7, data_range=2.0)  # matches AnimeInterp's old compare_ssim defaults  # whole-frame SSIM over colour channels, 7x7 window
            this_ie   = np.mean(np.sqrt(np.sum((estimated*255 - gt*255)**2, axis=2)))  # interpolation error: per-pixel Euclidean RGB distance on a 0-255 scale, averaged over the frame

            # ── ROI pixel metrics ─────────────────────────────────────────
            # Same computation as the whole-frame metrics, but on the cropped RoI images. PSNR and SSIM use skimage's functions
            this_roi_psnr = compare_psnr(estimated_roi, gt_roi)  # PSNR on the RoI crop
            this_roi_ssim = compare_ssim(estimated_roi, gt_roi, channel_axis=-1, win_size=7, data_range=2.0)  # matches AnimeInterp's old compare_ssim defaults  # SSIM on the RoI crop

            # Write a row to the CSV with all the metrics for this clip and other metadata
            row = {
                'clip': clip, 'level': level, 'ckpt_sha': sha,  # identity fields
                'psnr': this_psnr, 'ssim': this_ssim, 'ie': this_ie,  # whole-frame pixel metrics
                'lpips': lp_val, 'chamfer': ch_val,  # whole-frame perceptual and edge metrics
                'psnr_roi': this_roi_psnr, 'ssim_roi': this_roi_ssim,  # RoI pixel metrics
                'lpips_roi': roi_lp_val, 'chamfer_roi': roi_ch_val,  # RoI perceptual and edge metrics
                'time': elapsed,  # forward-pass seconds
            }

            # Flushed per clip: that is what makes a Ctrl-C cost one clip rather than the whole run.
            writer.writerow(row)  # append the row to results.csv
            handle.flush()  # push it to disk right away so an interrupt can't lose it
            done[clip] = row  # also record it in the in-memory dict used for the final report

# Validation driver: builds the dataset (the test set from the specified root),
# resumes from the CSV, scores what's left, and prints a summary report
def validate(args): 
    # Construct the test dataset using the same loader as training/eval_checkpoints: 960x540, no crop, SGM flow + ROI map.
    # The dataset is in eval mode (no augmentation), and it tolerates clips with missing flows.
    testset = AniTripletWithSGMFlow(  # construct the test dataset
        args.testset_root, args.flow_root, resize=TRAIN_SIZE, crop_size=None,
        train=False, flow_names=args.flow_names, allow_partial_flow=True,
    )

    # Determine how many clips to evaluate: either all of them or the number specified by --limit, whichever is smaller.
    # The clips list is built by extracting the clip name from the sample paths in the dataset.
    n = len(testset) if args.limit is None else min(args.limit, len(testset))
    clips = [os.path.basename(os.path.dirname(testset.samples[i][0][0])) for i in range(n)]

    # Determine the full path to the results CSV file in the specified store path.
    # If --restart is given and the CSV already exists, delete it to force rescoring of all clips.
    csv_path = os.path.join(args.store_path, CSV_NAME)
    if args.restart and os.path.exists(csv_path):
        os.remove(csv_path)

    # Print a summary listing the SHA-256 fingerprint, the scored clips, and to be scored clips; abort on checkpoint mismatch
    sha  = ckpt_sha(args.ckpt)
    done = read_done(csv_path, sha)
    todo = [i for i in range(n) if clips[i] not in done]  # indices still needing scoring
    print('{} test triplets, evaluating {}: {} already scored, {} to go (ckpt {})' 
          .format(len(testset), n, n - len(todo), len(todo), sha))
    sys.stdout.flush() 

    # If there are clips left to score and the user did not request summary-only, open the CSV in append mode and score the remaining clips.
    if todo and not args.summary_only:
        is_new = not os.path.exists(csv_path)  # True when the CSV must be created (needs a header)
        with open(csv_path, 'a', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)  # dict-based CSV writer with the fixed column order
            if is_new:
                writer.writeheader()  # write the column names
            score_clips(args, testset, clips, todo, sha, writer, handle, done)  # run the model and metrics and write to row
    # If there are still clips to be scored but --summary_only was passed,
    # print a message indicating that the report will only cover the already scored clips.
    elif todo:  # work remains but --summary_only was passed
        print('--summary_only: reporting on the {} clips already scored.'.format(len(done)))

    return [done[c] for c in clips if c in done]  # rows in dataset order, only for clips that have scores

# Helper function to extract a numeric column from the list of row dicts, converting string values to floats and returning a numpy array.
def column(rows, key):
    return np.array([float(r[key]) for r in rows])

# Function to print a summary of the metrics and write sorted per-metric text files for further analysis.
def report(rows, store_path):
    print() 
    print('Scored {} clips'.format(len(rows)))  
    print() 

    # ── Whole-frame mean + std ────────────────────────────────────────────────
    print('Whole PSNR     {}'.format(fmt_mean_std(column(rows, 'psnr'))))
    print('Whole SSIM     {}'.format(fmt_mean_std(column(rows, 'ssim'))))
    print('Whole IE       {}'.format(fmt_mean_std(column(rows, 'ie'))))
    print('Whole LPIPS    {}'.format(fmt_mean_std(column(rows, 'lpips'),   fmt='E')))
    print('Whole Chamfer  {}'.format(fmt_mean_std(column(rows, 'chamfer'), fmt='E')))
    print('Time (s)       {}'.format(fmt_mean_std(column(rows, 'time'))))
    print('Total time (s) {}'.format(column(rows, 'time').sum()))

    print() 

    # ── ROI mean + std ────────────────────────────────────────────────────────
    print('ROI PSNR     {}'.format(fmt_mean_std(column(rows, 'psnr_roi'))))  
    print('ROI SSIM     {}'.format(fmt_mean_std(column(rows, 'ssim_roi'))))  
    print('ROI LPIPS    {}'.format(fmt_mean_std(column(rows, 'lpips_roi'),   fmt='E')))  
    print('ROI Chamfer  {}'.format(fmt_mean_std(column(rows, 'chamfer_roi'), fmt='E')))  

    print()

    # ── Per-difficulty mean + std ─────────────────────────────────────────────
    # Loop over the defined difficulty levels (easy, mid, hard) and compute the mean and std for each metric within that level.
    for value, lvl in LEVELS.items(): 
        # Compute the subset of rows that belong to the current difficulty level by filtering on the 'level' field.
        # The 'level' field in the CSV is a string, so it is cast to an integer for comparison.
        # If there are no clips at this level (e.g., due to --limit), print a message and skip to the next level.
        d = [r for r in rows if int(r['level']) == value] 
        if not d:  
            print('{}: no samples'.format(lvl))
            continue 
        # Per-level stats
        print('{} PSNR     {}'.format(lvl, fmt_mean_std(column(d, 'psnr'))))  
        print('{} SSIM     {}'.format(lvl, fmt_mean_std(column(d, 'ssim'))))  
        print('{} LPIPS    {}'.format(lvl, fmt_mean_std(column(d, 'lpips'),   fmt='E')))  
        print('{} Chamfer  {}'.format(lvl, fmt_mean_std(column(d, 'chamfer'), fmt='E')))  
        print('{} Time (s) {}'.format(lvl, fmt_mean_std(column(d, 'time'))))  
        print() 

    # ── Write sorted txt files ────────────────────────────────────────────────
    # Write one text file per metric, sorted ascending by that metric, with each line containing the clip name and the metric value.
    for name, fmt in [('psnr', '{}'), ('ssim', '{}'), ('ie', '{}'),
                      ('lpips', '{:.4E}'), ('chamfer', '{:.4E}'), ('time', '{:.4f}')]:
        with open(os.path.join(store_path, name + '.txt'), 'w') as f:  
            for r in sorted(rows, key=lambda r: float(r[name])): 
                f.write(('{}\t' + fmt + '\n').format(r['clip'], float(r[name])))  


if __name__ == "__main__":  # only run when executed as a script, not when imported
    parser = argparse.ArgumentParser()  # create the CLI parser
    parser.add_argument('--ckpt', default='checkpoints/ATD12K/best.pth',  # checkpoint to evaluate
                        help="Part 3's best epoch by validation LPIPS; roidai_final.pth is the last epoch")
    parser.add_argument('--testset_root', default='datasets/ATD-12K/test_2k_540p')  # folder of test triplet frames
    parser.add_argument('--flow_root', default='datasets/ATD-12K/test_2k_sgmfpn_pre_calc')  # folder of pre-computed SGM flows
    parser.add_argument('--annotation_root', default='datasets/ATD-12K/test_2k_annotations')  # folder of per-clip annotation JSONs
    parser.add_argument('--flow_names', nargs=2, default=['sgm_flow13.npy', 'sgm_flow31.npy'])  # filenames of the forward and backward flow files
    parser.add_argument('--store_path', default='outputs/metric_evaluation')  # output folder for the CSV, frames and sorted txt files
    parser.add_argument('--limit', type=int, default=None, help='evaluate only the first N triplets')  # optional cap on clips evaluated
    parser.add_argument('--threads', type=int, default=4, help='CPU threads for the Gabor ROI bank')  # torch CPU thread count
    parser.add_argument('--restart', action='store_true', help='discard results.csv and score every clip again')  # flag: wipe stored results first
    parser.add_argument('--summary_only', action='store_true', help='report on results.csv without running the model')  # flag: skip inference, just report
    args = parser.parse_args()  # parse sys.argv into the args namespace

    torch.set_num_threads(args.threads)  # cap the CPU threads PyTorch uses
    os.makedirs(args.store_path, exist_ok=True) 

    # Run the validation/evaluation, collecting all scored rows.
    # If no clips were scored and nothing was already stored, exit with a message instead of reporting on an empty set.
    rows = validate(args) 
    if not rows: 
        raise SystemExit('no clips scored, nothing to report')  
    report(rows, args.store_path)