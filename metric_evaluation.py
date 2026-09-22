"""
metric_evaluation.py -- ATD-12K test metrics for ROIDAI.

Adapted from AnimeInterp's evaluation, extended with LPIPS and Chamfer Distance.
Reports PSNR / SSIM / IE / LPIPS / CD on the whole frame, on the annotated
motion RoI, and per difficulty level.

    python metric_evaluation.py --ckpt checkpoints/ATD12K/roidai_final.pth
"""

import argparse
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

from train.atd_12k import AniTripletWithSGMFlow, FIXED_T, MEAN, TRAIN_SIZE
from train.checkpoint import extract_state
from models.ROIDAI import ROIDAI


def batch_dog(img, t=2.0, sigma=1.0, k=1.6, epsilon=0.01, kernel_factor=4, clip=False):
    """Difference of Gaussians edge extractor.
    Input : (B, 3, H, W)  float32  [0, 1]
    Output: (B, 1, H, W)  float32        – edge response
    """
    bs, ch, h, w = img.shape
    if ch in [3, 4]:
        img = kornia.color.rgb_to_grayscale(img[:, :3])
    else:
        assert ch == 1
    kern0 = max(2 * int(sigma * kernel_factor) + 1, 3)
    kern1 = max(2 * int(sigma * k * kernel_factor) + 1, 3)
    g0 = kornia.filters.gaussian_blur2d(img, (kern0, kern0), (sigma, sigma),     border_type='replicate')
    g1 = kornia.filters.gaussian_blur2d(img, (kern1, kern1), (sigma*k, sigma*k), border_type='replicate')
    ans = 0.5 + t * (g1 - g0) - epsilon
    return ans.clip(0, 1) if clip else ans


def batch_edt(img):
    """Euclidean Distance Transform (CPU/scipy).
    Input : (B, H, W)  float32  binary
    Output: (B, H, W)  float32  distance map
    """
    if len(img.shape) == 4:
        img = img.squeeze(1)
    bs, h, w = img.shape
    diam2  = h**2 + w**2
    odtype = img.dtype
    sums   = img.sum(dim=(1, 2))
    ans = torch.tensor(np.stack([
        scipy.ndimage.distance_transform_edt(i.cpu().numpy())
        if s != 0
        else np.ones((h, w)) * np.sqrt(diam2)
        for i, s in zip(1 - img.cpu(), sums)
    ]), dtype=odtype)
    return ans


def batch_chamfer_distance(gt, pred):
    """Symmetric Chamfer Distance.
    Input : (B, H, W)  float32  binary edge maps
    Output: (B,)       float32  per-image scores
    """
    h, w = gt.shape[-2], gt.shape[-1]
    dgt   = batch_edt(gt)
    dpred = batch_edt(pred)
    t = (gt   * dpred.to(gt.device)).float().mean((-2, -1)) / np.sqrt(h**2 + w**2)
    p = (pred * dgt.to(pred.device)).float().mean((-2, -1)) / np.sqrt(h**2 + w**2)
    return (t + p) / 2

def to_metric_tensor(img_np, device):
    """Convert (H, W, 3) numpy [0,1] → (1, 3, H, W) float tensor."""
    return torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float().to(device)


def fmt_mean_std(arr, fmt='f'):
    """Return 'mean: X  std: Y' string. Use fmt='E' for scientific notation."""
    if fmt == 'E':
        return 'mean: {:.4E}  std: {:.4E}'.format(np.mean(arr), np.std(arr))
    return 'mean: {}  std: {}'.format(np.mean(arr), np.std(arr))

def validate(args):
    # Same loader as training/eval_checkpoints: 960x540, no crop, SGM flow + ROI map.
    testset = AniTripletWithSGMFlow(
        args.testset_root, args.flow_root, resize=TRAIN_SIZE, crop_size=None,
        train=False, flow_names=args.flow_names, allow_partial_flow=True,
    )
    n = len(testset) if args.limit is None else min(args.limit, len(testset))
    print('{} test triplets, evaluating {}'.format(len(testset), n))
    sys.stdout.flush()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = ROIDAI(None).to(device).eval()
    model.load_state_dict(extract_state(torch.load(args.ckpt, map_location=device, weights_only=False)), strict=True)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(device)

    lpips_fn = lpips_lib.LPIPS(net='alex').to(device)
    lpips_fn.eval()

    to_img = TF.ToPILImage()

    # whole-frame
    psnrs          = np.zeros(n)
    ssims          = np.zeros(n)
    ies            = np.zeros(n)
    lpips_scores   = np.zeros(n)
    chamfer_scores = np.zeros(n)
    times          = np.zeros(n)   # seconds of model inference per triplet

    # ROI
    psnr_roi_scores    = np.zeros(n)
    ssim_roi_scores    = np.zeros(n)
    lpips_roi_scores   = np.zeros(n)
    chamfer_roi_scores = np.zeros(n)

    # per-difficulty (lists so we can compute std too)
    diff_scores = {
        'easy': {'psnr': [], 'ssim': [], 'lpips': [], 'chamfer': [], 'time': []},
        'mid':  {'psnr': [], 'ssim': [], 'lpips': [], 'chamfer': [], 'time': []},
        'hard': {'psnr': [], 'ssim': [], 'lpips': [], 'chamfer': [], 'time': []},
    }
    diff = {0: 'easy', 1: 'mid', 2: 'hard'}

    folders = []

    print('Everything prepared. Ready to test...')
    sys.stdout.flush()

    with torch.no_grad():
        for i in range(n):
            print('Testing {}/{}-th group...'.format(i, n))
            sys.stdout.flush()

            # _read_sample, not __getitem__: the latter silently skips to the
            # next clip on a read error, which would misalign clip name and scores.
            s    = {k: v.unsqueeze(0).to(device) for k, v in testset._read_sample(i).items()}
            clip = os.path.basename(os.path.dirname(testset.samples[i][0][0]))
            folders.append(clip)

            # Synchronize around the forward pass: CUDA runs async, so without it
            # the timer would stop before the GPU finished.
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            out = model(s['I0'], s['I1'], s['F12i'], s['F21i'], FIXED_T, roi_texture_map=s['roi'])[0]
            if device.type == 'cuda':
                torch.cuda.synchronize()
            times[i] = time.perf_counter() - t_start

            pred_t = (out     + mean).clamp(0.0, 1.0)
            gt_t   = (s['IT'] + mean).clamp(0.0, 1.0)

            os.makedirs(os.path.join(args.store_path, clip), exist_ok=True)
            to_img(pred_t[0].cpu()).save(os.path.join(args.store_path, clip, 'frame2.png'))

            estimated = pred_t[0].cpu().numpy().transpose(1, 2, 0)
            gt        = gt_t[0].cpu().numpy().transpose(1, 2, 0)

            # ── whole-frame LPIPS ─────────────────────────────────────────
            lp_val = lpips_fn(pred_t * 2 - 1, gt_t * 2 - 1).mean().item()
            lpips_scores[i] = lp_val

            # ── whole-frame Chamfer ───────────────────────────────────────
            pred_edges = (batch_dog(pred_t) > 0.5).float().squeeze(1)
            gt_edges   = (batch_dog(gt_t)   > 0.5).float().squeeze(1)
            ch_val = batch_chamfer_distance(gt_edges, pred_edges).mean().item()
            chamfer_scores[i] = ch_val

            # ── ROI ───────────────────────────────────────────────────────
            labelFilePath = os.path.join(args.annotation_root, clip, '%s.json' % clip)
            with open(labelFilePath, 'r') as f:
                jsonObj = json.load(f)
            level = jsonObj["level"]

            tempSize = jsonObj["image_size"]
            scaleH   = float(tempSize[1]) / TRAIN_SIZE[1]
            scaleW   = float(tempSize[0]) / TRAIN_SIZE[0]

            RoI_x = int(jsonObj["motion_RoI"]['x']      // scaleW)
            RoI_y = int(jsonObj["motion_RoI"]['y']      // scaleH)
            RoI_W = int(jsonObj["motion_RoI"]['width']  // scaleW)
            RoI_H = int(jsonObj["motion_RoI"]['height'] // scaleH)

            print('RoI: %f, %f, %f, %f' % (RoI_x, RoI_y, RoI_W, RoI_H))

            estimated_roi = estimated[RoI_y:RoI_y+RoI_H, RoI_x:RoI_x+RoI_W, :]
            gt_roi        = gt[RoI_y:RoI_y+RoI_H,        RoI_x:RoI_x+RoI_W, :]

            # ── ROI tensors ───────────────────────────────────────────────
            pred_roi_t = to_metric_tensor(estimated_roi, device)
            gt_roi_t   = to_metric_tensor(gt_roi,        device)

            # ── ROI LPIPS ─────────────────────────────────────────────────
            lpips_roi_scores[i] = lpips_fn(pred_roi_t * 2 - 1, gt_roi_t * 2 - 1).mean().item()

            # ── ROI Chamfer ───────────────────────────────────────────────
            pred_roi_edges = (batch_dog(pred_roi_t) > 0.5).float().squeeze(1)
            gt_roi_edges   = (batch_dog(gt_roi_t)   > 0.5).float().squeeze(1)
            chamfer_roi_scores[i] = batch_chamfer_distance(gt_roi_edges, pred_roi_edges).mean().item()

            # ── original pixel metrics ────────────────────────────────────
            this_psnr = compare_psnr(estimated, gt)
            this_ssim = compare_ssim(estimated, gt, channel_axis=-1, win_size=7, data_range=2.0)  # matches AnimeInterp's old compare_ssim defaults
            this_ie   = np.mean(np.sqrt(np.sum((estimated*255 - gt*255)**2, axis=2)))

            psnrs[i] = this_psnr
            ssims[i] = this_ssim
            ies[i]   = this_ie

            # ── ROI pixel metrics ─────────────────────────────────────────
            psnr_roi_scores[i] = compare_psnr(estimated_roi, gt_roi)
            ssim_roi_scores[i] = compare_ssim(estimated_roi, gt_roi, channel_axis=-1, win_size=7, data_range=2.0)  # matches AnimeInterp's old compare_ssim defaults

            # ── per-difficulty accumulation ───────────────────────────────
            lvl = diff[level]
            diff_scores[lvl]['psnr'].append(this_psnr)
            diff_scores[lvl]['ssim'].append(this_ssim)
            diff_scores[lvl]['lpips'].append(lp_val)
            diff_scores[lvl]['chamfer'].append(ch_val)
            diff_scores[lvl]['time'].append(times[i])

    return (
        psnrs, ssims, ies,
        lpips_scores, chamfer_scores, times,
        psnr_roi_scores, ssim_roi_scores,
        lpips_roi_scores, chamfer_roi_scores,
        diff_scores,
        folders,
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default='checkpoints/ATD12K/roidai_final.pth')
    parser.add_argument('--testset_root', default='datasets/ATD-12K/test_2k_540p')
    parser.add_argument('--flow_root', default='datasets/ATD-12K/test_2k_sgmfpn_pre_calc')
    parser.add_argument('--annotation_root', default='datasets/ATD-12K/test_2k_annotations')
    parser.add_argument('--flow_names', nargs=2, default=['sgm_flow13.npy', 'sgm_flow31.npy'])
    parser.add_argument('--store_path', default='outputs/metric_evaluation')
    parser.add_argument('--limit', type=int, default=None, help='evaluate only the first N triplets')
    parser.add_argument('--threads', type=int, default=4, help='CPU threads for the Gabor ROI bank')
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.store_path, exist_ok=True)

    (
        psnrs, ssims, ies,
        lpips_scores, chamfer_scores, times,
        psnr_roi_scores, ssim_roi_scores,
        lpips_roi_scores, chamfer_roi_scores,
        diff_scores,
        folder,
    ) = validate(args)

    n = len(folder)

    # ── whole-frame mean + std ────────────────────────────────────────────────
    print('Whole PSNR     {}'.format(fmt_mean_std(psnrs)))
    print('Whole SSIM     {}'.format(fmt_mean_std(ssims)))
    print('Whole IE       {}'.format(fmt_mean_std(ies)))
    print('Whole LPIPS    {}'.format(fmt_mean_std(lpips_scores,   fmt='E')))
    print('Whole Chamfer  {}'.format(fmt_mean_std(chamfer_scores, fmt='E')))
    print('Time (s)       {}'.format(fmt_mean_std(times)))
    print('Total time (s) {}'.format(times.sum()))

    print()

    # ── ROI mean + std ────────────────────────────────────────────────────────
    print('ROI PSNR     {}'.format(fmt_mean_std(psnr_roi_scores)))
    print('ROI SSIM     {}'.format(fmt_mean_std(ssim_roi_scores)))
    print('ROI LPIPS    {}'.format(fmt_mean_std(lpips_roi_scores,   fmt='E')))
    print('ROI Chamfer  {}'.format(fmt_mean_std(chamfer_roi_scores, fmt='E')))

    print()

    # ── per-difficulty mean + std ─────────────────────────────────────────────
    for lvl in ['easy', 'mid', 'hard']:
        d = diff_scores[lvl]
        if len(d['psnr']) == 0:
            print('{}: no samples'.format(lvl))
            continue
        print('{} PSNR     {}'.format(lvl, fmt_mean_std(d['psnr'])))
        print('{} SSIM     {}'.format(lvl, fmt_mean_std(d['ssim'])))
        print('{} LPIPS    {}'.format(lvl, fmt_mean_std(d['lpips'],   fmt='E')))
        print('{} Chamfer  {}'.format(lvl, fmt_mean_std(d['chamfer'], fmt='E')))
        print('{} Time (s) {}'.format(lvl, fmt_mean_std(d['time'])))
        print()

    # ── write sorted txt files ────────────────────────────────────────────────
    for name, scores, fmt in [
        ('psnr', psnrs, '{}'), ('ssim', ssims, '{}'), ('ie', ies, '{}'),
        ('lpips', lpips_scores, '{:.4E}'), ('chamfer', chamfer_scores, '{:.4E}'),
        ('time', times, '{:.4f}'),
    ]:
        with open(os.path.join(args.store_path, name + '.txt'), 'w') as f:
            for index in sorted(range(n), key=lambda k: scores[k]):
                f.write(('{}\t' + fmt + '\n').format(folder[index], scores[index]))
