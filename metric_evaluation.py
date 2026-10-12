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

from train.atd_12k import AniTripletWithSGMFlow, FIXED_T, MEAN, TRAIN_SIZE
from train.checkpoint import extract_state
from models.ROIDAI import ROIDAI

CSV_NAME = 'results.csv'
CSV_FIELDS = ['clip', 'level', 'ckpt_sha',
              'psnr', 'ssim', 'ie', 'lpips', 'chamfer',
              'psnr_roi', 'ssim_roi', 'lpips_roi', 'chamfer_roi', 'time']
LEVELS = {0: 'easy', 1: 'mid', 2: 'hard'}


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


def ckpt_sha(path):
    """First 12 hex digits of the checkpoint's SHA-256 -- the run's identity."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:12]


def read_done(csv_path, sha):
    """Load already-scored clips as {clip: row}.

    A kill mid-write leaves a half-written final line; DictReader hands that
    back with missing values, and it is dropped so the clip is simply redone.
    """
    if not os.path.exists(csv_path):
        return {}
    done = {}
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            if any(row.get(k) in (None, '') for k in CSV_FIELDS):
                continue
            if row['ckpt_sha'] != sha:
                raise SystemExit(
                    "{} was written by checkpoint {}, but this run uses {}.\n"
                    "Mixing two models' scores into one table would go unnoticed, so "
                    "point --store_path somewhere else or pass --restart."
                    .format(csv_path, row['ckpt_sha'], sha))
            done[row['clip']] = row
    return done


def score_clips(args, testset, clips, todo, sha, writer, handle, done):
    """Run the model over `todo` indices, appending one CSV row per clip."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = ROIDAI(None).to(device).eval()
    state = extract_state(torch.load(args.ckpt, map_location=device, weights_only=False))
    if 'ai_feat.conv1.weight' not in state:
        raise SystemExit(
            "{} predates the option 3 synthesis rewrite (no ai_feat weights), so it "
            "does not load into the current model. Evaluate it from commit af0e5a2."
            .format(args.ckpt))
    model.load_state_dict(state, strict=True)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(device)

    lpips_fn = lpips_lib.LPIPS(net='alex').to(device)
    lpips_fn.eval()

    to_img = TF.ToPILImage()

    print('Everything prepared. Ready to test...')
    sys.stdout.flush()

    with torch.no_grad():
        for done_count, i in enumerate(todo):
            clip = clips[i]
            print('Testing {}/{}-th group ({} of {} left)...'.format(
                i, len(clips), len(todo) - done_count, len(todo)))
            sys.stdout.flush()

            # _read_sample, not __getitem__: the latter silently skips to the
            # next clip on a read error, which would misalign clip name and scores.
            # [GT SOURCE] s['IT'] is the ground-truth middle frame; s['I0'] / s['I1'] are the key frames
            s = {k: v.unsqueeze(0).to(device) for k, v in testset._read_sample(i).items()}

            # Synchronize around the forward pass: CUDA runs async, so without it
            # the timer would stop before the GPU finished.
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            # [GENERATED DOUGA] the model's in-between frame, still mean-subtracted
            out = model(s['I0'], s['I1'], s['F12i'], s['F21i'], FIXED_T, roi_texture_map=s['roi'])[0]
            if device.type == 'cuda':
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start

            # ── EVALUATED TENSORS: generated douga and GT, both (1, 3, H, W) in [0, 1] ──
            pred_t = (out     + mean).clamp(0.0, 1.0)  # generated douga tensor (LPIPS / Chamfer input)
            gt_t   = (s['IT'] + mean).clamp(0.0, 1.0)  # GT tensor (LPIPS / Chamfer input)

            os.makedirs(os.path.join(args.store_path, clip), exist_ok=True)
            to_img(pred_t[0].cpu()).save(os.path.join(args.store_path, clip, 'frame2.png'))

            # Same two images as (H, W, 3) numpy arrays for PSNR / SSIM / IE
            estimated = pred_t[0].cpu().numpy().transpose(1, 2, 0)  # generated douga
            gt        = gt_t[0].cpu().numpy().transpose(1, 2, 0)    # GT

            # ── whole-frame LPIPS ─────────────────────────────────────────
            lp_val = lpips_fn(pred_t * 2 - 1, gt_t * 2 - 1).mean().item()

            # ── whole-frame Chamfer ───────────────────────────────────────
            pred_edges = (batch_dog(pred_t) > 0.5).float().squeeze(1)
            gt_edges   = (batch_dog(gt_t)   > 0.5).float().squeeze(1)
            ch_val = batch_chamfer_distance(gt_edges, pred_edges).mean().item()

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

            # ── ROI tensors: motion-RoI crops of the generated douga and GT ──
            pred_roi_t = to_metric_tensor(estimated_roi, device)  # generated douga, RoI crop
            gt_roi_t   = to_metric_tensor(gt_roi,        device)  # GT, RoI crop

            # ── ROI LPIPS ─────────────────────────────────────────────────
            roi_lp_val = lpips_fn(pred_roi_t * 2 - 1, gt_roi_t * 2 - 1).mean().item()

            # ── ROI Chamfer ───────────────────────────────────────────────
            pred_roi_edges = (batch_dog(pred_roi_t) > 0.5).float().squeeze(1)
            gt_roi_edges   = (batch_dog(gt_roi_t)   > 0.5).float().squeeze(1)
            roi_ch_val = batch_chamfer_distance(gt_roi_edges, pred_roi_edges).mean().item()

            # ── original pixel metrics ────────────────────────────────────
            this_psnr = compare_psnr(estimated, gt)
            this_ssim = compare_ssim(estimated, gt, channel_axis=-1, win_size=7, data_range=2.0)  # matches AnimeInterp's old compare_ssim defaults
            this_ie   = np.mean(np.sqrt(np.sum((estimated*255 - gt*255)**2, axis=2)))

            # ── ROI pixel metrics ─────────────────────────────────────────
            this_roi_psnr = compare_psnr(estimated_roi, gt_roi)
            this_roi_ssim = compare_ssim(estimated_roi, gt_roi, channel_axis=-1, win_size=7, data_range=2.0)  # matches AnimeInterp's old compare_ssim defaults

            row = {
                'clip': clip, 'level': level, 'ckpt_sha': sha,
                'psnr': this_psnr, 'ssim': this_ssim, 'ie': this_ie,
                'lpips': lp_val, 'chamfer': ch_val,
                'psnr_roi': this_roi_psnr, 'ssim_roi': this_roi_ssim,
                'lpips_roi': roi_lp_val, 'chamfer_roi': roi_ch_val,
                'time': elapsed,
            }
            # Flushed per clip: that is what makes a Ctrl-C cost one clip
            # rather than the whole run.
            writer.writerow(row)
            handle.flush()
            done[clip] = row


def validate(args):
    # Same loader as training/eval_checkpoints: 960x540, no crop, SGM flow + ROI map.
    testset = AniTripletWithSGMFlow(
        args.testset_root, args.flow_root, resize=TRAIN_SIZE, crop_size=None,
        train=False, flow_names=args.flow_names, allow_partial_flow=True,
    )
    n = len(testset) if args.limit is None else min(args.limit, len(testset))
    clips = [os.path.basename(os.path.dirname(testset.samples[i][0][0])) for i in range(n)]

    csv_path = os.path.join(args.store_path, CSV_NAME)
    if args.restart and os.path.exists(csv_path):
        os.remove(csv_path)

    sha  = ckpt_sha(args.ckpt)
    done = read_done(csv_path, sha)
    todo = [i for i in range(n) if clips[i] not in done]
    print('{} test triplets, evaluating {}: {} already scored, {} to go (ckpt {})'
          .format(len(testset), n, n - len(todo), len(todo), sha))
    sys.stdout.flush()

    if todo and not args.summary_only:
        is_new = not os.path.exists(csv_path)
        with open(csv_path, 'a', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            if is_new:
                writer.writeheader()
            score_clips(args, testset, clips, todo, sha, writer, handle, done)
    elif todo:
        print('--summary_only: reporting on the {} clips already scored.'.format(len(done)))

    return [done[c] for c in clips if c in done]


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def report(rows, store_path):
    print()
    print('Scored {} clips'.format(len(rows)))
    print()

    # ── whole-frame mean + std ────────────────────────────────────────────────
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

    # ── per-difficulty mean + std ─────────────────────────────────────────────
    for value, lvl in LEVELS.items():
        d = [r for r in rows if int(r['level']) == value]
        if not d:
            print('{}: no samples'.format(lvl))
            continue
        print('{} PSNR     {}'.format(lvl, fmt_mean_std(column(d, 'psnr'))))
        print('{} SSIM     {}'.format(lvl, fmt_mean_std(column(d, 'ssim'))))
        print('{} LPIPS    {}'.format(lvl, fmt_mean_std(column(d, 'lpips'),   fmt='E')))
        print('{} Chamfer  {}'.format(lvl, fmt_mean_std(column(d, 'chamfer'), fmt='E')))
        print('{} Time (s) {}'.format(lvl, fmt_mean_std(column(d, 'time'))))
        print()

    # ── write sorted txt files ────────────────────────────────────────────────
    for name, fmt in [('psnr', '{}'), ('ssim', '{}'), ('ie', '{}'),
                      ('lpips', '{:.4E}'), ('chamfer', '{:.4E}'), ('time', '{:.4f}')]:
        with open(os.path.join(store_path, name + '.txt'), 'w') as f:
            for r in sorted(rows, key=lambda r: float(r[name])):
                f.write(('{}\t' + fmt + '\n').format(r['clip'], float(r[name])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default='checkpoints/ATD12K/best.pth',
                        help="Part 3's best epoch by validation LPIPS; roidai_final.pth is the last epoch")
    parser.add_argument('--testset_root', default='datasets/ATD-12K/test_2k_540p')
    parser.add_argument('--flow_root', default='datasets/ATD-12K/test_2k_sgmfpn_pre_calc')
    parser.add_argument('--annotation_root', default='datasets/ATD-12K/test_2k_annotations')
    parser.add_argument('--flow_names', nargs=2, default=['sgm_flow13.npy', 'sgm_flow31.npy'])
    parser.add_argument('--store_path', default='outputs/metric_evaluation')
    parser.add_argument('--limit', type=int, default=None, help='evaluate only the first N triplets')
    parser.add_argument('--threads', type=int, default=4, help='CPU threads for the Gabor ROI bank')
    parser.add_argument('--restart', action='store_true', help='discard results.csv and score every clip again')
    parser.add_argument('--summary_only', action='store_true', help='report on results.csv without running the model')
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.store_path, exist_ok=True)

    rows = validate(args)
    if not rows:
        raise SystemExit('no clips scored, nothing to report')
    report(rows, args.store_path)
