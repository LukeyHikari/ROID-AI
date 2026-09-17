"""
eval_checkpoints.py -- score Part 3 checkpoints on a held-out split, split by motion.

Part 3's training loss alone did not reveal the first run's collapse, and a mean
PSNR hides the failure mode that matters here: big displacements. This prints
overall PSNR plus PSNR on the low- and high-motion halves of the split, for each
checkpoint given, so a regression shows up against the Part 2 baseline.

    python train/eval_checkpoints.py \
        --valset_root datasets/ATD-12K/test_2k_540p \
        --val_flow_root datasets/ATD-12K/test_2k_sgmfpn_pre_calc \
        --ckpt checkpoints/QVI960/roidai_part2.pth checkpoints/ATD12K/41.pth

Full frames, no crop, so it measures what inference does.
"""

import argparse
import os
import sys

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.atd_12k import AniTripletWithSGMFlow, FIXED_T, MEAN, TRAIN_SIZE   # noqa: E402
from train.checkpoint import extract_state                                   # noqa: E402
from models.ROIDAI import ROIDAI                                             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--valset_root', required=True)
    ap.add_argument('--val_flow_root', required=True)
    ap.add_argument('--ckpt', nargs='+', required=True)
    ap.add_argument('--flow_names', nargs=2, default=['sgm_flow13.npy', 'sgm_flow31.npy'])
    ap.add_argument('--num_clips', type=int, default=40)
    ap.add_argument('--threads', type=int, default=4, help='CPU threads for the Gabor ROI bank')
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    ds = AniTripletWithSGMFlow(args.valset_root, args.val_flow_root,
                               resize=TRAIN_SIZE, crop_size=None, train=False,
                               flow_names=args.flow_names, allow_partial_flow=True)
    step = max(1, len(ds) // args.num_clips)
    idx = list(range(0, len(ds), step))[:args.num_clips]

    # Motion per clip from its own guidance flow -- no model needed, so the
    # split is identical for every checkpoint compared. The SGM flow is sparse
    # (roughly a third of pixels carry a vector), so these numbers read lower
    # than true displacement; they rank clips, they do not measure motion.
    samples, motion = [], []
    for i in idx:
        s = ds[i]
        samples.append(s)
        motion.append(float(s['F12i'].abs().mean()))
    order = np.argsort(motion)
    low, high = order[:len(order) // 2], order[len(order) // 2:]
    print(f"{len(samples)} clips ranked by mean |guidance flow| (sparse, so it ranks "
          f"rather than measures): {np.min(motion):.2f} to {np.max(motion):.2f}, "
          f"split at {np.median(motion):.2f}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ROIDAI(None).to(device).eval()
    mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(device)

    print(f"\n{'checkpoint':28s} {'all':>9s} {'low motion':>12s} {'high motion':>12s}")
    for path in args.ckpt:
        model.load_state_dict(extract_state(torch.load(path, map_location=device,
                                                       weights_only=False)), strict=True)
        vals = []
        for s in samples:
            t = {k: s[k].unsqueeze(0).to(device) for k in ('I0', 'IT', 'I1', 'F12i', 'F21i', 'roi')}
            with torch.no_grad():
                out = model(t['I0'], t['I1'], t['F12i'], t['F21i'], FIXED_T,
                            roi_texture_map=t['roi'])[0]
            a = (out + mean).clamp(0, 1).cpu().numpy()
            b = (t['IT'] + mean).clamp(0, 1).cpu().numpy()
            vals.append(10 * np.log10(1.0 / max(np.mean((a - b) ** 2), 1e-12)))
        v = np.array(vals)
        print(f"{os.path.basename(path):28s} {v.mean():6.2f} dB {v[low].mean():9.2f} dB "
              f"{v[high].mean():9.2f} dB", flush=True)


if __name__ == '__main__':
    main()
