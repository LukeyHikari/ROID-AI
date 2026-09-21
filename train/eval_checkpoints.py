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
    mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(device)
    try:
        import lpips as lpips_lib
        # AlexNet, not VGG: --lpips_weight trains against VGG by default, and a
        # model scored by the network it trained on flatters itself.
        lp = lpips_lib.LPIPS(net='alex', verbose=False).to(device).eval()
    except ImportError:
        lp = None
        print("lpips not installed: reporting PSNR only (pip install lpips)")

    print(f"\n{'checkpoint':30s} {'PSNR all':>9s} {'low':>7s} {'high':>7s}"
          + (f" {'LPIPS all':>10s} {'low':>7s} {'high':>7s}" if lp else ''))
    for path in args.ckpt:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        # A --full_res_synth checkpoint has no upsample tail, so it needs the
        # matching architecture; its training args record which it was.
        full_res = bool((ckpt.get('args') or {}).get('full_res_synth')) if isinstance(ckpt, dict) else False
        kw = dict(synth_levels=(0, 1, 2), use_upsample_tail=False) if full_res else {}
        model = ROIDAI(None, **kw).to(device).eval()
        model.load_state_dict(extract_state(ckpt), strict=True)

        psnrs, lpipses = [], []
        for s in samples:
            t = {k: s[k].unsqueeze(0).to(device) for k in ('I0', 'IT', 'I1', 'F12i', 'F21i', 'roi')}
            with torch.no_grad():
                out = model(t['I0'], t['I1'], t['F12i'], t['F21i'], FIXED_T,
                            roi_texture_map=t['roi'])[0]
                a, b = (out + mean).clamp(0, 1), (t['IT'] + mean).clamp(0, 1)
                psnrs.append(float(10 * torch.log10(1.0 / ((a - b) ** 2).mean().clamp_min(1e-12))))
                if lp is not None:
                    lpipses.append(float(lp(a * 2 - 1, b * 2 - 1).mean()) * 100)   # x1e2, table scale
        p = np.array(psnrs)
        name = os.path.join(os.path.basename(os.path.dirname(path)), os.path.basename(path))
        line = f"{name:30s} {p.mean():7.2f}dB {p[low].mean():7.2f} {p[high].mean():7.2f}"
        if lp is not None:
            q = np.array(lpipses)
            line += f" {q.mean():10.2f} {q[low].mean():7.2f} {q[high].mean():7.2f}"
        print(line + ("  (full-res assembly)" if full_res else ''), flush=True)
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
