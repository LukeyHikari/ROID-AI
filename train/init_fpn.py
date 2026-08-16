"""
init_fpn.py — generate and persist the fixed FPN weights.

The FPN is a fixed feature extractor, not a trained one, so its weights must be
saved once and loaded everywhere thereafter. `FPN(out_channels=256)` draws fresh
random weights on every process launch and nothing in the repo seeds or saves
them, so without this step "fixed" is really "random per run": an RFR trained
against one process's FPN sees a different feature space in the next one, and
the trained weights are meaningless against it.

Run this ONCE, commit the checkpoint path into your configs, and have both
sgm.py and the trainer load it.

    python train/init_fpn.py --out checkpoints/fpn_fixed.pth --seed 1234
"""

import argparse
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, 'models')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sw_sgm.fpn_connector import FPN  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='checkpoints/fpn_fixed.pth')
    ap.add_argument('--out_channels', type=int, default=256)
    ap.add_argument('--seed', type=int, default=1234,
                    help='Recorded in the checkpoint so the draw is reproducible.')
    ap.add_argument('--force', action='store_true',
                    help='Overwrite an existing checkpoint. Refuses by default: '
                         'replacing these weights invalidates every model already '
                         'trained against them.')
    args = ap.parse_args()

    if os.path.exists(args.out) and not args.force:
        raise SystemExit(
            f"{args.out} already exists. Overwriting it changes the feature space "
            f"that existing checkpoints were trained against, making them invalid. "
            f"Pass --force only if you intend that."
        )

    torch.manual_seed(args.seed)
    fpn = FPN(out_channels=args.out_channels)
    n = sum(p.numel() for p in fpn.parameters())

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save({'fpn': fpn.state_dict(),
                'out_channels': args.out_channels,
                'seed': args.seed}, args.out)

    print(f"saved fixed FPN weights -> {args.out}")
    print(f"  out_channels = {args.out_channels}")
    print(f"  seed         = {args.seed}")
    print(f"  parameters   = {n:,}")


if __name__ == '__main__':
    main()
