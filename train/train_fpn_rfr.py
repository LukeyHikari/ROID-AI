"""
train/train_fpn_rfr.py — Stage 9 (FPN RFR) phase-1 pretraining.

Follows AnimeInterp section 4.4: "we first pre-train the recurrent flow
refinement (RFR) network following [28]", where [28] is RAFT. So phase 1 is
RAFT's schedule — FlyingChairs then FlyingThings3D, supervised on ground-truth
flow with the decaying sequence loss (gamma=0.8).

    I0, I1 --> frozen VGG19 --> frozen FPN --> p4 --,
    ROI texture map (Stage 8) --------------------> FPNRFR --> T flows
                                                       |
                                            sequence_flow_loss vs GT

What is trained and what is not:

- VGG19  : frozen, ImageNet-pretrained.
- FPN    : FROZEN. It is a fixed feature extractor — a swap for the raw inputs
           AnimeInterp's RFR consumed, not a learned component. Weights come
           from train/init_fpn.py; see that file for why they must be persisted
           rather than re-drawn each run.
- FPNRFR : trained (update_block, roi_gate, roi_conv, roi_scale, roi_bias).
           `attention2` is NOT trained here — it only runs when flow_init is
           given, and phases 1 and 2 use no SGM coarse flow. It first trains in
           phase 3 on ATD-12K.

Datasets come from torchvision (FlyingChairs, FlyingThings3D); nothing needs
vendoring. Both return 3-tuples (img1, img2, flow) with no validity mask, so the
loss treats everything as valid and filters on max_flow, as RAFT does.

Later phases, per AnimeInterp 4.4, need the synthesis stages (12-15) that do not
exist yet:
  phase 2 - QVI-960, 200 epochs, lr 1e-4 (x0.1 @ 100, 150), flow net frozen,
            L1 on the middle frame, no SGM flows.
  phase 3 - ATD-12K, 50 epochs, lr 1e-6, whole system, with SGM flows.

Usage
-----
    python train/init_fpn.py --out checkpoints/fpn_fixed.pth
    python train/train_fpn_rfr.py --stage chairs --data_root datasets/FlyingChairs \\
        --fpn_ckpt checkpoints/fpn_fixed.pth --name fpnrfr_chairs
    python train/train_fpn_rfr.py --stage things --data_root datasets/FlyingThings3D \\
        --fpn_ckpt checkpoints/fpn_fixed.pth --restore_ckpt checkpoints/FPN_RFR/fpnrfr_chairs_final.pth
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader
from torchvision.datasets import FlyingChairs, FlyingThings3D

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, 'models')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fpn_rfr import FPNRFR                                   # noqa: E402
from sw_sgm.fpn_connector import FPN                         # noqa: E402
from sw_sgm.shared_vgg import createSharedVGG19              # noqa: E402
from train.augmentor import RAFTAugmentor                    # noqa: E402
from train.losses import sequence_flow_loss                  # noqa: E402

# VGG19 is ImageNet-pretrained, so its input must be ImageNet-normalised.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# RAFT's schedule, supplementary Table 3. Crop sizes are already multiples of 8.
STAGES = {
    'chairs': dict(crop=(368, 496), lr=4e-4, wdecay=1e-4, num_steps=100000),
    'things': dict(crop=(400, 720), lr=1.2e-4, wdecay=1e-4, num_steps=100000),
}


class RFRArgs:
    """Config object FPNRFR expects (mirrors AnimeInterp's argparse namespace)."""
    corr_levels = 4
    corr_radius = 4
    dropout = 0
    not_use_rfr_mask = False

    def __init__(self, mixed_precision=False):
        self.mixed_precision = mixed_precision
        # Required, not optional: without it forward() returns only the final
        # flow and the detached earlier iterations get no gradient.
        self.requires_sq_flow = True


def build_dataset(args, crop):
    """RAFT's full augmentation, per stage.

    For 'things', RAFT trains on the clean and final passes concatenated, so
    both are built and joined unless --pass_name pins one.
    """
    tf = RAFTAugmentor(crop, stage=args.stage, train=True, do_flip=True)
    if args.stage == 'chairs':
        return FlyingChairs(root=args.data_root, split='train', transforms=tf)

    if args.pass_name == 'both':
        clean = FlyingThings3D(root=args.data_root, split='train',
                               pass_name='clean', camera='left', transforms=tf)
        final = FlyingThings3D(root=args.data_root, split='train',
                               pass_name='final', camera='left', transforms=tf)
        return ConcatDataset([clean, final])
    return FlyingThings3D(root=args.data_root, split='train',
                          pass_name=args.pass_name, camera='left', transforms=tf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=list(STAGES), default='chairs')
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--pass_name', default='both', choices=['clean', 'final', 'both'],
                    help="FlyingThings3D only. RAFT trains on clean+final "
                         "concatenated, which is the 'both' default.")
    ap.add_argument('--fpn_ckpt', default='checkpoints/fpn_fixed.pth',
                    help='Fixed FPN weights from train/init_fpn.py.')
    ap.add_argument('--name', default='fpnrfr')
    ap.add_argument('--checkpoint_dir', default='checkpoints/FPN_RFR')
    ap.add_argument('--restore_ckpt', default=None)

    ap.add_argument('--gamma', type=float, default=0.8)
    ap.add_argument('--iters', type=int, default=12, help='T')
    ap.add_argument('--num_steps', type=int, default=None, help='default: per-stage')
    ap.add_argument('--batch_size', type=int, default=2)
    ap.add_argument('--crop', type=int, nargs=2, default=None, metavar=('H', 'W'),
                    help='Override the per-stage crop (RAFT Table 3). Must be '
                         'multiples of 8. Useful when VRAM-limited.')
    ap.add_argument('--lr', type=float, default=None, help='default: per-stage')
    ap.add_argument('--wdecay', type=float, default=None)
    ap.add_argument('--epsilon', type=float, default=1e-8)
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--mixed_precision', action='store_true')
    ap.add_argument('--log_freq', type=int, default=100)
    ap.add_argument('--save_freq', type=int, default=5000)

    ap.add_argument('--no_roi_init', action='store_true', help='ablation')
    ap.add_argument('--no_roi_gate', action='store_true', help='ablation')
    ap.add_argument('--no_gated_init', action='store_true', help='ablation')
    args = ap.parse_args()

    cfg = STAGES[args.stage]
    crop = tuple(args.crop) if args.crop else cfg['crop']
    if crop[0] % 8 or crop[1] % 8:
        raise SystemExit(f"--crop {crop} must be multiples of 8: FPN p4 is stride-8.")
    lr = args.lr if args.lr is not None else cfg['lr']
    wdecay = args.wdecay if args.wdecay is not None else cfg['wdecay']
    num_steps = args.num_steps if args.num_steps is not None else cfg['num_steps']

    torch.manual_seed(1234)
    np.random.seed(1234)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    dataset = build_dataset(args, crop)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=True,
                        pin_memory=(device == 'cuda'))
    print(f"stage={args.stage} | {len(dataset)} samples | crop={crop} | device={device}")

    # ── frozen: VGG19 and FPN ───────────────────────────────────────────────
    vgg = createSharedVGG19().to(device).eval()
    fpn = FPN(out_channels=256).to(device).eval()
    if not os.path.exists(args.fpn_ckpt):
        raise SystemExit(
            f"{args.fpn_ckpt} not found. The FPN is a FIXED extractor, so its "
            f"weights must be generated once and reused:\n"
            f"    python train/init_fpn.py --out {args.fpn_ckpt}\n"
            f"Training against a freshly-drawn FPN produces weights that are "
            f"invalid the next time the pipeline runs."
        )
    fpn.load_state_dict(torch.load(args.fpn_ckpt, map_location=device)['fpn'])
    for p in fpn.parameters():
        p.requires_grad = False
    print(f"FPN frozen, loaded from {args.fpn_ckpt}")

    # ── trained: the RFR ────────────────────────────────────────────────────
    rfr = FPNRFR(
        RFRArgs(args.mixed_precision),
        use_roi_init=not args.no_roi_init,
        use_roi_gate=not args.no_roi_gate,
        use_gated_init=not args.no_gated_init,
    ).to(device)
    params = [p for p in rfr.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in params):,} (VGG19 + FPN frozen)")

    optimizer = optim.AdamW(params, lr=lr, weight_decay=wdecay, eps=args.epsilon)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, lr, num_steps + 100, pct_start=0.05,
        cycle_momentum=False, anneal_strategy='linear')
    scaler = torch.amp.GradScaler('cuda', enabled=args.mixed_precision)

    step = 0
    if args.restore_ckpt and os.path.exists(args.restore_ckpt):
        ck = torch.load(args.restore_ckpt, map_location=device)
        rfr.load_state_dict(ck['rfr'])
        if ck.get('stage') == args.stage:      # same stage -> resume optimiser
            optimizer.load_state_dict(ck['optimizer'])
            scheduler.load_state_dict(ck['scheduler'])
            step = ck.get('step', 0)
            print(f"resumed {args.restore_ckpt} at step {step}")
        else:                                   # chairs -> things: weights only
            print(f"loaded RFR weights from {args.restore_ckpt} (fresh optimiser)")

    mean, std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    rfr.train()
    running, t0, done = {}, time.time(), False

    while not done:
        for img1, img2, flow_gt, extras in loader:
            img1 = img1.to(device, non_blocking=True)
            img2 = img2.to(device, non_blocking=True)
            flow_gt = flow_gt.to(device, non_blocking=True)
            # extras carries the ROI map, and a validity mask on datasets that
            # have one. Chairs and Things do not, so valid stays None and the
            # loss falls back to the max_flow cutoff, as RAFT does.
            roi = extras['roi'].to(device, non_blocking=True)
            valid = extras['valid'].to(device, non_blocking=True) if 'valid' in extras else None

            optimizer.zero_grad(set_to_none=True)

            # Both extractors frozen -> no graph, and much less VRAM.
            with torch.no_grad():
                p4_0 = fpn(vgg((img1 - mean) / std))[3]
                p4_1 = fpn(vgg((img2 - mean) / std))[3]

            # flow_init=None: RAFT initialises flow at zero, and phase 1 has no
            # SGM coarse flow. attention2 therefore does not run here.
            preds = rfr(img1, img2, p4_0, p4_1, roi_texture_map=roi,
                        iters=args.iters, flow_init=None)

            loss, metrics = sequence_flow_loss(preds, flow_gt, valid=valid,
                                               gamma=args.gamma)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, args.clip)
            scaler.step(optimizer)
            scheduler.step()
            scaler.update()

            metrics['loss'] = loss.detach().item()
            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + v
            step += 1

            if step % args.log_freq == 0:
                msg = " ".join(f"{k}={running[k]/args.log_freq:.4f}" for k in sorted(running))
                # Gate sensitivity to the ROI map. A flat sweep means the network
                # stopped using it and the ROI-guidance claim is unsupported.
                sweep = " ".join(f"{l:.2f}:{g:.3f}" for l, g in rfr.roi_gate_response())
                print(f"[{step:7d}] lr={scheduler.get_last_lr()[0]:.2e} {msg} "
                      f"| a={rfr.roi_scale.detach().item():.3f} gate[{sweep}] "
                      f"| {(time.time()-t0)/60:.1f}min")
                running = {}

            if step % args.save_freq == 0 or step >= num_steps:
                path = os.path.join(args.checkpoint_dir, f"{args.name}_{step}.pth")
                torch.save({'rfr': rfr.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict(),
                            'step': step, 'stage': args.stage,
                            'fpn_ckpt': args.fpn_ckpt, 'args': vars(args)}, path)
                print(f"saved {path}")

            if step >= num_steps:
                done = True
                break

    print("phase 1 complete")


if __name__ == '__main__':
    main()
