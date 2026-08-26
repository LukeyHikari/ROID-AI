"""
raft.py — PART 1 of docs/training_pipeline.md: RFR pretraining.

Three stages, run in order, each restoring the previous stage's checkpoint:

    A. Chairs        random init      120k steps
    B. Things3D      <- A             120k steps
    C. Sintel-mixed  <- B             120k steps   ->  rfr_stage_c.pth

Named after RAFT because the schedule is RAFT's; this trains ROID-AI's Stage 9
FPN RFR, not RAFT itself. Nothing of the upstream RAFT training script survives
beyond the sequence loss and the augmentation policy — the reference script
assumed RAFT's own repo layout (``core/``, ``datasets.py``, ``evaluate.py``),
none of which exists here, and its datasets are now supplied by torchvision.

What trains and what does not
-----------------------------
Per the spec: the FPN (lateral1-5, out1-5) and the RFR's ConvGRU/refinement
stack are trainable; the VGG-19 backbone is frozen — it is already
ImageNet-pretrained, so its parameters get ``requires_grad=False`` *and* are
excluded from the optimizer.

Order of operations in the loader is fixed by the spec and is not incidental:

    raw image pair -> RAFT spatial augmentation -> THEN Gabor ROI map

The ROI map describes the image the network actually sees, so computing it
before augmentation would misalign it with the crop. The FPN features are
computed inside the model, downstream of the same augmented images. The raw
pre-augmentation image is discarded — only the augmented version is fed forward.

Interface this script expects from ``models/fpn_rfr/``
-----------------------------------------------------
The module is not on this branch yet. This script is written against the module
tree in ``docs/training_pipeline.md``, in which the FPN is a *nested submodule*
of the RFR rather than an external one:

    RFR(args)
      .fpn : FPN(out_channels=256)     # nested, trainable, saved with the model
      .forward(image1, image2, roi_texture_map=None, iters=12, flow_init=None)
          -> list[Tensor] of ``iters`` predictions, (N, 2, H, W), when
             ``args.requires_sq_flow`` is set; a bare Tensor otherwise.

Images arrive as float32 in ``[0, 255]``. The RFR owns the ImageNet
normalisation its VGG-19 backbone needs — the loader does not apply it, because
the same tensors are also what the correlation volume is built from.

``requires_sq_flow`` is required, not optional: the RFR detaches its coordinate
grid between iterations, so without the full prediction list only the last
iteration receives gradient and the refinement never learns to refine.

Usage
-----
    python train/raft.py --stage A --chairs_root datasets/FlyingChairs
    python train/raft.py --stage B --things_root datasets/FlyingThings3D \\
        --restore_ckpt checkpoints/RFR/rfr_stage_a.pth
    python train/raft.py --stage C --restore_ckpt checkpoints/RFR/rfr_stage_b.pth \\
        --sintel_root datasets/Sintel --kitti_root datasets/KITTI \\
        --hd1k_root datasets/HD1K --things_root datasets/FlyingThings3D

Batch sizes below are the spec's, which assume 80GB-class headroom and are
flagged ``[PENDING: final GPU not yet confirmed]``. They are CLI parameters, not
constants. If VRAM forces a smaller one, use ``--accum_steps`` to hold the
effective batch size rather than silently training at a different one.
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader, Dataset

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from models.sw_sgm.fpn_connector import FPN                     # noqa: E402
from models.sw_sgm.shared_vgg import SharedVgg19                # noqa: E402
from train.augmentor import FlowAugmentor, SparseFlowAugmentor  # noqa: E402
from train.eval_flow import VALIDATORS                          # noqa: E402
from train.losses import sequence_flow_loss                     # noqa: E402
from train.roi_texture import roi_map_from_pair                 # noqa: E402


# ---------------------------------------------------------------------------
# schedule — docs/training_pipeline.md, Part 1 table [LOCKED]
# ---------------------------------------------------------------------------

STAGES = {
    'A': dict(name='chairs', steps=120000, batch_size=8, lr=0.00025,
              image_size=(368, 496), wdecay=0.0001, gamma=0.8),
    'B': dict(name='things', steps=120000, batch_size=5, lr=0.0001,
              image_size=(400, 720), wdecay=0.0001, gamma=0.8),
    'C': dict(name='sintel-mixed', steps=120000, batch_size=5, lr=0.0001,
              image_size=(368, 768), wdecay=0.00001, gamma=0.85),
}

# Per-stage augmentation. Stage C's sources each get their own parameters, per
# the spec's "Per-source augmentation params differ within Stage C".
AUG = {
    'A': dict(min_scale=-0.1, max_scale=1.0, do_flip=True),
    'B': dict(min_scale=-0.4, max_scale=0.8, do_flip=True),
}
AUG_C = {
    'sintel': dict(min_scale=-0.2, max_scale=0.6, do_flip=True),
    'things': dict(min_scale=-0.2, max_scale=0.6, do_flip=True),
    'kitti':  dict(min_scale=-0.3, max_scale=0.5, do_flip=True),
    'hd1k':   dict(min_scale=-0.5, max_scale=0.2, do_flip=True),
}

# Stage C weighted concatenation:
#   100*sintel_clean + 100*sintel_final + 200*kitti + 5*hd1k + things
# The repeats equalise how often each source is sampled — Sintel and HD1K are
# small next to Things3D, so without them a "mixed" epoch would be almost
# entirely Things3D.
STAGE_C_WEIGHTS = {
    'sintel_clean': 100,
    'sintel_final': 100,
    'kitti': 200,
    'hd1k': 5,
    'things': 1,
}


class RFRArgs:
    """Config object the RFR constructor expects (an argparse-style namespace)."""
    corr_levels = 4
    corr_radius = 4
    dropout = 0
    not_use_rfr_mask = False

    def __init__(self, mixed_precision=False):
        self.mixed_precision = mixed_precision
        self.requires_sq_flow = True    # see module docstring — not optional


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------

class FlowPairDataset(Dataset):
    """Wraps a torchvision flow dataset with augmentation and the ROI map.

    torchvision's flow datasets take a ``transforms`` callable, but its contract
    is a fixed 4-tuple ``(img1, img2, flow, valid_flow_mask)`` in and out — there
    is nowhere to put the ROI map except the validity-mask slot, which is a real
    mask on KITTI and HD1K and would be overwritten. Wrapping instead of using
    ``transforms`` keeps both.

    Yields a dict of tensors:
        ``image1``/``image2`` ``(3, H, W)`` float32 in [0, 255]
        ``flow``             ``(2, H, W)`` float32
        ``valid``            ``(H, W)``    float32 — all-ones for dense sources
        ``roi``              ``(1, H, W)`` float32 in (0, 1)
    """

    def __init__(self, base, crop_size, sparse=False, use_roi=True, **aug_kwargs):
        self.base = base
        self.sparse = sparse
        self.use_roi = use_roi
        cls = SparseFlowAugmentor if sparse else FlowAugmentor
        self.augmentor = cls(crop_size, **aug_kwargs)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        img1 = np.asarray(item[0], dtype=np.uint8)
        img2 = np.asarray(item[1], dtype=np.uint8)
        # torchvision hands back (2, H, W); the augmentor works channel-last.
        flow = np.transpose(np.asarray(item[2], dtype=np.float32), (1, 2, 0))
        valid = (np.asarray(item[3], dtype=np.float32)
                 if self.sparse and len(item) > 3 else None)

        # The ROI map is built inside the augmentor, on the scaled/flipped
        # frame and before the crop, then cropped with the images -- see
        # FlowAugmentor.spatial_transform. Still "from the augmented images"
        # as the spec requires; the crop is just applied to it too, so the
        # z-score is over the frame rather than over the crop.
        img1, img2, flow, valid, roi = self.augmentor(
            img1, img2, flow, valid,
            roi_fn=roi_map_from_pair if self.use_roi else None)

        roi = (torch.from_numpy(roi) if roi is not None
               else torch.zeros(1, *img1.shape[:2], dtype=torch.float32))

        if valid is None:
            valid = np.ones(flow.shape[:2], dtype=np.float32)

        return {
            'image1': torch.from_numpy(img1).permute(2, 0, 1).float(),
            'image2': torch.from_numpy(img2).permute(2, 0, 1).float(),
            'flow': torch.from_numpy(flow).permute(2, 0, 1).float(),
            'valid': torch.from_numpy(valid).float(),
            'roi': roi,
        }


def _require_root(path, label, stage):
    if not path:
        raise SystemExit(
            f"Stage {stage} needs --{label}_root. Dataset locations are not "
            f"fixed in this repo — pass the path your setup uses.")
    if not os.path.isdir(path):
        raise SystemExit(f"--{label}_root does not exist: {path}")
    return path


def build_dataset(args, crop_size, use_roi):
    """Assemble the training set for the requested stage."""
    from torchvision.datasets import (FlyingChairs, FlyingThings3D, HD1K,
                                      KittiFlow, Sintel)

    if args.stage == 'A':
        root = _require_root(args.chairs_root, 'chairs', 'A')
        return FlowPairDataset(FlyingChairs(root=root, split='train'),
                               crop_size, use_roi=use_roi, **AUG['A'])

    if args.stage == 'B':
        # "train on cleanpass+finalpass concatenated" — the spec's extra column.
        root = _require_root(args.things_root, 'things', 'B')
        parts = [FlyingThings3D(root=root, split='train', pass_name=p,
                                camera=args.things_camera)
                 for p in ('clean', 'final')]
        return ConcatDataset([
            FlowPairDataset(p, crop_size, use_roi=use_roi, **AUG['B'])
            for p in parts
        ])

    # Stage C — weighted mix, per-source augmentation parameters.
    sintel_root = _require_root(args.sintel_root, 'sintel', 'C')
    kitti_root = _require_root(args.kitti_root, 'kitti', 'C')
    hd1k_root = _require_root(args.hd1k_root, 'hd1k', 'C')
    things_root = _require_root(args.things_root, 'things', 'C')

    wrapped = {
        'sintel_clean': FlowPairDataset(
            Sintel(root=sintel_root, split='train', pass_name='clean'),
            crop_size, use_roi=use_roi, **AUG_C['sintel']),
        'sintel_final': FlowPairDataset(
            Sintel(root=sintel_root, split='train', pass_name='final'),
            crop_size, use_roi=use_roi, **AUG_C['sintel']),
        # KITTI and HD1K annotate sparsely -> the scatter-based resize.
        'kitti': FlowPairDataset(
            KittiFlow(root=kitti_root, split='train'),
            crop_size, sparse=True, use_roi=use_roi, **AUG_C['kitti']),
        'hd1k': FlowPairDataset(
            HD1K(root=hd1k_root, split='train'),
            crop_size, sparse=True, use_roi=use_roi, **AUG_C['hd1k']),
        # RAFT's C+T+K+S+H mix uses the clean pass alone for Things here; the
        # spec says only "things", so this follows RAFT and stays overridable.
        'things': FlowPairDataset(
            FlyingThings3D(root=things_root, split='train',
                           pass_name=args.stage_c_things_pass,
                           camera=args.things_camera),
            crop_size, use_roi=use_roi, **AUG_C['things']),
    }

    parts = []
    for key, repeats in STAGE_C_WEIGHTS.items():
        parts.extend([wrapped[key]] * repeats)
        print(f"  {key:<13} {len(wrapped[key]):>7} samples x{repeats}")
    return ConcatDataset(parts)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def build_model(args, device):
    """Instantiate the RFR, freeze VGG-19, and verify the spec's module tree."""
    try:
        from models.fpn_rfr import RFR
    except ImportError:
        try:
            from models.fpn_rfr import FPNRFR as RFR
        except ImportError as exc:
            raise SystemExit(
                "models/fpn_rfr/ (Stage 9, the RFR) is not importable on this "
                "branch, so Part 1 cannot run:\n"
                f"    {exc}\n"
                "It exists on branch feat/fpn-rfr-training. See this file's "
                "docstring for the interface this trainer expects — note the "
                "spec nests the FPN inside the RFR, which that branch's version "
                "does not yet do."
            ) from exc

    model = RFR(RFRArgs(args.mixed_precision)).to(device)

    # The spec's checkpointing rule — one file per checkpoint, holding every
    # submodule reachable from the model — only holds if the FPN really is
    # nested. An external FPN would be silently absent from every checkpoint.
    if not any(isinstance(m, FPN) for m in model.modules()):
        raise SystemExit(
            "The RFR has no nested FPN submodule.\n"
            "docs/training_pipeline.md fixes the module tree as\n"
            "    flownet: RFR(args)\n"
            "      fpn: FPN(out_channels=256)   # nested -- NOT loaded/saved separately\n"
            "and Part 1 trains its lateral1-5 / out1-5 convolutions. Construct "
            "the FPN inside RFR.__init__ rather than passing p4 features into "
            "forward(), otherwise the FPN weights are trained but never saved."
        )

    # VGG-19: frozen parameters AND excluded from the optimizer, per the spec.
    n_frozen = 0
    for module in model.modules():
        if isinstance(module, SharedVgg19):
            module.eval()
            for p in module.parameters():
                p.requires_grad = False
                n_frozen += p.numel()
    if n_frozen == 0:
        print("WARNING: no SharedVgg19 submodule found — cannot confirm the "
              "VGG-19 backbone is frozen. Check it manually.")

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in trainable):,}")
    print(f"frozen VGG-19 parameters: {n_frozen:,}")
    return model, trainable


def freeze_vgg_eval(model):
    """Re-assert eval mode on the VGG after ``model.train()`` flips it back."""
    for module in model.modules():
        if isinstance(module, SharedVgg19):
            module.eval()


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=list(STAGES), required=True,
                    help='A=Chairs, B=Things3D, C=Sintel-mixed')
    ap.add_argument('--name', default=None, help='checkpoint prefix (default: rfr_stage_<a|b|c>)')
    ap.add_argument('--checkpoint_dir', default='checkpoints/RFR')
    ap.add_argument('--restore_ckpt', default=None,
                    help='previous stage checkpoint (weights only)')
    ap.add_argument('--resume', default=None,
                    help='resume this stage, restoring optimizer/scheduler/step '
                         '(default: newest <name>_<step>.pth in --checkpoint_dir)')
    ap.add_argument('--no_auto_resume', action='store_true',
                    help='start fresh even if a checkpoint for this stage exists')

    # dataset roots — deliberately unset by default; see docs/training_pipeline.md
    ap.add_argument('--chairs_root', default=None)
    ap.add_argument('--things_root', default=None)
    ap.add_argument('--sintel_root', default=None)
    ap.add_argument('--kitti_root', default=None)
    ap.add_argument('--hd1k_root', default=None)
    ap.add_argument('--things_camera', default='left', choices=['left', 'right', 'both'])
    ap.add_argument('--stage_c_things_pass', default='clean',
                    choices=['clean', 'final', 'both'])

    # schedule overrides — spec values are the defaults, see STAGES
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--batch_size', type=int, default=None)
    ap.add_argument('--accum_steps', type=int, default=1,
                    help='gradient accumulation; effective batch = batch_size x this')
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--wdecay', type=float, default=None)
    ap.add_argument('--gamma', type=float, default=None)
    ap.add_argument('--crop', type=int, nargs=2, default=None, metavar=('H', 'W'))
    ap.add_argument('--iters', type=int, default=12, help='GRU refinement iters (spec: 12)')
    ap.add_argument('--clip', type=float, default=1.0, help='gradient clip (spec: [-1, 1])')
    ap.add_argument('--epsilon', type=float, default=1e-8)

    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--mixed_precision', action='store_true')
    ap.add_argument('--no_roi', action='store_true',
                    help='ablation: train without the Gabor ROI map')
    ap.add_argument('--log_freq', type=int, default=100)
    ap.add_argument('--save_freq', type=int, default=5000)
    ap.add_argument('--val_freq', type=int, default=5000)
    ap.add_argument('--validation', nargs='*', default=[], choices=list(VALIDATORS),
                    help='EPE validation sets to run at --val_freq')
    ap.add_argument('--val_samples', type=int, default=None,
                    help='cap validation samples (quick checks)')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--max_nonfinite', type=int, default=20,
                    help='abort after this many non-finite losses')
    ap.add_argument('--keep_last', type=int, default=5,
                    help='periodic checkpoints to retain (0 = keep all). The '
                         'final <name>.pth is never pruned.')
    args = ap.parse_args()

    cfg = STAGES[args.stage]
    steps = args.steps if args.steps is not None else cfg['steps']
    batch_size = args.batch_size if args.batch_size is not None else cfg['batch_size']
    lr = args.lr if args.lr is not None else cfg['lr']
    wdecay = args.wdecay if args.wdecay is not None else cfg['wdecay']
    gamma = args.gamma if args.gamma is not None else cfg['gamma']
    crop = tuple(args.crop) if args.crop else cfg['image_size']
    name = args.name or f"rfr_stage_{args.stage.lower()}"

    if crop[0] % 8 or crop[1] % 8:
        raise SystemExit(
            f"--crop {crop} must be multiples of 8: the FPN level the RFR "
            f"consumes is stride-8, so anything else makes the flow grid and "
            f"the feature grid disagree.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print(f"PART 1 / stage {args.stage} ({cfg['name']})")
    print(f"  steps={steps} batch={batch_size} x{args.accum_steps} accum "
          f"lr={lr} wdecay={wdecay} gamma={gamma} crop={crop} iters={args.iters}")
    print(f"  device={device} roi={'off' if args.no_roi else 'on'}")

    dataset = build_dataset(args, crop, use_roi=not args.no_roi)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=True,
                        pin_memory=(device == 'cuda'),
                        persistent_workers=args.num_workers > 0)
    print(f"  {len(dataset)} training samples")

    model, trainable = build_model(args, device)

    optimizer = optim.AdamW(trainable, lr=lr, weight_decay=wdecay, eps=args.epsilon)
    # The spec fixes the optimizer, clipping, iteration count, loss and weighting
    # but is silent on the LR schedule. RAFT's OneCycleLR is carried over with it,
    # since the rest of Part 1 is RAFT's schedule.
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, lr, steps + 100, pct_start=0.05,
        cycle_momentum=False, anneal_strategy='linear')
    scaler = torch.amp.GradScaler(device, enabled=args.mixed_precision)

    step = 0
    # Auto-resume by default, matching Parts 2 and 3. Without this a preempted
    # pod that relaunches the same command silently restarts from step 0 via
    # --restore_ckpt, and the log looks completely normal while hours are lost.
    resume_path = args.resume or (None if args.no_auto_resume
                                  else latest_step_checkpoint(args.checkpoint_dir, name))
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        step = ckpt['step']
        print(f"  resumed {resume_path} at step {step}"
              f"{' (auto)' if not args.resume else ''}")
        if step >= steps:
            print(f"  already at/past --steps={steps}; nothing to do. Use "
                  f"--no_auto_resume to start over, or raise --steps.")
            return
    elif args.restore_ckpt:
        ckpt = torch.load(args.restore_ckpt, map_location=device, weights_only=False)
        # strict=True: within Part 1 the module tree never changes between
        # stages, so a missing or unexpected key means the wrong file.
        model.load_state_dict(ckpt['model'], strict=True)
        print(f"  loaded weights from {args.restore_ckpt} "
              f"(stage {ckpt.get('stage', '?')} step {ckpt.get('step', '?')}), "
              f"fresh optimizer")

    def flow_fn(image1, image2, roi):
        """Final-flow closure for train/eval_flow.py.

        FPNRFR's return shape depends on BOTH `requires_sq_flow` and
        train/eval mode -- three cases, documented on its `forward`:

            requires_sq_flow=False, either mode -> (f12, f12_init, error21)
            requires_sq_flow=True,  train()     -> [p_0 .. p_T]
            requires_sq_flow=True,  eval()      -> ([p_T], f12_init)

        `run_validation` puts the model in eval, so Part 1 hits the third
        case -- where the last element is `f12_init`, which is None because
        Part 1 always passes flow_init=None. A blanket `preds[-1]` therefore
        returned None and every validation raised on `.shape`. Dispatch on the
        flag and the mode instead of guessing from the structure: the first
        and second cases are both sequences of tensors and cannot be told
        apart by shape alone.
        """
        preds = model(image1, image2, roi_texture_map=roi,
                      iters=args.iters, flow_init=None)
        if torch.is_tensor(preds):
            return preds
        # requires_sq_flow lives on the model's RFRArgs, NOT on the argparse
        # namespace -- reading it off `args` silently yields False and sends
        # every call down the wrong branch.
        core = model.module if isinstance(model, nn.DataParallel) else model
        if not getattr(core.args, 'requires_sq_flow', False):
            return preds[0]                       # (f12, f12_init, error21)
        if core.training:
            return preds[-1]                      # [p_0 .. p_T]
        return preds[0][-1]                       # ([p_T], f12_init)

    def run_validation():
        model.eval()
        results = {}
        roots = {'chairs': args.chairs_root, 'sintel': args.sintel_root,
                 'kitti': args.kitti_root}
        for key in args.validation:
            if not roots[key]:
                print(f"  skipping {key} validation: --{key}_root not set")
                continue
            results.update(VALIDATORS[key](flow_fn, roots[key], device=device,
                                           use_roi=not args.no_roi,
                                           max_samples=args.val_samples))
        model.train()
        freeze_vgg_eval(model)
        return results

    model.train()
    freeze_vgg_eval(model)
    running, t0 = {}, time.time()
    micro = 0
    nonfinite = 0
    done = False

    while not done:
        for batch in loader:
            image1 = batch['image1'].to(device, non_blocking=True)
            image2 = batch['image2'].to(device, non_blocking=True)
            flow_gt = batch['flow'].to(device, non_blocking=True)
            valid = batch['valid'].to(device, non_blocking=True)
            roi = None if args.no_roi else batch['roi'].to(device, non_blocking=True)

            preds = model(image1, image2, roi_texture_map=roi,
                          iters=args.iters, flow_init=None)
            loss, metrics = sequence_flow_loss(preds, flow_gt, valid=valid,
                                               gamma=gamma)

            # A non-finite loss poisons every weight on backward, and training
            # then reports "success" for hours while every checkpoint written
            # is NaN. Drop the batch instead; abort if it keeps happening,
            # since that means the run is diverging rather than hitting one bad
            # sample. Flow divergence is a live risk here -- see
            # docs/upstream_flow_issue_report.md.
            if not torch.isfinite(loss):
                nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                micro = 0
                print(f"  WARNING: non-finite loss at step {step} "
                      f"({nonfinite}/{args.max_nonfinite}); batch skipped")
                if nonfinite >= args.max_nonfinite:
                    raise SystemExit(
                        f"aborting: {nonfinite} non-finite losses. The run is "
                        f"diverging -- lower --lr or inspect the data rather "
                        f"than continuing into NaN checkpoints.")
                continue

            scaler.scale(loss / args.accum_steps).backward()
            micro += 1
            if micro < args.accum_steps:
                continue

            scaler.unscale_(optimizer)
            if step == 0:
                report_dead_parameters(model)
            torch.nn.utils.clip_grad_norm_(trainable, args.clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            micro = 0
            step += 1

            metrics['loss'] = loss.detach().item()
            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + v

            if step % args.log_freq == 0:
                msg = " ".join(f"{k}={running[k] / args.log_freq:.4f}"
                               for k in sorted(running))
                print(f"[{step:7d}/{steps}] lr={scheduler.get_last_lr()[0]:.3e} "
                      f"{msg} | {(time.time() - t0) / 60:.1f}min")
                running = {}

            if step % args.val_freq == 0 and args.validation:
                # Never let a validation problem end a training run -- a bad
                # dataset root or a torchvision hiccup at step 5000 would
                # otherwise throw away everything up to that point.
                try:
                    results = run_validation()
                except Exception as exc:            # noqa: BLE001
                    print(f"  WARNING: validation failed ({type(exc).__name__}: "
                          f"{exc}); continuing training")
                    model.train()
                    freeze_vgg_eval(model)
                    results = {}
                if results:
                    print("  val: " + " ".join(f"{k}={v:.4f}"
                                               for k, v in sorted(results.items())))

            if step % args.save_freq == 0 or step >= steps:
                path = os.path.join(args.checkpoint_dir, f"{name}_{step}.pth")
                save(path, model, optimizer, scheduler, scaler, step, args, cfg)
                prune_checkpoints(args.checkpoint_dir, name, args.keep_last)

            if step >= steps:
                done = True
                break

    final = os.path.join(args.checkpoint_dir, f"{name}.pth")
    save(final, model, optimizer, scheduler, scaler, step, args, cfg)

    if device == 'cuda':
        # The spec asks for this before committing to its batch sizes:
        # "verify against actual VRAM via torch.cuda.max_memory_allocated()".
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(f"peak VRAM: {peak:.2f} GiB at batch_size={batch_size} crop={crop}")

    print(f"stage {args.stage} complete -> {final}")
    if args.stage == 'C':
        print("This is Part 1's output. Load it into model.flownet in "
              "train/qvi_960.py with strict=False.")


def report_dead_parameters(model):
    """Name trainable parameters that got no gradient from the first step.

    Worth doing once per run because of a specific mismatch: the spec says Part 1
    trains "FPN (lateral1-5, out1-5)", but the FPN's top-down pathway only reaches
    the levels the RFR actually consumes. If the RFR reads the stride-8 level
    alone — which is what AnimeInterp's RFR does — then gradient reaches
    lateral4, lateral5 and out4 only, and the other seven convolutions never move
    from their random initialisation for the whole of Part 1.

    That is not necessarily wrong (the unused levels may be intended for the
    synthesis path in Parts 2-3), but it should be a known state rather than a
    surprise, so it is reported instead of asserted either way.
    """
    dead = [n for n, p in model.named_parameters()
            if p.requires_grad and (p.grad is None or not p.grad.any())]
    if not dead:
        return
    print(f"  NOTE: {len(dead)} trainable tensors received no gradient on step 1:")
    for n in dead[:12]:
        print(f"    {n}")
    if len(dead) > 12:
        print(f"    ... and {len(dead) - 12} more")
    print("  They will not move during this stage. If FPN levels are listed, see "
          "report_dead_parameters() in this file.")


def latest_step_checkpoint(checkpoint_dir, name):
    """Newest ``<name>_<step>.pth`` in the directory, or None.

    Only the numbered periodic saves are considered -- the unnumbered final
    ``<name>.pth`` carries no step to resume from.
    """
    best = None
    for path in glob.glob(os.path.join(checkpoint_dir, f"{name}_*.pth")):
        stem = os.path.splitext(os.path.basename(path))[0]
        suffix = stem[len(name) + 1:]
        if suffix.isdigit():
            step = int(suffix)
            if best is None or step > best[0]:
                best = (step, path)
    return best[1] if best else None


def prune_checkpoints(checkpoint_dir, name, keep_last):
    """Delete all but the newest ``keep_last`` periodic checkpoints.

    Part 1 writes one every --save_freq steps; at the spec's 120k steps and
    save_freq 5000 that is 24 files of ~95 MB. Parts 2 and 3 are worse (one
    per epoch). Unbounded growth is both a cost and a disk-full crash risk on
    a paid volume, so the older ones are dropped once a newer save lands.
    """
    if keep_last <= 0:
        return
    entries = []
    for path in glob.glob(os.path.join(checkpoint_dir, f"{name}_*.pth")):
        stem = os.path.splitext(os.path.basename(path))[0]
        suffix = stem[len(name) + 1:]
        if suffix.isdigit():
            entries.append((int(suffix), path))
    for _, path in sorted(entries, reverse=True)[keep_last:]:
        try:
            os.remove(path)
        except OSError as exc:                      # noqa: PERF203
            print(f"  WARNING: could not prune {path}: {exc}")


def save(path, model, optimizer, scheduler, scaler, step, args, cfg):
    """One file per checkpoint, holding every submodule reachable from the model.

    The spec is explicit that there are no separate save paths for ``fpn`` vs
    the rest — ``state_dict()`` covers nested submodules, so as long as the FPN
    is nested (``build_model`` enforces that) one file is complete.
    """
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict(),
        'step': step,
        'stage': args.stage,
        'stage_name': cfg['name'],
        'args': vars(args),
    }, path)
    print(f"  saved {path}")


if __name__ == '__main__':
    main()
