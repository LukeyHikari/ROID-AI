"""
atd_12k.py — PART 3 of docs/training_pipeline.md: ATD-12K fine-tuning.

The final phase. The synthesis path trains with the flownet still frozen, the
precomputed SGM flow finally enters, and ``t`` is pinned at 0.5.

    load part-2 checkpoint (strict=True)
    for 50 epochs:  output = model(I0, I1, F12i, F21i, 0.5);  L1(output[0], I_t)

What changes from Part 2
------------------------
**SGM flow is used.** ``sgm_flow13.npy`` / ``sgm_flow31.npy``, ``(2, 540, 960)``
float64, are passed in as ``flow_init``. That moves the RFR's refinement starting
point off zero, which is where it sat in Parts 1 and 2 — so the RFR is being
fine-tuned on a genuinely different input distribution here, not merely at a
lower learning rate.

**The flownet stays frozen, and gradients are clipped.** The spec unfreezes the
flownet here. The first full run did that and diverged: train loss rose from
0.0188 to 0.136 over 27 epochs and ATD-12K test PSNR fell from 31.7 to 15.8 dB.
Adam state at epoch 26 showed flownet gradients (through softsplat and the
12-step recurrent refinement) 100-1000x larger than the synthesis path's and
sign-random, with no clipping to bound them. So the flownet is frozen exactly
as in Part 2, and the total gradient norm is clipped to ``GRAD_CLIP`` before
every optimizer step.

**``t`` is fixed at 0.5.** ATD-12K triplets have a true middle frame, so unlike
Part 2 there is nothing to vary.

**Hard clips are oversampled.** The Chamfer gap to AnimeInterp was 4.9x on hard
clips against 1.6x on easy ones. The third of clips with the largest frame
difference is drawn ``--hard_weight`` times as often (default 2). Frame
difference is a cheap stand-in for motion; the scores are cached per dataset.

**Loss is L1 + 0.1 x LPIPS(vgg)** by default (``--lpips_weight 0`` for L1 only).
The best epoch by validation LPIPS is kept as ``best.pth``. The validation set
must not be derived from the test set.

Loss options
~~~~~~~~~~~~
``--ssim_weight`` and ``--l1_weight`` compose the training loss:
``l1_weight * L1 + ssim_weight * (1 - SSIM) + lpips_weight * LPIPS``.
The default (``--l1_weight 1 --ssim_weight 0 --lpips_weight 0.1``) reproduces
the L1 + 0.1×LPIPS(vgg) baseline. Setting ``--lpips_weight 0 --ssim_weight 5``
trains against SSIM directly, trading LPIPS headroom for SSIM.

``--select_metric`` picks which validation metric controls ``best.pth``:
``lpips`` (default, lower-is-better), ``ssim`` (higher-is-better), or ``psnr``
(higher-is-better). The validation set MUST be disjoint from the 2000-clip
test set; hyperparameters (the SSIM weight) must be chosen on validation, not
on test, to avoid overfitting to the held-out evaluation.

**Augmentation has to move the flow with the images.** The crop region is shared
exactly; a horizontal flip mirrors the flow field *and* negates its horizontal
component; a sequence reversal swaps ``F12i`` and ``F21i``. Getting any of these
wrong trains the model against a flow field that disagrees with its own images,
which shows up as slow convergence rather than as an error. See
``train/augmentor.py``.

Values overridden from the reference scripts, per the spec's table: 50 epochs
(not 100), batch 16 (not 3), crop 384 (not the paper's 380 — 384 is divisible by
8, which the stride-8 FPN level needs), and the Part 2 normalisation carried
across rather than reset to identity.

Status
------
As with Part 2, ``models/ROIDAI.py`` is the wrapper, so **this script
cannot run**. See train/qvi_960.py's docstring for the module tree expected.

Usage
-----
    python train/atd_12k.py \\
        --trainset_root datasets/atd-12k/train_10k \\
        --flow_root datasets/atd-12k/train_10k_pre_calc_sgm_flows \\
        --part2_ckpt checkpoints/QVI960/199.pth
"""

import argparse
import glob
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.augmentor import TripletAugmentor, to_image_tensor    # noqa: E402
from train.losses import (build_frame_loss, frame_l1_loss,      # noqa: E402
                          psnr, ssim_metric)
from train.checkpoint import (atomic_save, describe_loaded,      # noqa: E402
                              export_final, extract_state,
                              load_newest_valid, numbered_checkpoints,
                              prune_checkpoints)
from train.roi_texture import roi_map_from_pair                  # noqa: E402

# docs/training_pipeline.md, Part 3 table [LOCKED]
MEAN = [0.429, 0.431, 0.397]   # carried from Part 2, NOT reset to identity
STD = [1.0, 1.0, 1.0]
EPOCHS = 50                    # not 100
BATCH_SIZE = 16                # not 3
INIT_LR = 1e-6                 # constant, no scheduler
GRAD_CLIP = 1.0                # max total grad norm per step, as in RAFT
TRAIN_SIZE = (960, 540)        # (W, H)
TRAIN_CROP = (384, 384)        # (H, W) — not 380, for divisibility by 8
FIXED_T = 0.5

IMAGE_EXTS = ('*.png', '*.jpg', '*.jpeg', '*.bmp')
FLOW_NAMES = ('sgm_flow13.npy', 'sgm_flow31.npy')


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------

class AniTripletWithSGMFlow(Dataset):
    """ATD-12K triplets paired with their precomputed SGM flow.

    Expects the two roots to share clip directory names::

        <trainset_root>/<clip>/frame1.jpg frame2.jpg frame3.jpg
        <flow_root>/<clip>/sgm_flow13.npy sgm_flow31.npy

    Frames are taken in sorted filename order and there must be exactly three per
    clip — first, true middle, last.

    A clip with no flow directory is skipped with a warning rather than failing
    the run: SGM is a preprocessing step over 10k clips and a partial run is a
    normal state to be in. A clip whose flow files are present but malformed
    does raise, because that is corruption rather than incompleteness.
    """

    def __init__(self, trainset_root, flow_root, resize=TRAIN_SIZE,
                 crop_size=TRAIN_CROP, train=True, flow_names=FLOW_NAMES,
                 use_roi=True, allow_partial_flow=False):
        self.train = train
        self.use_roi = use_roi
        self.allow_partial_flow = allow_partial_flow
        self.flow_names = tuple(flow_names)
        self.augmentor = TripletAugmentor(resize=resize, crop_size=crop_size,
                                          train=train)

        clip_dirs = sorted(d for d in glob.glob(os.path.join(trainset_root, '*'))
                           if os.path.isdir(d))
        if not clip_dirs:
            raise SystemExit(f"no clip directories under {trainset_root}")

        self.samples = []
        missing_flow = 0
        for d in clip_dirs:
            frames = []
            for ext in IMAGE_EXTS:
                frames.extend(glob.glob(os.path.join(d, ext)))
            frames = sorted(frames)
            if len(frames) != 3:
                continue

            clip = os.path.basename(d)
            flow_dir = os.path.join(flow_root, clip)
            flow_paths = [os.path.join(flow_dir, n) for n in self.flow_names]
            if not all(os.path.exists(p) for p in flow_paths):
                missing_flow += 1
                continue
            self.samples.append((frames, flow_paths))

        if missing_flow:
            # A one-line warning scrolls past. Silently training Part 3 on the
            # fraction of clips whose SGM flow happened to finish is the kind
            # of thing discovered only when the results look wrong, so it has
            # to be opted into.
            msg = (f"{missing_flow} of {len(clip_dirs)} clips have no "
                   f"precomputed SGM flow under {flow_root} "
                   f"({len(self.samples)} usable).")
            if not allow_partial_flow:
                raise SystemExit(
                    msg + " Finish the SGM preprocessing run, or pass "
                    "--allow_partial_flow to train on the subset deliberately."
                )
            print(f"  WARNING: {msg} Training on the subset "
                  f"(--allow_partial_flow).")
        if not self.samples:
            raise SystemExit(
                f"no clips with both frames and SGM flow. Expected flow files "
                f"named {self.flow_names} under {flow_root}/<clip>/ — override "
                f"with --flow_names if your SGM run used different names.")

    def __len__(self):
        return len(self.samples)

    def motion_scores(self, cache_path):
        """Mean absolute difference between the first and last frame, per clip,
        at 1/8 scale. Cached, since reading 10k frame pairs takes minutes."""
        if os.path.exists(cache_path):
            scores = np.load(cache_path)
            if len(scores) == len(self.samples):
                return scores
        scores = np.empty(len(self.samples), np.float32)
        for i, (frames, _) in enumerate(self.samples):
            a, b = (cv2.imread(frames[j], cv2.IMREAD_REDUCED_GRAYSCALE_8) for j in (0, 2))
            scores[i] = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean()
        np.save(cache_path, scores)
        return scores

    @staticmethod
    def _read_rgb(path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"could not read {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _read_flow(self, path):
        flow = np.load(path)
        # Stored float64 per the spec; float32 is what the model consumes and
        # halves the collate/transfer cost.
        flow = np.asarray(flow, dtype=np.float32)
        if flow.ndim != 3 or flow.shape[0] != 2:
            raise ValueError(
                f"{path}: expected (2, H, W) SGM flow, got {flow.shape}")
        return flow

    def __getitem__(self, index):
        """Read a sample, stepping past unreadable ones.

        A raise here propagates out of the DataLoader worker and kills the
        whole run. Across tens of thousands of files and hundreds of epochs a
        single truncated JPEG would otherwise end a multi-hour job, so a bad
        sample is reported once and the next index is tried instead. Repeated
        failures still abort -- that is a broken dataset, not one bad file.
        """
        for offset in range(self.READ_RETRIES):
            try:
                return self._read_sample((index + offset) % len(self))
            except Exception as exc:                # noqa: BLE001
                print(f"  WARNING: unreadable sample {(index + offset) % len(self)} "
                      f"({type(exc).__name__}: {exc}); trying the next one")
        raise RuntimeError(
            f"{self.READ_RETRIES} consecutive unreadable samples from index "
            f"{index}. The dataset is damaged, not merely missing one file.")

    READ_RETRIES = 5

    def _read_sample(self, index):
        frames, flow_paths = self.samples[index]
        triplet = [self._read_rgb(p) for p in frames]
        f13 = self._read_flow(flow_paths[0])
        f31 = self._read_flow(flow_paths[1])

        # One call, so the crop offsets and the flip decision are shared
        # between the images, both flow fields and the ROI map. The ROI map is
        # built on the resized frame before the crop -- see
        # TripletAugmentor.__call__'s roi_fn note.
        triplet, _, f13, f31, roi = self.augmentor(
            triplet, t=FIXED_T, flow_0to1=f13, flow_1to0=f31,
            roi_fn=roi_map_from_pair if self.use_roi else None)

        roi = (torch.from_numpy(roi).clone() if roi is not None
            else torch.zeros(1, *triplet[0].shape[:2], dtype=torch.float32))

        return {
            'I0': to_image_tensor(triplet[0], MEAN, STD),
            'IT': to_image_tensor(triplet[1], MEAN, STD),
            'I1': to_image_tensor(triplet[2], MEAN, STD),
            'F12i': torch.from_numpy(f13).clone(),
            'F21i': torch.from_numpy(f31).clone(),
            'roi': roi,
        }


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def build_model(args, device):
    """Instantiate ROIDAI and load Part 2's checkpoint with strict=True."""
    try:
        from models.ROIDAI import ROIDAI
    except ImportError as exc:
        raise SystemExit(
            "models/ROIDAI.py could not be imported, so Part 3 cannot run:\n"
            f"    {exc}\n"
            "See train/qvi_960.py's docstring for the module tree expected."
        ) from exc

    model = ROIDAI(path=None).to(device)

    if args.part2_ckpt:
        ckpt = torch.load(args.part2_ckpt, map_location=device, weights_only=False)
        state = extract_state(ckpt)
        describe_loaded(args.part2_ckpt, ckpt)
        # strict=True: Part 2's output holds every submodule, so any mismatch
        # here means the wrong checkpoint, not an expected gap.
        model.load_state_dict(state, strict=True)
        print(f"  loaded {args.part2_ckpt}")
    else:
        print("  WARNING: --part2_ckpt not given; fine-tuning from random "
              "weights at lr=1e-6 will not converge.")

    # Frozen, as in Part 2 -- see the module docstring for why. Iterate the
    # parameters: setting requires_grad on the module object does nothing.
    for p in model.flownet.parameters():
        p.requires_grad = False
    model.flownet.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    print(f"  trainable parameters: {sum(p.numel() for p in params):,} of "
          f"{total:,} (flownet frozen)")
    return model, params


def forward_model(model, I0, I1, F12i, F21i, t, roi, amp=False):
    """One forward pass, with the SGM flow as ``flow_init``.

    The ROI map is computed in the dataloader and passed in, matching inference
    and Parts 1-2 — see ``train/qvi_960.py:forward_model`` for the reasoning.
    ``amp`` runs it under bfloat16 autocast; the output comes back float32.
    """
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        out = model(I0, I1, F12i, F21i, t, roi_texture_map=roi)
    return (out[0].float(),) + tuple(out[1:])


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trainset_root', required=True,
                    help='e.g. datasets/atd-12k/train_10k')
    ap.add_argument('--flow_root', required=True,
                    help='e.g. datasets/atd-12k/train_10k_pre_calc_sgm_flows')
    ap.add_argument('--valset_root', default=None)
    ap.add_argument('--val_flow_root', default=None)
    ap.add_argument('--flow_names', nargs=2, default=list(FLOW_NAMES),
                    metavar=('F13', 'F31'))
    ap.add_argument('--part2_ckpt', default='checkpoints/QVI960/199.pth',
                    help='Part 2 output; loaded with strict=True')
    ap.add_argument('--checkpoint_dir', default='checkpoints/ATD12K')
    ap.add_argument('--resume', default=None)
    ap.add_argument('--no_auto_resume', action='store_true')

    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--batch_size', type=int, default=BATCH_SIZE,
                    help="spec value 16 (the paper's own value)")
    ap.add_argument('--accum_steps', type=int, default=1,
                    help='gradient accumulation; effective batch = '
                         'batch_size x this. Batch 16 at 384x384 needs roughly '
                         '85 GiB, so a smaller micro-batch plus accumulation '
                         'is how to hold the spec effective batch.')
    ap.add_argument('--lr', type=float, default=INIT_LR,
                    help='constant — Part 3 has no scheduler')
    ap.add_argument('--crop', type=int, nargs=2, default=TRAIN_CROP, metavar=('H', 'W'))
    ap.add_argument('--resize', type=int, nargs=2, default=TRAIN_SIZE, metavar=('W', 'H'))

    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--no_roi', action='store_true', help='ablation')
    ap.add_argument('--lpips_weight', type=float, default=0.1,
                    help='weight on an LPIPS term added to the L1 loss (0 = pixel loss only, '
                         'the original spec configuration).')
    ap.add_argument('--ssim_weight', type=float, default=0.0,
                    help='weight on a (1 - SSIM) term; 0 = no SSIM in the loss. '
                         'Mirrors the scorer\'s skimage SSIM (uniform 7x7, data_range=2.0).')
    ap.add_argument('--l1_weight', type=float, default=1.0,
                    help='weight on the L1 term (0 = no L1 in the loss)')
    ap.add_argument('--select_metric', default='lpips',
                    choices=['lpips', 'ssim', 'psnr'],
                    help='validation metric for best.pth selection: lpips (lower-is-better), '
                         'ssim or psnr (higher-is-better). Default matches the existing behaviour.')
    ap.add_argument('--lpips_net', default='vgg', choices=['vgg', 'alex'],
                    help='backbone for the LPIPS term. Score with the OTHER one, or a model '
                         'trained against a network flatters itself when measured by it.')
    ap.add_argument('--hard_weight', type=float, default=2.0,
                    help='sampling weight of the third of clips with the most frame '
                         'difference (1 = uniform sampling)')
    ap.add_argument('--amp', action='store_true',
                    help='bfloat16 autocast (needs an Ampere or newer GPU). Softsplat, '
                         'deformable conv and the loss stay float32.')
    ap.add_argument('--allow_partial_flow', action='store_true',
                    help='train even though some clips lack SGM flow (default: '
                         'refuse, so an unfinished preprocessing run is not '
                         'mistaken for a complete dataset)')
    ap.add_argument('--log_file', default='train_atd12k.log')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--max_nonfinite', type=int, default=20,
                    help='abort after this many non-finite losses')
    ap.add_argument('--keep_last', type=int, default=5,
                    help='epoch checkpoints to retain (0 = keep all)')
    args = ap.parse_args()

    crop = tuple(args.crop)
    if crop[0] % 8 or crop[1] % 8:
        raise SystemExit(
            f"--crop {crop} must be multiples of 8 — this is why the spec "
            f"overrides the paper's 380x380 to 384x384.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.amp and not (device == 'cuda' and torch.cuda.is_bf16_supported()):
        raise SystemExit("--amp needs a CUDA GPU with bfloat16 support (Ampere or newer)")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print("PART 3 / ATD-12K")
    print(f"  epochs={args.epochs} batch={args.batch_size} lr={args.lr} (constant) "
          f"resize={tuple(args.resize)} crop={crop} t={FIXED_T} device={device}")

    trainset = AniTripletWithSGMFlow(
        args.trainset_root, args.flow_root, resize=tuple(args.resize),
        crop_size=crop, train=True, flow_names=args.flow_names,
        use_roi=not args.no_roi, allow_partial_flow=args.allow_partial_flow)
    sampler = None
    if args.hard_weight != 1:
        scores = trainset.motion_scores(os.path.join(args.checkpoint_dir, 'motion_scores.npy'))
        weights = np.where(scores >= np.quantile(scores, 2 / 3), args.hard_weight, 1.0)
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                        num_samples=len(trainset), replacement=True)
        print(f"  hardest third by frame difference drawn {args.hard_weight}x as often")
    trainloader = DataLoader(trainset, batch_size=args.batch_size,
                             shuffle=sampler is None, sampler=sampler,
                             num_workers=args.num_workers, drop_last=True,
                             pin_memory=(device == 'cuda'),
                             persistent_workers=args.num_workers > 0)
    print(f"  {len(trainset)} training triplets")

    valloader = None
    if args.valset_root:
        valset = AniTripletWithSGMFlow(
            args.valset_root, args.val_flow_root or args.flow_root,
            resize=tuple(args.resize), crop_size=crop, train=False,
            flow_names=args.flow_names, use_roi=not args.no_roi,
            allow_partial_flow=args.allow_partial_flow)
        valloader = DataLoader(valset, batch_size=args.batch_size, shuffle=False,
                               num_workers=args.num_workers,
                               pin_memory=(device == 'cuda'))
        print(f"  {len(valset)} validation triplets")

    model, params = build_model(args, device)
    model = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    core = model.module if isinstance(model, nn.DataParallel) else model

    loss_fn = build_frame_loss(args.lpips_weight, args.lpips_net, MEAN, device,
                               ssim_weight=args.ssim_weight,
                               l1_weight=args.l1_weight)
    optimizer = optim.Adam(params, lr=args.lr)   # no weight decay, no scheduler

    nonfinite = 0
    start_epoch = 0
    best = float('inf')
    candidates = ([args.resume] if args.resume
                  else ([] if args.no_auto_resume
                        else numbered_checkpoints(args.checkpoint_dir)))
    resume_path, ckpt = load_newest_valid(candidates, device)
    if resume_path:
        core.load_state_dict(ckpt['state_dict'], strict=True)
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        best = ckpt.get('best', best)
        # Resume safety: if the checkpoint was saved with a different
        # select_metric, the stored 'best' is incomparable — reset it.
        old_metric = ckpt.get('select_metric')
        if old_metric is not None and old_metric != args.select_metric:
            print(f"  WARNING: checkpoint used select_metric='{old_metric}' "
                  f"but this run uses '{args.select_metric}'; resetting best "
                  f"to inf so the old value is not compared against a "
                  f"different metric.")
            best = float('inf')
        print(f"  resumed {resume_path}; continuing from epoch {start_epoch}")
        describe_loaded(resume_path, ckpt)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        core.flownet.eval()          # frozen, keep it out of training mode
        total_loss, n_batches = 0.0, 0
        # Counts micro-batches that actually contributed gradient. Must NOT be
        # the enumerate index: a batch skipped by the non-finite guard adds
        # nothing to the accumulation, so keying the optimizer step off `i`
        # would step on a short group and leave the tail ungrouped.
        micro = 0
        start = time.time()
        optimizer.zero_grad(set_to_none=True)

        for i, batch in enumerate(trainloader):
            I0 = batch['I0'].to(device, non_blocking=True)
            IT = batch['IT'].to(device, non_blocking=True)
            I1 = batch['I1'].to(device, non_blocking=True)
            F12i = batch['F12i'].to(device, non_blocking=True)
            F21i = batch['F21i'].to(device, non_blocking=True)
            roi = None if args.no_roi else batch['roi'].to(device, non_blocking=True)

            output = forward_model(model, I0, I1, F12i, F21i, FIXED_T, roi, args.amp)
            loss = loss_fn(output[0], IT)

            # A non-finite loss poisons every weight on backward, after which
            # training keeps reporting "success" while every checkpoint written
            # is NaN. Drop the batch; abort if it persists, which means the run
            # is diverging rather than hitting one bad sample.
            if not torch.isfinite(loss):
                nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                print("")
                print(f"  WARNING: non-finite loss, epoch {epoch} batch {i} "
                      f"({nonfinite}/{args.max_nonfinite}); batch skipped")
                if nonfinite >= args.max_nonfinite:
                    raise SystemExit(
                        f"aborting: {nonfinite} non-finite losses. The run is "
                        f"diverging -- lower --lr or inspect the data rather "
                        f"than continuing into NaN checkpoints.")
                continue

            # Scale so the accumulated gradient matches what one large batch
            # would have produced -- backward() sums, and the loss is a mean.
            # Consecutive, not cumulative: a diverging run produces a run of
            # them, whereas isolated ones scattered over Part 2's ~526k batches
            # are not grounds to abort a multi-day job.
            nonfinite = 0

            (loss / args.accum_steps).backward()
            micro += 1
            if micro == args.accum_steps:
                torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                micro = 0

            total_loss += loss.item()
            n_batches += 1
            print(f"\r  epoch {epoch} {i + 1}/{len(trainloader)} "
                  f"loss={total_loss / n_batches:.5f}", end='', flush=True)

        # A final partial accumulation group would otherwise carry its
        # gradient into the next epoch; step it out here.
        if micro:
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            micro = 0

        print()
        mins = (time.time() - start) / 60
        line = (f"Epoch {epoch} Loss: {total_loss / max(n_batches, 1):.6f} "
                f"Time: {mins:.2f} min")

        score = None
        if valloader is not None:
            val = evaluate(model, valloader, device, args)
            line += (f" | val_L1: {val['l1']:.6f} val_PSNR: {val['psnr']:.3f} dB"
                     f" val_SSIM: {val['ssim']:.4f}")
            if val['lpips'] is not None:
                line += f" val_LPIPS: {val['lpips']:.3f}"
            # Best-checkpoint selection by --select_metric.  Lower score is
            # better internally: LPIPS is already lower-is-better; SSIM and
            # PSNR are higher-is-better, so negate them.
            metric_map = {
                'lpips': val['lpips'],
                'ssim': -val['ssim'] if val['ssim'] is not None else None,
                'psnr': -val['psnr'],
            }
            score = metric_map[args.select_metric]
            if score is None:
                # Requested metric unavailable (e.g. lpips not installed).
                fallback = -val['psnr']
                print(f"  WARNING: --select_metric='{args.select_metric}' is "
                      f"unavailable; falling back to negative PSNR for "
                      f"best-checkpoint selection.")
                score = fallback

        print(line)
        with open(args.log_file, 'a') as f:
            f.write(line + '\n')

        if score is not None and score < best:
            best = score
        state = {
            'state_dict': core.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'best': best,
            'select_metric': args.select_metric,
            'args': vars(args),
        }
        atomic_save(state, os.path.join(args.checkpoint_dir, f"{epoch}.pth"), critical=False)
        if score is not None and score == best:
            atomic_save(state, os.path.join(args.checkpoint_dir, 'best.pth'), critical=False)
            print(f"  new best (epoch {epoch}) -> best.pth")
        prune_checkpoints(args.checkpoint_dir, args.keep_last)

    if device == 'cuda':
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GiB "
              f"at batch_size={args.batch_size}")
    export_path = os.path.join(args.checkpoint_dir, 'roidai_final.pth')
    export_final(export_path, core.state_dict(), phase='part3-atd12k',
                 progress={'epoch': args.epochs - 1},
                 source=resume_path or args.part2_ckpt, args=vars(args))
    print("")
    print(f"Part 3 complete -- {export_path} is the final model for "
          f"evaluation/inference.")


_EVAL_LPIPS = {}


def _eval_lpips_net(device):
    """AlexNet LPIPS for scoring, built once. AlexNet on purpose: --lpips_net trains
    against VGG by default, and a model scored by the network it trained on flatters
    itself. Returns None if the lpips package is missing, so validation still runs."""
    if 'net' not in _EVAL_LPIPS:
        try:
            import lpips as lpips_lib
            net = lpips_lib.LPIPS(net='alex', verbose=False).to(device).eval()
            for p in net.parameters():
                p.requires_grad = False
            _EVAL_LPIPS['net'] = net
        except ImportError:
            print("  (lpips not installed; validation reports L1 and PSNR only)")
            _EVAL_LPIPS['net'] = None
    return _EVAL_LPIPS['net']


@torch.no_grad()
def evaluate(model, loader, device, args):
    """Mean L1, PSNR, SSIM and LPIPS on the held-out split.

    Returns a dict with keys ``l1``, ``psnr``, ``ssim``, ``lpips``.
    LPIPS is reported x100 (the scale the published comparison table uses),
    or None when the lpips package is unavailable.
    """
    model.eval()
    net = _eval_lpips_net(device)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    lpips_total = 0.0
    l1_total, psnr_total, ssim_total, n = 0.0, 0.0, 0.0, 0
    for batch in loader:
        I0 = batch['I0'].to(device)
        IT = batch['IT'].to(device)
        I1 = batch['I1'].to(device)
        F12i = batch['F12i'].to(device)
        F21i = batch['F21i'].to(device)
        roi = None if args.no_roi else batch['roi'].to(device)
        output = forward_model(model, I0, I1, F12i, F21i, FIXED_T, roi, args.amp)
        l1_total += frame_l1_loss(output[0], IT).item()
        psnr_total += psnr(output[0], IT)
        ssim_total += ssim_metric(output[0], IT, MEAN)
        if net is not None:
            a = ((output[0] + mean).clamp(0, 1) * 2) - 1
            b = ((IT + mean).clamp(0, 1) * 2) - 1
            lpips_total += float(net(a, b).mean()) * 100
        n += 1
    model.train()
    n = max(n, 1)
    return {
        'l1': l1_total / n,
        'psnr': psnr_total / n,
        'ssim': ssim_total / n,
        'lpips': lpips_total / n if net is not None else None,
    }


if __name__ == '__main__':
    main()
