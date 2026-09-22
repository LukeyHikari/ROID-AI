"""
qvi_960.py — PART 2 of docs/training_pipeline.md: QVI-960 training.

Trains the synthesis path (``feat_ext`` + ``synnet``) on real video triplets
while the flow network stays frozen at what Part 1 produced.

    load rfr_stage_c.pth -> model.flownet (strict=False)
    warm-start ai_feat + synnet from AnimeInterp (option 3)
    freeze flownet
    for 200 epochs:  output = model(I0, I1, None, None, t);  L1 + 0.1 LPIPS

Option 3 changes (see models/ROIDAI.py): the synthesis path starts from
AnimeInterp's feature extractor and GridNet (``--animeinterp_ckpt``, pass ''
to start from random), the loss adds 0.1 x LPIPS(vgg) (``--lpips_weight 0``
for L1 only), gradients are clipped to ``GRAD_CLIP``, and the best epoch by
validation PSNR is kept as ``best.pth``. Frames are resized to 640x360, the
spec's 16:9 size; the first run passed 640x400, which stretched every frame
vertically by 11 percent.

Two details the spec calls out explicitly, both of them easy to get wrong:

**Freezing.** ``model.flownet.requires_grad = False`` — assignment on the module
object — does nothing at all. ``nn.Module`` has no ``requires_grad`` attribute to
intercept, so that line just adds a stray Python attribute and every flownet
parameter keeps training. The reference script this replaces had exactly that
bug. Freezing means iterating ``.parameters()``. On top of that the flownet is
excluded from the optimizer by construction rather than relying on
``requires_grad`` alone — sufficient on its own, but the explicit exclusion also
avoids allocating optimizer state for parameters that will never move.

**No SGM.** Part 2 passes ``F12i=None, F21i=None``. The precomputed SGM flow
only enters in Part 3.

``t`` is variable this phase — QVI-960 ships 7 intermediate frames between
``frame1`` and ``frame2``, giving ``t`` in {0.125, ..., 0.875}, unlike ATD-12K's
fixed true-middle frame. See ``QVI960``'s docstring for the clip layout.

Status
------
``models/ROIDAI.py`` is the wrapper on any branch, and PIPELINE.md marks
Stages 12-15 (flow scaling, splatting orchestration, GridNet, Laplacian blend)
unimplemented. **This script cannot run until that wrapper exists.** It is
written against the module tree the spec fixes:

    ROIDAI(nn.Module)
      .flownet  : RFR(args)                      # frozen this phase
      .feat_ext : FeatureExtractor()             # trained
      .fwarp    : ForwardWarp('summation')
      .synnet   : GridNet(6, 64, 128, 96*2, 3)   # trained
      .forward(I0, I1, F12i, F21i, t, roi_texture_map=None)
          -> sequence whose [0] is the RGB output

Usage
-----
    python train/qvi_960.py --trainset_root datasets/QVI-960 \\
        --rfr_ckpt checkpoints/RFR/rfr_stage_c.pth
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
from torch.utils.data import DataLoader, Dataset

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.augmentor import TripletAugmentor, to_image_tensor    # noqa: E402
from train.checkpoint import (atomic_save, describe_loaded,      # noqa: E402
                              export_final, extract_state,
                              load_newest_valid, numbered_checkpoints,
                              prune_checkpoints)
from train.losses import build_frame_loss, frame_l1_loss, psnr  # noqa: E402
from train.roi_texture import roi_map_from_pair                  # noqa: E402

# docs/training_pipeline.md, Part 2 table [LOCKED]
MEAN = [0.429, 0.431, 0.397]
STD = [1.0, 1.0, 1.0]
EPOCHS = 200
INIT_LR = 1e-4
MILESTONES = [100, 150]      # not [45, 90] — the reference script's values
LR_GAMMA = 0.1
TRAIN_SIZE = (640, 360)      # (W, H)
TRAIN_CROP = (352, 352)      # (H, W)
GRAD_CLIP = 1.0              # max total grad norm per step, as in Part 3
BATCH_SIZE = 4               # reference value; a CLI parameter, not a constant

IMAGE_EXTS = ('*.png', '*.jpg', '*.jpeg', '*.bmp')


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------

class QVI960(Dataset):
    """QVI-960 triplets, extracted from QVI's 4-input/7-target clip layout.

    Every clip directory holds QVI's original quadratic-scheme files::

        frame0.jpg  frame1.jpg  frame2.jpg  frame3.jpg    # 4 keyframes
        framet1.jpg ... framet7.jpg                       # 7 intermediates

    QVI's convention is that ``framet1..framet7`` lie *between* ``frame1`` and
    ``frame2``; ``frame0`` and ``frame3`` are the extra context its quadratic
    model consumes. This architecture is 2-frame-in/1-frame-out, so a sample is
    ``(frame1, framet_i, frame2)`` with ``t = i / 8``, and frame0/frame3 are
    ignored -- which is exactly what docs/training_pipeline.md means by "Do NOT
    implement QVI's original 4-input/7-target quadratic scheme".

    Each clip offers 7 possible targets at ``t`` in {0.125, ..., 0.875} -- the
    "variable t" Part 2 requires, taken from the data rather than synthesised
    by resampling a frame sequence. **One sample per clip**: the target is
    drawn at random per access in train mode, so an epoch is one pass over the
    clips. See the note in ``__init__`` for why that matters (it is a ~7x
    difference in total training cost).

    An earlier version of this class globbed ``*.jpg`` and sampled triplets by
    frame *gap*, assuming each clip was a flat temporal sequence. Sorted order
    puts ``framet1..framet7`` after ``frame3``, so that produced triplets like
    ``(frame3, ?, framet2)`` -- frames that are not consecutive and not even in
    temporal order. It would have trained on incoherent motion without erroring.
    """

    BRACKET = ('frame1', 'frame2')      # the pair the targets sit between
    N_TARGETS = 7                       # framet1..framet7
    EXT = '.jpg'

    def __init__(self, root, resize=TRAIN_SIZE, crop_size=TRAIN_CROP,
                 train=True, use_roi=True):
        self.root = root
        self.train = train
        self.use_roi = use_roi
        self.augmentor = TripletAugmentor(resize=resize, crop_size=crop_size,
                                          train=train)

        clip_dirs = sorted(d for d in glob.glob(os.path.join(root, '*'))
                           if os.path.isdir(d))
        if not clip_dirs:
            raise SystemExit(
                f"no clip directories under {root}. QVI-960 is expected as one "
                f"directory per clip; pass --trainset_root pointing at the "
                f"parent of those directories.")

        # ONE SAMPLE PER CLIP, not per (clip, target). Which of the 7 targets
        # is used is drawn per __getitem__ in train mode, so an epoch is one
        # pass over the clips -- 10,518 samples, not 73,626.
        #
        # This is a cost decision, and a large one. Enumerating all 7 targets
        # makes an epoch 7x longer, and the spec's 200 epochs with MultiStepLR
        # milestones at 100/150 are AnimeInterp's numbers, written against
        # their loader. Reading them against a 7x epoch turns Part 2 from
        # ~2.1M into ~14.7M samples -- an estimated 500 GPU-hours instead of
        # 71 on an A100. All 7 targets are still seen, spread across the 200
        # epochs rather than every epoch, and `t` stays variable as Part 2
        # requires.
        #
        # Clips missing the bracket pair or all targets are skipped rather
        # than failing the run -- a partially-extracted dataset is a normal
        # state to be in.
        self.samples = []
        incomplete = 0
        for d in clip_dirs:
            i0 = os.path.join(d, self.BRACKET[0] + self.EXT)
            i1 = os.path.join(d, self.BRACKET[1] + self.EXT)
            if not (os.path.exists(i0) and os.path.exists(i1)):
                incomplete += 1
                continue
            # 7 intermediates over 8 equal intervals -> t = i/8.
            targets = [(os.path.join(d, f'framet{i}{self.EXT}'),
                        i / (self.N_TARGETS + 1))
                       for i in range(1, self.N_TARGETS + 1)
                       if os.path.exists(os.path.join(d, f'framet{i}{self.EXT}'))]
            if targets:
                self.samples.append((i0, i1, targets))
            else:
                incomplete += 1

        if incomplete:
            print(f"  WARNING: {incomplete} clips skipped -- missing "
                  f"{self.BRACKET[0]}/{self.BRACKET[1]}{self.EXT} or all targets")
        if not self.samples:
            raise SystemExit(
                f"no usable triplets under {root}. Expected each clip to hold "
                f"{self.BRACKET[0]}{self.EXT}, {self.BRACKET[1]}{self.EXT} and "
                f"framet1..framet{self.N_TARGETS}{self.EXT}.")

        self.n_clips = len(self.samples)
        self.n_triplets = sum(len(s[2]) for s in self.samples)

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _read_rgb(path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"could not read {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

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
        p0, p1, targets = self.samples[index]
        # Random target in train mode -- over 200 epochs every target is drawn
        # many times, and `t` varies within and across epochs. Validation takes
        # the middle target so the metric is deterministic across epochs.
        pt, t = (random.choice(targets) if self.train
                 else targets[len(targets) // 2])
        triplet = [self._read_rgb(p0), self._read_rgb(pt), self._read_rgb(p1)]

        # t travels with the triplet: a sequence reversal maps it to 1 - t.
        # The ROI map is built inside the augmentor, on the resized frame and
        # before the crop, then cropped/flipped with the images -- see
        # TripletAugmentor.__call__'s roi_fn note for why the ordering matters.
        triplet, t, _, _, roi = self.augmentor(
            triplet, t=t, roi_fn=roi_map_from_pair if self.use_roi else None)

        roi = (torch.from_numpy(roi) if roi is not None
               else torch.zeros(1, *triplet[0].shape[:2], dtype=torch.float32))

        return {
            'I0': to_image_tensor(triplet[0], MEAN, STD),
            'IT': to_image_tensor(triplet[1], MEAN, STD),
            'I1': to_image_tensor(triplet[2], MEAN, STD),
            't': torch.tensor(t, dtype=torch.float32),
            'roi': roi,
        }


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def build_model(args, device):
    """Instantiate ROIDAI, load Part 1's RFR, freeze the flow network."""
    try:
        from models.ROIDAI import ROIDAI
    except ImportError as exc:
        raise SystemExit(
            "models/ROIDAI.py could not be imported, so Part 2 cannot run:\n"
            f"    {exc}\n"
            "It needs Stages 12-15 (flow scaling, splatting orchestration, "
            "GridNet, Laplacian blend), which PIPELINE.md marks unimplemented; "
            "models/synthesis/ currently lives only on branch "
            "upstream/feat/synthesis-module. See this file's docstring for the "
            "module tree and forward signature this trainer expects."
        ) from exc

    model = ROIDAI(path=None).to(device)

    # Part 1's output holds the RFR and its nested FPN only — feat_ext and
    # synnet keys do not exist in it, hence strict=False here and strict=True
    # everywhere else.
    if args.rfr_ckpt:
        ckpt = torch.load(args.rfr_ckpt, map_location=device, weights_only=False)
        state = extract_state(ckpt)
        describe_loaded(args.rfr_ckpt, ckpt)
        result = model.flownet.load_state_dict(state, strict=False)
        print(f"  loaded {args.rfr_ckpt} into flownet")
        if result.missing_keys:
            print(f"    missing keys ({len(result.missing_keys)}): "
                  f"{result.missing_keys[:5]}{' ...' if len(result.missing_keys) > 5 else ''}")
        if result.unexpected_keys:
            print(f"    unexpected keys ({len(result.unexpected_keys)}): "
                  f"{result.unexpected_keys[:5]}{' ...' if len(result.unexpected_keys) > 5 else ''}")
    else:
        print("  WARNING: --rfr_ckpt not given; flownet starts from random "
              "weights and is then frozen, which trains synthesis against noise.")

    if args.animeinterp_ckpt:
        from train.warmstart import load_animeinterp_synthesis
        load_animeinterp_synthesis(model, args.animeinterp_ckpt)
    else:
        print("  WARNING: --animeinterp_ckpt '' -- synthesis starts from random weights.")

    # Freeze by iterating parameters — see the module docstring on why setting
    # the attribute on the module does nothing. Recursive, so the nested FPN and
    # its VGG-19 are covered.
    frozen = 0
    for p in model.flownet.parameters():
        p.requires_grad = False
        frozen += p.numel()
    model.flownet.eval()

    # And excluded from the optimizer outright, not merely left with
    # requires_grad=False.
    trainable = [p for n, p in model.named_parameters()
                 if not n.startswith('flownet.') and p.requires_grad]
    leaked = [n for n, p in model.named_parameters()
              if n.startswith('flownet.') and p.requires_grad]
    if leaked:
        raise SystemExit(f"flownet parameters still require grad: {leaked[:5]}")

    print(f"  frozen flownet parameters:  {frozen:,}")
    print(f"  trainable parameters:       {sum(p.numel() for p in trainable):,}")
    return model, trainable


def forward_model(model, I0, I1, t, roi, amp=False):
    """One forward pass. ``F12i``/``F21i`` are None — Part 2 uses no SGM flow.
    ``amp`` runs it under bfloat16 autocast; the output comes back float32.

    The Gabor ROI map is computed in the dataloader and passed in, rather than
    being derived inside the model from I0/I1. Three reasons, in order of weight:

    1. **It matches inference.** PIPELINE.md makes the Gabor map Stage 8 — its
       own pipeline stage, listed as an *input* to Stage 9. So the inference path
       already computes it outside the model. Training computing it somewhere
       else would make the two paths disagree about the one thing this
       architecture is making a claim about.
    2. The Gabor bank is CPU-only cv2. In the loader it runs across
       ``--num_workers`` overlapped with GPU compute; inside ``forward`` it would
       be a GPU->CPU->GPU round trip on the critical path, once per batch.
    3. Parts 2 and 3 hand the model *normalised* images. An in-model Gabor would
       have to un-normalise them first to recover the raw texture energy it is
       defined over — a silent-corruption trap with no upside.

    This was an open question while the spec gave the wrapper no parameter to
    receive the map through; it is settled, and the spec's signature now carries
    ``roi_texture_map``.
    """
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        out = model(I0, I1, None, None, t, roi_texture_map=roi)
    return (out[0].float(),) + tuple(out[1:])


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trainset_root', required=True,
                    help='QVI-960 root — one directory per clip')
    ap.add_argument('--valset_root', default=None,
                    help='optional held-out clips for L1/PSNR logging')
    ap.add_argument('--rfr_ckpt', default='checkpoints/RFR/rfr_stage_c.pth',
                    help="Part 1 output; loaded into flownet with strict=False")
    ap.add_argument('--animeinterp_ckpt', default='checkpoints/anime_interp_full.ckpt',
                    help="warm-starts ai_feat and synnet (option 3); '' for random init")
    ap.add_argument('--lpips_weight', type=float, default=0.1,
                    help='weight on an LPIPS term added to the L1 loss (0 = L1 only)')
    ap.add_argument('--lpips_net', default='vgg', choices=['vgg', 'alex'])
    ap.add_argument('--amp', action='store_true',
                    help='bfloat16 autocast (needs an Ampere or newer GPU)')
    ap.add_argument('--checkpoint_dir', default='checkpoints/QVI960')
    ap.add_argument('--resume', default=None,
                    help='checkpoint to resume from (default: latest in --checkpoint_dir)')
    ap.add_argument('--no_auto_resume', action='store_true')

    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--batch_size', type=int, default=BATCH_SIZE,
                    help='spec value 4; adjust to actual GPU capacity')
    ap.add_argument('--accum_steps', type=int, default=1,
                    help='gradient accumulation; effective batch = '
                         'batch_size x this. Use to hold the spec effective '
                         'batch when VRAM forces a smaller micro-batch, '
                         'rather than silently training at a different one.')
    ap.add_argument('--lr', type=float, default=INIT_LR)
    ap.add_argument('--milestones', type=int, nargs='+', default=MILESTONES)
    ap.add_argument('--crop', type=int, nargs=2, default=TRAIN_CROP, metavar=('H', 'W'))
    ap.add_argument('--resize', type=int, nargs=2, default=TRAIN_SIZE, metavar=('W', 'H'))

    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--no_roi', action='store_true', help='ablation')
    ap.add_argument('--log_file', default='train_qvi960.log')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--max_nonfinite', type=int, default=20,
                    help='abort after this many non-finite losses')
    ap.add_argument('--keep_last', type=int, default=5,
                    help='epoch checkpoints to retain (0 = keep all)')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.amp and not (device == 'cuda' and torch.cuda.is_bf16_supported()):
        raise SystemExit("--amp needs a CUDA GPU with bfloat16 support (Ampere or newer)")
    if abs(args.resize[0] / args.resize[1] - 16 / 9) > 0.02:
        print(f"  WARNING: --resize {tuple(args.resize)} is not 16:9; QVI-960 is 1920x1080, "
              f"so frames will be stretched.")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print("PART 2 / QVI-960")
    print(f"  epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
          f"milestones={args.milestones} resize={tuple(args.resize)} "
          f"crop={tuple(args.crop)} device={device}")

    trainset = QVI960(args.trainset_root, resize=tuple(args.resize),
                      crop_size=tuple(args.crop), train=True,
                      use_roi=not args.no_roi)
    trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True,
                             num_workers=args.num_workers, drop_last=True,
                             pin_memory=(device == 'cuda'),
                             persistent_workers=args.num_workers > 0)
    print(f"  {len(trainset)} samples/epoch from {trainset.n_clips} clips "
          f"({trainset.n_triplets} distinct triplets, 1 drawn per clip per epoch)")

    valloader = None
    if args.valset_root:
        valset = QVI960(args.valset_root, resize=tuple(args.resize),
                        crop_size=tuple(args.crop), train=False,
                        use_roi=not args.no_roi)
        valloader = DataLoader(valset, batch_size=args.batch_size, shuffle=False,
                               num_workers=args.num_workers,
                               pin_memory=(device == 'cuda'))
        print(f"  {len(valset)} validation triplets")

    model, trainable = build_model(args, device)
    model = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    core = model.module if isinstance(model, nn.DataParallel) else model

    loss_fn = build_frame_loss(args.lpips_weight, args.lpips_net, MEAN, device)
    optimizer = optim.Adam(trainable, lr=args.lr)     # no weight decay, per spec
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones,
                                               gamma=LR_GAMMA)

    nonfinite = 0
    start_epoch = 0
    best = float('-inf')
    candidates = ([args.resume] if args.resume
                  else ([] if args.no_auto_resume
                        else numbered_checkpoints(args.checkpoint_dir)))
    resume_path, ckpt = load_newest_valid(candidates, device)
    if resume_path:
        core.load_state_dict(ckpt['state_dict'], strict=True)
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best = ckpt.get('best', best)
        print(f"  resumed {resume_path}; continuing from epoch {start_epoch}")
        describe_loaded(resume_path, ckpt)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        core.flownet.eval()          # frozen — keep it out of training mode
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
            roi = None if args.no_roi else batch['roi'].to(device, non_blocking=True)
            # (N, 1, 1, 1) so it broadcasts against feature maps.
            t = batch['t'].view(-1, 1, 1, 1).float().to(device, non_blocking=True)

            output = forward_model(model, I0, I1, t, roi, args.amp)
            loss = loss_fn(output[0], IT)         # no sequence loss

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
                torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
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
            torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            micro = 0

        print()
        mins = (time.time() - start) / 60
        line = (f"Epoch {epoch} Loss: {total_loss / max(n_batches, 1):.6f} "
                f"Time: {mins:.2f} min")

        val_psnr = None
        if valloader is not None:
            val_l1, val_psnr = evaluate(model, valloader, device, args)
            line += f" | val_L1: {val_l1:.6f} val_PSNR: {val_psnr:.3f} dB"
            best = max(best, val_psnr)

        print(line)
        with open(args.log_file, 'a') as f:
            f.write(line + '\n')

        # Per-epoch, after the epoch — MultiStepLR counts epochs, not steps.
        scheduler.step()

        state = {
            'state_dict': core.state_dict(),   # every submodule, one file
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'epoch': epoch,
            'best': best,
            'args': vars(args),
        }
        atomic_save(state, os.path.join(args.checkpoint_dir, f"{epoch}.pth"), critical=False)
        if val_psnr is not None and val_psnr == best:
            atomic_save(state, os.path.join(args.checkpoint_dir, 'best.pth'), critical=False)
            print(f"  new best (epoch {epoch}) -> best.pth")
        prune_checkpoints(args.checkpoint_dir, args.keep_last)

    if device == 'cuda':
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GiB "
              f"at batch_size={args.batch_size}")
    export_path = os.path.join(args.checkpoint_dir, 'roidai_part2.pth')
    export_final(export_path, core.state_dict(), phase='part2-qvi960',
                 progress={'epoch': args.epochs - 1},
                 source=resume_path or args.rfr_ckpt, args=vars(args))
    print("")
    print("Part 2 complete. Hand roidai_part2.pth to Part 3:")
    print(f"    python train/atd_12k.py --trainset_root <ATD train_10k> \\")
    print(f"        --flow_root <SGM flows> --part2_ckpt {export_path}")


@torch.no_grad()
def evaluate(model, loader, device, args):
    """Mean L1 and PSNR on the held-out split."""
    model.eval()
    l1_total, psnr_total, n = 0.0, 0.0, 0
    for batch in loader:
        I0 = batch['I0'].to(device)
        IT = batch['IT'].to(device)
        I1 = batch['I1'].to(device)
        roi = None if args.no_roi else batch['roi'].to(device)
        t = batch['t'].view(-1, 1, 1, 1).float().to(device)
        output = forward_model(model, I0, I1, t, roi, args.amp)
        l1_total += frame_l1_loss(output[0], IT).item()
        psnr_total += psnr(output[0], IT)
        n += 1
    model.train()
    return l1_total / max(n, 1), psnr_total / max(n, 1)


if __name__ == '__main__':
    main()
