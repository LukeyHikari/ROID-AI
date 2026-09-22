"""
warmstart.py -- build a Part 1 starting checkpoint from AnimeInterp's released weights.

Part 1 Stage A nominally starts from random init. That costs 120k steps to
train a recurrent refinement stack this repo did not modify: `update.py` is
vendored *byte-identical* from AnimeInterp, so its trained weights are directly
loadable. This script copies them in and leaves everything genuinely new at its
random initialization, writing a checkpoint that `train/raft.py --restore_ckpt`
consumes with no changes:

    python train/warmstart.py --animeinterp checkpoints/anime_interp_full.ckpt
    python train/raft.py --stage A --chairs_root datasets/FlyingChairs \\
        --restore_ckpt checkpoints/RFR/rfr_warmstart.pth

What transfers, and why
-----------------------
`update_block` (30 tensors, 3.12M params) -- FULL transfer. It never sees a
feature map: it reads the correlation volume, whose width is
`corr_levels * (2*corr_radius + 1)^2 = 324` regardless of feature channels
(the feature width is consumed inside `CorrBlock`'s matmul and never
resurfaces). The context split is `[128, 128]` in both, since AnimeInterp's
`fnet` emits 256ch and FPN p4 is also 256ch. So every tensor entering
`update_block` has the shape it had in baseline.

`attention2` (ErrorAttention) -- PARTIAL. Widened 6 -> 7 input channels for the
ROI map, so `conv1.weight` and `conv3.weight` differ. The ROI channel is
appended LAST at both concat sites -- `cat([im18, error21, flow, roi])` and
`cat([conv2(x), x1])` -- so baseline's channels align with ours at the front
and are copied there; the ROI slice keeps its init. The other 6 tensors
transfer whole.

`fnet` (32 tensors) -- DROPPED. Replaced by `vgg` + `fpn`; no counterpart.

`fpn`, `roi_scale`, `roi_bias`, `roi_conv` -- NEW, random init. These are the
thesis contributions and are what Stage A exists to train.

`vgg` -- untouched. Already ImageNet-pretrained via torchvision.

The checkpoint's `feat_ext` and `synnet` are ignored by this Part 1 script.
They are loaded into the synthesis path at the start of Part 2 by
`load_animeinterp_synthesis` below (option 3).

Caveat worth stating: shape compatibility is not semantic compatibility. These
weights were trained against correlation volumes built from `BasicEncoder`
features; ours come from VGG-derived FPN features. They are a strong
initialization, not a drop-in -- Stage A is the adaptation step that closes
that gap.
"""

import argparse
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from models.fpn_rfr import FPNRFR                # noqa: E402
from train.raft import RFRArgs                   # noqa: E402


def extract_flownet(ckpt):
    """Pull the flownet sub-state-dict out of an AnimeInterp checkpoint.

    Handles the DataParallel `module.` prefix and the two container layouts
    seen in the wild (`model_state_dict` and a bare state_dict).
    """
    state = ckpt
    for key in ('model_state_dict', 'state_dict', 'model'):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
            break

    out = {}
    for k, v in state.items():
        name = k[len('module.'):] if k.startswith('module.') else k
        if name.startswith('flownet.'):
            out[name[len('flownet.'):]] = v
    if not out:
        raise SystemExit(
            "no 'flownet.*' keys found in that checkpoint. Expected an "
            "AnimeInterp model checkpoint containing flownet/feat_ext/synnet."
        )
    return out


def merge(theirs, ours):
    """Copy what transfers into a fresh state_dict. Returns (merged, report)."""
    merged = {k: v.clone() for k, v in ours.items()}
    full, partial, skipped = [], [], []

    for k, tv in theirs.items():
        if k not in merged:
            skipped.append((k, 'no counterpart (replaced by vgg+fpn)'))
            continue
        ov = merged[k]
        if ov.shape == tv.shape:
            merged[k] = tv.clone()
            full.append(k)
            continue
        # Shape differs only where the ROI channel widened the input. Both
        # concat sites append ROI last, so their channels map onto the front
        # of ours along dim 1; anything beyond keeps its initialization.
        if ov.dim() == tv.dim() and ov.shape[0] == tv.shape[0] and \
                ov.shape[1] > tv.shape[1] and ov.shape[2:] == tv.shape[2:]:
            merged[k][:, :tv.shape[1]] = tv.clone()
            partial.append((k, tuple(tv.shape), tuple(ov.shape)))
        else:
            skipped.append((k, f'unmappable {tuple(tv.shape)} -> {tuple(ov.shape)}'))

    untouched = [k for k in ours if k not in theirs]
    return merged, (full, partial, skipped, untouched)


def load_animeinterp_synthesis(model, path='checkpoints/anime_interp_full.ckpt'):
    """Warm-start ROIDAI's synthesis path (option 3) from AnimeInterp's weights.

    Copies `feat_ext` into `model.ai_feat` by key, and `synnet` into
    `model.synnet` block by block: within each block the non-DCN-control
    tensors line up in order and shape with AnimeInterp's plain convs (the
    layout the warm-start test verified). DCN offset/mask predictors and ROI
    gates keep their neutral init. The GridNet head takes 8 input channels
    against AnimeInterp's 6; the 2 extra hole-mask channels stay at zero.

    Everything else (flownet, feat_ext, fpn_proj, fpn_to_rgb, gates) is left as
    it is, so call this after loading the Part 1 flownet.
    """
    state = torch.load(path, map_location='cpu', weights_only=False)
    state = state.get('model_state_dict', state)
    ai = {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}

    model.ai_feat.load_state_dict(
        {k[len('feat_ext.'):]: v for k, v in ai.items() if k.startswith('feat_ext.')}, strict=True)

    ours = model.synnet.state_dict()
    blocks = {}
    for k in ours:
        if 'offset_mask_predictor' not in k and 'roi_gate' not in k:
            blocks.setdefault(k.split('.')[0], []).append(k)
    new = dict(ours)
    n = 0
    for blk, keys in blocks.items():
        theirs = [k for k in ai if k.startswith(f'synnet.{blk}.')]
        if len(theirs) != len(keys):
            raise SystemExit(f"GridNet block {blk}: {len(keys)} tensors here, "
                             f"{len(theirs)} in {path}")
        for ko, ka in zip(keys, theirs):
            src, dst = ai[ka], ours[ko]
            if src.shape == dst.shape:
                new[ko] = src.clone()
            elif src.dim() == 4 and src.shape[0] == dst.shape[0] and src.shape[1] < dst.shape[1]:
                new[ko] = torch.zeros_like(dst)
                new[ko][:, :src.shape[1]] = src     # extra input channels stay 0
            else:
                raise SystemExit(f"{ko} {tuple(dst.shape)} vs {ka} {tuple(src.shape)}")
            n += 1
    model.synnet.load_state_dict(new, strict=True)
    print(f"  warm start: ai_feat and {n} GridNet tensors from {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--animeinterp', default='checkpoints/anime_interp_full.ckpt',
                    help="AnimeInterp's released checkpoint")
    ap.add_argument('--out', default='checkpoints/RFR/rfr_warmstart.pth')
    ap.add_argument('--seed', type=int, default=1234,
                    help='seeds the random init of the NEW parts (fpn, roi_*), '
                         'so the starting point is reproducible')
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    ckpt = torch.load(args.animeinterp, map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict) and isinstance(ckpt.get('Detail'), str):
        print(f"source: {args.animeinterp}  ({ckpt['Detail']})")
    theirs = extract_flownet(ckpt)

    model = FPNRFR(RFRArgs())
    merged, (full, partial, skipped, untouched) = merge(theirs, model.state_dict())

    # strict=True: the merged dict is a complete state_dict for this module, so
    # any mismatch here is a real problem rather than an expected gap.
    model.load_state_dict(merged, strict=True)

    def total(keys):
        return sum(merged[k].numel() for k in keys if k in merged)

    print(f"\ntransferred in full   : {len(full):>3} tensors  {total(full):>11,} params")
    for k, ts, os_ in partial:
        print(f"transferred partially : {k}  {ts} -> {os_}  "
              f"(front {ts[1]} of {os_[1]} channels; rest keeps init)")
    # `vgg` is in `untouched` but is NOT random -- SharedVgg19 loads
    # ImageNet weights in its constructor and freezes them. Reporting it as
    # "random init" would misstate the starting point.
    vgg = [u for u in untouched if u.startswith('vgg.')]
    rand = [u for u in untouched if not u.startswith('vgg.')]
    print(f"already pretrained    : {len(vgg):>3} tensors  {total(vgg):>11,} params"
          f"   (vgg -- ImageNet, frozen)")
    print(f"left at random init   : {len(rand):>3} tensors  {total(rand):>11,} params"
          f"   <- what Stage A trains")
    for k in sorted({u.split('.')[0] for u in rand}):
        n = sum(merged[x].numel() for x in rand if x.split('.')[0] == k)
        print(f"    {k:<14}{n:>11,}")
    print(f"ignored from source   : {len(skipped):>3} tensors")
    for k, why in skipped[:3]:
        print(f"    {k}  --  {why}")
    if len(skipped) > 3:
        print(f"    ... and {len(skipped) - 3} more")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    # Same container shape train/raft.py's save() writes, so --restore_ckpt
    # reads it without special-casing.
    torch.save({
        'model': merged,
        'step': 0,
        'stage': 'warmstart',
        'stage_name': 'animeinterp-warmstart',
        'source': os.path.abspath(args.animeinterp),
    }, args.out)
    print(f"\nwrote {args.out}")
    print("Stage A still runs the full 120k steps: the FPN starts random, and "
          "OneCycleLR is parameterised by the step count, so shortening it "
          "changes the whole LR curve rather than just the duration.")


if __name__ == '__main__':
    main()
