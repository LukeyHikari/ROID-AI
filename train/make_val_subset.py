"""
make_val_subset.py -- carve a small validation split out of the ATD-12K test set.

Parts 2 and 3 can validate every epoch, but only if the validation clips and their
precomputed SGM flow are present on the training machine. The full test split is
2,000 clips whose float64 flow files run to tens of gigabytes, which is a slow
upload and a slow validation pass. This takes every Nth clip instead and casts the
flow to float32 on the way out -- the trainer casts to float32 on load anyway, so
this halves the bytes without changing a single value.

    python train/make_val_subset.py \
        --frames_root datasets/ATD-12K/test_2k_540p \
        --flow_root   datasets/ATD-12K/test_2k_sgmfpn_pre_calc \
        --out_frames  datasets/ATD-12K/val_200 \
        --out_flows   datasets/ATD-12K/val_200_sgm_flows

Then point Part 3 at it:

    --valset_root datasets/ATD-12K/val_200 --val_flow_root datasets/ATD-12K/val_200_sgm_flows

Clips whose flow files are missing are skipped with a warning rather than copied,
since a clip without flow is dropped by the dataloader anyway.

That split comes from the TEST set, so it is only for watching training. It must
not pick checkpoints (``best.pth``). For that, use ``--holdout N``, which MOVES N
clips out of a TRAINING root so they are no longer trained on:

    python train/make_val_subset.py --holdout 200 \
        --frames_root datasets/QVI-960 --out_frames datasets/QVI-960_val
    python train/make_val_subset.py --holdout 200 \
        --frames_root datasets/ATD-12K/train_10k --out_frames datasets/ATD-12K/train_val

The clips are taken as 10 contiguous blocks spread over the sorted clip list, so
whole scenes are held out rather than single clips whose neighbours (near-duplicate
frames of the same shot) stay in training. Folder names that are all digits (QVI-960)
sort numerically. Only frames move: Part 3 finds the held-out clips' SGM flow in the
training flow root, since ``--val_flow_root`` defaults to ``--flow_root``. To undo,
move the folders back.
"""

import argparse
import os
import shutil

import numpy as np

FLOW_NAMES = ('sgm_flow13.npy', 'sgm_flow31.npy')
IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames_root', default='datasets/ATD-12K/test_2k_540p')
    ap.add_argument('--flow_root', default='datasets/ATD-12K/test_2k_sgmfpn_pre_calc')
    ap.add_argument('--out_frames', default='datasets/ATD-12K/val_200')
    ap.add_argument('--out_flows', default='datasets/ATD-12K/val_200_sgm_flows')
    ap.add_argument('--every', type=int, default=10,
                    help='take every Nth clip (default 10, i.e. 200 of 2,000)')
    ap.add_argument('--flow_names', nargs=2, default=list(FLOW_NAMES), metavar=('F13', 'F31'))
    ap.add_argument('--keep_float64', action='store_true',
                    help='copy flow files as they are instead of casting to float32')
    ap.add_argument('--holdout', type=int, default=0,
                    help='MOVE this many clips out of a training --frames_root into '
                         '--out_frames, in 10 contiguous blocks (see the docstring)')
    args = ap.parse_args()

    if args.holdout:
        holdout(args)
        return

    clips = sorted(d for d in os.listdir(args.frames_root)
                   if os.path.isdir(os.path.join(args.frames_root, d)))[::args.every]
    if not clips:
        raise SystemExit(f"no clip directories under {args.frames_root}")

    copied, skipped, bytes_out = 0, 0, 0
    for clip in clips:
        src_flow = os.path.join(args.flow_root, clip)
        flows = [os.path.join(src_flow, n) for n in args.flow_names]
        if not all(os.path.exists(f) for f in flows):
            print(f"  skipping {clip}: no flow files under {src_flow}")
            skipped += 1
            continue

        dst_frames = os.path.join(args.out_frames, clip)
        dst_flows = os.path.join(args.out_flows, clip)
        os.makedirs(dst_frames, exist_ok=True)
        os.makedirs(dst_flows, exist_ok=True)

        for name in sorted(os.listdir(os.path.join(args.frames_root, clip))):
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                dst = os.path.join(dst_frames, name)
                shutil.copyfile(os.path.join(args.frames_root, clip, name), dst)
                bytes_out += os.path.getsize(dst)

        for src, name in zip(flows, args.flow_names):
            dst = os.path.join(dst_flows, name)
            if args.keep_float64:
                shutil.copyfile(src, dst)
            else:
                np.save(dst, np.load(src).astype(np.float32))
            bytes_out += os.path.getsize(dst)
        copied += 1

    print(f"\n{copied} clips written ({skipped} skipped), {bytes_out / 1024 ** 3:.2f} GiB total")
    print(f"  frames: {args.out_frames}")
    print(f"  flow:   {args.out_flows}")
    print("\nUpload both folders, then add to the Part 3 command:")
    print(f"  --valset_root {args.out_frames} --val_flow_root {args.out_flows}")


def holdout(args, blocks=10):
    names = [d for d in os.listdir(args.frames_root)
             if os.path.isdir(os.path.join(args.frames_root, d))]
    names.sort(key=lambda d: (0, int(d), '') if d.isdigit() else (1, 0, d))
    if len(names) < 2 * args.holdout:
        raise SystemExit(f"only {len(names)} clips under {args.frames_root}; "
                         f"refusing to hold out {args.holdout}")
    if os.path.isdir(args.out_frames) and os.listdir(args.out_frames):
        raise SystemExit(f"{args.out_frames} is not empty; a split already exists there")

    per_block, stride = args.holdout // blocks, len(names) // blocks
    picked = [names[b * stride + i] for b in range(blocks) for i in range(per_block)]
    os.makedirs(args.out_frames, exist_ok=True)
    for clip in picked:
        shutil.move(os.path.join(args.frames_root, clip), os.path.join(args.out_frames, clip))

    print(f"moved {len(picked)} of {len(names)} clips from {args.frames_root} "
          f"to {args.out_frames} ({blocks} blocks of {per_block})")
    print(f"  {len(names) - len(picked)} clips left for training")
    print(f"\nValidate with --valset_root {args.out_frames}")


if __name__ == '__main__':
    main()
