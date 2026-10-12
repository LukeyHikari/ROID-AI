"""
flow_figures.py -- AnimeInterp-style flow visualisations for ATD-12K test clips.

Per clip, writes full-size images plus one labelled overview:
frame 0, frame 1, SGM coarse flow, ROID-AI refined flow, generated frame, ground truth.
Both flows share one colour scale so their strengths can be compared directly.

    python flow_figures.py --clips Disney_v4_10_007614_s2 Japan_v2_1_101093_s2
    python flow_figures.py --count 4 --level hard
"""

import argparse
import json
import os

import cv2
import numpy as np
import torch

from models.ROIDAI import ROIDAI
from train.atd_12k import AniTripletWithSGMFlow, FIXED_T, MEAN, TRAIN_SIZE
from train.checkpoint import extract_state
from utils.visual_flow import flow_compute_color

LEVELS = {'easy': 0, 'mid': 1, 'hard': 2}


def to_bgr(t):
    """Mean-subtracted (1, 3, H, W) tensor -> uint8 BGR image."""
    img = (t[0].cpu() + torch.tensor(MEAN).view(3, 1, 1)).clamp(0, 1)
    return cv2.cvtColor((img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def color_flows(flows):
    """Colour (2, H, W) flows on one shared scale; returns images and that scale in pixels."""
    # 99th percentile, not the max: a few outlier pixels would otherwise wash every colour out
    rad_max = float(np.percentile(np.concatenate([np.sqrt((f ** 2).sum(0)).ravel() for f in flows]), 99)) + 1e-5
    return [flow_compute_color(f[0] / rad_max, f[1] / rad_max, convert_to_bgr=True) for f in flows], rad_max


def colour_wheel(size=256):
    """Legend: direction is hue, strength is saturation (centre = no motion)."""
    y, x = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    img = flow_compute_color(x, y, convert_to_bgr=True)
    img[x ** 2 + y ** 2 > 1] = 255
    return img


def label(img, text, width=640):
    img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    bar = np.full((36, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 20, 60), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def pick_clips(args, names):
    if args.clips:
        missing = set(args.clips) - set(names)
        if missing:
            raise SystemExit('not in the test set: ' + ', '.join(sorted(missing)))
        return [names.index(c) for c in args.clips]
    want = LEVELS[args.level]
    hits = []
    for i, c in enumerate(names):
        with open(os.path.join(args.annotation_root, c, c + '.json')) as f:
            if json.load(f)['level'] == want:
                hits.append(i)
    # Spread evenly over the matching clips instead of taking neighbouring shots
    return [hits[k] for k in np.linspace(0, len(hits) - 1, args.count).round().astype(int)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='checkpoints/ATD12K/28.pth')
    ap.add_argument('--testset_root', default='datasets/ATD-12K/test_2k_540p')
    ap.add_argument('--flow_root', default='datasets/ATD-12K/test_2k_sgmfpn_pre_calc')
    ap.add_argument('--annotation_root', default='datasets/ATD-12K/test_2k_annotations')
    ap.add_argument('--out_dir', default='outputs/flow_figures')
    ap.add_argument('--clips', nargs='*', help='test clip folder names')
    ap.add_argument('--count', type=int, default=4, help='clips to pick when --clips is not given')
    ap.add_argument('--level', choices=LEVELS, default='hard')
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    testset = AniTripletWithSGMFlow(args.testset_root, args.flow_root, resize=TRAIN_SIZE, crop_size=None,
                                    train=False, allow_partial_flow=True)
    names = [os.path.basename(os.path.dirname(s[0][0])) for s in testset.samples]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ROIDAI(None).to(device).eval()
    model.load_state_dict(extract_state(torch.load(args.ckpt, map_location=device, weights_only=False)),
                          strict=True)

    os.makedirs(args.out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(args.out_dir, 'colour_wheel.png'), colour_wheel())

    for i in pick_clips(args, names):
        clip = names[i]
        s = {k: v.unsqueeze(0).to(device) for k, v in testset._read_sample(i).items()}
        with torch.no_grad():
            out, F12, _, _, _ = model(s['I0'], s['I1'], s['F12i'], s['F21i'], FIXED_T, roi_texture_map=s['roi'])

        (sgm_img, rfr_img), scale = color_flows([s['F12i'][0].cpu().numpy(), F12[0].cpu().numpy()])
        panels = {
            'frame0': to_bgr(s['I0']), 'frame1': to_bgr(s['I1']),
            'flow_sgm': sgm_img, 'flow_roidai': rfr_img,
            'generated': to_bgr(out), 'ground_truth': to_bgr(s['IT']),
        }
        d = os.path.join(args.out_dir, clip)
        os.makedirs(d, exist_ok=True)
        for name, img in panels.items():
            cv2.imwrite(os.path.join(d, name + '.png'), img)

        p = {k: label(v, t) for (k, v), t in zip(panels.items(), [
            'Frame 0 (genga A)', 'Frame 1 (genga B)',
            'SGM coarse flow, 0 to 1', 'ROID-AI refined flow, 0 to 1',
            'Generated in-between (douga)', 'Ground truth'])}
        grid = np.vstack([np.hstack([p['frame0'], p['frame1']]),
                          np.hstack([p['flow_sgm'], p['flow_roidai']]),
                          np.hstack([p['generated'], p['ground_truth']])])
        cv2.imwrite(os.path.join(args.out_dir, clip + '_overview.png'), grid)
        print('{}: saved (flow colour scale: full saturation = {:.1f} px)'.format(clip, scale))


if __name__ == '__main__':
    main()
