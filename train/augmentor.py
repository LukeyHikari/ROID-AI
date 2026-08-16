"""
augmentor.py — RAFT's augmentation pipeline for phase-1 pretraining.

AnimeInterp 4.4 says the RFR is pre-trained "following [28]" (RAFT), so phase 1
reproduces RAFT's augmentation rather than a reduced version of it. Values below
are split by source:

PAPER (RAFT supplementary section C, values quoted directly):
  - Photometric: ColorJitter brightness 0.4, contrast 0.4, saturation 0.4,
    hue 0.5/pi. "With probability 0.2, color augmentation is performed to each
    of the images independently."
  - Spatial: random rescaling and stretching, FlyingChairs 2^[-0.2, 1.0],
    FlyingThings 2^[-0.4, 0.8], Sintel 2^[-0.2, 0.6], KITTI 2^[-0.2, 0.4].
    "Spatial augmentation is performed with probability 0.8."
  - Occlusion: "randomly erase rectangular regions in I2 with probability 0.5
    to simulate occlusions", following HSM-Net.

IMPLEMENTATION (the paper does not specify these; they follow RAFT's released
code conventions and are exposed as parameters so they can be corrected against
the reference implementation):
  - max_stretch 0.2 — the independent per-axis jitter that makes "stretching"
    distinct from "rescaling".
  - eraser rectangles: 1-2 per image, each 50-100 px per side, filled with I2's
    mean colour.
  - flips: horizontal 0.5, vertical 0.1. The paper's section C does not mention
    flipping; RAFT's code enables it for Chairs and Things.

Order of operations follows RAFT: colour -> eraser -> spatial -> crop.
The ROI texture map (Stage 8) is computed LAST, on the final crop, so it matches
the augmented pixels the network actually sees.
"""

import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import ColorJitter

_MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
if _MODELS not in sys.path:
    sys.path.insert(0, _MODELS)

import roi.roi_p1 as roi_p1  # noqa: E402

# Per-dataset spatial ranges, straight from the paper.
SPATIAL_RANGE = {
    'chairs': (-0.2, 1.0),
    'things': (-0.4, 0.8),
    'sintel': (-0.2, 0.6),
    'kitti': (-0.2, 0.4),
}


class RAFTAugmentor:
    """RAFT's FlowAugmentor, plus the Stage 8 ROI map.

    Call signature matches torchvision's optical-flow ``transforms`` hook:
    ``(img1, img2, flow, valid_flow_mask)``.  Returns the fourth slot as a dict
    so the ROI map does not collide with a real validity mask on datasets that
    have one (Sintel, KITTI).
    """

    def __init__(self, crop_size, stage='chairs', do_flip=True, train=True,
                 spatial_aug_prob=0.8, eraser_aug_prob=0.5,
                 asymmetric_color_aug_prob=0.2, max_stretch=0.2,
                 h_flip_prob=0.5, v_flip_prob=0.1, roi_kwargs=None):
        self.crop_size = tuple(crop_size)            # (h, w)
        self.min_scale, self.max_scale = SPATIAL_RANGE[stage]
        self.train = train
        self.do_flip = do_flip
        self.spatial_aug_prob = spatial_aug_prob
        self.eraser_aug_prob = eraser_aug_prob
        self.asymmetric_color_aug_prob = asymmetric_color_aug_prob
        self.max_stretch = max_stretch
        self.h_flip_prob = h_flip_prob
        self.v_flip_prob = v_flip_prob

        # hue 0.5/pi per the paper.
        self.photo_aug = ColorJitter(brightness=0.4, contrast=0.4,
                                     saturation=0.4, hue=0.5 / np.pi)
        # Input-independent: build once per worker rather than per sample.
        self.filter_bank = roi_p1.build_gabor_filter_bank(**(roi_kwargs or {}))

    # ── photometric ─────────────────────────────────────────────────────────
    def color_transform(self, img1, img2):
        if np.random.rand() < self.asymmetric_color_aug_prob:
            # Independent jitter per image — simulates exposure/colour drift
            # between frames, which breaks brightness constancy on purpose.
            img1 = np.array(self.photo_aug(Image.fromarray(img1)), dtype=np.uint8)
            img2 = np.array(self.photo_aug(Image.fromarray(img2)), dtype=np.uint8)
        else:
            # Same jitter for both: stack, augment once, split.
            stack = np.concatenate([img1, img2], axis=0)
            stack = np.array(self.photo_aug(Image.fromarray(stack)), dtype=np.uint8)
            img1, img2 = np.split(stack, 2, axis=0)
        return img1, img2

    # ── occlusion ───────────────────────────────────────────────────────────
    def eraser_transform(self, img1, img2, bounds=(50, 100)):
        """Erase rectangles in I2 only, so the region has no correspondence."""
        ht, wd = img1.shape[:2]
        if np.random.rand() < self.eraser_aug_prob:
            mean_color = np.mean(img2.reshape(-1, 3), axis=0)
            for _ in range(np.random.randint(1, 3)):
                x0 = np.random.randint(0, wd)
                y0 = np.random.randint(0, ht)
                dx = np.random.randint(bounds[0], bounds[1])
                dy = np.random.randint(bounds[0], bounds[1])
                img2[y0:y0 + dy, x0:x0 + dx, :] = mean_color
        return img1, img2

    # ── spatial ─────────────────────────────────────────────────────────────
    def spatial_transform(self, img1, img2, flow):
        ht, wd = img1.shape[:2]
        # Never scale below what the crop needs, or the crop cannot be taken.
        min_scale = np.maximum((self.crop_size[0] + 8) / float(ht),
                               (self.crop_size[1] + 8) / float(wd))

        scale = 2 ** np.random.uniform(self.min_scale, self.max_scale)
        scale_x = scale_y = scale
        if np.random.rand() < self.spatial_aug_prob:
            # Independent per-axis jitter = "stretching" as distinct from
            # uniform rescaling.
            scale_x *= 2 ** np.random.uniform(-self.max_stretch, self.max_stretch)
            scale_y *= 2 ** np.random.uniform(-self.max_stretch, self.max_stretch)
        scale_x = np.clip(scale_x, min_scale, None)
        scale_y = np.clip(scale_y, min_scale, None)

        if np.random.rand() < self.spatial_aug_prob:
            img1 = cv2.resize(img1, None, fx=scale_x, fy=scale_y,
                              interpolation=cv2.INTER_LINEAR)
            img2 = cv2.resize(img2, None, fx=scale_x, fy=scale_y,
                              interpolation=cv2.INTER_LINEAR)
            flow = cv2.resize(flow, None, fx=scale_x, fy=scale_y,
                              interpolation=cv2.INTER_LINEAR)
            # Resizing the grid does not rescale the displacements.
            flow = flow * [scale_x, scale_y]

        if self.do_flip:
            if np.random.rand() < self.h_flip_prob:
                img1 = img1[:, ::-1]
                img2 = img2[:, ::-1]
                flow = flow[:, ::-1] * [-1.0, 1.0]
            if np.random.rand() < self.v_flip_prob:
                img1 = img1[::-1, :]
                img2 = img2[::-1, :]
                flow = flow[::-1, :] * [1.0, -1.0]

        # Random crop (centre crop when not training).
        ch, cw = self.crop_size
        ch, cw = min(ch, img1.shape[0]), min(cw, img1.shape[1])
        if self.train:
            y0 = np.random.randint(0, img1.shape[0] - ch + 1)
            x0 = np.random.randint(0, img1.shape[1] - cw + 1)
        else:
            y0 = (img1.shape[0] - ch) // 2
            x0 = (img1.shape[1] - cw) // 2

        img1 = img1[y0:y0 + ch, x0:x0 + cw]
        img2 = img2[y0:y0 + ch, x0:x0 + cw]
        flow = flow[y0:y0 + ch, x0:x0 + cw]
        return img1, img2, flow

    # ── entry point ─────────────────────────────────────────────────────────
    def __call__(self, img1, img2, flow, valid_flow_mask=None):
        img1 = np.asarray(img1.convert('RGB') if isinstance(img1, Image.Image) else img1,
                          dtype=np.uint8).copy()
        img2 = np.asarray(img2.convert('RGB') if isinstance(img2, Image.Image) else img2,
                          dtype=np.uint8).copy()
        # torchvision gives (2, H, W); the augmentor works in (H, W, 2).
        flow = np.asarray(flow, dtype=np.float32)
        if flow.ndim == 3 and flow.shape[0] == 2:
            flow = flow.transpose(1, 2, 0)

        if self.train:
            img1, img2 = self.color_transform(img1, img2)
            img1, img2 = self.eraser_transform(img1, img2)
        img1, img2, flow = self.spatial_transform(img1, img2, flow)

        img1 = np.ascontiguousarray(img1)
        img2 = np.ascontiguousarray(img2)
        flow = np.ascontiguousarray(flow)

        # Stage 8, computed on the final augmented crop so it aligns with what
        # the network sees. roi_p1 is BGR-in and stays numpy/OpenCV.
        roi = roi_p1.get_roi_texture_map(img1[:, :, ::-1].copy(),
                                         img2[:, :, ::-1].copy(),
                                         filter_bank=self.filter_bank)

        to_t = lambda a: torch.from_numpy(a.astype(np.float32) / 255.).permute(2, 0, 1)
        extras = {'roi': torch.from_numpy(roi).unsqueeze(0)}
        if valid_flow_mask is not None:
            vm = np.asarray(valid_flow_mask)
            extras['valid'] = torch.from_numpy(np.ascontiguousarray(vm)).float()

        return (to_t(img1), to_t(img2),
                torch.from_numpy(flow.transpose(2, 0, 1).copy()),
                extras)
