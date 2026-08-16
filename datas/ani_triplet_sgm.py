"""
ani_triplet_sgm.py — ATD-12K triplets + precomputed SGM flows + ROI map.

Adapted from AnimeInterp's ``datas/AniTripletWithSGMFlow.py``.  Differences
from that baseline:

- Also returns the Stage 8 ROI texture map, computed per-sample from the
  cropped frames.  The baseline has no ROI concept.
- Returns the flow at crop resolution with displacements rescaled, so the
  caller can hand it straight to ``FPNRFR(flow_init=...)``.
- Crop size is validated as a multiple of 8 (see ``__init__``).

Expected layout, unchanged from ATD-12K:

    <root>/<clip>/frame1.jpg, frame2.jpg, frame3.jpg
    <flow_root>/<clip>/guide_flo13.npy, guide_flo31.npy

``guide_flo13`` is the Stage 7 coarse flow frame1 -> frame3, stored ``(2, H, W)``
— the same thing ``models/sw_sgm/coarse_flow.py`` produces.  Precompute these
offline; running trapped-ball segmentation inside the training loop would
dominate epoch time.
"""

import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data
from PIL import Image

# models/ on sys.path so `roi.roi_p1` resolves — the import pattern documented
# in docs/roi_p1.md section 4.
_MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
if _MODELS not in sys.path:
    sys.path.insert(0, _MODELS)

import roi.roi_p1 as roi_p1  # noqa: E402


def _make_dataset(frame_root, flow_root):
    """Collect (frame_paths, flow_paths) per clip folder."""
    frames, flows = [], []
    for folder in sorted(os.listdir(frame_root)):
        clip_dir = os.path.join(frame_root, folder)
        if not os.path.isdir(clip_dir):
            continue

        imgs = [os.path.join(clip_dir, f) for f in sorted(os.listdir(clip_dir))
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if len(imgs) < 3:
            continue

        flow_dir = os.path.join(flow_root, folder) if flow_root else None
        pair = None
        if flow_dir is not None:
            f13 = os.path.join(flow_dir, 'guide_flo13.npy')
            f31 = os.path.join(flow_dir, 'guide_flo31.npy')
            pair = (f13, f31) if (os.path.exists(f13) and os.path.exists(f31)) else None

        frames.append([imgs[0], imgs[1], imgs[2]])
        flows.append(pair)
    return frames, flows


class AniTripletSGM(data.Dataset):
    """ATD-12K triplet dataset for FPN RFR training.

    Returns a dict per sample:

    ==========  =====================  =========================================
    key         shape                  meaning
    ==========  =====================  =========================================
    ``I0``      ``(3, h, w)``          first input frame, normalised
    ``IT``      ``(3, h, w)``          middle frame (supervision for synthesis;
                                       unused by flow-only training)
    ``I1``      ``(3, h, w)``          second input frame, normalised
    ``roi``     ``(1, h, w)``          Stage 8 ROI texture map, in (0, 1)
    ``F01``     ``(2, h, w)``          coarse SGM flow I0 -> I1, or zeros
    ``F10``     ``(2, h, w)``          coarse SGM flow I1 -> I0, or zeros
    ``has_flow`` scalar bool           whether real SGM flow was found
    ==========  =====================  =========================================
    """

    def __init__(self, frame_root, flow_root=None, resize=(960, 544),
                 crop_size=(384, 384), train=True, mean=(0., 0., 0.),
                 std=(1., 1., 1.), roi_kwargs=None):
        """
        resize : (w, h)
            AnimeInterp uses (960, 540).  540 is not divisible by 8, so VGG's
            pooling floors it and p4 covers 536 of 540 rows.  544 is the nearest
            clean multiple and avoids that drift; override if you need to match
            baseline numbers exactly.
        crop_size : (w, h)
            Must be a multiple of 8.  AnimeInterp uses 380, which is not
            (380/8 = 47.5), so its crops carry the same misalignment; 384 is
            the nearest clean value.
        """
        self.frames, self.flows = _make_dataset(frame_root, flow_root)
        if not self.frames:
            raise RuntimeError(f"No usable clip folders found under {frame_root!r}")

        for name, val in (('crop_size', crop_size),):
            if val[0] % 8 or val[1] % 8:
                raise ValueError(
                    f"{name}={val} must be a multiple of 8 — FPN p4 is stride-8 "
                    f"and a non-multiple silently misaligns the flow grid."
                )

        self.resize = tuple(resize)
        self.crop_size = tuple(crop_size)
        self.train = train
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        # Build the Gabor bank once and share it across every sample — it is
        # input-independent, so rebuilding per item is pure waste.
        self.filter_bank = roi_p1.build_gabor_filter_bank(**(roi_kwargs or {}))

    def __len__(self):
        return len(self.frames)

    def _load_flow(self, path, crop, flip):
        """Load, resize, rescale, crop and flip one (2, H, W) flow field."""
        flow = torch.from_numpy(np.load(path).astype(np.float32))
        if flow.dim() == 3 and flow.shape[0] != 2 and flow.shape[-1] == 2:
            flow = flow.permute(2, 0, 1)          # (H, W, 2) -> (2, H, W)

        src_h, src_w = flow.shape[-2:]
        dst_w, dst_h = self.resize
        flow = F.interpolate(flow[None], size=(dst_h, dst_w),
                             mode='bilinear', align_corners=False)[0]
        # Resizing the grid does not rescale the displacements — do it here, or
        # the flow will point the right way with the wrong magnitude.
        flow[0] *= dst_w / src_w
        flow[1] *= dst_h / src_h

        x, y, cw, ch = crop
        flow = flow[:, y:y + ch, x:x + cw]
        if flip:
            flow = torch.flip(flow, dims=[2])
            flow[0] = -flow[0]                    # x-displacement mirrors too
        return flow.contiguous()

    def __getitem__(self, index):
        paths = self.frames[index]
        dst_w, dst_h = self.resize
        cw, ch = self.crop_size

        if self.train:
            x = random.randint(0, max(dst_w - cw, 0))
            y = random.randint(0, max(dst_h - ch, 0))
            flip = random.random() < 0.5
        else:
            x = max((dst_w - cw) // 2, 0)
            y = max((dst_h - ch) // 2, 0)
            flip = False
        crop = (x, y, cw, ch)

        imgs_rgb, imgs_bgr = [], []
        for p in paths:
            with open(p, 'rb') as fh:
                img = Image.open(fh).convert('RGB')
            img = img.resize((dst_w, dst_h), Image.LANCZOS)
            img = img.crop((x, y, x + cw, y + ch))
            if flip:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            arr = np.asarray(img, dtype=np.uint8)
            imgs_rgb.append(arr)
            imgs_bgr.append(arr[:, :, ::-1].copy())   # roi_p1 expects BGR

        def to_tensor(arr):
            t = torch.from_numpy(arr.astype(np.float32) / 255.).permute(2, 0, 1)
            return (t - self.mean) / self.std

        I0, IT, I1 = (to_tensor(a) for a in imgs_rgb)

        # Stage 8 — computed on the cropped frames so it aligns with I0/I1.
        roi = roi_p1.get_roi_texture_map(imgs_bgr[0], imgs_bgr[2],
                                         filter_bank=self.filter_bank)
        roi = torch.from_numpy(roi).unsqueeze(0)

        pair = self.flows[index]
        if pair is None:
            F01 = torch.zeros(2, ch, cw)
            F10 = torch.zeros(2, ch, cw)
            has_flow = False
        else:
            f13, f31 = pair
            F01 = self._load_flow(f13, crop, flip)
            F10 = self._load_flow(f31, crop, flip)
            has_flow = True

        return {
            'I0': I0, 'IT': IT, 'I1': I1,
            'roi': roi, 'F01': F01, 'F10': F10,
            'has_flow': torch.tensor(has_flow),
        }
