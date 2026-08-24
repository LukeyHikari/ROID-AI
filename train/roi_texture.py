"""
roi_texture.py — per-sample Gabor ROI texture map for the training loaders.

Thin wrapper over ``models/roi/roi_p1.py`` (Stage 8). Two reasons it exists
rather than the loaders calling roi_p1 directly:

1. ``docs/training_pipeline.md`` Part 1 fixes the order of operations — *raw
   image pair -> RAFT spatial augmentation -> THEN compute FPN features and the
   Gabor ROI map from the augmented images*. So the ROI map is produced inside
   the dataloader, downstream of augmentation, never precomputed per file. That
   also means one filter-bank build per worker process rather than per sample,
   which is what ``get_filter_bank()`` caches.
2. ``roi_p1.get_roi_texture_map`` is a classical numpy/cv2 function taking BGR
   uint8, while the loaders hold RGB uint8. The conversion lives here so it is
   done identically everywhere — BGR->gray and RGB->gray use different channel
   weights, and the inference path (``sgm.py``) feeds BGR, so training must too.

Cost note: ``num_orientations * num_frequencies`` = 8 Gabor convolutions per
sample on CPU. At Part 1's crop sizes this can starve the GPU — measure against
``--num_workers`` rather than assuming it is free.
"""

import cv2
import numpy as np
import torch

from models.roi.roi_p1 import build_gabor_filter_bank, get_roi_texture_map

# One bank per process (per DataLoader worker). The kernels are deterministic
# given their parameters, so every worker builds an identical bank.
_FILTER_BANK = None


def get_filter_bank(**gabor_kwargs):
    """Return the process-wide Gabor filter bank, building it on first use.

    ``gabor_kwargs`` is honoured only on the first call in a process — pass the
    same values everywhere, or build a bank explicitly and hand it in.
    """
    global _FILTER_BANK
    if _FILTER_BANK is None:
        _FILTER_BANK = build_gabor_filter_bank(**gabor_kwargs)
    return _FILTER_BANK


def roi_map_from_pair(img0_rgb, img1_rgb, filter_bank=None):
    """Gabor ROI texture map for an augmented RGB image pair.

    Parameters
    ----------
    img0_rgb, img1_rgb : np.ndarray
        ``(H, W, 3)`` uint8 RGB, post-augmentation.
    filter_bank : list[np.ndarray] or None
        Reuses the cached process-wide bank when None.

    Returns
    -------
    np.ndarray
        ``(1, H, W)`` float32 in (0, 1) — the shape Stage 9 expects per
        PIPELINE.md §3.
    """
    if filter_bank is None:
        filter_bank = get_filter_bank()

    # roi_p1 is written against cv2.imread output, i.e. BGR.
    bgr0 = cv2.cvtColor(np.ascontiguousarray(img0_rgb), cv2.COLOR_RGB2BGR)
    bgr1 = cv2.cvtColor(np.ascontiguousarray(img1_rgb), cv2.COLOR_RGB2BGR)

    roi = get_roi_texture_map(bgr0, bgr1, filter_bank=filter_bank)
    return roi[None].astype(np.float32)


def roi_tensor_from_pair(img0_rgb, img1_rgb, filter_bank=None):
    """``roi_map_from_pair`` as a ``(1, H, W)`` float32 tensor."""
    return torch.from_numpy(roi_map_from_pair(img0_rgb, img1_rgb, filter_bank))
