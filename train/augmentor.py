"""
augmentor.py — augmentation for all three training parts.

Two independent groups live here because both are dataloader-side and both need
the same flow-vector transform rules:

``FlowAugmentor`` / ``SparseFlowAugmentor``
    RAFT's augmentation pipeline for Part 1 (optical-flow supervision). Ported to
    this repo's numpy/cv2 conventions from RAFT's ``core/utils/augmentor.py``.
    The sparse variant is required, not optional: Part 1 Stage C mixes in KITTI
    and HD1K, whose ground-truth flow is sparse, and resizing a sparse flow field
    with ``cv2.resize`` silently invents flow at invalid pixels.

``TripletAugmentor``
    Parts 2 and 3 — resize, random crop, horizontal flip, and sequence reversal
    over an ``(I0, I_t, I1)`` triplet, keeping any accompanying SGM flow field
    consistent with the images.

The one rule worth stating outright, because getting it wrong degrades training
without ever raising an error: **a flow field is a field of vectors, so a spatial
transform has to be applied twice** — once to where each vector sits, once to the
vector itself. Rescaling multiplies the displacements by the scale factor;
mirroring negates the component along the mirrored axis. ``flip_flow_horizontal``
and ``scale_flow`` are the only places that logic exists.
"""

import numpy as np
import cv2
import torch
from PIL import Image
from torchvision.transforms import ColorJitter


# ---------------------------------------------------------------------------
# flow-vector transforms
# ---------------------------------------------------------------------------

def flip_flow_horizontal(flow):
    """Mirror a flow field left-right and negate its horizontal component.

    ``docs/training_pipeline.md`` Part 3 spells this out for the precomputed SGM
    flow: "negate the horizontal flow component AND spatially mirror the flow
    field (vector transform, not just repositioning of pixels)". The same rule
    applies to ground-truth flow in Part 1.

    Parameters
    ----------
    flow : np.ndarray
        ``(2, H, W)`` (channel-first, as the SGM ``.npy`` files and torchvision
        store it) or ``(H, W, 2)`` (channel-last, as the RAFT augmentor works
        internally). Detected from the shape.

    Returns
    -------
    np.ndarray
        Same layout as the input, contiguous.
    """
    flow = np.asarray(flow)
    if flow.ndim != 3:
        raise ValueError(f"flow must be 3-D, got shape {flow.shape}")

    if flow.shape[0] == 2 and flow.shape[-1] != 2:
        out = flow[:, :, ::-1].copy()          # mirror positions
        out[0] *= -1.0                          # negate x displacement
    elif flow.shape[-1] == 2:
        out = flow[:, ::-1].copy()
        out[..., 0] *= -1.0
    else:
        raise ValueError(
            f"cannot tell which axis is the flow-component axis in {flow.shape}; "
            f"pass (2, H, W) or (H, W, 2)"
        )
    return out


def flip_flow_vertical(flow):
    """Mirror a flow field top-bottom and negate its vertical component."""
    flow = np.asarray(flow)
    if flow.shape[0] == 2 and flow.shape[-1] != 2:
        out = flow[:, ::-1, :].copy()
        out[1] *= -1.0
    elif flow.shape[-1] == 2:
        out = flow[::-1].copy()
        out[..., 1] *= -1.0
    else:
        raise ValueError(f"ambiguous flow layout {flow.shape}")
    return out


def scale_flow(flow_hw2, fx, fy, interpolation=cv2.INTER_LINEAR):
    """Resize a *dense* ``(H, W, 2)`` flow field and rescale its displacements.

    Resizing the grid alone leaves the displacements measured in the old pixel
    units. They must be multiplied by the scale factor.
    """
    out = cv2.resize(flow_hw2, None, fx=fx, fy=fy, interpolation=interpolation)
    return out * np.array([fx, fy], dtype=np.float32)


# ---------------------------------------------------------------------------
# Part 1 — RAFT augmentation (dense ground truth: Chairs, Things3D, Sintel)
# ---------------------------------------------------------------------------

class FlowAugmentor:
    """RAFT's augmentation pipeline for densely-annotated flow datasets.

    Order is RAFT's: photometric -> occlusion (eraser) -> spatial -> crop.

    Parameters mirror RAFT's ``aug_params``. ``min_scale``/``max_scale`` are
    **log2** bounds — a random scale of ``2 ** U(min_scale, max_scale)`` — which
    is why ``docs/training_pipeline.md``'s table carries negative values.

    Parameters
    ----------
    crop_size : tuple[int, int]
        ``(H, W)``. Must be multiples of 8: the FPN level Stage 9 consumes is
        stride-8, and a non-multiple crop makes the flow grid and the feature
        grid disagree. Callers validate this.
    min_scale, max_scale : float
        log2 scale bounds, per stage/per source (see the Part 1 tables).
    do_flip : bool
        Enables both flips. Probabilities below.
    h_flip_prob, v_flip_prob : float
        RAFT's released code uses 0.5 and 0.1; the paper's §C does not mention
        flipping at all, so these are exposed rather than baked in.
    spatial_aug_prob, stretch_prob, max_stretch : float
        RAFT: 0.8, 0.8, 0.2.
    """

    def __init__(self, crop_size, min_scale=-0.2, max_scale=0.5, do_flip=True,
                 h_flip_prob=0.5, v_flip_prob=0.1, spatial_aug_prob=0.8,
                 stretch_prob=0.8, max_stretch=0.2, eraser_prob=0.5,
                 asymmetric_color_aug_prob=0.2):
        self.crop_size = tuple(crop_size)
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.do_flip = do_flip
        self.h_flip_prob = h_flip_prob
        self.v_flip_prob = v_flip_prob
        self.spatial_aug_prob = spatial_aug_prob
        self.stretch_prob = stretch_prob
        self.max_stretch = max_stretch
        self.eraser_prob = eraser_prob
        self.asymmetric_color_aug_prob = asymmetric_color_aug_prob

        # RAFT paper, supplementary §C.
        self.photo_aug = ColorJitter(brightness=0.4, contrast=0.4,
                                     saturation=0.4, hue=0.5 / np.pi)

    # -- photometric --------------------------------------------------------
    def color_transform(self, img1, img2):
        """Jitter brightness/contrast/saturation/hue.

        With probability ``asymmetric_color_aug_prob`` each frame is jittered
        independently (so the pair is no longer photometrically consistent,
        which is the point); otherwise the two are stacked so both receive the
        identical jitter.
        """
        if np.random.rand() < self.asymmetric_color_aug_prob:
            img1 = np.array(self.photo_aug(Image.fromarray(img1)), dtype=np.uint8)
            img2 = np.array(self.photo_aug(Image.fromarray(img2)), dtype=np.uint8)
        else:
            stack = np.concatenate([img1, img2], axis=0)
            stack = np.array(self.photo_aug(Image.fromarray(stack)), dtype=np.uint8)
            img1, img2 = np.split(stack, 2, axis=0)
        return img1, img2

    # -- occlusion ----------------------------------------------------------
    def eraser_transform(self, img1, img2, bounds=(50, 100)):
        """Erase rectangles from **img2 only**, filled with its mean colour.

        One-sided by design: it simulates occlusion appearing between the two
        frames. Erasing both frames would just be noise.
        """
        ht, wd = img1.shape[:2]
        if np.random.rand() < self.eraser_prob:
            mean_color = np.mean(img2.reshape(-1, 3), axis=0)
            for _ in range(np.random.randint(1, 3)):
                x0 = np.random.randint(0, wd)
                y0 = np.random.randint(0, ht)
                dx = np.random.randint(bounds[0], bounds[1])
                dy = np.random.randint(bounds[0], bounds[1])
                img2[y0:y0 + dy, x0:x0 + dx, :] = mean_color
        return img1, img2

    # -- spatial ------------------------------------------------------------
    def spatial_transform(self, img1, img2, flow, roi_fn=None):
        ht, wd = img1.shape[:2]
        # Clamp so the crop always fits after rescaling; +8 is RAFT's margin.
        min_scale = np.maximum((self.crop_size[0] + 8) / float(ht),
                               (self.crop_size[1] + 8) / float(wd))

        scale = 2 ** np.random.uniform(self.min_scale, self.max_scale)
        scale_x = scale
        scale_y = scale
        if np.random.rand() < self.stretch_prob:
            scale_x *= 2 ** np.random.uniform(-self.max_stretch, self.max_stretch)
            scale_y *= 2 ** np.random.uniform(-self.max_stretch, self.max_stretch)
        scale_x = np.clip(scale_x, min_scale, None)
        scale_y = np.clip(scale_y, min_scale, None)

        if np.random.rand() < self.spatial_aug_prob:
            img1 = cv2.resize(img1, None, fx=scale_x, fy=scale_y,
                              interpolation=cv2.INTER_LINEAR)
            img2 = cv2.resize(img2, None, fx=scale_x, fy=scale_y,
                              interpolation=cv2.INTER_LINEAR)
            flow = scale_flow(flow, scale_x, scale_y)

        if self.do_flip:
            if np.random.rand() < self.h_flip_prob:
                img1 = img1[:, ::-1]
                img2 = img2[:, ::-1]
                flow = flip_flow_horizontal(flow)
            if np.random.rand() < self.v_flip_prob:
                img1 = img1[::-1, :]
                img2 = img2[::-1, :]
                flow = flip_flow_vertical(flow)

        # ROI map on the SCALED, FLIPPED frame -- before the crop. Same
        # reasoning as TripletAugmentor: roi_p1.normalize_sigmoid z-scores per
        # image, so a map built on the crop is normalised to that crop and
        # carries no absolute texture. It matters more here than it looks,
        # because Stage A scales by up to 2x, leaving the crop as little as 23%
        # of the frame -- and because roi_scale/roi_bias are trained almost
        # only in Part 1 (Part 2 freezes flownet, Part 3 runs at lr 1e-6).
        # Measured per-crop ROI mean spread: 0.026 computing after the crop,
        # against 0.179 computing before it.
        roi = roi_fn(img1, img2) if roi_fn is not None else None

        y0 = np.random.randint(0, img1.shape[0] - self.crop_size[0] + 1)
        x0 = np.random.randint(0, img1.shape[1] - self.crop_size[1] + 1)
        sl = (slice(y0, y0 + self.crop_size[0]), slice(x0, x0 + self.crop_size[1]))
        if roi is not None:
            roi = roi[(slice(None),) + sl]
        return img1[sl], img2[sl], flow[sl], roi

    def __call__(self, img1, img2, flow, valid=None, roi_fn=None):
        img1, img2 = self.color_transform(img1, img2)
        img1, img2 = self.eraser_transform(img1, img2)
        img1, img2, flow, roi = self.spatial_transform(img1, img2, flow, roi_fn)
        return (np.ascontiguousarray(img1), np.ascontiguousarray(img2),
                np.ascontiguousarray(flow), None,
                None if roi is None else np.ascontiguousarray(roi))


class SparseFlowAugmentor(FlowAugmentor):
    """RAFT's augmentation for sparsely-annotated flow (KITTI, HD1K).

    Differs from the dense path in three ways, all of them RAFT's:
    no stretch, no vertical flip, and a scatter-based resize that moves only the
    annotated pixels instead of interpolating across unannotated ones.
    """

    def __init__(self, crop_size, min_scale=-0.2, max_scale=0.5, do_flip=True,
                 **kwargs):
        kwargs.setdefault('v_flip_prob', 0.0)
        super().__init__(crop_size, min_scale, max_scale, do_flip, **kwargs)

    @staticmethod
    def resize_sparse_flow_map(flow, valid, fx=1.0, fy=1.0):
        """Rescale a sparse flow field by scattering its valid samples.

        Valid pixel coordinates are scaled, rounded to the new grid, and written
        into an empty field; everything else stays zero and invalid. Collisions
        (two source pixels landing on one target) resolve last-write-wins, which
        is RAFT's behaviour.
        """
        ht, wd = flow.shape[:2]
        coords = np.stack(np.meshgrid(np.arange(wd), np.arange(ht)), axis=-1)
        coords = coords.reshape(-1, 2).astype(np.float32)
        flow = flow.reshape(-1, 2).astype(np.float32)
        valid = valid.reshape(-1).astype(np.float32)

        coords0 = coords[valid >= 1]
        flow0 = flow[valid >= 1]

        ht1 = int(round(ht * fy))
        wd1 = int(round(wd * fx))

        coords1 = coords0 * [fx, fy]
        flow1 = flow0 * [fx, fy]           # displacements scale with the grid

        xx = np.round(coords1[:, 0]).astype(np.int32)
        yy = np.round(coords1[:, 1]).astype(np.int32)
        keep = (xx > 0) & (xx < wd1) & (yy > 0) & (yy < ht1)

        flow_img = np.zeros([ht1, wd1, 2], dtype=np.float32)
        valid_img = np.zeros([ht1, wd1], dtype=np.int32)
        flow_img[yy[keep], xx[keep]] = flow1[keep]
        valid_img[yy[keep], xx[keep]] = 1
        return flow_img, valid_img

    def spatial_transform(self, img1, img2, flow, valid, roi_fn=None):
        ht, wd = img1.shape[:2]
        min_scale = np.maximum((self.crop_size[0] + 8) / float(ht),
                               (self.crop_size[1] + 8) / float(wd))

        scale = 2 ** np.random.uniform(self.min_scale, self.max_scale)
        scale_x = np.clip(scale, min_scale, None)
        scale_y = np.clip(scale, min_scale, None)

        if np.random.rand() < self.spatial_aug_prob:
            img1 = cv2.resize(img1, None, fx=scale_x, fy=scale_y,
                              interpolation=cv2.INTER_LINEAR)
            img2 = cv2.resize(img2, None, fx=scale_x, fy=scale_y,
                              interpolation=cv2.INTER_LINEAR)
            flow, valid = self.resize_sparse_flow_map(flow, valid,
                                                      fx=scale_x, fy=scale_y)

        if self.do_flip and np.random.rand() < self.h_flip_prob:
            img1 = img1[:, ::-1]
            img2 = img2[:, ::-1]
            flow = flip_flow_horizontal(flow)
            valid = valid[:, ::-1]

        # ROI map before the crop -- see FlowAugmentor.spatial_transform.
        roi = roi_fn(img1, img2) if roi_fn is not None else None

        # RAFT allows the crop to overhang the frame on sparse datasets (KITTI's
        # useful annotation sits low and centre), then clamps back inside.
        margin_y, margin_x = 20, 50
        y0 = np.random.randint(0, img1.shape[0] - self.crop_size[0] + margin_y)
        x0 = np.random.randint(-margin_x,
                               img1.shape[1] - self.crop_size[1] + margin_x)
        y0 = int(np.clip(y0, 0, img1.shape[0] - self.crop_size[0]))
        x0 = int(np.clip(x0, 0, img1.shape[1] - self.crop_size[1]))

        sl = (slice(y0, y0 + self.crop_size[0]), slice(x0, x0 + self.crop_size[1]))
        if roi is not None:
            roi = roi[(slice(None),) + sl]
        return img1[sl], img2[sl], flow[sl], valid[sl], roi

    def __call__(self, img1, img2, flow, valid, roi_fn=None):
        img1, img2 = self.color_transform(img1, img2)
        img1, img2 = self.eraser_transform(img1, img2)
        img1, img2, flow, valid, roi = self.spatial_transform(
            img1, img2, flow, valid, roi_fn)
        return (np.ascontiguousarray(img1), np.ascontiguousarray(img2),
                np.ascontiguousarray(flow),
                np.ascontiguousarray(valid.astype(np.float32)),
                None if roi is None else np.ascontiguousarray(roi))


# ---------------------------------------------------------------------------
# Parts 2 and 3 — triplet augmentation
# ---------------------------------------------------------------------------

class TripletAugmentor:
    """Resize -> random crop -> horizontal flip -> sequence reversal.

    Shared by Part 2 (QVI-960, variable ``t``, no flow) and Part 3 (ATD-12K,
    ``t`` fixed at 0.5, with precomputed SGM flow). The spec requires the SGM
    flow to be transformed *consistently with the images*, which here means:

    - **crop** — the flow is cropped to the identical region, not re-cropped
      independently, so ``__call__`` computes the crop offsets once and applies
      them to both.
    - **horizontal flip** — the flow is mirrored *and* its horizontal component
      negated (see ``flip_flow_horizontal``).
    - **sequence reversal** — swapping ``I0`` and ``I1`` inverts the flow
      direction, so ``F_0to1`` and ``F_1to0`` swap too, and ``t`` becomes
      ``1 - t``.

    Parameters
    ----------
    resize : tuple[int, int] or None
        ``(W, H)`` — cv2 ordering, matching the spec's "Resize 360x640" /
        "Rescale 960x540" written as width x height. None skips resizing.
    crop_size : tuple[int, int] or None
        ``(H, W)``. None skips cropping.
    train : bool
        False disables flip and reversal and switches the crop to centre, for
        validation.
    flip_prob, reverse_prob : float
        0.5 each.
    """

    def __init__(self, resize=None, crop_size=None, train=True,
                 flip_prob=0.5, reverse_prob=0.5):
        self.resize = tuple(resize) if resize else None
        self.crop_size = tuple(crop_size) if crop_size else None
        self.train = train
        self.flip_prob = flip_prob
        self.reverse_prob = reverse_prob

    def __call__(self, frames, t=0.5, flow_0to1=None, flow_1to0=None,
                 roi_fn=None):
        """Augment a triplet, and any accompanying SGM flow pair / ROI map.

        Parameters
        ----------
        frames : list[np.ndarray]
            ``[I0, I_t, I1]``, each ``(H, W, 3)`` uint8 RGB.
        t : float
            Temporal position of ``I_t``. Inverted to ``1 - t`` on reversal.
        flow_0to1, flow_1to0 : np.ndarray or None
            ``(2, H, W)`` SGM flow. Part 2 passes None for both.
        roi_fn : callable or None
            ``roi_fn(I0, I1) -> (1, H, W)`` float32. Called AFTER the resize
            but BEFORE the crop, then the map is cropped and flipped with the
            images.

            This ordering is load-bearing.  ``roi_p1.normalize_sigmoid``
            z-scores per image, so a map computed on a 352x352 crop is
            normalised against that crop's own distribution and carries no
            absolute texture information: measured on a real frame, a crop
            with 3.7x less texture energy produced the same mean ROI (0.478
            vs 0.481).  Computing on the full resized frame keeps the
            statistics that inference sees, where the same two regions read
            0.410 and 0.588.  Cropping the map afterwards preserves the
            alignment the spec actually requires.

            The map is a scalar field, so a horizontal flip mirrors it with no
            sign change (unlike flow), and a sequence reversal leaves it
            unchanged (it is built from ``max`` over both frames).

        Returns
        -------
        (frames, t, flow_0to1, flow_1to0, roi)
            ``roi`` is None when ``roi_fn`` is None.
        """
        frames = [np.ascontiguousarray(f) for f in frames]

        # -- resize ---------------------------------------------------------
        if self.resize is not None:
            src_h, src_w = frames[0].shape[:2]
            dst_w, dst_h = self.resize
            if (src_w, src_h) != (dst_w, dst_h):
                # Area when shrinking: bilinear at 3x reduction skips pixels and
                # aliases thin line art.
                interp = cv2.INTER_AREA if dst_w < src_w else cv2.INTER_LINEAR
                frames = [cv2.resize(f, (dst_w, dst_h), interpolation=interp)
                          for f in frames]
                fx, fy = dst_w / float(src_w), dst_h / float(src_h)
                # Precomputed SGM flow is already at the target resolution — only
                # rescale it if its own shape doesn't already match (H, W), so an
                # already-correct flow field isn't distorted using a scale factor
                # derived from the frame's native size instead of the flow's own.
                if flow_0to1 is not None and flow_0to1.shape[1:] != (dst_h, dst_w):
                    flow_0to1 = self._resize_flow(flow_0to1, fx, fy)
                if flow_1to0 is not None and flow_1to0.shape[1:] != (dst_h, dst_w):
                    flow_1to0 = self._resize_flow(flow_1to0, fx, fy)

        # -- ROI map: computed on the resized frame, before the crop --------
        roi = roi_fn(frames[0], frames[2]) if roi_fn is not None else None

        # -- crop (identical region for images, flow and ROI) ---------------
        if self.crop_size is not None:
            ht, wd = frames[0].shape[:2]
            ch, cw = self.crop_size
            if ht < ch or wd < cw:
                raise ValueError(
                    f"crop {self.crop_size} does not fit frame {(ht, wd)}")
            if self.train:
                y0 = np.random.randint(0, ht - ch + 1)
                x0 = np.random.randint(0, wd - cw + 1)
            else:
                y0, x0 = (ht - ch) // 2, (wd - cw) // 2
            frames = [f[y0:y0 + ch, x0:x0 + cw] for f in frames]
            if flow_0to1 is not None:
                flow_0to1 = flow_0to1[:, y0:y0 + ch, x0:x0 + cw]
            if flow_1to0 is not None:
                flow_1to0 = flow_1to0[:, y0:y0 + ch, x0:x0 + cw]
            if roi is not None:
                roi = roi[:, y0:y0 + ch, x0:x0 + cw]

        if not self.train:
            return frames, t, flow_0to1, flow_1to0, roi

        # -- horizontal flip ------------------------------------------------
        if np.random.rand() < self.flip_prob:
            frames = [f[:, ::-1] for f in frames]
            if flow_0to1 is not None:
                flow_0to1 = flip_flow_horizontal(flow_0to1)
            if flow_1to0 is not None:
                flow_1to0 = flip_flow_horizontal(flow_1to0)
            if roi is not None:
                # scalar field: mirror only, no component to negate
                roi = roi[:, :, ::-1]

        # -- sequence reversal ----------------------------------------------
        if np.random.rand() < self.reverse_prob:
            frames = frames[::-1]
            t = 1.0 - t
            flow_0to1, flow_1to0 = flow_1to0, flow_0to1

        frames = [np.ascontiguousarray(f) for f in frames]
        if flow_0to1 is not None:
            flow_0to1 = np.ascontiguousarray(flow_0to1)
        if flow_1to0 is not None:
            flow_1to0 = np.ascontiguousarray(flow_1to0)
        if roi is not None:
            roi = np.ascontiguousarray(roi)
        return frames, t, flow_0to1, flow_1to0, roi

    @staticmethod
    def _resize_flow(flow, fx, fy):
        """Resize a ``(2, H, W)`` flow field and rescale its displacements."""
        if flow is None:
            return None
        hw2 = np.transpose(flow, (1, 2, 0)).astype(np.float32)
        hw2 = scale_flow(hw2, fx, fy)
        return np.transpose(hw2, (2, 0, 1))


# ---------------------------------------------------------------------------
# tensor conversion
# ---------------------------------------------------------------------------

def to_image_tensor(img_uint8, mean=None, std=None):
    """``(H, W, 3)`` uint8 RGB -> ``(3, H, W)`` float32, optionally normalised.

    Scales to [0, 1] first, then applies ``(x - mean) / std``. Parts 2 and 3 use
    ``mean=[0.429, 0.431, 0.397]``, ``std=[1, 1, 1]``.

    Part 1 passes ``mean=None`` and keeps images in [0, 255], as RAFT does: the
    RFR's own feature path normalises internally, and its noise augmentation is
    specified in 0-255 units.
    """
    ten = torch.from_numpy(np.ascontiguousarray(img_uint8)).permute(2, 0, 1).float()
    if mean is None and std is None:
        return ten
    ten = ten / 255.0
    if mean is not None:
        ten = ten - torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    if std is not None:
        ten = ten / torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return ten
