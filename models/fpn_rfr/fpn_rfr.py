"""
fpn_rfr.py — FPN Recurrent Flow Refinement (Stage 9).

Refactor of AnimeInterp's RFR (`models/rfr_model/rfr_new.py`) with the two
modifications specified by the thesis:

  (a) The FPN (Stage 4) replaces RFR's own feature extractor.  `extractor.py`
      (`BasicEncoder`/`SmallEncoder`) is bypassed in its entirety and is NOT
      vendored into this package.
  (b) The ROI texture map (Stage 8) is concatenated with the coarse-flow-derived
      initialization, before the recurrent refinement starts.

`corr.py`, `update.py` and `utils.py` are vendored verbatim from AnimeInterp —
neither the correlation path nor the update block needed any change.  See
FPN_RFR_INTEGRATION.md for the channel-width trace behind that.

Which FPN level:  p4 (stride 8, 256ch).  `BasicEncoder`'s output was stride-8
too, so p4 slots into the exact position it used to occupy.

Channel widths:  AnimeInterp instantiates `fnet` with output_dim=256, and the
context split is [hidden_dim=128, context_dim=128] = 256.  FPN p4 is also 256ch,
so both the correlation path and the context path take p4 with no projection
layer anywhere.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .update import BasicUpdateBlock
from .corr import CorrBlock
from .utils import coords_grid, upflow8

try:
    autocast = torch.amp.autocast
except AttributeError:
    # dummy autocast for PyTorch < 1.6
    class autocast:
        def __init__(self, enabled):
            pass

        def __enter__(self):
            pass

        def __exit__(self, *args):
            pass


def backwarp(img, flow):
    """Warp an image by a flow field, sampling pixels from the source image.

    Same as AnimeInterp's, except the coordinate grids are built on
    ``img.device`` instead of being hardcoded to ``.cuda()`` — this module has
    to honour the repo-wide ``use_gpu`` convention (AGENTS.md) rather than
    assume a GPU is present.
    """
    _, _, H, W = img.size()

    u = flow[:, 0, :, :]
    v = flow[:, 1, :, :]

    gridY, gridX = torch.meshgrid(
        torch.arange(H, device=img.device, dtype=torch.float32),
        torch.arange(W, device=img.device, dtype=torch.float32),
        indexing='ij',
    )

    x = gridX.unsqueeze(0).expand_as(u) + u
    y = gridY.unsqueeze(0).expand_as(v) + v

    # convert pixel coordinates into normalized grid coordinates for sampling
    x = 2 * (x / (W - 1) - 0.5)
    y = 2 * (y / (H - 1) - 0.5)

    grid = torch.stack((x, y), dim=3)
    return F.grid_sample(img, grid, align_corners=True)


class ErrorAttention(nn.Module):
    """Three-layer network predicting a confidence mask for the coarse flow.

    Unchanged from AnimeInterp apart from the input width.  Baseline took 6
    channels — im18 (3) + photometric error (1) + coarse flow (2).  Here it
    takes 7: the ROI texture map is concatenated as the extra channel.

    This is the thesis' "ROI texture map is concatenated with the
    initialization derived from the coarse flow" injection point.  The module
    already gates the coarse-flow init by ``exp(-a**2) in (0, 1]``; the ROI map
    supplies the "is this region trackable at all" signal that photometric
    error alone cannot provide in low-texture areas.
    """

    def __init__(self, input, output):
        super(ErrorAttention, self).__init__()
        self.conv1 = nn.Conv2d(input, 32, 5, padding=2)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        # conv3's in-channels = 32 (conv2 out) + input (the skip concat below)
        self.conv3 = nn.Conv2d(32 + input, output, 3, padding=1)
        self.prelu1 = nn.PReLU()
        self.prelu2 = nn.PReLU()

    def forward(self, x1):
        x = self.prelu1(self.conv1(x1))
        x = self.prelu2(torch.cat([self.conv2(x), x1], dim=1))
        x = self.conv3(x)
        return x


def roi_to_tensor(roi_texture_map, size, device, dtype=torch.float32):
    """Convert Stage 8's output into the tensor the RFR init consumes.

    Stage 8 (`models/roi/roi_p1.py`) returns a classical numpy ``(H, W)``
    float32 array in (0, 1) and deliberately keeps torch out of that file, so
    this conversion is Stage 9's responsibility (roi_p1.md §4).

    Parameters
    ----------
    roi_texture_map : np.ndarray or torch.Tensor
        ``(H, W)``, ``(1, H, W)`` or ``(1, 1, H, W)``.
    size : tuple[int, int]
        Target ``(h, w)`` — the FPN p4 resolution the init runs at.

    Returns
    -------
    torch.Tensor
        ``(N, 1, h, w)``.
    """
    if not torch.is_tensor(roi_texture_map):
        roi_texture_map = torch.from_numpy(roi_texture_map)

    roi = roi_texture_map.to(device=device, dtype=dtype)

    if roi.dim() == 2:            # (H, W)
        roi = roi[None, None]
    elif roi.dim() == 3:          # (1, H, W)
        roi = roi[None]
    elif roi.dim() != 4:
        raise ValueError(
            f"roi_texture_map must be 2-, 3- or 4-D, got shape {tuple(roi.shape)}"
        )

    if roi.shape[-2:] != tuple(size):
        # bilinear, not nearest: the ROI map is a smooth confidence field, and
        # nearest-neighbour would alias the Gabor energy at an 8x downscale.
        roi = F.interpolate(roi, size=size, mode='bilinear', align_corners=False)

    return roi


class FPNRFR(nn.Module):
    """AnimeInterp RFR taking FPN features and the ROI texture map.

    Differences from `rfr_new.RFR`:

    - No ``self.fnet``.  Feature maps arrive as arguments (FPN p4 per frame).
    - ``ErrorAttention`` widened 6 -> 7 channels for the ROI concat.
    - The attention-gated initialization is actually forwarded into the
      refinement loop.  In the baseline it was computed into a local named
      ``f12init`` and then dropped on the floor — ``forward_pred`` was called
      with the ungated ``flow_init_resize`` instead.  Left as-is, the ROI
      concat above would have had no effect on the output whatsoever.
    - Spatial size is taken from the FPN feature map rather than recomputed as
      ``image // 8``, so the grid can never disagree with the features.
    """

    def __init__(self, args=None, hidden_dim=128, context_dim=128):
        super(FPNRFR, self).__init__()

        if args is None:
            args = _DefaultArgs()
        # matches AnimeInterp's hardcoded values
        args.corr_levels = getattr(args, 'corr_levels', 4) or 4
        args.corr_radius = getattr(args, 'corr_radius', 4) or 4
        args.dropout = getattr(args, 'dropout', 0)
        self.args = args

        self.hidden_dim = hidden_dim
        self.context_dim = context_dim

        # 3 (im18) + 1 (photometric error) + 2 (coarse flow) + 1 (ROI texture)
        self.attention2 = ErrorAttention(7, 1)
        self.update_block = BasicUpdateBlock(self.args, hidden_dim=hidden_dim)

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def initialize_flow(self, fmap):
        """Coordinate grids at the FPN feature resolution.

        Baseline derived this from the image as ``H//8, W//8``.  Taking it from
        the feature map directly removes the assumption that the FPN level and
        the image happen to agree after integer division.
        """
        N, _, H, W = fmap.shape
        coords0 = coords_grid(N, H, W).to(fmap.device)
        coords1 = coords_grid(N, H, W).to(fmap.device)
        return coords0, coords1

    def upsample_flow(self, flow, mask):
        """Upsample flow [H/8, W/8, 2] -> [H, W, 2] by learned convex combination."""
        N, _, H, W = flow.shape
        mask = mask.view(N, 1, 9, 8, 8, H, W)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(8 * flow, [3, 3], padding=1)
        up_flow = up_flow.view(N, 2, 9, 1, 1, H, W)

        up_flow = torch.sum(mask * up_flow, dim=2)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(N, 2, 8 * H, 8 * W)

    def forward(self, image1, image2, p4_0, p4_1, roi_texture_map=None,
                iters=12, flow_init=None, upsample=True, test_mode=False):
        """
        Parameters
        ----------
        image1, image2 : torch.Tensor
            ``(N, 3, H, W)``.  Only used for the photometric error term in the
            init gate — features come from the FPN, not from these.
        p4_0, p4_1 : torch.Tensor
            FPN level p4 per frame, ``(N, 256, H/8, W/8)``.  p4_0 feeds both the
            correlation volume and the context split.
        roi_texture_map : np.ndarray or torch.Tensor or None
            Stage 8 output, ``(H, W)`` in (0, 1).  Resized internally to the p4
            resolution.  ``None`` substitutes a neutral 0.5 field, which keeps
            the module runnable before Stage 8 is wired in.
        flow_init : torch.Tensor or None
            Coarse guidance flow from Stage 7, ``(N, 2, h, w)`` at any
            resolution — rescaled internally to p4's.
        iters : int
            Refinement iteration count.
            # TODO(decision-needed): PIPELINE.md §5 item 1 — the thesis gives no
            # value for T.  12 is AnimeInterp's baseline default, carried over
            # as a placeholder, NOT a thesis-derived choice.  Tune before any
            # results are reported.
        """
        H, W = image1.size()[2:4]
        h8, w8 = p4_0.shape[-2:]

        # ── ROI texture map -> (N, 1, h8, w8) ───────────────────────────────
        if roi_texture_map is None:
            # Neutral field: 0.5 is the sigmoid midpoint, so an absent ROI map
            # neither boosts nor suppresses the gate anywhere.
            roi_8 = torch.full((image1.size(0), 1, h8, w8), 0.5,
                               device=image1.device, dtype=image1.dtype)
        else:
            roi_8 = roi_to_tensor(roi_texture_map, (h8, w8),
                                  device=image1.device, dtype=image1.dtype)
            if roi_8.size(0) != image1.size(0):
                roi_8 = roi_8.expand(image1.size(0), -1, -1, -1)

        # ── Coarse-flow initialization, gated by ErrorAttention ─────────────
        if flow_init is not None:
            flow_init_resize = F.interpolate(flow_init, size=(h8, w8), mode='nearest')

            # rescale displacement magnitudes into the downscaled coordinate frame
            flow_init_resize[:, :1] = flow_init_resize[:, :1].clone() * (w8 * 1.0) / flow_init.size()[3]
            flow_init_resize[:, 1:] = flow_init_resize[:, 1:].clone() * (h8 * 1.0) / flow_init.size()[2]

            if not getattr(self.args, 'not_use_rfr_mask', False):
                im18 = F.interpolate(image1, size=(h8, w8), mode='bilinear', align_corners=False)
                im28 = F.interpolate(image2, size=(h8, w8), mode='bilinear', align_corners=False)

                warp21 = backwarp(im28, flow_init_resize)
                error21 = torch.sum(torch.abs(warp21 - im18), dim=1, keepdim=True)

                # *** ROI texture map concatenated with the coarse-flow init ***
                attn_in = torch.cat([im18, error21, flow_init_resize, roi_8], dim=1)
                gate = torch.exp(-self.attention2(attn_in) ** 2)
                flow_init_gated = gate * flow_init_resize
            else:
                error21 = torch.zeros(image1.size(0), 1, h8, w8,
                                      device=image1.device, dtype=image1.dtype)
                flow_init_gated = flow_init_resize
        else:
            flow_init_gated = None
            error21 = torch.zeros(image1.size(0), 1, h8, w8,
                                  device=image1.device, dtype=image1.dtype)

        # Baseline passed the UNGATED flow_init_resize here and discarded the
        # gated tensor; passing the gated one is what makes the ROI concat
        # above actually reach the refinement loop.
        f12s, f12, f12_init = self.forward_pred(
            p4_0, p4_1, iters, flow_init_gated, upsample, test_mode)

        if getattr(self.args, 'requires_sq_flow', False):
            for ii in range(len(f12s)):
                f12s[ii] = F.interpolate(f12s[ii], size=(H, W), mode='bilinear', align_corners=False)
                f12s[ii][:, :1] = f12s[ii][:, :1].clone() / (1.0 * 8 * w8) * W
                f12s[ii][:, 1:] = f12s[ii][:, 1:].clone() / (1.0 * 8 * h8) * H
            if self.training:
                return f12s
            return [f12s[-1]], f12_init

        f12[:, :1] = f12[:, :1].clone() / (1.0 * 8 * w8) * W
        f12[:, 1:] = f12[:, 1:].clone() / (1.0 * 8 * h8) * H
        f12 = F.interpolate(f12, size=(H, W), mode='bilinear', align_corners=False)

        return f12, f12_init, error21

    def forward_pred(self, fmap1, fmap2, iters=12, flow_init=None,
                     upsample=True, test_mode=False):
        """Core recurrent refinement loop.

        Takes FPN feature maps directly — the baseline ran ``self.fnet`` here
        to produce them.
        """
        fmap1 = fmap1.float().contiguous()
        fmap2 = fmap2.float().contiguous()

        hdim = self.hidden_dim
        cdim = self.context_dim

        corr_fn = CorrBlock(fmap1, fmap2, radius=self.args.corr_radius)

        # ── Context path ────────────────────────────────────────────────────
        # AnimeInterp's dedicated self.cnet is commented out; it reuses fnet on
        # image1 (rfr_new.py:186).  The FPN equivalent is p4 of frame 0, which
        # is 256ch and splits cleanly into [128, 128] — no projection needed.
        with autocast('cuda', enabled=getattr(self.args, 'mixed_precision', False)):
            net, inp = torch.split(fmap1, [hdim, cdim], dim=1)
            net = torch.tanh(net)
            inp = torch.relu(inp)

        coords0, coords1 = self.initialize_flow(fmap1)

        if flow_init is not None:
            coords1 = coords1 + flow_init

        flow_predictions = []
        for itr in range(iters):
            coords1 = coords1.detach()
            if itr == 0:
                if flow_init is not None:
                    # TODO(decision-needed): flow_init is added a second time
                    # here, having already been added above the loop, so the
                    # refinement starts from 2x the coarse displacement.  This
                    # is verbatim AnimeInterp behaviour (rfr_new.py:193-201) and
                    # is left untouched so this refactor's diff stays limited to
                    # the FPN + ROI changes.  Delete this block to apply the
                    # coarse flow exactly once.
                    coords1 = coords1 + flow_init

            corr = corr_fn(coords1)
            flow = coords1 - coords0

            with autocast('cuda', enabled=getattr(self.args, 'mixed_precision', False)):
                net, up_mask, delta_flow = self.update_block(net, inp, corr, flow)

            # F(t+1) = F(t) + delta(t)
            coords1 = coords1 + delta_flow

            if up_mask is None:
                flow_up = upflow8(coords1 - coords0)
            else:
                flow_up = self.upsample_flow(coords1 - coords0, up_mask)

            flow_predictions.append(flow_up)

        return flow_predictions, flow_up, flow_init


class _DefaultArgs:
    """Minimal stand-in for AnimeInterp's argparse namespace."""
    corr_levels = 4
    corr_radius = 4
    dropout = 0
    mixed_precision = False
    not_use_rfr_mask = False
    requires_sq_flow = False
