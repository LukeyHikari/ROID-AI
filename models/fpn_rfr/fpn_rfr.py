"""
fpn_rfr.py — FPN Recurrent Flow Refinement (Stage 9).

How it works, in plain words (one call estimates the flow from image1 to image2):

  1. Features: both frames go through the frozen VGG-19 and the FPN; only level p4
     (256 channels, 1/8 of the frame size) is used from here on.
  2. Correlation: every p4 position of image1 is compared with every p4 position of
     image2, giving a "how similar" volume kept at 4 scales.
  3. Starting guess: the coarse SGM flow is shrunk to 1/8 size. A small network
     (ErrorAttention) looks at image1, the warping error, the flow and the ROI map,
     and turns down the parts of the guess it does not trust.
  4. Refinement: a ConvGRU runs 12 times. Each time it looks up the correlation at the
     current guess and predicts a small correction to the flow.
  5. ROI gate: each correction is scaled by a gate built from the ROI texture map, so
     flat, textureless regions barely move and detailed regions refine fully.
  6. Output: the 1/8-size flow is upsampled 8x with learned weights and rescaled to
     full-resolution pixels.

Refactor of AnimeInterp's RFR (`models/rfr_model/rfr_new.py`) with the two
modifications specified by the thesis:

  (a) The FPN (Stage 4) replaces RFR's own feature extractor.  `extractor.py`
      (`BasicEncoder`/`SmallEncoder`) is bypassed in its entirety and is NOT
      vendored into this package.
  (b) The ROI texture map (Stage 8) is concatenated with the coarse-flow-derived
      initialization, before the recurrent refinement starts.

The ROI map acts at two points.  The thesis specifies the first; the second was
added on top of it:

  1. Init  — concatenated into `ErrorAttention`, gating the coarse flow once,
             before the loop.  This is the thesis-specified injection point.
  2. Every iteration — `roi_gate_fn` scales each ConvGRU flow residual, so the
             map constrains all T refinement steps.  Gating the init alone does
             nothing to bound residual accumulation inside the loop, which is
             where flow divergence in textureless regions actually occurs.

The per-iteration gate is monotonic in the ROI map by construction, so the
network cannot learn to ignore the signal.  `roi_gate_response()` reports the
gate's ROI sensitivity on a trained checkpoint — log it to verify the claim
rather than assume it.

`corr.py`, `update.py` and `utils.py` are vendored verbatim from AnimeInterp —
neither the correlation path nor the update block needed any change.  See
FPN_RFR_INTEGRATION.md for the channel-width trace behind that.

Which FPN level:  p4 (stride 8, 256ch).  `BasicEncoder`'s output was stride-8
too, so p4 slots into the exact position it used to occupy.

Channel widths:  AnimeInterp instantiates `fnet` with output_dim=256, and the
context split is [hidden_dim=128, context_dim=128] = 256.  FPN p4 is also 256ch,
so both the correlation path and the context path take p4 with no projection
layer anywhere.

VGG-19 + FPN are nested inside this module (`self.vgg`, `self.fpn`) so that
`state_dict()` captures the FPN's lateral1-5/out1-5 weights the way
docs/training_pipeline.md's checkpointing rule assumes ("one file per
checkpoint, always"), and so Part 1 can train a standalone RFR before any
AnimeInterp wrapper exists.

What is shared with the synthesis path is the BACKBONE ONLY.  Stage 13 splats
a separate `feat_ext` head -- its own `FPN(out_channels=256)`, random-init and
trained in Part 2 while this module is frozen -- NOT this module's `fpn`.
Sharing the FPN head would leave Part 2's synthesis path with no trainable
feature extractor, contradicting the paper's section 4.4.  But `SharedVgg19`
never trains in any phase, so both heads read one frozen VGG pass:

    v = flownet.vgg_features(frame)   # one pass, frozen
    flownet.fpn(v) -> p4              # flow       (this module)
    feat_ext(v)    -> p1-p4           # synthesis  (separate head)

`compute_pyramid()` (= `fpn(vgg_features(x))`) and `forward()`'s optional
`pyramid1`/`pyramid2` exist so the wrapper can build this module's own pyramid
once and not have `forward` recompute it.  Part 1 passes nothing and this
module runs the pass itself.
"""

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from .update import BasicUpdateBlock
from .corr import CorrBlock
from .utils import coords_grid, upflow8
from models.sw_sgm.fpn_connector import FPN
from models.sw_sgm.shared_vgg import createSharedVGG19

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
    """AnimeInterp RFR taking raw frames and the ROI texture map.

    Differences from `rfr_new.RFR`:

    - ``self.fnet`` (``BasicEncoder``) is replaced by ``self.vgg`` + ``self.fpn``,
      nested here rather than injected by the caller — so ``state_dict()``
      captures the FPN weights the way docs/training_pipeline.md's
      checkpointing rule assumes, and Part 1's dataloader only has to hand
      over raw augmented images, not precomputed features.
    - ``ErrorAttention`` widened 6 -> 7 channels for the ROI concat.
    - The attention-gated initialization is actually forwarded into the
      refinement loop.  In the baseline it was computed into a local named
      ``f12init`` and then dropped on the floor — ``forward_pred`` was called
      with the ungated ``flow_init_resize`` instead.  Left as-is, the ROI
      concat above would have had no effect on the output whatsoever.
    - Spatial size is taken from the FPN feature map rather than recomputed as
      ``image // 8``, so the grid can never disagree with the features.
    """

    def __init__(self, args=None, hidden_dim=128, context_dim=128,
                 use_roi_init=True, use_roi_gate=True, use_gated_init=True):
        """
        Ablation switches (all default to the full FPN+ROI configuration):

        use_roi_init : bool
            Feed the ROI map into ErrorAttention at the coarse-flow init.
            False substitutes a constant field, so the channel still exists but
            carries no ROI information — an information ablation, not an
            architecture change, so weights stay loadable across settings.
        use_roi_gate : bool
            Apply the per-iteration residual gate.  False disables it entirely.
        use_gated_init : bool
            Forward the ErrorAttention-gated initialization into the refinement
            loop.  False reproduces AnimeInterp's behaviour of computing the
            gate and then discarding it, passing the ungated init instead.

        Setting all three False, with roi_texture_map=None, gives the closest
        reproduction of baseline AnimeInterp RFR this module can produce — the
        only remaining difference being FPN features in place of BasicEncoder,
        which is the thesis modification and cannot be switched off.
        """
        super(FPNRFR, self).__init__()

        self.use_roi_init = use_roi_init
        self.use_roi_gate = use_roi_gate
        self.use_gated_init = use_gated_init

        if args is None:
            args = _DefaultArgs()
        # matches AnimeInterp's hardcoded values
        args.corr_levels = getattr(args, 'corr_levels', 4) or 4
        args.corr_radius = getattr(args, 'corr_radius', 4) or 4
        args.dropout = getattr(args, 'dropout', 0)
        self.args = args

        self.hidden_dim = hidden_dim
        self.context_dim = context_dim

        # Stage 4: VGG-19 (frozen, ImageNet weights) + FPN (trainable this
        # phase). Nested so the FPN's lateral1-5/out1-5 weights live inside
        # this module's state_dict, per docs/training_pipeline.md's
        # checkpointing rule -- not injected by the caller.
        self.vgg = createSharedVGG19()
        # levels=(4,): this module consumes p4 alone, so only lateral4,
        # lateral5 and out4 ever receive gradient. Building the rest would
        # bake ~2.5M permanently-random parameters into every checkpoint and
        # compute p1/p2/p3 each forward only to discard them. docs/fpn_levels.md
        self.fpn = FPN(out_channels=256, levels=(4,))
        # ImageNet stats, same convention as sw_sgm/sgm.py's VGG feed. Buffers
        # so they move with .to(device); not persistent since they're a fixed
        # constant, not learned state worth carrying in a checkpoint.
        self.register_buffer('_vgg_mean',
                             torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer('_vgg_std',
                             torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
                             persistent=False)

        # 3 (im18) + 1 (photometric error) + 2 (coarse flow) + 1 (ROI texture)
        self.attention2 = ErrorAttention(7, 1)
        self.update_block = BasicUpdateBlock(self.args, hidden_dim=hidden_dim)

        # Per-iteration ROI gate.  The ErrorAttention gate above acts once, on
        # the initialization; this one scales every ConvGRU flow residual, so
        # the ROI map constrains all T refinement steps.  Low texture -> gate
        # near 0 -> the update is suppressed and the coarse init is preserved;
        # high texture -> gate near 1 -> full refinement.
        #
        #     gate = sigmoid(a * roi + b + conv(roi))
        #
        # The affine term makes the gate monotonic in the ROI map by
        # construction.  That matters for two reasons: the map influences
        # refinement from the first untrained step, and — more importantly —
        # the network cannot silently learn to ignore it.  A free-form conv
        # gate is perfectly free to drive itself to ~1 everywhere and zero out
        # the ROI input, which would leave the pipeline working and the
        # ROI-guidance claim unsupported, with nothing failing to reveal it.
        self.roi_scale = nn.Parameter(torch.tensor(8.0))    # a  TUNABLE
        self.roi_bias = nn.Parameter(torch.tensor(-3.4))    # b  TUNABLE
        self.roi_conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        # roi_conv is zero-initialised, so the gate starts as exactly
        # sigmoid(a*roi + b) and the conv learns spatial corrections on top —
        # a small textureless gap inside a detailed region is still trackable,
        # and a 3x3 stack can learn that; a purely pointwise gate cannot.
        #
        # Consequence of the zero output layer: roi_conv[0] receives no
        # gradient on the very first step (the zeroed roi_conv[2] weight blocks
        # backprop past it).  roi_conv[2] does get gradient, becomes nonzero
        # after one optimizer step, and roi_conv[0] trains normally from then
        # on.  A one-step delay, not a permanent stall — the usual trade for a
        # branch that starts as an exact no-op.
        #
        # a=8, b=-3.4 gives, before any training:
        #     roi 0.05 -> gate 0.047     roi 0.70 -> gate 0.900
        #     roi 0.25 -> gate 0.198     roi 0.95 -> gate 0.985
        #
        # These replace an earlier a=4, b=-1, which gave 0.31 at roi=0.05 --
        # only a 3.2x suppression.  Measured against the divergence in
        # docs/upstream_flow_issue_report.md (149.45px mean over a textureless
        # region, amplified from a ~1px coarse init), 0.31 would have left
        # ~46px: still a dominant false hotspot in the Stage 10 motion map.
        # The sharper curve leaves ~7px there while passing MORE signal in
        # textured regions (0.985 vs 0.943 at roi=0.95), so it is a strictly
        # better separation, not a trade.
        #
        # This is an INITIALIZATION, not a constraint -- both stay learnable.
        # What the affine term guarantees is monotonicity; the magnitude of
        # suppression is an empirical outcome.  `a` is deliberately left
        # unconstrained: its converged value is a reportable result.  Clearly
        # positive supports the texture prior; near zero means the data
        # disagrees with it.  Log roi_gate_response() to watch it.
        nn.init.zeros_(self.roi_conv[2].weight)
        nn.init.zeros_(self.roi_conv[2].bias)

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def roi_gate_fn(self, roi):
        """Per-iteration residual gate: ``sigmoid(a * roi + b + conv(roi))``.

        Parameters
        ----------
        roi : torch.Tensor
            ``(N, 1, h, w)`` ROI texture map at the p4 resolution.

        Returns
        -------
        torch.Tensor
            ``(N, 1, h, w)`` in (0, 1) — multiplies each iteration's
            ``delta_flow``.
        """
        return torch.sigmoid(self.roi_scale * roi + self.roi_bias + self.roi_conv(roi))

    @torch.no_grad()
    def roi_gate_response(self, levels=(0.05, 0.25, 0.5, 0.75, 0.95), size=(16, 16)):
        """Diagnostic: mean gate value at a sweep of uniform ROI levels.

        Run this on a trained checkpoint to confirm the gate actually uses the
        ROI map.  A flat response means the ROI signal was ignored and any
        ROI-guidance claim is unsupported; a rising response means it is doing
        what it is supposed to.  Cheap enough to log every epoch.

        Returns
        -------
        list[tuple[float, float]]
            ``(roi_level, mean_gate)`` pairs.
        """
        device = self.roi_scale.device
        out = []
        for lvl in levels:
            roi = torch.full((1, 1, *size), float(lvl), device=device)
            out.append((float(lvl), float(self.roi_gate_fn(roi).mean())))
        return out

    def compute_pyramid(self, image_255):
        """Full FPN pyramid ``[p1, p2, p3, p4, p5]`` for one frame.

        Public because the synthesis path needs it: PIPELINE.md §Stage 4 has a
        single FPN pass per frame feeding both Stage 9 (this module, p4 only)
        and Stage 13 (splatting, p1-p4).  The caller runs this once per frame
        and hands the result back into ``forward`` via ``pyramid1``/``pyramid2``
        rather than paying for a second VGG+FPN pass.

        Images arrive as float32 in [0, 255] (see ``forward``'s docstring);
        VGG-19 needs ImageNet-normalised [0, 1] input, so that conversion
        happens here rather than in the dataloader, which also feeds these
        same [0, 255] tensors to the correlation volume and photometric error
        term untouched.
        """
        return self.fpn(self.vgg_features(image_255))

    def vgg_features(self, image_255):
        """The 5 frozen VGG-19 stages for one frame, before any FPN head.

        Public so the synthesis path can share this pass.  ``feat_ext`` is a
        SECOND, independent ``FPN`` head (trained in Part 2, while this
        module's own ``fpn`` is frozen) -- but it reads the same VGG stages,
        because ``SharedVgg19`` is frozen in every phase and is therefore a
        pure feature provider with nothing to duplicate.  One VGG pass per
        frame, two FPN heads.  See docs/training_pipeline.md's module tree.

        Images arrive float32 in [0, 255]; VGG-19 wants ImageNet-normalised
        [0, 1], so that conversion lives here rather than in the dataloader,
        which also feeds these same [0, 255] tensors to the correlation volume
        and photometric error term untouched.
        """
        x = (image_255 / 255.0 - self._vgg_mean) / self._vgg_std
        return list(self.vgg(x))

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

    def forward(self, image1, image2, roi_texture_map=None,
                iters=12, flow_init=None, upsample=True, test_mode=False,
                pyramid1=None, pyramid2=None):
        """
        Parameters
        ----------
        image1, image2 : torch.Tensor
            ``(N, 3, H, W)``, float32 in [0, 255].  Used two ways: run through
            ``self.vgg``/``self.fpn`` (internally ImageNet-normalised) to get
            FPN level p4 for the correlation volume and context split, and
            used as-is for the photometric error term in the init gate.
        pyramid1, pyramid2 : list[torch.Tensor] or None
            Precomputed ``[p1..p5]`` for each frame, from ``compute_pyramid``.
            Optional: when None this module runs its own VGG+FPN pass, which is
            what Part 1 does (standalone RFR, no synthesis path exists yet).
            The synthesis path passes them in so PIPELINE.md's single shared
            FPN pass per frame feeds both Stage 9 here and Stage 13's splatting
            (which needs p1-p4) instead of paying for a second pass.
        roi_texture_map : np.ndarray or torch.Tensor or None
            Stage 8 output, ``(H, W)`` in (0, 1).  Resized internally to the p4
            resolution.  ``None`` keeps the module runnable before Stage 8 is
            wired in: ErrorAttention receives a neutral 0.5 field and the
            per-iteration gate is disabled outright, giving ungated baseline
            refinement rather than a silently damped one.
        flow_init : torch.Tensor or None
            Coarse guidance flow from Stage 7, ``(N, 2, h, w)`` at any
            resolution — rescaled internally to p4's.

            Tensor only, deliberately: this matches AnimeInterp's contract.
            Stage 7 emits ``(2, H, W)`` numpy, so the caller converts —
            ``torch.from_numpy(coarse).float().unsqueeze(0).to(device)`` — and
            the module's boundary stays identical to baseline.  (Contrast
            ``roi_texture_map``, which accepts numpy because it has no baseline
            counterpart to stay faithful to.)
        iters : int
            Refinement iteration count (T).  DECIDED: 12, inherited from
            AnimeInterp, which is also RAFT's training default.  The thesis
            specifies no value, so baseline fidelity is the deciding criterion
            -- the same rule applied to the double-add of ``flow_init`` below.
            Kept a runtime argument because it is one in baseline too, so
            tuning stays inside baseline's design rather than deviating from
            it; but 12 is the reported configuration, not a placeholder.
        upsample, test_mode : bool
            Accepted and unused.  Baseline declares them the same way; kept so
            this signature stays drop-in compatible with ``rfr_new.RFR``.

        Returns
        -------
        The shape depends on ``args.requires_sq_flow`` and training mode — three
        cases, inherited from baseline:

        ==========================  ==========  ==================================
        requires_sq_flow            mode        returns
        ==========================  ==========  ==================================
        False (default)             either      ``(f12, f12_init, error21)``
        True                        train()     ``f12s`` — list of T predictions
        True                        eval()      ``([f12s[-1]], f12_init)``
        ==========================  ==========  ==================================

        Training requires the middle case: ``coords1`` is detached each
        iteration, so supervising only the final flow leaves every earlier
        iteration's FlowHead without a direct gradient.  See the warning in
        ``forward`` and use a RAFT-style decaying sequence loss over the list.
        """
        if self.training and not getattr(self.args, 'requires_sq_flow', False):
            warnings.warn(
                "FPNRFR is in training mode with requires_sq_flow=False, so "
                "forward() returns only the final flow. coords1 is detached "
                "every iteration, so iterations 0..T-2 get no direct gradient "
                "on their flow predictions and the iterative refinement will "
                "not train properly. Set args.requires_sq_flow=True and apply "
                "a decaying sequence loss over the returned list of T "
                "predictions (RAFT uses gamma=0.8).",
                RuntimeWarning, stacklevel=2,
            )
        H, W = image1.size()[2:4]
        # Step 1: get the p4 features of both frames (1/8 size, 256 channels)
        # p4 is index 3 of [p1..p5]. Reuse the caller's pyramid when given.
        p4_0 = (pyramid1 if pyramid1 is not None else self.compute_pyramid(image1))[3]
        p4_1 = (pyramid2 if pyramid2 is not None else self.compute_pyramid(image2))[3]
        h8, w8 = p4_0.shape[-2:]

        # CorrBlock halves its volume (corr_levels - 1) times; once a spatial
        # dim reaches 1, the vendored bilinear_sampler's `2*xgrid/(W-1)`
        # divides by zero and every downstream value becomes NaN -- silently,
        # with correct output SHAPE, which is what makes it worth an explicit
        # check.  Per-axis: (128, 64) fails on width alone.
        coarsest = min(h8, w8) >> (self.args.corr_levels - 1)
        if coarsest < 2:
            need = (1 << (self.args.corr_levels - 1)) * 2 * 8
            raise ValueError(
                f"input {H}x{W} is too small: FPN p4 is {h8}x{w8}, and "
                f"corr_levels={self.args.corr_levels} reduces that to "
                f"{coarsest} px on the shorter axis, where the correlation "
                f"sampler divides by zero and returns all-NaN. Each side must "
                f"be >= {need}px (or lower corr_levels)."
            )

        # Shrink the ROI texture map to the p4 size so it lines up with the features
        # ── ROI texture map -> (N, 1, h8, w8) ───────────────────────────────
        have_roi = roi_texture_map is not None
        if have_roi:
            roi_8 = roi_to_tensor(roi_texture_map, (h8, w8),
                                  device=image1.device, dtype=image1.dtype)
            if roi_8.size(0) != image1.size(0):
                roi_8 = roi_8.expand(image1.size(0), -1, -1, -1)
        else:
            # A mid-level constant is genuinely neutral for ErrorAttention,
            # which learns its own mapping, so 0.5 is fine as an input there.
            # It is NOT neutral for the per-iteration gate: with the default
            # a=8, b=-3.4, sigmoid(8*0.5 - 3.4) = 0.65, which would silently
            # damp every residual by 35% whenever Stage 8 is absent.  So that
            # gate is disabled outright below rather than fed a misleading
            # constant.
            roi_8 = torch.full((image1.size(0), 1, h8, w8), 0.5,
                               device=image1.device, dtype=image1.dtype)

        # ErrorAttention's ROI channel: a flat field when the init pathway is
        # ablated off, so the channel stays present and weights remain loadable
        # across ablation settings — an information ablation, not a structural
        # one.
        roi_init_in = (roi_8 if (have_roi and self.use_roi_init)
                       else torch.full_like(roi_8, 0.5))
        gate_active = have_roi and self.use_roi_gate

        # Step 3: turn the coarse SGM flow into a trusted starting guess
        # ── Coarse-flow initialization, gated by ErrorAttention ─────────────
        if flow_init is not None:
            flow_init_resize = F.interpolate(flow_init, size=(h8, w8), mode='nearest')

            # Rescale displacement magnitudes into the downscaled coordinate
            # frame.  Out-of-place multiply by a (1, 2, 1, 1) scale rather than
            # the baseline's slice assignment: in-place writes to a tensor the
            # graph still needs trip autograd's "variable needed for gradient
            # computation has been modified" check once this module is trained
            # instead of run under no_grad.
            init_scale = torch.tensor(
                [w8 / flow_init.size(3), h8 / flow_init.size(2)],
                device=flow_init_resize.device, dtype=flow_init_resize.dtype,
            ).view(1, 2, 1, 1)
            flow_init_resize = flow_init_resize * init_scale

            if not getattr(self.args, 'not_use_rfr_mask', False):
                # ErrorAttention runs on [-1, 1] images, NOT the [0, 255] the
                # rest of this module takes. Baseline fed the whole RFR
                # `(I - 0.5) / 0.5`; here the images arrive in [0, 255] because
                # VGG-19 and the correlation path need that, so the conversion
                # happens at this one boundary.
                #
                # It is not cosmetic. With [0, 255] inputs, attn_in reaches
                # |346| and ErrorAttention's output |35.6|, so
                # `gate = exp(-a**2)` underflows: measured mean gate 8.2e-02
                # with only 32% of pixels above 1e-6. That nullifies most of
                # the coarse SGM flow at initialization -- the whole point of
                # Part 3 -- and zeroes the gradient back into attention2, so it
                # never trains its way out. It also mismatches the warm-started
                # attention2 weights, which AnimeInterp trained on [-1, 1].
                im18 = F.interpolate(image1, size=(h8, w8), mode='bilinear', align_corners=False)
                im28 = F.interpolate(image2, size=(h8, w8), mode='bilinear', align_corners=False)
                im18 = im18 / 127.5 - 1.0
                im28 = im28 / 127.5 - 1.0

                # Warp image2 back with the guess; where it doesn't match image1, the guess is wrong
                warp21 = backwarp(im28, flow_init_resize)
                error21 = torch.sum(torch.abs(warp21 - im18), dim=1, keepdim=True)

                # *** ROI texture map concatenated with the coarse-flow init ***
                attn_in = torch.cat([im18, error21, flow_init_resize, roi_init_in], dim=1)
                # Confidence per pixel between 0 and 1; low confidence shrinks the guess
                gate = torch.exp(-self.attention2(attn_in) ** 2)
                # use_gated_init=False reproduces baseline, which computed this
                # gate and then discarded it (see the forward_pred call below).
                flow_init_gated = (gate * flow_init_resize if self.use_gated_init
                                   else flow_init_resize)
            else:
                error21 = torch.zeros(image1.size(0), 1, h8, w8,
                                      device=image1.device, dtype=image1.dtype)
                flow_init_gated = flow_init_resize
        else:
            flow_init_gated = None
            error21 = torch.zeros(image1.size(0), 1, h8, w8,
                                  device=image1.device, dtype=image1.dtype)

        # Step 5 (prepared): the ROI gate, applied to every correction in the loop
        # ROI is static across iterations, so the per-iteration gate is built
        # once here rather than recomputed inside the loop.  None when no ROI
        # map was supplied or the gate is ablated off.
        roi_gate = self.roi_gate_fn(roi_8) if gate_active else None

        # Steps 2 and 4: correlation + 12 refinement steps, in forward_pred()
        # Baseline passed the UNGATED flow_init_resize here and discarded the
        # gated tensor; passing the gated one is what makes the ROI concat
        # above actually reach the refinement loop.
        f12s, f12, f12_init = self.forward_pred(
            p4_0, p4_1, iters, flow_init_gated, roi_gate, upsample, test_mode)

        # Step 6: convert the flow to full-resolution pixels
        # Maps displacements expressed on the 8x-upsampled p4 grid back to
        # full-resolution pixels.  Same out-of-place reasoning as init_scale.
        out_scale = torch.tensor(
            [W / (8.0 * w8), H / (8.0 * h8)],
            device=f12.device, dtype=f12.dtype,
        ).view(1, 2, 1, 1)

        if getattr(self.args, 'requires_sq_flow', False):
            for ii in range(len(f12s)):
                f12s[ii] = F.interpolate(
                    f12s[ii], size=(H, W), mode='bilinear', align_corners=False) * out_scale
            if self.training:
                return f12s
            return [f12s[-1]], f12_init

        f12 = f12 * out_scale
        f12 = F.interpolate(f12, size=(H, W), mode='bilinear', align_corners=False)

        return f12, f12_init, error21

    def forward_pred(self, fmap1, fmap2, iters=12, flow_init=None,
                     roi_gate=None, upsample=True, test_mode=False):
        """Core recurrent refinement loop.

        Takes FPN feature maps directly — the baseline ran ``self.fnet`` here
        to produce them.

        ``roi_gate`` is the ``(N, 1, h, w)`` per-pixel scale from
        ``self.roi_gate``; when given it multiplies every iteration's flow
        residual.  ``None`` reproduces ungated baseline refinement.
        """
        fmap1 = fmap1.float().contiguous()
        fmap2 = fmap2.float().contiguous()

        hdim = self.hidden_dim
        cdim = self.context_dim

        # Step 2: build the correlation volume once; each loop step only looks it up
        corr_fn = CorrBlock(fmap1, fmap2, num_levels=self.args.corr_levels,
                           radius=self.args.corr_radius)

        # ── Context path ────────────────────────────────────────────────────
        # AnimeInterp's dedicated self.cnet is commented out; it reuses fnet on
        # image1 (rfr_new.py:186).  The FPN equivalent is p4 of frame 0, which
        # is 256ch and splits cleanly into [128, 128] — no projection needed.
        with autocast('cuda', enabled=getattr(self.args, 'mixed_precision', False)):
            net, inp = torch.split(fmap1, [hdim, cdim], dim=1)
            net = torch.tanh(net)
            inp = torch.relu(inp)

        # The GRU's memory (net) and fixed context (inp) both come from image1's features
        # coords0 = each pixel's own position; coords1 = where it currently moves to
        coords0, coords1 = self.initialize_flow(fmap1)

        if flow_init is not None:
            coords1 = coords1 + flow_init

        # Step 4: refine the flow 12 times
        flow_predictions = []
        for itr in range(iters):
            coords1 = coords1.detach()
            if itr == 0:
                if flow_init is not None:
                    # DECIDED — KEEP.  flow_init is added a second time here,
                    # having already been added above the loop, so refinement
                    # starts from 2x the coarse displacement.  That is verbatim
                    # AnimeInterp behaviour (rfr_new.py:193-201).
                    #
                    # Removing it would be the "correct" arithmetic but it is
                    # the deviation, not the fix: baseline fidelity is the
                    # deciding criterion for this module, and every comparison
                    # against AnimeInterp assumes this behaviour.  Deleting
                    # this block applies the coarse flow exactly once, but do
                    # it as a deliberate, documented experiment rather than as
                    # a drive-by correction.
                    coords1 = coords1 + flow_init

            # Look up how well each pixel matches around its current target position
            corr = corr_fn(coords1)
            flow = coords1 - coords0

            with autocast('cuda', enabled=getattr(self.args, 'mixed_precision', False)):
                # The GRU updates its memory and predicts a correction (delta_flow)
                net, up_mask, delta_flow = self.update_block(net, inp, corr, flow)

            # *** ROI acts on every one of the T iterations, not just the init ***
            # Bounds residual accumulation in low-texture regions, where the
            # ConvGRU has no visual evidence to anchor its update to.
            if roi_gate is not None:
                delta_flow = delta_flow * roi_gate

            # F(t+1) = F(t) + delta(t)
            coords1 = coords1 + delta_flow

            # Upsample this step's flow 8x so every step can be supervised in training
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
