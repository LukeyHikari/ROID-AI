"""ROIDAI.py -- the full interpolation model (Stages 9-15).

Refactor of AnimeInterp's `models/AnimeInterp.py` into this repo's pipeline.
Same skeleton -- flow, warp features, synthesise -- with the project's
modifications wired in:

  Stage 9   flownet is `FPNRFR`, not baseline RFR: VGG-19 + FPN replace the
            BasicEncoder feature extractor, and the ROI texture map guides
            refinement.
  Stage 10  ROI motion map, derived from the fine flow this module just
            produced.
  Stage 11  fused ROI map = alpha*texture + (1-alpha)*motion.
  Stage 13  softsplat warps the FPN feature levels p1/p2/p3 together with
            AnimeInterp's 3-scale CNN features (option 3, below).
  Stage 14  GridNet is DCNv2-based and ROI-modulated, at AnimeInterp's
            full / 1/2 / 1/4 layout, and also sees warp-hole masks.
  Stage 15  Laplacian blend against an FPN-derived RGB reconstruction --
            baseline has no equivalent and returns GridNet's output directly.

Synthesis features (option 3): AnimeInterp's small CNN extractor (`ai_feat`,
32/64/96 channels at full/half/quarter) plus the synthesis FPN head
(`feat_ext`, p1/p2/p3). Both are forward-warped; the FPN levels enter GridNet
through zero-initialised 1x1 projections added to the CNN features. With
`ai_feat` and `synnet` loaded from AnimeInterp (`train/warmstart.py`
`load_animeinterp_synthesis`), the untrained model therefore starts as
AnimeInterp's synthesis on our flow -- measured 29.67 dB on 40 validation
clips against 28.68 for the old Part 2 model -- and training decides how much
the FPN features add.

Neutral-at-initialisation pieces, so that starting point is not disturbed:
the FPN projections (zero), GridNet's ROI mask scaling (`roi_gate`, off), the
hole-mask input channels (zero weights), and the blend weight
(`blend_gate`, which starts ~0.998 on GridNet).

Feature extractors share ONE frozen VGG-19 pass per frame. `flownet.fpn` feeds
the flow path; `feat_ext` is a separate head, trained in Part 2 while
`flownet` is frozen. Sharing the FPN head instead would leave Part 2 with no
trainable FPN, contradicting the paper's section 4.4 ("fix the weights of RFR
to train the rest parts of proposed network").

Input convention: `I0`/`I1` arrive **normalised** by the dataloader, per
docs/training_pipeline.md Parts 2-3 (`mean=[0.429, 0.431, 0.397]`,
`std=[1, 1, 1]`), and the output is returned in that same space, so trainers,
losses and evaluation are unchanged. Internally:
  - `FPNRFR`/VGG get [0, 255] via `(x * std + mean) * 255`;
  - the synthesis path works in plain [0, 1] RGB, and `ai_feat` gets [-1, 1],
    which is the convention AnimeInterp's released weights were trained with
    (found by search: 48-51 dB still-frame copy, against 11 dB otherwise).

GPU only: `ModuleSoftsplat` is a cupy/CUDA kernel with no CPU path, so
`forward` requires CUDA tensors.

Baseline deviations that are deliberate, for the record:
  - `dflow` is gone; `models/synthesis/flow_scaling.py` owns flow rescaling and
    does it out-of-place (baseline's in-place `tmp[:, :1] = ...` trips autograd
    once this is trained rather than run under no_grad).
  - the splat-normalise step is out-of-place for the same reason.
  - no `.cuda()` literals; tensors follow their input's device.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fpn_rfr import FPNRFR
from models.roi.roi_fusion import fuse_roi_maps
from models.roi.roi_p2 import get_roi_motion_map_torch
from models.sw_sgm.fpn_connector import FPN
from models.sw_sgm.softsplat import ModuleSoftsplat as ForwardWarp
from models.synthesis.flow_scaling import scale_flows_for_pyramid
from models.synthesis.gridnet import GridNet
from models.synthesis.laplacian import FPNToRGB, LaplacianBlend

# docs/training_pipeline.md Parts 2-3 [LOCKED]
MEAN = (0.429, 0.431, 0.397)
STD = (1.0, 1.0, 1.0)

# FPN levels warped for synthesis, indices into [p1..p5]: full, 1/2, 1/4 input
# resolution, matching ai_feat's three levels. p1 also feeds Stage 15's blend.
SYNTH_LEVELS = (0, 1, 2)     # p1, p2, p3
AI_CHANNELS = (32, 64, 96)


class AnimeInterpFeatures(nn.Module):
    """AnimeInterp's `FeatureExtractor`, same module names so its weights load
    by key. Input RGB in [-1, 1]; returns [full, 1/2, 1/4] at 32/64/96 channels."""

    def __init__(self):
        super().__init__()
        chans = [(3, 32, 1), (32, 32, 1), (32, 64, 2), (64, 64, 1), (64, 96, 2), (96, 96, 1)]
        for i, (a, b, stride) in enumerate(chans, 1):
            setattr(self, f'conv{i}', nn.Conv2d(a, b, 3, stride=stride, padding=1))
            setattr(self, f'prelu{i}', nn.PReLU())

    def forward(self, x):
        x = self.prelu1(self.conv1(x))
        x1 = self.prelu2(self.conv2(x))
        x = self.prelu3(self.conv3(x1))
        x2 = self.prelu4(self.conv4(x))
        x = self.prelu5(self.conv5(x2))
        x3 = self.prelu6(self.conv6(x))
        return [x1, x2, x3]


def _gate(gate, roi):
    """``1 - sigmoid(gate) * (1 - roi)``: 1 (ignore the map) at a very negative
    gate, ``roi`` itself at a very positive one."""
    return 1.0 - torch.sigmoid(gate) * (1.0 - roi)


class ROIDAI(nn.Module):
    """Two gengas in, one douga out.

    forward(I0, I1, F12i, F21i, t, roi_texture_map=None)
        -> (final_douga, F12, F21, F12in, F21in)

    ``[0]`` is the RGB output, matching what both trainers pass to their loss.
    """

    def __init__(self, path=None, args=None, alpha=0.4, iters=12,
                 mean=MEAN, std=STD, blend_levels=5):
        super().__init__()
        self.alpha = alpha          # Stage 11 texture weight; motion gets 1-alpha
        self.iters = iters          # Stage 9 refinement count T

        self.flownet = FPNRFR(args)                 # Stage 9 (nested VGG + flow FPN)
        # Synthesis FPN head: p1/p2/p3 only, so no output conv goes untrained.
        self.feat_ext = FPN(out_channels=256, levels=tuple(i + 1 for i in SYNTH_LEVELS))
        self.ai_feat = AnimeInterpFeatures()
        # One projection per level, shared by both warp directions so the
        # model stays symmetric under the triplet reversal both trainers use.
        # Zero-init: the FPN adds nothing until training finds it useful.
        self.fpn_proj = nn.ModuleList(nn.Conv2d(256, c, 1) for c in AI_CHANNELS)
        for proj in self.fpn_proj:
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
        self.fwarp = ForwardWarp('summation')       # Stage 13
        # Head inputs: 2 warped RGB + 2 hole masks = 8, then both directions
        # of each feature level. The hole channels start at zero weight.
        self.synnet = GridNet(8, 2 * AI_CHANNELS[0], 2 * AI_CHANNELS[1], 2 * AI_CHANNELS[2], 3)
        with torch.no_grad():
            self.synnet.residual_model_head.conv1.deform_conv.weight[:, 6:] = 0.0
        self.fpn_to_rgb = FPNToRGB(256, 3)          # Stage 15 blend counterpart
        self.blend = LaplacianBlend(num_levels=blend_levels)
        # Blend weight = _gate(blend_gate, roi): ~1 (all GridNet) at -6, so the
        # blend starts neutral; training moves it toward the ROI map.
        self.blend_gate = nn.Parameter(torch.tensor(-6.0))

        # For undoing the dataloader's normalisation -- see the module
        # docstring. Buffers so they follow .to(device); not persistent
        # because they are a fixed constant, not learned state.
        self.register_buffer('_mean', torch.tensor(mean).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer('_std', torch.tensor(std).view(1, 3, 1, 1),
                             persistent=False)

        if path is not None:
            # Baseline stored DataParallel-wrapped keys ("module.<name>");
            # strict=False because that checkpoint predates feat_ext/synnet.
            raw = torch.load(path, map_location='cpu')
            state = {k[7:] if k.startswith('module.') else k: v
                     for k, v in raw.items()}
            self.flownet.load_state_dict(state, strict=False)

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _as_bt(t, batch, device, dtype):
        """``t`` as ``(N, 1, 1, 1)`` -- Part 2 passes a tensor, Part 3 a float."""
        if not torch.is_tensor(t):
            t = torch.tensor(float(t), device=device, dtype=dtype)
        t = t.to(device=device, dtype=dtype).reshape(-1)
        if t.numel() == 1:
            t = t.expand(batch)
        return t.view(-1, 1, 1, 1)

    def _splat_normalised(self, feat, flow, with_coverage=False):
        """Softsplat ``feat`` by ``flow``, then divide by the splatted ones.

        With ``with_coverage`` also returns the splatted ones, (N, 1, H, W):
        0 where nothing landed (a warp hole), ~1 where one source pixel did.

        Baseline's normalisation, written out-of-place: it wrote
        ``x[norm > 0] = x.clone()[norm > 0] / norm[norm > 0]``, which mutates a
        tensor autograd still needs. ``clamp_min`` reproduces the "leave holes
        alone" behaviour without the masked assignment -- where nothing
        splatted, ``feat`` is already 0, so 0/1e-6 = 0.
        """
        # softsplat asserts contiguity on its inputs. Training never trips
        # this because DataLoader collation stacks into fresh contiguous
        # storage, and full-frame inference happened to be saved by _pad_to
        # (F.pad returns contiguous) -- but a hand-built tensor at a size
        # already divisible by 8 reaches here straight off
        # to_image_tensor's .permute(), which is a non-contiguous view, and
        # the assert fires. Normalise here rather than relying on the caller.
        # float32: the cupy kernel only takes float, which matters under autocast.
        feat = feat.float().contiguous()
        flow = flow.float().contiguous()
        warped = self.fwarp(feat, flow)
        norm = self.fwarp(torch.ones_like(feat[:, :1]), flow)
        out = warped / norm.clamp_min(1e-6)
        return (out, norm) if with_coverage else out

    def _roi_at_t(self, roi, flow_0, flow_1):
        """Move the ROI map from the input frames to time t.

        The map is built on the input frames, but GridNet and the blend work on
        the frame at t. Splat it along both directions and take the max where
        both land, whichever landed otherwise, and the unwarped map in holes.
        """
        w0, c0 = self._splat_normalised(roi, flow_0, with_coverage=True)
        w1, c1 = self._splat_normalised(roi, flow_1, with_coverage=True)
        c0, c1 = c0 > 1e-6, c1 > 1e-6
        return torch.where(c0 & c1, torch.maximum(w0, w1),
                           torch.where(c0, w0, torch.where(c1, w1, roi)))

    # -- forward ----------------------------------------------------------

    @staticmethod
    def _pad_to(x, mult=8, mode='replicate'):
        """Pad H/W up to a multiple of ``mult``. Returns (padded, (ph, pw))."""
        if x is None:
            return None, (0, 0)
        h, w = x.shape[-2:]
        ph, pw = (-h) % mult, (-w) % mult
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode=mode)
        return x, (ph, pw)

    def forward(self, I0, I1, F12i=None, F21i=None, t=0.5, roi_texture_map=None):
        N, _, H, W = I0.shape
        tb = self._as_bt(t, N, I0.device, I0.dtype)

        # -- pad to a multiple of 8 -------------------------------------------
        # VGG-19's maxpools floor on odd sizes (135 -> 67) while GridNet's
        # stride-2 convolutions round up (135 -> 68), so the two disagree
        # wherever a dimension is not divisible by 8 and the p4 skip-add fails
        # with a shape mismatch. 960x540 -- the inference resolution -- hits
        # this; the 352/384 training crops happen not to. Padding up front
        # makes every level divide exactly; everything is cropped back below.
        I0, (ph, pw) = self._pad_to(I0)
        I1, _ = self._pad_to(I1)
        if ph or pw:
            roi_texture_map, _ = self._pad_to(
                roi_texture_map if roi_texture_map is None or torch.is_tensor(roi_texture_map)
                else torch.as_tensor(roi_texture_map, device=I0.device, dtype=I0.dtype))
            F12i, _ = self._pad_to(F12i)
            F21i, _ = self._pad_to(F21i)
        Hp, Wp = I0.shape[-2:]

        x0, x1 = I0 * self._std + self._mean, I1 * self._std + self._mean   # [0, 1] RGB
        i0_255, i1_255 = x0 * 255.0, x1 * 255.0

        # -- Stages 3-4: ONE frozen VGG pass per frame, two FPN heads --------
        # no_grad is safe in every phase: SharedVgg19 sets requires_grad=False
        # on its own parameters in __init__ and never trains. Both FPN heads
        # still receive gradient on their own convolutions.
        with torch.no_grad():
            v0 = self.flownet.vgg_features(i0_255)
            v1 = self.flownet.vgg_features(i1_255)

        flow_pyr0, flow_pyr1 = self.flownet.fpn(v0), self.flownet.fpn(v1)
        feat0, feat1 = self.feat_ext(v0), self.feat_ext(v1)
        del v0, v1
        ai0, ai1 = self.ai_feat(x0 * 2 - 1), self.ai_feat(x1 * 2 - 1)

        # -- Stage 9: bidirectional fine flow --------------------------------
        # Pyramids passed in so forward() does not redo the VGG+FPN pass.
        F12, F12in, _ = self.flownet(
            i0_255, i1_255, roi_texture_map=roi_texture_map, iters=self.iters,
            flow_init=F12i, pyramid1=flow_pyr0, pyramid2=flow_pyr1)
        F21, F21in, _ = self.flownet(
            i1_255, i0_255, roi_texture_map=roi_texture_map, iters=self.iters,
            flow_init=F21i, pyramid1=flow_pyr1, pyramid2=flow_pyr0)

        # -- Stages 10-11: motion map, then fuse with the texture map ---------
        motion = get_roi_motion_map_torch(F12, F21)
        if roi_texture_map is None:
            fused_roi = motion
        else:
            texture = roi_texture_map
            if not torch.is_tensor(texture):
                texture = torch.as_tensor(texture, device=motion.device,
                                          dtype=motion.dtype)
            texture = texture.to(device=motion.device, dtype=motion.dtype)
            while texture.dim() < 4:
                texture = texture[None]
            if texture.shape[-2:] != motion.shape[-2:]:
                texture = F.interpolate(texture, size=motion.shape[-2:],
                                        mode='bilinear', align_corners=False)
            fused_roi = fuse_roi_maps(texture, motion, alpha=self.alpha)

        # -- Stage 12: temporal + per-level spatial flow scaling --------------
        sizes = [tuple(a.shape[-2:]) for a in ai0]
        f0, f1 = scale_flows_for_pyramid(F12, F21, sizes, t=tb)

        # ROI map moved to time t, where GridNet and the blend work.
        roi_t = self._roi_at_t(fused_roi, f0[0], f1[0])

        # -- Stage 13: splat both directions at every level -------------------
        # Per direction: warped CNN features + projected warped FPN features.
        grid_in, fpn_p1 = [], []
        for k, lvl in enumerate(SYNTH_LEVELS):
            dirs = []
            for ai, fp, fl in ((ai0, feat0, f0), (ai1, feat1, f1)):
                wf = self._splat_normalised(fp[lvl], fl[k])
                if k == 0:
                    fpn_p1.append(wf)
                dirs.append(self._splat_normalised(ai[k], fl[k]) + self.fpn_proj[k](wf))
            grid_in.append(torch.cat(dirs, dim=1))

        # RGB warped at full resolution, with each direction's hole mask
        # (1 - coverage, clamped) so GridNet knows which pixels are guesses.
        (r0, c0), (r1, c1) = (self._splat_normalised(x, fl[0], with_coverage=True)
                              for x, fl in ((x0, f0), (x1, f1)))
        rgb_t = torch.cat([r0, r1, 1 - c0.clamp(0, 1), 1 - c1.clamp(0, 1)], dim=1)

        # -- Stage 14: DCNv2 GridNet ------------------------------------------
        gridnet_rgb = self.synnet(rgb_t, *grid_in, fused_roi_map=roi_t,
                                  target_size=(Hp, Wp))

        # -- Stage 15: Laplacian blend against the FPN-direct reconstruction --
        # t-weighted average of the two warped p1 directions: same convention
        # flow_scaling applies to the flows, symmetric under the triplet-order
        # reversal both trainers use, and keeps FPNToRGB at 256 input channels.
        p1_t = (1.0 - tb) * fpn_p1[0] + tb * fpn_p1[1]
        fpn_rgb = self.fpn_to_rgb(p1_t)
        with torch.autocast('cuda', enabled=False):     # the output image stays float32
            final = self.blend(gridnet_rgb.float(), fpn_rgb.float(),
                               _gate(self.blend_gate, roi_t.float()))
        final = (final - self._mean) / self._std       # back to the loader's space

        # -- crop the padding back off ----------------------------------------
        if ph or pw:
            final = final[..., :H, :W]
            F12, F21 = F12[..., :H, :W], F21[..., :H, :W]

        return final, F12, F21, F12in, F21in
