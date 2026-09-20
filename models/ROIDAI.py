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
  Stage 13  softsplat warps FPN feature levels, not baseline's 3-scale CNN.
  Stage 14  GridNet is DCNv2-based and ROI-modulated.
  Stage 15  Laplacian blend against an FPN-derived RGB reconstruction --
            baseline has no equivalent and returns GridNet's output directly.

Feature extractors: TWO FPN heads over ONE frozen VGG-19 pass per frame.
`flownet.fpn` feeds the flow path; `feat_ext` is a separate head, random-init
and trained in Part 2 while `flownet` is frozen, feeding the synthesis path.
Sharing the FPN head instead would leave Part 2 with no trainable feature
extractor, contradicting the paper's section 4.4 ("fix the weights of RFR to
train the rest parts of proposed network"). Sharing the *backbone* is free
because `SharedVgg19` never trains in any phase. See docs/fpn_levels.md
section 4 and docs/PIPELINE.md section 5 item 7.

Input convention: `I0`/`I1` arrive **normalised** by the dataloader, per
docs/training_pipeline.md Parts 2-3 (`mean=[0.429, 0.431, 0.397]`,
`std=[1, 1, 1]`). VGG-19 needs ImageNet-normalised [0, 1] input, and `FPNRFR`
takes [0, 255], so this module reconstructs [0, 255] internally via
`(x * std + mean) * 255`. Without this step VGG receives a near-constant field
(measured range [-2.125, -1.794] against a correct [-2.118, 2.623]) and
silently produces garbage features.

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

# Stage 14 consumes p2/p3/p4 -- 1/2, 1/4, 1/8 input resolution -- with a
# learnable upsample tail restoring full resolution (docs/PIPELINE.md Stage 14).
#
# p1/p2/p3 was tried, since it matches baseline AnimeInterp's grid exactly
# (baseline's top row runs at full res) and removes the upsample tail. It was
# REVERTED: measured 1.6x peak memory (1.52 -> 2.42 GiB at 192^2, batch 1),
# i.e. ~8.5 GiB/sample at 384^2 instead of ~5.3, cutting the max batch by ~40%.
# Baseline affords a full-res top row because its features are 32/64/96
# channels; ours are 256 (512 concatenated). To retry, set (0, 1, 2) here and
# construct GridNet with use_upsample_tail=False.
#
# p1 still feeds Stage 15's blend counterpart.  Indices into [p1..p5].
SYNTH_LEVELS = (1, 2, 3)     # p2, p3, p4
BLEND_LEVEL = 0              # p1


class ROIDAI(nn.Module):
    """Two gengas in, one douga out.

    forward(I0, I1, F12i, F21i, t, roi_texture_map=None)
        -> (final_douga, F12, F21, F12in, F21in)

    ``[0]`` is the RGB output, matching what both trainers pass to their loss.
    """

    def __init__(self, path=None, args=None, alpha=0.4, iters=12,
                 mean=MEAN, std=STD, blend_levels=5,
                 synth_levels=SYNTH_LEVELS, use_upsample_tail=True):
        super().__init__()
        # Which pyramid levels Stage 14 consumes. Default p2/p3/p4 with a
        # learnable upsample tail; (0, 1, 2) with use_upsample_tail=False is
        # baseline AnimeInterp's full-resolution top row, which costs ~1.6x
        # peak memory -- see the SYNTH_LEVELS comment above.
        self.synth_levels = tuple(synth_levels)
        self.alpha = alpha          # Stage 11 texture weight; motion gets 1-alpha
        self.iters = iters          # Stage 9 refinement count T

        self.flownet = FPNRFR(args)                 # Stage 9 (nested VGG + flow FPN)
        # Separate synthesis FPN head. levels=(1,2,3,4) because this consumes
        # p1 (Stage 15 blend) and p2/p3/p4 (Stage 14) -- never p5, so out5 would
        # never receive gradient. lateral5 is still built: p4 needs it.
        self.feat_ext = FPN(out_channels=256, levels=(1, 2, 3, 4))
        self.fwarp = ForwardWarp('summation')       # Stage 13
        # 512 = 256*2 per level (concat of both warp directions).  The tail is
        # needed because SYNTH_LEVELS starts at p2, i.e. half input resolution.
        self.synnet = GridNet(6, 512, 512, 512, 3, use_upsample_tail=use_upsample_tail)
        self.fpn_to_rgb = FPNToRGB(256, 3)          # Stage 15 blend counterpart
        self.blend = LaplacianBlend(num_levels=blend_levels)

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

    def _to_255(self, x):
        """Undo the dataloader's normalisation."""
        return (x * self._std + self._mean) * 255.0

    @staticmethod
    def _as_bt(t, batch, device, dtype):
        """``t`` as ``(N, 1, 1, 1)`` -- Part 2 passes a tensor, Part 3 a float."""
        if not torch.is_tensor(t):
            t = torch.tensor(float(t), device=device, dtype=dtype)
        t = t.to(device=device, dtype=dtype).reshape(-1)
        if t.numel() == 1:
            t = t.expand(batch)
        return t.view(-1, 1, 1, 1)

    def _splat_normalised(self, feat, flow):
        """Softsplat ``feat`` by ``flow``, then divide by the splatted ones.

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
        feat = feat.contiguous()
        flow = flow.contiguous()
        warped = self.fwarp(feat, flow)
        norm = self.fwarp(torch.ones_like(feat), flow)
        return warped / norm.clamp_min(1e-6)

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

        i0_255, i1_255 = self._to_255(I0), self._to_255(I1)

        # -- Stages 3-4: ONE frozen VGG pass per frame, two FPN heads --------
        # no_grad is safe in every phase: SharedVgg19 sets requires_grad=False
        # on its own parameters in __init__ and never trains. Both FPN heads
        # still receive gradient on their own convolutions.
        with torch.no_grad():
            v0 = self.flownet.vgg_features(i0_255)
            v1 = self.flownet.vgg_features(i1_255)

        flow_pyr0, flow_pyr1 = self.flownet.fpn(v0), self.flownet.fpn(v1)
        feat0, feat1 = self.feat_ext(v0), self.feat_ext(v1)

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
        # Only the levels actually consumed: feat_ext is built with
        # levels=(1,2,3,4), so feat0[4] (p5) is None and must not be indexed.
        levels = tuple(sorted({*self.synth_levels, BLEND_LEVEL}))
        sizes = [tuple(feat0[i].shape[-2:]) for i in levels]
        f0, f1 = scale_flows_for_pyramid(F12, F21, sizes, t=tb)
        flows_0 = dict(zip(levels, f0))
        flows_1 = dict(zip(levels, f1))

        # -- Stage 13: splat both directions at every level we consume --------
        warps_0 = {i: self._splat_normalised(feat0[i], flows_0[i]) for i in levels}
        warps_1 = {i: self._splat_normalised(feat1[i], flows_1[i]) for i in levels}

        # RGB is splatted at full resolution, then resized down to the grid's
        # top row -- warping first keeps detail a p2-resolution warp would lose.
        rgb_t = torch.cat([self._splat_normalised(I0, flows_0[BLEND_LEVEL]),
                           self._splat_normalised(I1, flows_1[BLEND_LEVEL])], dim=1)
        top = warps_0[self.synth_levels[0]].shape[-2:]
        if rgb_t.shape[-2:] != top:
            rgb_t = F.interpolate(rgb_t, size=top, mode='bilinear',
                                  align_corners=False)

        # -- Stage 14: DCNv2 GridNet ------------------------------------------
        grid_in = [torch.cat([warps_0[i], warps_1[i]], dim=1) for i in self.synth_levels]
        gridnet_rgb = self.synnet(rgb_t, *grid_in, fused_roi_map=fused_roi,
                                  target_size=(Hp, Wp))

        # -- Stage 15: Laplacian blend against the FPN-direct reconstruction --
        # t-weighted average of the two warped p1 directions: same convention
        # flow_scaling applies to the flows, symmetric under the triplet-order
        # reversal both trainers use, and keeps FPNToRGB at 256 input channels.
        p1_t = (1.0 - tb) * warps_0[BLEND_LEVEL] + tb * warps_1[BLEND_LEVEL]
        fpn_rgb = self.fpn_to_rgb(p1_t)
        final = self.blend(gridnet_rgb, fpn_rgb, fused_roi)

        # -- crop the padding back off ----------------------------------------
        if ph or pw:
            final = final[..., :H, :W]
            F12, F21 = F12[..., :H, :W], F21[..., :H, :W]

        return final, F12, F21, F12in, F21in
