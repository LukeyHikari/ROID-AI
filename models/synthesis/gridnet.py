"""Stage 14 -- DCNv2-modified GridNet synthesis network.

Rebuilt from AnimeInterp's `models/GridNet.py` (Li Siyao et al., CVPR21).
Two functional changes vs. the original:

1. Every `nn.Conv2d` is replaced by a DCNv2 (modulated deformable)
   convolution via `torchvision.ops.DeformConv2d`. Offset channels are
   interleaved per sampling point ([dy0, dx0, dy1, dx1, ...]) to match
   torchvision's kernel layout.

2. `fused_roi_map` (Stage 11) modulates BOTH DCNv2 controls, independently
   switchable via `use_roi_offset` / `use_roi_mask`:
       offset = offset * resize(fused_roi_map, ...)          # where to look
       mask   = sigmoid(raw_mask) * resize(fused_roi_map, ...)  # how much it counts
   Offsets implement "concentrate geometric deformation in motion-complex
   regions" literally; the mask implements the "adjust computation strength"
   half of the same intent. See `DeformConv2dModulated` for the full rationale.

FPN level selection (RESOLVED):
  Stage 13 produces 5 FPN levels (p1..p5, 256ch each). This module
  consumes p2, p3, p4 (1/2, 1/4, 1/8 input res) -- a power-of-2
  progression matching the 3-row grid. Unused levels:
    - p1 -> reserved for Stage 15 (FPNToRGB blend counterpart)
    - p5 -> dropped (too small for DCNv2's local sampling)

  A learnable DCNv2 upsample tail restores the output from p2 resolution
  (1/2 input) to full input resolution before Stage 15.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d


def _resize_roi_map(roi_map: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Resize a (B, 1, H, W) ROI map to match a feature map's spatial size."""
    if tuple(roi_map.shape[-2:]) == tuple(size):
        return roi_map
    return F.interpolate(roi_map, size=size, mode="bilinear", align_corners=False)


class DeformConv2dModulated(nn.Module):
    """A single DCNv2 (modulated deformable) convolution.

    Wraps `torchvision.ops.DeformConv2d` with its own offset/mask-predicting
    branch. If `roi_map` is supplied it modulates BOTH of the layer's controls,
    which are separate things:

      offsets  WHERE the 9 sampling points look. Scaling these by the ROI map
               pulls them back toward the regular 3x3 grid where ROI is low, so
               the layer degrades to an ordinary convolution in still regions
               and only deforms where there is motion. This is the thesis'
               "concentrates geometric deformation in motion-complex regions"
               read literally -- deformation IS the offsets.
      mask     HOW MUCH each sampled point counts. Scaling these by the ROI map
               turns the layer's contribution down where ROI is low. This is
               the "adjust computation strength" half of the same intent.

    The two are complementary, not alternatives: together they say "look around
    less AND work less where nothing is moving". Each is independently
    switchable so an ablation can report which half earns its place.

    Known property (deliberate): `mask = sigmoid(raw) * roi` and `sigmoid <= 1`,
    so the mask can never exceed `roi` -- a region at roi=0.05 is capped at 5%
    no matter what training decides. Stage 15's Laplacian blend covers for this,
    since the same fused ROI map routes those regions to the FPN-direct image
    anyway. Left as-is rather than adding a floor.

    Note both modulations are inert at initialization: `offset_mask_predictor`
    is zero-init, so offsets start at 0 and `offset * roi` is still 0. They take
    effect once the predictor has trained, which is also when there is any
    deformation to modulate in the first place.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        bias: bool = True,
        use_roi_offset: bool = True,
        use_roi_mask: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.use_roi_offset = use_roi_offset
        self.use_roi_mask = use_roi_mask

        # 2 offset values (dy, dx) + 1 mask value per sampling point
        offset_mask_channels = 3 * kernel_size * kernel_size
        self.offset_mask_predictor = nn.Conv2d(
            in_channels,
            offset_mask_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        )
        # Zero-init: starts as a plain conv (offsets=0, mask=sigmoid(0)=0.5)
        nn.init.zeros_(self.offset_mask_predictor.weight)
        nn.init.zeros_(self.offset_mask_predictor.bias)

        self.deform_conv = DeformConv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )

    def forward(
        self, x: torch.Tensor, roi_map: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        num_points = self.kernel_size * self.kernel_size

        raw = self.offset_mask_predictor(x)
        batch, _, out_height, out_width = raw.shape
        # (B, 3*k*k, H, W) -> (B, k*k, 3, H, W): each point's (dy, dx, mask)
        raw = raw.view(batch, num_points, 3, out_height, out_width)

        # Interleaved offset layout: [dy0, dx0, dy1, dx1, ...]
        offset = raw[:, :, :2].reshape(batch, 2 * num_points, out_height, out_width)
        mask = torch.sigmoid(raw[:, :, 2])

        if roi_map is not None:
            # (B, 1, h, w) broadcasts over both the 2*k*k offset channels and
            # the k*k mask channels.
            roi_resized = _resize_roi_map(roi_map, mask.shape[-2:])
            if self.use_roi_offset:
                offset = offset * roi_resized   # where to look
            if self.use_roi_mask:
                mask = mask * roi_resized       # how much it counts

        return self.deform_conv(x, offset, mask)


class ResidualBlockDCN(nn.Module):
    """PReLU -> DCNv2(3x3) -> PReLU -> DCNv2(3x3)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.prelu1 = nn.PReLU()
        self.conv1 = DeformConv2dModulated(in_channels, out_channels, stride=stride)
        self.prelu2 = nn.PReLU()
        self.conv2 = DeformConv2dModulated(out_channels, out_channels, stride=stride)

    def forward(
        self, x: torch.Tensor, roi_map: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.prelu1(x)
        x = self.conv1(x, roi_map)
        x = self.prelu2(x)
        x = self.conv2(x, roi_map)
        return x


class DownsampleBlockDCN(nn.Module):
    """PReLU -> DCNv2(3x3, stride=2) -> PReLU -> DCNv2(3x3, stride=1)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 2) -> None:
        super().__init__()
        self.prelu1 = nn.PReLU()
        self.conv1 = DeformConv2dModulated(in_channels, out_channels, stride=stride)
        self.prelu2 = nn.PReLU()
        self.conv2 = DeformConv2dModulated(out_channels, out_channels, stride=1)

    def forward(
        self, x: torch.Tensor, roi_map: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.prelu1(x)
        x = self.conv1(x, roi_map)
        x = self.prelu2(x)
        x = self.conv2(x, roi_map)
        return x


class UpsampleBlockDCN(nn.Module):
    """Upsample(x2, bilinear) -> PReLU -> DCNv2(3x3) -> PReLU -> DCNv2(3x3)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.prelu1 = nn.PReLU()
        self.conv1 = DeformConv2dModulated(in_channels, out_channels, stride=1)
        self.prelu2 = nn.PReLU()
        self.conv2 = DeformConv2dModulated(out_channels, out_channels, stride=1)

    def forward(
        self,
        x: torch.Tensor,
        roi_map: Optional[torch.Tensor] = None,
        target_size: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        # Use target_size to handle odd spatial dimensions (scale_factor=2
        # can overshoot by 1px, e.g. 33->17->34 != 33).
        if target_size is not None:
            x = F.interpolate(x, size=list(target_size), mode="bilinear", align_corners=False)
        else:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.prelu1(x)
        x = self.conv1(x, roi_map)
        x = self.prelu2(x)
        x = self.conv2(x, roi_map)
        return x


class GridNet(nn.Module):
    """3-row DCNv2 GridNet consuming FPN levels p2, p3, p4.

    Args (forward):
        rgb_warps:  (B, 6, H_p2, W_p2)   concatenated warped RGB pair
        warp_p2:    (B, 512, H_p2, W_p2)  concat(warp_0to1[p2], warp_1to0[p2])
        warp_p3:    (B, 512, H_p3, W_p3)  concat(warp_0to1[p3], warp_1to0[p3])
        warp_p4:    (B, 512, H_p4, W_p4)  concat(warp_0to1[p4], warp_1to0[p4])
        fused_roi_map: (B, 1, H_full, W_full) optional ROI mask
        target_size: (H_full, W_full) full input resolution for upsample tail

    Returns:
        (B, out_channels, H_full, W_full) RGB output at full input resolution.
    """

    def __init__(
        self,
        in_channels: int,
        in_channels1: int,
        in_channels2: int,
        in_channels3: int,
        out_channels: int,
        use_roi_offset: bool = True,
        use_roi_mask: bool = True,
        use_upsample_tail: bool = False,
    ) -> None:
        """
        Ablation switches (both default to the full configuration):

        use_roi_offset : bool
            Scale each DCNv2 layer's sampling offsets by the fused ROI map --
            deformation collapses toward a plain 3x3 grid where ROI is low.
        use_roi_mask : bool
            Scale each DCNv2 layer's modulation mask by the fused ROI map --
            the layer's contribution is turned down where ROI is low.

        Both False gives ordinary DCNv2 with no ROI guidance, which is the
        baseline arm of the ablation. See `DeformConv2dModulated`.

        use_upsample_tail : bool
            Only needed when the grid's top row runs BELOW full input
            resolution. With the p1/p2/p3 level selection the top row is
            already full-res -- matching baseline AnimeInterp, whose grid runs
            at full/half/quarter -- so the tail is off. Set True if reverting
            to p2/p3/p4, where the top row is half-res and the output has to
            be learned back up.
        """
        super().__init__()

        self.residual_model_head = ResidualBlockDCN(in_channels, 32, stride=1)
        self.residual_model_head1 = ResidualBlockDCN(in_channels1, 32, stride=1)
        self.residual_model_head2 = ResidualBlockDCN(in_channels2, 64, stride=1)
        self.residual_model_head3 = ResidualBlockDCN(in_channels3, 96, stride=1)

        self.residual_model_01 = ResidualBlockDCN(32, 32, stride=1)
        self.residual_model_04 = ResidualBlockDCN(32, 32, stride=1)
        self.residual_model_05 = ResidualBlockDCN(32, 32, stride=1)
        self.residual_model_tail = ResidualBlockDCN(32, out_channels, stride=1)

        self.residual_model_11 = ResidualBlockDCN(64, 64, stride=1)
        self.residual_model_14 = ResidualBlockDCN(64, 64, stride=1)
        self.residual_model_15 = ResidualBlockDCN(64, 64, stride=1)

        self.residual_model_21 = ResidualBlockDCN(96, 96, stride=1)
        self.residual_model_24 = ResidualBlockDCN(96, 96, stride=1)
        self.residual_model_25 = ResidualBlockDCN(96, 96, stride=1)

        self.downsample_model_10 = DownsampleBlockDCN(32, 64, stride=2)
        self.downsample_model_20 = DownsampleBlockDCN(64, 96, stride=2)

        self.downsample_model_11 = DownsampleBlockDCN(32, 64, stride=2)
        self.downsample_model_21 = DownsampleBlockDCN(64, 96, stride=2)

        self.upsample_model_04 = UpsampleBlockDCN(64, 32)
        self.upsample_model_14 = UpsampleBlockDCN(96, 64)

        self.upsample_model_05 = UpsampleBlockDCN(64, 32)
        self.upsample_model_15 = UpsampleBlockDCN(96, 64)

        # Learnable upsample tail -- only built when the grid's top row sits
        # below full input resolution (see use_upsample_tail).
        self.upsample_tail = (UpsampleBlockDCN(out_channels, out_channels)
                              if use_upsample_tail else None)

        # Set on every DCNv2 layer after construction rather than threaded
        # through all three block classes -- same result, far less plumbing.
        for module in self.modules():
            if isinstance(module, DeformConv2dModulated):
                module.use_roi_offset = use_roi_offset
                module.use_roi_mask = use_roi_mask

    def forward(
        self,
        rgb_warps: torch.Tensor,
        warp_p2: torch.Tensor,
        warp_p3: torch.Tensor,
        warp_p4: torch.Tensor,
        fused_roi_map: Optional[torch.Tensor] = None,
        target_size: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        r = fused_roi_map

        # --- 3-row grid (topology matches AnimeInterp) ---
        x00 = self.residual_model_head(rgb_warps, r) + self.residual_model_head1(warp_p2, r)
        x01 = self.residual_model_01(x00, r) + x00

        x10 = self.downsample_model_10(x00, r) + self.residual_model_head2(warp_p3, r)
        x20 = self.downsample_model_20(x10, r) + self.residual_model_head3(warp_p4, r)

        residual_11 = self.residual_model_11(x10, r) + x10
        downsample_11 = self.downsample_model_11(x01, r)
        x11 = residual_11 + downsample_11

        residual_21 = self.residual_model_21(x20, r) + x20
        downsample_21 = self.downsample_model_21(x11, r)
        x21 = residual_21 + downsample_21

        x24 = self.residual_model_24(x21, r) + x21
        x25 = self.residual_model_25(x24, r) + x24

        # Upsample blocks target the residual tensor's size to handle odd dims
        upsample_14 = self.upsample_model_14(x24, r, target_size=x11.shape[-2:])
        residual_14 = self.residual_model_14(x11, r) + x11
        x14 = upsample_14 + residual_14

        upsample_04 = self.upsample_model_04(x14, r, target_size=x01.shape[-2:])
        residual_04 = self.residual_model_04(x01, r) + x01
        x04 = upsample_04 + residual_04

        upsample_15 = self.upsample_model_15(x25, r, target_size=x14.shape[-2:])
        residual_15 = self.residual_model_15(x14, r) + x14
        x15 = upsample_15 + residual_15

        upsample_05 = self.upsample_model_05(x15, r, target_size=x04.shape[-2:])
        residual_05 = self.residual_model_05(x04, r) + x04
        x05 = upsample_05 + residual_05

        x_tail = self.residual_model_tail(x05, r)

        # --- Upsample tail (only when the top row is below full res) ---
        x_full = (self.upsample_tail(x_tail, r)
                  if self.upsample_tail is not None else x_tail)
        if target_size is not None:
            if tuple(x_full.shape[-2:]) != tuple(target_size):
                x_full = F.interpolate(
                    x_full, size=list(target_size), mode="bilinear", align_corners=False
                )

        return x_full