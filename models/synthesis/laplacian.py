"""Stage 15 -- Laplacian pyramid blending.

Thesis-specific addition (AnimeInterp has no Laplacian blending). Implements
the classical Burt & Adelson construction (reduce / expand / Gaussian pyramid
/ Laplacian pyramid / combine / collapse) in PyTorch -- batched, differentiable,
device-follows-input.

`_depthwise_blur` replicate-pads. It used to zero-pad, so mask=1.0 did not
recover `image_a` at the borders (~30px edge region at 5 levels).

Blend counterpart (RESOLVED): FPN p1 (full res, 256ch) is projected to RGB
via `FPNToRGB` (1x1 conv, 256->3ch). `fused_roi_map` serves as blend mask:
mask=1 favors GridNet (image_a), mask=0 favors FPN direct (image_b).
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_kernel_2d(size: int = 5, sigma: float = 1.0) -> torch.Tensor:
    """Build a normalized (size, size) 2D Gaussian kernel."""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    g1d = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel_2d = torch.outer(g1d, g1d)
    kernel_2d /= kernel_2d.sum()
    return kernel_2d


def _depthwise_blur(x: torch.Tensor, kernel_2d: torch.Tensor) -> torch.Tensor:
    """Blur (B, C, H, W) per-channel with a shared 2D kernel (depthwise conv)."""
    channels = x.shape[1]
    kernel = kernel_2d.to(device=x.device, dtype=x.dtype)
    kernel = kernel.expand(channels, 1, *kernel.shape)  # (C, 1, k, k)
    p = kernel.shape[-1] // 2
    # Replicate, not zero, padding: zeros pulled the mask's Gaussian pyramid
    # down at the borders, leaning the blend toward image_b exactly where
    # out-of-frame motion and holes concentrate.
    return F.conv2d(F.pad(x, (p, p, p, p), mode='replicate'), kernel, groups=channels)


def reduce(x: torch.Tensor, kernel_2d: torch.Tensor) -> torch.Tensor:
    """Gaussian-blur then downsample by 2 (Burt & Adelson REDUCE)."""
    blurred = _depthwise_blur(x, kernel_2d)
    return blurred[:, :, ::2, ::2]


def expand(x: torch.Tensor, kernel_2d: torch.Tensor, size: List[int]) -> torch.Tensor:
    """Upsample by 2 (zero-insertion) then Gaussian-blur (Burt & Adelson EXPAND).

    `size` is the exact target (H, W) -- needed because integer downsampling
    can be lossy on odd dimensions.
    """
    upsampled = torch.zeros(
        x.shape[0], x.shape[1], size[0], size[1], device=x.device, dtype=x.dtype
    )
    upsampled[:, :, ::2, ::2] = x[:, :, : (size[0] + 1) // 2, : (size[1] + 1) // 2]
    # Scale by 4 to conserve energy lost by zero-insertion
    return _depthwise_blur(upsampled, kernel_2d) * 4.0


def gaussian_pyramid(
    x: torch.Tensor, num_levels: int, kernel_2d: torch.Tensor
) -> List[torch.Tensor]:
    """Build a Gaussian pyramid: `pyramid[0] = x`, each level 2x-reduced."""
    pyramid = [x]
    for _ in range(1, num_levels):
        pyramid.append(reduce(pyramid[-1], kernel_2d))
    return pyramid


def laplacian_pyramid(
    x: torch.Tensor, num_levels: int, kernel_2d: torch.Tensor
) -> List[torch.Tensor]:
    """Build a Laplacian pyramid: each level = Gaussian[i] - expand(Gaussian[i+1]);
    the last level is the coarsest Gaussian level itself."""
    gauss = gaussian_pyramid(x, num_levels, kernel_2d)
    laplacian = [None] * num_levels
    laplacian[-1] = gauss[-1]
    for i in range(num_levels - 1):
        target_size = list(gauss[i].shape[-2:])
        laplacian[i] = gauss[i] - expand(gauss[i + 1], kernel_2d, target_size)
    return laplacian


def _combine(
    laplacian_a: List[torch.Tensor],
    laplacian_b: List[torch.Tensor],
    gauss_mask: List[torch.Tensor],
) -> List[torch.Tensor]:
    """Per level: `mask * laplacian_a + (1 - mask) * laplacian_b`."""
    return [
        gauss_mask[d] * laplacian_a[d] + (1.0 - gauss_mask[d]) * laplacian_b[d]
        for d in range(len(laplacian_a))
    ]


def _collapse(
    laplacian: List[torch.Tensor], kernel_2d: torch.Tensor
) -> torch.Tensor:
    """Reconstruct the full-resolution image from a Laplacian pyramid."""
    current = laplacian[-1]
    for i in range(len(laplacian) - 2, -1, -1):
        target_size = list(laplacian[i].shape[-2:])
        current = laplacian[i] + expand(current, kernel_2d, target_size)
    return current


def laplacian_blend(
    image_a: torch.Tensor,
    image_b: torch.Tensor,
    mask: torch.Tensor,
    num_levels: int = 5,
    kernel_size: int = 5,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Blend two images with a Laplacian pyramid, weighted by `mask`.

    Args:
        image_a: (B, C, H, W) first image (e.g. `gridnet_rgb_output`).
        image_b: (B, C, H, W) second image (e.g. FPNToRGB output).
        mask: (B, 1, H, W) blend weight in [0, 1]; 1 favors `image_a`.
        num_levels: pyramid depth.
        kernel_size, sigma: Gaussian kernel parameters.

    Returns:
        (B, C, H, W) blended image.
    """
    if image_a.shape != image_b.shape:
        raise ValueError(
            f"image_a and image_b must match shapes, got {image_a.shape} vs {image_b.shape}"
        )
    if mask.shape[-2:] != image_a.shape[-2:]:
        mask = F.interpolate(
            mask, size=image_a.shape[-2:], mode="bilinear", align_corners=False
        )

    kernel_2d = _gaussian_kernel_2d(kernel_size, sigma)

    laplacian_a = laplacian_pyramid(image_a, num_levels, kernel_2d)
    laplacian_b = laplacian_pyramid(image_b, num_levels, kernel_2d)
    gauss_mask = gaussian_pyramid(mask, num_levels, kernel_2d)

    blended_pyramid = _combine(laplacian_a, laplacian_b, gauss_mask)
    return _collapse(blended_pyramid, kernel_2d)


class LaplacianBlend(nn.Module):
    """nn.Module wrapper around `laplacian_blend`."""

    def __init__(self, num_levels: int = 5, kernel_size: int = 5, sigma: float = 1.0) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(
        self, image_a: torch.Tensor, image_b: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        return laplacian_blend(
            image_a, image_b, mask, self.num_levels, self.kernel_size, self.sigma
        )


class FPNToRGB(nn.Module):
    """Lightweight 1x1 decoder: FPN p1 features (256ch) -> RGB (3ch).

    Input (RESOLVED): the ``t``-weighted average of the two warped p1 directions
    from ``feat_ext`` -- NOT one direction alone, and not their concatenation::

        p1_t = (1 - t) * warp_0to1[p1] + t * warp_1to0[p1]

    Same convention ``flow_scaling.py`` already applies to the flows themselves,
    symmetric under the triplet-order reversal both trainers use, and keeps this
    decoder at 256 input channels.  Polarity: as ``t -> 0`` the 0->1 flow scales
    to zero, that warp becomes identity on frame 0, and its weight ``(1-t) -> 1``,
    so the blend counterpart returns frame 0 exactly.

    Note the p1 comes from ``feat_ext`` (the synthesis FPN head), not from
    ``flownet.fpn`` -- see PIPELINE.md section 5 item 7.

    Usage:
        fpn_decoder = FPNToRGB(in_channels=256)
        p1_t = (1 - t) * warp_0to1_p1 + t * warp_1to0_p1
        image_b = fpn_decoder(p1_t)             # (B, 3, H, W)
        final = laplacian_blend(gridnet_rgb_output, image_b, fused_roi_map)
    """

    def __init__(self, in_channels: int = 256, out_channels: int = 3) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
        # Starts as flat mid-grey in [0, 1] RGB, so the little weight the blend
        # gives it at initialisation adds no noise to the warm-started GridNet.
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, 0.5)

    def forward(self, fpn_p1: torch.Tensor) -> torch.Tensor:
        """Project FPN p1 features to RGB.

        Args:
            fpn_p1: (B, 256, H, W) FPN level-1 features (or warped p1).

        Returns:
            (B, 3, H, W) RGB image.
        """
        return self.proj(fpn_p1)