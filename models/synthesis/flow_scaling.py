"""Stage 12 -- Flow temporal + spatial scaling.

Scales fine optical flow (Stage 9 output) for use in forward warping (Stage 13):

1. Temporal scaling: flow_0to1 *= t, flow_1to0 *= (1 - t)
   Standard VFI convention — maps the full-frame displacement to the
   target time position.

2. Spatial scaling: resize each temporally-scaled flow to match each FPN
   pyramid level's resolution, with proportional magnitude adjustment.
   Follows AnimeInterp's `dflow` pattern: bilinearly resize the flow field,
   then scale x-displacement by (target_W / source_W) and y-displacement
   by (target_H / source_H).

This module has no learnable parameters — all functions are stateless
utilities, per AGENTS.md convention for non-learnable stages.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F


def scale_flow_spatial(
    flow: torch.Tensor,
    target_size: Sequence[int],
) -> torch.Tensor:
    """Resize a flow field with proportional magnitude scaling.

    Follows AnimeInterp's `dflow`: bilinearly interpolate to target_size,
    then scale displacement magnitudes by the resolution ratio.

    Args:
        flow: (B, 2, H, W) optical flow. Channel 0 = x (horizontal
              displacement), channel 1 = y (vertical displacement).
        target_size: (H_target, W_target).

    Returns:
        (B, 2, H_target, W_target) resized and magnitude-scaled flow.
    """
    src_h, src_w = flow.shape[-2:]
    tgt_h, tgt_w = int(target_size[0]), int(target_size[1])

    if (src_h, src_w) == (tgt_h, tgt_w):
        return flow

    resized = F.interpolate(
        flow, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False
    )

    # Scale magnitudes proportionally (avoids in-place ops for grad safety)
    scaled_x = resized[:, :1] * (tgt_w / src_w)
    scaled_y = resized[:, 1:] * (tgt_h / src_h)

    return torch.cat([scaled_x, scaled_y], dim=1)


def scale_flows_for_pyramid(
    fine_flow_0to1: torch.Tensor,
    fine_flow_1to0: torch.Tensor,
    pyramid_sizes: List[Tuple[int, int]],
    t: float = 0.5,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Temporally and spatially scale fine flows for all FPN pyramid levels.

    This is the Stage 12 entry point. Takes fine optical flow from Stage 9
    and produces scaled flow pairs for each FPN level, ready for forward
    warping in Stage 13.

    Args:
        fine_flow_0to1: (B, 2, H, W) or (2, H, W) fine optical flow,
            frame 0 -> frame 1.
        fine_flow_1to0: (B, 2, H, W) or (2, H, W) fine optical flow,
            frame 1 -> frame 0.
        pyramid_sizes: List of (H_i, W_i) for each FPN level.
            Typically [p1_size, p2_size, p3_size, p4_size, p5_size]
            extracted from the FPN output via `[p.shape[-2:] for p in fpn]`.
        t: Target temporal position in [0, 1]. Default 0.5 (midpoint).

    Returns:
        (scaled_flows_0to1, scaled_flows_1to0): two lists, each of length
        len(pyramid_sizes). Element i is (B, 2, H_i, W_i) — the flow
        scaled to pyramid level i's resolution.
    """
    # Ensure batch dimension
    if fine_flow_0to1.dim() == 3:
        fine_flow_0to1 = fine_flow_0to1.unsqueeze(0)
    if fine_flow_1to0.dim() == 3:
        fine_flow_1to0 = fine_flow_1to0.unsqueeze(0)

    # Temporal scaling
    flow_0to_t = t * fine_flow_0to1
    flow_1to_t = (1.0 - t) * fine_flow_1to0

    # Spatial scaling per pyramid level
    scaled_0to1 = [scale_flow_spatial(flow_0to_t, size) for size in pyramid_sizes]
    scaled_1to0 = [scale_flow_spatial(flow_1to_t, size) for size in pyramid_sizes]

    return scaled_0to1, scaled_1to0
