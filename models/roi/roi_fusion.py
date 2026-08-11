"""
ROI Fusion — Stage 11 of the ROID-AI pipeline.

Weighted linear combination of the ROI texture map (Stage 8, roi_p1.py) and
the ROI motion magnitude map (Stage 10, roi_p2.py) into a single fused ROI
map that downstream Stage 14 (DCNv2 GridNet) uses to concentrate geometric
deformation in motion-complex regions.

Formula (corrected — see PIPELINE.md Stage 11 and roi_fusion.md §1):
    fused[x, y] = α · texture[x, y] + (1 − α) · motion[x, y]

With α = 0.4 (default), motion receives the larger 0.6 share, matching the
thesis intent that "higher relative weight [goes] to regions exhibiting
significant motion."

See docs/roi_fusion.md for the full specification.
"""

import numpy as np


def fuse_roi_maps(texture_map, motion_map, alpha=0.4):
    """Fuse texture and motion ROI maps via weighted linear combination.

    This is the Stage 11 entrypoint — pipeline-integrated AND standalone.

    Parameters
    ----------
    texture_map : numpy.ndarray
        (H, W) float32 array, values in (0, 1). Output of roi_p1.py (Stage 8).
    motion_map : numpy.ndarray
        (H, W) float32 array, values in (0, 1). Output of roi_p2.py (Stage 10).
    alpha : float, optional
        Blending weight for the texture map. Motion receives (1 - alpha).
        Default is 0.4, giving motion the larger share (0.6). This is a tunable
        hyperparameter per roi_fusion.md §8 — keep it a named default argument,
        never a hardcoded literal inside the function body.

    Returns
    -------
    numpy.ndarray
        (H, W) float32 array, values in (0, 1). Mathematically guaranteed by
        the convex-combination property (alpha + (1 - alpha) == 1 and both
        inputs bounded in (0, 1)), so no post-hoc np.clip() is applied.

    Raises
    ------
    ValueError
        If texture_map and motion_map have different shapes. This module does
        NOT resize either map — the shape contract belongs upstream in
        roi_p1/roi_p2. See roi_fusion.md §3.
    """
    if texture_map.shape != motion_map.shape:
        raise ValueError(
            f"roi_fusion: shape mismatch — texture_map {texture_map.shape} vs "
            f"motion_map {motion_map.shape}. These must already match; resizing "
            f"is not this module's responsibility. Check the target resolution "
            f"used by roi_p1 and roi_p2 upstream."
        )
    return alpha * texture_map + (1.0 - alpha) * motion_map
