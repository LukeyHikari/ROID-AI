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


# ---------------------------------------------------------------------------
# Visualization helper (demo/CLI only — NOT in the pipeline path)
# ---------------------------------------------------------------------------

def visualize_fused_map(map_2d, colormap=None):
    """Min-max stretch to [0, 255] uint8, apply a colormap for visual inspection.

    map_2d : (H, W) float32, any range (though fused maps are expected in (0, 1)).
    colormap : OpenCV colormap constant. Defaults to cv2.COLORMAP_JET.

    Returns (H, W, 3) BGR uint8, suitable for cv2.imwrite.

    Mirrors roi_p2.py's visualize_motion_map — local copy so this file has
    no import-time dependency on roi_p1 or roi_p2.
    """
    import cv2

    if colormap is None:
        colormap = cv2.COLORMAP_JET

    lo = map_2d.min()
    hi = map_2d.max()
    if hi - lo < 1e-9:
        # Constant map — avoid division by zero, return mid-gray
        gray = np.full_like(map_2d, 128, dtype=np.uint8)
    else:
        gray = ((map_2d - lo) / (hi - lo) * 255.0).astype(np.uint8)
    return cv2.applyColorMap(gray, colormap)


# ---------------------------------------------------------------------------
# CLI (roi_fusion.md §6)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import os
    import argparse

    parser = argparse.ArgumentParser(
        description="ROI Fusion (Stage 11) — standalone CLI.",
    )
    parser.add_argument("texture_npy",
                        help="Path to the texture map .npy file (roi_p1 output).")
    parser.add_argument("motion_npy",
                        help="Path to the motion map .npy file (roi_p2 output).")
    parser.add_argument("--alpha", type=float, default=0.4,
                        help="Blending weight for texture (default: 0.4).")
    parser.add_argument("--out", default="out_roi/",
                        help="Output directory (default: out_roi/).")

    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # Load inputs
    print(f"Loading texture map: {args.texture_npy}")
    sys.stdout.flush()
    texture_map = np.load(args.texture_npy)
    print(f"  shape = {texture_map.shape}, dtype = {texture_map.dtype}")
    sys.stdout.flush()

    print(f"Loading motion map: {args.motion_npy}")
    sys.stdout.flush()
    motion_map = np.load(args.motion_npy)
    print(f"  shape = {motion_map.shape}, dtype = {motion_map.dtype}")
    sys.stdout.flush()

    # Fuse — let ValueError propagate on shape mismatch (roi_fusion.md §6)
    print(f"Fusing with alpha = {args.alpha} ...")
    sys.stdout.flush()
    fused = fuse_roi_maps(texture_map, motion_map, alpha=args.alpha)

    print(f"  Output fused_roi_map:")
    print(f"    shape = {fused.shape}")
    print(f"    dtype = {fused.dtype}")
    print(f"    min   = {fused.min():.6f}")
    print(f"    max   = {fused.max():.6f}")
    print(f"    mean  = {fused.mean():.6f}")
    sys.stdout.flush()

    # Save raw .npy
    npy_path = os.path.join(args.out, "fused_roi_map.npy")
    np.save(npy_path, fused)
    print(f"  Saved .npy  : {npy_path}")
    sys.stdout.flush()

    # Save colorized .png
    import cv2

    vis = visualize_fused_map(fused)
    png_path = os.path.join(args.out, "fused_roi_map.png")
    cv2.imwrite(png_path, vis)
    print(f"  Saved .png  : {png_path}")
    sys.stdout.flush()

    print("Done.")
