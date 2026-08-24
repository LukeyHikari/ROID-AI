"""
roi_p2.py — ROI Motion Magnitude Map (Stage 10)

Bidirectional displacement magnitude → max select → sigmoid normalization.

This module is classical numpy/OpenCV only — no torch dependency.
See roi_p2.md for the full specification and PIPELINE.md Stage 10 for
how this fits into the overall ROID-AI inference pipeline.
"""

import numpy as np
import torch
import cv2


# ---------------------------------------------------------------------------
# 1. Batch-dim handling
# ---------------------------------------------------------------------------

def _squeeze_flow(flow):
    """flow: (2, H, W) or (1, 2, H, W) float32 numpy array.
    Returns (2, H, W), squeezing a leading batch dim of size 1 if present.
    Raises a clear error if the shape doesn't match either accepted form."""
    if flow.ndim == 3 and flow.shape[0] == 2:
        return flow
    if flow.ndim == 4 and flow.shape[0] == 1 and flow.shape[1] == 2:
        return flow[0]  # (1, 2, H, W) -> (2, H, W)
    raise ValueError(
        f"Expected flow shape (2, H, W) or (1, 2, H, W), got {flow.shape}"
    )


# ---------------------------------------------------------------------------
# 2. Per-pixel displacement magnitude
# ---------------------------------------------------------------------------

def compute_displacement_magnitude(flow):
    """flow: (2, H, W) or (1, 2, H, W) float32, channel 0 = dx, channel 1 = dy.
    Internally calls _squeeze_flow first.
    Returns (H, W) float32, non-negative — per-pixel Euclidean displacement magnitude.
    Standalone-testable: works on any single flow array, no pipeline dependency."""
    flow = _squeeze_flow(flow)
    # Channel 0 = dx (horizontal), channel 1 = dy (vertical)
    # Convention carried over from Stage 7's coarse_guidance_flow — not
    # independently confirmed for Stage 9's output (see §7 in roi_p2.md).
    dx = flow[0]
    dy = flow[1]
    return np.sqrt(dx ** 2 + dy ** 2).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Bidirectional max selection
# ---------------------------------------------------------------------------

def bidirectional_max_select(magnitude_0to1, magnitude_1to0):
    """Both args: (H, W) float32 magnitude maps (already computed, not raw flow).
    Returns (H, W) float32 = np.maximum(magnitude_0to1, magnitude_1to0).
    Pure math, no I/O — easy to unit test with small hand-built arrays."""
    return np.maximum(magnitude_0to1, magnitude_1to0)


# ---------------------------------------------------------------------------
# 4. Sigmoid normalization
# ---------------------------------------------------------------------------

def normalize_sigmoid(motion_map, eps=1e-6):
    """(H, W) float32 in, (H, W) float32 in (0,1) out. Z-score then sigmoid."""
    # TODO(tunable): using z-score normalization for consistency with roi_p1.py's texture map.
    # Revisit this — motion magnitude (unlike Gabor energy) has real physical meaning (pixels of
    # displacement), so a fixed scale/bias (e.g. normalize by a max-displacement constant tied to
    # frame resolution) may be more appropriate than per-frame-pair z-scoring. Flagged for a
    # later decision once real motion-map output has been visually/quantitatively evaluated.
    mean = motion_map.mean()
    std = motion_map.std() + eps
    z = (motion_map - mean) / std
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Two-flow pipeline entrypoint
# ---------------------------------------------------------------------------

def get_roi_motion_map(flow_0to1, flow_1to0):
    """The Stage 10 pipeline entrypoint — this is what consumes Stage 9's output.
    flow_0to1, flow_1to0: each (2, H, W) or (1, 2, H, W) float32.
    Chains: compute_displacement_magnitude(flow_0to1) and (flow_1to0)
            -> bidirectional_max_select -> normalize_sigmoid.
    Returns (H, W) float32 in (0,1) — same shape convention as roi_p1.get_roi_texture_map,
    so Stage 11 can fuse the two directly."""
    mag_0to1 = compute_displacement_magnitude(flow_0to1)
    mag_1to0 = compute_displacement_magnitude(flow_1to0)
    combined = bidirectional_max_select(mag_0to1, mag_1to0)
    return normalize_sigmoid(combined)


# ---------------------------------------------------------------------------
# 5b. Batched, differentiable torch entrypoint (training/inference path)
# ---------------------------------------------------------------------------

def get_roi_motion_map_torch(flow_0to1, flow_1to0, eps=1e-6):
    """Torch equivalent of `get_roi_motion_map`, batched and differentiable.

    The numpy version above is single-sample and breaks the autograd graph, so
    `models/ROIDAI.py` cannot call it inside `forward` — it would force a
    GPU->CPU->GPU round trip per batch and reject batch > 1. This mirrors the
    same three steps (magnitude -> bidirectional max -> z-score sigmoid) on
    `(N, 2, H, W)` tensors, keeping the graph intact so Part 3 can backprop
    from the ROI map into the flow that produced it.

    Two details that must match the numpy version exactly or the two paths
    drift apart:

    - z-scoring is **per sample**, not across the batch, matching the numpy
      version's per-frame-pair statistics.
    - `unbiased=False` — numpy's `.std()` is population std (ddof=0) while
      torch defaults to the sample std (ddof=1).

    Returns `(N, 1, H, W)` float32 in (0, 1).
    """
    mag = torch.maximum(
        torch.linalg.vector_norm(flow_0to1, dim=1, keepdim=True),
        torch.linalg.vector_norm(flow_1to0, dim=1, keepdim=True),
    )
    mean = mag.mean(dim=(1, 2, 3), keepdim=True)
    std = mag.std(dim=(1, 2, 3), keepdim=True, unbiased=False) + eps
    return torch.sigmoid((mag - mean) / std)


# ---------------------------------------------------------------------------
# 6. Visualization helper (demo/testing only — NOT in the pipeline path)
# ---------------------------------------------------------------------------

def visualize_motion_map(map_2d, colormap=cv2.COLORMAP_JET):
    """Helper for demo/testing only — NOT part of the pipeline path.
    map_2d: (H,W) float32, any range. Min-max stretches to [0,255] uint8, applies colormap.
    Returns (H,W,3) BGR uint8, suitable for cv2.imwrite. Lets you visually confirm
    fast-motion regions light up more than static/background regions.
    Mirrors roi_p1.py's visualize_energy_map."""
    lo = map_2d.min()
    hi = map_2d.max()
    if hi - lo < 1e-9:
        # Constant map — avoid division by zero, return mid-gray
        gray = np.full_like(map_2d, 128, dtype=np.uint8)
    else:
        gray = ((map_2d - lo) / (hi - lo) * 255.0).astype(np.uint8)
    return cv2.applyColorMap(gray, colormap)


# ---------------------------------------------------------------------------
# CLI (§5 of roi_p2.md)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import os
    import argparse

    parser = argparse.ArgumentParser(
        description="ROI Motion Magnitude Map (Stage 10) — standalone CLI.",
    )
    parser.add_argument("--flow0to1", required=True,
                        help="Path to flow_0to1 .npy file (e.g. fine_flow_F12.npy).")
    parser.add_argument("--flow1to0", required=True,
                        help="Path to flow_1to0 .npy file (e.g. fine_flow_F21.npy).")
    parser.add_argument("--out", default="out_roi/",
                        help="Output directory.")
    parser.add_argument("--test", action="store_true",
                        help="Run hand-built unit tests before the CLI pipeline.")

    args = parser.parse_args()

    # --- Optional: run hand-built unit tests (batches 1–3) ---
    if args.test:
        print("=" * 60)
        print("Unit tests (batches 1–3)")
        print("=" * 60)

        # Test 1: 3-4-5 triangle magnitude
        print("\nTest 1: dx=3.0, dy=4.0 at one pixel -> magnitude 5.0")
        H_t, W_t = 4, 5
        flow_3d = np.zeros((2, H_t, W_t), dtype=np.float32)
        flow_3d[0, 1, 2] = 3.0
        flow_3d[1, 1, 2] = 4.0
        mag = compute_displacement_magnitude(flow_3d)
        assert mag.shape == (H_t, W_t)
        assert mag.dtype == np.float32
        assert np.isclose(mag[1, 2], 5.0)
        mask = np.ones((H_t, W_t), dtype=bool)
        mask[1, 2] = False
        assert np.all(mag[mask] == 0.0)
        print("  PASS")

        # Test 2: batch-dim squeeze
        print("\nTest 2: (2,H,W) vs (1,2,H,W) produce identical output")
        flow_4d = flow_3d[np.newaxis, ...]
        assert np.array_equal(
            compute_displacement_magnitude(flow_3d),
            compute_displacement_magnitude(flow_4d),
        )
        print("  PASS")

        # Test 2b: bad shapes rejected
        print("\nTest 2b: _squeeze_flow rejects invalid shapes")
        for bad_shape in [(3, H_t, W_t), (2, 2, H_t, W_t), (H_t, W_t), (1, 3, H_t, W_t)]:
            try:
                _squeeze_flow(np.zeros(bad_shape, dtype=np.float32))
                assert False
            except ValueError:
                pass
        print("  PASS")

        # Test 3: bidirectional max select
        print("\nTest 3: bidirectional_max_select — per-location correctness")
        mag_a = np.zeros((3, 3), dtype=np.float32)
        mag_b = np.zeros((3, 3), dtype=np.float32)
        mag_a[0, 1] = 10.0; mag_b[0, 1] = 3.0
        mag_a[2, 0] = 2.0;  mag_b[2, 0] = 7.5
        mag_a[1, 1] = 4.0;  mag_b[1, 1] = 4.0
        combined_t = bidirectional_max_select(mag_a, mag_b)
        assert combined_t[0, 1] == 10.0
        assert combined_t[2, 0] == 7.5
        assert combined_t[1, 1] == 4.0
        assert combined_t[0, 0] == 0.0
        print("  PASS")

        print("\nAll unit tests passed.\n")
        sys.stdout.flush()

    # --- CLI pipeline ---
    os.makedirs(args.out, exist_ok=True)

    print(f"Loading flow_0to1: {args.flow0to1}")
    sys.stdout.flush()
    flow_0to1 = np.load(args.flow0to1)
    print(f"  shape = {flow_0to1.shape}, dtype = {flow_0to1.dtype}")
    sys.stdout.flush()

    print(f"Loading flow_1to0: {args.flow1to0}")
    sys.stdout.flush()
    flow_1to0 = np.load(args.flow1to0)
    print(f"  shape = {flow_1to0.shape}, dtype = {flow_1to0.dtype}")
    sys.stdout.flush()

    # Step 1 — per-direction displacement magnitude
    print("Computing displacement magnitudes...")
    sys.stdout.flush()
    mag_fwd = compute_displacement_magnitude(flow_0to1)
    mag_bwd = compute_displacement_magnitude(flow_1to0)
    print(f"  mag_0to1: min={mag_fwd.min():.4f}, max={mag_fwd.max():.4f}, mean={mag_fwd.mean():.4f}")
    print(f"  mag_1to0: min={mag_bwd.min():.4f}, max={mag_bwd.max():.4f}, mean={mag_bwd.mean():.4f}")
    sys.stdout.flush()

    # Step 2 — bidirectional max select
    print("Bidirectional max select...")
    sys.stdout.flush()
    combined_raw = bidirectional_max_select(mag_fwd, mag_bwd)
    print(f"  combined: min={combined_raw.min():.4f}, max={combined_raw.max():.4f}, mean={combined_raw.mean():.4f}")
    sys.stdout.flush()

    # Step 3 — sigmoid normalization
    print("Applying sigmoid normalization...")
    sys.stdout.flush()
    roi_map = normalize_sigmoid(combined_raw)

    print(f"  Output roi_motion_map:")
    print(f"    shape = {roi_map.shape}")
    print(f"    dtype = {roi_map.dtype}")
    print(f"    min   = {roi_map.min():.6f}")
    print(f"    max   = {roi_map.max():.6f}")
    print(f"    mean  = {roi_map.mean():.6f}")
    sys.stdout.flush()

    # Save raw .npy
    npy_path = os.path.join(args.out, "roi_motion_map.npy")
    np.save(npy_path, roi_map)
    print(f"  Saved .npy  : {npy_path}")
    sys.stdout.flush()

    # Save colorized .png
    vis = visualize_motion_map(roi_map)
    png_path = os.path.join(args.out, "roi_motion_map.png")
    cv2.imwrite(png_path, vis)
    print(f"  Saved .png  : {png_path}")
    sys.stdout.flush()

    print("Done.")

