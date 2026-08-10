"""
roi_p2.py — ROI Motion Magnitude Map (Stage 10)

Bidirectional displacement magnitude → max select → sigmoid normalization.

This module is classical numpy/OpenCV only — no torch dependency.
See roi_p2.md for the full specification and PIPELINE.md Stage 10 for
how this fits into the overall ROID-AI inference pipeline.
"""

import numpy as np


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
# Unit tests (roi_p2.md §6 items 1–3)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Batch 1 — unit tests for _squeeze_flow + compute_displacement_magnitude")
    print("=" * 60)

    # --- Test 1: 3-4-5 triangle magnitude (§6 item 1) ---
    print("\nTest 1: dx=3.0, dy=4.0 at one pixel -> magnitude 5.0")
    H, W = 4, 5
    flow_3d = np.zeros((2, H, W), dtype=np.float32)
    flow_3d[0, 1, 2] = 3.0   # dx at pixel (1, 2)
    flow_3d[1, 1, 2] = 4.0   # dy at pixel (1, 2)

    mag = compute_displacement_magnitude(flow_3d)

    assert mag.shape == (H, W), f"Expected shape ({H}, {W}), got {mag.shape}"
    assert mag.dtype == np.float32, f"Expected float32, got {mag.dtype}"
    assert np.isclose(mag[1, 2], 5.0), \
        f"Expected magnitude 5.0 at (1,2), got {mag[1, 2]}"
    # All other pixels should be 0.0
    mask = np.ones((H, W), dtype=bool)
    mask[1, 2] = False
    assert np.all(mag[mask] == 0.0), \
        f"Expected 0.0 elsewhere, got max={mag[mask].max()}"
    print("  PASS: magnitude=5.0 at (1,2), 0.0 elsewhere")

    # --- Test 2: batch-dim squeeze — identical output (§6 item 2) ---
    print("\nTest 2: (2,H,W) vs (1,2,H,W) produce identical output")
    flow_4d = flow_3d[np.newaxis, ...]  # (1, 2, H, W)

    mag_from_3d = compute_displacement_magnitude(flow_3d)
    mag_from_4d = compute_displacement_magnitude(flow_4d)

    assert mag_from_3d.shape == mag_from_4d.shape, \
        f"Shape mismatch: {mag_from_3d.shape} vs {mag_from_4d.shape}"
    assert np.array_equal(mag_from_3d, mag_from_4d), \
        "Output differs between (2,H,W) and (1,2,H,W) input"
    print("  PASS: identical output for both input shapes")

    # --- Test 2b: _squeeze_flow rejects bad shapes ---
    print("\nTest 2b: _squeeze_flow rejects invalid shapes")
    for bad_shape in [(3, H, W), (2, 2, H, W), (H, W), (1, 3, H, W)]:
        try:
            _squeeze_flow(np.zeros(bad_shape, dtype=np.float32))
            assert False, f"Should have raised ValueError for shape {bad_shape}"
        except ValueError:
            pass
    print("  PASS: all invalid shapes correctly rejected")

    # --- Test 3: bidirectional max select (§6 item 3) ---
    print("\nTest 3: bidirectional_max_select — per-location correctness")
    H2, W2 = 3, 3
    mag_a = np.zeros((H2, W2), dtype=np.float32)
    mag_b = np.zeros((H2, W2), dtype=np.float32)
    # Direction A larger at (0, 1)
    mag_a[0, 1] = 10.0
    mag_b[0, 1] = 3.0
    # Direction B larger at (2, 0)
    mag_a[2, 0] = 2.0
    mag_b[2, 0] = 7.5
    # Equal at (1, 1)
    mag_a[1, 1] = 4.0
    mag_b[1, 1] = 4.0

    combined = bidirectional_max_select(mag_a, mag_b)

    assert combined.shape == (H2, W2), \
        f"Expected shape ({H2}, {W2}), got {combined.shape}"
    assert combined.dtype == np.float32, \
        f"Expected float32, got {combined.dtype}"
    assert combined[0, 1] == 10.0, \
        f"Expected 10.0 at (0,1) (dir A larger), got {combined[0, 1]}"
    assert combined[2, 0] == 7.5, \
        f"Expected 7.5 at (2,0) (dir B larger), got {combined[2, 0]}"
    assert combined[1, 1] == 4.0, \
        f"Expected 4.0 at (1,1) (equal), got {combined[1, 1]}"
    # Pixels where both are 0 should remain 0
    assert combined[0, 0] == 0.0, \
        f"Expected 0.0 at (0,0) (both zero), got {combined[0, 0]}"
    print("  PASS: (0,1)=10.0 from A, (2,0)=7.5 from B, (1,1)=4.0 tie, (0,0)=0.0")

    print("\n" + "=" * 60)
    print("All Batch 1–2 tests passed.")
    print("=" * 60)
