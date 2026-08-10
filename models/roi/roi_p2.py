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
# Batch 1 unit tests (roi_p2.md §6 items 1–2)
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

    print("\n" + "=" * 60)
    print("All Batch 1 tests passed.")
    print("=" * 60)
