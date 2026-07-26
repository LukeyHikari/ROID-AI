"""
roi_p1.py — ROI Texture Map (Stage 8)

Gabor filter bank → energy pooling → two-frame max → sigmoid normalization.

This module is classical numpy/OpenCV only — no torch dependency.
See roi_p1.md for the full specification and PIPELINE.md Stage 8 for
how this fits into the overall ROID-AI inference pipeline.
"""

import numpy as np
import cv2


# ---------------------------------------------------------------------------
# 1. Gabor filter bank construction
# ---------------------------------------------------------------------------

def build_gabor_filter_bank(num_orientations=4, num_frequencies=2,
                             lambdas=None, gamma=0.5, psi=0):
    """Build a bank of Gabor filter kernels.

    Returns list[np.ndarray], length num_orientations * num_frequencies.
    Iteration order: outer loop over frequency bands, inner loop over
    orientations — order is irrelevant to correctness (energy pooling is
    order-invariant) but kept consistent for debuggability.

    Parameters
    ----------
    num_orientations : int
        Number of evenly-spaced orientation angles in [0, pi).
    num_frequencies : int
        Number of frequency bands (one wavelength per band).
    lambdas : list[float] or None
        Wavelengths (pixels), one per frequency band.  len == num_frequencies.
        Defaults to [10.0, 4.0] when None and num_frequencies == 2.
        # TUNABLE — placeholder defaults, not thesis-derived.
    gamma : float
        Spatial aspect ratio of the Gaussian envelope (0.5 = elongated).
        # TUNABLE.
    psi : float
        Phase offset in radians (0 = even/cosine-symmetric).
        # TUNABLE.
    """
    # --- resolve lambdas default ---
    if lambdas is None:
        if num_frequencies == 2:
            lambdas = [10.0, 4.0]  # TUNABLE — placeholder defaults
        else:
            raise ValueError(
                f"lambdas=None only auto-defaults when num_frequencies == 2, "
                f"got num_frequencies={num_frequencies}. "
                f"Pass an explicit list of {num_frequencies} wavelengths."
            )

    if len(lambdas) != num_frequencies:
        raise ValueError(
            f"len(lambdas) must equal num_frequencies: "
            f"{len(lambdas)} != {num_frequencies}"
        )

    # Orientation angles: evenly spaced over [0, pi)
    thetas = [i * np.pi / num_orientations for i in range(num_orientations)]

    filter_bank = []
    for lambd in lambdas:
        # Per-band sigma: standard ~1-octave-bandwidth rule of thumb.
        # TUNABLE — sigma = 0.56 * lambd.
        sigma = 0.56 * lambd

        # Per-band kernel size: derived from sigma, forced odd.
        # TUNABLE — ksize = ceil(sigma * 6) | 1.
        ksize = int(np.ceil(sigma * 6)) | 1

        for theta in thetas:
            kernel = cv2.getGaborKernel(
                ksize=(ksize, ksize),
                sigma=sigma,
                theta=theta,
                lambd=lambd,
                gamma=gamma,
                psi=psi,
                ktype=cv2.CV_32F,
            )
            filter_bank.append(kernel)

    return filter_bank


# ---------------------------------------------------------------------------
# 2. Apply filter bank
# ---------------------------------------------------------------------------

def apply_gabor_filter_bank(gray_f32, filter_bank):
    """Convolve a grayscale image with every kernel in the filter bank.

    Parameters
    ----------
    gray_f32 : np.ndarray
        (H, W) float32 in [0, 1].
    filter_bank : list[np.ndarray]
        Gabor kernels from build_gabor_filter_bank().

    Returns
    -------
    np.ndarray
        (num_filters, H, W) float32 — signed filter responses.
        Do NOT take abs() — squaring in energy_pooling handles sign.
    """
    responses = []
    for kernel in filter_bank:
        resp = cv2.filter2D(
            gray_f32,
            ddepth=cv2.CV_32F,
            kernel=kernel,
            borderType=cv2.BORDER_REFLECT101,
        )
        responses.append(resp)
    return np.stack(responses, axis=0)


# ---------------------------------------------------------------------------
# 3. Energy pooling
# ---------------------------------------------------------------------------

def energy_pooling(response_stack):
    """L2 norm (vector magnitude) across the filter-channel axis.

    Parameters
    ----------
    response_stack : np.ndarray
        (num_filters, H, W) from apply_gabor_filter_bank, or
        (num_filters,) 1-D vector for the unit-test case.

    Returns
    -------
    np.ndarray
        (H, W) float32, or scalar for a 1-D input.
    """
    response_stack = np.asarray(response_stack, dtype=np.float32)
    return np.sqrt(np.sum(response_stack ** 2, axis=0))


# ---------------------------------------------------------------------------
# 4. Single-image entrypoint
# ---------------------------------------------------------------------------

def compute_texture_energy_map(frame_bgr, filter_bank=None, **gabor_kwargs):
    """Compute a per-pixel texture energy map for a single BGR image.

    This is the standalone/demo entrypoint — works on one image with no
    dependency on frame1 or any other pipeline stage.

    Parameters
    ----------
    frame_bgr : np.ndarray
        (H, W, 3) uint8 BGR image (raw cv2.imread output).
    filter_bank : list[np.ndarray] or None
        Pre-built Gabor kernels.  If None, builds one via
        build_gabor_filter_bank(**gabor_kwargs).
    **gabor_kwargs
        Forwarded to build_gabor_filter_bank when filter_bank is None.

    Returns
    -------
    np.ndarray
        (H, W) float32 — un-normalized energy (no sigmoid).
    """
    # Step 2.1 — grayscale conversion, float32 [0, 1]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_f32 = gray.astype(np.float32) / 255.0

    # Build filter bank if not provided
    if filter_bank is None:
        filter_bank = build_gabor_filter_bank(**gabor_kwargs)

    # Step 2.3 — apply filter bank
    responses = apply_gabor_filter_bank(gray_f32, filter_bank)

    # Step 2.4 — energy pooling
    energy_map = energy_pooling(responses)

    return energy_map


if __name__ == "__main__":
    import sys

    # --- Batch 1 check (filter bank) ---
    bank = build_gabor_filter_bank()
    print(f"Filter count : {len(bank)}")
    for i, k in enumerate(bank):
        print(f"  kernel[{i}] shape={k.shape}  dtype={k.dtype}")
    print("Batch 1 OK")
    print()

    # --- Batch 2 unit test: energy_pooling numeric check ---
    # Spec vector from roi_p1.md §2.4 / §6:
    #   [0.80, 0.20, 0.10, 0.15, 0.90, 0.25, 0.10, 0.20]
    #   sum-of-squares = 1.635, sqrt(1.635) ≈ 1.27868
    #   (roi_p1.md quotes ≈1.2767 / sqrt(1.63) — minor rounding;
    #    actual sum is 1.635 not 1.63)
    test_vec = np.array([0.80, 0.20, 0.10, 0.15, 0.90, 0.25, 0.10, 0.20],
                        dtype=np.float32)
    result = float(energy_pooling(test_vec))
    expected = float(np.sqrt(np.sum(test_vec ** 2)))  # 1.27868...
    print(f"energy_pooling unit test:")
    print(f"  input    = {test_vec.tolist()}")
    print(f"  result   = {result:.6f}")
    print(f"  expected = {expected:.6f}")
    print(f"  diff     = {abs(result - expected):.2e}")
    assert abs(result - expected) < 1e-6, (
        f"energy_pooling mismatch: got {result}, expected {expected}"
    )
    print("  PASS")
    print()

    # --- Batch 2 smoke test: apply_gabor_filter_bank on synthetic image ---
    H, W = 64, 64
    synthetic = np.random.rand(H, W).astype(np.float32)
    responses = apply_gabor_filter_bank(synthetic, bank)
    print(f"apply_gabor_filter_bank smoke test:")
    print(f"  input shape  = ({H}, {W})")
    print(f"  output shape = {responses.shape}")
    print(f"  output dtype = {responses.dtype}")
    assert responses.shape == (len(bank), H, W), (
        f"Shape mismatch: {responses.shape} vs expected ({len(bank)}, {H}, {W})"
    )
    assert responses.dtype == np.float32
    print(f"  min={responses.min():.4f}  max={responses.max():.4f}  (signed, may be negative)")
    print("  PASS")
    print()

    # --- Batch 2 integration: full chain on synthetic image ---
    energy = energy_pooling(responses)
    print(f"energy_pooling on image:")
    print(f"  output shape = {energy.shape}")
    print(f"  output dtype = {energy.dtype}")
    assert energy.shape == (H, W)
    assert energy.dtype == np.float32
    print(f"  min={energy.min():.4f}  max={energy.max():.4f}  (all non-negative)")
    assert np.all(energy >= 0), "Energy values must be non-negative"
    print("  PASS")
    print()

    print("Batch 2 OK")
    print()

    # --- Batch 3 test: compute_texture_energy_map on synthetic BGR image ---
    H, W = 64, 64
    # Create a synthetic BGR image with some texture (horizontal stripes)
    synthetic_bgr = np.zeros((H, W, 3), dtype=np.uint8)
    synthetic_bgr[::2, :, :] = 200  # alternating bright/dark rows
    synthetic_bgr[1::2, :, :] = 50

    energy_map = compute_texture_energy_map(synthetic_bgr, filter_bank=bank)
    print(f"compute_texture_energy_map test:")
    print(f"  input shape  = {synthetic_bgr.shape}  dtype={synthetic_bgr.dtype}")
    print(f"  output shape = {energy_map.shape}")
    print(f"  output dtype = {energy_map.dtype}")
    assert energy_map.shape == (H, W), (
        f"Shape mismatch: {energy_map.shape} vs expected ({H}, {W})"
    )
    assert energy_map.dtype == np.float32
    assert np.all(energy_map >= 0), "Energy values must be non-negative"
    print(f"  min={energy_map.min():.4f}  max={energy_map.max():.4f}")

    # Also test the auto-build path (filter_bank=None)
    energy_map_auto = compute_texture_energy_map(synthetic_bgr)
    assert energy_map_auto.shape == (H, W)
    assert np.allclose(energy_map, energy_map_auto), (
        "Auto-built filter bank should produce identical results"
    )
    print("  auto-build path matches: PASS")
    print("  PASS")
    print()

    print("Batch 3 OK")
