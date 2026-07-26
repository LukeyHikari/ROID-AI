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
# Batch 1 inline verification
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    bank = build_gabor_filter_bank()
    print(f"Filter count : {len(bank)}")
    for i, k in enumerate(bank):
        print(f"  kernel[{i}] shape={k.shape}  dtype={k.dtype}")
    print("Batch 1 OK")
