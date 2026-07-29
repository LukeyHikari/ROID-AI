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


# ---------------------------------------------------------------------------
# 5. Sigmoid normalization
# ---------------------------------------------------------------------------

def normalize_sigmoid(energy_map, eps=1e-6):
    """Z-score then sigmoid, mapping energy values to (0, 1).

    The z-score pre-scaling centers the sigmoid's useful range on the
    image's own energy distribution, so a bare sigmoid doesn't saturate
    near 0 or 1 almost everywhere.

    Parameters
    ----------
    energy_map : np.ndarray
        (H, W) float32 — raw (un-normalized) energy values.
    eps : float
        Small constant added to std to avoid division by zero.
        # TUNABLE — sigmoid pre-scaling is z-score (mean/std of the
        # input map).  This is an engineering choice, not thesis-given.

    Returns
    -------
    np.ndarray
        (H, W) float32, values in (0, 1).
    """
    mean = energy_map.mean()
    std = energy_map.std() + eps
    z = (energy_map - mean) / std
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Two-frame pipeline entrypoint
# ---------------------------------------------------------------------------

def get_roi_texture_map(frame0_bgr, frame1_bgr, filter_bank=None,
                        **gabor_kwargs):
    """Stage 8 pipeline entrypoint — this is what sgm.py calls.

    Builds one filter bank and reuses it for both frames (don't rebuild
    per-frame — it's the same bank, rebuilding twice is wasted work).

    Chains:
        compute_texture_energy_map(frame0) \\
        compute_texture_energy_map(frame1)  → np.maximum → normalize_sigmoid

    Parameters
    ----------
    frame0_bgr, frame1_bgr : np.ndarray
        (H, W, 3) uint8 BGR images.
    filter_bank : list[np.ndarray] or None
        Pre-built Gabor kernels.  Built once here if None.
    **gabor_kwargs
        Forwarded to build_gabor_filter_bank when filter_bank is None.

    Returns
    -------
    np.ndarray
        (H, W) float32, values in (0, 1).
    """
    # Build filter bank once
    if filter_bank is None:
        filter_bank = build_gabor_filter_bank(**gabor_kwargs)

    # Step 2.1–2.4 independently on each frame
    energy_map0 = compute_texture_energy_map(frame0_bgr,
                                             filter_bank=filter_bank)
    energy_map1 = compute_texture_energy_map(frame1_bgr,
                                             filter_bank=filter_bank)

    # Step 2.5 — element-wise max (captures highest local texture energy)
    combined = np.maximum(energy_map0, energy_map1)

    # Step 2.6 — sigmoid normalization on the *combined* map
    roi_texture_map = normalize_sigmoid(combined)

    return roi_texture_map


# ---------------------------------------------------------------------------
# 7. Visualization helper (demo/testing only — NOT in the pipeline path)
# ---------------------------------------------------------------------------

def visualize_energy_map(map_2d, colormap=cv2.COLORMAP_JET):
    """Min-max stretch a 2-D map to [0, 255] uint8 and apply a colormap.

    Parameters
    ----------
    map_2d : np.ndarray
        (H, W) float32, any value range.
    colormap : int
        OpenCV colormap constant (default: cv2.COLORMAP_JET).

    Returns
    -------
    np.ndarray
        (H, W, 3) BGR uint8, suitable for cv2.imwrite.
    """
    lo = map_2d.min()
    hi = map_2d.max()
    if hi - lo < 1e-9:
        # Constant map — avoid division by zero, return mid-gray
        gray = np.full_like(map_2d, 128, dtype=np.uint8)
    else:
        gray = ((map_2d - lo) / (hi - lo) * 255.0).astype(np.uint8)
    return cv2.applyColorMap(gray, colormap)


# ---------------------------------------------------------------------------
# CLI (§5 of roi_p1.md)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import os
    import argparse

    parser = argparse.ArgumentParser(
        description="ROI Texture Map (Stage 8) — standalone CLI.",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # -- single mode --
    sp_single = subparsers.add_parser(
        "single",
        help="Run texture energy on a single image.",
    )
    sp_single.add_argument("image_path", help="Path to input image.")
    sp_single.add_argument("--width", type=int, default=1280)
    sp_single.add_argument("--height", type=int, default=720)
    sp_single.add_argument("--out", default="out_roi_p1/",
                           help="Output directory.")

    # -- pair mode --
    sp_pair = subparsers.add_parser(
        "pair",
        help="Run two-frame ROI texture map (full Stage 8 pipeline).",
    )
    sp_pair.add_argument("frame0_path", help="Path to frame 0.")
    sp_pair.add_argument("frame1_path", help="Path to frame 1.")
    sp_pair.add_argument("--width", type=int, default=1280)
    sp_pair.add_argument("--height", type=int, default=720)
    sp_pair.add_argument("--out", default="out_roi_p1/",
                         help="Output directory.")

    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    target_size = (args.width, args.height)

    # Build filter bank once (reused across modes/frames)
    print("Building Gabor filter bank...")
    sys.stdout.flush()
    bank = build_gabor_filter_bank()
    print(f"  {len(bank)} kernels built.")
    sys.stdout.flush()

    if args.mode == "single":
        # --- single mode ---
        print(f"Loading image: {args.image_path}")
        sys.stdout.flush()
        img = cv2.imread(args.image_path)
        if img is None:
            print(f"ERROR: could not read {args.image_path}", file=sys.stderr)
            sys.exit(1)
        img = cv2.resize(img, target_size)
        print(f"  Resized to {target_size[0]}x{target_size[1]}")
        sys.stdout.flush()

        print("Computing texture energy map...")
        sys.stdout.flush()
        energy_map = compute_texture_energy_map(img, filter_bank=bank)

        print("Applying sigmoid normalization...")
        sys.stdout.flush()
        normed = normalize_sigmoid(energy_map)

        print(f"  shape = {normed.shape}")
        print(f"  dtype = {normed.dtype}")
        print(f"  min   = {normed.min():.6f}")
        print(f"  max   = {normed.max():.6f}")
        print(f"  mean  = {normed.mean():.6f}")
        sys.stdout.flush()

        # Save outputs
        npy_path = os.path.join(args.out, "texture_energy_single.npy")
        np.save(npy_path, normed)
        print(f"  Saved .npy  : {npy_path}")
        sys.stdout.flush()

        vis = visualize_energy_map(normed)
        png_path = os.path.join(args.out, "texture_energy_single.png")
        cv2.imwrite(png_path, vis)
        print(f"  Saved .png  : {png_path}")
        sys.stdout.flush()

        print("Done (single mode).")

    elif args.mode == "pair":
        # --- pair mode ---
        print(f"Loading frame 0: {args.frame0_path}")
        sys.stdout.flush()
        frame0 = cv2.imread(args.frame0_path)
        if frame0 is None:
            print(f"ERROR: could not read {args.frame0_path}", file=sys.stderr)
            sys.exit(1)
        frame0 = cv2.resize(frame0, target_size)

        print(f"Loading frame 1: {args.frame1_path}")
        sys.stdout.flush()
        frame1 = cv2.imread(args.frame1_path)
        if frame1 is None:
            print(f"ERROR: could not read {args.frame1_path}", file=sys.stderr)
            sys.exit(1)
        frame1 = cv2.resize(frame1, target_size)

        print(f"  Resized both to {target_size[0]}x{target_size[1]}")
        sys.stdout.flush()

        print("Computing ROI texture map (two-frame pipeline)...")
        sys.stdout.flush()
        roi_map = get_roi_texture_map(frame0, frame1, filter_bank=bank)

        print(f"  shape = {roi_map.shape}")
        print(f"  dtype = {roi_map.dtype}")
        print(f"  min   = {roi_map.min():.6f}")
        print(f"  max   = {roi_map.max():.6f}")
        print(f"  mean  = {roi_map.mean():.6f}")
        sys.stdout.flush()

        # Save outputs
        npy_path = os.path.join(args.out, "roi_texture_map_pair.npy")
        np.save(npy_path, roi_map)
        print(f"  Saved .npy  : {npy_path}")
        sys.stdout.flush()

        vis = visualize_energy_map(roi_map)
        png_path = os.path.join(args.out, "roi_texture_map_pair.png")
        cv2.imwrite(png_path, vis)
        print(f"  Saved .png  : {png_path}")
        sys.stdout.flush()

        print("Done (pair mode).")
