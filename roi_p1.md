# roi_p1.md — ROI Texture Map (Gabor Filtering → Energy Pooling → Max Select → Sigmoid)

This document is the implementation guide for `models/roi/roi_p1.py`, which is **Stage 8**
in `PIPELINE.md`. Read `PIPELINE.md` first for how this stage fits into the overall
pipeline (what feeds it, what consumes its output). This file goes deep on *this one stage
only*.

## 0. Design requirement — this module must work two ways

1. **Pipeline-integrated**: callable from `sgm.py` with `input_frame_0_resized` and
   `input_frame_1_resized` (the exact BGR numpy arrays already produced at
   `models/sw_sgm/sgm.py` lines 36–37), returning the final ROI texture map ready to hand
   off to Stage 9.
2. **Standalone**: every function in this module must also be independently callable on a
   *single* arbitrary image, with no dependency on frame1, label maps, VGG, or any other
   pipeline stage — so it can be run and visually/numerically verified on its own for
   testing and demonstration.

The function design below (§3) is structured specifically so both of these are true at
once: low-level functions operate on one image at a time, and the two-frame pipeline
entrypoint is a thin wrapper that calls the single-image path twice.

## 1. I/O contract

| | |
|---|---|
| **Input** | `frame0_bgr`, `frame1_bgr` — BGR `uint8` numpy arrays, shape `(H, W, 3)`. This matches `input_frame_0_resized`/`input_frame_1_resized` in `sgm.py` exactly (raw `cv2.imread` + `cv2.resize` output, **no** BGR→RGB conversion, no normalization). |
| **Output** | `roi_texture_map` — `float32` numpy array, shape `(H, W)`, values in `(0, 1)`. |
| **Boundary note** | This module stays classical (numpy/OpenCV) end to end — no `torch` anywhere in `roi_p1.py`. Converting the final `(H, W)` array into a `(1, 1, H, W)` torch tensor for concatenation happens in Stage 9's code, not here. Keep that conversion out of this file. |

## 2. Algorithm — step by step

### Step 2.1 — Grayscale conversion
Gabor filtering runs on grayscale, not per-RGB-channel (confirmed). Convert with
`cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)`, then cast to `float32` and scale to `[0, 1]`
(divide by 255). Working in `[0, 1]` keeps energy magnitudes in a predictable range
regardless of source bit depth — don't leave it in `uint8`/`[0, 255]`.

### Step 2.2 — Gabor filter bank construction
**Orientation/frequency count is configurable, not fixed** — treat `num_orientations` and
`num_frequencies` as constructor/function parameters with **default `4 × 2 = 8` channels**
(this mirrors how Stage 9's `T` is handled in `PIPELINE.md`: a documented default, not a
thesis-mandated value, tunable later).

For each `(orientation, frequency)` pair, build one real-valued kernel via
`cv2.getGaborKernel(ksize, sigma, theta, lambd, gamma, psi, ktype=cv2.CV_32F)`:

- **`theta`** (orientation): `num_orientations` angles evenly spaced over `[0, π)`. Default
  4 → `[0°, 45°, 90°, 135°]` in radians.
- **`lambd`** (wavelength, controls frequency): one value per frequency band. Default 2
  bands → `[10.0, 4.0]` pixels (longer wavelength = lower frequency = coarser texture;
  shorter wavelength = higher frequency = finer texture). **These two numbers are
  placeholder defaults, not thesis-derived — flag as tunable.**
  - Note: with 2 bands the "low/high" naming in the worked example maps directly:
    `lambd=10.0` → low-frequency channels, `lambd=4.0` → high-frequency channels.
- **`sigma`** (Gaussian envelope size): derive per-band from wavelength,
  `sigma = 0.56 * lambd`, a standard rule of thumb giving roughly 1-octave bandwidth. Don't
  hardcode a single sigma across both bands — it should scale with `lambd`.
- **`gamma`** (spatial aspect ratio): `0.5` (elongated filter — standard default for texture
  analysis, not orientation-selective edge detection).
- **`psi`** (phase offset): `0` (even-symmetric / cosine-phase filter). This is what makes
  the response signed — see §2.4 for why that's fine.
- **`ksize`**: derive from sigma, not fixed: `ksize = int(np.ceil(sigma * 6)) | 1` (the
  `| 1` forces odd size). Don't use a single global kernel size for both frequency bands —
  the high-frequency (small `lambd`, small `sigma`) kernel should be smaller than the
  low-frequency one.

Return the filter bank as a flat `list` of `num_orientations * num_frequencies` 2D numpy
kernels, in a fixed, documented order (e.g. outer loop over frequency bands, inner loop over
orientations) — the order doesn't affect correctness (energy pooling is order-invariant),
but keep it consistent so debugging is sane.

### Step 2.3 — Apply filter bank
Convolve the grayscale float image with each kernel via `cv2.filter2D(gray, cv2.CV_32F,
kernel, borderType=cv2.BORDER_REFLECT101)`. Use `BORDER_REFLECT101` (not zero-padding) so
edge pixels don't get artificially suppressed toward zero, and so output spatial size stays
`(H, W)` for every kernel. Stack all responses into shape `(num_filters, H, W)`.

**Important — do not take `abs()` or clip here.** Each response is a signed float (can be
negative). Leave it signed; squaring in the next step handles sign correctly on its own.

### Step 2.4 — Energy pooling
This is the step you already worked out correctly — confirmed correct, restating precisely
for the implementation:

For each pixel `(x, y)`, treat the `num_filters` response values as a vector across the
channel axis and take its L2 norm (vector magnitude):

```
E(x, y) = sqrt( sum over c of response[c, x, y]^2 )
```

Implementation: `np.sqrt(np.sum(response_stack ** 2, axis=0))` → shape `(H, W)`.

**Verification case (use this as a literal unit test for `energy_pooling()`):**
Given the 8-channel vector `[0.80, 0.20, 0.10, 0.15, 0.90, 0.25, 0.10, 0.20]`, the function
must return `≈ 1.2767` (`sqrt(1.63)`). This is your ground-truth for "the pooling math is
implemented correctly," independent of anything Gabor-specific — write it as an actual
`assert abs(energy_pooling(test_vector) - 1.2767) < 1e-3` style test, not just a manual
check.

### Step 2.5 — Two-frame combination (only in the pipeline entrypoint, not the single-image path)
1. Run steps 2.1–2.4 independently on `frame0_bgr` and `frame1_bgr` → `energy_map0`,
   `energy_map1`, each `(H, W)`.
2. Element-wise max: `combined = np.maximum(energy_map0, energy_map1)`.
3. Normalize (§2.6) the combined map — **not** each frame's map individually. Order matters:
   max first, then normalize, per the thesis text.

### Step 2.6 — Sigmoid normalization
Raw energy values from step 2.4 are unbounded and image-dependent, so a bare
`1/(1+exp(-x))` on raw values will saturate near 0 or 1 almost everywhere depending on scale.
**Proposed default** (flag as tunable, not thesis-specified): z-score the combined map using
its own mean/std before the sigmoid, so the sigmoid's useful range is always centered on the
image's own energy distribution:

```python
def normalize_sigmoid(energy_map, eps=1e-6):
    mean = energy_map.mean()
    std = energy_map.std() + eps
    z = (energy_map - mean) / std
    return 1.0 / (1.0 + np.exp(-z))
```

This is an engineering choice to make the sigmoid meaningful, not a thesis-given formula —
if a fixed (non-adaptive) scale/bias is preferred instead, that's a one-line change inside
this function; keep the z-score version as the default until told otherwise.

## 3. Function-level API

```python
# models/roi/roi_p1.py

def build_gabor_filter_bank(num_orientations=4, num_frequencies=2,
                             lambdas=None, gamma=0.5, psi=0):
    """Returns list[np.ndarray], length num_orientations * num_frequencies.
    lambdas: list of wavelengths, one per frequency band, len == num_frequencies.
             Defaults to [10.0, 4.0] if None and num_frequencies == 2.
    Standalone-testable: no image needed, pure kernel construction."""

def apply_gabor_filter_bank(gray_f32, filter_bank):
    """gray_f32: (H, W) float32 in [0,1]. Returns (num_filters, H, W) float32.
    Standalone-testable: works on any single grayscale image."""

def energy_pooling(response_stack):
    """response_stack: (num_filters, H, W) or (num_filters,) for the unit-test case.
    Returns (H, W) or scalar. Pure math, no image I/O — the easiest function to unit test."""

def compute_texture_energy_map(frame_bgr, filter_bank=None, **gabor_kwargs):
    """The single-image entrypoint. frame_bgr: (H,W,3) uint8.
    If filter_bank is None, builds one via build_gabor_filter_bank(**gabor_kwargs).
    Chains: BGR->gray->apply_gabor_filter_bank->energy_pooling.
    Returns (H, W) float32, UN-normalized (no sigmoid yet).
    *** This is the function to call for standalone/demo use on one image. ***"""

def normalize_sigmoid(energy_map, eps=1e-6):
    """(H, W) float32 in, (H, W) float32 in (0,1) out."""

def get_roi_texture_map(frame0_bgr, frame1_bgr, filter_bank=None, **gabor_kwargs):
    """The Stage 8 pipeline entrypoint — this is what sgm.py calls.
    Builds one filter_bank and reuses it for both frames (don't rebuild per-frame —
    it's the same bank, rebuilding twice is wasted work).
    Chains: compute_texture_energy_map(frame0) and (frame1) -> np.maximum -> normalize_sigmoid.
    Returns (H, W) float32 in (0,1)."""

def visualize_energy_map(map_2d, colormap=cv2.COLORMAP_JET):
    """Helper for demo/testing only — NOT part of the pipeline path.
    map_2d: (H,W) float32, any range. Min-max stretches to [0,255] uint8, applies colormap.
    Returns (H,W,3) BGR uint8, suitable for cv2.imwrite. Lets you visually confirm textured
    regions light up more than flat/textureless regions."""
```

## 4. Pipeline integration point

In `models/sw_sgm/sgm.py`, insert the call right after the resize step (line 37), independent
of the color-segmentation block that follows it — this stage doesn't need label maps or
anything else from Stage 2 onward:

```python
# --- ROI Texture Map (Stage 8) --- #
import roi.roi_p1 as roi_p1   # adjust import path to match final package location

roi_texture_map = roi_p1.get_roi_texture_map(input_frame_0_resized, input_frame_1_resized)
# roi_texture_map: (H, W) float32 numpy array, values in (0,1)
```

This can run in parallel with (before, after, or interleaved with) the color-segmentation
and coarse-flow blocks — there's no data dependency between them. Stage 9 is the consumer:
it will need `roi_texture_map` converted to a `(1, 1, H, W)` torch tensor and possibly
resized to match whatever resolution the RFR's coarse-flow initialization uses — that
conversion/resizing is Stage 9's responsibility, not this module's.

## 5. Standalone CLI / demo (`__main__` block)

Mirror the existing repo pattern (`color_segmentation.py`'s `argparse` + batch-loop style).
This one should support **two modes** so both design requirements in §0 are demonstrable
from the command line:

```
python roi_p1.py single <image_path> --width 1280 --height 720 --out out_dir/
python roi_p1.py pair <frame0_path> <frame1_path> --width 1280 --height 720 --out out_dir/
```

- **`single` mode**: load one image, resize, run `compute_texture_energy_map` +
  `normalize_sigmoid`, save the raw `.npy`, save a `visualize_energy_map` colorized `.png`,
  and print `min/max/mean` of the output map to stdout. This is the fastest way to sanity
  check the Gabor + energy-pooling math in isolation, before frame1 or sigmoid combination
  are involved.
- **`pair` mode**: load both frames, resize both, run the full `get_roi_texture_map`, save
  `.npy` + colorized `.png` for the combined result, print stats. This replicates exactly
  what Stage 8 hands to Stage 9, without needing any other stage of the pipeline running.
- Follow the existing logging convention: `print(...)` + `sys.stdout.flush()` after each
  major step, matching `color_segmentation.py`.

## 6. Correctness checklist (use this to confirm the implementation is actually working)

1. `energy_pooling([0.80, 0.20, 0.10, 0.15, 0.90, 0.25, 0.10, 0.20]) ≈ 1.2767` — exact
   numeric check, no image needed.
2. On a real anime frame, run `single` mode and visually inspect the colorized output:
   flat/textureless regions (solid color fills, blank sky) should read as low energy (cool
   colors on a JET colormap); detailed regions (hatching, fabric patterns, foliage, hair
   strands) should read as high energy (warm colors). If flat regions are lighting up as
   strongly as detailed ones, the filter bank's `lambd`/`sigma` values likely need retuning.
3. Run `pair` mode on two frames where one has more texture detail than the other in the
   same region — confirm the combined map takes the higher of the two at that location
   (that's what the `np.maximum` step is for; a quick way to check is comparing the `single`
   mode output for each frame against the `pair` mode output at the same pixel).
4. Confirm output dtype/shape/range exactly: `float32`, `(H, W)`, values strictly within
   `(0, 1)` (sigmoid output never hits exactly 0 or 1).

## 7. Parameters flagged as tunable (not thesis-derived — engineering defaults)

| Parameter | Default | Where |
|---|---|---|
| `num_orientations` | 4 | `build_gabor_filter_bank` |
| `num_frequencies` | 2 | `build_gabor_filter_bank` |
| `lambdas` (wavelengths) | `[10.0, 4.0]` | `build_gabor_filter_bank` |
| `gamma` | 0.5 | `build_gabor_filter_bank` |
| `psi` | 0 | `build_gabor_filter_bank` |
| `sigma` (per band) | `0.56 * lambd` | `build_gabor_filter_bank` |
| `ksize` (per band) | `ceil(sigma * 6) | 1` | `build_gabor_filter_bank` |
| sigmoid pre-scaling | z-score (mean/std of combined map) | `normalize_sigmoid` |

None of these have a value given by the thesis text — they're implementation defaults so the
AI coding tool has concrete numbers to start from instead of guessing, but all are expected
to be retuned once real output is visually/quantitatively evaluated.
