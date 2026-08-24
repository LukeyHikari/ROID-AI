# roi_p2.md — ROI Motion Magnitude Map (Bidirectional Displacement → Max Select → Sigmoid)

This document is the implementation guide for `models/roi/roi_p2.py`, which is **Stage 10**
in `PIPELINE.md`. Read `PIPELINE.md` first for how this stage fits into the overall
pipeline (what feeds it, what consumes its output). This file goes deep on *this one stage
only*. It mirrors `roi_p1.md`'s structure and level of detail — read that doc too if you
haven't, since Stage 11 (ROI Fusion) will combine both stages' outputs and they're expected
to be shape-compatible.

## 0. Design requirement — this module must work two ways

1. **Pipeline-integrated**: callable from wherever Stage 9 (FPN RFR) produces its output,
   with `fine_flow_0to1` and `fine_flow_1to0` passed in directly, returning the final ROI
   motion magnitude map ready to hand off to Stage 11 (ROI Fusion).
2. **Standalone**: every function in this module must also be independently callable and
   testable without Stage 9 actually running — i.e. runnable against pre-computed flow
   arrays saved to disk (`.npy`), with no dependency on the RFR module, FPN, or any other
   pipeline stage. This is how the module gets verified during development, since Stage 9
   doesn't exist yet.
   - **Scope note:** standalone mode loads flow from `.npy` files only. It does **not**
     compute flow from a raw frame pair (e.g. via `cv2.optflow` DIS) as a stand-in for
     Stage 9 — that would be scope creep into Stage 9's job and isn't needed since Stage 9's
     eventual output format (bidirectional flow arrays) is already well-defined and
     available to test against (see the two example `.npy` files referenced in §5).

The function design below (§3) is structured so both of these are true at once: low-level
functions operate on a single flow array at a time, and the two-flow pipeline entrypoint is
a thin wrapper that calls the single-flow path twice.

## 1. I/O contract

| | |
|---|---|
| **Input** | `flow_0to1`, `flow_1to0` — `float32` numpy arrays, each either `(2, H, W)` or `(1, 2, H, W)` (batch dim optional; functions auto-detect and squeeze it internally — see §3). Channel `0` = X (horizontal, `dx`) displacement, channel `1` = Y (vertical, `dy`) displacement, **same convention as Stage 7's `coarse_guidance_flow`**. This matches Stage 9's documented output shape in `PIPELINE.md` §3 (`(2, H, W)` or `(1,2,H,W)` as tensor) and the two example flow arrays provided for testing (`fine_flow_F12.npy` ≈ `fine_flow_0to1`, `fine_flow_F21.npy` ≈ `fine_flow_1to0`, both `(1, 2, H, W)` float32). |
| **Output** | `roi_motion_map` — `float32` numpy array, shape `(H, W)`, values in `(0, 1)`. |
| **Boundary note** | This module stays classical (numpy) end to end — no `torch` anywhere in `roi_p2.py`, same boundary rule as `roi_p1.py`. Converting the final `(H, W)` array into a `(1, 1, H, W)` torch tensor happens downstream (Stage 11 / wherever it's concatenated for Stage 14's DCN gating), not here. **This also means `roi_p2.py`'s output shape is deliberately identical to `roi_p1.py`'s (`(H, W)`, not the `(1, H, W)` shown in `PIPELINE.md`'s data-contract table)** — this is intentional and required so Stage 11 can fuse the two maps directly (e.g. `α * roi_motion_map + (1 - α) * roi_texture_map`) without a shape-reconciliation step in between. |

## 2. Algorithm — step by step

### Step 2.1 — Batch-dim handling
Before any math, normalize input shape: if a flow array arrives as `(1, 2, H, W)`, squeeze
the leading dim down to `(2, H, W)`. If it's already `(2, H, W)`, use as-is. Do this via a
small shared helper (see `_squeeze_flow` in §3) rather than repeating the check inline in
every function — both `flow_0to1` and `flow_1to0` need it independently, since nothing
guarantees they arrive with matching leading dims.

### Step 2.2 — Per-pixel displacement magnitude
For a single flow array `(2, H, W)` with channel 0 = `dx`, channel 1 = `dy`:

```
magnitude(x, y) = sqrt( dx(x, y)^2 + dy(x, y)^2 )
```

Implementation: `np.sqrt(flow[0] ** 2 + flow[1] ** 2)` → shape `(H, W)`, `float32`,
non-negative. This is the Euclidean pixel-displacement magnitude at each location — how far
that pixel moved between the two frames, regardless of direction. Do this independently for
`flow_0to1` and `flow_1to0` — do **not** combine the two flow arrays before taking the
magnitude; each direction's magnitude must be computed on its own array first (see §2.3 for
why order matters here, mirroring the max-before-normalize ordering rule in `roi_p1.md`
§2.5).

### Step 2.3 — Bidirectional max selection
Once both directions have their own magnitude map:

```
combined = np.maximum(magnitude_0to1, magnitude_1to0)
```

Element-wise max, same pattern as `roi_p1.md`'s frame0/frame1 combination — this captures
whichever direction shows the larger displacement at each pixel, since a pixel might move
more when tracked forward than backward (or vice versa) due to occlusion, disocclusion, or
flow-estimation noise, and the larger of the two is the more informative signal for "this
region has real motion happening."

### Step 2.4 — Sigmoid normalization
Same rationale as `roi_p1.md` §2.6: raw pixel-displacement magnitudes are unbounded and
scene-dependent (the two example flow arrays alone range from near-zero to several hundred
pixels of displacement), so a bare `1/(1+exp(-x))` on raw values would saturate near 0 or 1
almost everywhere. **Default**: z-score the combined map using its own mean/std before the
sigmoid, identical approach to `roi_p1.py`'s `normalize_sigmoid`:

```python
def normalize_sigmoid(motion_map, eps=1e-6):
    mean = motion_map.mean()
    std = motion_map.std() + eps
    z = (motion_map - mean) / std
    return 1.0 / (1.0 + np.exp(-z))
```

**This is a relative, per-frame-pair normalization** — a given output value (e.g. `0.8`)
does not correspond to a fixed physical displacement across different clips, since it's
scaled by that clip's own mean/std. That's an accepted tradeoff for now (consistency with
`roi_p1.py`, and it avoids guessing an untuned absolute-scale constant), but it may not be
the right long-term choice for motion specifically, since pixel displacement — unlike Gabor
energy — has real, comparable physical meaning across scenes.

**Action item — add this exact comment directly above the `normalize_sigmoid` function (or
inline at the z-score lines) in `roi_p2.py`:**

```python
# TODO(tunable): using z-score normalization for consistency with roi_p1.py's texture map.
# Revisit this — motion magnitude (unlike Gabor energy) has real physical meaning (pixels of
# displacement), so a fixed scale/bias (e.g. normalize by a max-displacement constant tied to
# frame resolution) may be more appropriate than per-frame-pair z-scoring. Flagged for a
# later decision once real motion-map output has been visually/quantitatively evaluated.
```

Whether `roi_p2.py` reuses `roi_p1.py`'s `normalize_sigmoid` via import (both live in
`models/roi/`, so `from roi_p1 import normalize_sigmoid` is a natural same-package reuse and
keeps the two maps' normalization guaranteed identical unless deliberately changed) or
defines its own identical copy locally (fully standalone, no cross-file dependency even
within the package) is an open style choice — either is acceptable, but whichever is chosen,
the TODO comment above must live next to wherever the z-score math actually executes.

## 3. Function-level API

```python
# models/roi/roi_p2.py

def _squeeze_flow(flow):
    """flow: (2, H, W) or (1, 2, H, W) float32 numpy array.
    Returns (2, H, W), squeezing a leading batch dim of size 1 if present.
    Raises a clear error if the shape doesn't match either accepted form."""

def compute_displacement_magnitude(flow):
    """flow: (2, H, W) or (1, 2, H, W) float32, channel 0 = dx, channel 1 = dy.
    Internally calls _squeeze_flow first.
    Returns (H, W) float32, non-negative — per-pixel Euclidean displacement magnitude.
    Standalone-testable: works on any single flow array, no pipeline dependency."""

def bidirectional_max_select(magnitude_0to1, magnitude_1to0):
    """Both args: (H, W) float32 magnitude maps (already computed, not raw flow).
    Returns (H, W) float32 = np.maximum(magnitude_0to1, magnitude_1to0).
    Pure math, no I/O — easy to unit test with small hand-built arrays."""

def normalize_sigmoid(motion_map, eps=1e-6):
    """(H, W) float32 in, (H, W) float32 in (0,1) out. Z-score then sigmoid.
    See the TODO(tunable) comment requirement in §2.4 — must appear at this function's
    call site regardless of whether this is a local definition or imported from roi_p1.py."""

def get_roi_motion_map(flow_0to1, flow_1to0):
    """The Stage 10 pipeline entrypoint — this is what consumes Stage 9's output.
    flow_0to1, flow_1to0: each (2, H, W) or (1, 2, H, W) float32.
    Chains: compute_displacement_magnitude(flow_0to1) and (flow_1to0)
            -> bidirectional_max_select -> normalize_sigmoid.
    Returns (H, W) float32 in (0,1) — same shape convention as roi_p1.get_roi_texture_map,
    so Stage 11 can fuse the two directly."""

def visualize_motion_map(map_2d, colormap=cv2.COLORMAP_JET):
    """Helper for demo/testing only — NOT part of the pipeline path.
    map_2d: (H,W) float32, any range. Min-max stretches to [0,255] uint8, applies colormap.
    Returns (H,W,3) BGR uint8, suitable for cv2.imwrite. Lets you visually confirm
    fast-motion regions light up more than static/background regions.
    Mirrors roi_p1.py's visualize_energy_map — consider reusing that function directly via
    import rather than duplicating it, since the visualization logic is identical."""
```

## 4. Pipeline integration point

Wherever Stage 9 (FPN RFR) finishes producing its bidirectional fine flow — currently
`models/rfr/rfr.py`, not yet implemented — insert the call immediately after, before Stage
11 (ROI Fusion) runs:

```python
# --- ROI Motion Magnitude Map (Stage 10) --- #
import roi.roi_p2 as roi_p2   # adjust import path to match final package location

roi_motion_map = roi_p2.get_roi_motion_map(fine_flow_0to1, fine_flow_1to0)
# roi_motion_map: (H, W) float32 numpy array, values in (0,1)
```

This has a hard data dependency on Stage 9's output (unlike Stage 8, which had none) — it
cannot run until `fine_flow_0to1`/`fine_flow_1to0` exist. Stage 11 is the consumer: it takes
`roi_motion_map` alongside `roi_texture_map` (Stage 8) and combines them via the documented
fusion formula (`α * roi_motion_map + (1 - α) * roi_texture_map`, `α = 0.4`) — both inputs
to that formula must already be `(H, W)` numpy arrays in `(0,1)`, which is exactly what both
`roi_p1.get_roi_texture_map` and `roi_p2.get_roi_motion_map` return, by design.

## 5. Standalone CLI / demo (`__main__` block)

Mirror the existing repo pattern (`color_segmentation.py`'s `argparse` + `print(...)` +
`sys.stdout.flush()` logging style, same as `roi_p1.py`'s CLI). Since motion magnitude is
inherently bidirectional — there's no meaningful "single-flow" motion map the way there was
a meaningful "single-image" texture map in Stage 8 — this CLI has one mode, not two:

```
python roi_p2.py --flow0to1 fine_flow_F12.npy --flow1to0 fine_flow_F21.npy --out out_dir/
```

- Load both `.npy` files via `np.load`.
- Run `get_roi_motion_map` on the pair.
- Save the raw `.npy` output and a `visualize_motion_map` colorized `.png` to `--out`.
- Print `min/max/mean` of the output map to stdout, plus the pre-squeeze input shapes (so a
  shape mismatch is visible immediately rather than failing silently inside `_squeeze_flow`).
- Follow the same `print(...)` + `sys.stdout.flush()` logging convention after each major
  step (load → magnitude → max-select → normalize → save) as `color_segmentation.py` and
  `roi_p1.py`.

The two example arrays provided for this task — `fine_flow_F12.npy` (→ `flow_0to1`) and
`fine_flow_F21.npy` (→ `flow_1to0`), both `(1, 2, 1088, 1920)` float32 — are exactly the
input this CLI is meant to run against, and are the primary way to verify this module works
correctly before Stage 9 exists.

## 6. Correctness checklist (use this to confirm the implementation is actually working)

1. **Magnitude unit test** — hand-build a small flow array, e.g. `dx=3.0, dy=4.0` at one
   pixel with everything else zero, and confirm `compute_displacement_magnitude` returns
   `5.0` at that pixel (`3-4-5` triangle) and `0.0` elsewhere. No image or real flow data
   needed — write this as an actual `assert` per `roi_p1.md`'s testing style, not a manual
   check.
2. **Batch-dim squeeze test** — confirm `compute_displacement_magnitude` returns identical
   output whether given a `(2, H, W)` array or the same data wrapped as `(1, 2, H, W)`.
3. **Max-select correctness** — hand-build two small magnitude maps where direction A is
   larger at one location and direction B is larger at another; confirm
   `bidirectional_max_select` picks the correct value at each location independently (not
   just an average or a global comparison).
4. **On the provided example flows** — run the CLI (§5) on `fine_flow_F12.npy` /
   `fine_flow_F21.npy` and visually inspect the colorized output: regions with large
   apparent motion (fast-moving objects/limbs, camera pans) should read as high magnitude
   (warm colors on a JET colormap) before normalization even flattens the contrast via
   z-scoring; static/background regions should read low. Also print raw (pre-sigmoid) max
   displacement and sanity-check it against the known `.npy` min/max (`F12` and `F21` each
   have max magnitudes in the hundreds of pixels for the provided example — confirm the
   computed combined-magnitude max is in a similar range before normalization).
5. **Shape/dtype/range** — confirm output is exactly `float32`, `(H, W)` (not `(1,H,W)` or
   `(1,1,H,W)`), values strictly within `(0, 1)`.
6. **Fusion-readiness check** — confirm `roi_p2.get_roi_motion_map(...)`'s output shape
   matches `roi_p1.get_roi_texture_map(...)`'s output shape exactly on the same frame
   resolution, since Stage 11 depends on this without an explicit reshape step.

## 7. Parameters flagged as tunable (not thesis-derived — engineering defaults)

| Parameter | Default | Where |
|---|---|---|
| sigmoid pre-scaling | z-score (mean/std of combined map) | `normalize_sigmoid` — **see §2.4, flagged for likely change to a fixed/absolute scale later; TODO comment required in code** |
| channel order (dx=0, dy=1) | inherited from Stage 7's `coarse_guidance_flow` convention | `compute_displacement_magnitude` — carried over by analogy, not independently re-confirmed for Stage 9's output; if Stage 9's actual channel order ever turns out to differ, this function is the one place that assumption lives |

None of these have a value given by the thesis text. The z-score choice in particular is
expected to be revisited once real motion-map output has been evaluated — that's the one
line item in this stage most likely to change, more so than any texture-map parameter,
since displacement magnitude (unlike Gabor energy) has an absolute physical scale that a
per-clip z-score deliberately discards.
