# roi_fusion.md — ROI Fusion (Weighted Linear Combination)

This document is the implementation guide for `models/roi/roi_fusion.py`, which is
**Stage 11** in `PIPELINE.md`. Read `PIPELINE.md` first (Stage 11 section, now corrected —
see §1 below) for how this stage fits into the overall pipeline. This file goes deep on
*this one stage only*.

## 0. Design requirement — this module must work two ways

1. **Pipeline-integrated**: callable with the `roi_texture_map` output of `roi_p1.py`
   (Stage 8) and the `roi_motion_map` output of `roi_p2.py` (Stage 10).
2. **Standalone**: independently callable on any two arbitrary `(H, W)` maps — no
   dependency on the rest of the pipeline — so it can be run and verified on its own using
   saved `.npy` outputs from `roi_p1`/`roi_p2`, exactly like the two sample files used to
   validate this doc.

## 1. The formula — corrected

The thesis text states α=0.4 "assigns higher relative weight to regions exhibiting
significant motion." For that to be true, **α multiplies the texture map**, so motion
receives the larger `(1 - α)` share:

```
fused[x, y] = α · texture[x, y] + (1 - α) · motion[x, y]
            = 0.4 · texture[x, y]  +  0.6 · motion[x, y]
```

`PIPELINE.md` Stage 11 previously had this backwards (`α · motion + (1-α) · texture`,
which would give motion the *smaller* share at α=0.4) — that's now corrected there too.
Use the formula as written above; do not re-derive it from the raw thesis excerpt again,
that excerpt contains a transcription artifact.

`α` must stay a named, tunable constant (default `0.4`), not an inline literal — consistent
with how `PIPELINE.md` treats every other unresolved/tunable hyperparameter in this repo
(RFR's `T`, the Gabor filter bank params in `roi_p1.md`, etc.).

## 2. I/O contract

| | |
|---|---|
| **Input** | `texture_map`, `motion_map` — both `float32` numpy arrays, shape `(H, W)`, values in `(0, 1)` (sigmoid-bounded, per `roi_p1.py`/`roi_p2.py` output contracts). |
| **Output** | `fused_roi_map` — `float32` numpy array, same `(H, W)` as the inputs, values in `(0, 1)`. |
| **Shape requirement — strict, no resizing** | Both inputs **must already be the same shape**. This module does **not** resize either map to match the other. See §3. |
| **No post-hoc clamping** | Because the weights sum to 1 (`α + (1-α) = 1`) and both inputs are already bounded in `(0, 1)`, the weighted sum is a convex combination and is mathematically guaranteed to stay within `(0, 1)`. Do not add a defensive `np.clip()` — it would silently mask a real upstream bug (e.g. an input that isn't actually sigmoid-bounded) instead of surfacing it. |

## 3. Shape mismatch handling — fail loudly, don't paper over it

Real sample data surfaced an actual mismatch during development of this doc:
`roi_motion_map.npy` was `(1088, 1920)` (~1080p, from the fine-flow resolution) while
`roi_texture_map_pair.npy` was `(720, 1280)` (720p, from the frame-preprocessing target
size). These do not match, despite the requirement (stated when `roi_p2.md` was written)
that `roi_p2`'s output should already match `roi_p1`'s shape.

**This module's responsibility is to detect that and fail immediately, not to fix it.**
The shape contract belongs upstream, in `roi_p1`/`roi_p2` (or in whatever orchestrates
their target resolutions) — resizing silently inside `roi_fusion` would hide a real bug in
an earlier stage every time it happens, which is worse than a loud, early failure during
development and testing.

```python
def fuse_roi_maps(texture_map, motion_map, alpha=0.4):
    if texture_map.shape != motion_map.shape:
        raise ValueError(
            f"roi_fusion: shape mismatch — texture_map {texture_map.shape} vs "
            f"motion_map {motion_map.shape}. These must already match; resizing "
            f"is not this module's responsibility. Check the target resolution "
            f"used by roi_p1 and roi_p2 upstream."
        )
    return alpha * texture_map + (1.0 - alpha) * motion_map
```

If you hit this error while testing with the two sample `.npy` files referenced in this
doc, that is expected — they were captured before this contract was enforced. Don't work
around it by resizing inside your test; use two same-shaped inputs (or fix the upstream
stage that produced the mismatch) to actually exercise this module.

## 4. Function-level API

```python
# models/roi/roi_fusion.py

def fuse_roi_maps(texture_map, motion_map, alpha=0.4):
    """The Stage 11 entrypoint — pipeline-integrated AND standalone.
    texture_map, motion_map: (H, W) float32, values in (0,1). Must be same shape.
    Returns: (H, W) float32, values in (0,1) — mathematically guaranteed by the
    convex-combination property (alpha + (1-alpha) == 1), no clipping needed.
    Raises ValueError on shape mismatch (see §3) — this is not a standalone-mode-only
    check, it applies identically whether called from the pipeline or from the CLI.
    """
```

That's the entire computational surface of this stage — it's a single weighted sum with a
shape guard. There is no separate "single-input" mode the way `roi_p1`/`roi_p2` have one
(compare `compute_texture_energy_map` in `roi_p1.md` §3): fusion is inherently a two-input
operation, so "standalone" here means *callable outside the pipeline on two arbitrary
same-shaped maps*, not *callable on one map alone*.

## 5. Pipeline integration point

Called after Stage 8 (`roi_p1.get_roi_texture_map`) and Stage 10 (`roi_p2`'s motion map
function) have both produced their outputs:

```python
# --- ROI Fusion (Stage 11) --- #
import roi.roi_fusion as roi_fusion   # adjust import path to match final package location

fused_roi_map = roi_fusion.fuse_roi_maps(roi_texture_map, roi_motion_map)
# fused_roi_map: (H, W) float32 numpy array, values in (0,1)
```

Consumed downstream by Stage 14 (DCNv2 GridNet) to guide where deformable convolution is
concentrated — see `PIPELINE.md` Stage 14 and its open-items note (§5.2) on the exact
injection mechanism, which is still unresolved and out of scope for this module.

## 6. Standalone CLI / demo (`__main__` block)

Same pattern as `roi_p1.py`/`roi_p2.py` — `argparse`, load two `.npy` files, run, save
output, print stats:

```
python roi_fusion.py <texture_map.npy> <motion_map.npy> --alpha 0.4 --out out_dir/
```

- Load both `.npy` files, call `fuse_roi_maps`.
- If it raises the shape-mismatch `ValueError`, let it propagate — print the shapes of
  both inputs before raising isn't necessary since the error message already includes
  them, but do NOT catch-and-resize as a "convenience."
- On success: save the fused map as `.npy`, save a colorized visualization (reuse
  `visualize_energy_map`-style helper from `roi_p1.py` if available — same min-max-stretch
  + colormap approach — otherwise a minimal local version is fine since this file has no
  other dependency on `roi_p1.py`), and print `min/max/mean` to stdout.
- Follow the existing logging convention: `print(...)` + `sys.stdout.flush()` after each
  step.

## 7. Correctness checklist

1. **Weight check**: confirm `alpha=0.4` gives motion the larger contribution — e.g. on a
   pixel where `texture=1.0, motion=0.0`, `fused` must equal exactly `0.4`; on
   `texture=0.0, motion=1.0`, `fused` must equal exactly `0.6`. This is the cheapest way to
   catch the formula being silently flipped back to the wrong direction.
2. **Bounds check**: on real (same-shaped) sample maps, confirm `fused_roi_map.min() >= 0`
   and `fused_roi_map.max() <= 1` without any clipping applied — if this ever fails, it
   means an upstream map wasn't actually sigmoid-bounded, which is a bug in `roi_p1`/`roi_p2`
   to chase down, not something to mask here.
3. **Shape-mismatch check**: confirm calling `fuse_roi_maps` with two differently-shaped
   arrays raises `ValueError` (not a silent broadcast, not a crash from a numpy shape
   error further down the line — an explicit, early, readable error).
4. **Weight sensitivity sanity check**: on a real map pair, compare `fused` at `alpha=0.4`
   against `alpha=0.5` (equal weighting) at a few pixels where texture and motion values
   differ noticeably — confirm the `alpha=0.4` result sits closer to the motion value than
   the `alpha=0.5` result does, as a sanity check that the weighting is actually behaving as
   "motion-weighted," not just numerically plausible.

## 8. Parameters flagged as tunable

| Parameter | Default | Where |
|---|---|---|
| `alpha` | 0.4 | `fuse_roi_maps` |

Per the thesis text, this is explicitly expected to be retuned later — keep it a named
default argument, not a hardcoded literal inside the function body.
