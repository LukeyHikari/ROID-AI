# Upstream Issue Report: RFR (Stage 9) Divergence in Low-Texture Regions

**Filed by:** ROI Motion Map (Stage 10) team
**Responsible module:** `models/rfr/` — FPN Recurrent Flow Refinement (Stage 9)
**Date:** 2026-08-11
**Severity:** High — produces a dominant false hotspot in the downstream ROI motion map, which propagates into the fused ROI map (Stage 11) and will misguide the DCNv2 GridNet (Stage 14)

---

## Summary

While testing Stage 10 (`roi_p2.py`), we observed a large false hotspot on the right side of `roi_motion_map.png` — a region with no visible motion in the source frames (`frame1.jpg` → `frame3.jpg`). Diagnostic testing confirmed:

1. **The hotspot is real in the raw flow data** — not a normalization artifact from Stage 10.
2. **The coarse flow (Stage 7 / SGM) is clean** — the hotspot region has near-zero displacement in `coarse_flow_0to1.npy` / `coarse_flow_1to0.npy`.
3. **The RFR (Stage 9) is the sole source of the problem** — the ConvGRU iterations diverge in the low-texture region, amplifying a clean ~1 px coarse initialization to ~150 px mean / 434 px max in the fine flow output.

> [!IMPORTANT]
> The SGM (Stage 7) has been **cleared as a suspect**. Its validity filters (magnitude ≤250, union rate >0.8) correctly zeroed out the unreliable dark-on-dark region. The problem is entirely within the RFR's recurrent refinement.

---

## Evidence

### Source frames in the hotspot region

The right side of both `frame1.jpg` and `frame3.jpg` shows the character's **dark mane/hair overlapping a black background** — a very low-texture, low-contrast area with no discernible features to track and no visible motion between frames.

### Coarse flow vs. fine flow comparison

| Metric | Coarse Flow (Stage 7) | Fine Flow (Stage 9) | Amplification |
|---|---|---|---|
| **Hotspot region mean** | **0.98 px** | **149.45 px** | **~152×** |
| **Hotspot region max** | **27.55 px** | **433.96 px** | **~16×** |
| **Hotspot region median** | **0.00 px** | **111.12 px** | ∞ |
| Real-motion region mean | 9.24 px | 21.58 px | ~2.3× |

The coarse flow is essentially zero in the hotspot region (median = 0.00 px, most pixels have exactly zero flow). The RFR took this clean initialization and produced displacements up to **434 pixels** — far exceeding any physically plausible motion.

In contrast, the real-motion region (face/mouth, where actual subtle motion exists) was refined from 9.24 → 21.58 px — a reasonable 2.3× refinement. **The RFR is working correctly in textured regions but diverging catastrophically in textureless ones.**

### Coarse flow resolution note

The coarse flow is at `(2, 720, 1280)` while the fine flow is at `(2, 1088, 1920)`. Crop coordinates were scaled proportionally for the comparison. Despite the resolution difference, the conclusion is unambiguous — the coarse flow hotspot region is uniformly dark (near-zero).

### Full raw magnitude statistics

**Coarse flow — hotspot region** (rows 35–683, cols 921–1241 at 720×1280):
```
COARSE_0to1:  min=0.0000, max=22.82, mean=0.72, median=0.00
COARSE_1to0:  min=0.0000, max=27.55, mean=0.86, median=0.00
COARSE_COMBINED: min=0.0000, max=27.55, mean=0.98, median=0.00
```

**Fine flow — hotspot region** (rows 54–1033, cols 1382–1862 at 1088×1920):
```
FINE_COMBINED: min=0.29, max=433.96, mean=149.45, median=111.12
```

**Coarse flow — real motion region** (face/mouth area):
```
COARSE_COMBINED: min=0.00, max=26.19, mean=9.24, median=12.32
```

**Fine flow — real motion region**:
```
FINE_COMBINED: min=2.05, max=34.46, mean=21.58, median=22.16
```

---

## Root Cause Analysis

This is a **ConvGRU divergence in textureless regions** — a known failure pattern in recurrent flow refinement architectures:

1. **The coarse flow initialization is correct** — SGM's validity filters appropriately set the flow to zero in the low-texture region where no reliable superpixel match exists.
2. **The ConvGRU has no constraint signal** — in a region with no texture (no gradient, no edges, no features), the recurrent updates have no visual evidence to anchor to. Each iteration's residual prediction is essentially unconstrained noise.
3. **Residuals accumulate across iterations** — without a grounding signal, the unconstrained residuals compound over `T` iterations, causing the flow magnitude to grow unboundedly. This is why the divergence is so extreme (~150× amplification).
4. **The error is spatially coherent** — the ConvGRU's spatial convolutions propagate and smooth the error across the textureless region, producing a large contiguous blob rather than scattered noise.

---

## Downstream Impact if Not Addressed

```
Stage 9 (RFR)  →  Stage 10 (motion map)  →  Stage 11 (fusion)  →  Stage 14 (DCNv2 GridNet)
  434 px false        false hotspot           dominates fused map     max deformation applied
  displacement        in motion map           (motion has 60% weight) to a region needing none
```

The fused ROI map (Stage 11) uses `α=0.4 × texture + 0.6 × motion`. Even if the texture map correctly reads low in this region, the motion map's false hotspot at 60% weight will dominate and cause the DCNv2 GridNet to apply **maximum geometric deformation to a static area**, likely producing visible interpolation artifacts in the final douga.

---

## Recommended Investigation Steps

### 1. Visualize per-iteration flow magnitude

Dump the flow estimate after each ConvGRU iteration and plot magnitude in the hotspot region:
```
Iteration 0 (init from coarse): ~1 px  (expected)
Iteration 1: ? px
Iteration 2: ? px
...
Iteration T: 150+ px  (observed in output)
```
This will show exactly which iteration the divergence begins and how fast it grows. If it's linear, the residuals are consistently biased in one direction. If exponential, there may be a feedback loop.

### 2. Check if the ROI texture map concatenation is implemented

Per `PIPELINE.md` Stage 9:

> *"the ROI texture map is concatenated with the coarse-flow-derived initialization before the recurrent refinement starts"*

**Is this concatenation currently implemented?** If not, that is the most likely explanation for the divergence — the RFR has no signal telling it where flow estimates are unreliable.

### 3. Inspect the residual prediction head

Check whether the ConvGRU's output residual has any magnitude constraint (e.g., tanh activation bounding the per-iteration update, or a learned confidence mask). If the residual head uses unbounded activations (raw linear output), unconstrained regions can produce arbitrarily large updates per iteration.

---

## Recommended Fix: Use the ROI Texture Map (architecturally correct)

The thesis architecture already specifies concatenating the **ROI texture map (Stage 8)** into the RFR initialization. This is **the designed mechanism** for exactly this failure mode:

- The ROI texture map quantifies local texture energy via Gabor filtering.
- It correctly reads as **very low** in the dark-mane-on-dark-background hotspot region (no texture = no Gabor response = low energy).
- It correctly reads as **high** in the face/whiskers/mouth region (edges, lines, detail = strong Gabor response).

If the RFR uses this signal properly:

| Texture signal | Expected RFR behavior |
|---|---|
| **High** (textured region) | Flow updates trusted — reliable visual features exist for correspondence |
| **Low** (textureless region) | Flow updates suppressed/regularized — no visual features to anchor flow estimation |

This would directly prevent the observed divergence by giving the ConvGRU an explicit "confidence" channel. The network can learn to gate its residual updates by the texture signal, producing near-zero updates in low-texture regions (preserving the clean coarse initialization) while still refining flow in textured regions.

### Why this is better than post-hoc fixes

- It addresses the **root cause** (unconstrained updates in textureless regions) rather than symptoms.
- It's **architecturally specified by the thesis** — not a hack or workaround.
- It **preserves the RFR's ability** to refine flow in textured regions (unlike a global magnitude cap).
- The ROI texture map is already produced by Stage 8 and available as input.

### Complementary defenses (optional, lower priority)

If a full texture-map integration isn't immediately feasible:

1. **Per-iteration residual clamping**: Clamp the ConvGRU's output residual to `±K` pixels per iteration (e.g., `K=10`). This prevents runaway divergence while still allowing refinement. The total flow change over `T` iterations would be bounded to `T×K`.

2. **Post-RFR magnitude clipping**: Clip the final output flow magnitude to the 99th percentile of the distribution. Blunt but effective as a safety net.

3. **Confidence-weighted output**: If the RFR can output a per-pixel confidence score alongside the flow, Stage 10 can use it to mask unreliable regions.

---

## Diagnostic Materials

Files in `out_roi/step1_diag/`:

| File | Description |
|---|---|
| `coarse_combined_max.png` | Coarse flow `max(‖0to1‖, ‖1to0‖)` — hotspot region is dark blue (clean) |
| `coarse_mag_0to1.png` | Coarse flow `‖0to1‖` direction |
| `coarse_mag_1to0.png` | Coarse flow `‖1to0‖` direction |
| `raw_mag_F12.png` | Fine flow `‖F12‖` — hotspot clearly visible |
| `raw_mag_F21.png` | Fine flow `‖F21‖` — hotspot clearly visible |
| `raw_combined_max.png` | Fine flow combined — red rect = hotspot, green rect = real motion |
| `normalized_sigmoid.png` | After Stage 10 normalization — for reference |

---

## Status

- **Stage 7 (SGM):** ✅ Cleared — coarse flow is clean in the hotspot region.
- **Stage 9 (RFR):** ❌ ConvGRU diverging in low-texture regions. Fix needed here.
- **Stage 10 (`roi_p2.py`):** ✅ Code verified correct — faithfully reflects input data, no changes needed.
- **Stage 11 (`roi_fusion.py`):** Blocked — will re-run once clean fine flow data is available.
- **No workarounds applied:** We are not papering over this in Stage 10. The fix belongs in Stage 9.
