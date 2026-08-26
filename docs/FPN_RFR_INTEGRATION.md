# FPN → RFR Integration Notes

Reference doc consolidating the architectural decisions for replacing AnimeInterp's
RFR feature extraction step with the FPN connector. Use this as ground truth when
implementing `models/fpn_rfr/`.

## Paper claim being implemented

> "The proposed FPN RFR module builds upon AnimeInterp's RFR with key modifications.
> Notably, it integrates the upstream FPN and ROI texture map. The FPN replaces the
> feature extraction step of AnimeInterp's RFR, providing semantically richer feature
> maps, while the ROI texture map is concatenated with the initialization derived from
> the coarse flow."

## What "replaces the feature extraction step" concretely means

AnimeInterp's reference RFR (`models/rfr_model`) is composed of four named parts:

- **Feature Net** — `extractor.py` / `BasicEncoder` ← **this is what gets replaced**
- **Correlation** — `corr.py` / `CorrBlock` ← untouched
- **ConvGRU** — `update.py` / `SepConvGRU` ← untouched
- **3-layer conv** — `rfr_new.py` / `ErrorAttention` ← untouched, not yet traced for
  exact wiring position (open item)

### Structural swap

```
BEFORE (baseline AnimeInterp RFR):
I0, I1 → BasicEncoder → feat0, feat1 (stride-8, 128ch each) → CorrBlock → SepConvGRU

AFTER (FPN RFR):
I0, I1 → shared VGG-19 → FPN → p4_0, p4_1 (stride-8, 256ch each) → CorrBlock → SepConvGRU
```

`extractor.py` is bypassed **in its entirety** — `BasicEncoder`, `BasicEncoder1`,
`SmallEncoder`, and the `ResidualBlock`/`BottleneckBlock` building blocks. None of that
file is imported or run in the FPN RFR pipeline.

## Why single-level FPN output (not multi-scale fusion into RFR)

`BasicEncoder.forward()` traced layer-by-layer:

```
conv1:  stride=2  → H/2
layer1: stride=1  → H/2
layer2: stride=2  → H/4
layer3: stride=2  → H/8
conv2:  stride=1  → H/8   (1x1 channel projection only)
```

Output: a single tensor at **1/8 input resolution**, `output_dim` channels (default 128,
configurable — not architecturally fixed).

This is a single-tensor-in/single-tensor-out module. "Replaces" therefore means one
FPN level slots into the exact position `BasicEncoder`'s output used to occupy —
not that RFR consumes the full `p1`–`p5` pyramid.

### Confirmed level: p4

Verified against real printed shapes (720×1280 input):

| Level | Shape (H×W) | Stride |
|---|---|---|
| p1 | 720×1280 | 1 |
| p2 | 360×640  | 2 |
| p3 | 180×320  | 4 |
| **p4** | **90×160** | **8** ← matches `BasicEncoder` exactly |
| p5 | 45×80   | 16 |

`720/8 = 90`, `1280/8 = 160` — exact match. **p4 is the structurally correct
replacement level**, not a stylistic choice between coarse/fine.

## Why the lateral connections still matter even though only p4 is passed downstream

`p4` is not a plain stride-8 feature map. It's built as:

```
p4 = lateral4(c4) + upsample(p5)
```

`p5 = lateral5(c5)` is the deepest, most semantically compressed VGG stage. So `p4`
carries **top-down context from p5 fused in** before reaching RFR — something a
plain single-scale encoder (`BasicEncoder`) never gets, since its stride-8 output only
reflects local receptive-field growth through sequential convs, with no explicit
cross-scale mixing.

**Practical payoff:** helps with AnimeInterp's "non-linear and extremely large motion"
challenge — coarse semantic context blended into the feature map helps the model
associate spatially distant regions belonging to the same object/color-piece, which a
plain encoder has to approximate implicitly through depth alone.

**Caveat to state explicitly in the paper:** this gives multi-scale *context*, not
multi-scale *input* — RFR still only ever sees one tensor (`p4`), not the full
pyramid. The multi-scale benefit is pre-fused before RFR, not exposed to RFR directly.
Say this precisely rather than claiming "FPN provides multi-scale features" vaguely.

## Channel width: 128 (baseline) vs 256 (FPN) — resolved, no changes needed

Traced through both `corr.py` and `update.py`.

### `corr.py` / `CorrBlock` — no modification needed

```python
corr = torch.matmul(fmap1.transpose(1,2), fmap2)
corr = corr.view(batch, ht, wd, 1, ht, wd)
return corr / torch.sqrt(torch.tensor(dim).float())
```

- `dim` (channel count) is read dynamically from the input tensors — never hard-coded.
- `CorrBlock` has **no learned weights** (no `nn.Module`, no conv layers) — pure tensor
  math (`matmul`, `.view()`, `avg_pool2d`).
- The `/ sqrt(dim)` normalization is the standard scaled-dot-product trick — it
  self-corrects for the larger channel count, so there's no meaningful value-scale
  shift going from 128→256 channels.
- **Feed p4 (256ch) directly into `CorrBlock`, unmodified.**

### `update.py` — no modification needed for the correlation path

```python
cor_planes = args.corr_levels * (2*args.corr_radius + 1)**2
self.convc1 = nn.Conv2d(cor_planes, 256, 1, padding=0)  # BasicMotionEncoder
```

- `cor_planes` (the input width for the first conv touching the correlation volume)
  is derived entirely from `corr_levels` and `corr_radius` hyperparameters — **not**
  from `fmap1`/`fmap2`'s channel count. The original feature width is fully consumed
  inside `CorrBlock.corr()`'s matmul and never resurfaces downstream.
- `BasicMotionEncoder`, `SepConvGRU`, `FlowHead`, `BasicUpdateBlock` — none of their
  `Conv2d` input dims trace back to the feature extractor's channel width.
- **No projection layer, no channel-bridging fix required anywhere in this file.**

## Separate context-encoder path (RESOLVED)

`BasicUpdateBlock.forward(self, net, inp, corr, flow, ...)` takes a `net`/`inp` pair
that — in typical RAFT-derived architectures — comes from a **second, separate**
encoder pass run on `I0` alone (context network), split via `torch.split` into a
hidden-state init (`net`) and context features (`inp`). This is architecturally
distinct from the `fmap0`/`fmap1` pair that feeds `CorrBlock`.

**Resolution: there is no second encoder pass.** AnimeInterp's dedicated
`self.cnet` is commented out in `rfr_new.py`; it reuses `fnet`'s output on `image1`
for the context split (`rfr_new.py:186`). So baseline itself has only one encoder
pass, and the question of "does FPN replace one or both" does not arise — there is
only one to replace.

`models/fpn_rfr/fpn_rfr.py` follows that exactly: `forward_pred` splits `fmap1`
(FPN p4 of frame 0) into `net`/`inp` via `torch.split(fmap1, [hdim, cdim], dim=1)`.
No channel-width change is needed — p4 is 256ch and the split is
`[hidden_dim=128, context_dim=128]` = 256, which is also what AnimeInterp's `fnet`
emitted (`output_dim=256`). Both the correlation path and the context path take p4
with no projection layer anywhere.

## ROI texture map: two injection points, not one

The paper claim at the top of this doc says the ROI map "is concatenated with
the initialization derived from the coarse flow" — one injection point.
`models/fpn_rfr/fpn_rfr.py` implements that, plus a second mechanism added on
top of it. Both are real, both are load-bearing; this section is the record
that the second one exists, since neither the paper claim nor
`docs/training_pipeline.md`'s original model-tree comment named it.

**1. Init concat (thesis-specified).** The ROI map is one of four channels
stacked into `ErrorAttention`'s input (`im18` + `error21` + `flow_init_resize`
+ `roi`, 7ch). `ErrorAttention` is a general learned 3-layer conv net; its
output gates `flow_init_resize` **once**, before the refinement loop starts.
ROI's influence here is indirect — mixed in alongside three other signals, a
network free to learn to discount it.

**2. Per-iteration gate (added on top, `roi_gate_fn`).** Separate mechanism:
`delta_flow = delta_flow * roi_gate` inside the loop, applied at **every** one
of the `iters` (T) refinement steps, not just the start. `roi_gate =
sigmoid(a*roi + b + conv(roi))`, with `a`/`b` learnable and the conv
zero-initialised so the gate starts as a plain pointwise sigmoid and the conv
learns spatial corrections on top. The affine `a*roi + b` term makes the gate
monotonic in the ROI map *by construction* — unlike the init concat, this one
structurally cannot be learned away to a no-op.

**Why both exist:** gating the init alone does nothing to bound residual
accumulation *inside* the loop, which is where flow divergence in
low-texture regions actually occurs — after step 0, the ConvGRU has no ROI
awareness of its own and is free to drift arbitrarily far from the gated
starting point over the remaining T-1 iterations. The per-iteration gate
re-applies the signal at every step to prevent that.

**Ablation switches:** `use_roi_init` (toggles #1), `use_roi_gate` (toggles
#2), `use_gated_init` (toggles whether #1's output actually reaches the loop
vs. baseline's behavior of computing it and discarding it). All three default
True (full FPN+ROI config); all three False plus `roi_texture_map=None` is
the closest reproduction of baseline AnimeInterp RFR this module can produce.

**Verification:** `FPNRFR.roi_gate_response()` sweeps uniform ROI levels
through the gate on a trained checkpoint and reports the mean response — a
flat response means the ROI signal was ignored in practice; a rising one
means it's doing what it's supposed to. Cheap enough to log every epoch.

### Why the per-iteration gate exists: `docs/upstream_flow_issue_report.md`

The gate is not a speculative improvement. It is the response to a filed
downstream issue, and that report is its empirical justification.

**The reported failure.** The Stage 10 (ROI motion map) team observed a
dominant false hotspot over a dark-mane-on-black-background region — no
visible motion, no texture. Stage 7's coarse flow was clean there (mean
0.98px, median 0.00px). The fine flow out of the RFR read **149.45px mean,
433.96px max** — a ~152x amplification of a near-zero initialization. In a
textured region of the same frames, refinement was a sane 9.24 -> 21.58px.
The RFR was working in textured regions and diverging catastrophically in
textureless ones.

**Provenance:** that fine flow came from baseline AnimeInterp's RFR, not from
this module — at the time of filing, Stage 9 was still unimplemented. Baseline
has no ROI signal at any point: its `ErrorAttention` takes 6 channels (im18 +
photometric error + coarse flow, no texture channel), and nothing gates the
residual inside the refinement loop. With `FlowHead` emitting raw unbounded
conv output (`conv2(relu(conv1(x)))` — no tanh, no clamp; confirmed in
`update.py`), residuals in an unconstrained region compound freely across all
T iterations. The divergence is what that architecture predicts.

**Why the init concat alone cannot fix it.** The reported failure is
accumulation *across iterations*. `ErrorAttention` gates the coarse-flow
initialization once, before the loop; iterations 1..T are left ungoverned. The
concat is the thesis-specified injection point, but it is structurally the
wrong instrument for this particular symptom. The per-iteration gate is the
only one of the two mechanisms that can address it — which is also what the
report independently recommends (its "Recommended Fix: Use the ROI Texture
Map", plus complementary defense #1, per-iteration residual clamping).

**Status: addressed by design, NOT yet verified.** No run in this repo
demonstrates the hotspot is gone. The mechanism exists; the evidence does not.

**Open concern — default gate strength may be insufficient.** At the
shipped init (`roi_scale=4.0`, `roi_bias=-1.0`), `roi_gate_response()` gives:

| ROI level | gate | reported 149.45px becomes |
|---|---|---|
| 0.05 (hotspot-like) | 0.310 | ~46.3px |
| 0.50 | 0.731 | ~109.3px |
| 0.95 | 0.943 | ~140.9px |

A 3.2x suppression at the hotspot's texture level still leaves a dominant
false hotspot in the motion map. What the affine term guarantees by
construction is *monotonicity* — the gate tracks the ROI signal and cannot be
learned away to a no-op. The *magnitude* of suppression is an empirical
outcome: `roi_scale`/`roi_bias` are learnable, and a substantially more
negative `roi_bias` would drive the gate toward 0 in low-texture regions, but
nothing forces that.

**Therefore:** log `roi_gate_response()` through Part 1 training and watch the
low-ROI end. If it converges well below 0.31, the gate is doing the job. If it
stays near init or flattens, this module has no fallback — the report's
defense #1, a hard per-iteration clamp on `delta_flow`, is not implemented
here and would need adding.

## Image scale at the ErrorAttention boundary

`FPNRFR.forward` takes images in `[0, 255]`, because VGG-19 and the correlation
path both need that range. **`ErrorAttention` does not** -- baseline fed the
whole RFR `(I - 0.5) / 0.5`, so its convolutions were trained on `[-1, 1]`.
`forward` therefore converts at that one boundary (`im18 = im18 / 127.5 - 1.0`).

Not cosmetic. Measured with `[0, 255]` reaching it:

| | `[0, 255]` in | `[-1, 1]` in (fixed) |
|---|---|---|
| ErrorAttention input abs-max | 346.5 | 2.38 |
| ErrorAttention output abs-max | 35.6 | 0.22 |
| `gate = exp(-a^2)` mean | **0.082** | **0.996** |
| fraction of pixels with gate > 1e-6 | **32%** | **100%** |

`gate` multiplies the coarse-flow initialization, so a saturated gate nullifies
most of the SGM flow that Part 3 exists to exploit, and it zeroes the gradient
back into `attention2` -- which then cannot train its way out. It also
mismatches the warm-started `attention2` weights, which AnimeInterp trained on
`[-1, 1]`. Symptom in the dead-parameter audit: all 8 `attention2` tensors
reporting no gradient even with `flow_init` supplied.

## Summary checklist for implementation

- [x] Bypass `extractor.py` entirely (`BasicEncoder`, `BasicEncoder1`, `SmallEncoder`,
      `ResidualBlock`, `BottleneckBlock` — none imported/used)
- [x] Feed FPN's `p4` output (per frame) into `CorrBlock` in place of `BasicEncoder`'s
      output — no shape or scale adjustment needed
- [x] `update.py` (`SepConvGRU`, `BasicMotionEncoder`, `FlowHead`, `BasicUpdateBlock`)
      requires no modification for the correlation-feature path
- [x] Confirm in `rfr_new.py` whether a separate context-encoder path exists and
      whether FPN needs to replace it too — RESOLVED: no second encoder pass exists
      in baseline (`cnet` commented out, reuses `fnet` on `image1`); this module
      splits FPN p4 of frame 0 into `net`/`inp`, no projection needed
- [x] ROI texture map concatenation point — implemented at coarse-flow-derived
      initialization as specified, **plus** a second, thesis-unspecified
      per-iteration gate added on top. See "ROI texture map: two injection
      points" below.
