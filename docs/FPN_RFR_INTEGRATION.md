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

## Open item: separate context-encoder path (unresolved)

`BasicUpdateBlock.forward(self, net, inp, corr, flow, ...)` takes a `net`/`inp` pair
that — in typical RAFT-derived architectures — comes from a **second, separate**
encoder pass run on `I0` alone (context network), split via `torch.split` into a
hidden-state init (`net`) and context features (`inp`). This is architecturally
distinct from the `fmap0`/`fmap1` pair that feeds `CorrBlock`.

**Unresolved question:** does the FPN replace *only* the correlation-feature encoder
(leaving this context network as untouched `BasicEncoder`), or does it replace *both*
uses of `extractor.py`?

- If context-path stays as baseline `BasicEncoder`: no further changes needed anywhere.
- If FPN also replaces the context path: `inp`'s expected channel width needs updating
  to match whatever FPN-derived context tensor is used instead.

**Next step:** inspect `rfr_model/rfr_new.py` to find where the context-encoder call
and `net`/`inp` split actually happens, and confirm whether a second encoder pass
exists in the reference implementation at all.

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

## Summary checklist for implementation

- [x] Bypass `extractor.py` entirely (`BasicEncoder`, `BasicEncoder1`, `SmallEncoder`,
      `ResidualBlock`, `BottleneckBlock` — none imported/used)
- [x] Feed FPN's `p4` output (per frame) into `CorrBlock` in place of `BasicEncoder`'s
      output — no shape or scale adjustment needed
- [x] `update.py` (`SepConvGRU`, `BasicMotionEncoder`, `FlowHead`, `BasicUpdateBlock`)
      requires no modification for the correlation-feature path
- [ ] Confirm in `rfr_new.py` whether a separate context-encoder path exists and
      whether FPN needs to replace it too
- [x] ROI texture map concatenation point — implemented at coarse-flow-derived
      initialization as specified, **plus** a second, thesis-unspecified
      per-iteration gate added on top. See "ROI texture map: two injection
      points" below.
