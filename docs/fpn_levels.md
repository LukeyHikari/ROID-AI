# FPN level coverage — which FPN weights actually train

**Status:** confirmed, documented, code fix deliberately deferred.
`models/fpn_rfr/` has since landed and **does** consume `p4` alone, so the
worst case below is the actual case. The false claim in `training_pipeline.md`
Part 1 has been corrected. The `levels=` pruning in §5 is NOT done, because it
is entangled with the unresolved Stage 13 feature-source question
(`PIPELINE.md` §5 item 7) — see §4 below, which that question directly reopens.

`training_pipeline.md` Part 1 says:

> Trainable this phase: FPN (lateral1-5, out1-5), RFR's ConvGRU/refinement stack.

That is only true if the RFR consumes more than one FPN pyramid level. If it consumes the
stride-8 level alone — which is what AnimeInterp's RFR does, and what the existing
`models/fpn_rfr/` work on `feat/fpn-rfr-training` passes in — then **7 of the 10 convolution
pairs receive exactly zero gradient and never move from their random initialization**, for the
whole of Part 1.

---

## 1. Why

`FPN.forward` (`models/sw_sgm/fpn_connector.py`) builds a top-down pathway:

```
p5 = l5
p4 = out4(l4 + upsample(p5))
p3 = out3(l3 + upsample(p4_pre))
p2 = out2(l2 + upsample(p3_pre))
p1 = out1(l1 + upsample(p2_pre))
```

The pathway runs *downward*, so a consumer of `p4` depends on `lateral4`, `lateral5` and `out4`
and on nothing else. `lateral1`, `lateral2`, `lateral3` sit below it in the pyramid;
`out1`, `out2`, `out3` are the output convolutions of levels the consumer never reads; and
`out5` is skipped entirely on this path because `p4` is built from `l5`, not from `out5(l5)`.

## 2. Measured, not inferred

Backpropagating `p[level].sum()` through a freshly-built `FPN(out_channels=256)`, and listing
which parameters end up with a non-zero gradient:

```
consuming p1 -> lateral1, lateral2, lateral3, lateral4, lateral5, out1
consuming p4 -> lateral4, lateral5, out4
```

The same thing shows up from the other end, in `train/raft.py`'s first-step diagnostic
(`report_dead_parameters`), run against a stub RFR that consumes `p4`:

```
NOTE: 15 trainable tensors received no gradient on step 1:
  fpn.lateral1.weight   fpn.lateral1.bias
  fpn.lateral2.weight   fpn.lateral2.bias
  fpn.lateral3.weight   fpn.lateral3.bias
  fpn.out1.weight       fpn.out1.bias
  fpn.out2.weight       fpn.out2.bias
  fpn.out3.weight       fpn.out3.bias
  ... and 3 more            (out5.weight, out5.bias, and the RFR's own unused tensor)
```

Confirmed by weight comparison across a real 6-step run: `lateral4`, `lateral5` and `out4`
changed; `lateral1` and `out1` were bit-identical to their initialization.

Roughly **2.3M of the FPN's 3.33M parameters** are affected.

## 3. Why it is worth fixing rather than ignoring

Wasted parameters are the least of it.

1. **The write-up would claim something untrue.** "Trains lateral1-5, out1-5" is a statement
   about the method. It should say what happens.
2. **Random weights that look like trained ones.** The unused levels are saved into every
   checkpoint alongside the trained ones, indistinguishable from the outside. Anything that
   later reads `p1`/`p2`/`p3`/`p5` off a *nested* FPN loaded from `rfr_stage_c.pth` gets noise,
   and gets it silently.
3. **Checkpoint size**, for as long as they ride along.

## 4. What NOT to do

**Do not merge `fpn` into `feat_ext` to make the original claim true.** It is the tempting fix,
because the two docs already disagree about this:

| | says |
|---|---|
| `PIPELINE.md` §Stage 4 | the FPN output is reused by Stage 9 **and Stage 13** (the splatted features) |
| `training_pipeline.md` | `feat_ext: FeatureExtractor()  # for warping (separate from fpn -- not shared)` |

Sharing them would put `p1..p5` back on the gradient path — but it breaks Part 2. The flownet
is frozen there, so a shared FPN means the splatted features are frozen too, and Part 2 reduces
to training `synnet` alone with no learnable feature extractor anywhere in the synthesis path.
AnimeInterp's separate `feat_ext` exists precisely so the synthesis path can learn its own
features while the flow path is held fixed.

**Resolve the doc conflict in favour of `training_pipeline.md`:** `feat_ext` stays separate.

> [!NOTE]
> **RESOLVED in favour of this section.** `feat_ext` stays separate: its own
> `FPN(out_channels=256)` head with its own weights, random-init and trained in
> Part 2 while `flownet` is frozen. The Part 2 objection above is the deciding
> argument, and the paper's own §4.4 agrees — it fixes RFR's weights and trains
> "the rest parts of proposed network" for 200 epochs, which requires the synthesis
> extractor to be trainable.
>
> One refinement: `feat_ext` shares the **frozen** `SharedVgg19` backbone with
> `flownet` (via `FPNRFR.vgg_features()`), since VGG-19 never trains in any phase
> and is a pure feature provider. One VGG pass per frame, two independent FPN
> heads. This keeps gradient independence exactly as this section requires while
> avoiding a duplicated 20M-parameter backbone pass.

## 5. Recommended action

**Now — documentation only.** Correct the Part 1 line in `training_pipeline.md` to name what
actually trains (`lateral4`, `lateral5`, `out4`) and why: Part 1 has no synthesis path, so the
RFR is the FPN's only consumer, and it reads one level. No code change.

**`models/fpn_rfr/` has landed, and it reads `p4` alone** (`fpn_rfr.py`'s `forward` takes
index 3 of `compute_pyramid`). So the condition below is met — but hold until Stage 13's
feature source is settled, since sharing would put `p1`-`p4` back in use. When cleared, add a
`levels=` argument to `FPN`:

```python
FPN(out_channels=256, levels=(4,))    # builds lateral4, lateral5, out4
FPN(out_channels=256)                 # default: all five, unchanged
```

and construct the nested instance with `levels=(4,)`. The default must stay all-five —
`models/sw_sgm/sgm.py` builds an `FPN` for the inference path and needs the full pyramid.

**Do not prune before then.** If whoever writes the RFR builds a multi-level correlation
pyramid — reading `p3`/`p4`/`p5` rather than `p4` alone — the levels come straight back, and
pruning first would have to be undone. `report_dead_parameters()` in `train/raft.py` reports
the situation on the first step of every run, so this cannot go unnoticed either way.

## 6. Related

- `train/raft.py` — `report_dead_parameters()`, and `build_model()`'s nested-FPN check
- `models/sw_sgm/fpn_connector.py` — the top-down pathway above
- `PIPELINE.md` §Stage 4, §Stage 9, §Stage 13
- `training_pipeline.md` Part 1 (module tree, "Trainable this phase")
