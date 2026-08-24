# ROID-AI Training Pipeline Spec (Claude Code Input)

Implementation reference for a 3-part training pipeline. Architecture: AnimeInterp-based, with
FPN (VGG-19 backbone) replacing raw-RGB input to RFR, plus a Gabor-derived ROI map as additional
RFR guidance. This doc specifies WHAT to implement; rationale is intentionally omitted for
brevity -- see `training_pipeline_summary_researcher.md` if justification is needed.

Status tags: `[LOCKED]` = final, implement as specified. `[PENDING]` = unresolved, do not
hardcode assumptions; surface to user if implementation requires a decision here.

---

## Model structure (target, matches reference AnimeInterp.py pattern)

```
AnimeInterp(nn.Module)
├── flownet: RFR(args)              # contains RFR's own submodules
│   ├── fpn: FPN(out_channels=256)   # nested submodule -- NOT loaded/saved separately
│   ├── extractor / corr / update    # RFR internals (BasicEncoder replaced by fpn output,
│                                     #   CorrBlock, SepConvGRU)
│   └── roi_map input path           # Gabor ROI map used at two points: concatenated
│                                     #   into ErrorAttention's coarse-flow init gate
│                                     #   (once, pre-loop), and a separate per-iteration
│                                     #   sigmoid gate scaling every ConvGRU flow delta
│                                     #   (all T refinement steps) -- see FPN_RFR_INTEGRATION.md
├── feat_ext: FPN(out_channels=256)   # SEPARATE FPN head for warping -- own weights,
│                                     #   NOT shared with flownet.fpn. Random init;
│                                     #   TRAINED in Part 2 while flownet is frozen.
│                                     #   Just an FPN instance -- no wrapper class.
│                                     #   Emits p1-p4 for Stage 13 splatting.
│                                     #   Shares only the FROZEN VGG-19 backbone:
│                                     #     v = flownet.vgg_features(frame)   # 1 pass
│                                     #     flownet.fpn(v) -> p4    (flow)
│                                     #     feat_ext(v)    -> p1-p4 (synthesis)
│                                     #   SharedVgg19 is frozen in every phase, so
│                                     #   sharing it costs no gradient independence
│                                     #   and avoids a second 20M-param VGG pass.
│                                     #   Pass flownet.fpn's output into
│                                     #   flownet.forward via pyramid1/pyramid2 so the
│                                     #   flow head is not recomputed either.
├── fwarp: ForwardWarp('summation')  # softsplat-based forward warping
└── synnet: GridNet(6, 512, 512, 512, 3)  # synthesis -- 512 = concat(warp_0to1,
                                      #   warp_1to0) at 256ch each, per p2/p3/p4 level
```

SGM: no learnable parameters at any stage. Not a persistent trained module. Only produces
precomputed flow files consumed in Part 3.

Checkpointing rule: `model.state_dict()` always saves ALL submodules reachable from `model`
(standard PyTorch behavior via submodule registration) -- do not implement manual/separate
save paths for `fpn` vs `flownet` vs `feat_ext` vs `synnet`. One file per checkpoint, always.

---

## PART 1 -- RFR pretraining (Chairs -> Things3D -> Sintel-mixed) `[LOCKED: 120k schedule]`

Standalone `RFR` object training (no `AnimeInterp` wrapper exists yet at this stage -- do not
instantiate `feat_ext`/`synnet` until Part 2).

Dataloader order (all 3 stages): raw image pair -> RAFT spatial augmentation (scale/crop/flip)
-> THEN compute FPN features + Gabor ROI map from the augmented images. Do not compute FPN/ROI
before augmentation. Raw pre-augmentation image is discarded after augmentation -- do not feed
both raw and augmented versions through the model.

Trainable this phase `[CORRECTED -- see fpn_levels.md]`: RFR's ConvGRU/refinement stack, and
**only `lateral4`, `lateral5`, `out4`** of the FPN -- not all of lateral1-5/out1-5, as this doc
previously claimed.

`models/fpn_rfr/` has landed and consumes `p4` alone. The FPN's top-down pathway runs downward
(`p4 = out4(lateral4(c4) + upsample(lateral5(c5)))`), so a p4-only consumer touches exactly
three of the ten convolutions. The other seven -- `lateral1-3`, `out1-3`, `out5` -- receive
exactly zero gradient for the whole of Part 1 and stay at their random initialization. That is
~2.3M of the FPN's 3.33M parameters. Measured two ways (direct backprop through `FPN`, and
`report_dead_parameters()` on step 1 of a real run); see `fpn_levels.md` §2.

Two consequences worth stating rather than discovering later:

- **Those random weights are saved into every Part 1 checkpoint**, indistinguishable from
  trained ones. Anything that later reads `p1`/`p2`/`p3`/`p5` off `rfr_stage_c.pth` gets noise,
  silently.
- **They are also computed and discarded every forward.** `FPN.forward` always builds all five
  levels, so Part 1 pays full pyramid cost to use one level.

Both are fixable by giving `FPN` a `levels=` argument and constructing the nested instance with
`levels=(4,)`. **Do not do this yet** -- it is entangled with the unresolved Stage 13 feature-source
question (`PIPELINE.md` §5 item 7). If the synthesis path ends up sharing this FPN, `p1`-`p4` are
needed and pruning would have to be undone.

Frozen this phase: VGG-19 backbone (already ImageNet-pretrained; set `requires_grad=False` on
all its parameters and exclude from optimizer).

Shared mechanics all 3 stages: AdamW, gradient clip [-1, 1], 12 GRU refinement iters during
training, sequence loss across all refinement iters, exponential weighting.

| Stage | restore_ckpt | steps | batch | lr | image_size | wdecay | min_scale | max_scale | do_flip | gamma | extra |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A: Chairs | none (random init) | 120000 | 8 | 0.00025 | 368x496 | 0.0001 | -0.1 | 1.0 | True | 0.8 | -- |
| B: Things3D | Stage A ckpt | 120000 | 5 | 0.0001 | 400x720 | 0.0001 | -0.4 | 0.8 | True | 0.8 | train on cleanpass+finalpass concatenated |
| C: Sintel-mixed | Stage B ckpt | 120000 | 5 | 0.0001 | 368x768 | 0.00001 | see below | see below | see below | 0.85 | mixed dataset, see below |

Stage C dataset composition: `100*sintel_clean + 100*sintel_final + 200*kitti + 5*hd1k + things`
(weighted concatenation). Per-source augmentation params differ within Stage C:
- sintel/things portion: `min_scale=-0.2, max_scale=0.6, do_flip=True`
- kitti portion: `min_scale=-0.3, max_scale=0.5, do_flip=True`
- hd1k portion: `min_scale=-0.5, max_scale=0.2, do_flip=True`

Output: standalone `rfr_stage_c.pth` (RFR + nested FPN weights only, no other submodules exist
yet).

Batch sizes above assume 80GB-class GPU headroom -- verify against actual VRAM via
`torch.cuda.max_memory_allocated()` before committing; fall back to gradient accumulation if
needed to preserve effective batch size. `[PENDING: final GPU not yet confirmed]`.

---

## PART 2 -- QVI-960 training `[LOCKED]`

At start of this phase: instantiate full `AnimeInterp` object. Load Part 1's `rfr_stage_c.pth`
into `model.flownet.load_state_dict(..., strict=False)` (strict=False because feat_ext/synnet
keys don't exist in that checkpoint). Then freeze: `for p in model.flownet.parameters():
p.requires_grad = False` (recursively covers nested fpn). Exclude `flownet` params from
optimizer entirely -- do not rely on `requires_grad=False` alone for correctness (it's
sufficient, but explicit optimizer param-group exclusion avoids wasted gradient computation on
`flownet`; see known bug pattern in reference scripts: setting `model.flownet.requires_grad =
False` directly on the module object does nothing -- must iterate `.parameters()`).

SGM: NOT used this phase. Forward call passes `F12i=None, F21i=None` (no flow_init).

Loop type: epoch-based (not iteration/step-count like Part 1).

```
for epoch in range(200):
    for (I0, I_t, I1, t, roi) in dataloader:  # t is VARIABLE this phase
        optimizer.zero_grad()
        output = model(I0, I1, None, None, t, roi_texture_map=roi)
        loss = F.l1_loss(output[0], I_t)      # single L1, no sequence loss
        loss.backward()
        optimizer.step()
    scheduler.step()          # MultiStepLR, per-epoch
    save_checkpoint(epoch)    # full model+optimizer+scheduler state
```

| Param | Value |
|---|---|
| Epochs | 200 |
| LR | 1e-4, MultiStepLR decay x0.1 at epochs 100, 150 |
| Batch size | 4 (reference script value; adjust to actual GPU capacity) |
| Resize | 360x640 |
| Crop | 352x352 |
| Augmentation | flip + triplet(sequence) reversal |
| Normalization | mean=[0.429, 0.431, 0.397], std=[1, 1, 1] |
| Optimizer | Adam, no weight decay |

Dataset extraction: standard `(I0, I_t, I1, t)` triplets with variable `t`. Do NOT implement
QVI's original 4-input/7-target quadratic scheme -- this architecture is 2-frame-in/1-frame-out.

Source data: QVI-960, 173 clips / 36926 frames, 960fps randomly downsampled to 240fps/480fps for
augmentation, prior to triplet extraction.

FPN + Gabor ROI map: still computed every iteration (forward pass runs through frozen
`flownet`), just produce no gradient.

ROI map source `[RESOLVED]`: computed in the **dataloader**, from the post-augmentation images,
and passed into `forward` as `roi_texture_map` -- not derived inside the model from `I0`/`I1`.
This matches the inference path, where `PIPELINE.md` makes the Gabor map Stage 8, a pipeline
stage feeding Stage 9 as an input; training and inference must agree on where it comes from.
Two secondary reasons: the Gabor bank is CPU-only `cv2`, so in the loader it overlaps with GPU
compute across workers instead of forcing a GPU->CPU->GPU round trip per batch; and the images
reaching `forward` are already normalized, so an in-model Gabor would have to un-normalize them
first to recover the raw texture energy it is defined over.

Output: full `AnimeInterp` checkpoint (all 4 submodules) -> input to Part 3, load with
`strict=True`.

---

## PART 3 -- ATD-12K fine-tuning `[LOCKED]`

All modules unfrozen: `params = model.parameters()`, no freeze logic.

SGM: precomputed flow files (`sgm_flow13.npy`, `sgm_flow31.npy`, shape `(2, 540, 960)`, float64)
now used. Passed as `flow_init` into RFR's forward call -- this changes RFR's refinement starting
point (was zero/None in Parts 1-2). Forward signature:
`model(I0, I1, F12i, F21i, t=0.5, roi_texture_map=roi)` -- ROI map from the dataloader, as
in Parts 1-2 (see Part 2's `[RESOLVED]` note).

`t` is FIXED at 0.5 this phase (not variable -- ATD-12K triplets have a fixed true-middle frame).

Augmentation on precomputed SGM flow: crop region must match image crop exactly. On horizontal
flip: negate the horizontal flow component AND spatially mirror the flow field (vector
transform, not just repositioning of pixels).

| Param | Value | Note |
|---|---|---|
| Epochs | 50 | the paper's value ("another 50 epochs"); a reference script used 100 |
| Batch size | 16 | the paper's value ("batch size 16"); a reference script used 3 |
| LR | constant 1e-6 | no scheduler |
| Rescale | 960x540 | |
| Crop | 384x384 | **the one real deviation**: paper says 380x380, raised to 384 for divisibility by 8 |
| Normalization | mean=[0.429, 0.431, 0.397], std=[1,1,1] | carried from Part 2, NOT reset to identity |
| Optimizer | Adam, no weight decay | |
| Loss | single L1 on final output | `F.l1_loss(output[0], IT)` |
| Augmentation | flip + triplet order reversal | applied to images AND sgm flow consistently |

Loop: epoch-based, same shape as Part 2 but with `flow_init` populated and `t` fixed.

Model load: `model.load_state_dict(torch.load(part2_ckpt)['state_dict'], strict=True)`.

Output: final trained model for evaluation/inference.

---

## Open items -- do not resolve unilaterally in implementation

- `[PENDING]` GPU/hardware target not finalized -- batch sizes in this doc assume 80GB-class GPU
  headroom (Part 1) and stronger-than-original-authors GPU (Part 3's batch=16 decision). If
  implementing before this is confirmed, keep batch size as a config parameter, not hardcoded.
- `[PENDING]` No compute-per-stage benchmarking done yet. Do not assume iteration counts are
  final/sufficient -- implement with checkpoint-resume support and validation-metric logging
  (EPE for Part 1, L1/PSNR for Parts 2-3) so training can be extended if convergence isn't
  reached at the stated step/epoch counts.
