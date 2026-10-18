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
│   ├── fpn: FPN(256, levels=(4,))   # nested submodule -- NOT loaded/saved separately.
│                                     #   levels=(4,): this path reads p4 only, so only
│                                     #   lateral4/lateral5/out4 are built (see Part 1)
│   ├── extractor / corr / update    # RFR internals (BasicEncoder replaced by fpn output,
│                                     #   CorrBlock, SepConvGRU)
│   └── roi_map input path           # Gabor ROI map used at two points: concatenated
│                                     #   into ErrorAttention's coarse-flow init gate
│                                     #   (once, pre-loop), and a separate per-iteration
│                                     #   sigmoid gate scaling every ConvGRU flow delta
│                                     #   (all T refinement steps) -- see FPN_RFR_INTEGRATION.md
├── feat_ext: FPN(256, levels=(1,2,3))  # SEPARATE FPN head for warping -- own weights,
│                                     #   NOT shared with flownet.fpn. Random init;
│                                     #   TRAINED in Part 2 while flownet is frozen.
│                                     #   Just an FPN instance -- no wrapper class.
│                                     #   Emits p1-p3 for Stage 13 splatting.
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
├── ai_feat: AnimeInterp FeatureExtractor  # `[REFINED]` option 3: 32/64/96ch at full,
│                                     #   1/2, 1/4 res; warm-started from AnimeInterp
├── fpn_proj: 3 x Conv2d(256, 32/64/96, 1)  # zero-init; warped FPN p1-p3 added to the
│                                     #   warped ai_feat levels, per direction
├── fwarp: ForwardWarp('summation')  # softsplat-based forward warping
├── synnet: GridNet(8, 64, 128, 192, 3)  # AnimeInterp's full/half/quarter grid, DCNv2;
│                                     #   8 = warped RGB pair + 2 hole masks;
│                                     #   warm-started from AnimeInterp
├── fpn_to_rgb, blend, blend_gate    # Stage 15 Laplacian blend, starts ~all GridNet
```

`[REFINED]` Synthesis rewrite (option 3). Measured before the change: the old synthesis
(FPN p2-p4 into a half-resolution GridNet with an upsample tail) scored 28.68 dB / LPIPS 12.61
on 40 validation clips, while AnimeInterp's synthesis on our flow scored 29.67 / 8.26 with no
training. The model now starts from exactly that, and the FPN features enter through
zero-initialised projections so training decides what they add. Everything new starts
neutral: GridNet's ROI mask scaling (gated off, floor 0.2, never on the output block), hole-mask
channels (zero weight), blend weight (~0.998 GridNet). The ROI map is moved to time `t` before
GridNet and the blend use it, and the motion map uses a fixed pixel scale (`roi_p2.py`) rather
than per-crop z-scoring. The synthesis path works in [0, 1] RGB (ai_feat in [-1, 1]),
AnimeInterp's convention; the model's input and output stay in the normalized space below.
Checkpoints from before this change do not load into the new model.

SGM: no learnable parameters at any stage. Not a persistent trained module. Only produces
precomputed flow files consumed in Part 3.

Checkpointing rule: `model.state_dict()` always saves ALL submodules reachable from `model`
(standard PyTorch behavior via submodule registration) -- do not implement manual/separate
save paths for `fpn` vs `flownet` vs `feat_ext` vs `synnet`. One file per checkpoint, always.

---

## PART 1 -- RFR pretraining (Chairs -> Things3D -> Sintel-mixed) `[LOCKED: 120k schedule]`

Standalone `RFR` object training (no `AnimeInterp` wrapper exists yet at this stage -- do not
instantiate `feat_ext`/`synnet` until Part 2).

Dataloader order (all 3 stages): raw image pair -> RAFT spatial augmentation (scale/flip)
-> Gabor ROI map -> THEN crop. FPN features are computed inside the model, downstream of the
same augmented crop. Raw pre-augmentation image is discarded -- do not feed both raw and
augmented versions through the model.

`[REFINED]` The ROI map is built after the scale/flip but **before the crop**, and is then
cropped with the images (`FlowAugmentor.spatial_transform`). It is still computed from the
augmented images, as this doc requires -- the crop is simply applied to it too. The reason is
that `roi_p1.normalize_sigmoid` z-scores per image, so a map built on the crop is normalised
against that crop and carries no absolute texture information. It matters more in Part 1 than
it looks: Stage A scales by up to 2x, leaving the crop as little as 23% of the frame, and
`roi_scale`/`roi_bias` are trained almost exclusively here (Part 2 freezes `flownet`, Part 3
runs at lr 1e-6). Measured per-crop ROI mean spread over 40 augmented crops: **0.026 computing
after the crop, 0.245 computing before it.** The same ordering applies in Parts 2-3 via
`TripletAugmentor` (spread 0.003 -> 0.179), so all three phases and inference now train the
gate on the same statistics.

Trainable this phase `[CORRECTED -- see fpn_levels.md]`: RFR's ConvGRU/refinement stack, and
**only `lateral4`, `lateral5`, `out4`** of the FPN -- not all of lateral1-5/out1-5, as this doc
previously claimed.

`models/fpn_rfr/` consumes `p4` alone. The FPN's top-down pathway runs downward
(`p4 = out4(lateral4(c4) + upsample(lateral5(c5)))`), so a p4-only consumer touches exactly
three of the ten convolution pairs. The other seven -- `lateral1-3`, `out1-3`, `out5` -- could
never receive gradient at all.

**RESOLVED by pruning.** `FPN` now takes a `levels=` argument and builds only what the
requested levels reach: `lateral_j` for every `j >= min(levels)` (the top-down chain passes
through them) and `out_i` only for `i` in `levels`. Instances:

| instance | levels | params | saved |
|---|---|---|---|
| `flownet.fpn` | `(4,)` | 852,736 | 2,475,776 |
| `feat_ext` | `(1,2,3,4)` | 2,738,432 | 590,080 |
| `sgm.py` inference | all 5 (default) | 3,328,512 | -- |

3,065,856 parameters removed; verified `dead_params == 0` in every configuration. Note
`feat_ext` had a dead convolution too -- it reads p1-p4 but never p5, so `out5` was unreachable
there as well. `lateral5` is kept in both because p4 depends on it. `FPN.forward` still returns
a 5-element list, with `None` for levels not built, so existing `[3]` indexing is unchanged.
See `fpn_levels.md`.

Frozen this phase: VGG-19 backbone (already ImageNet-pretrained; set `requires_grad=False` on
all its parameters and exclude from optimizer).

Shared mechanics all 3 stages: AdamW, gradient clip [-1, 1], 12 GRU refinement iters during
training, sequence loss across all refinement iters, exponential weighting.

| Stage | restore_ckpt | steps | batch | lr | image_size | wdecay | min_scale | max_scale | do_flip | gamma | extra |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A: Chairs | warm-start (see below) | 120000 | 8 | 0.00025 | 368x496 | 0.0001 | -0.1 | 1.0 | True | 0.8 | -- |
| B: Things3D | Stage A ckpt | 120000 | 5 | 0.0001 | 400x720 | 0.0001 | -0.4 | 0.8 | True | 0.8 | train on cleanpass+finalpass concatenated |
| C: Sintel-mixed | Stage B ckpt | 120000 | 5 | 0.0001 | 368x768 | 0.00001 | see below | see below | see below | 0.85 | mixed dataset, see below |

Stage C dataset composition: `100*sintel_clean + 100*sintel_final + 200*kitti + 5*hd1k + things`
(weighted concatenation). Per-source augmentation params differ within Stage C:
- sintel/things portion: `min_scale=-0.2, max_scale=0.6, do_flip=True`
- kitti portion: `min_scale=-0.3, max_scale=0.5, do_flip=True`
- hd1k portion: `min_scale=-0.5, max_scale=0.2, do_flip=True`

Output: standalone `rfr_stage_c.pth` (RFR + nested FPN weights only, no other submodules exist
yet).

Stage A warm-start (supersedes "random init"): `train/warmstart.py` builds Stage A's
starting checkpoint from AnimeInterp's released weights. `update.py` is vendored byte-identical
from AnimeInterp, so its trained `update_block` (30 tensors, 3.12M params) loads directly --
the correlation volume's width is `corr_levels * (2*corr_radius+1)^2 = 324` regardless of
feature channels, and the context split is `[128, 128]` in both, so every tensor entering
`update_block` has the shape it had in baseline. `attention2` transfers partially (widened
6 -> 7 channels for ROI, which is appended last, so baseline's channels map onto the front).
After this, only **853,043 parameters are random** -- `fpn` (852,736) plus the ROI gate (307).
Everything else is transferred (3.13M) or ImageNet-pretrained and frozen (`vgg`, 12.94M).

    python train/warmstart.py --animeinterp checkpoints/anime_interp_full.ckpt
    python train/raft.py --stage A --chairs_root <path>         --restore_ckpt checkpoints/RFR/rfr_warmstart.pth

Keep the 120k steps: the FPN still starts random, and `OneCycleLR` is parameterised by the
step count, so shortening it changes the whole LR curve rather than just the duration.
Shape compatibility is not semantic compatibility -- these weights were trained against
correlation volumes built from `BasicEncoder` features, so they are a strong initialization
and Stage A is the adaptation step, not a formality.

Measured throughput (RTX 3050 Ti Laptop, batch 1, all fitting in VRAM so these are compute
and not memory spill): Part 1 `FPNRFR` at 368x496 = 294 ms/sample; Part 2 `ROIDAI` at 352x352
= 730 ms/sample; Part 3 at 384x384 ~ 900 ms/sample. Scaling to an A100 PCIe at 5-8x (bandwidth
192 -> 1555 GB/s, plus TF32) gives rough totals of **~13 h Part 1 Stage A, ~71 h Part 2, ~21 h
Part 3** -- roughly 4.5 days end to end. Treat as +/-40%: the scaling factor is an estimate,
and the Gabor ROI bank is 8 CPU convolutions per sample, so a `--num_workers` shortfall will
idle the GPU. Benchmark one epoch on the real pod before committing.

Batch sizes above assume 80GB-class GPU headroom -- verify against actual VRAM via
`torch.cuda.max_memory_allocated()` before committing; fall back to gradient accumulation if
needed to preserve effective batch size. Measured on the full model at 384x384 with backward:
~5.3 GiB/sample, so batch 16 needs roughly 85 GiB. `--accum_steps` now exists in all three
trainers. `[PENDING: final GPU not yet confirmed]`.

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
| Resize | 360x640, area interpolation (the first run passed 640x400, an 11% vertical stretch) |
| Crop | 352x352 |
| Augmentation | flip + triplet(sequence) reversal |
| Normalization | mean=[0.429, 0.431, 0.397], std=[1, 1, 1] |
| Optimizer | Adam, no weight decay |
| Warm start | `[REFINED]` ai_feat + synnet from `anime_interp_full.ckpt` (`--animeinterp_ckpt`) |
| Loss | `[REFINED]` L1 + 0.1 x LPIPS(vgg) (`--lpips_weight`) |
| Grad clipping | `[REFINED]` total norm 1.0 |
| Best checkpoint | `[REFINED]` `best.pth` by validation PSNR (validation must not come from the test set) |
| Mixed precision | optional `--amp` (bfloat16; softsplat, DCN, blend and loss stay float32) |

Dataset extraction `[CLARIFIED against the actual data]`: standard `(I0, I_t, I1, t)` triplets
with variable `t`. Do NOT implement QVI's original 4-input/7-target quadratic scheme -- this
architecture is 2-frame-in/1-frame-out.

The data on disk *is* in QVI's quadratic layout. Every clip directory holds:

    frame0.jpg  frame1.jpg  frame2.jpg  frame3.jpg     # 4 keyframes
    framet1.jpg ... framet7.jpg                        # 7 intermediates

Verified identical across a strided sample of all 10,518 clip directories (1080x1920 frames).
QVI's convention: `framet1..framet7` lie *between* `frame1` and `frame2`; `frame0`/`frame3` are
the extra context its quadratic model consumes. So a triplet is `(frame1, framet_i, frame2)`
with `t = i/8`, and frame0/frame3 are ignored -- that is what "do not implement the quadratic
scheme" means in practice.

**Epoch semantics `[LOCKED]`: one sample per clip, target index drawn at random per access.**
An epoch is 10,518 samples, NOT 73,626. Enumerating all 7 targets per epoch would make Part 2
~14.7M samples instead of ~2.1M -- an estimated 500 A100-hours instead of 71 -- and the spec's
200 epochs with milestones at 100/150 are AnimeInterp's numbers, written against a one-per-clip
loader. All 7 targets are still seen, spread across the 200 epochs. Validation takes the middle
target so the metric is deterministic across epochs.

Source data: QVI-960, 173 source clips / 36926 frames, extracted into 10,518 septuplet
directories.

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

~~All modules unfrozen: `params = model.parameters()`, no freeze logic.~~

`[REFINED]` The flownet stays **frozen** (as in Part 2) and the total gradient norm is
clipped to 1.0 before every optimizer step. The first full run followed the original line
above and diverged: train loss rose from 0.0188 (epoch 0) to 0.136 (epoch 26), and ATD-12K
test PSNR fell from 31.7 dB (Part 2 weights) to 15.8 dB. Adam state at epoch 26 showed
flownet gradients 100-1000x the synthesis path's and sign-random, with nothing bounding
them. See `train/atd_12k.py`'s docstring.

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
| Grad clipping | total norm 1.0 | `[REFINED]`, added after the first run diverged |
| Loss | L1 + 0.1 x LPIPS(vgg) | `[REFINED]`, `--lpips_weight 0` for the original L1 only |
| Sampling | hardest third by frame difference drawn 2x | `[REFINED]`, `--hard_weight` |
| Best checkpoint | `best.pth` by validation LPIPS | `[REFINED]` |
| Mixed precision | optional `--amp` | bfloat16 |
| Augmentation | flip + triplet order reversal | applied to images AND sgm flow consistently |

Loop: epoch-based, same shape as Part 2 but with `flow_init` populated and `t` fixed.

Model load: `model.load_state_dict(torch.load(part2_ckpt)['state_dict'], strict=True)`.

Output: final trained model for evaluation/inference.

### Part 3 variant: SSIM-targeted loss

**Motivation:**
Evaluation on 2000 clips (one-sided Wilcoxon signed-rank test against AnimeInterp)
shows that ROID-AI's baseline (trained with L1 + 0.1 x LPIPS) achieves significantly
superior LPIPS (large margin) and Chamfer distance (smaller margin), but SSIM
improvement is not statistically significant (ROID-AI 0.9552 vs AnimeInterp 0.9583,
with AnimeInterp winning on a majority of clips).
This experimental fine-tuning variant trades a portion of the LPIPS headroom for
higher SSIM by directly optimizing an SSIM loss term, without degrading Chamfer
distance.

**CLI Flags:**
- `--ssim_weight` (float, default `0.0`): weight on a `(1 - SSIM)` loss term.
  When > 0, computes a differentiable float32 SSIM matching the evaluation
  scorer's skimage configuration (uniform 7x7 window, `data_range=2.0`,
  `use_sample_covariance=True`, valid convolution).
- `--l1_weight` (float, default `1.0`): weight on the L1 reconstruction loss (default `1.0`).
- `--select_metric` (`lpips` | `ssim` | `psnr`, default `lpips`): validation metric
  governing `best.pth` selection. For `ssim` and `psnr`, higher is better; for
  `lpips`, lower is better.

**Checkpoint & Cache Isolation:**
Auto-resume scans for numbered checkpoints in `--checkpoint_dir`. The SSIM run
must always be pointed to a separate checkpoint directory (e.g. `checkpoints/ATD12K_ssim`)
so it neither resumes from nor overwrites the L1+LPIPS baseline run.
Note that `motion_scores.npy` (used for hard-clip sampling) is cached per
`checkpoint_dir`; copy `motion_scores.npy` from `checkpoints/ATD12K/` into the new
checkpoint directory to bypass the initial dataset scan and skip recomputation.

**Example Command:**

```bash
python train/atd_12k.py \
  --trainset_root <train> --flow_root <flow> \
  --valset_root <val> --val_flow_root <val_flow> \
  --part2_ckpt checkpoints/QVI960/199.pth \
  --lpips_weight 0 --ssim_weight 5 \
  --select_metric ssim \
  --checkpoint_dir checkpoints/ATD12K_ssim \
  --log_file train_atd12k_ssim.log
```

**Results:**

| Configuration | PSNR (dB) | SSIM | LPIPS (x100) | Chamfer | Notes |
|---|---|---|---|---|---|
| Part 3 baseline (L1 + 0.1 x LPIPS) | | 0.9552 | | | Locked spec baseline |
| Part 3 SSIM-targeted (L1 + 5 x (1-SSIM)) | | | | | `--ssim_weight 5 --lpips_weight 0` |

---

## Phase handoff artifacts

The three parts are separate runs joined only by a file, and that file may
cross machines or cloud projects (phases split across collaborators' accounts).
Each part therefore writes ONE canonical, unnumbered export at the end --
distinct from the numbered periodic checkpoints, which are for resuming *that*
run and are subject to `--keep_last` pruning:

| part | export | consumed by |
|---|---|---|
| 1 | `<name>_export.pth` | `qvi_960.py --rfr_ckpt` |
| 2 | `roidai_part2.pth` | `atd_12k.py --part2_ckpt` |
| 3 | `roidai_final.pth` | evaluation / inference |

An export carries **weights only** -- optimizer and scheduler state exist to
resume the producing run and are meaningless downstream, so dropping them
roughly halves the transfer (Part 2: 135 MB -> 88 MB). It also carries
provenance (phase, epoch/step, the upstream checkpoint it chained from,
timestamp) and prints a **SHA-256**, which the receiving phase prints again on
load. A truncated or incomplete transfer is then caught before a paid run
starts rather than part-way through it. Each trainer prints the exact next
command on completion.

Weights live under both `state_dict` and `model` in an export, because the two
downstream loaders look for different keys; `torch.save` stores the shared
reference once, so this costs no extra bytes. `train/checkpoint.py` owns all
of this -- `atomic_save`, `load_newest_valid`, `numbered_checkpoints`,
`prune_checkpoints`, `export_final`, `extract_state`, `describe_loaded` --
shared by all three parts rather than duplicated.

---

## Operational safeguards (long unattended runs)

Added after a pre-training audit, because every one of these failures is silent
or expensive on a paid pod. All are on by default; each has an opt-out.

| Safeguard | Behaviour | Flag |
|---|---|---|
| Auto-resume, Part 1 | `raft.py` now resumes the newest `<name>_<step>.pth` automatically, like Parts 2/3. Previously a preempted pod that relaunched the same command silently restarted from step 0 via `--restore_ckpt`, with a normal-looking log. | `--no_auto_resume` |
| Non-finite loss guard | The batch is dropped and counted; the run aborts after N. Without it a NaN loss poisons every weight on `backward`, and training reports success for hours while writing NaN checkpoints. Flow divergence is a live risk here -- see `upstream_flow_issue_report.md`. | `--max_nonfinite` (default 20) |
| Validation cannot kill training | `run_validation()` is wrapped; a bad dataset root or torchvision problem at step 5000 logs a warning instead of discarding the run. | -- |
| Unreadable-sample retry | A dataset read steps past a corrupt file and tries the next index, aborting only after 5 consecutive failures. One truncated JPEG among tens of thousands would otherwise end a multi-hour job from inside a DataLoader worker. | `READ_RETRIES` |
| Checkpoint pruning | Only the newest N periodic checkpoints are kept; the final `<name>.pth` is never pruned. Unpruned, Part 2 writes ~26 GB (135 MB x 200 epochs), Part 3 ~8 GB, Part 1 ~2 GB. | `--keep_last` (default 5, 0 = keep all) |
| Partial SGM refused | Part 3 refuses to start when any clip lacks precomputed flow, rather than warning once and training on whatever subset finished. | `--allow_partial_flow` |

Not fixed, known: `eval_flow.py` pads images but not the ROI map, so Part 1's
validation ROI is slightly misaligned by the internal resize. Metric noise
only, no crash, and it does not affect training.

---

## Open items -- do not resolve unilaterally in implementation

- `[PENDING]` GPU/hardware target not finalized -- batch sizes in this doc assume 80GB-class GPU
  headroom (Part 1) and stronger-than-original-authors GPU (Part 3's batch=16 decision). If
  implementing before this is confirmed, keep batch size as a config parameter, not hardcoded.
- `[PENDING]` No compute-per-stage benchmarking done yet. Do not assume iteration counts are
  final/sufficient -- implement with checkpoint-resume support and validation-metric logging
  (EPE for Part 1, L1/PSNR for Parts 2-3) so training can be extended if convergence isn't
  reached at the stated step/epoch counts.
