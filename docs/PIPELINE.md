# ROID-AI Inference Pipeline Reference

This document is the source of truth for the ROID-AI inference pipeline. It exists so that
AI coding tools (Claude Code, Copilot, Cursor, etc.) implementing or extending this repo do
not have to guess module boundaries, tensor shapes, or open design decisions.

**Scope:** inference pipeline only (genga pair → douga). Training loops, loss functions, and
dataset loaders are out of scope for this document.

**Framework:** PyTorch.

**Status legend**
- ✅ Implemented — working code exists in the repo
- ⚠️ Partial — code exists but is incomplete, stubbed, or not wired into the pipeline
- ❌ Not implemented — no code exists yet

---

## 0. Top-level I/O contract

| | |
|---|---|
| **Input** | Two gengas (key frames): `frame0`, `frame1` — RGB images, arbitrary source resolution |
| **Output** | One interpolated douga: RGB image at target temporal position `t` |
| **Default `t`** | `0.5` (midpoint). Must be a configurable parameter for dev/demo use, but production default is fixed midpoint interpolation. |

---

## 1. Repo module map

| Stage | File (existing or planned) | Status |
|---|---|---|
| 1. Preprocessing | `sgm.py` (inline, not yet a function) | ⚠️ Partial |
| 2. Color segmentation | `models/sw_sgm/color_segmentation.py`, `color_segmentation_util/trapped_ball.py`, `color_segmentation_util/thinning.py` | ✅ |
| 3. Shared VGG19 features | `models/sw_sgm/shared_vgg.py` | ✅ |
| 4. FPN construction | `models/sw_sgm/fpn_connector.py` | ✅ |
| 5. Super-pixel pooling | `models/sw_sgm/super_pixel_pooling.py` | ✅ |
| 6. Color-piece matching | `models/sw_sgm/color_matching.py` | ✅ |
| 7. Coarse flow | `models/sw_sgm/coarse_flow.py` | ✅ (orchestration in `sgm.py` is broken, see §11) |
| 8. ROI Texture Map | `models/roi/roi_p1.py` | ✅ |
| 9. FPN RFR (fine flow) | `models/fpn_rfr/` (`fpn_rfr.py` + vendored `corr.py`/`update.py`/`utils.py`) | ✅ |
| 10. ROI Motion Magnitude Map | `models/roi/roi_p2.py` | ✅ |
| 11. ROI Fusion | `models/roi/roi_fusion.py` | ✅ |
| 12. Flow temporal + spatial scaling | `models/synthesis/flow_scaling.py` | ✅ |
| 13. Forward warping (splatting) | `utils/softsplat.py` (kernel exists, ✅) — orchestration not yet written; see §5 item 6 | ⚠️ Partial |
| 14. DCNv2 GridNet | `models/synthesis/gridnet.py` | ⚠️ Partial (structural, not yet executed — consumes p2/p3/p4) |
| 15. Laplacian blending → final douga | `models/synthesis/laplacian.py` | ⚠️ Partial (blending primitive + FPNToRGB decoder implemented, not yet wired/executed) |
| Flow visualization (debug utility, not in the inference path) | `utils/visual_flow.py` (empty stub) | ❌ |

**Restructure note (DONE):** the `models/roi/` package now holds `roi_p1.py` (texture map),
`roi_p2.py` (motion map) and `roi_fusion.py` (weighted fusion); the empty root-level
`models/roi_p1.py` stub has been deleted.

---

## 2. Pipeline stages — Input → Process → Output

### Stage 1 — Preprocessing
- **Input:** `frame0`, `frame1` (BGR, as loaded by `cv2.imread`), `target_size`
- **Process:** resize both frames to `target_size` → BGR→RGB → `ToTensor` → `Normalize` (ImageNet mean/std, matches VGG19 pretraining) → unsqueeze batch dim
- **Output:** `frame0_tensor`, `frame1_tensor` — `(1, 3, H, W)` float tensors
- **Status:** ⚠️ Exists inline in `sgm.py`'s `__main__` block. Needs to be extracted into a callable `preprocess(frame0, frame1, target_size) -> (tensor0, tensor1)` function so it can be reused outside the script.

### Stage 2 — Color Segmentation (trapped-ball)
- **Input:** `frame0_resized`, `frame1_resized` (RGB/BGR numpy arrays, pre-tensor)
- **Process:** `get_contour` (bilateral filter → Laplacian edges → hysteresis threshold) → binarize → `trapped_ball_processed` (trapped-ball fill at radii [3,2,1] → flood-fill safety net → `merge_fill`/`my_merge_fill` → `thinning`) → `squeeze_label_map`
- **Output:** `label_map0`, `label_map1` — `(H, W)` int arrays, contiguous superpixel IDs `0..N-1`
- **Status:** ✅ Implemented, and has its own standalone batch-processing CLI (`color_segmentation.py __main__`) independent of `sgm.py`.

### Stage 3 — Shared-weight VGG19 feature extraction
- **Input:** `frame0_tensor`, `frame1_tensor`
- **Process:** frozen, pretrained VGG19 sliced at relu layers `[2, 7, 12, 21, 30]`, same weights applied to both frames (Siamese)
- **Output:** per frame, a list of 5 feature maps at decreasing spatial resolution: `[relu1, relu2, relu3, relu4, relu5]`
- **Status:** ✅ Implemented (`createSharedVGG19()`).

### Stage 4 — FPN construction
- **Input:** the 5-level VGG feature lists for frame0 and frame1 (called separately, once per frame)
- **Process:** 1×1 lateral convs → unify to `out_channels=256` → top-down pathway (nearest upsample + add) → 3×3 output convs (anti-aliasing)
- **Output:** `fpn0 = [p1..p5]`, `fpn1 = [p1..p5]`, each `p_i` shape `(1, 256, H_i, W_i)`
- **Status:** ✅ Implemented (`FPN` class). This FPN output is reused downstream by Stage 8 (texture ROI — via VGG features, see note below) and Stage 9 (FPN RFR replaces its internal feature extractor with this FPN). **Stage 13 does NOT use this FPN head** — it splats a separate, independently-trained `feat_ext` head; see §5 item 7.

### Stage 5 — Super-pixel pooling
- **Input:** VGG feature maps (`featx1..featx8` per frame) + downsampled label maps (`label_map[1::2,1::2]` chained for x2/x4/x8)
- **Process:** flatten feature map and label map, `scatter_mean` to average features per superpixel ID, concatenate across the 4 scales
- **Output:** `feat_pool0`, `feat_pool1` — pooled per-superpixel feature vectors, one column per superpixel
- **Status:** ✅ Implemented.

### Stage 6 — Color-piece matching
- **Input:** `feat_pool0`, `feat_pool1`, `label_map0`, `label_map1`
- **Process:** normalize pooled features (`get_affinity_metric`) → superpixel centroids (`get_centroids`, via `scatter_mean` of pixel coords) → matching-degree matrix (intersection-of-affinities minus size-ratio penalty minus centroid-distance penalty) → bidirectional mutual-rank matching (`get_directional_map_metadata`)
- **Output:** `piece_rank_0to1`, `matching_direction_0to1`, `sorted_correlation_map0` (and the `1to0` mirror)
- **Status:** ✅ Implemented.

### Stage 7 — Coarse flow
- **Input:** `label_map0`, `label_map1`, `frame0_resized`, `frame1_resized`, matching metadata from Stage 6, `rank_sum_thr`
- **Process:** per superpixel — validity checks (rank threshold, flow magnitude ≤250, size bounds, area-ratio bound) → if valid, crop+mask+pad the matched patch pair, run DIS optical flow (`cv2.optflow.createOptFlow_DIS`), forward-warp the mask (`softsplat` on GPU / `ForwardWarp` on CPU) to compute a union-rate reliability score, accept only if union rate > 0.8 → combine centroid-shift + patch flow into per-pixel flow. Invalid/unreliable superpixels get zero flow.
- **Output:** `coarse_guidance_flow` — `(2, H, W)` numpy array (X, Y displacement), plus a visualization `matching_color_patch`
- **Status:** ✅ Implemented as a function (`get_coarse_flow`). **Known issue in `sgm.py`:** it computes `coarse_guidance_flow_1to0` correctly, then immediately overwrites it with `coarse_guidance_flow_1to0 = None` on the next line. **Leave this as-is** — it's a known placeholder/dev stub, not something to silently "fix" as part of unrelated work. Flag it in PRs but don't touch it unless explicitly asked.

### Stage 8 — ROI Texture Map
- **Input:** `frame0_resized`, `frame1_resized` (raw RGB frames, not VGG features — thesis specifies Gabor filtering of "raw inputs")
- **Process:** Gabor filter bank on both frames → energy pooling across all filter-response channels to collapse to single-channel maps → element-wise max between the frame0 map and frame1 map (captures highest local texture energy per pixel) → sigmoid normalization
- **Output:** `roi_texture_map` — `(1, H, W)`, values in `(0, 1)`
- **Status:** ✅ Implemented. File: `models/roi/roi_p1.py`.
- **Note:** this output is also consumed by Stage 9 (concatenated into the FPN RFR's coarse-flow initialization), so it must be resizable/broadcastable to whatever spatial resolution the RFR's init step uses.

### Stage 9 — FPN Recurrent Flow Refinement (fine flow)
- **Input:** `coarse_guidance_flow` (Stage 7), `fpn0`/`fpn1` (Stage 4), `roi_texture_map` (Stage 8)
- **Process:** AnimeInterp-style RFR module, with two modifications: (a) the FPN (Stage 4) replaces AnimeInterp RFR's own feature extractor, (b) the ROI texture map is concatenated with the coarse-flow-derived initialization before the recurrent refinement starts. **Implementation note:** the ROI map is used at *two* points, not one — the thesis-specified init concat above, plus a per-iteration gate scaling every ConvGRU flow residual. The second was added in response to `upstream_flow_issue_report.md` (RFR diverging in textureless regions); gating the init alone cannot bound residual accumulation inside the loop. See `FPN_RFR_INTEGRATION.md`. A ConvGRU recurrently predicts flow residuals over `T` iterations; each iteration updates the flow estimate per the "fine flow estimation formula" referenced in the thesis (Figure 7).
- **Output:** `fine_flow_0to1`, `fine_flow_1to0` — bidirectional fine flow, `(2, H, W)` each, at FPN's base resolution
- **Status:** ✅ Implemented as `models/fpn_rfr/` (`FPNRFR` in `fpn_rfr.py`; `corr.py`/`update.py`/`utils.py` vendored verbatim from AnimeInterp). VGG-19 + FPN are nested inside the module, and `compute_pyramid()` exposes all 5 levels so one pass per frame can serve both this stage and Stage 13 — see `FPN_RFR_INTEGRATION.md`.
- **Input-size floor:** each side must be >= 128px. `CorrBlock` halves its volume `corr_levels - 1` times and the sampler divides by zero once an axis reaches 1px, which produced silent all-NaN output. `FPNRFR.forward` now raises instead. Inherited from RAFT/AnimeInterp (baseline `BasicEncoder` is stride-8 too, so it has the same floor) — not introduced by the FPN swap, and never reached by real crops (>=352) or inference (960x540).
- **Resolved parameter:** `T` (number of refinement iterations) = **12**, inherited from AnimeInterp (also RAFT's training default). The thesis specifies no value, so baseline fidelity decides. Exposed as the `iters=` runtime argument, as in baseline — not a placeholder awaiting a sweep.

### Stage 10 — ROI Motion Magnitude Map
- **Input:** `fine_flow_0to1`, `fine_flow_1to0` (Stage 9)
- **Process:** compute bidirectional pixel displacement magnitude → element-wise max(forward, backward) per pixel → sigmoid normalization
- **Output:** `roi_motion_map` — `(1, H, W)`, values in `(0, 1)`
- **Status:** ✅ Implemented. File: `models/roi/roi_p2.py`.

### Stage 11 — ROI Fusion
- **Input:** `roi_texture_map` (Stage 8), `roi_motion_map` (Stage 10)
- **Process:** `fused_roi_map = α * roi_texture_map + (1 - α) * roi_motion_map`, with **α = 0.4** (α multiplies *texture*, so motion gets the larger (1-α)=0.6 share, weighting motion more heavily as intended; must remain a tunable constant, not hardcoded inline)
- **Output:** `fused_roi_map` — `(1, H, W)`
- **Status:** ✅ Implemented. File: `models/roi/roi_fusion.py`.
- **Downstream use:** this fused map is what "concentrates geometric deformation in motion-complex regions" — it is expected to weight/gate the DCNv2 deformable convolutions in Stage 14, not just be a diagnostic output. Confirm exact injection point (offset modulation vs. feature gating) when implementing Stage 14.

### Stage 12 — Flow temporal + spatial scaling
- **Input:** `fine_flow_0to1`, `fine_flow_1to0` (Stage 9), target time `t` (default `0.5`), FPN pyramid resolutions `[p1..p5]` shapes
- **Process:** (a) **temporal scaling** — `flow_0to1 *= t`, `flow_1to0 *= (1-t)` (standard VFI convention), (b) **spatial scaling** — resize to each FPN level's resolution via bilinear interpolation, with proportional magnitude adjustment per channel (x-displacement scaled by W_target/W_source, y-displacement by H_target/H_source), following AnimeInterp's `dflow` pattern
- **Output:** `scaled_flows_0to1[level]`, `scaled_flows_1to0[level]` for `level in [1..5]` — `(1, 2, H_i, W_i)` per level
- **Status:** ✅ Implemented. File: `models/synthesis/flow_scaling.py`. Tests: `tests/models/synthesis/test_flow_scaling.py` (14 tests, all passing).
- **Note:** `t` is exposed as a function parameter (default `0.5`). Stateless utility functions (no `nn.Module`), per AGENTS.md convention for non-learnable stages.

### Stage 13 — Forward warping (splatting)
- **Input:** `fpn0[level]`, `fpn1[level]` (Stage 4), `scaled_flows_0to1[level]`, `scaled_flows_1to0[level]` (Stage 12), for each pyramid level
- **Process:** forward-warp (splat) the FPN feature maps using the scaled flows via SoftSplat
- **Output:** `warp_map_0to1[level]`, `warp_map_1to0[level]` — bidirectional warped feature maps per pyramid level
- **Status:** ⚠️ The splatting kernel itself (`utils/softsplat.py`, CUDA/cupy-based `ModuleSoftsplat`) already exists and works — it's currently only invoked inside `coarse_flow.py` for the mask-reliability check (Stage 7). It is **not yet wired up** to splat FPN features at this stage. New orchestration file: `models/synthesis/splat_features.py`. Reuse the existing kernel; do not reimplement SoftSplat.

### Stage 14 — DCNv2-modified 3-layer GridNet
- **Input:** `warp_map_0to1[p2/p3/p4]`, `warp_map_1to0[p2/p3/p4]` (Stage 13, levels p2, p3, p4 only — see FPN level selection below), warped RGB pair, `fused_roi_map` (Stage 11)
- **Process:** AnimeInterp's GridNet architecture (3-row, channels 32/64/96), with its internal CNN layers replaced by deformable convolutions using **`torchvision.ops` (`deform_conv2d` / `DeformConv2d`)** — confirmed DCNv2 with mask (modulated) support, verified against torchvision source. The ROI fusion map scales each DCNv2 layer's modulation mask (mask modulation injection point — RESOLVED, see §5). GridNet's 3-row grid processes warped features at p2/p3/p4 resolutions (1/2, 1/4, 1/8 input), then a learnable DCNv2 upsample tail restores the output to full input resolution. Renders directly to **RGB**.
- **Output:** `gridnet_rgb_output` — `(1, 3, H, W)` at full input resolution, this is a douga *estimate*, pre-blending
- **Status:** ⚠️ Partial — structural implementation exists in `models/synthesis/gridnet.py`, topology verified against AnimeInterp, DCNv2 offset/mask layout verified against torchvision source. Not yet executed (no torch on the build machine).
- **FPN level selection (RESOLVED):** Of the 5 FPN pyramid levels, GridNet consumes **p2, p3, p4** — giving a 2× resolution progression that matches the 3-row downsample/upsample structure exactly. **p1** is reserved for Stage 15's blend counterpart (see below). **p5** is dropped (too small for DCNv2's local sampling). This preserves AnimeInterp's proven 3-row topology without inventing a novel 5-row architecture.
- **Implementation note:** `torchvision.ops.DeformConv2d` mask support confirmed — true DCNv2/modulated deformable conv is available, no DCNv1 fallback needed.

### Stage 15 — Laplacian blending → final douga
- **Input:** `gridnet_rgb_output` (Stage 14), `fpn_rgb_output` (FPN p1 → `FPNToRGB` 1×1 decoder — see RESOLVED note below), `fused_roi_map` (Stage 11, used as blend mask)
- **Process:** Laplacian pyramid blending between the GridNet RGB output (`image_a`, favored in high-motion regions) and the FPN-derived RGB reconstruction (`image_b`, favored in low-motion regions), weighted by `fused_roi_map`. This suppresses GridNet interpolation artifacts in regions where deformation is unnecessary.
- **Output:** `final_douga` — `(1, 3, H, W)`, the final interpolated RGB frame
- **Status:** ⚠️ Partial — blending primitive (`laplacian_blend()`, `LaplacianBlend` module) and `FPNToRGB` decoder implemented in `models/synthesis/laplacian.py`. Not yet wired into full pipeline or executed.
- **Blend counterpart (RESOLVED):** FPN level p1 (full input resolution, 256 channels) is projected to RGB via a lightweight 1×1 conv decoder (`FPNToRGB` class, 256→3 channels). **Which p1 (RESOLVED):** the `t`-weighted average of the two warped directions, `(1-t) * warp_0to1[p1] + t * warp_1to0[p1]`, from `feat_ext`. This matches the convention `flow_scaling.py` already applies to the flows themselves (`t` and `1-t`), stays symmetric under the triplet-order reversal both trainers use, and keeps `FPNToRGB` at 256 input channels. Polarity check: as `t→0` the 0→1 flow scales to zero, that warp becomes identity on frame 0, and its weight `(1-t)→1` — so the blend counterpart returns frame 0 exactly. p1 carries top-down enrichment from all deeper FPN levels, giving both fine spatial detail and semantic context. The `fused_roi_map` serves as the blend mask: mask=1 favors GridNet (DCNv2-refined, good for complex motion), mask=0 favors FPN direct (no deformation, preserves clean detail in low-motion areas).

---

## 3. Data contracts (tensor/array shape reference)

| Name | Shape | Type | Produced by |
|---|---|---|---|
| `frame0_tensor`, `frame1_tensor` | `(1, 3, H, W)` | float32 tensor | Stage 1 |
| `label_map0`, `label_map1` | `(H, W)` | int numpy array | Stage 2 |
| VGG feature list | `[(1,64,H,W), (1,128,H/2,W/2), (1,256,H/4,W/4), (1,512,H/8,W/8), (1,512,H/16,W/16)]` | float32 tensors | Stage 3 |
| `fpn0`/`fpn1` (`p1..p5`) | 5 × `(1, 256, H_i, W_i)` | float32 tensors | Stage 4 |
| `coarse_guidance_flow` | `(2, H, W)` | float32 numpy array | Stage 7 |
| `roi_texture_map` | `(1, H, W)`, values `(0,1)` | float32 tensor | Stage 8 |
| `fine_flow_0to1`/`1to0` | `(2, H, W)` (or `(1,2,H,W)` as tensor) | float32 tensor | Stage 9 |
| `roi_motion_map` | `(1, H, W)`, values `(0,1)` | float32 tensor | Stage 10 |
| `fused_roi_map` | `(1, H, W)` | float32 tensor | Stage 11 |
| `scaled_flows_*[level]` | `(1, 2, H_i, W_i)` per level | float32 tensor | Stage 12 |
| `warp_map_*[level]` | `(1, 256, H_i, W_i)` per level | float32 tensor | Stage 13 |
| `gridnet_rgb_output` | `(1, 3, H, W)` | float32 tensor | Stage 14 |
| `final_douga` | `(1, 3, H, W)` | float32 tensor | Stage 15 |

---

## 4. Repo conventions (match these when adding new code)

- **Classical/CPU-heavy modules** (segmentation, matching, coarse flow) are written as plain functions operating on `numpy`/`cv2` types, not `nn.Module`s.
- **Learnable modules** (`FPN`, `SharedVgg19`) are `nn.Module` subclasses with a `forward()` returning a list, unpacked into named variables by the caller (see `sgm.py` for the unpacking pattern).
- **`use_gpu: bool`** is threaded explicitly as a function/constructor argument throughout, not inferred from `torch.cuda.is_available()`. Follow this pattern for new GPU-dependent stages (Stages 9, 13, 14).
- File names are lowercase `snake_case`; one module concern per file (e.g. `color_matching.py` only does matching, not segmentation).
- `models/sw_sgm/` holds everything belonging to the coarse-flow/superpixel-guided-matching path. New packages should follow the same pattern: `models/roi/` for all ROI-map logic, `models/rfr/` for the recurrent flow refiner, `models/synthesis/` for everything from flow scaling through final rendering.

---

## 5. Open items requiring a decision before implementation

These are gaps the thesis text doesn't resolve. Do not guess silently — surface these when the relevant stage is picked up:

1. ~~**Stage 9 — RFR iteration count `T`**~~ **RESOLVED:** `T = 12`, inherited from AnimeInterp (also RAFT's training default). The thesis specifies no value, so baseline fidelity decides — the same criterion used for the `flow_init` double-add. Remains a runtime argument (`iters=`) because it is one in baseline too, but 12 is the reported configuration, not a placeholder awaiting a sweep.
2. ~~**Stage 14 — DCNv2 injection details**~~ **RESOLVED:** `fused_roi_map` scales each DCNv2 layer's modulation mask (`mask = sigmoid(raw_mask) * resize(roi_map, mask.shape)`). This is mask modulation — the standard DCNv2 reading of "offset modulation" (scales contribution of each deformably-sampled point, without changing where the network looks or what features it sees). Implemented in `models/synthesis/gridnet.py`'s `DeformConv2dModulated.forward()`. Flag if feature gating was actually intended instead.
3. ~~**Stage 14 — `torchvision.ops.DeformConv2d` mask support**~~ **RESOLVED:** Verified against torchvision source (`deform_conv.py` + `deform_conv2d_kernel.cpp`). `DeformConv2d.forward(input, offset, mask=None)` supports true modulated DCNv2. Offset channels must be interleaved per sampling point (`[dy0, dx0, dy1, dx1, ...]`), confirmed against the kernel's `offset_idx = 2 * mask_idx` indexing.
4. ~~**Stage 15 — blending counterpart**~~ **RESOLVED:** FPN level p1 (full input res, 256ch) → `FPNToRGB` 1×1 conv decoder (256→3ch) produces the blend counterpart. `fused_roi_map` serves as blend mask. See Stage 15 notes above and `models/synthesis/laplacian.py`.
5. ~~**`sgm.py` orchestration**: `coarse_guidance_flow_1to0 = None` overwrite~~ **STALE — no longer present.** The batch path now computes both directions (`flow_0to1, flow_1to0 = run_sgm(...)`) and writes both `sgm_flow13.npy` and `sgm_flow31.npy`, which is what Part 3's dataloader expects. Verified by inspection of `sgm.py`; no `coarse_guidance_flow_1to0` symbol remains.
6. **Stage 13 — splat orchestration location**: the SoftSplat kernel exists (`utils/softsplat.py`); what is missing is the loop pairing each pyramid level's features with that level's scaled flow. `models/synthesis/splat_features.py` was this doc's suggested home, but a loop with exactly one caller may belong inside `models/AnimeInterp.py` instead. Decide when the wrapper is written; do not reimplement SoftSplat either way.
7. ~~**Stage 13 — whose features get splatted**~~ **RESOLVED: a separate `feat_ext`.** Stage 13 splats the output of a second, independent `FPN(out_channels=256)` head (`feat_ext`) — **not** `flownet`'s FPN. Reason: Part 2 freezes `flownet`, so sharing would leave the synthesis path with no trainable feature extractor, contradicting the paper's §4.4 ("fix the weights of RFR to train the rest parts of proposed network"). `feat_ext` is random-init and trained in Part 2. It shares only the **frozen** `SharedVgg19` backbone via `FPNRFR.vgg_features()` — one VGG pass per frame, two independent FPN heads — since VGG never trains in any phase. This supersedes §Stage 4's earlier wording that the FPN output is "reused by Stage 13".

---

## 6. Known non-pipeline stub files

- `utils/visual_flow.py` — empty. Intended for flow visualization/debugging, not part of the inference path itself.
- `models/AnimeInterp.py` — does not exist. The wrapper tying Stages 9–15 together; blocks training Parts 2 and 3 (`train/qvi_960.py` and `train/atd_12k.py` both raise `SystemExit` on the missing import).
