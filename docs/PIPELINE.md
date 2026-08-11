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
| 8. ROI Texture Map | `models/roi/roi_p1.py` *(new location — restructured out of the empty root-level `models/roi_p1.py`)* | ❌ |
| 9. FPN RFR (fine flow) | `models/rfr/conv_gru.py`, `models/rfr/rfr.py` *(new)* | ❌ |
| 10. ROI Motion Magnitude Map | `models/roi/roi_p2.py` *(new)* | ❌ |
| 11. ROI Fusion | `models/roi/roi_fusion.py` *(new)* | ❌ |
| 12. Flow temporal + spatial scaling | `models/synthesis/flow_scaling.py` *(new)* | ❌ |
| 13. Forward warping (splatting) | `utils/softsplat.py` (kernel exists, ✅) — orchestration `models/synthesis/splat_features.py` *(new)* | ⚠️ Partial |
| 14. DCNv2 GridNet | `models/synthesis/gridnet.py` *(new)* | ❌ |
| 15. Laplacian blending → final douga | `models/synthesis/laplacian_blend.py` *(new)* | ❌ |
| Flow visualization (debug utility, not in the inference path) | `utils/visual_flow.py` (empty stub) | ❌ |

**Restructure note:** `models/roi_p1.py` (currently empty, 0 bytes, at repo root of `models/`) is being
split into three separate files under a new `models/roi/` package: `roi_p1.py` (texture map),
`roi_p2.py` (motion map), `roi_fusion.py` (weighted fusion). Delete the old empty root-level stub
once the package exists.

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
- **Status:** ✅ Implemented (`FPN` class). This FPN output is reused downstream by: Stage 8 (texture ROI — via VGG features, see note below), Stage 9 (FPN RFR replaces its internal feature extractor with this FPN), and Stage 13 (the features that get splatted).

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
- **Status:** ❌ Not implemented. File: `models/roi/roi_p1.py`.
- **Note:** this output is also consumed by Stage 9 (concatenated into the FPN RFR's coarse-flow initialization), so it must be resizable/broadcastable to whatever spatial resolution the RFR's init step uses.

### Stage 9 — FPN Recurrent Flow Refinement (fine flow)
- **Input:** `coarse_guidance_flow` (Stage 7), `fpn0`/`fpn1` (Stage 4), `roi_texture_map` (Stage 8)
- **Process:** AnimeInterp-style RFR module, with two modifications: (a) the FPN (Stage 4) replaces AnimeInterp RFR's own feature extractor, (b) the ROI texture map is concatenated with the coarse-flow-derived initialization before the recurrent refinement starts. A ConvGRU recurrently predicts flow residuals over `T` iterations; each iteration updates the flow estimate per the "fine flow estimation formula" referenced in the thesis (Figure 7).
- **Output:** `fine_flow_0to1`, `fine_flow_1to0` — bidirectional fine flow, `(2, H, W)` each, at FPN's base resolution
- **Status:** ❌ Not implemented. Files: `models/rfr/conv_gru.py` (the recurrent cell), `models/rfr/rfr.py` (the module orchestrating init + iteration loop).
- **Open parameter:** `T` (number of refinement iterations) is **not specified by the thesis** — treat as a configurable hyperparameter (e.g. `T: int` constructor arg with a placeholder default), not a hardcoded constant. Do not invent a "correct" value; leave it tunable and flag it in code comments as TBD.

### Stage 10 — ROI Motion Magnitude Map
- **Input:** `fine_flow_0to1`, `fine_flow_1to0` (Stage 9)
- **Process:** compute bidirectional pixel displacement magnitude → element-wise max(forward, backward) per pixel → sigmoid normalization
- **Output:** `roi_motion_map` — `(1, H, W)`, values in `(0, 1)`
- **Status:** ❌ Not implemented. File: `models/roi/roi_p2.py`. Depends on Stage 9 output existing first.

### Stage 11 — ROI Fusion
- **Input:** `roi_texture_map` (Stage 8), `roi_motion_map` (Stage 10)
- **Process:** `fused_roi_map = α * roi_texture_map + (1 - α) * roi_motion_map`, with **α = 0.4** (α multiplies *texture*, so motion gets the larger (1-α)=0.6 share, weighting motion more heavily as intended; must remain a tunable constant, not hardcoded inline)
- **Output:** `fused_roi_map` — `(1, H, W)`
- **Status:** ❌ Not implemented. File: `models/roi/roi_fusion.py`.
- **Downstream use:** this fused map is what "concentrates geometric deformation in motion-complex regions" — it is expected to weight/gate the DCNv2 deformable convolutions in Stage 14, not just be a diagnostic output. Confirm exact injection point (offset modulation vs. feature gating) when implementing Stage 14.

### Stage 12 — Flow temporal + spatial scaling
- **Input:** `fine_flow_0to1`, `fine_flow_1to0` (Stage 9), target time `t` (default `0.5`), FPN pyramid resolutions `[p1..p5]` shapes
- **Process:** (a) **temporal scaling** — scale both fine flows to the target frame position `t` (linear scaling by `t` and `1-t` respectively, standard VFI convention), (b) **spatial scaling** — resize the temporally-scaled flows to match each of the FPN's hierarchical resolutions, producing one flow pair per pyramid level
- **Output:** `scaled_flows_0to1[level]`, `scaled_flows_1to0[level]` for `level in [1..5]`
- **Status:** ❌ Not implemented. File: `models/synthesis/flow_scaling.py`.
- **Note:** expose `t` as a function parameter (default `0.5`) rather than hardcoding midpoint-only logic, per the dev/demo requirement — but the production call sites should always pass `t=0.5` unless explicitly overridden.

### Stage 13 — Forward warping (splatting)
- **Input:** `fpn0[level]`, `fpn1[level]` (Stage 4), `scaled_flows_0to1[level]`, `scaled_flows_1to0[level]` (Stage 12), for each pyramid level
- **Process:** forward-warp (splat) the FPN feature maps using the scaled flows via SoftSplat
- **Output:** `warp_map_0to1[level]`, `warp_map_1to0[level]` — bidirectional warped feature maps per pyramid level
- **Status:** ⚠️ The splatting kernel itself (`utils/softsplat.py`, CUDA/cupy-based `ModuleSoftsplat`) already exists and works — it's currently only invoked inside `coarse_flow.py` for the mask-reliability check (Stage 7). It is **not yet wired up** to splat FPN features at this stage. New orchestration file: `models/synthesis/splat_features.py`. Reuse the existing kernel; do not reimplement SoftSplat.

### Stage 14 — DCNv2-modified 3-layer GridNet
- **Input:** `warp_map_0to1[level]`, `warp_map_1to0[level]` (Stage 13, all levels), `fused_roi_map` (Stage 11)
- **Process:** AnimeInterp's GridNet architecture, with its internal CNN layers replaced by deformable convolutions using **`torchvision.ops` (`deform_conv2d` / `DeformConv2d`)** — this is the confirmed DCNv2 implementation source, not a custom CUDA kernel and not `mmcv`. The ROI fusion map should guide where deformation is concentrated (see Stage 11 note on injection point). GridNet's 3-layer grid processes the warp maps and directly outputs an **RGB image** (not an intermediate feature map — GridNet's final block renders straight to RGB; there is no separate rendering head after this stage).
- **Output:** `gridnet_rgb_output` — `(1, 3, H, W)`, this is a douga *estimate*, pre-blending
- **Status:** ❌ Not implemented. File: `models/synthesis/gridnet.py`.
- **Implementation note:** start from AnimeInterp's GridNet layer structure and swap standard `Conv2d` blocks for `torchvision.ops.DeformConv2d` (with a parallel offset/mask-predicting conv branch, per standard DCNv2 usage). Confirm current `torchvision` version's `DeformConv2d` supports modulation (mask) before assuming full DCNv2 (v2) behavior vs. plain deformable conv (v1) — some versions require passing `mask` explicitly.

### Stage 15 — Laplacian blending → final douga
- **Input:** `gridnet_rgb_output` (Stage 14), FPN features (`fpn0`, `fpn1`, or a derived reconstruction — see open question below)
- **Process:** Laplacian pyramid blending between the GridNet RGB output and the FPN-feature-derived counterpart, to suppress interpolation artifacts
- **Output:** `final_douga` — `(1, 3, H, W)`, the final interpolated RGB frame
- **Status:** ❌ Not implemented. File: `models/synthesis/laplacian_blend.py`.
- **Open question (unresolved — flag before implementing):** the thesis text says blending is applied "with the FPN features," and it's confirmed GridNet's RGB output is one blend input — but FPN features (`p1..p5`, 256-channel) aren't themselves an RGB image. Before writing this stage, confirm whether there's a lightweight decoder that projects FPN features (e.g. `p1`) down to RGB to serve as the blend counterpart, or whether "FPN features" here actually means something else (e.g. a direct warp-based RGB reconstruction). Do not silently invent this decoder — ask.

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

1. **Stage 9 — RFR iteration count `T`**: no target value given. Implement as a configurable constructor/config parameter, default TBD.
2. **Stage 14 — DCNv2 injection details**: exact mechanism by which `fused_roi_map` modulates the deformable convs (per-pixel offset scaling? feature gating before conv? loss weighting only?) is not specified. Confirm before implementing.
3. **Stage 14 — `torchvision.ops.DeformConv2d` mask support**: verify the installed `torchvision` version supports the `mask` argument (true DCNv2/modulated deformable conv) vs. only offset-based DCNv1 behavior.
4. **Stage 15 — blending counterpart**: what exactly "FPN features" means as the second blend input (see Stage 15 note above) is unresolved.
5. **`sgm.py` orchestration**: `coarse_guidance_flow_1to0 = None` overwrite is a known placeholder — left untouched intentionally, not a bug to silently patch.

---

## 6. Known non-pipeline stub files

- `utils/visual_flow.py` — empty. Intended for flow visualization/debugging, not part of the inference path itself.
- `models/roi_p1.py` (root-level, empty) — being replaced by `models/roi/roi_p1.py` per §1. Safe to delete once the new package exists.
