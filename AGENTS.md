# AGENTS.md — ROID-AI

Read this before making any change in this repo. This file is the "how to work here."
For the technical architecture (input → process → output per stage, tensor shapes, module
map, open design decisions), read **`PIPELINE.md`** first — it is the source of truth for
the model pipeline and this file will not repeat it.

## What this project is

ROID-AI: an ROI-Guided Deformable Convolutional Network for 2D anime video frame
interpolation (VFI). Thesis project, PyTorch. Currently **~20% implemented** — most of the
pipeline described in `PIPELINE.md` does not exist yet. Do not assume a stage is done just
because it's described in the pipeline doc; check the status column in `PIPELINE.md` §1
first, or check whether the file exists in the repo at all.

## Before you write any code

1. Read `PIPELINE.md` in full if your task touches `models/` or `utils/`. It defines the
   stage the file belongs to, its exact input/output contract, and file-placement
   conventions.
2. Check `PIPELINE.md` §5 ("Open items requiring a decision") before implementing Stage 9
   (RFR iteration count), Stage 14 (DCNv2/ROI injection point), or Stage 15 (blending
   counterpart). These are genuinely unresolved — do not silently pick a value and move on.
   Ask, or leave a clearly marked `# TODO(decision-needed):` comment and stop.
3. If a task isn't covered by an existing stage in `PIPELINE.md`, don't invent new
   architecture beyond what's asked — flag the gap instead of guessing at what the thesis
   intended.

## Repo layout

```
models/
  sw_sgm/            # color segmentation, matching, coarse flow, FPN, shared VGG (mostly done)
  sw_sgm/color_segmentation_util/   # trapped-ball fill, thinning (do not modify without reason — ported from a known-working reference implementation)
  roi/               # ROI texture/motion/fusion maps (roi_p1.py, roi_p2.py, roi_fusion.py) — NOT YET CREATED
  rfr/               # FPN Recurrent Flow Refinement (ConvGRU + orchestration) — NOT YET CREATED
  synthesis/         # flow scaling, splatting orchestration, GridNet, laplacian blend — NOT YET CREATED
utils/
  softsplat.py       # SoftSplat forward-warp CUDA kernel (via cupy) — implemented, reusable
  alternative_warp.py# CPU fallback forward warp — implemented
  visual_flow.py     # empty stub, debug-only, not in the inference path
```

`models/roi_p1.py` (root-level, empty, 0 bytes) is a leftover stub being replaced by the
`models/roi/` package above. Delete it once `models/roi/roi_p1.py` exists — don't edit it
in place.

## Known placeholders — do not "fix" without being asked

- `sgm.py` computes `coarse_guidance_flow_1to0` correctly, then immediately overwrites it
  with `coarse_guidance_flow_1to0 = None` on the next line. This is a known dev stub, not a
  bug to silently patch as a side effect of unrelated work. Leave it. Mention it in a PR
  description if relevant, but don't touch it unless the task is specifically about fixing
  `sgm.py`'s orchestration.
- `utils/visual_flow.py` and the old `models/roi_p1.py` are intentionally empty stubs, not
  missed implementations you need to fill in unless asked.

## Conventions (match existing code style)

- **Classical/CPU modules** (segmentation, matching, coarse flow) — plain functions over
  `numpy`/`cv2` types, not `nn.Module`.
- **Learnable modules** — `nn.Module` subclasses; `forward()` returns a list/tuple that the
  caller unpacks into named variables (see `sgm.py`'s unpacking pattern for reference).
- **`use_gpu: bool`** is passed explicitly through function/constructor arguments, never
  inferred internally via `torch.cuda.is_available()`. Follow this for any new GPU-dependent
  code (RFR, splatting orchestration, GridNet).
- File names: lowercase `snake_case`, one concern per file.
- New packages should mirror `models/sw_sgm/`'s pattern: `models/roi/`, `models/rfr/`,
  `models/synthesis/` as described in `PIPELINE.md` §1.
- Stage 14 (GridNet) must use **`torchvision.ops`** (`DeformConv2d` / `deform_conv2d`) for
  the DCNv2 modification — not a custom CUDA kernel, not `mmcv`. Verify the installed
  `torchvision` version supports the `mask` argument (true DCNv2) before assuming modulated
  deformable conv is available; fall back to plain deformable conv (DCNv1-style, no mask) and
  flag it if not.
- Reuse `utils/softsplat.py` for any forward-warping/splatting need. Do not reimplement
  SoftSplat.

## Environment / dependencies

No `requirements.txt` exists yet. Known third-party dependencies observed in the codebase
so far: `torch`, `torchvision`, `opencv-python` (`cv2`, including `cv2.optflow` — requires
`opencv-contrib-python`, not plain `opencv-python`), `scikit-image`, `numpy`,
`torch_scatter`, `cupy` (required by `utils/softsplat.py`'s CUDA kernels — GPU-only, no CPU
fallback for that specific file). If you add a new dependency, add it to a
`requirements.txt` at the repo root (create one if it still doesn't exist) rather than
letting it live only in an import statement.

## Testing

No test suite exists yet. If you add one, colocate it as `tests/` at the repo root mirroring
the `models/`/`utils/` structure, and say so in your output — don't assume a testing
convention that isn't established.

## Scope discipline

This is a thesis codebase at early-stage completion. Prefer small, single-stage PRs that map
to one row in `PIPELINE.md`'s module table over large multi-stage changes — it keeps status
tracking in `PIPELINE.md` accurate and makes review tractable for a single author.
