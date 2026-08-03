# Testing Guide — Stage 14 (GridNet) & Stage 15 (Laplacian Blend)

This document explains how to run and interpret the tests for `models/synthesis/gridnet.py`
(Stage 14) and `models/synthesis/laplacian.py` (Stage 15).

---

## Prerequisites

| Dependency | Minimum Version | Check Command |
|---|---|---|
| Python | 3.10+ | `python --version` |
| PyTorch | 2.11.0+ | `python -c "import torch; print(torch.__version__)"` |
| torchvision | 0.26.0+ | `python -c "import torchvision; print(torchvision.__version__)"` |

> [!IMPORTANT]
> The venv must be activated before running any commands below.
> ```bash
> # Windows
> .venv\Scripts\activate
>
> # Linux/macOS
> source .venv/bin/activate
> ```

---

## Quick Start — Run Everything

```bash
# Run both test suites (no pytest needed — built-in __main__ runner)
python tests/models/synthesis/test_gridnet.py
python tests/models/synthesis/test_laplacian_blend.py
```

Expected output when everything passes:

```
13 passed, 0 failed, 0 skipped
```

If torch is not installed, all tests will gracefully skip:

```
0 passed, 0 failed, 13 skipped
```

---

## With pytest (optional)

If pytest is installed (`pip install pytest`):

```bash
# Run both suites with verbose output
python -m pytest tests/models/synthesis/ -v

# Run a single test file
python -m pytest tests/models/synthesis/test_gridnet.py -v

# Run a specific test by name
python -m pytest tests/models/synthesis/test_gridnet.py -v -k "test_gridnet_forward_output_shape"
```

---

## Test Suites

### GridNet — `tests/models/synthesis/test_gridnet.py`

13 tests covering the DCNv2-modified GridNet (Stage 14).

| Test | What It Validates |
|---|---|
| `test_gridnet_construction` | GridNet constructs with FPN-pipeline channel widths (6 / 512 / 512 / 512) without error |
| `test_gridnet_has_upsample_tail` | The learnable DCNv2 `UpsampleBlockDCN` tail exists (not just bilinear) |
| `test_gridnet_forward_output_shape` | Output is `(B, 3, H_full, W_full)` at full input resolution when `target_size` is passed |
| `test_gridnet_forward_without_target_size` | Output is `(B, 3, 2*H_p2, 2*W_p2)` when `target_size` is omitted (default 2× upsample) |
| `test_gridnet_forward_with_roi_map` | `fused_roi_map` is accepted and threaded through DCNv2 masks without crashing |
| `test_gridnet_forward_without_roi_map` | `fused_roi_map=None` works (ROI map is optional) |
| `test_gridnet_odd_input_dimensions` | Odd spatial dims (e.g. 65×65) are handled by size-targeted upsample (no dimension mismatch) |
| `test_deform_conv2d_modulated_channels` | `DeformConv2dModulated` predicts 3×k×k offset+mask channels (27 for k=3) |
| `test_deform_conv2d_modulated_zero_init` | Offset/mask predictor is zero-initialized (standard DCNv2 practice) |
| `test_deform_conv2d_modulated_roi_scaling` | ROI map scales the modulation mask at matching spatial size |
| `test_deform_conv2d_modulated_roi_resizing` | ROI map at a different spatial size is resized internally |
| `test_upsample_block_dcn_doubles_resolution` | `UpsampleBlockDCN` doubles spatial resolution (8→16) |
| `test_downsample_block_dcn_halves_resolution` | `DownsampleBlockDCN` halves spatial resolution (16→8) |

**Typical input sizes used in tests:**

```
Full input:  64×64  (or 65×65 for odd-dim test)
p2 (1/2):    32×32  (or 33×33)
p3 (1/4):    16×16  (or 17×17)
p4 (1/8):     8×8   (or  9×9)
```

---

### Laplacian Blend — `tests/models/synthesis/test_laplacian_blend.py`

13 tests covering the Laplacian pyramid blending (Stage 15) and FPNToRGB decoder.

| Test | What It Validates |
|---|---|
| `test_laplacian_blend_output_shape` | Output shape matches input shape `(B, C, H, W)` |
| `test_laplacian_blend_mask_one_interior` | mask=1 recovers `image_a` in the interior (away from borders) |
| `test_laplacian_blend_mask_zero_interior` | mask=0 recovers `image_b` in the interior |
| `test_laplacian_blend_mask_auto_resize` | Mask at half spatial resolution is auto-resized to match images |
| `test_laplacian_blend_shape_mismatch_error` | Mismatched `image_a` and `image_b` shapes raise `ValueError` |
| `test_laplacian_blend_module_wrapper` | `LaplacianBlend` nn.Module produces identical results to `laplacian_blend()` function |
| `test_gaussian_pyramid_level_count` | Gaussian pyramid produces exactly `num_levels` levels |
| `test_laplacian_pyramid_level_count` | Laplacian pyramid produces exactly `num_levels` levels |
| `test_gaussian_pyramid_spatial_halving` | Each pyramid level is exactly half the previous level's spatial size |
| `test_fpn_to_rgb_output_shape` | `FPNToRGB` projects 256ch → 3ch with same spatial size |
| `test_fpn_to_rgb_custom_channels` | `FPNToRGB` works with non-default channel counts |
| `test_fpn_to_rgb_is_1x1_conv` | `FPNToRGB` uses a 1×1 convolution (no spatial change) |
| `test_boundary_artifact_documented` | mask=1 does NOT exactly recover `image_a` at borders (known zero-padding artifact) |

**Known boundary behavior (not a bug):**  
`_depthwise_blur` uses zero-padding, so a mask of all 1.0 leaks small amounts of `image_b`
at the image borders (negligible beyond ~30px). The `test_boundary_artifact_documented` test
explicitly validates this known behavior. See the module docstring in `laplacian.py` for details.

---

## Interpreting Failures

### `RuntimeError: The size of tensor a (X) must match the size of tensor b (Y)`

This indicates a spatial dimension mismatch in the upsample + residual add. It was fixed by
adding `target_size` to `UpsampleBlockDCN.forward()`. If you see this again, check that:
- `UpsampleBlockDCN.forward()` accepts and uses `target_size`
- GridNet's `forward()` passes `target_size=xNN.shape[-2:]` to each upsample call

### `ModuleNotFoundError: No module named 'torch'`

All tests will SKIP (not FAIL). Install PyTorch and torchvision:
```bash
pip install torch torchvision
```

### `ModuleNotFoundError: No module named 'models'`

The test files add the project root to `sys.path` automatically. If you still see this,
run from the project root directory:
```bash
cd c:\Users\Will\Documents\coding\PHPcode\ROID-AI
python tests/models/synthesis/test_gridnet.py
```

---

## Test Architecture

Both test files follow the same framework-free pattern:

- **No pytest dependency required** — each file has a `__main__` runner that discovers `test_*` functions
- **Torch imported inside each test function** — so the file parses cleanly even without torch
- **`ImportError` caught as SKIP** — graceful degradation when dependencies are missing
- **Project root added to `sys.path`** — tests resolve `models.synthesis.*` imports automatically

This matches the convention described in `AGENTS.md` §Testing: tests are colocated in `tests/`
at the repo root, mirroring the `models/` structure.

---

## Last Verified

| Date | Machine | torch | torchvision | GridNet | Laplacian |
|---|---|---|---|---|---|
| 2026-08-02 | Windows dev | 2.13.0 | 0.28.0 | 13/13 ✅ | 13/13 ✅ |
