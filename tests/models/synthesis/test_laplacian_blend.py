"""Structural tests for models/synthesis/laplacian.py (Stage 15).

Framework-free: import torch only inside each test function so the file
itself can be parsed/linted without those deps. Run with:
  python -m pytest tests/models/synthesis/test_laplacian_blend.py -v
(once torch is installed).

These tests validate:
  - laplacian_blend() produces correct output shape
  - Identity blending: mask=1 recovers image_a (interior, not edges)
  - Complement blending: mask=0 recovers image_b (interior, not edges)
  - Mismatched mask spatial size is auto-resized
  - LaplacianBlend nn.Module wrapper works equivalently
  - FPNToRGB decoder: correct output shape (256ch -> 3ch)
  - Boundary artifact documentation: mask=1 does NOT exactly recover
    image_a at borders (known zero-padding artifact, see module docstring)
  - Gaussian/Laplacian pyramid construction produces expected level counts
"""

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def test_laplacian_blend_output_shape():
    """laplacian_blend should return same shape as inputs."""
    import torch
    from models.synthesis.laplacian import laplacian_blend

    B, C, H, W = 1, 3, 64, 64
    image_a = torch.randn(B, C, H, W)
    image_b = torch.randn(B, C, H, W)
    mask = torch.rand(B, 1, H, W)

    result = laplacian_blend(image_a, image_b, mask, num_levels=3)
    assert result.shape == (B, C, H, W), f"Expected {(B, C, H, W)}, got {result.shape}"


def test_laplacian_blend_mask_one_interior():
    """mask=1 should recover image_a in the interior (away from borders)."""
    import torch
    from models.synthesis.laplacian import laplacian_blend

    B, C, H, W = 1, 3, 64, 64
    image_a = torch.randn(B, C, H, W)
    image_b = torch.randn(B, C, H, W)
    mask = torch.ones(B, 1, H, W)

    result = laplacian_blend(image_a, image_b, mask, num_levels=3)

    # Interior check: skip border pixels (30px margin for 3-level pyramid)
    margin = 30
    interior_a = image_a[:, :, margin:-margin, margin:-margin]
    interior_result = result[:, :, margin:-margin, margin:-margin]

    max_diff = (interior_a - interior_result).abs().max().item()
    assert max_diff < 0.05, (
        f"mask=1 interior diff should be near zero, got max_diff={max_diff:.4f}"
    )


def test_laplacian_blend_mask_zero_interior():
    """mask=0 should recover image_b in the interior."""
    import torch
    from models.synthesis.laplacian import laplacian_blend

    B, C, H, W = 1, 3, 64, 64
    image_a = torch.randn(B, C, H, W)
    image_b = torch.randn(B, C, H, W)
    mask = torch.zeros(B, 1, H, W)

    result = laplacian_blend(image_a, image_b, mask, num_levels=3)

    margin = 30
    interior_b = image_b[:, :, margin:-margin, margin:-margin]
    interior_result = result[:, :, margin:-margin, margin:-margin]

    max_diff = (interior_b - interior_result).abs().max().item()
    assert max_diff < 0.05, (
        f"mask=0 interior diff should be near zero, got max_diff={max_diff:.4f}"
    )


def test_laplacian_blend_mask_auto_resize():
    """Mask at different spatial size should be auto-resized to match images."""
    import torch
    from models.synthesis.laplacian import laplacian_blend

    B, C, H, W = 1, 3, 64, 64
    image_a = torch.randn(B, C, H, W)
    image_b = torch.randn(B, C, H, W)
    mask = torch.rand(B, 1, 32, 32)  # half resolution

    result = laplacian_blend(image_a, image_b, mask, num_levels=3)
    assert result.shape == (B, C, H, W), f"Expected {(B, C, H, W)}, got {result.shape}"


def test_laplacian_blend_shape_mismatch_error():
    """Mismatched image_a and image_b shapes should raise ValueError."""
    import torch
    from models.synthesis.laplacian import laplacian_blend

    image_a = torch.randn(1, 3, 64, 64)
    image_b = torch.randn(1, 3, 32, 32)
    mask = torch.rand(1, 1, 64, 64)

    try:
        laplacian_blend(image_a, image_b, mask)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass  # expected


def test_laplacian_blend_module_wrapper():
    """LaplacianBlend nn.Module should produce same results as functional."""
    import torch
    from models.synthesis.laplacian import laplacian_blend, LaplacianBlend

    B, C, H, W = 1, 3, 64, 64
    image_a = torch.randn(B, C, H, W)
    image_b = torch.randn(B, C, H, W)
    mask = torch.rand(B, 1, H, W)

    module = LaplacianBlend(num_levels=3, kernel_size=5, sigma=1.0)
    result_module = module(image_a, image_b, mask)
    result_func = laplacian_blend(image_a, image_b, mask, num_levels=3, kernel_size=5, sigma=1.0)

    max_diff = (result_module - result_func).abs().max().item()
    assert max_diff < 1e-6, (
        f"Module and functional results should match, got max_diff={max_diff}"
    )


def test_gaussian_pyramid_level_count():
    """gaussian_pyramid should produce exactly num_levels levels."""
    import torch
    from models.synthesis.laplacian import gaussian_pyramid, _gaussian_kernel_2d

    x = torch.randn(1, 3, 64, 64)
    kernel = _gaussian_kernel_2d(5, 1.0)

    for num_levels in [2, 3, 4, 5]:
        pyr = gaussian_pyramid(x, num_levels, kernel)
        assert len(pyr) == num_levels, (
            f"Expected {num_levels} levels, got {len(pyr)}"
        )


def test_laplacian_pyramid_level_count():
    """laplacian_pyramid should produce exactly num_levels levels."""
    import torch
    from models.synthesis.laplacian import laplacian_pyramid, _gaussian_kernel_2d

    x = torch.randn(1, 3, 64, 64)
    kernel = _gaussian_kernel_2d(5, 1.0)

    for num_levels in [2, 3, 4, 5]:
        pyr = laplacian_pyramid(x, num_levels, kernel)
        assert len(pyr) == num_levels, (
            f"Expected {num_levels} levels, got {len(pyr)}"
        )


def test_gaussian_pyramid_spatial_halving():
    """Each Gaussian pyramid level should be approximately half the previous."""
    import torch
    from models.synthesis.laplacian import gaussian_pyramid, _gaussian_kernel_2d

    x = torch.randn(1, 3, 64, 64)
    kernel = _gaussian_kernel_2d(5, 1.0)
    pyr = gaussian_pyramid(x, 4, kernel)

    for i in range(1, len(pyr)):
        prev_h, prev_w = pyr[i - 1].shape[-2:]
        curr_h, curr_w = pyr[i].shape[-2:]
        assert curr_h == prev_h // 2, f"Level {i}: expected H={prev_h // 2}, got {curr_h}"
        assert curr_w == prev_w // 2, f"Level {i}: expected W={prev_w // 2}, got {curr_w}"


def test_fpn_to_rgb_output_shape():
    """FPNToRGB should project 256ch to 3ch with same spatial size."""
    import torch
    from models.synthesis.laplacian import FPNToRGB

    decoder = FPNToRGB(in_channels=256, out_channels=3)
    fpn_p1 = torch.randn(1, 256, 64, 64)

    out = decoder(fpn_p1)
    assert out.shape == (1, 3, 64, 64), f"Expected (1, 3, 64, 64), got {out.shape}"


def test_fpn_to_rgb_custom_channels():
    """FPNToRGB should work with non-default channel counts."""
    import torch
    from models.synthesis.laplacian import FPNToRGB

    decoder = FPNToRGB(in_channels=128, out_channels=4)
    x = torch.randn(2, 128, 32, 32)

    out = decoder(x)
    assert out.shape == (2, 4, 32, 32), f"Expected (2, 4, 32, 32), got {out.shape}"


def test_fpn_to_rgb_is_1x1_conv():
    """FPNToRGB's projection should be a 1x1 conv (no spatial change)."""
    from models.synthesis.laplacian import FPNToRGB

    decoder = FPNToRGB(in_channels=256, out_channels=3)
    assert decoder.proj.kernel_size == (1, 1), (
        f"Expected kernel_size=(1,1), got {decoder.proj.kernel_size}"
    )


def test_boundary_artifact_documented():
    """mask=1 should NOT exactly recover image_a at borders (known artifact)."""
    import torch
    from models.synthesis.laplacian import laplacian_blend

    B, C, H, W = 1, 3, 64, 64
    image_a = torch.randn(B, C, H, W)
    image_b = torch.randn(B, C, H, W)
    mask = torch.ones(B, 1, H, W)

    result = laplacian_blend(image_a, image_b, mask, num_levels=5)

    # Full-image diff (including borders) should be non-zero
    full_diff = (image_a - result).abs().max().item()
    assert full_diff > 0.01, (
        "Expected non-zero border artifact with mask=1 and zero-padding, "
        f"but full-image max_diff is only {full_diff:.6f}"
    )


if __name__ == "__main__":
    import traceback

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    skipped = 0
    for test_fn in tests:
        name = test_fn.__name__
        try:
            test_fn()
            print(f"  PASS  {name}")
            passed += 1
        except ImportError as e:
            print(f"  SKIP  {name} ({e})")
            skipped += 1
        except Exception:
            print(f"  FAIL  {name}")
            traceback.print_exc()
            failed += 1

    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    sys.exit(1 if failed else 0)
