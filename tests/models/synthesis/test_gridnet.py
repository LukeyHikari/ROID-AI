"""Structural tests for models/synthesis/gridnet.py (Stage 14).

Framework-free: import torch and torchvision only inside each test
function so the file itself can be parsed/linted without those deps.
Run with: python -m pytest tests/models/synthesis/test_gridnet.py -v
(once torch + torchvision are installed).

These tests validate:
  - GridNet constructs at the option 3 widths (8 = warped RGB pair + 2 hole
    masks; 64/128/192 = both directions of the 32/64/96 feature levels)
  - Output shape is (B, 3, H, W) with rows at full, 1/2 and 1/4 resolution
  - There is no upsample tail
  - DeformConv2dModulated starts as a plain conv and its ROI scaling is floored
  - ROI map threading works when passed, and is optional
"""

import sys
import os

# Ensure the project root is on sys.path so `models.synthesis.gridnet` resolves.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _make_gridnet():
    """Construct a GridNet at the option 3 widths."""
    from models.synthesis.gridnet import GridNet

    return GridNet(in_channels=8, in_channels1=64, in_channels2=128,
                   in_channels3=192, out_channels=3)


def _inputs(H, W, B=1):
    import torch

    return (torch.randn(B, 8, H, W), torch.randn(B, 64, H, W),
            torch.randn(B, 128, (H + 1) // 2, (W + 1) // 2),
            torch.randn(B, 192, (H + 3) // 4, (W + 3) // 4))


def test_gridnet_has_no_upsample_tail():
    net = _make_gridnet()
    assert not hasattr(net, "upsample_tail")


def test_gridnet_forward_output_shape():
    import torch

    net = _make_gridnet().eval()
    with torch.no_grad():
        out = net(*_inputs(64, 64), target_size=(64, 64))
    assert out.shape == (1, 3, 64, 64)


def test_gridnet_forward_with_roi_map():
    import torch

    net = _make_gridnet().eval()
    with torch.no_grad():
        out = net(*_inputs(64, 64), fused_roi_map=torch.rand(1, 1, 64, 64),
                  target_size=(64, 64))
    assert out.shape == (1, 3, 64, 64)


def test_gridnet_forward_without_roi_map():
    import torch

    net = _make_gridnet().eval()
    with torch.no_grad():
        out = net(*_inputs(32, 32), fused_roi_map=None)
    assert out.shape == (1, 3, 32, 32)


def test_gridnet_odd_input_dimensions():
    import torch

    net = _make_gridnet().eval()
    with torch.no_grad():
        out = net(*_inputs(65, 65), target_size=(65, 65))
    assert out.shape == (1, 3, 65, 65)


def test_gridnet_roi_scaling_starts_off_and_is_floored():
    """At init the ROI map barely matters; fully on, it can't drop below the floor."""
    import torch

    net = _make_gridnet().eval()
    x = _inputs(32, 32)
    zero_roi = torch.zeros(1, 1, 32, 32)
    with torch.no_grad():
        plain = net(*x)
        at_init = net(*x, fused_roi_map=zero_roi)
        assert (plain - at_init).abs().max() < 0.05 * plain.abs().max()
        for p in net.parameters():
            if p.dim() == 0:            # roi_gate
                p.fill_(20.0)
        on = net(*x, fused_roi_map=zero_roi)
    assert torch.isfinite(on).all() and on.abs().max() > 0


def test_deform_conv2d_modulated_channels():
    """DeformConv2dModulated should predict 3*k*k offset+mask channels."""
    from models.synthesis.gridnet import DeformConv2dModulated

    kernel_size = 3
    dcn = DeformConv2dModulated(in_channels=32, out_channels=64, kernel_size=kernel_size)

    # offset_mask_predictor output: 3 * k * k channels
    expected_channels = 3 * kernel_size * kernel_size  # = 27
    actual_channels = dcn.offset_mask_predictor.out_channels
    assert actual_channels == expected_channels, (
        f"Expected {expected_channels} offset+mask channels, got {actual_channels}"
    )


def test_deform_conv2d_modulated_zero_init():
    """DeformConv2dModulated starts as a plain conv: zero offsets, mask ~1."""
    import torch
    from models.synthesis.gridnet import DeformConv2dModulated

    dcn = DeformConv2dModulated(in_channels=32, out_channels=64)
    assert torch.all(dcn.offset_mask_predictor.weight == 0)
    bias = dcn.offset_mask_predictor.bias
    assert torch.all(bias[0::3] == 0) and torch.all(bias[1::3] == 0), "offsets start at 0"
    assert torch.all(bias[2::3] == 6.0), "mask starts at sigmoid(6) ~ 0.998"


def test_deform_conv2d_modulated_roi_scaling():
    """ROI map should scale the modulation mask without crashing."""
    import torch
    from models.synthesis.gridnet import DeformConv2dModulated

    dcn = DeformConv2dModulated(in_channels=32, out_channels=64)
    dcn.eval()

    x = torch.randn(1, 32, 16, 16)
    roi = torch.rand(1, 1, 16, 16)

    with torch.no_grad():
        out = dcn(x, roi_map=roi)

    assert out.shape == (1, 64, 16, 16)


def test_deform_conv2d_modulated_roi_resizing():
    """ROI map at different spatial size should be resized internally."""
    import torch
    from models.synthesis.gridnet import DeformConv2dModulated

    dcn = DeformConv2dModulated(in_channels=32, out_channels=64)
    dcn.eval()

    x = torch.randn(1, 32, 16, 16)
    roi = torch.rand(1, 1, 64, 64)  # full-res, larger than feature map

    with torch.no_grad():
        out = dcn(x, roi_map=roi)

    assert out.shape == (1, 64, 16, 16)


def test_upsample_block_dcn_doubles_resolution():
    """UpsampleBlockDCN should double spatial resolution."""
    import torch
    from models.synthesis.gridnet import UpsampleBlockDCN

    block = UpsampleBlockDCN(in_channels=32, out_channels=16)
    block.eval()

    x = torch.randn(1, 32, 8, 8)
    with torch.no_grad():
        out = block(x)

    assert out.shape == (1, 16, 16, 16), f"Expected (1, 16, 16, 16), got {out.shape}"


def test_downsample_block_dcn_halves_resolution():
    """DownsampleBlockDCN should halve spatial resolution."""
    import torch
    from models.synthesis.gridnet import DownsampleBlockDCN

    block = DownsampleBlockDCN(in_channels=32, out_channels=64, stride=2)
    block.eval()

    x = torch.randn(1, 32, 16, 16)
    with torch.no_grad():
        out = block(x)

    assert out.shape == (1, 64, 8, 8), f"Expected (1, 64, 8, 8), got {out.shape}"


if __name__ == "__main__":
    # Allow running directly: python test_gridnet.py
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
