"""Structural tests for models/synthesis/gridnet.py (Stage 14).

Framework-free: import torch and torchvision only inside each test
function so the file itself can be parsed/linted without those deps.
Run with: python -m pytest tests/models/synthesis/test_gridnet.py -v
(once torch + torchvision are installed).

These tests validate:
  - GridNet constructs with the expected FPN-pipeline channel widths
    (6 for warped RGB pair, 512 for each concatenated FPN warp level)
  - forward() accepts the renamed arguments (rgb_warps, warp_p2, etc.)
  - Output shape is (B, 3, H_full, W_full) at full input resolution
    (not p2's resolution) thanks to the DCNv2 upsample tail
  - The upsample tail is a learnable UpsampleBlockDCN, not a plain resize
  - DeformConv2dModulated produces correct offset/mask channel counts
  - ROI map threading works (mask modulation, not crash) when passed
  - ROI map is optional (None accepted without error)
"""

import sys
import os

# Ensure the project root is on sys.path so `models.synthesis.gridnet` resolves.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _make_gridnet():
    """Construct a GridNet with the confirmed FPN-pipeline channel widths."""
    from models.synthesis.gridnet import GridNet

    return GridNet(
        in_channels=6,       # warped RGB pair: 3 + 3
        in_channels1=512,    # concat(warp_0to1[p2], warp_1to0[p2]): 256 + 256
        in_channels2=512,    # concat(warp_0to1[p3], warp_1to0[p3]): 256 + 256
        in_channels3=512,    # concat(warp_0to1[p4], warp_1to0[p4]): 256 + 256
        out_channels=3,      # RGB output
    )


def test_gridnet_construction():
    """GridNet should construct without error with FPN-pipeline channel widths."""
    net = _make_gridnet()
    # Spot-check that the head blocks accepted the channel widths
    assert net.residual_model_head is not None
    assert net.residual_model_head1 is not None
    assert net.residual_model_head2 is not None
    assert net.residual_model_head3 is not None


def test_gridnet_has_upsample_tail():
    """GridNet should have a learnable UpsampleBlockDCN tail (not just bilinear)."""
    from models.synthesis.gridnet import UpsampleBlockDCN

    net = _make_gridnet()
    assert hasattr(net, "upsample_tail"), "GridNet missing upsample_tail attribute"
    assert isinstance(net.upsample_tail, UpsampleBlockDCN), (
        f"upsample_tail should be UpsampleBlockDCN, got {type(net.upsample_tail)}"
    )


def test_gridnet_forward_output_shape():
    """forward() should produce (B, 3, H_full, W_full) at full input resolution."""
    import torch

    net = _make_gridnet()
    net.eval()

    B = 1
    # Simulate p2 = 1/2 input res: if input is 64x64, p2 is 32x32
    H_full, W_full = 64, 64
    H_p2, W_p2 = 32, 32
    H_p3, W_p3 = 16, 16
    H_p4, W_p4 = 8, 8

    rgb_warps = torch.randn(B, 6, H_p2, W_p2)
    warp_p2 = torch.randn(B, 512, H_p2, W_p2)
    warp_p3 = torch.randn(B, 512, H_p3, W_p3)
    warp_p4 = torch.randn(B, 512, H_p4, W_p4)

    with torch.no_grad():
        out = net(rgb_warps, warp_p2, warp_p3, warp_p4, target_size=(H_full, W_full))

    assert out.shape == (B, 3, H_full, W_full), (
        f"Expected (1, 3, {H_full}, {W_full}), got {out.shape}"
    )


def test_gridnet_forward_without_target_size():
    """forward() without target_size should still work (2x upsample from p2 res)."""
    import torch

    net = _make_gridnet()
    net.eval()

    B = 1
    H_p2, W_p2 = 32, 32
    H_p3, W_p3 = 16, 16
    H_p4, W_p4 = 8, 8

    rgb_warps = torch.randn(B, 6, H_p2, W_p2)
    warp_p2 = torch.randn(B, 512, H_p2, W_p2)
    warp_p3 = torch.randn(B, 512, H_p3, W_p3)
    warp_p4 = torch.randn(B, 512, H_p4, W_p4)

    with torch.no_grad():
        out = net(rgb_warps, warp_p2, warp_p3, warp_p4)

    # Without target_size, upsample_tail does 2x: 32 -> 64
    assert out.shape == (B, 3, H_p2 * 2, W_p2 * 2), (
        f"Expected (1, 3, 64, 64), got {out.shape}"
    )


def test_gridnet_forward_with_roi_map():
    """forward() should accept fused_roi_map and thread it through DCNv2 masks."""
    import torch

    net = _make_gridnet()
    net.eval()

    B = 1
    H_full, W_full = 64, 64
    H_p2, W_p2 = 32, 32
    H_p3, W_p3 = 16, 16
    H_p4, W_p4 = 8, 8

    rgb_warps = torch.randn(B, 6, H_p2, W_p2)
    warp_p2 = torch.randn(B, 512, H_p2, W_p2)
    warp_p3 = torch.randn(B, 512, H_p3, W_p3)
    warp_p4 = torch.randn(B, 512, H_p4, W_p4)
    roi_map = torch.rand(B, 1, H_full, W_full)  # at full resolution

    with torch.no_grad():
        out = net(
            rgb_warps, warp_p2, warp_p3, warp_p4,
            fused_roi_map=roi_map,
            target_size=(H_full, W_full),
        )

    assert out.shape == (B, 3, H_full, W_full), (
        f"Expected (1, 3, {H_full}, {W_full}), got {out.shape}"
    )


def test_gridnet_forward_without_roi_map():
    """forward() with fused_roi_map=None should work (ROI map is optional)."""
    import torch

    net = _make_gridnet()
    net.eval()

    B = 1
    H_p2, W_p2 = 32, 32
    H_p3, W_p3 = 16, 16
    H_p4, W_p4 = 8, 8

    rgb_warps = torch.randn(B, 6, H_p2, W_p2)
    warp_p2 = torch.randn(B, 512, H_p2, W_p2)
    warp_p3 = torch.randn(B, 512, H_p3, W_p3)
    warp_p4 = torch.randn(B, 512, H_p4, W_p4)

    with torch.no_grad():
        out = net(rgb_warps, warp_p2, warp_p3, warp_p4, fused_roi_map=None)

    assert out.shape[0] == B
    assert out.shape[1] == 3


def test_gridnet_odd_input_dimensions():
    """forward() with odd input dimensions should handle the bilinear correction."""
    import torch

    net = _make_gridnet()
    net.eval()

    B = 1
    # Odd full resolution: 65x65 -> p2 would be ~33x33
    H_full, W_full = 65, 65
    H_p2, W_p2 = 33, 33
    H_p3, W_p3 = 17, 17
    H_p4, W_p4 = 9, 9

    rgb_warps = torch.randn(B, 6, H_p2, W_p2)
    warp_p2 = torch.randn(B, 512, H_p2, W_p2)
    warp_p3 = torch.randn(B, 512, H_p3, W_p3)
    warp_p4 = torch.randn(B, 512, H_p4, W_p4)

    with torch.no_grad():
        out = net(rgb_warps, warp_p2, warp_p3, warp_p4, target_size=(H_full, W_full))

    assert out.shape == (B, 3, H_full, W_full), (
        f"Expected (1, 3, {H_full}, {W_full}), got {out.shape}"
    )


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
    """DeformConv2dModulated's offset/mask predictor should be zero-initialized."""
    import torch
    from models.synthesis.gridnet import DeformConv2dModulated

    dcn = DeformConv2dModulated(in_channels=32, out_channels=64)
    assert torch.all(dcn.offset_mask_predictor.weight == 0), (
        "offset_mask_predictor weight should be zero-initialized"
    )
    assert torch.all(dcn.offset_mask_predictor.bias == 0), (
        "offset_mask_predictor bias should be zero-initialized"
    )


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
