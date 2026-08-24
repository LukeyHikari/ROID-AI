"""Tests for models/synthesis/flow_scaling.py (Stage 12).

Validates:
  - Temporal scaling: flow * t and flow * (1-t)
  - Spatial scaling: resize + proportional magnitude adjustment
  - No-op when target size matches source size
  - Batch dimension auto-unsqueeze for (2, H, W) inputs
  - Full pyramid scaling produces correct number of levels
  - Flow magnitude scales proportionally to resolution change
  - t=0 and t=1 edge cases
"""

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def test_scale_flow_spatial_output_shape():
    """scale_flow_spatial should produce the target spatial size."""
    import torch
    from models.synthesis.flow_scaling import scale_flow_spatial

    flow = torch.randn(1, 2, 64, 64)
    out = scale_flow_spatial(flow, (32, 32))
    assert out.shape == (1, 2, 32, 32), f"Expected (1, 2, 32, 32), got {out.shape}"


def test_scale_flow_spatial_noop():
    """scale_flow_spatial with same size should return the input unchanged."""
    import torch
    from models.synthesis.flow_scaling import scale_flow_spatial

    flow = torch.randn(1, 2, 64, 64)
    out = scale_flow_spatial(flow, (64, 64))
    assert torch.equal(out, flow), "Same-size scaling should return input unchanged"


def test_scale_flow_spatial_magnitude_x():
    """x-displacement should scale by target_W / source_W."""
    import torch
    from models.synthesis.flow_scaling import scale_flow_spatial

    flow = torch.ones(1, 2, 64, 64)
    out = scale_flow_spatial(flow, (64, 32))  # halve width only

    # x-displacement (channel 0) should be scaled by 32/64 = 0.5
    # y-displacement (channel 1) should stay 1.0 (height unchanged)
    x_mean = out[:, 0].mean().item()
    y_mean = out[:, 1].mean().item()
    assert abs(x_mean - 0.5) < 0.05, f"x should be ~0.5, got {x_mean}"
    assert abs(y_mean - 1.0) < 0.05, f"y should be ~1.0, got {y_mean}"


def test_scale_flow_spatial_magnitude_y():
    """y-displacement should scale by target_H / source_H."""
    import torch
    from models.synthesis.flow_scaling import scale_flow_spatial

    flow = torch.ones(1, 2, 64, 64)
    out = scale_flow_spatial(flow, (32, 64))  # halve height only

    x_mean = out[:, 0].mean().item()
    y_mean = out[:, 1].mean().item()
    assert abs(x_mean - 1.0) < 0.05, f"x should be ~1.0, got {x_mean}"
    assert abs(y_mean - 0.5) < 0.05, f"y should be ~0.5, got {y_mean}"


def test_scale_flow_spatial_magnitude_both():
    """Both channels should scale when resizing to half resolution."""
    import torch
    from models.synthesis.flow_scaling import scale_flow_spatial

    flow = torch.ones(1, 2, 64, 64) * 4.0
    out = scale_flow_spatial(flow, (32, 32))

    x_mean = out[:, 0].mean().item()
    y_mean = out[:, 1].mean().item()
    assert abs(x_mean - 2.0) < 0.1, f"x should be ~2.0, got {x_mean}"
    assert abs(y_mean - 2.0) < 0.1, f"y should be ~2.0, got {y_mean}"


def test_temporal_scaling_midpoint():
    """At t=0.5, both flows should be halved."""
    import torch
    from models.synthesis.flow_scaling import scale_flows_for_pyramid

    flow_01 = torch.ones(1, 2, 64, 64) * 10.0
    flow_10 = torch.ones(1, 2, 64, 64) * 10.0
    sizes = [(64, 64)]

    s01, s10 = scale_flows_for_pyramid(flow_01, flow_10, sizes, t=0.5)

    assert abs(s01[0].mean().item() - 5.0) < 0.01, "flow_0to1 * 0.5 should be 5.0"
    assert abs(s10[0].mean().item() - 5.0) < 0.01, "flow_1to0 * 0.5 should be 5.0"


def test_temporal_scaling_asymmetric():
    """At t=0.3, flow_0to1 *= 0.3, flow_1to0 *= 0.7."""
    import torch
    from models.synthesis.flow_scaling import scale_flows_for_pyramid

    flow_01 = torch.ones(1, 2, 64, 64) * 10.0
    flow_10 = torch.ones(1, 2, 64, 64) * 10.0
    sizes = [(64, 64)]

    s01, s10 = scale_flows_for_pyramid(flow_01, flow_10, sizes, t=0.3)

    assert abs(s01[0].mean().item() - 3.0) < 0.01, "flow_0to1 * 0.3 should be 3.0"
    assert abs(s10[0].mean().item() - 7.0) < 0.01, "flow_1to0 * 0.7 should be 7.0"


def test_temporal_t_zero():
    """At t=0, flow_0to1 should be zero, flow_1to0 should be unchanged."""
    import torch
    from models.synthesis.flow_scaling import scale_flows_for_pyramid

    flow_01 = torch.ones(1, 2, 32, 32) * 10.0
    flow_10 = torch.ones(1, 2, 32, 32) * 10.0
    sizes = [(32, 32)]

    s01, s10 = scale_flows_for_pyramid(flow_01, flow_10, sizes, t=0.0)

    assert s01[0].abs().max().item() < 1e-6, "t=0: flow_0to1 should be zero"
    assert abs(s10[0].mean().item() - 10.0) < 0.01, "t=0: flow_1to0 should be unchanged"


def test_temporal_t_one():
    """At t=1, flow_0to1 should be unchanged, flow_1to0 should be zero."""
    import torch
    from models.synthesis.flow_scaling import scale_flows_for_pyramid

    flow_01 = torch.ones(1, 2, 32, 32) * 10.0
    flow_10 = torch.ones(1, 2, 32, 32) * 10.0
    sizes = [(32, 32)]

    s01, s10 = scale_flows_for_pyramid(flow_01, flow_10, sizes, t=1.0)

    assert abs(s01[0].mean().item() - 10.0) < 0.01, "t=1: flow_0to1 should be unchanged"
    assert s10[0].abs().max().item() < 1e-6, "t=1: flow_1to0 should be zero"


def test_pyramid_level_count():
    """Output should have one entry per pyramid size."""
    import torch
    from models.synthesis.flow_scaling import scale_flows_for_pyramid

    flow_01 = torch.randn(1, 2, 64, 64)
    flow_10 = torch.randn(1, 2, 64, 64)
    sizes = [(64, 64), (32, 32), (16, 16), (8, 8), (4, 4)]

    s01, s10 = scale_flows_for_pyramid(flow_01, flow_10, sizes)

    assert len(s01) == 5, f"Expected 5 levels, got {len(s01)}"
    assert len(s10) == 5, f"Expected 5 levels, got {len(s10)}"


def test_pyramid_output_shapes():
    """Each pyramid level should match the corresponding target size."""
    import torch
    from models.synthesis.flow_scaling import scale_flows_for_pyramid

    flow_01 = torch.randn(1, 2, 64, 64)
    flow_10 = torch.randn(1, 2, 64, 64)
    sizes = [(64, 64), (32, 32), (16, 16), (8, 8), (4, 4)]

    s01, s10 = scale_flows_for_pyramid(flow_01, flow_10, sizes)

    for i, (h, w) in enumerate(sizes):
        assert s01[i].shape == (1, 2, h, w), f"Level {i}: expected (1,2,{h},{w}), got {s01[i].shape}"
        assert s10[i].shape == (1, 2, h, w), f"Level {i}: expected (1,2,{h},{w}), got {s10[i].shape}"


def test_auto_unsqueeze_3d_input():
    """(2, H, W) input should be auto-unsqueezed to (1, 2, H, W)."""
    import torch
    from models.synthesis.flow_scaling import scale_flows_for_pyramid

    flow_01 = torch.randn(2, 64, 64)  # no batch dim
    flow_10 = torch.randn(2, 64, 64)
    sizes = [(64, 64), (32, 32)]

    s01, s10 = scale_flows_for_pyramid(flow_01, flow_10, sizes)

    assert s01[0].shape == (1, 2, 64, 64), f"Expected (1, 2, 64, 64), got {s01[0].shape}"
    assert s01[1].shape == (1, 2, 32, 32), f"Expected (1, 2, 32, 32), got {s01[1].shape}"


def test_combined_temporal_and_spatial():
    """Temporal + spatial scaling should compose correctly."""
    import torch
    from models.synthesis.flow_scaling import scale_flows_for_pyramid

    # flow of 10px at 64x64, scaled to t=0.5 and half-res
    flow_01 = torch.ones(1, 2, 64, 64) * 10.0
    flow_10 = torch.ones(1, 2, 64, 64) * 10.0
    sizes = [(32, 32)]

    s01, _ = scale_flows_for_pyramid(flow_01, flow_10, sizes, t=0.5)

    # temporal: 10 * 0.5 = 5, spatial: 5 * (32/64) = 2.5
    x_mean = s01[0][:, 0].mean().item()
    y_mean = s01[0][:, 1].mean().item()
    assert abs(x_mean - 2.5) < 0.15, f"Expected ~2.5, got {x_mean}"
    assert abs(y_mean - 2.5) < 0.15, f"Expected ~2.5, got {y_mean}"


def test_gradient_flow():
    """Scaling operations should be differentiable."""
    import torch
    from models.synthesis.flow_scaling import scale_flows_for_pyramid

    flow_01 = torch.randn(1, 2, 32, 32, requires_grad=True)
    flow_10 = torch.randn(1, 2, 32, 32, requires_grad=True)
    sizes = [(16, 16)]

    s01, s10 = scale_flows_for_pyramid(flow_01, flow_10, sizes, t=0.5)
    loss = s01[0].sum() + s10[0].sum()
    loss.backward()

    assert flow_01.grad is not None, "flow_01 should have gradients"
    assert flow_10.grad is not None, "flow_10 should have gradients"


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
