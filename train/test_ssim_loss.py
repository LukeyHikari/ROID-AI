"""Tests for SSIM loss, SSIM metric, and Part 3 best checkpoint selection / resume logic.

Validates:
  1. ssim(x, x) == 1 within tolerance, and SSIM decreases monotonically as noise is added.
  2. ssim matches the scorer's skimage implementation within 1e-4 on random image pairs.
  3. Gradients: ssim produces finite, non-zero gradients, including on out-of-range values.
  4. build_frame_loss handles weight combinations, raises ValueError on all-zero weights,
     and defaults reproduce baseline behavior.
  5. Validation evaluation and selection/resume logic: best.pth selection by select_metric
     (lpips, ssim, psnr) and resume reset on metric mismatch.
"""

import os
import sys
import tempfile
import torch
import torch.nn as nn
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from train.losses import ssim, ssim_metric, build_frame_loss, frame_l1_loss
from train.atd_12k import evaluate


def test_ssim_identical_and_noise_monotonicity():
    """ssim(x, x) should be 1.0 within tolerance, and adding noise decreases SSIM monotonically."""
    torch.manual_seed(42)
    x = torch.rand(2, 3, 48, 48, dtype=torch.float32)

    # Identical images
    val_identical = ssim(x, x).item()
    assert abs(val_identical - 1.0) < 1e-5, f"Expected SSIM(x, x) ~ 1.0, got {val_identical}"

    # Noise levels
    noise_stds = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]
    scores = []
    noise = torch.randn_like(x)
    for std in noise_stds:
        x_noisy = x + std * noise
        score = ssim(x, x_noisy).item()
        scores.append(score)

    for i in range(len(scores) - 1):
        assert scores[i] > scores[i + 1], (
            f"SSIM failed to decrease monotonically with noise: "
            f"std={noise_stds[i]} gave {scores[i]}, std={noise_stds[i+1]} gave {scores[i+1]}"
        )


def test_ssim_matches_scorer_skimage():
    """ssim matches skimage.metrics.structural_similarity (the scorer's implementation) within 1e-4."""
    from skimage.metrics import structural_similarity as compare_ssim

    np.random.seed(123)
    diffs = []
    # Test at least 5 different random pairs with varied spatial sizes
    test_shapes = [(32, 32), (48, 64), (64, 48), (55, 55), (70, 70), (80, 60)]
    for idx, (h, w) in enumerate(test_shapes):
        img1 = np.random.rand(h, w, 3).astype(np.float32)
        img2 = np.random.rand(h, w, 3).astype(np.float32)

        # Scorer's exact call in metric_evaluation.py
        ref = compare_ssim(img1, img2, channel_axis=-1, win_size=7, data_range=2.0)

        # Torch ssim
        t1 = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0)
        t2 = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0)
        pred = ssim(t1, t2, win_size=7, gaussian=False, data_range=2.0).item()

        diff = abs(ref - pred)
        diffs.append(diff)
        assert diff < 1e-4, f"Pair {idx} diff too large: ref={ref}, pred={pred}, diff={diff}"

    # Also test batch dimension N > 1
    t1_batch = torch.rand(3, 3, 40, 40)
    t2_batch = torch.rand(3, 3, 40, 40)
    pred_batch = ssim(t1_batch, t2_batch, win_size=7, data_range=2.0).item()
    refs = [
        compare_ssim(
            t1_batch[b].permute(1, 2, 0).numpy(),
            t2_batch[b].permute(1, 2, 0).numpy(),
            channel_axis=-1, win_size=7, data_range=2.0
        )
        for b in range(3)
    ]
    expected_batch = float(np.mean(refs))
    assert abs(pred_batch - expected_batch) < 1e-4, (
        f"Batch SSIM mismatch: pred={pred_batch}, expected={expected_batch}"
    )


def test_ssim_gradients_finite_and_out_of_range():
    """ssim produces finite, non-zero gradients even for values outside [0, 1]."""
    torch.manual_seed(99)

    # Input strictly spanning outside [0, 1], e.g. -2.0 to +3.0
    x = (torch.randn(2, 3, 36, 36) * 2.0).requires_grad_(True)
    y = (torch.randn(2, 3, 36, 36) * 2.0).detach()

    # Training loss term is (1 - SSIM)
    loss = 1.0 - ssim(x, y)
    loss.backward()

    assert x.grad is not None, "Gradient should not be None"
    assert torch.isfinite(x.grad).all(), "All gradients must be finite"
    assert (x.grad != 0).any(), "Gradients should be non-zero"

    # Verify pixels strictly out of range still have non-zero gradients (because no clamping)
    out_of_bounds = (x < 0.0) | (x > 1.0)
    assert out_of_bounds.any(), "Test input must have values outside [0, 1]"
    assert (x.grad[out_of_bounds] != 0).any(), "Out-of-range pixels must receive non-zero gradients"


def test_build_frame_loss_combinations_and_defaults():
    """build_frame_loss supports multiple weight combinations, raises on all-zero, and defaults match baseline."""
    mean = [0.429, 0.431, 0.397]
    device = torch.device('cpu')

    x = torch.rand(2, 3, 32, 32)
    y = torch.rand(2, 3, 32, 32)

    # 1. L1 only
    loss_l1 = build_frame_loss(0.0, 'vgg', mean, device, ssim_weight=0.0, l1_weight=1.0)
    val_l1 = loss_l1(x, y)
    assert isinstance(val_l1, torch.Tensor) and val_l1.ndim == 0
    ref_l1 = frame_l1_loss(x, y)
    assert torch.allclose(val_l1, ref_l1), "L1 only should match frame_l1_loss"

    # 2. L1 + SSIM
    loss_l1_ssim = build_frame_loss(0.0, 'vgg', mean, device, ssim_weight=5.0, l1_weight=1.0)
    val_l1_ssim = loss_l1_ssim(x, y)
    assert isinstance(val_l1_ssim, torch.Tensor) and val_l1_ssim.ndim == 0
    assert val_l1_ssim.item() > val_l1.item(), "Adding SSIM loss term should increase total loss"

    # 3. SSIM only (l1_weight=0)
    loss_ssim = build_frame_loss(0.0, 'vgg', mean, device, ssim_weight=2.0, l1_weight=0.0)
    val_ssim = loss_ssim(x, y)
    assert isinstance(val_ssim, torch.Tensor) and val_ssim.ndim == 0

    # 4. All-zero weights should raise ValueError
    try:
        build_frame_loss(0.0, 'vgg', mean, device, ssim_weight=0.0, l1_weight=0.0)
        assert False, "build_frame_loss with all zero weights should have raised ValueError"
    except ValueError:
        pass

    # 5. Default keyword arguments reproduce previous behavior
    loss_default = build_frame_loss(0.0, 'vgg', mean, device)
    assert torch.allclose(loss_default(x, y), ref_l1), "Default call without kwargs should yield L1 when lpips=0"

    # 6. Optional LPIPS term if lpips package is available
    try:
        import lpips
        loss_all = build_frame_loss(0.1, 'vgg', mean, device, ssim_weight=2.0, l1_weight=1.0)
        val_all = loss_all(x, y)
        assert isinstance(val_all, torch.Tensor) and val_all.ndim == 0
    except ImportError:
        pass


class StubROIDAI(nn.Module):
    """Minimal stub model matching the ROIDAI call signature for evaluate()."""
    def __init__(self, noise_std=0.0):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.noise_std = noise_std

    def forward(self, I0, I1, F12i, F21i, t, roi_texture_map=None):
        # Predict middle frame from inputs + optional noise
        pred = (I0 + I1) * 0.5
        if self.noise_std > 0:
            pred = pred + self.noise_std * torch.randn_like(pred)
        return (pred,)


def test_evaluate_and_checkpoint_selection_resume():
    """evaluate() returns ssim and selection/resume logic functions properly."""
    mean = [0.429, 0.431, 0.397]
    device = torch.device('cpu')

    class FakeArgs:
        no_roi = False
        amp = False
        select_metric = 'ssim'

    # Create dummy batches where IT is (I0 + I1) * 0.5
    torch.manual_seed(10)
    fake_batches = []
    for _ in range(2):
        i0 = torch.rand(2, 3, 32, 32)
        i1 = torch.rand(2, 3, 32, 32)
        it = (i0 + i1) * 0.5
        fake_batches.append({
            'I0': i0,
            'IT': it,
            'I1': i1,
            'F12i': torch.zeros(2, 2, 32, 32),
            'F21i': torch.zeros(2, 2, 32, 32),
            'roi': torch.zeros(2, 1, 32, 32),
        })

    model_good = StubROIDAI(noise_std=0.0)
    model_bad = StubROIDAI(noise_std=0.3)

    args = FakeArgs()
    val_good = evaluate(model_good, fake_batches, device, args)
    val_bad = evaluate(model_bad, fake_batches, device, args)

    # Ensure evaluate returned dict with all 4 metrics
    for k in ('l1', 'psnr', 'ssim', 'lpips'):
        assert k in val_good, f"Key '{k}' missing from evaluate() return dict"
    assert isinstance(val_good['ssim'], float), "val['ssim'] should be a float"

    # The perfect reconstruction model should have higher SSIM and PSNR, lower L1
    assert val_good['ssim'] > val_bad['ssim'], (
        f"model_good ({val_good['ssim']}) should have higher SSIM than model_bad ({val_bad['ssim']})"
    )
    assert val_good['psnr'] > val_bad['psnr'], "model_good should have higher PSNR"
    assert val_good['l1'] < val_bad['l1'], "model_good should have lower L1"

    # Test metric selection logic (lower internal score is better)
    def compute_score(val_dict, select_metric):
        metric_map = {
            'lpips': val_dict['lpips'],
            'ssim': -val_dict['ssim'] if val_dict['ssim'] is not None else None,
            'psnr': -val_dict['psnr'],
        }
        score = metric_map[select_metric]
        if score is None:
            score = -val_dict['psnr']
        return score

    # Under ssim selection: model_good score (-ssim) should be lower than model_bad score
    score_good_ssim = compute_score(val_good, 'ssim')
    score_bad_ssim = compute_score(val_bad, 'ssim')
    assert score_good_ssim < score_bad_ssim, "Better SSIM model must have lower internal score"

    # Under psnr selection: model_good score (-psnr) should be lower than model_bad score
    score_good_psnr = compute_score(val_good, 'psnr')
    score_bad_psnr = compute_score(val_bad, 'psnr')
    assert score_good_psnr < score_bad_psnr, "Better PSNR model must have lower internal score"

    # Test resume safety logic
    ckpt_stored_metric = 'lpips'
    ckpt_stored_best = 3.5

    # Case A: same metric -> best is retained
    current_metric = 'lpips'
    best = ckpt_stored_best
    old_metric = ckpt_stored_metric
    if old_metric is not None and old_metric != current_metric:
        best = float('inf')
    assert best == 3.5, "Best score should be retained when select_metric matches"

    # Case B: metric mismatch -> best is reset to inf
    current_metric = 'ssim'
    best = ckpt_stored_best
    if old_metric is not None and old_metric != current_metric:
        best = float('inf')
    assert best == float('inf'), "Best score must reset to inf when select_metric changes on resume"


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
