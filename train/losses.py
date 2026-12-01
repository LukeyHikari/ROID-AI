"""
losses.py — losses and metrics for the three training parts.

Part 1 supervises optical flow directly, so it uses RAFT's decaying sequence
loss over all GRU refinement iterations. Parts 2 and 3 supervise the rendered
frame, so they use a single L1 on the final output — ``docs/training_pipeline.md``
is explicit that there is no sequence loss there.

``psnr`` exists because the spec's PENDING item asks for "validation-metric
logging (EPE for Part 1, L1/PSNR for Parts 2-3) so training can be extended if
convergence isn't reached at the stated step/epoch counts".

``ssim`` is a differentiable torch implementation of SSIM that matches the
scorer's ``skimage.metrics.structural_similarity`` call: uniform 7x7 window,
``data_range=2.0``, ``use_sample_covariance=True``, multichannel (per-channel
then averaged). ``build_frame_loss`` accepts optional ``ssim_weight`` and
``l1_weight`` to compose: ``l1_weight * L1 + ssim_weight * (1 - SSIM) +
lpips_weight * LPIPS``.
"""


import torch
import torch.nn.functional as F

# Displacements above this are excluded from the loss — RAFT's cutoff. Real
# annotation at 400+ px is rare enough that it is almost always noise, and it
# dominates the gradient when it is not.
MAX_FLOW = 400


def sequence_flow_loss(flow_preds, flow_gt, valid=None, gamma=0.8,
                       max_flow=MAX_FLOW):
    """L1 over every refinement iteration, exponentially weighted toward the last.

    Part 1's spec: "sequence loss across all refinement iters, exponential
    weighting", with gamma 0.8 for Stages A and B and 0.85 for Stage C.

    Supervising every iteration is structural, not cosmetic. RFR detaches the
    coordinate grid between iterations, so a loss on the final prediction alone
    leaves iterations 0..T-2 with no gradient on their own flow output and the
    refinement never learns to refine.

    Parameters
    ----------
    flow_preds : list[torch.Tensor]
        ``T`` predictions, ``(N, 2, H, W)`` each, earliest first.
    flow_gt : torch.Tensor
        ``(N, 2, H, W)`` ground truth.
    valid : torch.Tensor or None
        ``(N, H, W)`` validity mask. Chairs, Things3D and Sintel carry no mask,
        so None means all-valid and ``max_flow`` does the filtering — RAFT's
        behaviour for those. KITTI and HD1K do carry one.
    gamma : float
        Decay base; later iterations weigh more.

    Returns
    -------
    (torch.Tensor, dict)
        Scalar loss, and ``{'epe', '1px', '3px', '5px'}`` computed on the final
        prediction.
    """
    if not isinstance(flow_preds, (list, tuple)):
        raise TypeError(
            "sequence_flow_loss needs the full list of per-iteration "
            "predictions. A single tensor means the RFR returned only its final "
            "flow — set args.requires_sq_flow=True."
        )

    n_predictions = len(flow_preds)
    flow_loss = 0.0

    mag = torch.sum(flow_gt ** 2, dim=1).sqrt()
    if valid is None:
        valid = torch.ones_like(mag)
    valid = (valid >= 0.5) & (mag < max_flow)

    for i in range(n_predictions):
        i_weight = gamma ** (n_predictions - i - 1)
        i_loss = (flow_preds[i] - flow_gt).abs()
        flow_loss = flow_loss + i_weight * (valid[:, None] * i_loss).mean()

    with torch.no_grad():
        epe = torch.sum((flow_preds[-1] - flow_gt) ** 2, dim=1).sqrt()
        epe = epe.view(-1)[valid.view(-1)]
        metrics = {
            'epe': epe.mean().item(),
            '1px': (epe < 1).float().mean().item(),
            '3px': (epe < 3).float().mean().item(),
            '5px': (epe < 5).float().mean().item(),
        }
    return flow_loss, metrics


def frame_l1_loss(output, gt):
    """Single L1 on the synthesised frame — Parts 2 and 3.

    ``F.l1_loss(output[0], I_t)`` in the spec; callers pass ``output[0]``.
    """
    return F.l1_loss(output, gt)


def ssim(x, y, win_size=7, gaussian=False, sigma=1.5, data_range=2.0):
    """Differentiable SSIM matching the scorer's ``skimage`` configuration.

    Mirrors ``metric_evaluation.py``'s call::

        compare_ssim(estimated, gt, channel_axis=-1, win_size=7, data_range=2.0)

    which uses ``skimage.metrics.structural_similarity`` with:

    - **Uniform 7×7 window** (``gaussian_weights`` defaults to False in skimage).
    - ``data_range=2.0`` — a legacy choice from AnimeInterp; the images are
      [0, 1] but the constants ``C1``/``C2`` are scaled by the square of this.
    - ``use_sample_covariance=True`` (skimage default) — covariances are divided
      by ``NP - 1`` (Bessel's correction), where ``NP = win_size ** 2 = 49``.
    - Per-channel SSIM averaged over channels (``channel_axis=-1``).
    - **Valid convolution** (no padding), matching skimage's border cropping
      behavior: only pixels whose full window lies inside the image contribute.

    Parameters
    ----------
    x, y : torch.Tensor
        ``(N, C, H, W)`` float32. NOT clamped inside this function so that
        gradients are non-zero for out-of-range values during training.
    win_size : int
        Side length of the square averaging window.
    gaussian : bool
        If True, use a Gaussian window with standard deviation ``sigma``;
        otherwise a uniform window. The scorer uses uniform.
    sigma : float
        Standard deviation when ``gaussian=True``.
    data_range : float
        Peak-to-peak range of the signal. The scorer passes 2.0.

    Returns
    -------
    torch.Tensor
        Scalar mean SSIM over batch and channels.
    """
    C = x.shape[1]  # channels
    NP = win_size * win_size

    # --- build the averaging kernel ---
    if gaussian:
        coords = torch.arange(win_size, dtype=x.dtype, device=x.device) - (win_size - 1) / 2
        g = torch.exp(-0.5 * (coords / sigma) ** 2)
        w = g.unsqueeze(1) * g.unsqueeze(0)
        w = w / w.sum()
    else:
        w = torch.ones(win_size, win_size, dtype=x.dtype, device=x.device) / NP

    # (C, 1, win_size, win_size) — depthwise conv, one filter per channel
    kernel = w.unsqueeze(0).unsqueeze(0).expand(C, -1, -1, -1)

    # --- "valid" convolution: no padding => output is cropped ---
    mu_x = F.conv2d(x, kernel, groups=C)
    mu_y = F.conv2d(y, kernel, groups=C)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    # E[X^2], E[Y^2], E[XY] over the window
    sigma_x_sq = F.conv2d(x * x, kernel, groups=C) - mu_x_sq
    sigma_y_sq = F.conv2d(y * y, kernel, groups=C) - mu_y_sq
    sigma_xy = F.conv2d(x * y, kernel, groups=C) - mu_xy

    # skimage's use_sample_covariance=True (default): multiply by NP/(NP-1).
    # The means were computed with 1/NP already, so the population variance is
    # E[X^2] - mu^2.  The sample variance is NP/(NP-1) times that.
    if not gaussian:
        cov_norm = NP / (NP - 1)
        sigma_x_sq = sigma_x_sq * cov_norm
        sigma_y_sq = sigma_y_sq * cov_norm
        sigma_xy = sigma_xy * cov_norm

    K1, K2 = 0.01, 0.03
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    num = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    den = (mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2)
    ssim_map = num / den

    return ssim_map.mean()


def ssim_metric(output, gt, mean):
    """Validation SSIM: add the mean back, clamp to [0, 1], return a Python float.

    Uses the same ``ssim`` function as training so the validation number is
    directly comparable to the loss. Clamping is safe here because no gradient
    flows through validation.

    Parameters
    ----------
    output, gt : torch.Tensor
        ``(N, C, H, W)`` mean-subtracted images.
    mean : list[float]
        Per-channel mean that was subtracted from the images.

    Returns
    -------
    float
        Batch-mean SSIM.
    """
    with torch.no_grad():
        m = torch.tensor(mean, device=output.device).view(1, 3, 1, 1)
        a = (output.float() + m).clamp(0, 1)
        b = (gt.float() + m).clamp(0, 1)
        return ssim(a, b).item()


def build_frame_loss(lpips_weight, lpips_net, mean, device, *,
                     ssim_weight=0.0, l1_weight=1.0):
    """Parts 2-3 loss: configurable combination of L1, SSIM and LPIPS.

    ``total = l1_weight * L1 + ssim_weight * (1 - SSIM) + lpips_weight * LPIPS``

    Each term is included only when its weight is above 0.  The whole loss runs
    in float32 even under autocast (SSIM variance terms and LPIPS are not safe
    in bfloat16).

    LPIPS wants RGB in [-1, 1]; Parts 2-3 hand the model images with ``mean``
    subtracted and std=1, so the mean goes back on before rescaling. The LPIPS
    term clamps to [0, 1] before rescaling. The SSIM term does NOT clamp,
    because clamping zeroes the gradient on out-of-range pixels.
    """
    if l1_weight <= 0 and ssim_weight <= 0 and lpips_weight <= 0:
        raise ValueError(
            "all loss weights are 0 — at least one of l1_weight, "
            "ssim_weight, lpips_weight must be positive")

    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    use_lpips = lpips_weight > 0
    use_ssim = ssim_weight > 0
    use_l1 = l1_weight > 0

    # --- optional LPIPS network ---
    net = None
    if use_lpips:
        import lpips as lpips_lib
        net = lpips_lib.LPIPS(net=lpips_net, verbose=False).to(device).eval()
        for p in net.parameters():
            p.requires_grad = False

    def to_lpips(x):
        return ((x.float() + m).clamp(0, 1) * 2) - 1

    def to_ssim(x):
        # Add mean back but do NOT clamp: clamping zeroes the gradient on
        # out-of-range pixels.
        return x.float() + m

    def loss_fn(output, gt):
        with torch.autocast('cuda', enabled=False):
            out_f = output.float()
            gt_f = gt.float() if gt.dtype != torch.float32 else gt
            total = 0.0
            if use_l1:
                total = total + l1_weight * frame_l1_loss(out_f, gt_f)
            if use_ssim:
                total = total + ssim_weight * (1 - ssim(to_ssim(out_f),
                                                        to_ssim(gt_f)))
            if use_lpips:
                total = total + lpips_weight * net(to_lpips(out_f),
                                                   to_lpips(gt_f)).mean()
            return total

    # --- report the active composition ---
    parts = []
    if use_l1:
        parts.append('L1' if l1_weight == 1.0 else f'{l1_weight} x L1')
    if use_ssim:
        parts.append(f'{ssim_weight} x (1 - SSIM)')
    if use_lpips:
        parts.append(f'{lpips_weight} x LPIPS({lpips_net})')
    print(f"  loss: {' + '.join(parts)}")
    return loss_fn


def psnr(output, gt, data_range=1.0):
    """PSNR in dB, averaged over the batch.

    ``data_range`` is the peak-to-peak range of the *un-normalised* signal. Parts
    2 and 3 subtract a per-channel mean but leave ``std=[1, 1, 1]``, so images
    stay on a unit-width scale and ``data_range=1.0`` is correct — subtracting a
    constant shifts the signal without changing its range.
    """
    with torch.no_grad():
        mse = F.mse_loss(output, gt, reduction='none')
        mse = mse.flatten(1).mean(dim=1).clamp_min(1e-12)
        return (10.0 * torch.log10(data_range ** 2 / mse)).mean().item()
