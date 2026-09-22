"""
losses.py — losses and metrics for the three training parts.

Part 1 supervises optical flow directly, so it uses RAFT's decaying sequence
loss over all GRU refinement iterations. Parts 2 and 3 supervise the rendered
frame, so they use a single L1 on the final output — ``docs/training_pipeline.md``
is explicit that there is no sequence loss there.

``psnr`` exists because the spec's PENDING item asks for "validation-metric
logging (EPE for Part 1, L1/PSNR for Parts 2-3) so training can be extended if
convergence isn't reached at the stated step/epoch counts".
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


def build_frame_loss(lpips_weight, lpips_net, mean, device):
    """Parts 2-3 loss: L1, plus ``lpips_weight`` x LPIPS when it is above 0.

    LPIPS wants RGB in [-1, 1]; Parts 2-3 hand the model images with ``mean``
    subtracted and std=1, so the mean goes back on before rescaling. The LPIPS
    term runs in float32 even under autocast.
    """
    if lpips_weight <= 0:
        print("  loss: L1")
        return frame_l1_loss
    import lpips as lpips_lib
    net = lpips_lib.LPIPS(net=lpips_net, verbose=False).to(device).eval()
    for p in net.parameters():
        p.requires_grad = False
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)

    def to_lpips(x):
        return ((x.float() + m).clamp(0, 1) * 2) - 1

    def loss_fn(output, gt):
        with torch.autocast('cuda', enabled=False):
            return (frame_l1_loss(output.float(), gt)
                    + lpips_weight * net(to_lpips(output), to_lpips(gt)).mean())

    print(f"  loss: L1 + {lpips_weight} x LPIPS({lpips_net})")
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
