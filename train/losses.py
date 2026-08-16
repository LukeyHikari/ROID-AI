"""
losses.py — sequence loss for FPN RFR (Stage 9) phase-1 training.

RAFT's supervised sequence loss, unchanged from train/raft.py. Every one of the
T iterations is supervised with an exponentially decaying weight.

That structure is required, not stylistic: `FPNRFR.forward_pred` detaches
`coords1` each iteration (verbatim RAFT/AnimeInterp behaviour), so a loss on the
final prediction alone leaves iterations 0..T-2 without a direct gradient on
their flow output, and the iterative refinement never learns to refine.
"""

import torch

MAX_FLOW = 400


def sequence_flow_loss(flow_preds, flow_gt, valid=None, gamma=0.8, max_flow=MAX_FLOW):
    """Loss over the full sequence of flow predictions.

    Parameters
    ----------
    flow_preds : list[torch.Tensor]
        T predictions, ``(N, 2, H, W)`` each — what FPNRFR returns when
        ``args.requires_sq_flow=True`` and the module is in training mode.
    flow_gt : torch.Tensor
        ``(N, 2, H, W)`` ground-truth flow.
    valid : torch.Tensor or None
        ``(N, H, W)`` validity mask. FlyingChairs and FlyingThings3D carry no
        built-in mask (torchvision returns 3-tuples for both), so ``None`` means
        all-valid and the ``max_flow`` cutoff does the filtering — which is what
        RAFT does for those two datasets.
    gamma : float
        Decay. RAFT uses 0.8; later iterations weigh more.
    """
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

    epe = torch.sum((flow_preds[-1] - flow_gt) ** 2, dim=1).sqrt()
    epe = epe.view(-1)[valid.view(-1)]

    metrics = {
        'epe': epe.mean().item(),
        '1px': (epe < 1).float().mean().item(),
        '3px': (epe < 3).float().mean().item(),
        '5px': (epe < 5).float().mean().item(),
    }
    return flow_loss, metrics
