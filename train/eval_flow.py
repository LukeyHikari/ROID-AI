"""
eval_flow.py — Part 1 validation (endpoint error).

``docs/training_pipeline.md`` lists under its open items: "implement with
checkpoint-resume support and validation-metric logging (EPE for Part 1, L1/PSNR
for Parts 2-3) so training can be extended if convergence isn't reached at the
stated step/epoch counts". This is the Part 1 half of that.

The validation sets are the standard ones for the RAFT schedule: FlyingChairs'
own validation split, Sintel clean and final, and KITTI-2015 train (which also
reports the F1-all outlier rate, the KITTI benchmark's headline number).

Everything here runs unaugmented and at native resolution — only the stride-8
padding is applied, and it is cropped back off before the error is measured, so
the numbers are comparable to published ones.

The model is reached through a ``flow_fn`` closure rather than being imported,
so this file does not depend on the RFR's constructor or forward signature:

    flow_fn(image1, image2, roi) -> (N, 2, H, W) final flow prediction

with images float32 in [0, 255] on the target device and ``roi`` a
``(N, 1, H, W)`` map or None.
"""

import numpy as np
import torch
import torch.nn.functional as F

from train.roi_texture import roi_map_from_pair


class InputPadder:
    """Pad to a multiple of 8, then crop the padding back off.

    The FPN level Stage 9 consumes is stride-8, so an input whose height or
    width is not a multiple of 8 produces a feature grid that cannot be mapped
    back to pixels cleanly. Training crops are chosen to be multiples of 8;
    validation runs at native resolution and so has to pad.

    ``mode='kitti'`` pads only at the bottom, because KITTI's sky region is
    unannotated while its road surface — the bottom edge — is not, and
    replicating the bottom row into the pad corrupts the region that is scored.
    """

    def __init__(self, dims, mode='sintel', divisor=8):
        self.ht, self.wd = dims[-2:]
        pad_ht = (((self.ht // divisor) + 1) * divisor - self.ht) % divisor
        pad_wd = (((self.wd // divisor) + 1) * divisor - self.wd) % divisor
        if mode == 'kitti':
            self._pad = [pad_wd // 2, pad_wd - pad_wd // 2, 0, pad_ht]
        else:
            self._pad = [pad_wd // 2, pad_wd - pad_wd // 2,
                         pad_ht // 2, pad_ht - pad_ht // 2]

    def pad(self, *inputs):
        return [F.pad(x, self._pad, mode='replicate') for x in inputs]

    def unpad(self, x):
        ht, wd = x.shape[-2:]
        c = [self._pad[2], ht - self._pad[3], self._pad[0], wd - self._pad[1]]
        return x[..., c[0]:c[1], c[2]:c[3]]


def _to_tensors(img1, img2, device, use_roi=True):
    """PIL/array pair -> ``(1, 3, H, W)`` float32 [0, 255] tensors plus the ROI.

    Part 1 keeps images in [0, 255], as RAFT does; the RFR is responsible for
    ImageNet-normalising internally before its VGG-19 backbone.
    """
    a = np.asarray(img1, dtype=np.uint8)
    b = np.asarray(img2, dtype=np.uint8)
    roi = None
    if use_roi:
        roi = torch.from_numpy(roi_map_from_pair(a, b))[None].to(device)
    t1 = torch.from_numpy(a).permute(2, 0, 1).float()[None].to(device)
    t2 = torch.from_numpy(b).permute(2, 0, 1).float()[None].to(device)
    return t1, t2, roi


@torch.no_grad()
def validate_chairs(flow_fn, root, device='cuda', use_roi=True, max_samples=None):
    """FlyingChairs validation split — mean EPE."""
    from torchvision.datasets import FlyingChairs

    dataset = FlyingChairs(root=root, split='val')
    epe_list = []
    for i in range(len(dataset) if max_samples is None
                   else min(max_samples, len(dataset))):
        img1, img2, flow_gt = dataset[i][:3]
        t1, t2, roi = _to_tensors(img1, img2, device, use_roi)
        padder = InputPadder(t1.shape)
        pred = padder.unpad(flow_fn(*padder.pad(t1, t2), roi))
        gt = torch.from_numpy(np.asarray(flow_gt, dtype=np.float32))[None].to(device)
        epe_list.append(torch.sum((pred - gt) ** 2, dim=1).sqrt().view(-1).cpu())

    epe = torch.cat(epe_list)
    return {'chairs_epe': epe.mean().item()}


@torch.no_grad()
def validate_sintel(flow_fn, root, device='cuda', use_roi=True, max_samples=None):
    """Sintel clean and final — mean EPE and the 1/3/5 px accuracies."""
    from torchvision.datasets import Sintel

    results = {}
    for pass_name in ('clean', 'final'):
        dataset = Sintel(root=root, split='train', pass_name=pass_name)
        n = len(dataset) if max_samples is None else min(max_samples, len(dataset))
        epe_list = []
        for i in range(n):
            img1, img2, flow_gt = dataset[i][:3]
            t1, t2, roi = _to_tensors(img1, img2, device, use_roi)
            padder = InputPadder(t1.shape)
            pred = padder.unpad(flow_fn(*padder.pad(t1, t2), roi))
            gt = torch.from_numpy(np.asarray(flow_gt, dtype=np.float32))[None].to(device)
            epe_list.append(torch.sum((pred - gt) ** 2, dim=1).sqrt().view(-1).cpu())

        epe = torch.cat(epe_list)
        results[f'sintel_{pass_name}_epe'] = epe.mean().item()
        results[f'sintel_{pass_name}_1px'] = (epe < 1).float().mean().item()
        results[f'sintel_{pass_name}_3px'] = (epe < 3).float().mean().item()
        results[f'sintel_{pass_name}_5px'] = (epe < 5).float().mean().item()
    return results


@torch.no_grad()
def validate_kitti(flow_fn, root, device='cuda', use_roi=True, max_samples=None):
    """KITTI-2015 train — mean EPE over valid pixels, and the F1-all rate.

    F1-all counts a pixel as an outlier when its error exceeds 3 px *and* 5% of
    the ground-truth magnitude; the relative term is what stops large true
    displacements from being scored as failures.
    """
    from torchvision.datasets import KittiFlow

    dataset = KittiFlow(root=root, split='train')
    n = len(dataset) if max_samples is None else min(max_samples, len(dataset))
    epe_list, out_list = [], []
    for i in range(n):
        img1, img2, flow_gt, valid_gt = dataset[i]
        t1, t2, roi = _to_tensors(img1, img2, device, use_roi)
        padder = InputPadder(t1.shape, mode='kitti')
        pred = padder.unpad(flow_fn(*padder.pad(t1, t2), roi))[0].cpu()

        gt = torch.from_numpy(np.asarray(flow_gt, dtype=np.float32))
        valid = torch.from_numpy(np.asarray(valid_gt)).float().view(-1) >= 0.5

        epe = torch.sum((pred - gt) ** 2, dim=0).sqrt().view(-1)
        mag = torch.sum(gt ** 2, dim=0).sqrt().view(-1)
        out = ((epe > 3.0) & (epe / mag.clamp_min(1e-6) > 0.05)).float()

        epe_list.append(epe[valid].mean().item())
        out_list.append(out[valid].cpu().numpy())

    return {
        'kitti_epe': float(np.mean(epe_list)),
        'kitti_f1': 100.0 * float(np.mean(np.concatenate(out_list))),
    }


VALIDATORS = {
    'chairs': validate_chairs,
    'sintel': validate_sintel,
    'kitti': validate_kitti,
}
