import os
# Must be set BEFORE numpy/cv2/torch (or anything importing them) is loaded.
# Without this, each of the N worker processes in the Phase 1 Pool can have
# its own internal OpenCV/BLAS thread pool spin up (often matching full
# logical core count), causing N processes x N internal threads to compete
# for the same physical cores — oversubscription that makes parallel Phase 1
# slower than it should be instead of scaling cleanly with --num_workers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from .shared_vgg import createSharedVGG19
from .fpn_connector import FPN
from . import super_pixel_pooling as spp
from . import color_segmentation as cs
from . import color_matching as cm
from . import coarse_flow as cf

import sys
import time
import argparse
import multiprocessing  # for parallelizing the CPU-bound segmentation step

import torch
import torchvision.transforms as transforms
import cv2
import numpy as np

cv2.setNumThreads(1)  # same reasoning as the env vars above, for OpenCV specifically


def run_sgm(img0_bgr, img1_bgr, tar_size=(960, 540), rank_sum_thr=10, compute_fpn=False, use_gpu=True,
            shared_vgg19=None, fpn=None, toTensor=None, normalize=None,
            precomputed_seg=None):
    # precomputed_seg: optional (img0_rs, img1_rs, label_map0, label_map1) tuple.
    # If provided (e.g. produced ahead of time by a multiprocessing.Pool over
    # the CPU-bound segmentation step), the resize + segmentation block below
    # is skipped entirely instead of being redone here.
    if shared_vgg19 is None:
        shared_vgg19 = createSharedVGG19()
        if use_gpu:
            shared_vgg19 = shared_vgg19.cuda()
        shared_vgg19.eval()

    if fpn is None:
        fpn = FPN(out_channels=256)
        if use_gpu:
            fpn = fpn.cuda()
        fpn.eval()

    if toTensor is None:
        toTensor = transforms.ToTensor()

    if normalize is None:
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                          std=[0.229, 0.224, 0.225])

    if precomputed_seg is not None:
        # ── Resize + segmentation already done (parallel phase) ─────────
        img0_rs, img1_rs, label_map0, label_map1 = precomputed_seg
    else:
        # ── Resize ────────────────────────────────────────────────────────
        img0_rs = cv2.resize(img0_bgr, tar_size)
        img1_rs = cv2.resize(img1_bgr, tar_size)

        # ── Color piece segmentation ─────────────────────────────────────
        frame0_contour = cs.get_contour(img0_rs, 2, 20, [10, 10, 10]).astype(np.uint8)
        frame1_contour = cs.get_contour(img1_rs, 2, 20, [10, 10, 10]).astype(np.uint8)

        _, binMap0 = cv2.threshold(frame0_contour, 220, 255, cv2.THRESH_BINARY)
        _, binMap1 = cv2.threshold(frame1_contour, 220, 255, cv2.THRESH_BINARY)

        label_map0 = cs.squeeze_label_map(cs.trapped_ball_processed(binMap0, img0_rs))
        label_map1 = cs.squeeze_label_map(cs.trapped_ball_processed(binMap1, img1_rs))

    # ── VGG19 feature extraction (shared weights, single instance) ──────────
    frame0_rgb = cv2.cvtColor(img0_rs, cv2.COLOR_BGR2RGB)
    frame1_rgb = cv2.cvtColor(img1_rs, cv2.COLOR_BGR2RGB)

    frame0_t = normalize(toTensor((frame0_rgb / 255.).astype(np.float32))).unsqueeze(0)
    frame1_t = normalize(toTensor((frame1_rgb / 255.).astype(np.float32))).unsqueeze(0)

    if use_gpu:
        frame0_t = frame0_t.cuda()
        frame1_t = frame1_t.cuda()

    with torch.no_grad():
        featx1_0, featx2_0, featx4_0, featx8_0, featx16_0 = shared_vgg19(frame0_t)
        featx1_1, featx2_1, featx4_1, featx8_1, featx16_1 = shared_vgg19(frame1_t)

        vgg_features_0 = [featx1_0, featx2_0, featx4_0, featx8_0, featx16_0]
        vgg_features_1 = [featx1_1, featx2_1, featx4_1, featx8_1, featx16_1]

        # ── FPN Connection (all 5 levels; SGM below only uses the first 4) ──
        if compute_fpn:
            fpn_features_0 = fpn(vgg_features_0)
            fpn_features_1 = fpn(vgg_features_1)

    # ── Superpixel pooling ────────────────────────────────────────────────
    t_start = time.time()
    lm0_x2 = label_map0[1::2, 1::2]
    lm0_x4 = lm0_x2[1::2, 1::2]
    lm0_x8 = lm0_x4[1::2, 1::2]
    lm1_x2 = label_map1[1::2, 1::2]
    lm1_x4 = lm1_x2[1::2, 1::2]
    lm1_x8 = lm1_x4[1::2, 1::2]

    with torch.no_grad():
        feat_pool0 = torch.cat([
            spp.superpixel_pooling(featx1_0[0], label_map0, use_gpu),
            spp.superpixel_pooling(featx2_0[0], lm0_x2, use_gpu),
            spp.superpixel_pooling(featx4_0[0], lm0_x4, use_gpu),
            spp.superpixel_pooling(featx8_0[0], lm0_x8, use_gpu),
        ], dim=0)

        feat_pool1 = torch.cat([
            spp.superpixel_pooling(featx1_1[0], label_map1, use_gpu),
            spp.superpixel_pooling(featx2_1[0], lm1_x2, use_gpu),
            spp.superpixel_pooling(featx4_1[0], lm1_x4, use_gpu),
            spp.superpixel_pooling(featx8_1[0], lm1_x8, use_gpu),
        ], dim=0)

    # ── Color piece matching ──────────────────────────────────────────────
    affinity_metric0, affinity_metric1 = cm.get_affinity_metric(feat_pool0, feat_pool1)
    centroid0_X, centroid0_Y, centroid1_X, centroid1_Y = cm.get_centroids(
        label_map0, label_map1, use_gpu)
    superpixel_count0 = spp.superpixel_count(label_map0)
    superpixel_count1 = spp.superpixel_count(label_map1)

    matching_degree_matrix = cm.get_matching_degree_matrix(
        label_map0, label_map1,
        affinity_metric0, affinity_metric1,
        centroid0_X, centroid0_Y, centroid1_X, centroid1_Y,
        superpixel_count0, superpixel_count1
    )

    meta = cm.get_directional_map_metadata(matching_degree_matrix)
    piece_rank_0to1, matching_direction_0to1, sorted_corrmap0 = meta[:3]
    piece_rank_1to0, matching_direction_1to0, sorted_corrmap1 = meta[3:]

    # ── Coarse flow ─────────────────────────────────────────────────────
    t_start = time.time()
    coarse_flow_0to1, _ = cf.get_coarse_flow(
        label_map0, label_map1, img0_rs, img1_rs,
        piece_rank_0to1, matching_direction_0to1, sorted_corrmap0,
        centroid0_X, centroid0_Y, centroid1_X, centroid1_Y,
        rank_sum_thr=rank_sum_thr, use_gpu=use_gpu
    )
    coarse_flow_1to0, _ = cf.get_coarse_flow(
        label_map1, label_map0, img1_rs, img0_rs,
        piece_rank_1to0, matching_direction_1to0, sorted_corrmap1.transpose(1, 0),
        centroid1_X, centroid1_Y, centroid0_X, centroid0_Y,
        rank_sum_thr=rank_sum_thr, use_gpu=use_gpu
    )
    if compute_fpn:
        return coarse_flow_0to1, coarse_flow_1to0, fpn_features_0, fpn_features_1
    return coarse_flow_0to1, coarse_flow_1to0, None, None


def _to_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _segment_triplet_worker(args):
    """
    Runs ONLY the CPU-bound resize + trapped-ball segmentation for one
    triplet — no GPU work at all. Meant to be dispatched across processes
    via multiprocessing.Pool, so each worker can run on its own CPU core
    concurrently. Returns (folder, img0_rs, img1_rs, label_map0, label_map1)
    on success, or (folder, None, None, None, None, error_str) on failure
    so the failure can be logged and skipped without crashing the pool.
    """
    folder, triplet_in, tar_size = args
    try:
        t_seg_start = time.time()

        img0_bgr, img1_bgr = _load_triplet_frames(triplet_in)
        img0_rs = cv2.resize(img0_bgr, tar_size)
        img1_rs = cv2.resize(img1_bgr, tar_size)

        frame0_contour = cs.get_contour(img0_rs, 2, 20, [10, 10, 10]).astype(np.uint8)
        frame1_contour = cs.get_contour(img1_rs, 2, 20, [10, 10, 10]).astype(np.uint8)

        _, binMap0 = cv2.threshold(frame0_contour, 220, 255, cv2.THRESH_BINARY)
        _, binMap1 = cv2.threshold(frame1_contour, 220, 255, cv2.THRESH_BINARY)

        label_map0 = cs.squeeze_label_map(cs.trapped_ball_processed(binMap0, img0_rs))
        label_map1 = cs.squeeze_label_map(cs.trapped_ball_processed(binMap1, img1_rs))

        # seg_time = time.time() - t_seg_start
        # print(f"   [{folder}] segmentation took {seg_time:.1f}s "
        #       f"(pieces: {len(np.unique(label_map0))}, {len(np.unique(label_map1))})")

        return (folder, img0_rs, img1_rs, label_map0, label_map1, None)
    except Exception as e:
        return (folder, None, None, None, None, str(e))


def _load_triplet_frames(triplet_folder):
    """Loads the first and last frame of a triplet folder (I0, I1 — the
    interpolation endpoints; the middle frame is GT, not SGM/FPN input)."""
    frame_names = sorted(os.listdir(triplet_folder))
    img0 = cv2.imread(os.path.join(triplet_folder, frame_names[0]))
    img1 = cv2.imread(os.path.join(triplet_folder, frame_names[-1]))
    if img0 is None or img1 is None:
        raise FileNotFoundError(f"Could not read frames in {triplet_folder}")
    return img0, img1


if __name__ == "__main__":
    # ------------------------------------------------------------------ #
    # Dataset precompute mode: loops over an ATD-12K split (train_10k or
    # test_2k_540p), runs run_sgm() on every triplet, and saves:
    #   <output_root>/<triplet_id>/sgm_flow13.npy
    #   <output_root>/<triplet_id>/sgm_flow31.npy
    #   <output_root>/<triplet_id>/fpn_1.npz   (keys: p1..p5)
    #   <output_root>/<triplet_id>/fpn_2.npz   (keys: p1..p5)
    #
    # Resolution fixed at 960x540 (paper's fine-tuning stage). No cropping,
    # flipping, or triplet-order reversal here — those are training-time
    # dataloader augmentations applied on top of this output, not baked in.
    # Same script/behavior for train and test splits; existing output is
    # overwritten on rerun.
    #
    # Usage (run from inside models/sw_sgm/, where this file and its
    # sibling modules — shared_vgg.py, fpn_connector.py, etc. — live):
    #
    #   cd models/sw_sgm
    #
    #   python sgm.py ../../datasets/ATD-12K/test_2k_540p ../../datasets/ATD-12K/test_2k_sgmfpn_pre_calc --use_gpu
    #   python sgm.py ../../datasets/ATD-12K/train_10k ../../datasets/ATD-12K/train_10k_sgmfpn_pre_calc --use_gpu
    # ------------------------------------------------------------------ #

    parser = argparse.ArgumentParser()
    parser.add_argument("input_root")
    parser.add_argument("output_root")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=None)
    parser.add_argument("--height", type=int, default=960,
                         help="passed as tar_size[0] -> cv2.resize width slot")
    parser.add_argument("--width", type=int, default=540,
                         help="passed as tar_size[1] -> cv2.resize height slot")
    parser.add_argument("--rank_sum_thr", type=int, default=10)
    parser.add_argument("--compute_fpn", action="store_true", help="if set, enables FPN computation and saves the FPN features to disk; otherwise, only SGM flow is computed")
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--num_workers", type=int, default=os.cpu_count(),
                         help="processes used for the parallel CPU-bound segmentation phase")
    args = parser.parse_args()

    tar_size = (args.height, args.width)  # cv2.resize expects (width, height)
    use_gpu = args.use_gpu

    if not os.path.exists(args.output_root):
        os.makedirs(args.output_root)

    print(f"use gpu: {use_gpu}")
    print(f"target size (w,h) passed to cv2.resize: {tar_size}")
    sys.stdout.flush()

    # Build models ONCE, reused for every triplet in the loop.
    shared_vgg19 = createSharedVGG19()
    fpn = FPN(out_channels=256)
    shared_vgg19.eval()
    fpn.eval()
    if use_gpu:
        shared_vgg19 = shared_vgg19.cuda()
        fpn = fpn.cuda()

    toTensor = transforms.ToTensor()
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225])

    folder_list = sorted(os.listdir(args.input_root))
    end_idx = len(folder_list) if args.end_idx is None else args.end_idx
    total = end_idx - args.start_idx
    t_start = time.time()

    # ── Phase 1: parallel segmentation (CPU-bound, no GPU involved) ────────
    # Dispatches resize + trapped-ball segmentation for every triplet in
    # this run's range across multiple processes at once, since this step
    # doesn't touch the GPU and was the dominant cost per triplet. Results
    # are collected into a dict before the GPU phase runs, so the GPU never
    # has multiple triplets' worth of work thrown at it concurrently
    # (avoids the VRAM contention/OOM risk that would come from also
    # parallelizing the GPU-bound steps).
    valid_folders = [f for f in folder_list[args.start_idx:end_idx]
                      if os.path.isdir(os.path.join(args.input_root, f))]
    worker_args = [(f, os.path.join(args.input_root, f), tar_size) for f in valid_folders]
    num_workers = min(args.num_workers, len(worker_args))
    print(f"-- Phase 1: segmenting {len(worker_args)} triplets across {num_workers} workers")
    sys.stdout.flush()

    seg_results = {}
    with multiprocessing.Pool(processes=num_workers) as pool:
        for folder, img0_rs, img1_rs, label_map0, label_map1, err in pool.imap(_segment_triplet_worker, worker_args):
            if err is not None:
                print(f"   !! segmentation FAILED on {folder}: {err}")
            seg_results[folder] = (img0_rs, img1_rs, label_map0, label_map1, err)

    print(f"-- Phase 1 done in {time.time() - t_start:.1f}s. Starting Phase 2 (GPU).")
    sys.stdout.flush()

    # ── Phase 2: sequential GPU phase, reusing Phase 1's segmentation ──────
    for i, folder in enumerate(valid_folders):
        idx = i + args.start_idx
        triplet_in = os.path.join(args.input_root, folder)
        triplet_out = os.path.join(args.output_root, folder)

        os.makedirs(triplet_out, exist_ok=True)

        print(f"-- [{idx}/{end_idx - 1}] {folder}")
        sys.stdout.flush()

        img0_rs, img1_rs, label_map0, label_map1, seg_err = seg_results[folder]
        if seg_err is not None:
            # Already logged in Phase 1 — skip, don't attempt GPU work on
            # a triplet whose segmentation never succeeded.
            continue

        try:
            t_start_gpu = time.time()
            flow_0to1, flow_1to0, fpn_features_0, fpn_features_1 = run_sgm(
                None, None,  # img0_bgr/img1_bgr unused when precomputed_seg is given
                tar_size=tar_size,
                rank_sum_thr=args.rank_sum_thr,
                compute_fpn=args.compute_fpn,
                use_gpu=use_gpu,
                shared_vgg19=shared_vgg19,
                fpn=fpn,
                toTensor=toTensor,
                normalize=normalize,
                precomputed_seg=(img0_rs, img1_rs, label_map0, label_map1),
            )

            if args.compute_fpn:
                fpn0_dict = {f"p{j+1}": _to_np(f[0]) for j, f in enumerate(fpn_features_0)}
                fpn1_dict = {f"p{j+1}": _to_np(f[0]) for j, f in enumerate(fpn_features_1)}

            # float32, not float64. DIS optical flow computes in float32, so
            # the upcast stored no extra information -- measured round-trip
            # error on an existing float64 file is exactly 0.0 -- while
            # doubling disk. At (2, 540, 960) that is 7.9 MiB per file, so
            # over train_10k's 10,000 triplets float64 costs ~158 GB against
            # ~79 GB. train/atd_12k.py casts to float32 on load either way, so
            # this changes storage only, and existing float64 files stay
            # readable with identical values.
            np.save(os.path.join(triplet_out, "sgm_flow13.npy"),
                    _to_np(flow_0to1).astype(np.float32))
            np.save(os.path.join(triplet_out, "sgm_flow31.npy"),
                    _to_np(flow_1to0).astype(np.float32))
            if args.compute_fpn:
                np.savez(os.path.join(triplet_out, "fpn_1.npz"), **fpn0_dict)
                np.savez(os.path.join(triplet_out, "fpn_2.npz"), **fpn1_dict)
            print(f" -- Saved outputs in {time.time() - t_start_gpu:.3f}s")

        except Exception as e:
            print(f"   !! FAILED on {folder}: {e}")
            sys.stdout.flush()
            continue

    elapsed = time.time() - t_start
    print(f"--- done. {total} triplets in {elapsed:.1f}s "
          f"({elapsed / max(total, 1):.2f}s/triplet)")