# ROID-AI on Google Cloud — Setup and Run Guide

Operational guide for training ROID-AI across Google Cloud VMs, written so
several researchers can each run one phase on their own account and hand the
result to the next person.

Every number in this document is measured, not estimated from spec sheets,
except where explicitly marked as a projection. Measurements come from an
RTX 3050 Ti Laptop and are scaled to the L4 by a profiled 2.5x factor; treat
wall-clock figures as +/-40% until someone benchmarks a real L4.

---

## 1. How the work divides

The three training phases are strictly sequential — each consumes the previous
one's checkpoint — but they are separate runs, so they can live on different
accounts. SGM preprocessing is independent and runs in parallel.

| role | GPU | work | ~hours | ~cost |
|---|---|---|---|---|
| **A** | L4 | Part 1 (Chairs) -> Part 2 (QVI-960) | ~202 h | ~$172 |
| **B** | T4 | SGM precompute over ATD-12K `train_10k` | ~51 h | ~$56 |
| **C** | L4 | Part 3 (ATD-12K fine-tune) | ~50 h | ~$43 |

Roles B and C can be the same person. If they are, the 79 GB of SGM flow never
moves between accounts — only an 88 MB checkpoint does. That is the cheaper
arrangement.

**Critical path.** SGM (B, ~2 days) must finish before Part 3 (C) starts, and
Part 3 cannot start until Part 2 (A) finishes at ~day 8.4. B therefore has
about six days of slack. Start B on day 1 anyway: if B slips, C stalls, and C
produces the model you defend.

**Prove the chain early.** Before Part 2 finishes, have C run SGM on ~50 clips
and a 1-epoch Part 3 against the existing `test_2k` flows. An environment
problem found on day 2 costs nothing; the same problem found on day 8 costs
the schedule.

---

## 2. Before anything else: GPU quota

Quota is per project, takes hours to days, and is the longest lead item.
Request it first.

- Metric: `NVIDIA_L4_GPUS` (or `NVIDIA_T4_GPUS`) in your chosen region, plus
  `GPUS_ALL_REGIONS` if that is also at zero.
- Ask for **1**, not a round number. Small specific requests are approved more
  readily.
- **A100 requests are commonly declined** even on upgraded accounts with no
  billing history. L4 and T4 are far less contested. This guide assumes L4/T4.
- Free-trial billing accounts are frequently refused GPU quota outright.
  Upgrading to a paid account still applies the $300 credit first.

Everyone picks the **same region**, and the shared bucket goes in that region
too — same-region VM-to-bucket traffic is free.

---

## 3. Shared GCS bucket

One bucket is the exchange point for everything. Nobody's laptop should ever
handle the 79 GB of flow.

```
gs://<bucket>/
  datasets/FlyingChairs/          # role A
  datasets/QVI-960/               # role A
  datasets/ATD-12K/train_10k/     # roles B and C
  flows/train_10k/                # written by B, read by C
  checkpoints/                    # handoff artifacts
```

Create it in the same region as the VMs, then grant the other projects'
service accounts `roles/storage.objectAdmin` scoped to this bucket.

---

## 4. VM configuration

Walk the create-instance wizard in this order.

### 4.1 Machine configuration

L4 attaches only to **G2** machine types; T4 attaches to **N1**.

| role | machine type | vCPU / RAM |
|---|---|---|
| A, C (L4) | `g2-standard-8` (or `-12` for dataloader headroom) | 8 / 32 GB |
| B (T4) | `n1-standard-16` | 16 / 60 GB |

For role B the **vCPU count matters more than the GPU**: SGM's Phase 1 is
CPU-parallel and much of Phase 2 (per-superpixel DIS flow, colour matching) is
CPU as well. The GPU only handles the VGG pass, superpixel pooling, and the
softsplat union check. 60 GB RAM also holds `seg_results` for 1,000-clip
chunks comfortably — see section 7.3.

Provisioning model: **Standard (on-demand)**. Spot is cheaper and the trainers
do survive preemption (atomic checkpoint writes, auto-resume, corrupt-file
fallback are all in place), but Parts 2 and 3 checkpoint only at epoch
boundaries (~21 min for Part 2), so frequent preemption can mean no net
progress.

### 4.2 OS and storage

- **Operating system:** Deep Learning on Linux
- **Version:** Deep Learning VM with CUDA 12.x (e.g. M132 — Ubuntu 22.04,
  CUDA 12.9, Python 3.12). This is the *base CUDA* image with no framework
  preinstalled, which is what we want: we pin torch and cupy ourselves.
  CUDA 12.9 runs PyTorch's `cu126` wheels fine — minor versions within
  CUDA 12 are compatible.
- **Boot disk type:** Balanced persistent disk
- **Size:**

| role | contents | size |
|---|---|---|
| A | FlyingChairs (~31 GB) + QVI-960 + checkpoints | **500 GB** |
| B | ATD frames (~10 GB) + 79 GB flow output | **200 GB** |
| C | 79 GB flows + frames + checkpoints | **200 GB** |

Persistent-disk throughput scales with capacity. Do not undersize role C's
disk: Part 3 streams ~7.9 MB of flow per sample (two `(2, 540, 960)` float32
arrays), and a starved disk is indistinguishable from a slow model.

### 4.3 Data protection

**Turn snapshot schedules off.** They bill against your credit and buy nothing
here — training checkpoints are the recovery mechanism and exports go to the
bucket.

### 4.4 Networking

Defaults. No HTTP/HTTPS firewall rules needed. Consider omitting the external
IP and using IAP TCP forwarding for SSH, since external IPv4 addresses are
billed hourly.

### 4.5 Observability

**Skip the Ops Agent.** Basic metrics are free; the agent ships more and can
incur logging charges. `nvidia-smi` plus the training logs cover what matters.

### 4.6 Security

Give the VM's service account **storage read/write** scope, or attach a custom
service account with `storage.objectAdmin` on the bucket. Without this every
`gsutil` call fails and the whole exchange plan stops. Shielded VM defaults are
fine; do not enable Confidential Computing.

### 4.7 Advanced

**Set "Automatic restart: ON".** GPU VMs are forced to
`onHostMaintenance = TERMINATE` because they cannot live-migrate, so a host
maintenance event *will* stop the VM at some point during a multi-day run.
With automatic restart plus the trainers' auto-resume, that costs only the time
since the last checkpoint.

Optionally add a startup script that relaunches the training command on boot.
All three trainers resume from the newest valid checkpoint automatically, so
this makes maintenance events fully hands-off.

---

## 5. Environment setup

The image ships CUDA and Python but no framework. Match the versions the code
was verified against:

```bash
python -m venv ~/venv && source ~/venv/bin/activate
pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
pip install cupy-cuda12x==14.0.1 opencv-python numpy scipy
```

**Verify before staging 100 GB of data.** `softsplat` is a hand-written cupy
kernel compiled at runtime, and it is the one component that fails on a
version mismatch — at Stage 13, part-way into a run, not at import:

```bash
python -c "
import torch, cupy
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available())
print('cupy', cupy.__version__)
import sys; sys.path.insert(0,'.')
from models.sw_sgm.softsplat import ModuleSoftsplat
f = torch.rand(1,4,64,64).cuda(); fl = torch.zeros(1,2,64,64).cuda()
print('softsplat OK', tuple(ModuleSoftsplat('summation')(f, fl).shape))
"
```

If that prints `softsplat OK`, the environment is good.

---

## 6. Data staging

Upload once, from wherever the data currently lives, then pull per VM.

```bash
# one-time, from the machine that holds the datasets
gsutil -m rsync -r datasets/FlyingChairs   gs://<bucket>/datasets/FlyingChairs
gsutil -m rsync -r datasets/QVI-960        gs://<bucket>/datasets/QVI-960
gsutil -m rsync -r datasets/ATD-12K/train_10k gs://<bucket>/datasets/ATD-12K/train_10k

# on each VM, pull only what that role needs
gsutil -m rsync -r gs://<bucket>/datasets/FlyingChairs ~/datasets/FlyingChairs
```

**FlyingChairs layout matters.** torchvision hardcodes `Path(root) / "FlyingChairs"`,
so the directory must be named exactly `FlyingChairs`, and `--chairs_root` is
its **parent**:

```
~/datasets/FlyingChairs/data/*.ppm, *.flo
~/datasets/FlyingChairs/FlyingChairs_train_val.txt     # separate download
```

`FlyingChairs_train_val.txt` does not ship in the release archive and must be
downloaded separately from the dataset page. Without it torchvision raises
immediately, and it is also what defines the 640-pair validation split.

---

## 7. Running each phase

### 7.1 Role A — Part 1 (Chairs), ~31 h

Build the warm-start checkpoint first. This loads AnimeInterp's released
weights into the parts of the model that are architecturally identical, leaving
only ~853k parameters (the FPN head and ROI gate) at random init:

```bash
python train/warmstart.py --animeinterp checkpoints/anime_interp_full.ckpt
```

Smoke test before committing to the full run — this is the only check that
exercises `eval_flow.py` against real data:

```bash
python train/raft.py --stage A --chairs_root ~/datasets \
    --restore_ckpt checkpoints/RFR/rfr_warmstart.pth \
    --steps 50 --batch_size 2 --validation chairs --val_freq 10 --val_samples 4
```

Two `val: chairs_epe=...` lines and a falling loss means it is ready. Then:

```bash
python train/raft.py --stage A --chairs_root ~/datasets \
    --restore_ckpt checkpoints/RFR/rfr_warmstart.pth \
    --checkpoint_dir ~/ckpt/RFR \
    --num_workers 6 --save_freq 2000 --keep_last 5 \
    --validation chairs --val_freq 5000 --val_samples 64
```

Only Stage A is run. Stages B and C need FlyingThings3D, Sintel, KITTI and
HD1K, which the warm-start makes unnecessary — see
`docs/training_pipeline.md`.

`--val_samples 64` keeps validation cheap. Omitting it uses the full 640-pair
split, which adds roughly 1.3 h across the run but gives publishable EPE
curves. Either is defensible; decide before starting, not midway.

Output: `~/ckpt/RFR/rfr_stage_a_export.pth`. Push it to the bucket.

### 7.2 Role A — Part 2 (QVI-960), ~171 h

```bash
python train/qvi_960.py --trainset_root ~/datasets/QVI-960 \
    --rfr_ckpt ~/ckpt/RFR/rfr_stage_a_export.pth \
    --checkpoint_dir ~/ckpt/QVI960 \
    --num_workers 6 --keep_last 5
```

Batch size 4 is the spec value and fits an L4's 24 GB. An epoch is one pass
over the 10,518 clips, drawing one of each clip's 7 intermediate frames at
random — see `docs/training_pipeline.md` for why an epoch is not 73,626
samples.

Output: `~/ckpt/QVI960/roidai_part2.pth` (88 MB). This is what role C needs.

### 7.3 Role B — SGM precompute, ~51 h

**Chunk it.** `seg_results` holds a measured 10.88 MB per clip in host RAM for
the whole `--start_idx`/`--end_idx` range. The full 10,000 clips in one command
needs ~106 GB and will not complete.

```bash
cd models/sw_sgm
for start in $(seq 0 1000 9000); do
  python sgm.py ../../datasets/ATD-12K/train_10k ~/flows/train_10k \
      --start_idx $start --end_idx $((start+1000)) \
      --num_workers 14 --use_gpu
done
```

1,000-clip chunks hold ~11 GB, well inside 60 GB. Leave a couple of cores free
via `--num_workers` — it defaults to every core on the machine.

Do **not** pass `--compute_fpn`: it writes per-clip FPN feature archives that
are enormous, and `ROIDAI` computes FPN features live anyway.

No `--flow_names` override is needed downstream — this writes
`sgm_flow13.npy` / `sgm_flow31.npy`, which are `atd_12k.py`'s defaults.

Time a single 20-clip chunk first and extrapolate before committing.

Push results to `gs://<bucket>/flows/train_10k/` as each chunk completes, so a
VM failure does not lose finished work.

### 7.4 Role C — Part 3 (ATD-12K), ~50 h

Pull the flows and the Part 2 checkpoint, then:

```bash
python train/atd_12k.py \
    --trainset_root ~/datasets/ATD-12K/train_10k \
    --flow_root ~/flows/train_10k \
    --part2_ckpt ~/ckpt/roidai_part2.pth \
    --checkpoint_dir ~/ckpt/ATD12K \
    --batch_size 4 --accum_steps 4 \
    --num_workers 6 --keep_last 5
```

The spec's batch size is 16, which needs ~85 GB and does not fit an L4.
`--batch_size 4 --accum_steps 4` reproduces the same effective batch.

Part 3 **refuses to start** if any clip lacks its SGM flow. That is deliberate:
it prevents silently training on whatever fraction of preprocessing happened to
finish. If you genuinely want a subset, pass `--allow_partial_flow`.

Output: `~/ckpt/ATD12K/roidai_final.pth` — the model for evaluation.

---

## 8. Handoff protocol

Each phase writes one unnumbered export alongside its numbered periodic
checkpoints. Exports carry weights only (no optimizer state, roughly halving
the transfer), provenance, and a SHA-256.

| phase | export | consumed by |
|---|---|---|
| 1 | `rfr_stage_a_export.pth` | `qvi_960.py --rfr_ckpt` |
| 2 | `roidai_part2.pth` | `atd_12k.py --part2_ckpt` |
| 3 | `roidai_final.pth` | evaluation / inference |

**Always compare the hash.** The sender prints it on export; the receiver
prints it on load. A truncated upload is then caught before a paid run starts
rather than part-way through it:

```
  handoff artifact: .../roidai_part2.pth
    sha256   84c1bcfec1714e89e40a539dd8282191464f12202ea489c8f681036cb32f2a7e
```

Periodic checkpoints are pruned to `--keep_last`; exports never are.

---

## 9. What to watch

- **GPU utilization** (`nvidia-smi`). If it sits below ~90%, the dataloader is
  starving the GPU — raise `--num_workers`. The Gabor ROI bank runs on the full
  frame (96.7 ms/sample at Part 2 resolution, 202 ms at Part 3), so this is the
  most likely bottleneck.
- **`roi_gate_response()`** during Part 1. It reports the ROI gate's
  sensitivity. If the low-ROI end does not fall well below its 0.31 starting
  point, the gate is not suppressing hard enough — see
  `docs/upstream_flow_issue_report.md`.
- **Validation EPE**, not per-step loss. Per-step loss on FlyingChairs is very
  noisy; the validation curve is the trustworthy signal.
- **`report_dead_parameters()`** prints once at step 1. After the FPN pruning it
  should list nothing from the FPN. If it does, something regressed.

---

## 10. Known behaviour, not bugs

- **A warning appears once in Part 3** about `requires_sq_flow=False` in
  training mode. Part 3 supervises frames rather than flow, so this is by
  design.
- **Inference is not bitwise deterministic** — repeated runs differ by ~2e-4 on
  outputs of magnitude ~5. That is softsplat's `atomicAdd` scatter, whose
  accumulation order varies. Irrelevant for training and PSNR.
- **Three parameters receive no gradient**: `roi_conv.0` (weight and bias) has
  a documented one-step delay from its zero-initialised output layer, and one
  PReLU slope sees only positive inputs.
- **The ROI motion map has no absolute scale.** It is z-scored per frame-pair,
  so within-frame ranking is correct but two clips with very different overall
  motion produce similar distributions. Documented as a limitation; see the
  `TODO(tunable)` in `models/roi/roi_p2.py`.

---

## 11. Troubleshooting

| symptom | cause |
|---|---|
| `softsplat` fails at Stage 13 | cupy/CUDA mismatch — rerun the section 5 check |
| `FlyingChairs_train_val.txt was not found` | separate download, must sit inside the `FlyingChairs` directory |
| torchvision finds no Chairs images | directory must be named exactly `FlyingChairs`; `--chairs_root` is its parent |
| Part 3 exits before training | some clips lack SGM flow — finish preprocessing, or `--allow_partial_flow` |
| SGM killed during Phase 1 | host RAM — reduce the chunk size |
| `input.is_contiguous()` assertion | a hand-built tensor bypassing the DataLoader; call `.contiguous()` |
| Run restarts from step 0 | `--no_auto_resume` was passed, or `--checkpoint_dir` points somewhere new |
| Input smaller than 128 px raises | correlation pyramid collapses below that; inherited from RAFT, not a regression |
