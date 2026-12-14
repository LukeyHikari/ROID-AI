# ROID-AI

An ROI-Guided Deformable Convolutional Neural Network architecture for anime video frame interpolation.

## Contents

- [Requirements](#requirements)
- [Run the demo with our weights](#run-the-demo-with-our-weights)
- [Setup: Docker](#setup-docker)
- [Setup: Terminal](#setup-terminal)
- [Datasets](#datasets)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
- [Troubleshooting](#troubleshooting)

## Requirements

- NVIDIA GPU with a recent driver
- [Git](https://git-scm.com/)
- **Docker route:** Docker with Compose. On Windows, use Docker Desktop with the WSL 2 backend. On Linux, also install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- **Terminal route:** Python 3.12
- **Web demo:** Node.js and npm, to build the stylesheet (both routes)

Clone the repository first:

```bash
git clone https://github.com/LukeyHikari/ROID-AI.git
cd ROID-AI
```

## Run the demo with our weights

You can try ROID-AI without training or downloading any dataset.

### 1. Download the weights

Download [**ROID-AI.pth**](https://drive.google.com/file/d/1aeSMspV6sw8MgGzubxmzxglZWFdlI0-r/view?usp=sharing) and place it at:

```text
checkpoints/ATD12K/ROID-AI.pth
```

Create the `ATD12K` folder if it does not exist.

### 2. Build the stylesheet

This step needs Node.js and runs on your machine, for both Docker and terminal runs.

```bash
cd web
npm install
npm run build
cd ..
```

### 3. Start the demo

**Docker**

```bash
docker compose build
docker compose up web
```

**Terminal**

Complete [Setup: Terminal](#setup-terminal) first. Start the API with the virtual environment active:

```bash
python web/server.py
```

Start the frontend in a second terminal:

```bash
python -m http.server 8080 --directory web
```

### 4. Open the demo

Go to <http://localhost:8080>. The API runs on port 5000.

If you trained your own model, copy `checkpoints/ATD12K/best.pth` to `checkpoints/ATD12K/ROID-AI.pth` to use it in the demo.

## Setup: Docker

The image includes CUDA 12.6, Python 3.12, PyTorch 2.11.0 (cu126) and all training dependencies.

```bash
docker compose build
docker compose run --rm train
```

The second command opens a shell in `/workspace`. Run the commands in the sections below inside that shell.

Check that the GPU is visible:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

These folders are shared between your machine and the container:

| Host | Container |
|---|---|
| `./datasets` | `/workspace/datasets` |
| `./checkpoints` | `/workspace/checkpoints` |
| `./outputs` | `/workspace/outputs` |

Everything else is copied into the image at build time:

- Run `docker compose build` again after changing any code.
- Files written outside the three folders above are lost when the container is removed.
- `docs/` and `tests/` are not included in the image.

## Setup: Terminal

### 1. Create a virtual environment

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
pip install torch_scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.11.0+cu126.html
pip install -r requirements.txt
```

### 3. Replace OpenCV with the headless contrib build

SGM needs `cv2.optflow`, which only the contrib build provides.

```bash
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
pip install opencv-contrib-python-headless
python -c "import cv2; assert hasattr(cv2, 'optflow'); print('OK')"
```

Run all commands from the repository root.

## Datasets

> [!IMPORTANT]
> **Only three datasets are strictly necessary for training: FlyingChairs, QVI-960 and ATD-12K.**
> Training is warm-started from AnimeInterp's released weights, so FlyingThings3D, Sintel, KITTI and HD1K are optional.

| Dataset | Used in | Required for training |
|---|---|---|
| **FlyingChairs** | Part 1, stage A | **Yes** |
| **QVI-960** | Part 2 | **Yes** |
| **ATD-12K** (`train_10k`) | Part 3 | **Yes** |
| FlyingThings3D | Part 1, stages B and C | No |
| Sintel, KITTI, HD1K | Part 1, stage C | No |

The ATD-12K test set (`test_2k_540p` and its annotations) is needed only for evaluation.

Datasets are not included. Place them under `datasets/`:

```text
datasets/
├── FlyingChairs/              # required
├── QVI-960/<clip>/            # required: frame0-3.jpg, framet1-7.jpg
├── ATD-12K/
│   ├── train_10k/<clip>/      # required: three frames per clip
│   ├── test_2k_540p/<clip>/   # evaluation only
│   └── test_2k_annotations/   # evaluation only
├── FlyingThings3D/            # optional
├── Sintel/                    # optional
├── KittiFlow/                 # optional
└── hd1k/                      # optional
```

The optical flow datasets follow the folder layouts expected by `torchvision.datasets`.

## Training

The commands are the same for Docker and terminal runs. They are written on one line so that they work in any shell.

The repository includes `checkpoints/anime_interp_full.ckpt` and `checkpoints/RFR/rfr_warmstart.pth`.

### AnimeInterp weights for the warm start

The warm start uses the released weights of [AnimeInterp](https://github.com/lisiyao21/AnimeInterp) (Siyao et al., CVPR 2021). If the file is missing, or you want the original copy, download `anime_interp_full.ckpt` from the links in their repository ([Dropbox](https://www.dropbox.com/s/oc8juclx1775qib/anime_interp_full.ckpt?dl=0)) and place it at:

```text
checkpoints/anime_interp_full.ckpt
```

Then rebuild the warm-start checkpoint with `python train/warmstart.py`.

Training resumes automatically from the newest checkpoint in the checkpoint folder. Pass `--no_auto_resume` to start fresh.

### Seeing all options

Every training script accepts `--help`, which lists its options without starting a run. Check it before changing batch size, epochs, learning rate or checkpoint paths.

```bash
python train/warmstart.py --help
python train/make_val_subset.py --help
python train/raft.py --help
python train/qvi_960.py --help
python -m models.sw_sgm.sgm --help
python train/atd_12k.py --help
```

### Part 1: RFR pretraining

```bash
# Optional: rebuild the warm-start checkpoint
python train/warmstart.py

# Stage A: FlyingChairs
python train/raft.py --stage A --chairs_root datasets --restore_ckpt checkpoints/RFR/rfr_warmstart.pth
```

Stage A is all you need from Part 1. It produces `checkpoints/RFR/rfr_stage_a_export.pth`, which Part 2 uses.

#### Optional: stages B and C

```bash
# Stage B: FlyingThings3D
python train/raft.py --stage B --things_root datasets --restore_ckpt checkpoints/RFR/rfr_stage_a.pth

# Stage C: Sintel mixed
python train/raft.py --stage C --sintel_root datasets --kitti_root datasets --hd1k_root datasets --things_root datasets --restore_ckpt checkpoints/RFR/rfr_stage_b.pth
```

If you run them, use `--rfr_ckpt checkpoints/RFR/rfr_stage_c.pth` in Part 2.

### Part 2: QVI-960

Optionally, hold out validation clips first. This **moves** clips out of the training folder.

```bash
python train/make_val_subset.py --holdout 200 --frames_root datasets/QVI-960 --out_frames datasets/QVI-960_val
```

```bash
python train/qvi_960.py --trainset_root datasets/QVI-960 --valset_root datasets/QVI-960_val --rfr_ckpt checkpoints/RFR/rfr_stage_a_export.pth --log_file outputs/train_qvi960.log
```

Leave out `--valset_root` if you skipped the holdout. The output used by Part 3 is `checkpoints/QVI960/roidai_part2.pth`.

### SGM flow precomputation

Part 3 and evaluation need precomputed SGM flows.

```bash
python -m models.sw_sgm.sgm datasets/ATD-12K/train_10k datasets/ATD-12K/train_10k_sgm_flows --use_gpu
python -m models.sw_sgm.sgm datasets/ATD-12K/test_2k_540p datasets/ATD-12K/test_2k_sgmfpn_pre_calc --use_gpu
```

Use `--num_workers` to limit CPU processes, and `--start_idx` and `--end_idx` to process in chunks.

### Part 3: ATD-12K fine-tuning

Hold out validation clips. They are used to select `best.pth`.

```bash
python train/make_val_subset.py --holdout 200 --frames_root datasets/ATD-12K/train_10k --out_frames datasets/ATD-12K/train_val
```

```bash
python train/atd_12k.py --trainset_root datasets/ATD-12K/train_10k --flow_root datasets/ATD-12K/train_10k_sgm_flows --valset_root datasets/ATD-12K/train_val --val_flow_root datasets/ATD-12K/train_10k_sgm_flows --part2_ckpt checkpoints/QVI960/roidai_part2.pth --batch_size 4 --accum_steps 4 --log_file outputs/train_atd12k.log
```

Outputs are `checkpoints/ATD12K/best.pth` (best validation epoch) and `roidai_final.pth` (last epoch).

### Limited GPU memory

Lower `--batch_size` and raise `--accum_steps` to keep the same effective batch size. `--amp` enables bfloat16 on Ampere or newer GPUs (Parts 2 and 3).

## Evaluation

```bash
python metric_evaluation.py --ckpt checkpoints/ATD12K/best.pth
```

Reports PSNR, SSIM, IE, LPIPS and Chamfer Distance. Results are written to `outputs/metric_evaluation/`. Interrupted runs resume from `results.csv`.

To generate flow visualisations:

```bash
python flow_figures.py --ckpt checkpoints/ATD12K/best.pth --count 4 --level hard
```

For the Wilcoxon signed-rank test against AnimeInterp:

```bash
pip install pandas statsmodels
python stat_treatment/wilcoxon_test.py ROID_CSV ANIME_CSV --holm --effect
```

Replace `ROID_CSV` and `ANIME_CSV` with the paths to the two result files.

## Inference

Interpolate between consecutive key frames in a folder:

```bash
python models/ROIDAI_CLI.py datasets/my_frames --ckpt checkpoints/ATD12K/best.pth --inbetweens 1
```

Frames are written to `outputs/interpolated/`. For Docker, put the input folder under `datasets/`. Add `--dry_run` to preview the run, and see `--help` for all options.

To use our pretrained model, [download the weights](#1-download-the-weights) and pass `--ckpt checkpoints/ATD12K/ROID-AI.pth`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` in Docker | Check the NVIDIA driver, and the Container Toolkit (Linux) or WSL 2 backend (Windows) |
| `cv2.optflow` is missing | Repeat the OpenCV step in the terminal setup |
| `attempted relative import` from `sgm.py` | Run it as `python -m models.sw_sgm.sgm` from the repository root |
| CUDA out of memory | Lower `--batch_size`, raise `--accum_steps`, and close other GPU programs |
| Web page has no styling | Run `npm run build` in `web/`, then rebuild the image if using Docker |

## Citation

*Citation information will be added here.*

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
