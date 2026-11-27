from flask import Flask, request, jsonify
from flask_cors import CORS

import os
import torch
import numpy as np
import cv2
import base64
import io
import traceback
import torch.nn as nn
import torchvision.transforms as TF
from PIL import Image
import sys

# Project root = parent of this file's directory (web/ -> ROID AI/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# The model code was originally written flat under AnimeInterp-Main, where
# sibling modules bare-import each other (e.g. `from shared_vgg import ...`
# inside models/sw_sgm/sgm.py). Now that models/ has subfolders, replicate
# that flat namespace by putting every immediate subdirectory of models/ on
# sys.path too, so those bare imports keep resolving without touching every
# source file individually.
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
if os.path.isdir(MODELS_DIR):
    for entry in os.listdir(MODELS_DIR):
        subdir = os.path.join(MODELS_DIR, entry)
        if os.path.isdir(subdir):
            sys.path.insert(0, subdir)

from models.ROIDAI import ROIDAI
from models.sw_sgm.sgm import run_sgm
from train.roi_texture import roi_tensor_from_pair

app = Flask(__name__)
CORS(app)

# ── Load models once at startup ───────────────────────────────────────────────
CHECKPOINT = os.path.join(PROJECT_ROOT, 'checkpoints', 'ATD12K', 'ROID-AI.pth')

# train/atd_12k.py normalises with these; the model undoes it internally
# (ROIDAI.forward). ToTensor alone left every pixel offset by +MEAN.
MEAN = [0.429, 0.431, 0.397]
STD = [1.0, 1.0, 1.0]
trans = TF.Compose([TF.ToTensor(), TF.Normalize(MEAN, STD)])
_MEAN_T = torch.tensor(MEAN).view(3, 1, 1)

# SGM always works at this size (run_sgm's tar_size), and it is the resolution
# Part 3 trained at, so the whole request runs here and is resized back at the
# end. Feeding a larger frame silently halved the coarse flow magnitudes.
WORK_SIZE = (960, 540)   # (W, H)

# NOT DataParallel-wrapped: train/atd_12k.py exports `core.state_dict()`, i.e.
# unprefixed keys. Wrapping first made every key "module.<name>", so a
# strict=False load matched nothing and the whole net ran at random init.
# strict=True so any future mismatch is loud instead of silently noisy.
model = ROIDAI(None).cuda()
state = torch.load(CHECKPOINT, map_location='cuda')['state_dict']
model.load_state_dict(state, strict=True)
model.eval()

# ── Helpers ───────────────────────────────────────────────────────────────────

def decode_b64(b64_str):
    """Browser data-URI → numpy HWC uint8 RGB, or None if it isn't a real JPG."""
    _, data = b64_str.split(',', 1)
    img = Image.open(io.BytesIO(base64.b64decode(data)))
    if img.format != 'JPEG':  # Checks the actual content, so renamed PNGs are rejected
        return None
    return np.array(img.convert('RGB'))

def encode_numpy(np_img):
    """numpy HWC uint8 → base64 PNG data-URI."""
    buf = io.BytesIO()
    Image.fromarray(np_img).save(buf, format='PNG')
    b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f'data:image/png;base64,{b64}'

def to_tensor(np_img):
    """HWC uint8 RGB → NCHW normalized CUDA tensor."""
    pil = Image.fromarray(np_img)
    return trans(pil).unsqueeze(0).cuda()

def postprocess(tensor, H, W):
    """NCHW tensor → HWC uint8 numpy, denormalized and back at source size."""
    out = (tensor.cpu()[0] + _MEAN_T).clamp(0.0, 1.0)
    out = (out.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    if out.shape[:2] != (H, W):
        out = cv2.resize(out, (W, H), interpolation=cv2.INTER_LANCZOS4)
    return out


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'device': 'cuda'})


@app.route('/interpolate', methods=['POST'])
def interpolate():
    try:
        data = request.get_json()

        # Decode images from browser (RGB)
        img0_rgb = decode_b64(data['frame0'])
        img1_rgb = decode_b64(data['frame1'])
        if img0_rgb is None or img1_rgb is None:
            return jsonify({'success': False, 'error': 'Only JPG files are accepted.'}), 400
        if img0_rgb.shape[:2] != (1080, 1920) or img1_rgb.shape[:2] != (1080, 1920):
            return jsonify({'success': False, 'error': 'Frames must be exactly 1920x1080.'}), 400
        t =float(data.get('t', 0.5))

        # Everything runs at WORK_SIZE: SGM resizes to it regardless, so any
        # other input size leaves the coarse flow at a different resolution
        # *and* scale than the frames. ROIDAI pads to a multiple of 8 itself
        # and crops back, so no padding is needed here.
        H, W = img0_rgb.shape[:2]
        if (W, H) != WORK_SIZE:
            img0_rgb = cv2.resize(img0_rgb, WORK_SIZE, interpolation=cv2.INTER_AREA)
            img1_rgb = cv2.resize(img1_rgb, WORK_SIZE, interpolation=cv2.INTER_AREA)

        # Convert to BGR for SGM (OpenCV convention)
        img0_bgr = cv2.cvtColor(img0_rgb, cv2.COLOR_RGB2BGR)
        img1_bgr = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2BGR)

        # 1. Run SGM → coarse guide flows (CHW numpy). FPN feature slots are
        # None,None since compute_fpn isn't requested here (FPN runs live
        # during RFR, not through SGM).
        coarse_flow_0to1, coarse_flow_1to0, _, _ = run_sgm(img0_bgr, img1_bgr)

        # Save coarse flows
        save_dir = os.path.join(PROJECT_ROOT, 'web', 'debug_flows')
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, 'coarse_flow_0to1.npy'), coarse_flow_0to1)
        np.save(os.path.join(save_dir, 'coarse_flow_1to0.npy'), coarse_flow_1to0)

        # 2. Convert flows to NCHW CUDA tensors
        F12i = torch.tensor(coarse_flow_0to1, dtype=torch.float32).unsqueeze(0).cuda()
        F21i = torch.tensor(coarse_flow_1to0, dtype=torch.float32).unsqueeze(0).cuda()

        # 3. Run ROIDAI
        I0 = to_tensor(img0_rgb)
        I1 = to_tensor(img1_rgb)

        # Part 3 trained with --no_roi off, i.e. the Gabor ROI map was always
        # supplied. Passing None here makes the fused ROI map motion-only,
        # which is not the configuration these weights were fitted under.
        roi = roi_tensor_from_pair(img0_rgb, img1_rgb).unsqueeze(0).cuda()

        with torch.no_grad():
            result, F12, F21, F12in, F21in = model(I0, I1, F12i, F21i, t,
                                                   roi_texture_map=roi)

        # Save fine flows
        np.save(os.path.join(save_dir, 'fine_flow_F12.npy'),  F12.cpu().numpy())
        np.save(os.path.join(save_dir, 'fine_flow_F21.npy'),  F21.cpu().numpy())
        np.save(os.path.join(save_dir, 'fine_flow_F12in.npy'), F12in.cpu().numpy())
        np.save(os.path.join(save_dir, 'fine_flow_F21in.npy'), F21in.cpu().numpy())

        result_np = postprocess(result, H, W)
        return jsonify({'success': True, 'result': encode_numpy(result_np)})

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'trace': traceback.format_exc()
        }), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)