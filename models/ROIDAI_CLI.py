"""Terminal-only ROID-AI interpolation: folders of key frames in, numbered frames out."""
import argparse
import csv
import errno
import hashlib
import json
import os
import re
import signal
import sys
import time
import traceback
from concurrent.futures import Future

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root; this file lives in models/
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

WORK_SIZE = (960, 540)                 # (W, H): SGM's fixed size and the Part 3 training size
IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')
OUTPUT_RE = re.compile(r'^\d+\.(png|jpg|bmp|tif|webp)(\.tmp)?$')
SETTINGS_FILE = 'roidai_run.json'
MANIFEST_FILE = 'frames.csv'
DISK_ERRORS = {errno.ENOSPC, errno.EROFS, getattr(errno, 'EDQUOT', errno.ENOSPC)}


def log(msg=''):
    print(msg, flush=True)


def natural_key(name):
    # frame2 sorts before frame10
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)', name)]


def read_image(path):
    # imdecode instead of imread, so non-ASCII paths also work on Windows
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'could not read image {path}')
    return img


def write_image(path, bgr):
    # temp file + rename, so an interrupted run never leaves a half-written frame
    ok, buf = cv2.imencode(os.path.splitext(path)[1], bgr)
    if not ok:
        raise ValueError(f'could not encode {path}')
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(buf)
    os.replace(tmp, path)


def resize_to_work(bgr, sgm=False):
    """Resize to WORK_SIZE: plain linear for SGM (as run_sgm), the training loader's rule for the model."""
    h, w = bgr.shape[:2]
    if (w, h) == WORK_SIZE:
        return bgr
    if sgm:
        return cv2.resize(bgr, WORK_SIZE)
    return cv2.resize(bgr, WORK_SIZE, interpolation=cv2.INTER_AREA if WORK_SIZE[0] < w else cv2.INTER_LINEAR)


def to_source(bgr, size):
    # back to the source frame's size, as the web demo does
    if bgr.shape[:2] == tuple(size):
        return bgr
    return cv2.resize(bgr, (size[1], size[0]), interpolation=cv2.INTER_LANCZOS4)


def segment_frame(path):
    """Read one frame and colour-segment it (CPU only, same settings as run_sgm)."""
    from models.sw_sgm import color_segmentation as cs
    bgr = read_image(path)
    sgm_bgr, model_bgr = resize_to_work(bgr, sgm=True), resize_to_work(bgr)
    contour = cs.get_contour(sgm_bgr, 2, 20, [10, 10, 10]).astype(np.uint8)
    _, bin_map = cv2.threshold(contour, 220, 255, cv2.THRESH_BINARY)
    labels = cs.squeeze_label_map(cs.trapped_ball_processed(bin_map, sgm_bgr))
    return sgm_bgr, model_bgr, labels, bgr.shape[:2]


def _init_worker():
    cv2.setNumThreads(1)


class Segmenter:
    """Segments frames ahead of the GPU on a process pool; keeps each until its last pair is done."""

    def __init__(self, frame_order, uses, workers):
        self.order, self.uses = frame_order, dict(uses)
        self.pos = {p: i for i, p in enumerate(frame_order)}
        self.ahead = max(2, 2 * workers)
        self.next, self.cache, self.pool = 0, {}, None
        if workers > 0 and frame_order:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
                os.environ[k] = '1'            # inherited by the workers
            self.pool = ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn'), initializer=_init_worker)
            self._fill(self.ahead)

    def _fill(self, upto):
        while self.next < min(upto, len(self.order)):
            p = self.order[self.next]
            self.cache[p] = self.pool.submit(segment_frame, p)
            self.next += 1

    def _drop_pool(self):
        # keep the finished results and segment the rest in this process
        self.cache = {p: f.result() for p, f in self.cache.items()
                      if isinstance(f, Future) and f.done() and not f.cancelled() and f.exception() is None}
        self.close()
        self.pool = None

    def get(self, path):
        if self.pool is not None:
            from concurrent.futures.process import BrokenProcessPool
            try:
                self._fill(self.pos[path] + 1 + self.ahead)
                return self.cache[path].result()
            except BrokenProcessPool:
                log('segmentation workers died; continuing in the main process')
                self._drop_pool()
        if not isinstance(self.cache.get(path), tuple):
            self.cache[path] = segment_frame(path)
        return self.cache[path]

    def release(self, path):
        self.uses[path] -= 1
        if self.uses[path] <= 0:
            self.cache.pop(path, None)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)


def list_keyframes(folder, endpoints):
    names = sorted((n for n in os.listdir(folder)
                    if n.lower().endswith(IMAGE_EXTS) and not n.startswith('.')
                    and os.path.isfile(os.path.join(folder, n))), key=natural_key)
    paths = [os.path.join(folder, n) for n in names]
    return [paths[0], paths[-1]] if endpoints and len(paths) > 2 else paths


def _parse_frame_number(filename):
    """Extract the leading integer from a filename, e.g. '3.jpg' -> 3, '005.png' -> 5."""
    stem = os.path.splitext(filename)[0]
    m = re.match(r'^(\d+)', stem)
    if m is None:
        return None
    return int(m.group(1))


def plan_folder_fill_gaps(src, out, args):
    """Plan for --fill_gaps mode: parse frame numbers, detect the uniform gap, output only the midpoints."""
    entries = []
    for n in os.listdir(src):
        if n.lower().endswith(IMAGE_EXTS) and not n.startswith('.') and os.path.isfile(os.path.join(src, n)):
            num = _parse_frame_number(n)
            if num is not None:
                entries.append((num, n))
    if len(entries) < 2:
        raise ValueError(f'need at least 2 numbered frames in {src}, found {len(entries)}')
    entries.sort()
    nums = [e[0] for e in entries]
    gaps = [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]
    if len(set(gaps)) != 1:
        raise ValueError(f'frame gaps are not uniform in {src}: found gaps {sorted(set(gaps))}; '
                         f'--fill_gaps requires a constant step between frame numbers')
    gap = gaps[0]
    if gap < 2:
        raise ValueError(f'gap between frames is {gap}, nothing to fill (frames are already consecutive)')
    keys = [os.path.join(src, e[1]) for e in entries]
    # number of in-betweens per pair = gap - 1 (e.g. gap=2 -> 1 in-between)
    m = gap - 1
    pairs, rows = [], []
    for i in range(len(entries) - 1):
        num_a = entries[i][0]
        outs = []
        for j in range(1, m + 1):
            mid_num = num_a + j
            t = j / (m + 1)
            out_path = os.path.join(out, f'{mid_num}.{args.ext}')
            outs.append((t, out_path))
            rows.append((mid_num, 'inbetween', entries[i][1], entries[i + 1][1], f'{t:.4f}'))
        pairs.append({'a': keys[i], 'b': keys[i + 1], 'outs': outs})
    rows.sort()
    return {'src': src, 'out': out, 'keys': keys, 'key_outs': [], 'pairs': pairs, 'rows': rows}


def plan_folder(src, out, args):
    """Key frames, pairs and numbered output files for one folder."""
    if args.fill_gaps:
        return plan_folder_fill_gaps(src, out, args)
    keys = list_keyframes(src, args.endpoints)
    m = args.inbetweens
    step = m if args.inbetweens_only else m + 1
    name = lambda idx: os.path.join(out, f'{idx:06d}.{args.ext}')   # noqa: E731
    key_outs, pairs, rows = [], [], []
    for i, key in enumerate(keys):
        if not args.inbetweens_only:
            key_outs.append((key, name(i * step)))
            rows.append((i * step, 'key', os.path.basename(key), '', ''))
        if i + 1 < len(keys):
            outs = []
            for j in range(1, m + 1):
                idx = i * step + (j - 1 if args.inbetweens_only else j)
                t = j / (m + 1)
                outs.append((t, name(idx)))
                rows.append((idx, 'inbetween', os.path.basename(key), os.path.basename(keys[i + 1]), f'{t:.4f}'))
            pairs.append({'a': key, 'b': keys[i + 1], 'outs': outs})
    rows.sort()
    return {'src': src, 'out': out, 'keys': keys, 'key_outs': key_outs, 'pairs': pairs, 'rows': rows}


def read_folder_list(args):
    folders = list(args.folders)
    if args.list:
        with open(args.list, 'rb') as f:
            raw = f.read()
        text = raw.decode('utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig')
        folders += [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith('#')]
    seen, unique = set(), []
    for f in folders:
        real = os.path.realpath(f)
        if real in seen:
            log(f'note: {f} is listed more than once; processing it once')
            continue
        seen.add(real)
        unique.append(f)
    return unique


def output_names(folders):
    # One output subfolder per input folder; repeated names get _2, _3, ...
    used, names = set(), []
    for f in folders:
        base = os.path.basename(os.path.abspath(f)) or 'frames'
        name, k = base, 1
        while os.path.normcase(name) in used:
            k += 1
            name = f'{base}_{k}'
        used.add(os.path.normcase(name))
        names.append(name)
    return names


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:16]


def write_key(src, dst, original):
    bgr = read_image(src)
    if not original:
        # same 960x540 round trip as the in-betweens, so the whole sequence has one level of detail
        bgr = to_source(resize_to_work(bgr), bgr.shape[:2])
    write_image(dst, bgr)


def prepare_folder(plan, settings, keys_todo, args):
    """Create the output folder, clear old frames on --overwrite, write settings, manifest and key frames."""
    os.makedirs(plan['out'], exist_ok=True)
    if args.overwrite:
        for n in os.listdir(plan['out']):
            if OUTPUT_RE.match(n):
                os.remove(os.path.join(plan['out'], n))
    tmp = os.path.join(plan['out'], SETTINGS_FILE + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(settings, f, indent=1)
    os.replace(tmp, os.path.join(plan['out'], SETTINGS_FILE))
    with open(os.path.join(plan['out'], MANIFEST_FILE), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['index', 'kind', 'frame0', 'frame1', 't'])
        w.writerows(plan['rows'])
    for src, dst in keys_todo:
        write_key(src, dst, args.original_keys)


def settings_conflict(out, settings):
    """Why an existing output folder can't be resumed with these settings, or None."""
    spath = os.path.join(out, SETTINGS_FILE)
    if not os.path.exists(spath):
        if os.path.isdir(out) and any(OUTPUT_RE.match(n) for n in os.listdir(out)):
            return 'it already holds numbered frames from something else'
        return None
    try:
        with open(spath, encoding='utf-8') as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return f'its {SETTINGS_FILE} is unreadable'
    if saved != settings:
        return 'it was made from another source folder, checkpoint, settings or key frames'
    return None


def load_model(ckpt, device):
    import torch
    from models.ROIDAI import ROIDAI
    from train.checkpoint import extract_state
    state = extract_state(torch.load(ckpt, map_location='cpu', weights_only=False))
    state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
    model = ROIDAI(None)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        sys.exit(f'{ckpt} does not match models/ROIDAI.py in this checkout (different architecture).\n'
                 f'Use a checkpoint trained with this branch.\n{str(exc)[:600]}')
    return model.to(device).eval()


def main():
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # kill and timeout clean up like Ctrl-C
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors='backslashreplace')
    ap = argparse.ArgumentParser(description='Interpolate between consecutive key frames in each folder. '
                                             'Frames are generated at 960x540 and resized back to the source size.')
    ap.add_argument('folders', nargs='*', help='folders of key frames, processed in the order given')
    ap.add_argument('--list', help='text file with one folder per line, processed after the positional ones')
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'checkpoints', 'ATD12K', 'best.pth'))
    ap.add_argument('--out_dir', default=os.path.join(ROOT, 'outputs', 'interpolated'))
    ap.add_argument('--inbetweens', type=int, default=1,
                    help='frames generated between each key pair, at t = 1/(n+1) ... n/(n+1)')
    ap.add_argument('--endpoints', action='store_true',
                    help='use only the first and last image of each folder (e.g. ATD-12K triplets)')
    ap.add_argument('--inbetweens_only', action='store_true', help='do not write the key frames into the output')
    ap.add_argument('--fill_gaps', action='store_true',
                    help='input frames are numbered with gaps (e.g. 1.jpg, 3.jpg, 5.jpg); '
                         'interpolate to fill the missing numbers (2.jpg, 4.jpg, ...) and output only those')
    ap.add_argument('--original_keys', action='store_true',
                    help='write key frames at full detail instead of through the same 960x540 round trip as '
                         'the in-betweens (sharper keys, but sharpness then alternates in the sequence)')
    ap.add_argument('--ext', default='png', choices=['png', 'jpg', 'bmp', 'tif', 'webp'])
    ap.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1),
                    help='processes segmenting frames ahead of the GPU (0 = in the main process)')
    ap.add_argument('--threads', type=int, default=2, help='CPU threads for the main process')
    ap.add_argument('--overwrite', action='store_true',
                    help='delete this run\'s old numbered frames in each output folder and regenerate everything')
    ap.add_argument('--dry_run', action='store_true', help='print the plan and exit without loading the model')
    args = ap.parse_args()
    if args.fill_gaps and args.inbetweens_only:
        ap.error('--fill_gaps already outputs only in-betweens; --inbetweens_only is redundant')
    if args.fill_gaps and args.endpoints:
        ap.error('--fill_gaps uses all numbered frames; --endpoints is not compatible')

    if args.inbetweens < 1:
        ap.error('--inbetweens must be at least 1')
    if args.workers < 0:
        ap.error('--workers cannot be negative')
    folders = read_folder_list(args)
    if not folders:
        ap.error('give at least one folder, or --list')
    missing = [f for f in folders if not os.path.isdir(f)]
    if missing:
        ap.error('not a folder: ' + ', '.join(missing))
    if not os.path.isfile(args.ckpt):
        ap.error(f'checkpoint not found: {args.ckpt}')
    cv2.setNumThreads(args.threads)

    plans, skipped = [], []
    for f, n in zip(folders, output_names(folders)):
        try:
            plans.append(plan_folder(f, os.path.join(args.out_dir, n), args))
        except (OSError, ValueError) as exc:
            log(f'{f} skipped: {exc}')
            skipped.append(f)
    sources = {os.path.realpath(p['src']) for p in plans}
    clash = [p['out'] for p in plans if os.path.realpath(p['out']) in sources]
    if clash:
        ap.error('an output folder would be an input folder (' + ', '.join(clash) + '); choose another --out_dir')

    # Decide what each folder needs, without writing anything yet
    sha = file_sha256(args.ckpt)
    work = []
    for plan in plans:
        todo = [p for p in plan['pairs'] if args.overwrite or not all(os.path.exists(o) for _, o in p['outs'])]
        keys_todo = [k for k in plan['key_outs'] if args.overwrite or not os.path.exists(k[1])]
        log(f"{plan['src']} -> {plan['out']}: {len(plan['keys'])} key frames, {len(plan['pairs'])} pairs, "
            f"{len(todo)} to generate")
        if len(plan['keys']) < 2:
            log('   skipped: fewer than two images')
            skipped.append(plan['src'])
            continue
        settings = {'checkpoint_sha256': sha, 'source': os.path.realpath(plan['src']),
                    'inbetweens': args.inbetweens, 'endpoints': args.endpoints,
                    'inbetweens_only': args.inbetweens_only, 'fill_gaps': args.fill_gaps,
                    'original_keys': args.original_keys, 'ext': args.ext,
                    'key_frames': [os.path.basename(k) for k in plan['keys']]}
        conflict = None if args.overwrite else settings_conflict(plan['out'], settings)
        if conflict:
            log(f'   skipped: {conflict}; use --overwrite or another --out_dir')
            skipped.append(plan['src'])
            continue
        work.append((plan, settings, todo, keys_todo))

    if args.dry_run:
        log(f'\ndry run: {sum(len(w[2]) for w in work)} pairs to generate; nothing written')
        return 1 if skipped else 0
    if not any(w[2] or w[3] for w in work):
        log('\nnothing to generate')
        return 1 if skipped else 0

    # Load the model before writing anything, so a bad checkpoint leaves no settings behind
    model = None
    if any(w[2] for w in work):
        import torch
        if not torch.cuda.is_available():
            sys.exit('ROID-AI needs a CUDA GPU (softsplat is a CUDA kernel)')
        torch.set_num_threads(args.threads)
        import torchvision.transforms as TF
        from models.ROIDAI import MEAN, STD
        from models.sw_sgm.sgm import run_sgm
        from train.roi_texture import roi_tensor_from_pair
        cv2.setNumThreads(args.threads)        # importing sgm sets it to 1
        device = torch.device('cuda')
        model = load_model(args.ckpt, device)

    jobs = []
    for plan, settings, todo, keys_todo in work:
        try:
            prepare_folder(plan, settings, keys_todo, args)
        except Exception as exc:                    # noqa: BLE001
            if isinstance(exc, OSError) and exc.errno in DISK_ERRORS:
                sys.exit(f'disk full or read-only while writing {plan["out"]}: {exc}')
            log(f"   {plan['src']} skipped: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            skipped.append(plan['src'])
            continue
        jobs += [(plan, p) for p in todo]
    if not jobs:
        if skipped:
            log(f'\n{len(skipped)} folder(s) skipped: ' + ', '.join(skipped))
            return 1
        log('\nkey frames written; no in-betweens to generate')
        return 0

    # Frames in first-use order, and how many pairs use each
    frame_order, uses = [], {}
    for _, p in jobs:
        for f in (p['a'], p['b']):
            if f not in uses:
                frame_order.append(f)
            uses[f] = uses.get(f, 0) + 1
    segmenter = Segmenter(frame_order, uses, args.workers)

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    to_tensor, normalize = TF.ToTensor(), TF.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    log(f'\ncheckpoint {args.ckpt} ({sha}) on {torch.cuda.get_device_name(0)}')
    log(f"{len(jobs)} pairs, {sum(len(p['outs']) for _, p in jobs)} frames to generate, "
        f'{args.workers} segmentation workers\n')

    def to_input(rgb):
        x = torch.from_numpy(rgb).to(device).permute(2, 0, 1).float().div(255.0)[None]
        return ((x - mean) / std).contiguous()

    def to_bgr(out, size):
        rgb = ((out.float() + mean).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        return to_source(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), size)

    start, done_times, failed, stopped = time.time(), [], [], False
    try:
        for n, (plan, pair) in enumerate(jobs, 1):
            t0 = time.time()
            label = f"{os.path.basename(plan['out'])}: {os.path.basename(pair['a'])} + {os.path.basename(pair['b'])}"
            try:
                sgm0, model0, lab0, size0 = segmenter.get(pair['a'])
                sgm1, model1, lab1, _ = segmenter.get(pair['b'])
                t_seg = time.time() - t0
                with torch.no_grad():
                    # fpn is passed only so run_sgm does not build its own; compute_fpn is off
                    f01, f10, _, _ = run_sgm(None, None, precomputed_seg=(sgm0, sgm1, lab0, lab1),
                                             shared_vgg19=model.flownet.vgg, fpn=model.flownet.fpn,
                                             toTensor=to_tensor, normalize=normalize)
                    t_sgm = time.time() - t0 - t_seg
                    F12i = torch.as_tensor(f01).float()[None].to(device)
                    F21i = torch.as_tensor(f10).float()[None].to(device)
                    rgb0 = cv2.cvtColor(model0, cv2.COLOR_BGR2RGB)
                    rgb1 = cv2.cvtColor(model1, cv2.COLOR_BGR2RGB)
                    I0, I1 = to_input(rgb0), to_input(rgb1)
                    roi = roi_tensor_from_pair(rgb0, rgb1)[None].to(device)
                    for t, path in pair['outs']:
                        out = model(I0, I1, F12i, F21i, t, roi_texture_map=roi)[0]
                        write_image(path, to_bgr(out, size0))
                done_times.append(time.time() - t0)
                eta = (len(jobs) - n) * sum(done_times[-20:]) / len(done_times[-20:])
                log(f"[{n}/{len(jobs)}] {label} -> {len(pair['outs'])} frame(s) in {done_times[-1]:.1f}s "
                    f'(segment wait {t_seg:.1f}s, SGM {t_sgm:.1f}s) | ETA {eta / 60:.0f} min')
            except Exception as exc:                # noqa: BLE001
                failed.append(label)
                log(f'[{n}/{len(jobs)}] {label} FAILED: {type(exc).__name__}: {exc}')
                traceback.print_exc()
                torch.cuda.empty_cache()
                if isinstance(exc, OSError) and exc.errno in DISK_ERRORS:
                    log('disk full or read-only; stopping. Free some space and rerun'
                        + (' without --overwrite' if args.overwrite else '') + ' to continue.')
                    stopped = True
                    break
            finally:
                segmenter.release(pair['a'])
                segmenter.release(pair['b'])
    except KeyboardInterrupt:
        segmenter.close()
        log('\ninterrupted; rerun the same command' + (' without --overwrite' if args.overwrite else '')
            + ' to continue')
        return 130
    segmenter.close()

    attempted = len(jobs) if not stopped else len(done_times) + len(failed)
    log(f'\ndone: {len(done_times)} of {len(jobs)} pairs in {(time.time() - start) / 60:.1f} min')
    if stopped:
        log(f'{len(jobs) - attempted} pairs not attempted')
    if failed:
        log(f'{len(failed)} failed (rerun the same command' + (' without --overwrite' if args.overwrite else '')
            + ' to retry them):')
        for f in failed:
            log(f'   {f}')
    if skipped:
        log(f'{len(skipped)} folder(s) skipped: ' + ', '.join(skipped))
    if args.fill_gaps:
        log(f'make a video with: ffmpeg -framerate 24 -i {os.path.join(args.out_dir, "<folder>", "%d." + args.ext)} '
            f'-c:v libx264 -pix_fmt yuv420p out.mp4')
    else:
        log(f'make a video with: ffmpeg -framerate 24 -i {os.path.join(args.out_dir, "<folder>", "%06d." + args.ext)} '
            f'-c:v libx264 -pix_fmt yuv420p out.mp4')
    return 1 if failed or skipped or stopped else 0


if __name__ == '__main__':
    sys.exit(main())
