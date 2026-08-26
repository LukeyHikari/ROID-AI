"""
checkpoint.py -- checkpoint I/O shared by all three training parts.

Two jobs, both driven by how this project is actually run:

**Crash-safe periodic saves.** `atomic_save` / `load_newest_valid` keep a
training run resumable even if the process dies mid-write.

**Phase handoff.** The three parts are separate runs joined only by a file,
and that file may cross machines (or Google Cloud projects, when phases are
split across accounts). `export_final` writes the one artifact a downstream
phase needs:

    Part 1  ->  rfr_final.pth      -> train/qvi_960.py --rfr_ckpt
    Part 2  ->  roidai_part2.pth   -> train/atd_12k.py --part2_ckpt
    Part 3  ->  roidai_final.pth   -> evaluation / inference

An export differs from a periodic checkpoint in three ways that matter for a
handoff:

- **Weights only.** Optimizer and scheduler state exist to resume *this* run
  and are meaningless to the next phase. Dropping them roughly halves the
  transfer (Part 2: ~135 MB -> ~92 MB, Part 3: ~166 MB -> ~92 MB).
- **Provenance.** Which phase produced it, at which epoch/step, from which
  upstream checkpoint, and when. A `.pth` arriving from a collaborator is
  otherwise unidentifiable.
- **A SHA-256 of the file.** Printed on export and again on load, so the
  receiver can confirm the transfer was complete rather than discovering a
  truncated upload part-way into a paid run.

The exported container carries the weights under BOTH `state_dict` and
`model`, because the two downstream loaders look for different keys.
`torch.save` pickles the shared reference once, so this costs no extra bytes.
"""

import datetime
import glob
import hashlib
import os
import time

import torch


def atomic_save(obj, path, critical=True, attempts=25, delay=0.4):
    """Write a checkpoint so a crash mid-write cannot corrupt it.

    `torch.save` straight to the destination leaves a truncated file if the
    process dies during the write. Auto-resume then picks that file because it
    is the newest, and every restart crashes on load. Write to a sibling temp
    file and rename: `os.replace` is atomic within a filesystem, so the
    destination is either the old checkpoint or the complete new one.

    The rename is retried because on Windows it raises `PermissionError`
    (WinError 32) when anything else holds the file open -- a virus scanner
    reading a freshly written 166 MB checkpoint is enough, and that killed a
    run during testing. POSIX rename has no such restriction, so on Linux the
    first attempt always succeeds and the retry loop costs nothing.

    `critical=False` marks a periodic save: if the rename never succeeds, warn
    and carry on rather than ending a multi-day run over one skipped
    checkpoint -- the next save will write it. Handoff exports keep
    `critical=True`, since silently not producing them is worse.

    Returns True if the checkpoint was committed.
    """
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:
            if attempt < attempts - 1:
                time.sleep(delay)
    if critical:
        raise RuntimeError(
            f"could not commit {path} after {attempts} attempts -- the "
            f"destination or {os.path.basename(tmp)} is held open by another "
            f"process (on Windows, typically a virus scanner)."
        )
    print(f"  WARNING: could not commit {path}; leaving {os.path.basename(tmp)} "
          f"in place and continuing. The next periodic save will retry.")
    return False


def load_newest_valid(candidates, map_location):
    """Load the newest checkpoint that actually reads back.

    Falls back to the next-newest rather than refusing to start, which covers
    a file truncated by a crash, a full disk, or an incomplete upload.
    Returns ``(path, checkpoint)`` or ``(None, None)``.
    """
    for path in candidates:
        try:
            return path, torch.load(path, map_location=map_location,
                                    weights_only=False)
        except Exception as exc:                    # noqa: BLE001
            print(f"  WARNING: {path} is unreadable ({type(exc).__name__}: "
                  f"{exc}); trying the previous checkpoint")
    return None, None


def numbered_checkpoints(checkpoint_dir, prefix=''):
    """Numbered checkpoints in a directory, newest first.

    Matches ``<prefix><n>.pth`` (Part 1 uses ``<name>_<step>.pth``, Parts 2-3
    use ``<epoch>.pth``). Unnumbered files are ignored -- they carry no
    step/epoch to resume from.
    """
    found = []
    for path in glob.glob(os.path.join(checkpoint_dir, f"{prefix}*.pth")):
        stem = os.path.splitext(os.path.basename(path))[0]
        suffix = stem[len(prefix):] if prefix else stem
        if suffix.isdigit():
            found.append((int(suffix), path))
    return [p for _, p in sorted(found, reverse=True)]


def prune_checkpoints(checkpoint_dir, keep_last, prefix=''):
    """Delete all but the newest ``keep_last`` numbered checkpoints.

    One save per epoch (Parts 2-3) or per ``--save_freq`` steps (Part 1) grows
    without bound otherwise: Part 2's 200 epochs at ~135 MB is ~26 GB. Exports
    and unnumbered finals are never touched.
    """
    if keep_last <= 0:
        return
    for path in numbered_checkpoints(checkpoint_dir, prefix)[keep_last:]:
        try:
            os.remove(path)
        except OSError as exc:                      # noqa: PERF203
            print(f"  WARNING: could not prune {path}: {exc}")


def sha256_file(path, chunk=1 << 20):
    """SHA-256 of a file, read in chunks so a 200 MB checkpoint is cheap."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def extract_state(ckpt):
    """Pull a weight dict out of any container this project writes.

    Periodic saves use `model` (Part 1) or `state_dict` (Parts 2-3), exports
    carry both, and a bare state_dict has neither. Accepting all three means a
    handoff file works regardless of which phase produced it.
    """
    if not isinstance(ckpt, dict):
        raise TypeError(f"expected a checkpoint dict, got {type(ckpt).__name__}")
    for key in ('state_dict', 'model'):
        if key in ckpt and isinstance(ckpt[key], dict):
            return ckpt[key]
    return ckpt


def export_final(path, state_dict, phase, progress, source=None, args=None):
    """Write the weights-only handoff artifact for the next phase.

    Parameters
    ----------
    path : str
        Destination. Unnumbered, so `prune_checkpoints` never removes it.
    state_dict : dict
        Weights. Detached to CPU so the file loads on any device.
    phase : str
        e.g. ``'part1-stageA'``, ``'part2-qvi960'``, ``'part3-atd12k'``.
    progress : dict
        ``{'step': n}`` or ``{'epoch': n}`` -- where the run finished.
    source : str or None
        The upstream checkpoint this phase started from, so a handoff chain
        can be traced back.
    """
    cpu_state = {k: v.detach().cpu() if torch.is_tensor(v) else v
                 for k, v in state_dict.items()}
    payload = {
        # Both keys, one shared object -- the two downstream loaders look for
        # different names and pickle stores the reference once.
        'state_dict': cpu_state,
        'model': cpu_state,
        'phase': phase,
        'progress': dict(progress),
        'source': source,
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'args': dict(args) if args else None,
    }
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    atomic_save(payload, path)
    digest = sha256_file(path)
    size_mb = os.path.getsize(path) / 1024 ** 2
    print(f"\n  handoff artifact: {path}")
    print(f"    phase    {phase}  {progress}")
    print(f"    size     {size_mb:.1f} MB   (weights only, no optimizer state)")
    print(f"    sha256   {digest}")
    return digest


def describe_loaded(path, ckpt):
    """Print what a loaded handoff file actually is, and its hash.

    The receiving phase prints the same SHA-256 the sender did, so a
    truncated or corrupted transfer is caught before a paid run starts rather
    than part-way through it.
    """
    if isinstance(ckpt, dict) and ckpt.get('phase'):
        print(f"    from     {ckpt['phase']}  {ckpt.get('progress')}"
              f"  created {ckpt.get('created')}")
        if ckpt.get('source'):
            print(f"    chain    {ckpt['source']}")
    try:
        print(f"    sha256   {sha256_file(path)}")
    except OSError:
        pass
