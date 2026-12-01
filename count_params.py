import time

t0 = time.time()
import torch
print(f"import torch: {time.time() - t0:.1f}s")

t = time.time()
from models.ROIDAI import ROIDAI   # EDIT: wherever the file lives, e.g. models/ROIDAI.py
print(f"import model: {time.time() - t:.1f}s")

t = time.time()
model = ROIDAI()                   # EDIT: pass args=... if FPNRFR needs it (see below)
print(f"construct: {time.time() - t:.1f}s")


def count(m, trainable_only=False):
    return sum(p.numel() for p in m.parameters()
               if p.requires_grad or not trainable_only)


def fmt(m):
    tot, tr = count(m), count(m, True)
    return f"{tot / 1e6:7.3f}M total | {tr / 1e6:7.3f}M trainable | {(tot - tr) / 1e6:7.3f}M frozen"


print(f"\nTOTAL: {fmt(model)}")

print("\nTop-level breakdown:")
for name, m in model.named_children():
    print(f"  {name:12s} [{type(m).__name__}] {fmt(m)}")

print("\nInside flownet:")
for name, m in model.flownet.named_children():
    print(f"  {name:14s} [{type(m).__name__}] {fmt(m)}")

print("\nGridNet / ConvGRU modules:")
for name, m in model.named_modules():
    cls = type(m).__name__.lower()
    if any(k in cls for k in ("gridnet", "convgru")):
        print(f"  {name or '<root>'} [{type(m).__name__}] {fmt(m)}")

extra = sum(p.numel() for n, p in model.named_parameters() if "." not in n)
print(f"\nBare parameters on ROIDAI itself (blend_gate etc.): {extra}")
print(f"Total wall time: {time.time() - t0:.1f}s")