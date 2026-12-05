# -*- coding: utf-8 -*-
"""Params and CPU latency (batch 1). python benchmark.py --kind edgeblight"""
import argparse, time
import torch
from edgeblight.model import EdgeBlightNet, build_baseline, count_params

ap = argparse.ArgumentParser()
ap.add_argument("--kind", default="edgeblight"); ap.add_argument("--backbone", default="")
ap.add_argument("--size", type=int, default=224); ap.add_argument("--n", type=int, default=50)
a = ap.parse_args()
torch.set_num_threads(1)
m = (EdgeBlightNet(a.backbone or "edgenext_xx_small", False) if a.kind == "edgeblight"
     else build_baseline(a.backbone or "resnet18", False)).eval()
x, e = torch.randn(1, 3, a.size, a.size), torch.randn(1, 3, a.size, a.size)
f = (lambda: m(x, e)) if a.kind == "edgeblight" else (lambda: m(x))
with torch.no_grad():
    for _ in range(5): f()
    t = time.perf_counter()
    for _ in range(a.n): f()
ms = (time.perf_counter() - t) / a.n * 1000
print(f"{a.kind}: {count_params(m):.2f} M params, {ms:.1f} ms/img (CPU, 1 thread, {a.size}px)")
