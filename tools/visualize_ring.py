# -*- coding: utf-8 -*-
"""Make the slide figure: original leaf | lesion | annular ring (red). No torch needed.
Usage: python tools/visualize_ring.py --img leaf.jpg [--mask mask.png] --out ring_figure.png"""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from edgeblight.morph import pseudo_lesion_mask, extract_ring, overlay_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--mask", default="")
    ap.add_argument("--out", default="ring_figure.png")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--erode", type=int, default=5)
    a = ap.parse_args()
    img = cv2.cvtColor(cv2.imread(a.img), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (a.size, a.size), interpolation=cv2.INTER_AREA)
    if a.mask:
        m = cv2.imread(a.mask, 0)
        lesion = (cv2.resize(m, (a.size, a.size), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    else:
        lesion = pseudo_lesion_mask(img)
    ring, core, dead = extract_ring(img, lesion, erode_r=a.erode)
    panels = [img, overlay_mask(img, lesion, (255, 200, 0)), overlay_mask(img, ring, (255, 0, 0))]
    labels = ["Original leaf", "Lesion mask", "Annular ring (red)"]
    out = []
    for p, t in zip(panels, labels):
        p = p.copy()
        cv2.putText(p, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 3)
        cv2.putText(p, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 1)
        out.append(p)
    cv2.imwrite(a.out, cv2.cvtColor(np.concatenate(out, 1), cv2.COLOR_RGB2BGR))
    print("saved", a.out, "| ring area fraction:", round(float(ring.mean()), 4))


if __name__ == "__main__":
    main()
