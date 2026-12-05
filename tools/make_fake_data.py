# -*- coding: utf-8 -*-
"""Make cartoon leaf images so the whole pipeline can be smoke-tested without the real datasets.
NOT real data - never use for reported results."""
import argparse
from pathlib import Path
import cv2
import numpy as np


def leaf(rng, size=256):
    img = np.full((size, size, 3), 200, np.uint8) + rng.integers(-10, 10, (size, size, 3)).astype(np.int16).clip(-10, 10).astype(np.uint8) * 0
    img = np.clip(img.astype(np.int16) + rng.integers(-10, 10, (size, size, 3)), 0, 255).astype(np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), (int(size * .42), int(size * .34)), rng.integers(-30, 30), 0, 360,
                (int(rng.integers(30, 60)), int(rng.integers(110, 150)), int(rng.integers(30, 60))), -1)
    return img


def early_blight(img, mask, rng):
    s = img.shape[0]
    cx, cy = int(rng.integers(s * .3, s * .7)), int(rng.integers(s * .35, s * .65))
    r = int(rng.integers(s * .06, s * .12))
    for k, col in zip(range(4, 0, -1), [(120, 80, 40), (90, 60, 30), (110, 75, 40), (50, 35, 20)]):
        cv2.circle(img, (cx, cy), int(r * k / 4), col, -1)
    cv2.circle(mask, (cx, cy), r, 1, -1)
    return cx, cy, r


def late_blight(img, mask, rng, near=None):
    s = img.shape[0]
    cx, cy = (int(rng.integers(s * .3, s * .7)), int(rng.integers(s * .35, s * .65))) if near is None else near
    r = int(rng.integers(s * .06, s * .12))
    halo = np.zeros(img.shape[:2], np.float32)
    cv2.circle(halo, (cx, cy), int(r * 1.5), 1.0, -1)
    halo = cv2.GaussianBlur(halo, (0, 0), 6)[..., None]
    img[:] = (img * (1 - .5 * halo) + np.array([170, 190, 120]) * .5 * halo).astype(np.uint8)
    cv2.ellipse(img, (cx, cy), (r, int(r * .8)), int(rng.integers(0, 180)), 0, 360, (35, 30, 25), -1)
    cv2.circle(mask, (cx, cy), r, 1, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/smoke_raw/fake")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for cls in ["healthy", "early_blight", "late_blight", "both"]:
        (out / cls).mkdir(exist_ok=True)
        for i in range(a.n):
            img, mask = leaf(rng), np.zeros((256, 256), np.uint8)
            if cls in ("early_blight", "both"):
                cx, cy, r = early_blight(img, mask, rng)
            if cls == "late_blight":
                late_blight(img, mask, rng)
            if cls == "both":
                late_blight(img, mask, rng, near=(cx + int(r * 1.2), cy + int(r * .6)))
            stem = f"{cls}_{i:03d}"
            cv2.imwrite(str(out / cls / f"{stem}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if mask.any():
                cv2.imwrite(str(out / "masks" / f"{stem}.png"), mask * 255)
    print("fake data written to", out)


if __name__ == "__main__":
    main()
