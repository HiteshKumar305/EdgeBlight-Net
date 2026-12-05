# -*- coding: utf-8 -*-
"""Generate semi-synthetic co-infection images with Poisson seamless cloning (Perez et al., 2003).

A lesion patch of one disease is cloned onto a leaf of the other disease. Only TRAIN-split single-disease
images are used as bases/donors, so nothing from val/test leaks in. Output rows are tagged
synthetic=1, split=train, eb=1, lb=1 and carry a known severity (EB area fraction).
"""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from edgeblight.morph import pseudo_lesion_mask  # noqa: E402

S = 256


def load(path, mask_path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
    if isinstance(mask_path, str) and mask_path:
        m = cv2.imread(mask_path, 0)
        m = (cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    else:
        m = pseudo_lesion_mask(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return img, m


def largest_patch(img, m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
    pad = 4
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(S, x + w + pad), min(S, y + h + pad)
    pm = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
    pm = cv2.dilate(pm, np.ones((5, 5), np.uint8))
    return img[y0:y1, x0:x1].copy(), pm


def blend(base, base_m, donor, donor_m, rng):
    got = largest_patch(donor, donor_m)
    if got is None or base_m.sum() == 0:
        return None
    patch, pm = got
    scale = rng.uniform(.15, .35) * S / max(patch.shape[:2])
    nw, nh = max(8, int(patch.shape[1] * scale)), max(8, int(patch.shape[0] * scale))
    patch = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA)
    pm = cv2.resize(pm, (nw, nh), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(base_m)
    j = rng.integers(len(ys))
    cx = int(np.clip(xs[j] + rng.integers(-nw // 2, nw // 2 + 1), nw // 2 + 2, S - nw // 2 - 3))
    cy = int(np.clip(ys[j] + rng.integers(-nh // 2, nh // 2 + 1), nh // 2 + 2, S - nh // 2 - 3))
    try:
        out = cv2.seamlessClone(patch, base, pm * 255, (cx, cy), cv2.NORMAL_CLONE)
    except cv2.error:
        return None
    pasted = np.zeros((S, S), np.uint8)
    y0, x0 = cy - nh // 2, cx - nw // 2
    pasted[y0:y0 + nh, x0:x0 + nw] = pm  # cx, cy are clipped so the patch always fits
    overlap = int((pasted & base_m).sum())
    a_base = int(base_m.sum()) - overlap
    a_paste = int(pasted.sum())
    return out, np.maximum(base_m, pasted), a_base, a_paste


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--out", default="data/manifest_aug.csv")
    ap.add_argument("--synth-dir", default="data/synthetic")
    ap.add_argument("--n", type=int, default=410)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    df = pd.read_csv(a.manifest)
    tr = df[(df.split == "train") & (df.synthetic == 0)]
    eb = tr[(tr.eb == 1) & (tr.lb == 0)].reset_index(drop=True)
    lb = tr[(tr.eb == 0) & (tr.lb == 1)].reset_index(drop=True)
    if eb.empty or lb.empty:
        raise SystemExit("Need train images of both Early-only and Late-only blight.")
    out_dir = Path(a.synth_dir)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    rows, tries = [], 0
    while len(rows) < a.n and tries < a.n * 20:
        tries += 1
        eb_first = rng.random() < .5                      # which disease is the "base" leaf
        r_e, r_l = eb.iloc[rng.integers(len(eb))], lb.iloc[rng.integers(len(lb))]
        be, bm = load(r_e.path, r_e["mask"])
        le, lm = load(r_l.path, r_l["mask"])
        res = blend(be, bm, le, lm, rng) if eb_first else blend(le, lm, be, bm, rng)
        if res is None:
            continue
        img, um, a_base, a_paste = res
        a_eb, a_lb = (a_base, a_paste) if eb_first else (a_paste, a_base)
        if a_eb + a_lb == 0:
            continue
        k = len(rows)
        p, mp = out_dir / f"synth_{k:04d}.jpg", out_dir / "masks" / f"synth_{k:04d}.png"
        cv2.imwrite(str(p), img)
        cv2.imwrite(str(mp), um * 255)
        rows.append(dict(path=str(p), mask=str(mp), eb=1, lb=1, sev_eb=a_eb / (a_eb + a_lb),
                         source="poisson", synthetic=1, split="train"))
    pd.concat([df, pd.DataFrame(rows)], ignore_index=True).to_csv(a.out, index=False)
    print(f"generated {len(rows)} synthetic co-infection images in {tries} tries -> {a.out}")


if __name__ == "__main__":
    main()
