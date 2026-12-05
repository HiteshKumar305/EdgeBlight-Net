# -*- coding: utf-8 -*-
"""Build manifest.csv (one row per image) with a 70/15/15 stratified split.

Expected raw layout (rename your downloaded folders to match; class folder names are matched by keyword):
    data/raw/<source>/<class_folder>/*.jpg      class_folder contains: early -> Early Blight, late -> Late Blight,
                                                 health -> Healthy, both|coinf|mixed -> co-infected
    data/raw/<source>/masks/<same_stem>.png     OPTIONAL lesion mask (e.g. PlantSeg); any non-zero pixel = lesion
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def classify(name):
    n = name.lower()
    if re.search(r"both|co[-_ ]?inf|mixed", n):
        return 1, 1
    if "early" in n:
        return 1, 0
    if "late" in n:
        return 0, 1
    if "health" in n:
        return 0, 0
    return None


def find_mask(src_dir, stem):
    for ext in (".png", ".jpg", ".bmp"):
        p = src_dir / "masks" / (stem + ext)
        if p.exists():
            return str(p)
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/manifest.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-per-group", type=int, default=0, help="cap images per (source,class); 0 = no cap")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rows = []
    for src in sorted(p for p in Path(a.raw).iterdir() if p.is_dir()):
        for cdir in sorted(p for p in src.iterdir() if p.is_dir()):
            lab = classify(cdir.name)
            if lab is None:
                continue
            for f in sorted(cdir.rglob("*")):
                if f.suffix.lower() in IMG_EXT:
                    rows.append(dict(path=str(f), mask=find_mask(src, f.stem), eb=lab[0], lb=lab[1],
                                     sev_eb=np.nan, source=src.name, synthetic=0))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No images found under {a.raw}. Check the layout in this file's docstring.")
    df["split"] = ""
    for _, idx in df.groupby(["source", "eb", "lb"]).groups.items():
        idx = np.array(list(idx))
        rng.shuffle(idx)
        if a.max_per_group:
            drop = idx[a.max_per_group:]
            df = df.drop(index=drop)
            idx = idx[: a.max_per_group]
        n = len(idx)
        n_val = max(1, round(.15 * n)) if n >= 3 else 0
        n_test = max(1, round(.15 * n)) if n >= 3 else 0
        df.loc[idx[:n_test], "split"] = "test"
        df.loc[idx[n_test:n_test + n_val], "split"] = "val"
        df.loc[idx[n_test + n_val:], "split"] = "train"
    df = df.reset_index(drop=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    summ = df.groupby(["split", "source", "eb", "lb"]).size().reset_index(name="n")
    print(summ.to_string(index=False))
    print("\nTotals:", df["split"].value_counts().to_dict())
    for sp in ("val", "test"):
        if not ((df.split == sp) & (df.eb == 1) & (df.lb == 1)).any():
            print(f"WARNING: no real co-infected images in '{sp}' - overlap results cannot be measured there.")
    json.dump(df["split"].value_counts().to_dict(), open(Path(a.out).with_suffix(".counts.json"), "w"))
    print("manifest written to", a.out)


if __name__ == "__main__":
    main()
