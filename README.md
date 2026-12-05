# EdgeBlight-Net — Potato Early/Late Blight co-occurrence + severity (compressed, uncertainty-gated)

## Status (read first)
- Tested here (no torch): dataset manifest, Poisson blending, ring extraction, metrics/gate (NumPy).
- NOT tested here: `model.py`, `train.py`, `evaluate.py`, `benchmark.py` (the authoring sandbox had no torch). Run `bash scripts/smoke_test.sh` on Colab/GPU first; fix any error before real training.
- No results are included. Report only what `evaluate.py` prints. The 70% early-exit rate is a target, not a guarantee.

## Steps
1. `pip install -r requirements.txt`
2. Download datasets into `data/raw/<source>/<class_folder>/` (class folder name must contain early / late / health / both):
   PlantVillage (potato), PLD Pakistan, PlantDoc (potato), PlantSeg (potato; put masks in `data/raw/plantseg/masks/<stem>.png`).
3. `python tools/prepare_dataset.py` → `data/manifest.csv` (70/15/15 split, stratified per source/class). Check the printed counts and update the report/PPT (7,200 was a plan).
4. `python tools/poisson_blend.py --n 410` → `data/manifest_aug.csv` (synthetic co-infection, TRAIN only).
5. `python train.py --kind edgeblight --out runs/edgeblight` and `python train.py --kind baseline --out runs/baseline`
   Ablations: `--no-ring`, `--no-ca` (different `--out`).
6. `python evaluate.py --run runs/edgeblight` (and `--kind baseline --run runs/baseline`; add `--no-ring/--no-ca` to match the ablation), `python benchmark.py`, `python compare.py runs`.
7. `python tools/visualize_ring.py --img leaf.jpg --out ring_figure.png` → slide figure.

## Honest caveats
- Public data has no real co-infected leaves. Val/test co-infection numbers need a small set you label yourself (put them in a folder named `both`); otherwise `prepare_dataset.py` warns and overlap metrics are NaN.
- Severity ground truth exists only for synthetic images (and any you annotate); `severity_mae_real` reports those separately from the trivial 0/1 single-disease cases.
- Synthetic images are train-only; val/test are 100% real.
- Pseudo lesion masks (colour thresholds) are weak labels and can pick up soil; use PlantSeg masks where available.
