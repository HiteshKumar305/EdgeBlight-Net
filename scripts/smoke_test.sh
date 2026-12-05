#!/usr/bin/env bash
# End-to-end check on cartoon data (NOT real results). Run from project root. Needs torch + timm.
set -e
python tools/make_fake_data.py --out data/smoke_raw/fake --n 30
python tools/prepare_dataset.py --raw data/smoke_raw --out data/smoke_manifest.csv
python tools/poisson_blend.py --manifest data/smoke_manifest.csv --out data/smoke_aug.csv --synth-dir data/smoke_synth --n 20
python train.py --manifest data/smoke_aug.csv --kind edgeblight --out runs/smoke_eb --epochs 2 --no-pretrained --bs 8 --workers 0
python train.py --manifest data/smoke_aug.csv --kind baseline --out runs/smoke_base --epochs 2 --no-pretrained --bs 8 --workers 0
python evaluate.py --run runs/smoke_eb --manifest data/smoke_aug.csv --kind edgeblight >/dev/null
python evaluate.py --run runs/smoke_base --manifest data/smoke_aug.csv --kind baseline >/dev/null
python benchmark.py --kind edgeblight --n 5
echo "SMOKE TEST PASSED"
