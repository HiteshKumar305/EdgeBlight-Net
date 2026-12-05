# -*- coding: utf-8 -*-
"""Evaluate a trained run on the held-out test split; tau for the entropy gate is chosen on VAL.
python evaluate.py --run runs/edgeblight --kind edgeblight --target-exit 0.7"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from edgeblight.dataset import BlightDataset
from edgeblight.model import EdgeBlightNet, build_baseline
from edgeblight.metrics import collect_raw, compute_metrics, apply_gate, norm_entropy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", default="data/manifest_aug.csv")
    ap.add_argument("--kind", default="edgeblight")
    ap.add_argument("--backbone", default="")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--target-exit", type=float, default=0.7, help="desired early-exit rate used to pick tau on val")
    ap.add_argument("--no-ring", action="store_true")
    ap.add_argument("--no-ca", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.kind == "edgeblight":
        model = EdgeBlightNet(a.backbone or "edgenext_xx_small", False, not a.no_ring, not a.no_ca)
    else:
        model = build_baseline(a.backbone or "resnet18", False)
    model.load_state_dict(torch.load(Path(a.run) / "best.pt", map_location=dev)); model.to(dev)
    mk = lambda s: DataLoader(BlightDataset(a.manifest, s, a.size, False, not a.no_ring), 32, num_workers=2)
    val, test = collect_raw(model, mk("val"), dev, a.kind), collect_raw(model, mk("test"), dev, a.kind)
    res = {}
    def run(raw, tau):
        prob, sev, ex = apply_gate(raw, tau)
        m = compute_metrics(raw["y"], prob, sev, raw["sev_true"], raw["sev_has"], raw["sev_real"])
        m["exit_rate"] = float(ex.mean()); return m
    res["no_gate"] = run(test, 0)
    if val.get("p_early") is not None:
        ent = norm_entropy(val["p_early"]); tau = float(np.quantile(ent, a.target_exit))
        # tau is lowered until val mAP loss vs. no-gate is <= 1 point (never exceeds the target-exit quantile)
        base = run(val, 0)["mAP"]
        while tau > 1e-4 and not np.isnan(base) and base - run(val, tau)["mAP"] > 0.01:
            tau *= 0.8
        res["tau"] = tau
        res["gated_val"] = run(val, tau); res["gated_test"] = run(test, tau)
    json.dump(res, open(Path(a.run) / "test_metrics.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
