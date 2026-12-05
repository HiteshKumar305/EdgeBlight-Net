# -*- coding: utf-8 -*-
"""Collect runs/*/test_metrics.json into results_table.md. python compare.py runs"""
import json, sys
from pathlib import Path
rows = []
for p in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else "runs").glob("*/test_metrics.json")):
    r = json.load(open(p)); g = r.get("gated_test", r["no_gate"]); n = r["no_gate"]
    rows.append(f"| {p.parent.name} | {n['mAP']:.3f} | {n['hamming_loss']:.3f} | {n['coinfected_both_detected']:.3f} | "
                f"{n['severity_mae_real']:.3f} | {g['mAP']:.3f} | {g['exit_rate']:.2f} |")
hdr = ("| run | mAP | Hamming | co-inf. both found | sev. MAE (real) | gated mAP | exit rate |\n"
       "|---|---|---|---|---|---|---|\n")
Path("results_table.md").write_text(hdr + "\n".join(rows) + "\n"); print(hdr + "\n".join(rows))
