# -*- coding: utf-8 -*-
"""Multi-label metrics + the entropy gate in NumPy (torch is imported lazily)."""
import numpy as np
from sklearn.metrics import average_precision_score


def norm_entropy(p3):
    """Shannon entropy of a 3-class distribution, normalised to [0, 1]."""
    p = np.clip(p3, 1e-9, 1.0)
    return -(p * np.log(p)).sum(1) / np.log(p3.shape[1])


def apply_gate(raw, tau):
    """raw: dict(prob (N,2), sev (N,), p_early (N,3) or None). tau<=0 or no early head -> no exit."""
    prob, sev = raw["prob"].copy(), raw["sev"].copy()
    exit_mask = np.zeros(len(prob), dtype=bool)
    if tau and tau > 0 and raw.get("p_early") is not None:
        pe = raw["p_early"]
        exit_mask = norm_entropy(pe) < tau
        early_multi = np.stack([pe[:, 1], pe[:, 2]], 1)           # healthy -> both low
        frac = pe[:, 1] / (pe[:, 1] + pe[:, 2] + 1e-6)
        prob = np.where(exit_mask[:, None], early_multi, prob)
        sev = np.where(exit_mask, frac, sev)
    return prob, sev, exit_mask


def compute_metrics(y, prob, sev_pred, sev_true, sev_has, sev_real, thr=0.5):
    """y (N,2) in {0,1}; prob (N,2); sev_* (N,); sev_has/sev_real boolean (N,)."""
    y = np.asarray(y).astype(int)
    pred = (prob >= thr).astype(int)
    names = ["early_blight", "late_blight"]
    res = {"per_class": {}}
    aps = []
    for c, n in enumerate(names):
        ap = average_precision_score(y[:, c], prob[:, c]) if y[:, c].sum() > 0 else float("nan")
        tp = int(((pred[:, c] == 1) & (y[:, c] == 1)).sum())
        fp = int(((pred[:, c] == 1) & (y[:, c] == 0)).sum())
        fn = int(((pred[:, c] == 0) & (y[:, c] == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        res["per_class"][n] = {"AP": ap, "precision": p, "recall": r, "f1": f1, "support": int(y[:, c].sum())}
        aps.append(ap)
    res["mAP"] = float(np.nanmean(aps)) if not np.all(np.isnan(aps)) else float("nan")
    res["hamming_loss"] = float((pred != y).mean())
    res["exact_match"] = float((pred == y).all(1).mean())
    both = (y[:, 0] == 1) & (y[:, 1] == 1)
    res["n_coinfected"] = int(both.sum())
    res["coinfected_both_detected"] = float((pred[both] == 1).all(1).mean()) if both.any() else float("nan")
    # severity (EB fraction in [0,1]); real = manually / synthetically known, not the trivial 1/0
    m_real = sev_has & sev_real
    m_triv = sev_has & ~sev_real
    res["severity_mae_real"] = float(np.abs(sev_pred[m_real] - sev_true[m_real]).mean()) if m_real.any() else float("nan")
    res["severity_mae_single"] = float(np.abs(sev_pred[m_triv] - sev_true[m_triv]).mean()) if m_triv.any() else float("nan")
    res["n_severity_real"] = int(m_real.sum())
    return res


def collect_raw(model, loader, device, kind):
    """Run the model once over a loader and return everything needed for gating / metrics."""
    import torch
    model.eval()
    out = {k: [] for k in ["y", "prob", "sev", "p_early", "sev_true", "sev_has", "sev_real"]}
    with torch.no_grad():
        for b in loader:
            x = b["img"].to(device)
            if kind == "edgeblight":
                o = model(x, b["extra"].to(device))
                out["prob"].append(torch.sigmoid(o["cls_logits"]).cpu().numpy())
                out["sev"].append(torch.softmax(o["sev_logits"], 1)[:, 0].cpu().numpy())
                out["p_early"].append(torch.softmax(o["early_logits"], 1).cpu().numpy())
            else:
                p = torch.softmax(model(x), 1).cpu().numpy()
                out["prob"].append(p[:, 1:3])
                out["sev"].append(p[:, 1] / (p[:, 1] + p[:, 2] + 1e-6))
            out["y"].append(b["y"].numpy())
            out["sev_true"].append(b["sev"].numpy())
            out["sev_has"].append(b["has_sev"].numpy())
            out["sev_real"].append(b["sev_real"].numpy())
    raw = {k: np.concatenate(v) for k, v in out.items() if len(v)}
    raw.setdefault("p_early", None)
    return raw
