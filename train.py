# -*- coding: utf-8 -*-
"""Train EdgeBlight-Net (or the 3-class softmax baseline).
python train.py --manifest data/manifest_aug.csv --kind edgeblight --out runs/edgeblight --epochs 30"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from edgeblight.dataset import BlightDataset, balanced_sampler
from edgeblight.model import EdgeBlightNet, build_baseline, count_params
from edgeblight.metrics import collect_raw, compute_metrics


def soft_target(y):
    s = y.sum(1, keepdim=True)
    t = torch.cat([(s == 0).float(), y], 1)
    return t / t.sum(1, keepdim=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest_aug.csv")
    ap.add_argument("--kind", default="edgeblight", choices=["edgeblight", "baseline"])
    ap.add_argument("--backbone", default="")
    ap.add_argument("--out", default="runs/edgeblight")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-ring", action="store_true")
    ap.add_argument("--no-ca", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    is_eb = a.kind == "edgeblight"
    if is_eb:
        model = EdgeBlightNet(a.backbone or "edgenext_xx_small", not a.no_pretrained, not a.no_ring, not a.no_ca)
    else:
        model = build_baseline(a.backbone or "resnet18", not a.no_pretrained)
    model.to(dev)
    print(f"params: {count_params(model):.2f} M | device {dev}")
    tr = BlightDataset(a.manifest, "train", a.size, True, not a.no_ring)
    va = BlightDataset(a.manifest, "val", a.size, False, not a.no_ring)
    tl = DataLoader(tr, a.bs, sampler=balanced_sampler(tr), num_workers=a.workers, drop_last=True)
    vl = DataLoader(va, a.bs, shuffle=False, num_workers=a.workers)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl))
    best, log = -1, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0
        for b in tl:
            x, y = b["img"].to(dev), b["y"].to(dev)
            if is_eb:
                o = model(x, b["extra"].to(dev))
                loss = F.binary_cross_entropy_with_logits(o["cls_logits"], y)
                loss = loss + 0.5 * F.cross_entropy(o["early_logits"], soft_target(y).to(dev))   # soft targets
                has = b["has_sev"].to(dev)
                if has.any():
                    tgt = torch.stack([b["sev"].to(dev), 1 - b["sev"].to(dev)], 1)[has]
                    logp = F.log_softmax(o["sev_logits"][has], 1)
                    loss = loss + 0.5 * -(tgt * logp).sum(1).mean()
            else:
                loss = -(soft_target(y).to(dev) * F.log_softmax(model(x), 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        raw = collect_raw(model, vl, dev, a.kind)
        m = compute_metrics(raw["y"], raw["prob"], raw["sev"], raw["sev_true"], raw["sev_has"], raw["sev_real"])
        score = m["mAP"] if not np.isnan(m["mAP"]) else -m["hamming_loss"]
        log.append(dict(epoch=ep + 1, loss=tot / len(tl), val_mAP=m["mAP"], val_hamming=m["hamming_loss"]))
        print(f"ep {ep+1:02d} loss {tot/len(tl):.4f} val mAP {m['mAP']:.4f} ham {m['hamming_loss']:.4f} ({time.time()-t0:.0f}s)")
        if score > best:
            best = score; torch.save(model.state_dict(), out / "best.pt")
    json.dump(dict(args=vars(a), params_M=count_params(model), log=log), open(out / "train_log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
