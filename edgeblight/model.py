# -*- coding: utf-8 -*-
"""EdgeBlight-Net: compact backbone + Coordinate Attention + ring/frequency branch + dual heads + early exit head.
UNTESTED in the authoring sandbox (no torch there) - run scripts/smoke_test.sh first."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class CoordAtt(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        m = max(8, c // r)
        self.conv1 = nn.Sequential(nn.Conv2d(c, m, 1), nn.BatchNorm2d(m), nn.Hardswish())
        self.ch = nn.Conv2d(m, c, 1)
        self.cw = nn.Conv2d(m, c, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        xh = x.mean(3, keepdim=True)                       # (b,c,h,1)
        xw = x.mean(2, keepdim=True).permute(0, 1, 3, 2)   # (b,c,w,1)
        y = self.conv1(torch.cat([xh, xw], 2))
        yh, yw = torch.split(y, [h, w], 2)
        ah = torch.sigmoid(self.ch(yh))
        aw = torch.sigmoid(self.cw(yw.permute(0, 1, 3, 2)))
        return x * ah * aw


class ExtraBranch(nn.Module):
    """Encodes [ring mask, high-freq map, low-freq saturation map] (3ch) to the final feature width."""
    def __init__(self, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1), nn.BatchNorm2d(16), nn.ReLU(True),
            nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, out_c, 3, 2, 1), nn.BatchNorm2d(out_c), nn.ReLU(True))

    def forward(self, e, size):
        return F.adaptive_avg_pool2d(self.net(e), size)


class EdgeBlightNet(nn.Module):
    def __init__(self, backbone="edgenext_xx_small", pretrained=True, use_ring=True, use_ca=True, use_early=True):
        super().__init__()
        self.body = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(2, 3))
        c_mid, c_last = self.body.feature_info.channels()
        self.use_ring, self.use_early = use_ring, use_early
        self.ca = CoordAtt(c_last) if use_ca else nn.Identity()
        if use_ring:
            self.extra = ExtraBranch(c_last)
            self.fuse = nn.Sequential(nn.Conv2d(2 * c_last, c_last, 1), nn.BatchNorm2d(c_last), nn.ReLU(True))
        self.cls_head = nn.Linear(c_last, 2)     # independent sigmoids: EB, LB
        self.sev_head = nn.Linear(c_last, 2)     # softmax -> (EB share, LB share)
        self.early_head = nn.Linear(c_mid, 3)    # healthy / EB / LB, used by the entropy gate

    def forward(self, x, extra=None):
        f_mid, f_last = self.body(x)
        if self.use_ring and extra is not None:
            f_last = self.fuse(torch.cat([f_last, self.extra(extra, f_last.shape[-2:])], 1))
        f_last = self.ca(f_last)
        g = f_last.mean((2, 3))
        out = dict(cls_logits=self.cls_head(g), sev_logits=self.sev_head(g))
        out["early_logits"] = self.early_head(f_mid.mean((2, 3)))
        return out


def build_baseline(name="resnet18", pretrained=True):
    """Plain 3-class softmax baseline (healthy / early / late) for the comparison table."""
    return timm.create_model(name, pretrained=pretrained, num_classes=3)


def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6
