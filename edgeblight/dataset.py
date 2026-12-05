# -*- coding: utf-8 -*-
"""PyTorch dataset. Returns image, multi-label y=(EB,LB), severity target and the ring/frequency inputs."""
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .morph import pseudo_lesion_mask, extract_ring, frequency_maps

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class BlightDataset(Dataset):
    def __init__(self, manifest, split, size=224, train=False, use_ring=True):
        df = pd.read_csv(manifest)
        self.df = df[df.split == split].reset_index(drop=True)
        self.size, self.train, self.use_ring = size, train, use_ring

    def __len__(self):
        return len(self.df)

    def _aug(self, img, mask):
        if np.random.rand() < .5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if np.random.rand() < .5:
            img, mask = img[::-1], mask[::-1]
        k = np.random.randint(4)
        img, mask = np.rot90(img, k), np.rot90(mask, k)
        img = np.clip(img.astype(np.float32) * np.random.uniform(.85, 1.15) + np.random.uniform(-12, 12), 0, 255)
        return np.ascontiguousarray(img.astype(np.uint8)), np.ascontiguousarray(mask)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.cvtColor(cv2.imread(r.path), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if isinstance(r["mask"], str) and r["mask"]:
            m = cv2.imread(r["mask"], 0)
            mask = (cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        else:
            mask = pseudo_lesion_mask(img) if (r.eb or r.lb) else np.zeros(img.shape[:2], np.uint8)
        if self.train:
            img, mask = self._aug(img, mask)
        if self.use_ring:
            ring, _, _ = extract_ring(img, mask)
        else:
            ring = np.zeros_like(mask)
        hf, lf = frequency_maps(img)
        extra = np.stack([ring.astype(np.float32), hf / (hf.max() + 1e-6), lf / 255.0], 0)
        x = ((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
        y = np.array([r.eb, r.lb], np.float32)
        # severity target: EB fraction. real = ground truth for co-infected (synthetic known / manual); single-disease = trivial 1 or 0
        if r.eb == 1 and r.lb == 1:
            has = not np.isnan(r.sev_eb)
            sev, real = (float(r.sev_eb) if has else 0.5), True
        elif r.eb == 1:
            has, sev, real = True, 1.0, False
        elif r.lb == 1:
            has, sev, real = True, 0.0, False
        else:
            has, sev, real = False, 0.0, False
        return dict(img=torch.from_numpy(x), extra=torch.from_numpy(extra), y=torch.from_numpy(y),
                    sev=torch.tensor(sev, dtype=torch.float32), has_sev=torch.tensor(has),
                    sev_real=torch.tensor(real), synthetic=torch.tensor(int(r.synthetic)))


def balanced_sampler(ds):
    g = (ds.df.eb * 2 + ds.df.lb).values
    cnt = np.bincount(g, minlength=4).astype(np.float64)
    w = 1.0 / np.maximum(cnt[g], 1)
    return WeightedRandomSampler(torch.tensor(w), num_samples=len(ds), replacement=True)
