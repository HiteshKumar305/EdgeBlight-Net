# -*- coding: utf-8 -*-
"""Classical image operations used by EdgeBlight-Net (OpenCV / NumPy only).

These are the NumPy twins of the differentiable torch versions in model.py. They are used for
(1) pseudo lesion masks when no ground-truth mask exists, (2) Poisson blending, (3) slide figures.
"""
import cv2
import numpy as np


def pseudo_lesion_mask(img_rgb, min_area_frac=0.0015):
    """Rough lesion mask from colour (brown / very dark pixels). WEAK label: brown soil is also
    picked up on field images, so prefer real masks (e.g. PlantSeg) whenever they exist."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(int)
    s = hsv[..., 1].astype(int)
    v = hsv[..., 2].astype(int)
    brown = (h >= 5) & (h <= 35) & (s >= 60) & (v <= 210)
    dark = v < 60
    m = (brown | dark).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area_frac * m.size:
            out[lab == i] = 1
    return out


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def extract_ring(img_rgb, lesion, dark_thr=0.28, erode_r=5):
    """Dead-core masking:  M_core = M_dead (-) B_r ,  M_ring = M_lesion \\ M_core."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    dead = ((gray < dark_thr) & (lesion > 0)).astype(np.uint8)
    core = cv2.erode(dead, disk(erode_r))
    ring = ((lesion > 0) & (core == 0)).astype(np.uint8)
    return ring, core, dead


def frequency_maps(img_rgb):
    """High-freq: |Laplacian| (Early Blight ridges). Low-freq: smoothed saturation (Late Blight halo)."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    high = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    sat = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32) / 255.0
    low = cv2.GaussianBlur(sat, (0, 0), 7)
    return high, low


def overlay_mask(img_rgb, mask, color=(255, 0, 0), alpha=0.5):
    out = img_rgb.astype(np.float32).copy()
    c = np.array(color, dtype=np.float32)
    sel = mask > 0
    out[sel] = (1 - alpha) * out[sel] + alpha * c
    return out.astype(np.uint8)
