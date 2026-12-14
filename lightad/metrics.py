"""Evaluation metrics: image AUROC / AP / max-F1, pixel AUROC / AP / max-F1, and AUPRO (FPR <= 0.3)."""
from __future__ import annotations

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def _max_f1(y, s):
    p, r, _ = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(np.max(f1))


def image_metrics(labels, scores):
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.min() == labels.max():
        return {"I-AUROC": float("nan"), "I-AP": float("nan"), "I-F1max": float("nan")}
    return {"I-AUROC": 100 * roc_auc_score(labels, scores),
            "I-AP": 100 * average_precision_score(labels, scores),
            "I-F1max": 100 * _max_f1(labels, scores)}


def pixel_metrics(masks, maps, max_pixels: int = 4_000_000, seed: int = 0):
    """masks, maps: arrays (N, H, W). Pixel AUROC/AP/F1 use a random subsample when very large."""
    y = masks.reshape(-1).astype(np.uint8)
    s = maps.reshape(-1).astype(np.float32)
    if y.max() == 0:
        return {"P-AUROC": float("nan"), "P-AP": float("nan"), "P-F1max": float("nan")}
    if y.size > max_pixels:
        idx = np.random.default_rng(seed).choice(y.size, max_pixels, replace=False)
        # keep every anomalous pixel so small defects are not lost
        idx = np.union1d(idx, np.flatnonzero(y))
        y, s = y[idx], s[idx]
    return {"P-AUROC": 100 * roc_auc_score(y, s),
            "P-AP": 100 * average_precision_score(y, s),
            "P-F1max": 100 * _max_f1(y, s)}


def aupro(masks, maps, fpr_limit: float = 0.3, n_thresholds: int = 200):
    """Area under the per-region-overlap curve up to `fpr_limit`, normalised to [0, 100].

    PRO at a threshold = mean over all ground-truth connected regions of the fraction of the region
    detected. FPR = fraction of normal pixels above the threshold (Bergmann et al., IJCV 2021).
    """
    masks = masks.astype(np.uint8)
    normal_scores = np.sort(maps[masks == 0].ravel())
    region_scores = []
    for m, s in zip(masks, maps):
        if m.max() == 0:
            continue
        n, lab = cv2.connectedComponents(m, connectivity=8)
        for r in range(1, n):
            region_scores.append(np.sort(s[lab == r].ravel()))
    if not region_scores or normal_scores.size == 0:
        return float("nan")
    lo = float(min(normal_scores[0], min(rs[0] for rs in region_scores)))
    hi = float(max(normal_scores[-1], max(rs[-1] for rs in region_scores)))
    ths = np.linspace(hi, lo, n_thresholds)
    fprs, pros = [], []
    nn_ = normal_scores.size
    for t in ths:
        fpr = (nn_ - np.searchsorted(normal_scores, t, side="left")) / nn_
        pro = np.mean([(rs.size - np.searchsorted(rs, t, side="left")) / rs.size for rs in region_scores])
        fprs.append(fpr)
        pros.append(pro)
    fprs, pros = np.array(fprs), np.array(pros)
    # restrict to fpr <= limit, interpolating the end point
    keep = fprs <= fpr_limit
    f, p = fprs[keep], pros[keep]
    if keep.sum() < len(fprs):
        i = keep.sum()
        f1_, f2_ = fprs[i - 1] if i > 0 else 0.0, fprs[i]
        p1_, p2_ = pros[i - 1] if i > 0 else 0.0, pros[i]
        p_end = p1_ + (p2_ - p1_) * (fpr_limit - f1_) / max(f2_ - f1_, 1e-12)
        f = np.append(f, fpr_limit)
        p = np.append(p, p_end)
    f = np.insert(f, 0, 0.0)
    p = np.insert(p, 0, 0.0)
    return float(100 * np.trapezoid(p, f) / fpr_limit)
