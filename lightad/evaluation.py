"""Run a trained LightAD model (or the training-free contrast score) on a test set and compute all metrics."""
from __future__ import annotations

import csv
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import IMAGENET_MEAN, IMAGENET_STD, TestSet
from .explain import describe
from .metrics import aupro, image_metrics, pixel_metrics
from .model import image_score
from .synth import foreground_mask

METRIC_ORDER = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max", "AUPRO"]


def _gaussian_smooth(maps: torch.Tensor, sigma: float = 4.0) -> torch.Tensor:
    if sigma <= 0:
        return maps
    k = int(4 * sigma + 1) | 1
    x = torch.arange(k, device=maps.device, dtype=maps.dtype) - k // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    maps = F.conv2d(F.pad(maps, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
    return F.conv2d(F.pad(maps, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1))


@torch.no_grad()
def _fg_weights(x, size, dilate_px: int = 15):
    """Test-time object mask (same border-colour heuristic as the defect generators), slightly dilated so defects
    on the object's edge are kept. Texture images fall back to all-ones."""
    ws = []
    for img in x:
        rgb = _denorm(img.cpu(), size)
        m = foreground_mask(rgb).astype(np.uint8)
        if dilate_px > 0 and m.min() == 0:
            m = cv2.dilate(m, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
        ws.append(torch.from_numpy(m.astype(np.float32)))
    return torch.stack(ws)[:, None]


@torch.no_grad()
def predict(model, loader, device, mode: str = "model", eval_size: int = 256, sigma: float = 4.0, amp: bool = True,
            contrast_kwargs: dict | None = None, top_frac: float = 0.01, fg_mask: bool = False):
    """Yields per-batch dicts with maps (B, eval, eval) numpy, image scores, labels, masks, paths, categories."""
    model.eval()
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            if mode == "model":
                prob = torch.sigmoid(model(x)["logits"].float())
            elif mode == "contrast":
                prob = model.contrast_only(x, **(contrast_kwargs or {})).float()
            else:
                raise ValueError(mode)
        if fg_mask:
            prob = prob * _fg_weights(x, x.shape[-1]).to(prob.device)
        prob = _gaussian_smooth(prob, sigma)
        scores = image_score(prob, top_frac)
        small = F.interpolate(prob, size=(eval_size, eval_size), mode="bilinear", align_corners=False)[:, 0]
        masks = F.interpolate(batch["mask"], size=(eval_size, eval_size), mode="nearest")[:, 0]
        yield {"maps": small.cpu().numpy(), "scores": scores.cpu().numpy(), "labels": batch["label"].numpy(),
               "masks": masks.numpy().astype(np.uint8), "paths": batch["path"], "categories": batch["category"],
               "images": batch["image"]}


def evaluate(model, records, device, out_dir: str, image_size: int = 448, eval_size: int = 256,
             batch_size: int = 8, workers: int = 4, mode: str = "model", n_vis: int = 3, tag: str = "",
             contrast_kwargs: dict | None = None, top_frac: float = 0.01, fg_mask: bool = False, config: dict | None = None,
             sigma: float = 4.0):
    os.makedirs(out_dir, exist_ok=True)
    vis_dir = os.path.join(out_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)
    cats = sorted({r.category for r in records})
    per_cat = {}
    explanations = []
    total_imgs, total_time = 0, 0.0
    for cat in cats:
        recs = [r for r in records if r.category == cat]
        loader = DataLoader(TestSet(recs, image_size), batch_size=batch_size, shuffle=False,
                            num_workers=workers, pin_memory=device.type == "cuda")
        maps, scores, labels, masks = [], [], [], []
        n_saved = 0
        t0 = time.time()
        for out in predict(model, loader, device, mode, eval_size, sigma=sigma, contrast_kwargs=contrast_kwargs,
                           top_frac=top_frac, fg_mask=fg_mask):
            maps.append(out["maps"]); scores.append(out["scores"])
            labels.append(out["labels"]); masks.append(out["masks"])
            # save a few anomalous examples with an explanation sentence
            for j in range(len(out["labels"])):
                if n_saved < n_vis and out["labels"][j] == 1:
                    img = _denorm(out["images"][j], eval_size)
                    expl = describe(_norm01(out["maps"][j]) if mode == "contrast" else out["maps"][j], img)
                    explanations.append({"path": out["paths"][j], "category": cat, **expl})
                    _save_vis(img, out["masks"][j], out["maps"][j],
                              os.path.join(vis_dir, f"{cat}_{n_saved}.jpg"), expl["text"])
                    n_saved += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_time += time.time() - t0
        total_imgs += len(recs)
        maps = np.concatenate(maps); scores = np.concatenate(scores)
        labels = np.concatenate(labels); masks = np.concatenate(masks)
        empty = int(((labels == 1) & (masks.reshape(len(masks), -1).max(1) == 0)).sum())
        if empty:
            print(f"  warning: {cat}: {empty} defective images have an empty mask (check mask files)")
        res = image_metrics(labels, scores)
        res.update(pixel_metrics(masks, maps))
        res["AUPRO"] = aupro(masks, maps)
        res["n_images"] = int(len(labels))
        per_cat[cat] = res
        print(f"  {cat:12s} " + " ".join(f"{k}={res[k]:.1f}" for k in METRIC_ORDER))
    mean = {k: float(np.nanmean([per_cat[c][k] for c in cats])) for k in METRIC_ORDER}
    mean["ms_per_image"] = 1000 * total_time / max(total_imgs, 1)
    print("  MEAN         " + " ".join(f"{k}={mean[k]:.1f}" for k in METRIC_ORDER)
          + f"  ({mean['ms_per_image']:.0f} ms/img incl. loading)")
    result = {"tag": tag, "mode": mode, "config": config or {}, "per_category": per_cat, "mean": mean}
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category"] + METRIC_ORDER)
        for c in cats:
            w.writerow([c] + [f"{per_cat[c][k]:.2f}" for k in METRIC_ORDER])
        w.writerow(["mean"] + [f"{mean[k]:.2f}" for k in METRIC_ORDER])
    with open(os.path.join(out_dir, "explanations.json"), "w") as f:
        json.dump(explanations, f, indent=2)
    return result


def _norm01(m):
    return (m - m.min()) / (np.ptp(m) + 1e-8)


def _denorm(t, size):
    img = t.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def _save_vis(img, mask, amap, path, text):
    heat = cv2.applyColorMap((np.clip(_norm01(amap), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img, 0.5, heat, 0.5, 0)
    gt = img.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(gt, cnts, -1, (255, 0, 0), 2)
    row = np.concatenate([gt, overlay], 1)
    bar = np.full((28, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text[:95], (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, cv2.cvtColor(np.concatenate([row, bar], 0), cv2.COLOR_RGB2BGR))
