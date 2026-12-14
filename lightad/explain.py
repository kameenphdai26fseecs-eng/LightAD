"""Optional rule-based explanation: turns an anomaly map into one plain-English sentence.

No language model is used; every word comes from measurable properties of the predicted region,
so the sentence can be checked against the ground-truth mask.
"""
from __future__ import annotations

import cv2
import numpy as np

_V = ["upper", "middle", "lower"]
_H = ["left", "centre", "right"]


def describe(prob_map: np.ndarray, image: np.ndarray | None = None, threshold: float = 0.5) -> dict:
    """prob_map: (H, W) in [0,1]. image: optional RGB uint8 (H, W, 3) for brightness cues."""
    h, w = prob_map.shape
    binary = (prob_map >= threshold).astype(np.uint8)
    if binary.sum() == 0:
        return {"text": "No defect found.", "defect": False}
    n, lab, stats, cents = cv2.connectedComponentsWithStats(binary, connectivity=8)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))       # largest region
    region = (lab == i).astype(np.uint8)
    area = 100.0 * stats[i, cv2.CC_STAT_AREA] / (h * w)
    cx, cy = cents[i]
    where = f"{_V[min(2, int(3 * cy / h))]} {_H[min(2, int(3 * cx / w))]}".replace("middle centre", "centre")
    # shape: elongation from second moments
    ys, xs = np.nonzero(region)
    cov = np.cov(np.stack([xs, ys])) if len(xs) > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    elong = float(np.sqrt(ev[0] / max(ev[1], 1e-6)))
    kind = "scratch- or crack-like" if elong > 4 else ("spot-like" if area < 1.0 else "blob- or stain-like")
    tone = ""
    if image is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        ring = cv2.dilate(region, np.ones((15, 15), np.uint8)) - region
        if ring.sum() > 0:
            d = gray[region > 0].mean() - gray[ring > 0].mean()
            tone = " darker than its surroundings" if d < -15 else (" brighter than its surroundings" if d > 15 else "")
    extra = f" ({n - 2} smaller region{'s' if n - 2 != 1 else ''} also flagged)" if n > 2 else ""
    text = f"{kind.capitalize()} defect{tone} near the {where}, covering about {area:.1f}% of the image{extra}."
    return {"text": text, "defect": True, "location": where, "area_pct": area, "kind": kind,
            "elongation": elong, "n_regions": n - 1}
