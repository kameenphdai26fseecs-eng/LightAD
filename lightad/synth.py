"""Procedural synthetic defect generators for LightAD.

Every generator takes a normal RGB image (uint8, HxWx3) and returns
(defective_image uint8 HxWx3, mask float32 HxW in {0,1}).

Generators
----------
texture   : Perlin-noise mask filled with a DTD texture (DRAEM-style) [Zavrtanik et al., ICCV 2021]
cutpaste  : rectangular patch cut from the same image and pasted elsewhere [Li et al., CVPR 2021]
scratch   : thin curved line(s), brighter or darker than the surface (ours)
crack     : dark branching random-walk line (ours)
holestain : dark compact hole or soft discoloured stain (ours)
"""
from __future__ import annotations

import glob
import math
import os
import random

import cv2
import numpy as np

ALL_GENERATORS = ("texture", "cutpaste", "scratch", "crack", "holestain")


# --------------------------------------------------------------------------- helpers
def _rand_perlin_2d(shape, res, rng):
    """Classic 2D Perlin noise (numpy port of the version used in DRAEM). shape must be divisible by res."""
    def fade(t):
        return 6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3

    delta = (res[0] / shape[0], res[1] / shape[1])
    d = (shape[0] // res[0], shape[1] // res[1])
    grid = np.mgrid[0:res[0]:delta[0], 0:res[1]:delta[1]].transpose(1, 2, 0) % 1
    angles = 2 * math.pi * rng.random((res[0] + 1, res[1] + 1))
    grads = np.stack((np.cos(angles), np.sin(angles)), axis=-1)

    def tile(s0, s1):
        return np.repeat(np.repeat(grads[s0[0]:s0[1], s1[0]:s1[1]], d[0], axis=0), d[1], axis=1)

    def dot(g, shift):
        return (np.stack((grid[: shape[0], : shape[1], 0] + shift[0],
                          grid[: shape[0], : shape[1], 1] + shift[1]), axis=-1) * g[: shape[0], : shape[1]]).sum(-1)

    n00 = dot(tile([0, -1], [0, -1]), [0, 0])
    n10 = dot(tile([1, None], [0, -1]), [-1, 0])
    n01 = dot(tile([0, -1], [1, None]), [0, -1])
    n11 = dot(tile([1, None], [1, None]), [-1, -1])
    t = fade(grid[: shape[0], : shape[1]])
    return math.sqrt(2) * ((1 - t[..., 0]) * ((1 - t[..., 1]) * n00 + t[..., 1] * n01)
                           + t[..., 0] * ((1 - t[..., 1]) * n10 + t[..., 1] * n11))


def foreground_mask(img: np.ndarray) -> np.ndarray:
    """Cheap object mask, so that defects on object categories land on the object, not the background.

    Pixels whose (blurred) colour differs from the median border colour, thresholded with Otsu but never
    below twice the background's own colour spread (so textured or dark backgrounds are not taken as
    objects). Lightness is down-weighted so shadows count as background. Falls back to the whole image
    for texture categories or when the estimate looks unreliable.
    """
    h, w = img.shape[:2]
    small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 7)                      # wipe out fine background texture
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 0.5                                    # lightness counts less: shadows are darker background
    border = np.concatenate([lab[:4].reshape(-1, 3), lab[-4:].reshape(-1, 3),
                             lab[:, :4].reshape(-1, 3), lab[:, -4:].reshape(-1, 3)], 0)
    ref = np.median(border, 0)
    spread = np.percentile(np.linalg.norm(border - ref, axis=-1), 90)   # how much the background itself varies
    dist = np.linalg.norm(lab - ref, axis=-1)
    d8 = np.clip(dist / max(dist.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(otsu / 255 * dist.max(), 2.0 * spread, 10.0)
    fg = (dist > thr).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    keep = np.zeros_like(fg)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 0.004 * fg.size:     # drop specks
            keep[lab_ == i] = 1
    # fill only small holes (e.g. a wick or a print mark); large holes such as the windows of a wheel stay background
    inv = (1 - keep).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border_ids = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]])))
    for i in range(1, n2):
        if i not in border_ids and st2[i, cv2.CC_STAT_AREA] < 0.001 * fg.size:
            keep[lab2 == i] = 1
    frac = keep.mean()
    if frac < 0.03 or frac > 0.9:      # texture category or unreliable estimate: use the whole image
        keep[:] = 1
    keep = cv2.erode(keep, np.ones((3, 3), np.uint8))     # stay a little inside the object edge
    return cv2.resize(keep, (w, h), interpolation=cv2.INTER_NEAREST)


def _sample_point(fg: np.ndarray, rng, margin: int = 0):
    ys, xs = np.nonzero(fg)
    if len(ys) == 0:
        h, w = fg.shape
        return rng.integers(margin, w - margin), rng.integers(margin, h - margin)
    i = rng.integers(len(ys))
    return int(xs[i]), int(ys[i])


def _local_mean(img, x, y, r=15):
    h, w = img.shape[:2]
    patch = img[max(0, y - r):min(h, y + r), max(0, x - r):min(w, x + r)]
    return patch.reshape(-1, 3).mean(0)


def _blend(img, colour_layer, alpha):
    """alpha: HxW float in [0,1]."""
    a = alpha[..., None].astype(np.float32)
    out = img.astype(np.float32) * (1 - a) + colour_layer.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- generators
class DefectSynthesizer:
    """Applies one randomly chosen procedural defect to a normal image."""

    def __init__(self, generators=ALL_GENERATORS, dtd_root: str | None = None,
                 p_normal: float = 0.3, use_foreground: bool = True, seed: int | None = None):
        bad = set(generators) - set(ALL_GENERATORS)
        if bad:
            raise ValueError(f"unknown generators {bad}; choose from {ALL_GENERATORS}")
        self.generators = list(generators)
        self.p_normal = p_normal
        self.use_foreground = use_foreground
        self.rng = np.random.default_rng(seed)
        self.textures = []
        if dtd_root:
            self.textures = sorted(glob.glob(os.path.join(dtd_root, "**", "*.jpg"), recursive=True))
            if not self.textures:
                print(f"[synth] warning: no .jpg textures found under {dtd_root}; texture generator will use noise fills")

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    # ---- public
    def __call__(self, img: np.ndarray, kind: str | None = None):
        h, w = img.shape[:2]
        if kind is None:
            if self.rng.random() < self.p_normal or not self.generators:
                return img.copy(), np.zeros((h, w), np.float32), "normal"
            kind = self.generators[self.rng.integers(len(self.generators))]
        fg = foreground_mask(img) if self.use_foreground else np.ones((h, w), np.uint8)
        min_area = max(16, int(0.0004 * h * w))
        for _ in range(5):  # resample if the defect came out (almost) empty, e.g. off the object
            out, mask = getattr(self, f"_{kind}")(img, fg)
            mask = (mask > 0.5).astype(np.float32)
            if mask.sum() >= min_area:
                return out, mask, kind
        return img.copy(), np.zeros((h, w), np.float32), "normal"

    # ---- 1. texture patch (Perlin mask + DTD texture)
    def _texture(self, img, fg):
        h, w = img.shape[:2]
        size = 256
        sc = [2 ** int(self.rng.integers(0, 6)), 2 ** int(self.rng.integers(0, 6))]
        noise = _rand_perlin_2d((size, size), sc, self.rng)
        noise = cv2.resize(noise.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        angle = self.rng.uniform(-90, 90)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        noise = cv2.warpAffine(noise, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        mask = (noise > 0.5).astype(np.float32) * fg
        tex = self._texture_source(h, w)
        beta = self.rng.uniform(0.0, 0.8)  # 0 = texture fully replaces, 0.8 = faint
        out = img.astype(np.float32) * (1 - mask[..., None]) + \
            ((1 - beta) * tex.astype(np.float32) + beta * img.astype(np.float32)) * mask[..., None]
        return np.clip(out, 0, 255).astype(np.uint8), mask

    def _texture_source(self, h, w):
        if self.textures:
            t = cv2.imread(self.textures[self.rng.integers(len(self.textures))], cv2.IMREAD_COLOR)
            if t is not None:
                t = cv2.cvtColor(t, cv2.COLOR_BGR2RGB)
                t = cv2.resize(t, (w, h), interpolation=cv2.INTER_LINEAR)
                # light colour jitter
                hsv = cv2.cvtColor(t, cv2.COLOR_RGB2HSV).astype(np.int16)
                hsv[..., 0] = (hsv[..., 0] + self.rng.integers(-15, 16)) % 180
                hsv[..., 1:] = np.clip(hsv[..., 1:] * self.rng.uniform(0.7, 1.3), 0, 255)
                return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        # fallback: coloured multi-octave noise
        base = self.rng.integers(0, 256, 3)
        n = sum(cv2.resize(self.rng.random((s, s)).astype(np.float32), (w, h)) / (i + 1)
                for i, s in enumerate((4, 16, 64)))
        n = (n - n.min()) / (np.ptp(n) + 1e-6)
        return np.clip(base[None, None, :] * (0.5 + n[..., None]), 0, 255).astype(np.uint8)

    # ---- 2. cut-paste
    def _cutpaste(self, img, fg):
        h, w = img.shape[:2]
        area = self.rng.uniform(0.01, 0.08) * h * w
        ratio = math.exp(self.rng.uniform(math.log(0.3), math.log(3.3)))
        pw = int(min(w - 2, max(4, math.sqrt(area * ratio))))
        ph = int(min(h - 2, max(4, math.sqrt(area / ratio))))
        sx, sy = self.rng.integers(0, w - pw), self.rng.integers(0, h - ph)
        patch = img[sy:sy + ph, sx:sx + pw].copy()
        # colour jitter on the patch
        patch = np.clip(patch.astype(np.float32) * self.rng.uniform(0.8, 1.2)
                        + self.rng.uniform(-20, 20), 0, 255).astype(np.uint8)
        if self.rng.random() < 0.5:
            patch = patch[:, ::-1]
        cx, cy = _sample_point(fg, self.rng)
        x0 = int(np.clip(cx - pw // 2, 0, w - pw))
        y0 = int(np.clip(cy - ph // 2, 0, h - ph))
        layer = img.copy()
        layer[y0:y0 + ph, x0:x0 + pw] = patch
        mask = np.zeros((h, w), np.float32)
        mask[y0:y0 + ph, x0:x0 + pw] = 1
        angle = self.rng.uniform(-45, 45)
        M = cv2.getRotationMatrix2D((x0 + pw / 2, y0 + ph / 2), angle, 1.0)
        layer = cv2.warpAffine(layer, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST) * (fg > 0)
        soft = cv2.GaussianBlur(mask, (5, 5), 0)
        return _blend(img, layer, soft), mask

    # ---- 3. scratch
    def _scratch(self, img, fg):
        h, w = img.shape[:2]
        layer = img.copy()
        alpha = np.zeros((h, w), np.float32)
        for _ in range(int(self.rng.integers(1, 4))):
            x, y = _sample_point(fg, self.rng)
            length = self.rng.uniform(0.08, 0.35) * min(h, w)
            theta = self.rng.uniform(0, math.pi)
            bend = self.rng.uniform(-0.4, 0.4)
            n = 24
            pts = []
            for i in range(n):
                t = i / (n - 1) - 0.5
                ang = theta + bend * t
                pts.append([x + t * length * math.cos(ang), y + t * length * math.sin(ang)
                            + bend * length * 0.3 * (t ** 2)])
            pts = np.array(pts, np.float32)
            thick = int(self.rng.integers(1, 4))
            mean = _local_mean(img, x, y)
            shift = self.rng.uniform(50, 110) * (1 if self.rng.random() < 0.5 else -1)
            colour = tuple(int(c) for c in np.clip(mean + shift, 0, 255))
            cv2.polylines(layer, [np.round(pts).astype(np.int32)], False, colour, thick, cv2.LINE_AA)
            cv2.polylines(alpha, [np.round(pts).astype(np.int32)], False, 1.0, thick, cv2.LINE_AA)
        alpha = alpha * (fg > 0)
        out = _blend(img, layer, np.clip(alpha * self.rng.uniform(0.6, 1.0), 0, 1))
        mask = cv2.dilate((alpha > 0.2).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        return out, mask

    # ---- 4. crack (branching random walk)
    def _crack(self, img, fg):
        h, w = img.shape[:2]
        layer = img.copy()
        alpha = np.zeros((h, w), np.float32)
        x, y = _sample_point(fg, self.rng)
        mean = _local_mean(img, x, y)
        colour = tuple(int(c) for c in np.clip(mean * self.rng.uniform(0.15, 0.45), 0, 255))
        stack = [(float(x), float(y), self.rng.uniform(0, 2 * math.pi), int(self.rng.integers(25, 70)), 2)]
        step = max(2.0, min(h, w) / 120)
        while stack:
            cx, cy, ang, steps, thick = stack.pop()
            pts = [(cx, cy)]
            for _ in range(steps):
                ang += self.rng.normal(0, 0.35)
                cx += step * math.cos(ang)
                cy += step * math.sin(ang)
                if not (0 <= cx < w and 0 <= cy < h):
                    break
                pts.append((cx, cy))
                if self.rng.random() < 0.04 and len(stack) < 6:
                    stack.append((cx, cy, ang + self.rng.choice([-1, 1]) * self.rng.uniform(0.5, 1.2),
                                  int(steps * 0.5), max(1, thick - 1)))
            p = np.round(np.array(pts)).astype(np.int32)
            cv2.polylines(layer, [p], False, colour, thick, cv2.LINE_AA)
            cv2.polylines(alpha, [p], False, 1.0, thick, cv2.LINE_AA)
        alpha = alpha * (fg > 0)
        out = _blend(img, layer, np.clip(alpha, 0, 1))
        mask = cv2.dilate((alpha > 0.2).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        return out, mask

    # ---- 5. hole or stain
    def _holestain(self, img, fg):
        h, w = img.shape[:2]
        x, y = _sample_point(fg, self.rng)
        hole = self.rng.random() < 0.5
        r = self.rng.uniform(0.01, 0.04) * min(h, w) if hole else self.rng.uniform(0.03, 0.10) * min(h, w)
        # irregular blob: polygon with noisy radius
        n = 32
        angs = np.linspace(0, 2 * math.pi, n, endpoint=False)
        radii = r * (1 + 0.35 * np.convolve(self.rng.normal(0, 1, n), np.ones(5) / 5, mode="same"))
        ell = self.rng.uniform(0.5, 1.0)
        rot = self.rng.uniform(0, math.pi)
        px = x + radii * np.cos(angs) * math.cos(rot) - radii * ell * np.sin(angs) * math.sin(rot)
        py = y + radii * np.cos(angs) * math.sin(rot) + radii * ell * np.sin(angs) * math.cos(rot)
        poly = np.stack([px, py], 1).round().astype(np.int32)
        hard = np.zeros((h, w), np.float32)
        cv2.fillPoly(hard, [poly], 1.0)
        hard *= (fg > 0)
        mean = _local_mean(img, x, y, r=int(max(5, r)))
        if hole:
            k = int(max(3, r * 0.4)) | 1
            alpha = cv2.GaussianBlur(hard, (k, k), 0)
            colour = np.clip(mean * self.rng.uniform(0.05, 0.3), 0, 255)
        else:
            k = int(max(5, r * 0.8)) | 1
            alpha = cv2.GaussianBlur(hard, (k, k), 0) * self.rng.uniform(0.5, 0.9)
            tint = self.rng.choice([np.array([110, 80, 30]), np.array([60, 60, 60]),
                                    np.array([150, 140, 60]), np.array([200, 200, 200])])
            colour = np.clip(0.5 * mean + 0.5 * tint, 0, 255)
        layer = np.empty_like(img)
        layer[:] = colour.astype(np.uint8)
        out = _blend(img, layer, alpha)
        mask = (alpha > 0.25).astype(np.float32)
        return out, mask


def preview_grid(images, synth: DefectSynthesizer, out_path: str, size: int = 224):
    """Save a grid: one row per input image, columns = each generator (image with mask outline)."""
    rows = []
    for img in images:
        img = cv2.resize(img, (size, size))
        cells = [img]
        for g in ALL_GENERATORS:
            out, mask, _ = synth(img, kind=g)
            vis = out.copy()
            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (255, 0, 0), 1)
            cells.append(vis)
        rows.append(np.concatenate(cells, 1))
    grid = np.concatenate(rows, 0)
    cv2.imwrite(out_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    return grid
