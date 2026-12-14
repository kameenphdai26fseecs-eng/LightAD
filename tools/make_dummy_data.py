"""Create tiny MVTec-AD-like and VisA-like folders with fake images, for smoke-testing the code
without downloading the real datasets.  Usage: python tools/make_dummy_data.py --out dummy_data"""
import argparse
import csv
import os

import cv2
import numpy as np


def textured(rng, size, kind):
    base = rng.integers(60, 200, 3).astype(np.float32)
    noise = cv2.resize(rng.random((16, 16)).astype(np.float32), (size, size))[..., None]
    img = np.clip(base * (0.8 + 0.4 * noise), 0, 255).astype(np.uint8)
    if kind == "object":
        bg = np.full_like(img, 30)
        mask = np.zeros((size, size), np.uint8)
        cv2.circle(mask, (size // 2, size // 2), size // 3, 1, -1)
        img = np.where(mask[..., None] > 0, img, bg)
    return img


def add_defect(rng, img):
    m = np.zeros(img.shape[:2], np.uint8)
    h, w = m.shape
    x, y = int(rng.integers(w // 3, 2 * w // 3)), int(rng.integers(h // 3, 2 * h // 3))
    cv2.line(m, (x, y), (x + int(rng.integers(-40, 40)), y + int(rng.integers(-40, 40))), 1, 3)
    out = img.copy()
    out[m > 0] = (0, 0, 0)
    return out, m * 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dummy_data")
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    # MVTec-like
    for cat, kind in [("bottle", "object"), ("carpet", "texture")]:
        root = os.path.join(a.out, "mvtec", cat)
        for sub in ["train/good", "test/good", "test/scratch", "ground_truth/scratch"]:
            os.makedirs(os.path.join(root, sub), exist_ok=True)
        for i in range(8):
            cv2.imwrite(os.path.join(root, "train/good", f"{i:03d}.png"), textured(rng, a.size, kind))
        for i in range(4):
            cv2.imwrite(os.path.join(root, "test/good", f"{i:03d}.png"), textured(rng, a.size, kind))
            d, m = add_defect(rng, textured(rng, a.size, kind))
            cv2.imwrite(os.path.join(root, "test/scratch", f"{i:03d}.png"), d)
            cv2.imwrite(os.path.join(root, "ground_truth/scratch", f"{i:03d}_mask.png"), m)
    # VisA-like with split_csv/1cls.csv
    vroot = os.path.join(a.out, "visa")
    rows = []
    for cat, kind in [("candle", "object"), ("pcb1", "object")]:
        base = os.path.join(vroot, cat, "Data")
        for sub in ["Images/Normal", "Images/Anomaly", "Masks/Anomaly"]:
            os.makedirs(os.path.join(base, sub), exist_ok=True)
        for i in range(10):
            p = f"{cat}/Data/Images/Normal/{i:03d}.JPG"
            cv2.imwrite(os.path.join(vroot, p), textured(rng, a.size, kind))
            rows.append([cat, "train" if i < 7 else "test", "normal", p, ""])
        for i in range(3):
            p = f"{cat}/Data/Images/Anomaly/{i:03d}.JPG"
            mp = f"{cat}/Data/Masks/Anomaly/{i:03d}.png"
            d, m = add_defect(rng, textured(rng, a.size, kind))
            cv2.imwrite(os.path.join(vroot, p), d)
            cv2.imwrite(os.path.join(vroot, mp), m)
            rows.append([cat, "test", "anomaly", p, mp])
    os.makedirs(os.path.join(vroot, "split_csv"), exist_ok=True)
    with open(os.path.join(vroot, "split_csv", "1cls.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["object", "split", "label", "image", "mask"])
        w.writerows(rows)
    # tiny "DTD"
    droot = os.path.join(a.out, "dtd", "images", "striped")
    os.makedirs(droot, exist_ok=True)
    for i in range(3):
        t = np.zeros((128, 128, 3), np.uint8)
        t[:, ::8] = rng.integers(0, 255, 3)
        cv2.imwrite(os.path.join(droot, f"s{i}.jpg"), t)
    print("dummy data written to", a.out)


if __name__ == "__main__":
    main()
