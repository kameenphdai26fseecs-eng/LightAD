"""Save a grid showing all five synthetic defect types on a few normal training images.

python preview_defects.py --dataset visa --root /data/visa --dtd-root /data/dtd --out defects_preview.png
"""
import argparse

import numpy as np

from lightad.data import load_rgb, read_dataset
from lightad.synth import DefectSynthesizer, preview_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="visa")
    ap.add_argument("--root", required=True)
    ap.add_argument("--dtd-root", default=None)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="defects_preview.png")
    a = ap.parse_args()
    recs = [r for r in read_dataset(a.dataset, a.root) if r.label == 0]
    rng = np.random.default_rng(a.seed)
    # one image per category where possible
    by_cat = {}
    for r in recs:
        by_cat.setdefault(r.category, []).append(r)
    picks = [v[rng.integers(len(v))] for v in by_cat.values()][: a.n]
    imgs = [load_rgb(r.image, a.size) for r in picks]
    synth = DefectSynthesizer(dtd_root=a.dtd_root, seed=a.seed)
    preview_grid(imgs, synth, a.out, a.size)
    print("columns: original | texture | cutpaste | scratch | crack | holestain ->", a.out)


if __name__ == "__main__":
    main()
