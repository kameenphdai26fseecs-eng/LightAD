"""Collect results from runs/*/eval/metrics.json into one table.

Runs whose folder names differ only by a trailing _s<seed> are grouped, and reported as mean ± std over seeds.
Optionally compares two run groups with a Wilcoxon signed-rank test over categories (I-AUROC by default).

    python tools/summarize.py runs/ --out results_table.md
    python tools/summarize.py runs/ --compare p1_full p1_no_contrast --metric I-AUROC
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

METRICS = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "AUPRO", "P-F1max"]


def load(root):
    groups = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(root, "*", "eval", "metrics.json"))
                    + glob.glob(os.path.join(root, "*", "metrics.json"))):
        run = os.path.basename(os.path.dirname(os.path.dirname(p))) if p.endswith(os.path.join("eval", "metrics.json")) \
            else os.path.basename(os.path.dirname(p))
        name = re.sub(r"_s\d+$", "", run)
        with open(p) as f:
            groups[name].append(json.load(f))
    return groups


def bootstrap_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--metric", default="I-AUROC")
    a = ap.parse_args()
    groups = load(a.root)
    lines = ["| Run | seeds | trainable params | train min | ms/img | " + " | ".join(METRICS) + " |",
             "|" + "---|" * (5 + len(METRICS))]
    for name, rs in sorted(groups.items()):
        cells = []
        for m in METRICS:
            v = np.array([r["mean"][m] for r in rs], float)
            cells.append(f"{v.mean():.1f}" + (f" ± {v.std(ddof=1):.1f}" if len(v) > 1 else ""))
        params = rs[0]["mean"].get("trainable_params", 0)
        tmin = np.mean([r["mean"].get("train_minutes", 0) for r in rs])
        ms = np.mean([r["mean"].get("ms_per_image", 0) for r in rs])
        lines.append(f"| {name} | {len(rs)} | {params:,} | {tmin:.1f} | {ms:.0f} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print(table)
    if a.out:
        with open(a.out, "w") as f:
            f.write(table + "\n")
    if a.compare:
        g1, g2 = (groups[n] for n in a.compare)
        cats = sorted(g1[0]["per_category"])
        x = np.array([np.mean([r["per_category"][c][a.metric] for r in g1]) for c in cats])
        y = np.array([np.mean([r["per_category"][c][a.metric] for r in g2]) for c in cats])
        d = x - y
        stat, p = wilcoxon(x, y)
        lo, hi = bootstrap_ci(d)
        print(f"\n{a.compare[0]} vs {a.compare[1]} on {a.metric} over {len(cats)} categories: "
              f"mean diff {d.mean():+.2f} (95% bootstrap CI {lo:+.2f} to {hi:+.2f}), Wilcoxon p = {p:.4f}")


if __name__ == "__main__":
    main()
