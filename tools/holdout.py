"""Final, one-time test on a held-out dataset (BTAD or MPDD) that played no part in designing or tuning the method.

The settings are frozen BEFORE this runs, by a rule fixed in advance:
  main  = the round-1 final setting with the best AVERAGE dev score over VisA and MVTec AD
  fast  = the other round-1 final setting (reported as the faster variant)
  base  = the starting point of the study (for reference only)
Nothing about these choices looks at the held-out dataset.

    python tools/holdout.py --dataset btad --root /content/data/btad --study $OUT/study --out $OUT/holdout_btad
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study import BASE, cfg_name, flags, score  # noqa: E402


def mean_metrics(study_dir, ds, cfg):
    p = os.path.join(study_dir, f"{ds}__{cfg_name(cfg)}", "metrics.json")
    return json.load(open(p))["mean"] if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["btad", "mpdd"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--study", required=True, help="folder with the round-1 study results (final_selection.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r1 = json.load(open(os.path.join(a.study, "final_selection.json")))
    finals = []
    for target in ("mvtec", "visa"):
        cfg = dict(BASE)
        cfg.update(r1[target]["final_config"])
        ms = [mean_metrics(a.study, ds, cfg) for ds in ("visa", "mvtec")]
        avg = sum(score(m) for m in ms) / 2 if all(ms) else -1
        finals.append((avg, cfg))
    finals.sort(key=lambda x: -x[0])
    plan = {"main": finals[0][1], "fast": finals[1][1], "base": dict(BASE)}
    frozen = {k: {"setting": cfg_name(v), "avg_dev_score_visa_mvtec": round(s, 2) if k != "base" else None}
              for (k, v), s in zip(plan.items(), [finals[0][0], finals[1][0], None])}
    with open(os.path.join(a.out, "frozen_settings.json"), "w") as fh:
        json.dump(frozen, fh, indent=2)
    print("frozen settings (decided before looking at", a.dataset, "):")
    print(json.dumps(frozen, indent=2))
    rows = ["| Variant | Setting | I-AUROC | I-AP | I-F1max | P-AUROC | AUPRO | ms/img |", "|---|---|---|---|---|---|---|---|"]
    for name, cfg in plan.items():
        out = os.path.join(a.out, name)
        if not os.path.exists(os.path.join(out, "metrics.json")):
            print(f"=== {a.dataset}: {name} ({cfg_name(cfg)})", flush=True)
            cmd = [sys.executable, "evaluate.py", *flags(cfg), "--test-dataset", a.dataset, "--test-root", a.root,
                   "--out", out, *a.extra]
            r = subprocess.run(cmd, capture_output=True, text=True)
            with open(out + ".log", "w") as fh:
                fh.write(r.stdout + r.stderr)
            print([l for l in r.stdout.splitlines() if "MEAN" in l or "warning" in l] or r.stderr[-2000:])
        m = json.load(open(os.path.join(out, "metrics.json")))["mean"]
        rows.append(f"| {name} | {cfg_name(cfg)} | " + " | ".join(f"{m[k]:.1f}" for k in
                    ("I-AUROC", "I-AP", "I-F1max", "P-AUROC", "AUPRO")) + f" | {m['ms_per_image']:.0f} |")
    table = "\n".join(rows)
    with open(os.path.join(a.out, "holdout_table.md"), "w") as fh:
        fh.write(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
