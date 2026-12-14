"""Training-free patch-contrast study with fair, cross-dataset setting selection.

1. grid   : evaluates the baseline and one-change-at-a-time variants on BOTH datasets (evaluation only, no training).
2. final  : for each target dataset, picks settings using ONLY the other dataset ("dev"), then evaluates them on
            the target. MVTec AD results are therefore chosen on VisA, and VisA results on MVTec AD: the test set
            is never used to choose anything.
3. table  : writes study_table.md (every setting on both datasets) and final_selection.json (what was chosen and why).

    python tools/study.py --visa $VISA --mvtec $MVTEC --out $OUT/study            # all three steps
    python tools/study.py ... --step grid                                          # only the grid (resumable)
    python tools/study.py --visa $VISA --mvtec $MVTEC --out $OUT/study --round 2   # round 2 (after round 1)

Round 2 starts from the settings round 1 chose for each target and tries: local feature averaging, more layer sets,
per-layer calibration (statistics from the dev dataset's normal TRAINING images only), smoothing strength and a
two-backbone ensemble. Selection again uses only the dev dataset.
Finished evaluations are skipped, so the script can be re-run after a disconnect.
"""
import argparse
import json
import os
import subprocess
import sys

BASE = {"backbone": "dinov2_vitb14", "image_size": 448, "layers": "default", "k_fracs": [0.05],
        "radius": 0, "tta": False, "top_frac": 0.01, "fg_mask": False,
        # round-2 settings (their defaults reproduce round 1)
        "feat_pool": 1, "layer_norm": "none", "sigma": 4.0, "ensemble": None}

# one change at a time from BASE
FACTORS = {
    "backbone": ["dinov2_vits14", "dinov2_vitl14", "dinov2reg_vitb14", "dinov2reg_vitl14"],
    "image_size": [336, 518, 672],
    "layers": ["last", "upper2", "upper3", "middle2"],
    "k_fracs": [[0.01], [0.1], [0.2], [0.01, 0.05, 0.2]],
    "radius": [1, 2],
    "tta": [True],
    "top_frac": [0.001, 0.03],
    "fg_mask": [True],
}
FACTORS_R2 = {
    "feat_pool": [3, 5],
    "layers": ["mid_range", "lower_mid"],
    "layer_norm": ["calib"],
    "sigma": [2.0, 8.0],
    "ensemble": ["auto"],          # adds the other register backbone (B <-> L)
}
MIN_GAIN = 0.5   # a change is kept only if it improves the dev score by at least this much (guards against noise)


def cfg_name(cfg):
    diffs = [f"{k}={_short(v)}" for k, v in cfg.items() if v != BASE[k]]
    return "base" if not diffs else "__".join(diffs)


def _short(v):
    if isinstance(v, list):
        return "-".join(str(x) for x in v)
    return str(v)


def flags(cfg, calib=None):
    backbones = [cfg["backbone"]] + ([cfg["ensemble"]] if cfg.get("ensemble") else [])
    f = ["--contrast-only", "--backbone", *backbones, "--image-size", str(cfg["image_size"]),
         "--layer-set", cfg["layers"],
         "--k-fracs", *map(str, cfg["k_fracs"]), "--exclude-radius", str(cfg["radius"]),
         "--top-frac", str(cfg["top_frac"]), "--feat-pool", str(cfg["feat_pool"]), "--sigma", str(cfg["sigma"])]
    if cfg["tta"]:
        f.append("--tta")
    if cfg["fg_mask"]:
        f.append("--fg-mask")
    if cfg["layer_norm"] == "calib":
        f += ["--layer-norm", "calib", "--calib-dataset", calib[0], "--calib-root", calib[1]]
    return f


def run_eval(cfg, dataset, root, out_dir, extra, calib=None):
    """calib = (dataset, root) whose normal training images calibrate the layers (only used if layer_norm=calib)."""
    name = cfg_name(cfg) + (f"__calibfrom={calib[0]}" if cfg.get("layer_norm") == "calib" else "")
    out = os.path.join(out_dir, f"{dataset}__{name}")
    mfile = os.path.join(out, "metrics.json")
    if not os.path.exists(mfile):
        print(f"=== {dataset}: {name}", flush=True)
        cmd = [sys.executable, "evaluate.py", *flags(cfg, calib), "--test-dataset", dataset, "--test-root", root,
               "--out", out, *extra]
        r = subprocess.run(cmd, capture_output=True, text=True)
        os.makedirs(out, exist_ok=True)
        with open(out + ".log", "w") as fh:
            fh.write(r.stdout + r.stderr)
        mean = [l for l in r.stdout.splitlines() if "MEAN" in l]
        print(mean[-1] if mean else f"  FAILED (see {out}.log)", flush=True)
        if r.returncode != 0:
            return None
    with open(mfile) as fh:
        return json.load(fh)["mean"]


def score(m):
    return (m["I-AUROC"] + m["P-AUROC"] + m["AUPRO"]) / 3


def grid_configs():
    cfgs = [dict(BASE)]
    for k, vals in FACTORS.items():
        for v in vals:
            c = dict(BASE)
            c[k] = v
            cfgs.append(c)
    return cfgs


def select(dev, roots, out_dir, extra, base=None, factors=None):
    """Choose settings on the dev dataset only, starting from `base`, one factor at a time, then combine."""
    base = dict(base or BASE)
    factors = factors or FACTORS
    calib = (dev, roots[dev])
    base_m = run_eval(base, dev, roots[dev], out_dir, extra, calib)
    base_s = score(base_m)
    chosen, log = dict(base), []
    best_single = (base_s, dict(base))
    for k, vals in factors.items():
        results = []
        for v in vals:
            if k == "ensemble" and v == "auto":
                v = "dinov2reg_vitb14" if "vitl" in base["backbone"] else "dinov2reg_vitl14"
            if base.get(k) == v:
                continue
            c = dict(base)
            c[k] = v
            m = run_eval(c, dev, roots[dev], out_dir, extra, calib)
            if m:
                results.append((score(m), v, c))
        if not results:
            continue
        s, v, c = max(results, key=lambda r: r[0])
        if s > best_single[0]:
            best_single = (s, c)
        keep = s >= base_s + MIN_GAIN
        log.append({"factor": k, "best_value": v, "dev_score": round(s, 2), "base_dev_score": round(base_s, 2), "kept": keep})
        if keep:
            chosen[k] = v
    comb_m = run_eval(chosen, dev, roots[dev], out_dir, extra, calib) if chosen != base else base_m
    comb_s = score(comb_m) if comb_m else -1
    # Rule fixed in advance: only changes that gain >= MIN_GAIN on dev may be used. If nothing passes, keep the base.
    # If the combination of passing changes is worse on dev than the best single passing change, use that change.
    if chosen == base:
        final = base
    elif comb_s >= best_single[0] or best_single[0] < base_s + MIN_GAIN:
        final = chosen
    else:
        final = best_single[1]
    return final, {"dev": dev, "base": cfg_name(base), "base_dev_score": round(base_s, 2), "factors": log,
                   "combined": cfg_name(chosen), "combined_dev_score": round(comb_s, 2),
                   "best_single": cfg_name(best_single[1]), "best_single_dev_score": round(best_single[0], 2),
                   "final": cfg_name(final), "final_config": final}


def write_table(path, rows_cfgs, out_dir, roots, calib_for):
    rows = ["| Setting (change from round-1 base) | VisA I-AUROC | VisA P-AUROC | VisA AUPRO | MVTec I-AUROC | MVTec P-AUROC | MVTec AUPRO | ms/img (MVTec) |",
            "|---|---|---|---|---|---|---|---|"]
    for c in rows_cfgs:
        ms = {}
        for ds in ("visa", "mvtec"):
            # with layer calibration, the run may have been calibrated on either dataset (dev for selection, dev for the target)
            sources = [calib_for[ds], "visa" if calib_for[ds] == "mvtec" else "mvtec"] if c.get("layer_norm") == "calib" else [None]
            ms[ds] = None
            for src in sources:
                name = cfg_name(c) + (f"__calibfrom={src}" if src else "")
                p = os.path.join(out_dir, f"{ds}__{name}", "metrics.json")
                if os.path.exists(p):
                    ms[ds] = json.load(open(p))["mean"]
                    break
        cell = lambda d, k: f"{ms[d][k]:.1f}" if ms[d] else "–"
        ms_img = f"{ms['mvtec']['ms_per_image']:.0f}" if ms["mvtec"] else "–"
        row = f"| {cfg_name(c)} | {cell('visa','I-AUROC')} | {cell('visa','P-AUROC')} | {cell('visa','AUPRO')} | " \
              f"{cell('mvtec','I-AUROC')} | {cell('mvtec','P-AUROC')} | {cell('mvtec','AUPRO')} | {ms_img} |"
        if row not in rows:
            rows.append(row)
    table = "\n".join(rows)
    with open(path, "w") as fh:
        fh.write(table + "\n")
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--visa", required=True)
    ap.add_argument("--mvtec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--round", type=int, default=1, choices=[1, 2])
    ap.add_argument("--step", default="all", choices=["all", "grid", "final", "table"])
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra flags passed to evaluate.py")
    a = ap.parse_args()
    roots = {"visa": a.visa, "mvtec": a.mvtec}
    other = {"mvtec": "visa", "visa": "mvtec"}
    os.makedirs(a.out, exist_ok=True)

    if a.round == 1:
        if a.step in ("all", "grid"):
            for ds in ("visa", "mvtec"):
                for c in grid_configs():
                    run_eval(c, ds, roots[ds], a.out, a.extra)
        if a.step == "grid":
            return
        selection = {}
        for target in ("mvtec", "visa"):
            dev = other[target]
            cfg, info = select(dev, roots, a.out, a.extra)
            m = run_eval(cfg, target, roots[target], a.out, a.extra, (dev, roots[dev]))
            info.update({"target": target, "target_metrics": m})
            selection[target] = info
            _print_final(target, dev, info, m)
        with open(os.path.join(a.out, "final_selection.json"), "w") as fh:
            json.dump(selection, fh, indent=2)
        table = write_table(os.path.join(a.out, "study_table.md"),
                            grid_configs() + [selection[t]["final_config"] for t in selection], a.out, roots,
                            {"visa": "visa", "mvtec": "mvtec"})
        print("\n" + table)
        return

    # ---------------- round 2
    r1_path = os.path.join(a.out, "final_selection.json")
    assert os.path.exists(r1_path), "run round 1 first"
    r1 = json.load(open(r1_path))
    selection, rows = {}, []
    for target in ("mvtec", "visa"):
        dev = other[target]
        base = dict(BASE)
        base.update(r1[target]["final_config"])
        cfg, info = select(dev, roots, a.out, a.extra, base=base, factors=FACTORS_R2)
        m = run_eval(cfg, target, roots[target], a.out, a.extra, (dev, roots[dev]))
        info.update({"target": target, "target_metrics": m, "round1_target_metrics": r1[target]["target_metrics"]})
        selection[target] = info
        _print_final(target, dev, info, m, r1[target]["target_metrics"])
        # rows: the round-2 variants tried on dev, and the final
        for k, vals in FACTORS_R2.items():
            for v in vals:
                if k == "ensemble" and v == "auto":
                    v = "dinov2reg_vitb14" if "vitl" in base["backbone"] else "dinov2reg_vitl14"
                c = dict(base)
                c[k] = v
                rows.append(c)
        rows += [base, cfg]
    with open(os.path.join(a.out, "final_selection_round2.json"), "w") as fh:
        json.dump(selection, fh, indent=2)
    # in round 2, layer calibration always comes from the dev dataset
    table = write_table(os.path.join(a.out, "study_table_round2.md"), rows, a.out, roots, {"visa": "visa", "mvtec": "mvtec"})
    final_rows = []
    for target in ("mvtec", "visa"):
        c = selection[target]["final_config"]
        m = selection[target]["target_metrics"]
        final_rows.append(f"| {target} (chosen on {other[target]}) | {selection[target]['final']} | "
                          + " | ".join(f"{m[k]:.1f}" for k in ("I-AUROC", "I-AP", "I-F1max", "P-AUROC", "AUPRO")) + " |")
    with open(os.path.join(a.out, "study_table_round2.md"), "a") as fh:
        fh.write("\n| Target | Final round-2 setting | I-AUROC | I-AP | I-F1max | P-AUROC | AUPRO |\n|---|---|---|---|---|---|---|\n"
                 + "\n".join(final_rows) + "\n")
    print("\n" + open(os.path.join(a.out, "study_table_round2.md")).read())


def _print_final(target, dev, info, m, prev=None):
    print(f"\nFINAL on {target} (settings chosen on {dev}): {info['final']}")
    print("  " + "  ".join(f"{k}={m[k]:.1f}" for k in ("I-AUROC", "I-AP", "I-F1max", "P-AUROC", "AUPRO")))
    if prev:
        print("  round 1 was: " + "  ".join(f"{k}={prev[k]:.1f}" for k in ("I-AUROC", "I-AP", "I-F1max", "P-AUROC", "AUPRO")))


if __name__ == "__main__":
    main()
