"""Evaluate a saved LightAD checkpoint, or the training-free patch-contrast score, on a test dataset.

Trained model:     python evaluate.py --ckpt runs/p1_full_s0/lightad.pt --test-dataset mvtec --test-root /data/mvtec --out runs/p1_full_s0/eval_again
Contrast only:     python evaluate.py --contrast-only --backbone dinov2_vitb14 --test-dataset mvtec --test-root /data/mvtec --out runs/contrast_only
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from lightad.data import TestSet, read_dataset
from lightad.evaluation import evaluate
from lightad.model import ContrastEnsemble, LightAD, backbone_depth, layer_set


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--contrast-only", action="store_true")
    ap.add_argument("--backbone", nargs="+", default=["dinov2_vitb14"],
                    help="one backbone, or several to average their maps (ensemble, --contrast-only)")
    ap.add_argument("--test-dataset", default="mvtec", choices=["visa", "mvtec", "btad", "mpdd"])
    ap.add_argument("--test-root", required=True)
    ap.add_argument("--test-categories", nargs="*", default=None)
    ap.add_argument("--image-size", type=int, default=None)
    ap.add_argument("--eval-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true")
    # training-free patch-contrast options (with --contrast-only)
    ap.add_argument("--layers", nargs="*", type=int, default=None, help="0-based block indices (default: 4 evenly spaced)")
    ap.add_argument("--k-fracs", nargs="+", type=float, default=[0.05], help="neighbourhood sizes, averaged")
    ap.add_argument("--exclude-radius", type=int, default=0, help="ignore patches this close (in patches) when scoring")
    ap.add_argument("--tta", action="store_true", help="also score the flipped image and average")
    ap.add_argument("--layer-set", default=None,
                    help="named layer set (default, last, upper2, upper3, middle2, mid_range, lower_mid), resolved per backbone")
    ap.add_argument("--feat-pool", type=int, default=1, help="average each patch's features over a k x k window first")
    ap.add_argument("--layer-norm", default="none", choices=["none", "calib"],
                    help="calib: standardise each layer with statistics from normal images of --calib-dataset")
    ap.add_argument("--calib-dataset", default=None, choices=["visa", "mvtec"],
                    help="dataset whose normal TRAINING images are used for --layer-norm calib (never the test dataset)")
    ap.add_argument("--calib-root", default=None)
    ap.add_argument("--calib-n", type=int, default=64)
    ap.add_argument("--sigma", type=float, default=4.0, help="Gaussian smoothing of the anomaly map (pixels)")
    # options for both modes
    ap.add_argument("--top-frac", type=float, default=0.01, help="image score = mean of this top fraction of pixel scores")
    ap.add_argument("--fg-mask", action="store_true", help="zero the map outside the (dilated) estimated object")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cpu")
        c = ck["config"]
        size = a.image_size or c["image_size"]
        model = LightAD(c["backbone"], c["layers"], size, c["proj_dim"], c["hidden"], not c["no_contrast"],
                        c["contrast_k_frac"], c["head"], c["lora_rank"], c["lora_blocks"],
                        pretrained=not (c["no_pretrained"] or a.no_pretrained),
                        norm=c.get("norm", "bn"), contrast_norm=c.get("contrast_norm", "image"),
                        contrast_skip=not c.get("no_contrast_skip", True),
                        contrast_k_fracs=c.get("contrast_k_fracs", [0.01, 0.05, 0.2]))
        missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
        # v1 checkpoints have no contrast calibration buffers (v1 normalised per image, so they are unused)
        bad = [k for k in missing if not k.startswith("vit.") and k not in ("contrast_mu", "contrast_sd")] + list(unexpected)
        assert not bad, f"checkpoint mismatch: {bad[:5]}"
        mode = "model"
    elif a.contrast_only:
        size = a.image_size or 448
        members = []
        for bb in a.backbone:
            layers = layer_set(a.layer_set, backbone_depth(bb)) if a.layer_set else a.layers
            members.append(LightAD(bb, layers=layers, image_size=size, pretrained=not a.no_pretrained).to(device))
        if a.layer_norm == "calib":
            assert a.calib_dataset and a.calib_root, "--layer-norm calib needs --calib-dataset and --calib-root"
            normals = [r for r in read_dataset(a.calib_dataset, a.calib_root) if r.label == 0 and r.split == "train"]
            rng = np.random.default_rng(0)
            normals = [normals[i] for i in rng.choice(len(normals), min(a.calib_n, len(normals)), replace=False)]
            cl = DataLoader(TestSet(normals, size), batch_size=a.batch_size, num_workers=a.workers)
            for m in members:
                m.calibrate_training_free(cl, device, a.k_fracs, a.exclude_radius, a.feat_pool, max_batches=10 ** 6)
            print(f"layer calibration on {len(normals)} normal training images of {a.calib_dataset}")
        model = members[0] if len(members) == 1 else ContrastEnsemble(members)
        mode = "contrast"
    else:
        ap.error("give --ckpt or --contrast-only")
    model.to(device)
    recs = [r for r in read_dataset(a.test_dataset, a.test_root, a.test_categories) if r.split == "test"]
    ckw = {"k_fracs": a.k_fracs, "radius": a.exclude_radius, "tta": a.tta, "feat_pool": a.feat_pool} if mode == "contrast" else None
    config = {"backbone": a.backbone if mode == "contrast" else c["backbone"], "image_size": size,
              "layers": model.layers, "top_frac": a.top_frac, "fg_mask": a.fg_mask, "sigma": a.sigma,
              "layer_norm": a.layer_norm, "calib_dataset": a.calib_dataset, **(ckw or {})}
    print("config:", config)
    res = evaluate(model, recs, device, a.out, size, a.eval_size, a.batch_size, a.workers, mode=mode,
                   tag=os.path.basename(a.out.rstrip("/")), contrast_kwargs=ckw, top_frac=a.top_frac,
                   fg_mask=a.fg_mask, config=config, sigma=a.sigma)
    log = os.path.join(os.path.dirname(a.ckpt), "train_log.json") if a.ckpt else ""
    if log and os.path.exists(log):
        with open(log) as f:
            tl = json.load(f)
        res["mean"].update({"trainable_params": tl.get("trainable_params", 0), "train_minutes": tl.get("train_minutes", 0)})
        with open(os.path.join(a.out, "metrics.json"), "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
