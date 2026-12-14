"""Train LightAD on synthetic defects from an auxiliary dataset, then evaluate zero-shot on the target dataset.

Protocol P1 (main):  train on VisA normals + synthetic defects  ->  test on MVTec AD
    python train.py --train-dataset visa --train-root /data/visa --test-dataset mvtec --test-root /data/mvtec \
                    --dtd-root /data/dtd --out runs/p1_full_s0 --seed 0
Protocol P2:         swap the datasets.
Protocol P3:         add --real-anomalies (also train on VisA's real annotated anomalies).
Ablations:           --generators ..., --no-contrast, --lora-rank 4, --backbone dinov2_vits14, --head linear
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from lightad.data import SyntheticTrainSet, TestSet, read_dataset, worker_init_fn
from lightad.evaluation import evaluate
from lightad.model import LightAD, dice_loss, focal_loss
from lightad.synth import ALL_GENERATORS, DefectSynthesizer


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data
    ap.add_argument("--train-dataset", default="visa", choices=["visa", "mvtec"])
    ap.add_argument("--train-root", required=True)
    ap.add_argument("--test-dataset", default="mvtec", choices=["visa", "mvtec"])
    ap.add_argument("--test-root", required=True)
    ap.add_argument("--dtd-root", default=None, help="Describable Textures Dataset folder (for the texture generator)")
    ap.add_argument("--exclude-train-categories", nargs="*", default=[],
                    help="auxiliary categories to leave out, e.g. 'capsules' (visually close to MVTec 'capsule')")
    ap.add_argument("--test-categories", nargs="*", default=None)
    ap.add_argument("--generators", nargs="+", default=list(ALL_GENERATORS), choices=list(ALL_GENERATORS))
    ap.add_argument("--p-normal", type=float, default=0.3, help="fraction of training images left defect-free")
    ap.add_argument("--real-anomalies", action="store_true", help="P3: also use the auxiliary set's real anomalies")
    ap.add_argument("--no-foreground", action="store_true", help="place defects anywhere, not only on the object")
    # model
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--layers", nargs="*", type=int, default=None, help="0-based block indices; default 4 evenly spaced")
    ap.add_argument("--head", default="adapter", choices=["adapter", "linear", "contrast"],
                    help="adapter: v1/v2 (DINOv2 features + contrast); contrast: v3 (contrast maps only); linear: baseline")
    ap.add_argument("--contrast-k-fracs", nargs="+", type=float, default=[0.01, 0.05, 0.2],
                    help="neighbourhood sizes for the v3 contrast head")
    ap.add_argument("--proj-dim", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--no-contrast", action="store_true")
    ap.add_argument("--contrast-k-frac", type=float, default=0.05)
    ap.add_argument("--norm", default="gn", choices=["gn", "bn"], help="normalisation in the adapter (v1 used bn)")
    ap.add_argument("--contrast-norm", default="global", choices=["global", "image"],
                    help="global: fixed scale from normal training images; image: per-image z-score (v1)")
    ap.add_argument("--no-contrast-skip", action="store_true",
                    help="do not start from the training-free contrast score (v1 behaviour)")
    ap.add_argument("--v1", action="store_true", help="shortcut for the original design: --norm bn --contrast-norm image --no-contrast-skip")
    ap.add_argument("--lora-rank", type=int, default=0)
    ap.add_argument("--lora-blocks", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true", help="random backbone weights (smoke tests only)")
    # optimisation
    ap.add_argument("--image-size", type=int, default=448)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    # evaluation / output
    ap.add_argument("--eval-size", type=int, default=256, help="resolution at which pixel metrics are computed")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    a = ap.parse_args(argv)
    if a.v1:
        a.norm, a.contrast_norm, a.no_contrast_skip = "bn", "image", True
    return a


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(a, device):
    return LightAD(backbone=a.backbone, layers=a.layers, image_size=a.image_size, proj_dim=a.proj_dim,
                   hidden=a.hidden, use_contrast=not a.no_contrast, contrast_k_frac=a.contrast_k_frac,
                   head=a.head, lora_rank=a.lora_rank, lora_blocks=a.lora_blocks,
                   pretrained=not a.no_pretrained, norm=a.norm, contrast_norm=a.contrast_norm,
                   contrast_skip=not a.no_contrast_skip, contrast_k_fracs=a.contrast_k_fracs).to(device)


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not a.no_amp) and device.type == "cuda"
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    # ---------------- data
    train_recs = [r for r in read_dataset(a.train_dataset, a.train_root)
                  if r.category not in set(a.exclude_train_categories)]
    test_recs = [r for r in read_dataset(a.test_dataset, a.test_root, a.test_categories) if r.split == "test"]
    overlap = {r.image for r in train_recs} & {r.image for r in test_recs}
    assert not overlap, "training and test images overlap"
    synth = DefectSynthesizer(a.generators, dtd_root=a.dtd_root, p_normal=a.p_normal,
                              use_foreground=not a.no_foreground, seed=a.seed)
    train_set = SyntheticTrainSet(train_recs, synth, a.image_size, length=a.iters * a.batch_size,
                                  real_anomaly_records=train_recs if a.real_anomalies else None)
    loader = DataLoader(train_set, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                        worker_init_fn=worker_init_fn, pin_memory=device.type == "cuda", drop_last=True,
                        persistent_workers=a.workers > 0)
    print(f"train: {len(train_set.normals)} normal images from {a.train_dataset} "
          f"({len({r.category for r in train_recs})} categories), generators={a.generators}"
          + (f", +{len(train_set.real)} real anomalies" if a.real_anomalies else ""))
    print(f"test : {len(test_recs)} images from {a.test_dataset} ({len({r.category for r in test_recs})} categories)")

    # ---------------- model
    model = build_model(a, device)
    n_train = model.n_trainable()
    print(f"backbone={a.backbone}  layers={model.layers}  head={a.head}  contrast={model.use_contrast}  "
          f"norm={a.norm}  contrast_norm={a.contrast_norm}  skip={model.contrast_skip}  "
          f"lora_rank={a.lora_rank}  trainable params={n_train:,}")
    if model.use_contrast and a.contrast_norm == "global":
        calib = DataLoader(TestSet([r for r in train_recs if r.label == 0], a.image_size),
                           batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                           generator=torch.Generator().manual_seed(a.seed))
        mu, sd = model.calibrate_contrast(calib, device)
        print("contrast calibration on normal training images: mean", [round(x, 3) for x in mu],
              "std", [round(x, 3) for x in sd])
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and (".A" in n[-2:] or ".B" in n[-2:])]
    lora_ids = {id(p) for p in lora_params}
    other = [p for p in model.trainable_parameters() if id(p) not in lora_ids]
    groups = [{"params": other, "lr": a.lr}]
    if lora_params:
        groups.append({"params": lora_params, "lr": a.lora_lr})
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    base_lrs = [g["lr"] for g in groups]
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # ---------------- train
    model.train()
    t0 = time.time()
    log = []
    run_loss = 0.0
    for it, batch in enumerate(loader, start=1):
        # warmup + cosine schedule
        f = it / a.warmup if it <= a.warmup else 0.5 * (1 + math.cos(math.pi * (it - a.warmup) / max(1, a.iters - a.warmup)))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * f
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(x)
        logits = out["logits"].float()
        loss = focal_loss(logits, y) + dice_loss(logits, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        run_loss += loss.item()
        if it % a.log_every == 0 or it == a.iters:
            el = time.time() - t0
            msg = f"iter {it}/{a.iters}  loss {run_loss / a.log_every:.4f}  lr {opt.param_groups[0]['lr']:.2e}  {el / it:.2f}s/it"
            print(msg, flush=True)
            log.append({"iter": it, "loss": run_loss / a.log_every, "sec": el})
            run_loss = 0.0
        if it >= a.iters:
            break
    train_minutes = (time.time() - t0) / 60
    # save only what was trained (adapter, LoRA); the frozen backbone is re-downloaded at load time.
    # With --no-pretrained (smoke tests) the random backbone is saved too, so reloading is exact.
    trainable_state = {k: v for k, v in model.state_dict().items()
                       if a.no_pretrained or not k.startswith("vit.") or k.endswith((".A", ".B"))}
    torch.save({"state_dict": trainable_state, "config": vars(a)}, os.path.join(a.out, "lightad.pt"))
    with open(os.path.join(a.out, "train_log.json"), "w") as fh:
        json.dump({"log": log, "train_minutes": train_minutes, "trainable_params": n_train}, fh, indent=2)
    print(f"training done in {train_minutes:.1f} min; checkpoint saved to {a.out}/lightad.pt")

    # ---------------- evaluate
    if not a.no_eval:
        res = evaluate(model, test_recs, device, os.path.join(a.out, "eval"), a.image_size, a.eval_size,
                       a.batch_size, a.workers, tag=os.path.basename(a.out.rstrip("/")))
        res["mean"].update({"trainable_params": n_train, "train_minutes": train_minutes})
        with open(os.path.join(a.out, "eval", "metrics.json"), "w") as fh:
            json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
