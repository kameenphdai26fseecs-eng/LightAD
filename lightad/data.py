"""Dataset readers for MVTec AD and VisA, and the training / test datasets used by LightAD."""
from __future__ import annotations

import csv
import glob
import os
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .synth import DefectSynthesizer

MVTEC_CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
                    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
VISA_CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
                   "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
MPDD_CATEGORIES = ["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".JPG", ".PNG")


@dataclass
class Record:
    image: str
    mask: str | None
    label: int          # 0 normal, 1 anomalous
    category: str
    split: str          # "train" or "test"


# --------------------------------------------------------------------------- readers
def _images_in(folder):
    return sorted(p for p in glob.glob(os.path.join(folder, "*")) if p.endswith(IMG_EXT))


def read_mvtec(root: str, categories=None) -> list[Record]:
    recs = []
    for cat in categories or MVTEC_CATEGORIES:
        cdir = os.path.join(root, cat)
        if not os.path.isdir(cdir):
            continue
        for p in _images_in(os.path.join(cdir, "train", "good")):
            recs.append(Record(p, None, 0, cat, "train"))
        test_dir = os.path.join(cdir, "test")
        for dtype in sorted(os.listdir(test_dir)) if os.path.isdir(test_dir) else []:
            for p in _images_in(os.path.join(test_dir, dtype)):
                if dtype == "good":
                    recs.append(Record(p, None, 0, cat, "test"))
                else:
                    stem = os.path.splitext(os.path.basename(p))[0]
                    m = os.path.join(cdir, "ground_truth", dtype, stem + "_mask.png")
                    recs.append(Record(p, m if os.path.exists(m) else None, 1, cat, "test"))
    if not recs:
        raise FileNotFoundError(f"No MVTec AD images found under {root}")
    return recs


def read_visa(root: str, categories=None) -> list[Record]:
    """Reads VisA. Uses split_csv/1cls.csv (official one-class split) when present."""
    cats = categories or VISA_CATEGORIES
    recs = []
    csv_path = os.path.join(root, "split_csv", "1cls.csv")
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                if row["object"] not in cats:
                    continue
                label = 0 if row["label"] == "normal" else 1
                mask = os.path.join(root, row["mask"]) if row.get("mask") else None
                recs.append(Record(os.path.join(root, row["image"]), mask, label, row["object"], row["split"]))
    else:  # fall back to the raw folder layout: <cat>/Data/Images/{Normal,Anomaly}
        for cat in cats:
            base = os.path.join(root, cat, "Data")
            for p in _images_in(os.path.join(base, "Images", "Normal")):
                recs.append(Record(p, None, 0, cat, "test"))
            for p in _images_in(os.path.join(base, "Images", "Anomaly")):
                stem = os.path.splitext(os.path.basename(p))[0]
                m = os.path.join(base, "Masks", "Anomaly", stem + ".png")
                recs.append(Record(p, m if os.path.exists(m) else None, 1, cat, "test"))
    if not recs:
        raise FileNotFoundError(f"No VisA images found under {root}")
    return recs


def read_btad(root: str, categories=None) -> list[Record]:
    """BTAD (beanTech Anomaly Detection; Mishra et al., ISIE 2021): <root>/<01|02|03>/{train/ok, test/ok, test/ko,
    ground_truth/ko}. `root` may also be a parent folder that contains BTech_Dataset_transformed."""
    if not os.path.isdir(os.path.join(root, "01")):
        cand = glob.glob(os.path.join(root, "**", "01", "test"), recursive=True)
        if cand:
            root = os.path.dirname(os.path.dirname(cand[0]))
    recs = []
    for cat in categories or ["01", "02", "03"]:
        cdir = os.path.join(root, cat)
        for p in _images_in(os.path.join(cdir, "train", "ok")):
            recs.append(Record(p, None, 0, cat, "train"))
        for p in _images_in(os.path.join(cdir, "test", "ok")):
            recs.append(Record(p, None, 0, cat, "test"))
        for p in _images_in(os.path.join(cdir, "test", "ko")):
            stem = os.path.splitext(os.path.basename(p))[0]
            masks = glob.glob(os.path.join(cdir, "ground_truth", "ko", stem + ".*"))
            recs.append(Record(p, masks[0] if masks else None, 1, cat, "test"))
    if not recs:
        raise FileNotFoundError(f"No BTAD images found under {root}")
    return recs


def read_dataset(name: str, root: str, categories=None) -> list[Record]:
    name = name.lower()
    if name in ("mvtec", "mvtec_ad", "mvtecad", "mpdd"):   # MPDD uses the MVTec AD folder layout
        return read_mvtec(root, categories) if name != "mpdd" else read_mvtec(root, categories or MPDD_CATEGORIES)
    if name == "visa":
        return read_visa(root, categories)
    if name == "btad":
        return read_btad(root, categories)
    raise ValueError(f"unknown dataset {name}")


# --------------------------------------------------------------------------- image utils
def load_rgb(path: str, size: int) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def load_mask(path: str | None, size: int) -> np.ndarray:
    if path is None:
        return np.zeros((size, size), np.float32)
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return np.zeros((size, size), np.float32)
    m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return (m > 0).astype(np.float32)   # MVTec masks use 255, VisA masks use 1 for defect pixels


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


# --------------------------------------------------------------------------- datasets
class SyntheticTrainSet(Dataset):
    """Normal images from the auxiliary dataset + on-the-fly procedural defects.

    If `real_anomaly_records` is given (protocol P3), those real anomalous images are mixed in
    with probability `p_real`.
    """

    def __init__(self, records: list[Record], synth: DefectSynthesizer, image_size: int = 448,
                 length: int = 10000, real_anomaly_records: list[Record] | None = None, p_real: float = 0.3):
        self.normals = [r for r in records if r.label == 0]
        if not self.normals:
            raise ValueError("no normal training images")
        self.synth = synth
        self.size = image_size
        self.length = length
        self.real = [r for r in (real_anomaly_records or []) if r.label == 1 and r.mask]
        self.p_real = p_real if self.real else 0.0

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = self.synth.rng
        if self.p_real and rng.random() < self.p_real:
            r = self.real[rng.integers(len(self.real))]
            img, mask, kind = load_rgb(r.image, self.size), load_mask(r.mask, self.size), "real"
        else:
            r = self.normals[rng.integers(len(self.normals))]
            img = load_rgb(r.image, self.size)
            img = self._augment(img, rng)
            img, mask, kind = self.synth(img)
        return {"image": to_tensor(img), "mask": torch.from_numpy(mask)[None],
                "label": torch.tensor(float(mask.max() > 0)), "kind": kind}

    @staticmethod
    def _augment(img, rng):
        if rng.random() < 0.5:
            img = img[:, ::-1]
        if rng.random() < 0.5:
            img = img[::-1]
        if rng.random() < 0.5:
            img = np.rot90(img, int(rng.integers(1, 4)))
        img = np.ascontiguousarray(img)
        if rng.random() < 0.5:  # brightness / contrast jitter
            img = np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15), 0, 255).astype(np.uint8)
        return img


def worker_init_fn(worker_id):
    """Give every DataLoader worker its own synthesizer RNG stream."""
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    ds.synth.reseed(int(torch.initial_seed()) % (2 ** 32) + worker_id)


class TestSet(Dataset):
    def __init__(self, records: list[Record], image_size: int = 448):
        self.records = records
        self.size = image_size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = load_rgb(r.image, self.size)
        return {"image": to_tensor(img), "mask": torch.from_numpy(load_mask(r.mask, self.size))[None],
                "label": torch.tensor(r.label), "path": r.image, "category": r.category}
