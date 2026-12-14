# LightAD: Training-Free Zero-Shot Industrial Anomaly Detection

**Within-image patch contrast on frozen DINOv2 features.**
Code, results and paper for our CS-878 Deep Learning project (Fall 2026, NUST SEECS).
Authors: Rimsha Anees, Kanwal Ameen, Mulika Fatima.

LightAD finds and outlines defects on industrial products it has **never seen**: no training, no text prompt,
and no other image of the product. Each image patch is compared with the rest of the *same* image in DINOv2
feature space; a defect has few look-alikes elsewhere in the image, so it scores high.

![LightAD at test time](figures/fig_method.png)

| | MVTec AD | VisA | BTAD (held-out) |
|---|---|---|---|
| Image AUROC | **93.0** | **84.0** | **97.3** |
| Pixel AUROC | 90.6 | 94.7 | 97.4 |
| AUPRO | 87.6 | 88.3 | 86.5 |
| Trainable parameters | 0 | 0 | 0 |

Settings reported on MVTec AD were chosen on VisA and vice versa; BTAD was opened once, after all settings were
frozen. The paper is in [`paper/LightAD_Paper.pdf`](paper/LightAD_Paper.pdf).

We first built small heads trained on five kinds of procedural synthetic defects (v1–v3, `train.py`). None of them
beat the training-free score, and all lowered AUPRO by 23–34 points on MVTec AD. They are kept in the repository
as the evidence for that result.

---

## 1. Setup

Python 3.10 or newer and a CUDA GPU are recommended (all our results were produced on a free Google Colab T4).

```bash
git clone https://github.com/kameenphdai26fseecs-eng/LightAD.git
cd LightAD
pip install -r requirements.txt
```

DINOv2 weights are downloaded automatically by `timm` on first use.

## 2. Data

See [`DATA.md`](DATA.md) for download links, licences and the exact splits. In short:

| Dataset | Used for | Split |
|---|---|---|
| MVTec AD | test (and choosing VisA settings) | official test set, 15 categories, 1,725 images |
| VisA | test (and choosing MVTec AD settings) | official one-class split `split_csv/1cls.csv`, 2,162 test images |
| BTAD | held-out test, run once | official test set, 3 products, 741 images |
| DTD | textures for one synthetic-defect generator (trained variants only) | all images |

Set the paths once:

```bash
export MVTEC=/path/to/mvtec   # contains bottle/, cable/, ...
export VISA=/path/to/visa     # contains candle/, pcb1/, ... and split_csv/
export BTAD=/path/to/btad     # contains 01/, 02/, 03/
export DTD=/path/to/dtd       # contains images/banded/, ...
```

## 3. Reproduce the results

### Easiest: Google Colab

Open [`notebooks/LightAD_Colab_Kaggle.ipynb`](notebooks/LightAD_Colab_Kaggle.ipynb) in Colab
(File → Open notebook → GitHub → paste this repository's URL), choose a **T4 GPU** runtime, set `REPO_URL` in the
first code cell, and run the cells in order. The notebook downloads the datasets once, caches them on Google Drive,
and skips any run whose results already exist, so it can be restarted after a disconnect.

### By hand

| Result in the paper | Command | Time on a T4 |
|---|---|---|
| Settings study, round 1 (Fig. 3) and final MVTec AD / VisA results (Tables II–III) | `python tools/study.py --visa $VISA --mvtec $MVTEC --out runs/study` | 2–3 h |
| Settings study, round 2 | `python tools/study.py --visa $VISA --mvtec $MVTEC --out runs/study --round 2` | 1.5–2 h |
| Held-out BTAD test (Table IV) | `python tools/holdout.py --dataset btad --root $BTAD --study runs/study --out runs/holdout_btad` | 10–20 min |
| Trained variants v1–v3, linear head, LoRA (Table V) | `VISA=$VISA MVTEC=$MVTEC DTD=$DTD bash run_experiments.sh 3` | several hours |
| Table of trained variants with mean ± std and Wilcoxon tests | `python tools/summarize.py runs --out runs/results_table.md` | seconds |

Evaluate one training-free setting directly, for example the MVTec AD setting:

```bash
python evaluate.py --contrast-only --test-dataset mvtec --test-root $MVTEC \
  --backbone dinov2reg_vitl14 --layer-set middle2 --k-fracs 0.01 0.05 0.2 --exclude-radius 2 --top-frac 0.03 --image-size 448 \
  --out runs/mvtec_final
```

Train one head, for example v3 under protocol P1 (train on VisA, test on MVTec AD):

```bash
python train.py --train-dataset visa --train-root $VISA --test-dataset mvtec --test-root $MVTEC \
  --dtd-root $DTD --head contrast --out runs/p1_v3_s0 --seed 0
```

Run `python <script> --help` for every option.

### Check the code without any data

```bash
python tools/make_dummy_data.py --out /tmp/dummy
python train.py --train-dataset visa --train-root /tmp/dummy/visa --test-dataset mvtec --test-root /tmp/dummy/mvtec \
  --dtd-root /tmp/dummy/dtd --backbone dinov2_vits14 --no-pretrained --image-size 224 --iters 20 --batch-size 4 \
  --out /tmp/smoke
```

## 4. Our results

The `results/` folder holds the outputs of every run reported in the paper:

| File | Contents |
|---|---|
| `settings_study_round1.md`, `settings_study_round2.md` | every setting on both benchmarks, and the selections |
| `final_selection_round1.json`, `final_selection_round2.json` | the settings chosen for each benchmark and why |
| `btad_frozen_settings.json`, `btad_heldout.md` | settings frozen before BTAD was opened, and the BTAD results |
| `trained_variants.md` | v1, v2, v3, linear head, LoRA and leave-one-generator-out runs |
| `all_run_outputs.zip` | per-category metrics (`metrics.json`, `metrics.csv`), configurations and training logs of every run |

## 5. Repository layout

| Path | What it does |
|---|---|
| `lightad/model.py` | frozen DINOv2 backbones (`timm`), layer sets, patch contrast, trained heads v1–v3, linear head, LoRA, losses |
| `lightad/evaluation.py` | prediction, smoothing, image score, per-category metrics, saved heatmaps |
| `lightad/metrics.py` | image and pixel AUROC / AP / max-F1, AUPRO up to 0.3 false-positive rate |
| `lightad/data.py` | MVTec AD, VisA and BTAD readers; synthetic training set |
| `lightad/synth.py` | the five procedural defect generators and the foreground estimate |
| `lightad/explain.py` | optional rule-based description of the flagged region (not evaluated) |
| `evaluate.py`, `train.py` | evaluate training-free settings or a checkpoint; train a head |
| `tools/study.py`, `tools/holdout.py` | settings study with cross-dataset selection; frozen BTAD test |
| `tools/summarize.py` | result tables, mean ± std over seeds, Wilcoxon tests |
| `run_experiments.sh` | all trained runs in priority tiers |
| `notebooks/` | Colab / Kaggle notebook that runs everything |
| `figures/`, `paper/` | paper figures and the paper PDF |

## 6. Notes on fair comparison

* No image of the benchmark being reported is used for training, for choosing settings or for thresholds.
* Pixel metrics are computed on 256 × 256 maps after Gaussian smoothing (σ = 4).
* Other methods (WinCLIP, AnomalyCLIP, AdaCLIP, VisualAD, AnomalyVFM, MuSc) are not re-implemented; the paper
  quotes their published numbers and marks them as such.

## 7. Licence

Code: MIT licence, see [`LICENSE`](LICENSE). The datasets are **not** included and keep their own licences
(MVTec AD is CC BY-NC-SA 4.0, non-commercial; see `DATA.md`).

## 8. Citation

If you use this code, please cite it (GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{anees2026lightad,
  author = {Anees, Rimsha and Ameen, Kanwal and Fatima, Mulika},
  title  = {{LightAD}: Training-Free Zero-Shot Industrial Anomaly Detection by Within-Image Patch Contrast on Frozen {DINOv2} Features},
  year   = {2026},
  note   = {CS-878 Deep Learning project, NUST SEECS},
  howpublished = {\url{https://github.com/kameenphdai26fseecs-eng/LightAD}}
}
```
