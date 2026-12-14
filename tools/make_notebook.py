"""Builds notebooks/LightAD_Colab_Kaggle.ipynb (run once: python tools/make_notebook.py)."""
import json
import os

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# LightAD — run all experiments on Colab or Kaggle

**Runtime:** GPU (T4 is enough). On Kaggle also turn **Internet on** (Settings → Internet).

Steps: 1) get the code, 2) get the data, 3) check the defects look right, 4) run Tier 1 (main result),
5) run Tiers 2–3 (ablations, seeds), 6) build the results table and download everything.

Every run is skipped if its results already exist, so if the session disconnects just run the cells again.
On Colab, keep `OUT` on Google Drive so results survive a disconnect.
""")

md("## 1. Get the code")
code(r"""
import os, sys, glob, subprocess
ON_KAGGLE = 'KAGGLE_KERNEL_RUN_TYPE' in os.environ  # Colab also has a /kaggle folder, so don't test for that
WORK = '/kaggle/working' if ON_KAGGLE else '/content'
os.chdir(WORK)
# The code comes from GitHub (REPO_URL) or from LightAD.zip in the top level of My Drive / a Kaggle dataset input.
REPO_URL = 'https://github.com/kameenphdai26fseecs-eng/LightAD.git'   # <- your public repository
if not ON_KAGGLE and not os.path.exists('/content/drive/MyDrive'):
    from google.colab import drive; drive.mount('/content/drive')   # also used for datasets and results
zips = (glob.glob(f'{WORK}/LightAD.zip') + glob.glob('/content/drive/MyDrive/LightAD.zip')
        + glob.glob('/kaggle/input/**/LightAD.zip', recursive=True))
if not os.path.exists(f'{WORK}/LightAD'):
    if REPO_URL:
        subprocess.run(['git', 'clone', '-q', REPO_URL, f'{WORK}/LightAD'], check=True)
    else:
        assert zips, 'Set REPO_URL above, or set it to an empty string and upload LightAD.zip'
        subprocess.run(['unzip', '-q', zips[0], '-d', WORK], check=True)
os.chdir(f'{WORK}/LightAD')
!pip -q install 'timm>=1.0.9'
!nvidia-smi --query-gpu=name,memory.total --format=csv
""")

md("""
## 2. Get the data

Each archive (MVTec AD 4.9 GB, VisA 1.8 GB, DTD 0.6 GB) is downloaded **once** into `MyDrive/lightad_data`.
In every later session the cell only unpacks it from Drive, so nothing is downloaded again.
Needs about 7.5 GB free on Google Drive. Set `CACHE_ON_DRIVE = False` to skip Drive.
If you uploaded `mvtec_anomaly_detection.tar.xz` to Drive yourself, put it in `MyDrive/lightad_data/` and it will be used.
""")
code(r"""
DATA = f'{WORK}/data'; os.makedirs(DATA, exist_ok=True)
CACHE_ON_DRIVE = True
DRIVE_CACHE = '/content/drive/MyDrive/lightad_data'
if not ON_KAGGLE and CACHE_ON_DRIVE and not os.path.exists('/content/drive/MyDrive'):
    from google.colab import drive; drive.mount('/content/drive')
use_drive = (not ON_KAGGLE) and CACHE_ON_DRIVE and os.path.exists('/content/drive/MyDrive')
if use_drive:
    os.makedirs(DRIVE_CACHE, exist_ok=True)

SOURCES = {  # name: (url, archive file name, folder to unpack into, marker that proves it is unpacked)
    'mvtec': ('https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz',
              'mvtec_anomaly_detection.tar.xz', f'{DATA}/mvtec', 'bottle/train/good'),
    'visa':  ('https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar',
              'VisA_20220922.tar', f'{DATA}/visa', 'candle/Data/Images'),
    'dtd':   ('https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz',
              'dtd-r1.0.1.tar.gz', DATA, 'images/banded'),
}

def find_root(marker, roots=('/kaggle/input', DATA)):
    # first folder that contains <marker> (e.g. 'bottle/train/good')
    for r in roots:
        if not os.path.exists(r):
            continue
        for p in glob.glob(f'{r}/**/{marker}', recursive=True):
            return p[: -len(marker)].rstrip('/')
    return None

def get(name):
    url, fname, dest, marker = SOURCES[name]
    if find_root(marker):
        print(f'{name}: already unpacked'); return
    archive = f'{DRIVE_CACHE}/{fname}' if use_drive else f'{DATA}/{fname}'
    if os.path.exists(archive) and os.path.getsize(archive) > 1e6:
        print(f'{name}: using saved copy {archive}')
    else:
        print(f'{name}: downloading (only needed once) ...')
        # download to .part first, so a session that dies mid-download never leaves a broken 'saved copy'
        subprocess.run(['wget', '-q', '-c', url, '-O', archive + '.part'], check=True)
        os.replace(archive + '.part', archive)
    os.makedirs(dest, exist_ok=True)
    print(f'{name}: unpacking ...')
    subprocess.run(['tar', '-xf', archive, '-C', dest], check=True)
    if not use_drive:
        os.remove(archive)   # free local disk when not caching

for name in ('visa', 'dtd', 'mvtec'):
    get(name)

VISA, MVTEC, DTD = find_root('candle/Data/Images'), find_root('bottle/train/good'), find_root('images/banded')
print('VisA :', VISA, '| has 1cls.csv:', VISA and os.path.exists(f'{VISA}/split_csv/1cls.csv'))
print('MVTec:', MVTEC)
print('DTD  :', DTD)
assert VISA and MVTEC, 'a dataset is missing'
os.environ.update(VISA=VISA, MVTEC=MVTEC, DTD=DTD or '')
""")

md("## 3. Look at the synthetic defects (one row per VisA category; columns: original, texture, cut-paste, scratch, crack, hole/stain)")
code(r"""
!python preview_defects.py --dataset visa --root "$VISA" --dtd-root "$DTD" --n 6 --out defects_preview.png
from IPython.display import Image, display
display(Image('defects_preview.png'))
""")

md("""
## 4. Tier 1 — the main result (≈1.5 h on a T4)
* `p1_contrast_only`: training-free patch contrast (no training at all)
* `p2_contrast_only`: the same on VisA
* `p1_linear_s0`: baseline, frozen DINOv2 + one linear layer
* `p1_v2_s0`: LightAD v2, frozen DINOv2-B, all five generators, trained on VisA, tested on MVTec AD
* `p2_v2_s0`: the reverse direction (MVTec AD → VisA)
* `p1_v3_s0`, `p2_v3_s0`: LightAD v3 — the head sees only the contrast maps (~13k parameters)
""")
code(r"""
OUT = '/content/drive/MyDrive/lightad_runs' if (not ON_KAGGLE and os.path.exists('/content/drive')) else f'{WORK}/runs'
os.environ['OUT'] = OUT
# Colab: to keep results across disconnects, first run:  from google.colab import drive; drive.mount('/content/drive')
!bash run_experiments.sh 1
""")
code(r"""
!python tools/summarize.py "$OUT"
import glob
for p in sorted(glob.glob(f'{OUT}/p1_v3_s0/eval/vis/*.jpg'))[:6]:
    display(Image(p))
""")

md("""
## 5. Main method: training-free patch contrast — settings study (≈2–3 h, resumable)
No training. Evaluates the baseline and one-change-at-a-time variants (backbone incl. DINOv2-with-registers, image size,
layers, neighbourhood size, local exclusion, flip TTA, image-score fraction, object mask) on **both** datasets.
Then picks settings for MVTec AD using **only VisA**, and for VisA using **only MVTec AD**, and evaluates them.
""")
code(r"""
!python tools/study.py --visa "$VISA" --mvtec "$MVTEC" --out "$OUT/study"
""")
code(r"""
from IPython.display import Markdown
display(Markdown(open(f'{OUT}/study/study_table.md').read()))
print(open(f'{OUT}/study/final_selection.json').read()[:3000])
""")

md("""
## 5b. Round 2 — starts from the round-1 choices (≈1.5–2 h, resumable)
Tries local feature averaging, more layer sets, per-layer calibration (on the *dev* dataset's normal training images
only), smoothing strength and a two-backbone ensemble. Again chosen on one dataset, reported on the other.
""")
code(r"""
!python tools/study.py --visa "$VISA" --mvtec "$MVTEC" --out "$OUT/study" --round 2
""")

md("""
## 7. Final held-out test on BTAD (≈10–20 min; run ONCE, after the method is frozen)
BTAD (3 industrial products, pixel masks) was never used for any choice. The settings are fixed by a rule decided
in advance (best average over VisA and MVTec AD), written to `frozen_settings.json` before evaluation.
""")
code(r"""
BTAD_ZIP = f'{DRIVE_CACHE}/btad.zip' if use_drive else f'{DATA}/btad.zip'
if find_root('01/test/ko') is None:
    if not (os.path.exists(BTAD_ZIP) and os.path.getsize(BTAD_ZIP) > 1e6):
        subprocess.run(['wget', '-q', '-c', 'http://avires.dimi.uniud.it/papers/btad/btad.zip', '-O', BTAD_ZIP + '.part'], check=True)
        os.replace(BTAD_ZIP + '.part', BTAD_ZIP)
    subprocess.run(['unzip', '-q', '-o', BTAD_ZIP, '-d', f'{DATA}/btad'], check=True)
BTAD = find_root('01/test/ko'); print('BTAD:', BTAD); os.environ['BTAD'] = BTAD
%cd /content/LightAD
!python tools/holdout.py --dataset btad --root "$BTAD" --study "$OUT/study" --out "$OUT/holdout_btad"
""")

md("## (Optional) Earlier trained designs — Tiers 2 and 3")
code(r"""
# Only if you still want the trained-adapter ablations (v3 by default):
# !bash run_experiments.sh 2
# !bash run_experiments.sh 3
""")

md("## 6. Results table, significance tests, download")
code(r"""
!python tools/summarize.py "$OUT" --out "$OUT/results_table.md"
!python tools/summarize.py "$OUT" --compare p1_v3 p1_v3_no_skip --metric I-AUROC
!python tools/summarize.py "$OUT" --compare p1_v2 p1_linear --metric AUPRO
!cd "$OUT/.." && zip -qr lightad_results.zip "$(basename $OUT)" -x "*.pt"
print('download:', os.path.abspath(f'{OUT}/../lightad_results.zip'))
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
os.makedirs("notebooks", exist_ok=True)
with open("notebooks/LightAD_Colab_Kaggle.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("wrote notebooks/LightAD_Colab_Kaggle.ipynb")
