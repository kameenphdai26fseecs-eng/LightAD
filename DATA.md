# Data

No dataset is stored in this repository. Each one is downloaded from its official source; the Colab notebook
does this automatically (MVTec AD may require accepting its licence on the MVTec website first).

| Dataset | Official source | Licence | What we use |
|---|---|---|---|
| MVTec AD | https://www.mvtec.com/company/research/datasets/mvtec-ad | CC BY-NC-SA 4.0 (non-commercial) | official `test/` folders of all 15 categories (1,725 images) and their `ground_truth/` masks; `train/good` only for the trained variants |
| VisA | https://github.com/amazon-science/spot-diff (archive `VisA_20220922.tar`) | CC BY 4.0 | official one-class split `split_csv/1cls.csv` of all 12 categories (2,162 test images) |
| BTAD | http://avires.dimi.uniud.it/papers/btad/btad.zip | as stated by the authors | official `test/` sets of products 01, 02, 03 (741 images) |
| DTD | https://www.robots.ox.ac.uk/~vgg/data/dtd/ | research use | all images, only as textures for the `texture` defect generator |

## Splits and selection data

* No custom split is used: every result uses the official test sets above. VisA is read through its official
  `split_csv/1cls.csv`; MVTec AD and BTAD through their folder structure.
* Settings of the final method are chosen on the *other* benchmark. The choices and all scores they were based on
  are in `results/final_selection_round1.json`, `results/final_selection_round2.json` and
  `results/settings_study_round1.md` / `round2.md`.
* The BTAD settings were frozen before BTAD was opened (`results/btad_frozen_settings.json`).
* In BTAD, 11 defective test images have empty official masks (one in product 02, ten in product 03). We keep the
  official masks: these images count as defective for image-level metrics and add no defect pixels.
* VisA stores mask values as 0/1; the loader treats any non-zero value as a defect.
