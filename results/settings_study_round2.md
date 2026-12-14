| Setting (change from round-1 base) | VisA I-AUROC | VisA P-AUROC | VisA AUPRO | MVTec I-AUROC | MVTec P-AUROC | MVTec AUPRO | ms/img (MVTec) |
|---|---|---|---|---|---|---|---|
| backbone=dinov2reg_vitl14__layers=middle2__k_fracs=0.01-0.05-0.2__radius=2__top_frac=0.03__feat_pool=3 | 77.1 | 94.7 | 81.6 | – | – | – | – |
| backbone=dinov2reg_vitl14__layers=middle2__k_fracs=0.01-0.05-0.2__radius=2__top_frac=0.03__feat_pool=5 | 72.2 | 93.0 | 74.4 | – | – | – | – |
| backbone=dinov2reg_vitl14__layers=mid_range__k_fracs=0.01-0.05-0.2__radius=2__top_frac=0.03 | 86.5 | 95.6 | 90.6 | – | – | – | – |
| backbone=dinov2reg_vitl14__layers=lower_mid__k_fracs=0.01-0.05-0.2__radius=2__top_frac=0.03 | 81.0 | 93.8 | 87.5 | – | – | – | – |
| backbone=dinov2reg_vitl14__layers=middle2__k_fracs=0.01-0.05-0.2__radius=2__top_frac=0.03__layer_norm=calib | 86.9 | 95.7 | 90.7 | – | – | – | – |
| backbone=dinov2reg_vitl14__layers=middle2__k_fracs=0.01-0.05-0.2__radius=2__top_frac=0.03__sigma=2.0 | 87.2 | 95.5 | 90.6 | 93.0 | 90.5 | 87.5 | 80 |
| backbone=dinov2reg_vitl14__layers=middle2__k_fracs=0.01-0.05-0.2__radius=2__top_frac=0.03__sigma=8.0 | 85.8 | 95.8 | 90.2 | – | – | – | – |
| backbone=dinov2reg_vitl14__layers=middle2__k_fracs=0.01-0.05-0.2__radius=2__top_frac=0.03__ensemble=dinov2reg_vitb14 | 86.4 | 95.4 | 90.4 | – | – | – | – |
| backbone=dinov2reg_vitl14__layers=middle2__k_fracs=0.01-0.05-0.2__radius=2__top_frac=0.03 | 86.8 | 95.6 | 90.6 | 93.0 | 90.6 | 87.6 | 75 |
| layers=middle2__k_fracs=0.1__radius=2__top_frac=0.03__feat_pool=3 | – | – | – | 90.4 | 89.5 | 82.0 | 55 |
| layers=middle2__k_fracs=0.1__radius=2__top_frac=0.03__feat_pool=5 | – | – | – | 86.3 | 88.2 | 74.8 | 51 |
| layers=mid_range__k_fracs=0.1__radius=2__top_frac=0.03 | – | – | – | 92.2 | 90.8 | 88.0 | 51 |
| layers=lower_mid__k_fracs=0.1__radius=2__top_frac=0.03 | – | – | – | 88.2 | 89.8 | 86.0 | 74 |
| layers=middle2__k_fracs=0.1__radius=2__top_frac=0.03__layer_norm=calib | – | – | – | 92.9 | 90.6 | 87.9 | 76 |
| layers=middle2__k_fracs=0.1__radius=2__top_frac=0.03__sigma=2.0 | – | – | – | 93.0 | 90.5 | 87.8 | 85 |
| layers=middle2__k_fracs=0.1__radius=2__top_frac=0.03__sigma=8.0 | – | – | – | 92.6 | 90.8 | 87.9 | 88 |
| layers=middle2__k_fracs=0.1__radius=2__top_frac=0.03__ensemble=dinov2reg_vitl14 | 85.5 | 95.0 | 89.2 | 93.2 | 90.7 | 88.4 | 113 |
| layers=middle2__k_fracs=0.1__radius=2__top_frac=0.03 | 84.0 | 94.7 | 88.3 | 92.9 | 90.6 | 87.9 | 50 |

| Target | Final round-2 setting | I-AUROC | I-AP | I-F1max | P-AUROC | AUPRO |
|---|---|---|---|---|---|---|
| mvtec (chosen on visa) | backbone=dinov2reg_vitl14__layers=middle2__k_fracs=0.01-0.05-0.2__radius=2__top_frac=0.03 | 93.0 | 96.6 | 93.5 | 90.6 | 87.6 |
| visa (chosen on mvtec) | layers=middle2__k_fracs=0.1__radius=2__top_frac=0.03 | 84.0 | 86.6 | 82.2 | 94.7 | 88.3 |
