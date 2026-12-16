# Phase 3E: Frozen DMoCo-Fwd-GD Benchmark Report

- Frozen config: `{'mode': 'frozen', 'noise_mode': 'no_corr', 'rank_k': 4, 'grid_ds': 4, 'vel_iters': 60, 'vel_lr': 0.015, 'v_max': 0.12, 'ss_steps': 5, 'init_iters': 12, 'moco_iters': 24, 'patch_size': 12, 'lipschitz_iters': 10, 'step_safety': 0.9, 'pseudo_rep_n': 6, 'div_weight': 0.01, 'min_cell_det': 0.0001, 'max_motion_halvings': 10}`; pre-registered held-out ablation scans: `['fs_0111_0_55T.h5', 'fs_0157_0_55T.h5', 'fs_0120_0_55T.h5', 'fs_0089_1_5T.h5', 'fs_0084_1_5T.h5', 'fs_0079_1_5T.h5', 'fs_0039_3T.h5', 'fs_0020_3T.h5', 'fs_0032_3T.h5']`; dev scans excluded from generalization cohort: `['fs_0151_0_55T.h5', 'fs_0009_1_5T.h5', 'fs_0038_3T.h5']`.

SENSE magnitude references use Walsh maps from fully sampled evaluation frames only. Jacobian quantiles use the lower of both maps’ minimum corner determinants per cell. Leave50 times include reconstruction and synthesis.

## Part 1: Main n=36/34 Frozen DMoCo-Fwd-GD vs Euler Zero-Motion + Locked LLR-GD

### Cohort `cohort_n36_all` (`n = 36`)

#### `R8x_vista` (`n = 36`)

| Method | RSS PSNR ROI | SENSE PSNR ROI | HFEN ROI | ED/ES Dice | LV/MYO HD95 | |ΔFAC| Auto | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `euler_zero_motion` | 30.48 | 32.66 | 0.214 | 0.9234 | 3.25 | 4.95 | n/a |
| `dmoco_frozen_no_corr` | 30.38 | 32.81 | 0.216 | 0.9182 | 3.42 | 7.52 | n/a |

Minimum cell determinant 0.000101. Motion stopped at the last feasible iterate on 14/36 scans. Mean inverse consistency error 0.0042 px.

| T5 control | Effective rank | Centered effective rank |
|---|---:|---:|
| eul | 1.3147 | 2.8397 |
| lag | 1.2493 | 4.4881 |
| ctrl_wrong_warp | 1.2768 | 4.4182 |
| ctrl_shuffled_mean | 1.4445 | 4.2860 |

| Metric | Comparator | DMoCo-Frozen | Ref | Δ [95% CI] | Wins | p (Wilcoxon) |
|---|---|---:|---:|---:|---:|---:|
| `psnr_roi` | `euler_zero_motion` | 30.3781 | 30.4830 | -0.1049 [-0.4024, +0.1649] | 11/36 | 1.81e-01 |
| `psnr_roi` | `llr_gd_fista` | 30.3781 | 30.4837 | -0.1057 [-0.4310, +0.1917] | 12/36 | 2.20e-01 |
| `psnr_roi` | `llr_gd_vamp` | 30.3781 | 30.8064 | -0.4284 [-0.6357, -0.2668] | 4/36 | 1.67e-07 |
| `sense_psnr_roi` | `euler_zero_motion` | 32.8141 | 32.6558 | +0.1583 [-0.3006, +0.5793] | 18/36 | 5.39e-01 |
| `mean_dice_edes` | `euler_zero_motion` | 0.9182 | 0.9234 | -0.0052 [-0.0144, +0.0070] | 7/36 | 4.44e-04 |
| `mean_dice_edes` | `llr_gd_fista` | 0.9182 | 0.9333 | -0.0151 [-0.0272, -0.0067] | 7/36 | 9.96e-05 |
| `mean_dice_edes` | `llr_gd_vamp` | 0.9182 | 0.9311 | -0.0129 [-0.0192, -0.0077] | 6/36 | 1.21e-05 |
| `lv_myo_hd95_mm` | `euler_zero_motion` | 3.4157 | 3.2453 | +0.1705 [+0.0439, +0.3101] | 5/36 | 1.87e-02 |
| `lv_myo_hd95_mm` | `llr_gd_fista` | 3.4157 | 2.6727 | +0.7430 [+0.1017, +1.7318] | 4/36 | 4.61e-03 |
| `lv_myo_hd95_mm` | `llr_gd_vamp` | 3.4157 | 2.8318 | +0.5839 [+0.1188, +1.3040] | 2/36 | 6.29e-04 |
| `abs_lv_fac_err_auto_pp` | `euler_zero_motion` | 7.5167 | 4.9470 | +2.5698 [+0.9269, +4.7223] | 8/36 | 1.45e-03 |
| `abs_lv_fac_err_auto_pp` | `llr_gd_fista` | 7.5167 | 5.5365 | +1.9802 [+0.3629, +3.9788] | 12/36 | 6.32e-03 |
| `abs_lv_fac_err_auto_pp` | `llr_gd_vamp` | 7.5167 | 6.0529 | +1.4638 [-0.2099, +3.5842] | 16/36 | 3.23e-01 |

#### `R12x_vista` (`n = 36`)

| Method | RSS PSNR ROI | SENSE PSNR ROI | HFEN ROI | ED/ES Dice | LV/MYO HD95 | |ΔFAC| Auto | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `euler_zero_motion` | 29.34 | 30.56 | 0.275 | 0.8723 | 3.72 | 8.52 | n/a |
| `dmoco_frozen_no_corr` | 29.39 | 30.90 | 0.275 | 0.8883 | 3.56 | 8.89 | n/a |

Minimum cell determinant 0.000105. Motion stopped at the last feasible iterate on 10/36 scans. Mean inverse consistency error 0.0037 px.

| T5 control | Effective rank | Centered effective rank |
|---|---:|---:|
| eul | 1.2215 | 2.8899 |
| lag | 1.1921 | 4.3765 |
| ctrl_wrong_warp | 1.2080 | 4.3282 |
| ctrl_shuffled_mean | 1.3142 | 4.0799 |

| Metric | Comparator | DMoCo-Frozen | Ref | Δ [95% CI] | Wins | p (Wilcoxon) |
|---|---|---:|---:|---:|---:|---:|
| `psnr_roi` | `euler_zero_motion` | 29.3920 | 29.3358 | +0.0562 [-0.1115, +0.2277] | 13/36 | 7.27e-01 |
| `psnr_roi` | `llr_gd_fista` | 29.3920 | 29.4455 | -0.0535 [-0.2519, +0.1255] | 14/36 | 2.79e-01 |
| `psnr_roi` | `llr_gd_vamp` | 29.3920 | 29.3411 | +0.0509 [-0.1059, +0.1965] | 22/36 | 1.97e-01 |
| `sense_psnr_roi` | `euler_zero_motion` | 30.8976 | 30.5626 | +0.3350 [+0.1099, +0.5478] | 24/36 | 5.69e-03 |
| `mean_dice_edes` | `euler_zero_motion` | 0.8883 | 0.8723 | +0.0160 [-0.0039, +0.0393] | 16/36 | 7.62e-01 |
| `mean_dice_edes` | `llr_gd_fista` | 0.8883 | 0.8879 | +0.0004 [-0.0098, +0.0116] | 16/36 | 3.54e-01 |
| `mean_dice_edes` | `llr_gd_vamp` | 0.8883 | 0.8876 | +0.0007 [-0.0076, +0.0099] | 20/36 | 8.22e-01 |
| `lv_myo_hd95_mm` | `euler_zero_motion` | 3.5592 | 3.7198 | -0.1606 [-0.5991, +0.1990] | 10/36 | 8.20e-01 |
| `lv_myo_hd95_mm` | `llr_gd_fista` | 3.5592 | 3.3838 | +0.1754 [-0.1759, +0.6086] | 11/36 | 6.93e-01 |
| `lv_myo_hd95_mm` | `llr_gd_vamp` | 3.5592 | 3.2504 | +0.3088 [-0.0875, +0.8606] | 10/36 | 7.57e-01 |
| `abs_lv_fac_err_auto_pp` | `euler_zero_motion` | 8.8897 | 8.5241 | +0.3656 [-2.2892, +2.6981] | 14/36 | 8.55e-02 |
| `abs_lv_fac_err_auto_pp` | `llr_gd_fista` | 8.8897 | 7.8843 | +1.0054 [-1.2905, +3.0264] | 13/36 | 9.15e-02 |
| `abs_lv_fac_err_auto_pp` | `llr_gd_vamp` | 8.8897 | 8.3645 | +0.5252 [-1.9620, +3.0750] | 20/36 | 9.94e-01 |

### Cohort `cohort_n34_generalization` (`n = 34`)

#### `R8x_vista` (`n = 34`)

| Method | RSS PSNR ROI | SENSE PSNR ROI | HFEN ROI | ED/ES Dice | LV/MYO HD95 | |ΔFAC| Auto | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `euler_zero_motion` | 30.38 | 32.50 | 0.216 | 0.9215 | 3.31 | 4.98 | n/a |
| `dmoco_frozen_no_corr` | 30.28 | 32.70 | 0.217 | 0.9171 | 3.48 | 7.44 | n/a |

Minimum cell determinant 0.000101. Motion stopped at the last feasible iterate on 14/34 scans. Mean inverse consistency error 0.0043 px.

| T5 control | Effective rank | Centered effective rank |
|---|---:|---:|
| eul | 1.3186 | 2.8717 |
| lag | 1.2540 | 4.5317 |
| ctrl_wrong_warp | 1.2816 | 4.4622 |
| ctrl_shuffled_mean | 1.4492 | 4.3076 |

| Metric | Comparator | DMoCo-Frozen | Ref | Δ [95% CI] | Wins | p (Wilcoxon) |
|---|---|---:|---:|---:|---:|---:|
| `psnr_roi` | `euler_zero_motion` | 30.2819 | 30.3772 | -0.0953 [-0.3937, +0.2139] | 11/34 | 2.49e-01 |
| `psnr_roi` | `llr_gd_fista` | 30.2819 | 30.3852 | -0.1033 [-0.4441, +0.2212] | 11/34 | 2.56e-01 |
| `psnr_roi` | `llr_gd_vamp` | 30.2819 | 30.7196 | -0.4377 [-0.6244, -0.2763] | 4/34 | 5.02e-07 |
| `sense_psnr_roi` | `euler_zero_motion` | 32.6959 | 32.5038 | +0.1921 [-0.2654, +0.6251] | 18/34 | 4.27e-01 |
| `mean_dice_edes` | `euler_zero_motion` | 0.9171 | 0.9215 | -0.0043 [-0.0139, +0.0092] | 7/34 | 1.12e-03 |
| `mean_dice_edes` | `llr_gd_fista` | 0.9171 | 0.9325 | -0.0154 [-0.0279, -0.0062] | 7/34 | 1.93e-04 |
| `mean_dice_edes` | `llr_gd_vamp` | 0.9171 | 0.9303 | -0.0131 [-0.0195, -0.0081] | 5/34 | 1.25e-05 |
| `lv_myo_hd95_mm` | `euler_zero_motion` | 3.4815 | 3.3088 | +0.1727 [+0.0478, +0.3256] | 5/34 | 2.79e-02 |
| `lv_myo_hd95_mm` | `llr_gd_fista` | 3.4815 | 2.7010 | +0.7804 [+0.1035, +1.7994] | 4/34 | 6.42e-03 |
| `lv_myo_hd95_mm` | `llr_gd_vamp` | 3.4815 | 2.8643 | +0.6172 [+0.1254, +1.3646] | 1/34 | 7.76e-04 |
| `abs_lv_fac_err_auto_pp` | `euler_zero_motion` | 7.4414 | 4.9811 | +2.4603 [+0.6101, +4.6247] | 8/34 | 3.61e-03 |
| `abs_lv_fac_err_auto_pp` | `llr_gd_fista` | 7.4414 | 5.4814 | +1.9600 [+0.1545, +3.9742] | 11/34 | 1.01e-02 |
| `abs_lv_fac_err_auto_pp` | `llr_gd_vamp` | 7.4414 | 6.0167 | +1.4246 [-0.3149, +3.5768] | 15/34 | 3.70e-01 |

#### `R12x_vista` (`n = 34`)

| Method | RSS PSNR ROI | SENSE PSNR ROI | HFEN ROI | ED/ES Dice | LV/MYO HD95 | |ΔFAC| Auto | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `euler_zero_motion` | 29.21 | 30.42 | 0.277 | 0.8701 | 3.79 | 8.51 | n/a |
| `dmoco_frozen_no_corr` | 29.28 | 30.78 | 0.276 | 0.8868 | 3.62 | 8.79 | n/a |

Minimum cell determinant 0.000105. Motion stopped at the last feasible iterate on 10/34 scans. Mean inverse consistency error 0.0038 px.

| T5 control | Effective rank | Centered effective rank |
|---|---:|---:|
| eul | 1.2247 | 2.9306 |
| lag | 1.1958 | 4.4313 |
| ctrl_wrong_warp | 1.2117 | 4.3811 |
| ctrl_shuffled_mean | 1.3180 | 4.1119 |

| Metric | Comparator | DMoCo-Frozen | Ref | Δ [95% CI] | Wins | p (Wilcoxon) |
|---|---|---:|---:|---:|---:|---:|
| `psnr_roi` | `euler_zero_motion` | 29.2765 | 29.2105 | +0.0661 [-0.0974, +0.2438] | 13/34 | 8.79e-01 |
| `psnr_roi` | `llr_gd_fista` | 29.2765 | 29.3281 | -0.0515 [-0.2510, +0.1383] | 13/34 | 3.43e-01 |
| `psnr_roi` | `llr_gd_vamp` | 29.2765 | 29.2293 | +0.0472 [-0.1067, +0.1901] | 21/34 | 2.49e-01 |
| `sense_psnr_roi` | `euler_zero_motion` | 30.7792 | 30.4220 | +0.3572 [+0.1190, +0.5966] | 23/34 | 4.59e-03 |
| `mean_dice_edes` | `euler_zero_motion` | 0.8868 | 0.8701 | +0.0168 [-0.0027, +0.0428] | 14/34 | 7.23e-01 |
| `mean_dice_edes` | `llr_gd_fista` | 0.8868 | 0.8866 | +0.0002 [-0.0100, +0.0109] | 15/34 | 3.34e-01 |
| `mean_dice_edes` | `llr_gd_vamp` | 0.8868 | 0.8871 | -0.0003 [-0.0087, +0.0095] | 18/34 | 5.10e-01 |
| `lv_myo_hd95_mm` | `euler_zero_motion` | 3.6219 | 3.7885 | -0.1666 [-0.6500, +0.2040] | 9/34 | 7.70e-01 |
| `lv_myo_hd95_mm` | `llr_gd_fista` | 3.6219 | 3.4312 | +0.1906 [-0.1715, +0.6539] | 10/34 | 5.92e-01 |
| `lv_myo_hd95_mm` | `llr_gd_vamp` | 3.6219 | 3.2581 | +0.3638 [-0.0322, +0.9658] | 8/34 | 4.29e-01 |
| `abs_lv_fac_err_auto_pp` | `euler_zero_motion` | 8.7935 | 8.5115 | +0.2820 [-2.6434, +2.7003] | 13/34 | 1.06e-01 |
| `abs_lv_fac_err_auto_pp` | `llr_gd_fista` | 8.7935 | 7.7350 | +1.0586 [-1.2008, +3.0940] | 12/34 | 8.11e-02 |
| `abs_lv_fac_err_auto_pp` | `llr_gd_vamp` | 8.7935 | 8.0857 | +0.7078 [-1.8981, +3.3917] | 19/34 | 8.79e-01 |

## Part 2: Held-out valK Isolation Ablations (PREREG_9)

### `R8x_vista` (`n = 9`)

Mean acceleration after validation holdout 8.54×.

| Config | RSS PSNR | SENSE PSNR | HFEN | train_k_res | val_k_res | v_lag | L_v | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `euler_zero_motion` | 28.83 | 30.57 | 0.285 | 0.124 | 0.557 | 0.342 | 0.975 | 4.65 |
| `frozen_no_corr` | 28.91 | 30.76 | 0.287 | 0.127 | 0.556 | 0.342 | 2.671 | 5.07 |
| `frozen_scalar` | 28.91 | 30.75 | 0.287 | 0.127 | 0.558 | 0.318 | 2.676 | 5.08 |
| `frozen_pseudo_rep` | 28.84 | 30.08 | 0.303 | 0.119 | 0.617 | 0.015 | 2.683 | 7.14 |
| `joint_no_corr` | 28.89 | 30.71 | 0.293 | 0.127 | 0.579 | 0.342 | 2.421 | 7.08 |

### `R12x_vista` (`n = 9`)

Mean acceleration after validation holdout 12.82×.

| Config | RSS PSNR | SENSE PSNR | HFEN | train_k_res | val_k_res | v_lag | L_v | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `euler_zero_motion` | 27.91 | 29.01 | 0.291 | 0.114 | 0.607 | 0.279 | 0.956 | 4.64 |
| `frozen_no_corr` | 28.15 | 29.39 | 0.293 | 0.117 | 0.604 | 0.279 | 2.211 | 5.06 |
| `frozen_scalar` | 28.14 | 29.37 | 0.293 | 0.117 | 0.606 | 0.260 | 2.216 | 5.08 |
| `frozen_pseudo_rep` | 27.83 | 28.55 | 0.316 | 0.110 | 0.665 | 0.016 | 2.214 | 7.12 |
| `joint_no_corr` | 28.04 | 29.24 | 0.304 | 0.117 | 0.629 | 0.279 | 1.898 | 7.03 |

## Part 3: Leave-50%-Phases-Out Continuous Synthesis (R=8x VISTA)

Combined acceleration range [15.273, 16.364] (including omitted phases).

| Method | RSS PSNR ROI | SENSE PSNR ROI | HFEN ROI | SSIM ROI | Time (s) |
|---|---:|---:|---:|---:|---:|
| `gd_fista_linear` | 27.85 | 28.62 | 0.328 | 0.8090 | 0.78 |
| `gd_fista_cubic` | 27.70 | 28.43 | 0.335 | 0.8038 | 0.66 |
| `gd_fista_postflow` | 27.46 | 28.27 | 0.356 | 0.8029 | 1.04 |
| `promptmr_plus_postflow` | 29.30 | n/a | 0.305 | 0.8748 | 6.04 |
| `dmoco_frozen_continuous` | 27.75 | 28.69 | 0.339 | 0.8093 | 2.58 |

- gd_fista_postflow had 3 velocity-limited query phases and a minimum query determinant of 0.004418.
- promptmr_plus_postflow had 5 velocity-limited query phases and a minimum query determinant of 0.009421.
- dmoco_frozen_continuous had 4 velocity-limited query phases and a minimum query determinant of 0.016601.

Figure: `fig_phase3e_leave50_synthesis.png` (300 DPI, `fs_0111_0_55T`, `fs_0089_1_5T`, `fs_0039_3T`, held-out odd frame GT, GD-FISTA Linear, GD-FISTA PostFlow, PromptMR+ + PostFlow, Frozen DMoCo-Fwd-GD + 5x error).
