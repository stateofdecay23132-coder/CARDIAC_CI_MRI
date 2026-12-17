# Phase 4A.3 Development Report — Physical 4D Volume Synthesis

## Mode: magnitude

### spatial_only (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 11.2143 | 14.1342 | 0.3866 | 0.9912 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 10.6005 | 13.7817 | 0.3683 | 1.0684 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 11.4064 | 14.8304 | 0.4726 | 0.9203 | 0.301903 | 0.000000 | 0.6706 | 0.0000 | 0.2131 | 0.3458 | 0.0000 | 0.2542 | 1.0877 | 0.0004 | 0.0358 | 0.6868 |
| gauge_metamorphosis_4d | 11.4299 | 14.7199 | 0.4596 | 0.9400 | 0.214298 | 0.012187 | 0.6419 | 0.0698 | 0.2436 | 0.2912 | 0.0000 | 0.2110 | 0.9540 | 0.0000 | 0.0280 | 0.6606 |

Clinical summary:

| Method | mean_dice_3d | hidden_mean_dice_3d | myo_dice_3d | hidden_myo_dice_3d | lv_dice_3d | hidden_lv_dice_3d | mean_hd95_mm | hidden_mean_hd95_mm | abs_lv_ef_err_auto_pp | abs_lv_ef_err_oracle_pp | abs_rv_ef_err_oracle_pp | abs_lv_edv_err_ml | abs_lv_esv_err_ml | abs_myo_mass_ed_err_g | missing_seg_frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 0.8299 | 0.7603 | 0.8703 | 0.7971 | 0.9291 | 0.8996 | 5.1711 | 6.2598 | 6.9946 | 2.0449 | 16.3427 | 13.4566 | 0.4145 | 1.7076 | 0.0000 |
| cubic_bspline_z | 0.8732 | 0.8502 | 0.8732 | 0.8045 | 0.9354 | 0.9136 | 4.0448 | 2.8741 | 8.1373 | 1.1816 | 1.0349 | 14.2538 | 0.4783 | 0.9710 | 0.0000 |
| gauge_svf_4d | 0.8658 | 0.8409 | 0.8817 | 0.8322 | 0.9387 | 0.9205 | 4.6471 | 4.8256 | 8.8197 | 0.5013 | 5.3244 | 11.8941 | 2.5829 | 0.5357 | 0.0000 |
| gauge_metamorphosis_4d | 0.8693 | 0.8476 | 0.8808 | 0.8289 | 0.9419 | 0.9279 | 4.6471 | 4.1756 | 8.6822 | 0.8238 | 4.5113 | 12.8188 | 1.9133 | 0.6696 | 0.0000 |

Paired PSNR comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 0.2157 | 0.2157 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 0.1921 | 0.1921 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | 0.0236 | 0.0236 | 1 | 0 | None |

Paired psnr_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 0.5857 | 0.5857 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 0.6961 | 0.6961 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | -0.1105 | -0.1105 | 0 | 0 | None |

Paired ssim_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 0.0730 | 0.0730 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 0.0860 | 0.0860 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | -0.0130 | -0.0130 | 0 | 0 | None |

Paired hfen_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | -0.0512 | -0.0512 | 0 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | -0.0710 | -0.0710 | 0 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | 0.0197 | 0.0197 | 1 | 0 | None |

Paired clinical comparisons:

### mean_dice_3d

Paired clinical mean_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 0.0394 | 0.0394 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 0.0358 | 0.0358 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | 0.0036 | 0.0036 | 1 | 0 | None |

### hidden_mean_dice_3d

Paired clinical hidden_mean_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 0.0873 | 0.0873 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 0.0807 | 0.0807 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | 0.0066 | 0.0066 | 1 | 0 | None |

### myo_dice_3d

Paired clinical myo_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 0.0105 | 0.0105 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 0.0114 | 0.0114 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | -0.0009 | -0.0009 | 0 | 0 | None |

### hidden_myo_dice_3d

Paired clinical hidden_myo_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 0.0318 | 0.0318 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 0.0350 | 0.0350 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | -0.0032 | -0.0032 | 0 | 0 | None |

### lv_dice_3d

Paired clinical lv_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 0.0128 | 0.0128 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 0.0096 | 0.0096 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | 0.0032 | 0.0032 | 1 | 0 | None |

### hidden_lv_dice_3d

Paired clinical hidden_lv_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 0.0283 | 0.0283 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 0.0209 | 0.0209 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | 0.0074 | 0.0074 | 1 | 0 | None |

### mean_hd95_mm

Paired clinical mean_hd95_mm comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | -0.5240 | -0.5240 | 0 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | -0.5240 | -0.5240 | 0 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | 0.0000 | 0.0000 | 0 | 1 | None |

### hidden_mean_hd95_mm

Paired clinical hidden_mean_hd95_mm comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | -2.0842 | -2.0842 | 0 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | -1.4341 | -1.4341 | 0 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | -0.6501 | -0.6501 | 0 | 0 | None |

### abs_lv_ef_err_auto_pp

Paired clinical abs_lv_ef_err_auto_pp comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 1.6876 | 1.6876 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 1.8250 | 1.8250 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | -0.1375 | -0.1375 | 0 | 0 | None |

### abs_lv_ef_err_oracle_pp

Paired clinical abs_lv_ef_err_oracle_pp comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | -1.2210 | -1.2210 | 0 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | -1.5436 | -1.5436 | 0 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | 0.3225 | 0.3225 | 1 | 0 | None |

### abs_rv_ef_err_oracle_pp

Paired clinical abs_rv_ef_err_oracle_pp comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | -11.8313 | -11.8313 | 0 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | -11.0182 | -11.0182 | 0 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | -0.8131 | -0.8131 | 0 | 0 | None |

### abs_lv_edv_err_ml

Paired clinical abs_lv_edv_err_ml comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | -0.6378 | -0.6378 | 0 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | -1.5625 | -1.5625 | 0 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | 0.9247 | 0.9247 | 1 | 0 | None |

### abs_lv_esv_err_ml

Paired clinical abs_lv_esv_err_ml comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 1.4987 | 1.4987 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 2.1684 | 2.1684 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | -0.6696 | -0.6696 | 0 | 0 | None |

### abs_myo_mass_ed_err_g

Paired clinical abs_myo_mass_ed_err_g comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | -1.0379 | -1.0379 | 0 | 0 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | -1.1719 | -1.1719 | 0 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | 0.1339 | 0.1339 | 1 | 0 | None |

### missing_seg_frac

Paired clinical missing_seg_frac comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 1 | 0 | 0.0000 | 0.0000 | 0 | 1 | None |
| gauge_svf_4d - linear_z | 1 | 1 | 0 | 0.0000 | 0.0000 | 0 | 1 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | 1 | 0 | 0.0000 | 0.0000 | 0 | 1 | None |

