# Phase 4A.3 Development Report — Physical 4D Volume Synthesis

## Mode: magnitude

### spatial_only (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 17.1476 | 20.3404 | 0.5270 | 1.0582 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 16.7068 | 19.9981 | 0.5101 | 1.1331 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 17.7483 | 20.8360 | 0.5877 | 1.0080 | 0.213393 | 0.000000 | 0.6906 | 0.0000 | 0.1628 | 0.2515 | 0.0000 | 0.1682 | 0.9428 | 0.0024 | 0.0228 | 0.9546 |
| gauge_metamorphosis_4d | 17.7509 | 20.8455 | 0.5843 | 1.0116 | 0.144603 | 0.005152 | 0.6474 | 0.0687 | 0.2030 | 0.1989 | 0.0000 | 0.1329 | 0.7367 | 0.0007 | 0.0161 | 0.6940 |

Paired PSNR comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | 0.6033 | 0.2193 | 3 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | 0.6008 | 0.3048 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0026 | 0.0174 | 2 | 0 | None |

Paired psnr_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | 0.5051 | 0.6169 | 3 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | 0.4956 | 0.6452 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0095 | -0.0283 | 1 | 0 | None |

Paired ssim_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | 0.0572 | 0.0788 | 3 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | 0.0607 | 0.0847 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | -0.0034 | -0.0024 | 0 | 0 | None |

Paired hfen_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | -0.0466 | -0.0565 | 3 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | -0.0502 | -0.0662 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0036 | 0.0055 | 1 | 0 | None |

### joint_spatiotemporal (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 17.1458 | 20.3422 | 0.5276 | 1.0576 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 16.7059 | 19.9987 | 0.5108 | 1.1330 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 17.7431 | 20.8418 | 0.5876 | 1.0050 | 0.213195 | 0.000000 | 0.6907 | 0.0000 | 0.1625 | 0.2513 | 0.0000 | 0.1682 | 0.9388 | 0.0023 | 0.0228 | 0.9832 |
| gauge_metamorphosis_4d | 17.7518 | 20.8365 | 0.5834 | 1.0113 | 0.144816 | 0.005130 | 0.6482 | 0.0685 | 0.1950 | 0.1992 | 0.0000 | 0.1331 | 0.7366 | 0.0007 | 0.0162 | 0.6991 |

Paired PSNR comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | 0.6060 | 0.2193 | 3 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | 0.5973 | 0.3036 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0087 | 0.0207 | 2 | 0 | None |

Paired psnr_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | 0.4943 | 0.6097 | 3 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | 0.4996 | 0.6717 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | -0.0053 | -0.0496 | 1 | 0 | None |

Paired ssim_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | 0.0558 | 0.0760 | 3 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | 0.0599 | 0.0847 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | -0.0041 | -0.0024 | 0 | 0 | None |

Paired hfen_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | -0.0463 | -0.0589 | 3 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | -0.0526 | -0.0632 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0062 | 0.0054 | 1 | 0 | None |

### leave_2of3_slices (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 16.4416 | 19.4005 | 0.4879 | 1.1195 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 15.8594 | 19.1253 | 0.4668 | 1.1751 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 16.6534 | 19.5921 | 0.5318 | 1.0948 | 0.229088 | 0.000000 | 0.6467 | 0.0000 | 0.1437 | 0.3103 | 0.0000 | 0.2071 | 1.1326 | 0.0059 | 0.0299 | 0.8404 |
| gauge_metamorphosis_4d | 16.6748 | 19.6235 | 0.5299 | 1.0905 | 0.158316 | 0.006683 | 0.6052 | 0.0792 | 0.1759 | 0.2507 | 0.0000 | 0.1659 | 0.9418 | 0.0025 | 0.0214 | 0.6866 |

Paired PSNR comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | 0.2331 | -0.0269 | 1 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | 0.2118 | -0.0092 | 1 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0213 | 0.0388 | 2 | 0 | None |

Paired psnr_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | 0.2230 | 0.3159 | 3 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | 0.1916 | 0.2491 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0315 | 0.0242 | 3 | 0 | None |

Paired ssim_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | 0.0420 | 0.0540 | 3 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | 0.0439 | 0.0593 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | -0.0019 | -0.0007 | 1 | 0 | None |

Paired hfen_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | -0.0290 | -0.0252 | 3 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | -0.0247 | -0.0272 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | -0.0043 | -0.0059 | 2 | 0 | None |

