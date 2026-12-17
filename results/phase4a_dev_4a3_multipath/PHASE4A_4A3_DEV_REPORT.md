# Phase 4A.3 Development Report — Physical 4D Volume Synthesis

## Mode: magnitude

### spatial_only (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 17.1476 | 20.2726 | 0.4722 | 1.0489 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 16.6900 | 20.1018 | 0.4790 | 1.1039 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 17.7483 | 20.8278 | 0.5319 | 0.9914 | 0.213393 | 0.000000 | 0.6906 | 0.0000 | 0.1628 | 0.2515 | 0.0000 | 0.1682 | 0.9428 | 0.0024 | 0.0228 | 0.9546 |
| gauge_metamorphosis_4d | 17.6447 | 20.5661 | 0.5207 | 1.0236 | 0.144603 | 0.005152 | 0.6474 | 0.0687 | 0.2030 | 0.1989 | 0.0000 | 0.1329 | 0.7367 | 0.0007 | 0.0161 | 0.6940 |

Paired PSNR comparisons:

| Comparison | n | mean_delta | median_delta | wins | ci95 |
|---|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 0.4972 | 0.1367 | 3 | None |
| gauge_svf_4d - linear_z | 3 | 0.6008 | 0.3048 | 3 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | -0.1036 | -0.0652 | 1 | None |

### joint_spatiotemporal (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 17.1458 | 20.2680 | 0.4788 | 1.0497 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 16.6891 | 20.0930 | 0.4850 | 1.1058 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 17.7431 | 20.8043 | 0.5355 | 0.9924 | 0.213195 | 0.000000 | 0.6907 | 0.0000 | 0.1625 | 0.2513 | 0.0000 | 0.1682 | 0.9388 | 0.0023 | 0.0228 | 0.9832 |
| gauge_metamorphosis_4d | 17.6449 | 20.5300 | 0.5225 | 1.0274 | 0.144816 | 0.005130 | 0.6482 | 0.0685 | 0.1950 | 0.1992 | 0.0000 | 0.1331 | 0.7366 | 0.0007 | 0.0162 | 0.6991 |

Paired PSNR comparisons:

| Comparison | n | mean_delta | median_delta | wins | ci95 |
|---|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 3 | 0.4991 | 0.1372 | 3 | None |
| gauge_svf_4d - linear_z | 3 | 0.5973 | 0.3036 | 3 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | -0.0982 | -0.0607 | 1 | None |

## Mode: multicoil_R8x

### spatial_only (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 15.4281 | 19.8206 | 0.4810 | 0.9913 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 15.4857 | 19.8664 | 0.4804 | 1.0223 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| linear_z_mag | 16.8486 | 20.1372 | 0.4849 | 1.0035 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z_mag | 16.4390 | 20.0800 | 0.4849 | 1.0397 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_linear_z | 16.8423 | 20.1085 | 0.4837 | 1.0035 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_cubic_z | 16.4358 | 20.0659 | 0.4846 | 1.0387 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| svf_magnitude | 17.4415 | 20.6706 | 0.5533 | 0.9476 | 0.351236 | 0.000000 | 0.7794 | 0.0000 | 0.1083 | 0.3742 | 0.0000 | 0.2552 | 1.3347 | 0.0053 | 0.0367 | 1.3888 |
| gauge_svf_4d | 17.4214 | 20.6095 | 0.5486 | 0.9431 | 0.352695 | 0.000000 | 0.7642 | 0.0000 | 0.1086 | 0.3765 | 0.0000 | 0.2574 | 1.3315 | 0.0054 | 0.0370 | 1.3871 |
| gauge_metamorphosis_4d | 17.3368 | 20.5001 | 0.5447 | 0.9582 | 0.252376 | 0.013925 | 0.7429 | 0.0473 | 0.1290 | 0.3106 | 0.0000 | 0.2098 | 1.1547 | 0.0025 | 0.0273 | 1.1718 |

Paired PSNR comparisons:

| Comparison | n | mean_delta | median_delta | wins | ci95 |
|---|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 3 | 0.4882 | 0.1212 | 3 | None |
| gauge_svf_4d - linear_z_mag | 3 | 0.5727 | 0.3533 | 3 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | -0.0846 | -0.0432 | 1 | None |

### joint_spatiotemporal (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 15.3965 | 19.7295 | 0.4665 | 0.9993 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 15.4525 | 19.7639 | 0.4605 | 1.0255 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| linear_z_mag | 16.8282 | 20.0274 | 0.4701 | 1.0083 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z_mag | 16.4210 | 19.9597 | 0.4705 | 1.0391 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_linear_z | 16.8201 | 19.9968 | 0.4685 | 1.0091 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_cubic_z | 16.4163 | 19.9423 | 0.4695 | 1.0388 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| svf_magnitude | 17.4356 | 20.5389 | 0.5410 | 0.9562 | 0.347576 | 0.000000 | 0.7757 | 0.0000 | 0.1159 | 0.3712 | 0.0000 | 0.2530 | 1.3330 | 0.0052 | 0.0364 | 1.4106 |
| gauge_svf_4d | 17.4078 | 20.4794 | 0.5366 | 0.9504 | 0.348278 | 0.000000 | 0.7585 | 0.0000 | 0.1162 | 0.3740 | 0.0000 | 0.2558 | 1.3238 | 0.0051 | 0.0367 | 1.3866 |
| gauge_metamorphosis_4d | 17.3142 | 20.4222 | 0.5353 | 0.9603 | 0.249669 | 0.014197 | 0.7369 | 0.0479 | 0.1271 | 0.3082 | 0.0000 | 0.2087 | 1.1421 | 0.0023 | 0.0273 | 1.2348 |

Paired PSNR comparisons:

| Comparison | n | mean_delta | median_delta | wins | ci95 |
|---|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 3 | 0.4861 | 0.1146 | 3 | None |
| gauge_svf_4d - linear_z_mag | 3 | 0.5796 | 0.3282 | 3 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | -0.0935 | -0.0698 | 1 | None |

