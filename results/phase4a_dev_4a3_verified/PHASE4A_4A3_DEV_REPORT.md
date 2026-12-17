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
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | -0.0466 | -0.0565 | 0 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | -0.0502 | -0.0662 | 0 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0036 | 0.0055 | 2 | 0 | None |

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
| gauge_metamorphosis_4d - linear_z | 3 | 3 | 0 | -0.0463 | -0.0589 | 0 | 0 | None |
| gauge_svf_4d - linear_z | 3 | 3 | 0 | -0.0526 | -0.0632 | 0 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0062 | 0.0054 | 2 | 0 | None |

## Mode: multicoil_R8x

### spatial_only (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 15.2046 | 19.8351 | 0.4742 | 1.0037 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 15.4573 | 19.8610 | 0.4623 | 1.0474 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| linear_z_mag | 16.8487 | 20.2183 | 0.4770 | 1.0185 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z_mag | 16.4648 | 20.0011 | 0.4628 | 1.0737 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_linear_z | 16.8438 | 20.1997 | 0.4765 | 1.0188 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_cubic_z | 16.4652 | 19.9981 | 0.4635 | 1.0724 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| svf_magnitude | 17.4706 | 20.7218 | 0.5513 | 0.9633 | 0.350710 | 0.000000 | 0.7803 | 0.0000 | 0.1072 | 0.3733 | 0.0000 | 0.2544 | 1.3444 | 0.0054 | 0.0365 | 1.3233 |
| metamorphosis_magnitude | 17.4368 | 20.7687 | 0.5530 | 0.9611 | 0.250717 | 0.012970 | 0.7576 | 0.0447 | 0.1226 | 0.3059 | 0.0000 | 0.2065 | 1.1583 | 0.0024 | 0.0268 | 1.1982 |
| gauge_svf_4d | 17.4500 | 20.6840 | 0.5503 | 0.9648 | 0.351971 | 0.000000 | 0.7636 | 0.0000 | 0.1073 | 0.3754 | 0.0000 | 0.2563 | 1.3409 | 0.0055 | 0.0368 | 1.3489 |
| gauge_metamorphosis_4d | 17.4161 | 20.7413 | 0.5524 | 0.9614 | 0.252107 | 0.013967 | 0.7410 | 0.0472 | 0.1244 | 0.3079 | 0.0000 | 0.2085 | 1.1530 | 0.0023 | 0.0272 | 1.2469 |

Paired PSNR comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 3 | 3 | 0 | 0.5674 | 0.1801 | 3 | 0 | None |
| gauge_svf_4d - linear_z_mag | 3 | 3 | 0 | 0.6013 | 0.3335 | 3 | 0 | None |
| metamorphosis_magnitude - linear_z_mag | 3 | 3 | 0 | 0.5881 | 0.2256 | 3 | 0 | None |
| svf_magnitude - linear_z_mag | 3 | 3 | 0 | 0.6219 | 0.3706 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | -0.0339 | 0.0055 | 2 | 0 | None |
| gauge_metamorphosis_4d - svf_magnitude | 3 | 3 | 0 | -0.0545 | 0.0026 | 2 | 0 | None |
| metamorphosis_magnitude - svf_magnitude | 3 | 3 | 0 | -0.0338 | 0.0072 | 2 | 0 | None |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 3 | 3 | 0 | -0.0207 | -0.0121 | 0 | 0 | None |

Paired psnr_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 3 | 3 | 0 | 0.5230 | 0.5197 | 3 | 0 | None |
| gauge_svf_4d - linear_z_mag | 3 | 3 | 0 | 0.4658 | 0.4260 | 3 | 0 | None |
| metamorphosis_magnitude - linear_z_mag | 3 | 3 | 0 | 0.5504 | 0.5429 | 3 | 0 | None |
| svf_magnitude - linear_z_mag | 3 | 3 | 0 | 0.5035 | 0.4594 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0573 | 0.0928 | 2 | 0 | None |
| gauge_metamorphosis_4d - svf_magnitude | 3 | 3 | 0 | 0.0195 | 0.0602 | 2 | 0 | None |
| metamorphosis_magnitude - svf_magnitude | 3 | 3 | 0 | 0.0469 | 0.0835 | 2 | 0 | None |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 3 | 3 | 0 | -0.0274 | -0.0233 | 0 | 0 | None |

Paired ssim_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 3 | 3 | 0 | 0.0754 | 0.0731 | 3 | 0 | None |
| gauge_svf_4d - linear_z_mag | 3 | 3 | 0 | 0.0733 | 0.0745 | 3 | 0 | None |
| metamorphosis_magnitude - linear_z_mag | 3 | 3 | 0 | 0.0760 | 0.0723 | 3 | 0 | None |
| svf_magnitude - linear_z_mag | 3 | 3 | 0 | 0.0743 | 0.0751 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0021 | 0.0021 | 2 | 0 | None |
| gauge_metamorphosis_4d - svf_magnitude | 3 | 3 | 0 | 0.0011 | 0.0012 | 2 | 0 | None |
| metamorphosis_magnitude - svf_magnitude | 3 | 3 | 0 | 0.0017 | 0.0015 | 2 | 0 | None |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 3 | 3 | 0 | -0.0006 | -0.0003 | 1 | 0 | None |

Paired hfen_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 3 | 3 | 0 | -0.0571 | -0.0605 | 0 | 0 | None |
| gauge_svf_4d - linear_z_mag | 3 | 3 | 0 | -0.0536 | -0.0545 | 0 | 0 | None |
| metamorphosis_magnitude - linear_z_mag | 3 | 3 | 0 | -0.0573 | -0.0613 | 0 | 0 | None |
| svf_magnitude - linear_z_mag | 3 | 3 | 0 | -0.0552 | -0.0556 | 0 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | -0.0034 | -0.0024 | 0 | 0 | None |
| gauge_metamorphosis_4d - svf_magnitude | 3 | 3 | 0 | -0.0019 | -0.0005 | 0 | 0 | None |
| metamorphosis_magnitude - svf_magnitude | 3 | 3 | 0 | -0.0022 | -0.0011 | 1 | 0 | None |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 3 | 3 | 0 | 0.0002 | 0.0007 | 2 | 0 | None |

### joint_spatiotemporal (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 15.1642 | 19.7711 | 0.4605 | 1.0093 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 15.4123 | 19.7577 | 0.4465 | 1.0517 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| linear_z_mag | 16.8183 | 20.1439 | 0.4638 | 1.0212 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z_mag | 16.4513 | 19.9303 | 0.4480 | 1.0728 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_linear_z | 16.8114 | 20.1242 | 0.4632 | 1.0218 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_cubic_z | 16.4503 | 19.9254 | 0.4483 | 1.0720 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| svf_magnitude | 17.4346 | 20.6721 | 0.5379 | 0.9684 | 0.348640 | 0.000000 | 0.7749 | 0.0000 | 0.1078 | 0.3733 | 0.0000 | 0.2544 | 1.3384 | 0.0055 | 0.0366 | 1.3381 |
| metamorphosis_magnitude | 17.4087 | 20.7176 | 0.5393 | 0.9657 | 0.247808 | 0.012949 | 0.7520 | 0.0457 | 0.1243 | 0.3071 | 0.0000 | 0.2066 | 1.1656 | 0.0026 | 0.0269 | 1.1544 |
| gauge_svf_4d | 17.4175 | 20.6380 | 0.5374 | 0.9677 | 0.349329 | 0.000000 | 0.7571 | 0.0000 | 0.1027 | 0.3752 | 0.0000 | 0.2564 | 1.3342 | 0.0056 | 0.0369 | 1.3574 |
| gauge_metamorphosis_4d | 17.3894 | 20.7015 | 0.5396 | 0.9635 | 0.249735 | 0.014003 | 0.7344 | 0.0479 | 0.1258 | 0.3093 | 0.0000 | 0.2085 | 1.1649 | 0.0026 | 0.0273 | 1.1404 |

Paired PSNR comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 3 | 3 | 0 | 0.5710 | 0.1852 | 3 | 0 | None |
| gauge_svf_4d - linear_z_mag | 3 | 3 | 0 | 0.5991 | 0.3332 | 3 | 0 | None |
| metamorphosis_magnitude - linear_z_mag | 3 | 3 | 0 | 0.5904 | 0.2354 | 3 | 0 | None |
| svf_magnitude - linear_z_mag | 3 | 3 | 0 | 0.6163 | 0.3724 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | -0.0281 | 0.0023 | 2 | 0 | None |
| gauge_metamorphosis_4d - svf_magnitude | 3 | 3 | 0 | -0.0452 | 0.0026 | 2 | 0 | None |
| metamorphosis_magnitude - svf_magnitude | 3 | 3 | 0 | -0.0259 | 0.0013 | 2 | 0 | None |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 3 | 3 | 0 | -0.0193 | -0.0091 | 1 | 0 | None |

Paired psnr_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 3 | 3 | 0 | 0.5576 | 0.5874 | 3 | 0 | None |
| gauge_svf_4d - linear_z_mag | 3 | 3 | 0 | 0.4941 | 0.4789 | 3 | 0 | None |
| metamorphosis_magnitude - linear_z_mag | 3 | 3 | 0 | 0.5737 | 0.5906 | 3 | 0 | None |
| svf_magnitude - linear_z_mag | 3 | 3 | 0 | 0.5282 | 0.5171 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0635 | 0.0721 | 3 | 0 | None |
| gauge_metamorphosis_4d - svf_magnitude | 3 | 3 | 0 | 0.0294 | 0.0702 | 2 | 0 | None |
| metamorphosis_magnitude - svf_magnitude | 3 | 3 | 0 | 0.0455 | 0.0735 | 2 | 0 | None |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 3 | 3 | 0 | -0.0161 | -0.0045 | 0 | 0 | None |

Paired ssim_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 3 | 3 | 0 | 0.0758 | 0.0753 | 3 | 0 | None |
| gauge_svf_4d - linear_z_mag | 3 | 3 | 0 | 0.0736 | 0.0727 | 3 | 0 | None |
| metamorphosis_magnitude - linear_z_mag | 3 | 3 | 0 | 0.0755 | 0.0761 | 3 | 0 | None |
| svf_magnitude - linear_z_mag | 3 | 3 | 0 | 0.0741 | 0.0753 | 3 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | 0.0022 | 0.0026 | 3 | 0 | None |
| gauge_metamorphosis_4d - svf_magnitude | 3 | 3 | 0 | 0.0017 | 0.0024 | 3 | 0 | None |
| metamorphosis_magnitude - svf_magnitude | 3 | 3 | 0 | 0.0014 | 0.0008 | 3 | 0 | None |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 3 | 3 | 0 | 0.0003 | -0.0007 | 1 | 0 | None |

Paired hfen_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 3 | 3 | 0 | -0.0576 | -0.0554 | 0 | 0 | None |
| gauge_svf_4d - linear_z_mag | 3 | 3 | 0 | -0.0535 | -0.0521 | 0 | 0 | None |
| metamorphosis_magnitude - linear_z_mag | 3 | 3 | 0 | -0.0555 | -0.0539 | 0 | 0 | None |
| svf_magnitude - linear_z_mag | 3 | 3 | 0 | -0.0527 | -0.0493 | 0 | 0 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 3 | 3 | 0 | -0.0041 | -0.0045 | 0 | 0 | None |
| gauge_metamorphosis_4d - svf_magnitude | 3 | 3 | 0 | -0.0049 | -0.0048 | 0 | 0 | None |
| metamorphosis_magnitude - svf_magnitude | 3 | 3 | 0 | -0.0028 | -0.0032 | 0 | 0 | None |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 3 | 3 | 0 | -0.0021 | -0.0016 | 0 | 0 | None |

