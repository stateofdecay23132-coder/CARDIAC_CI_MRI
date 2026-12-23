# Phase 4A.3.1 Development Report — Physical 4D Volume Synthesis

## Mode: multicoil_R8x

### joint_spatiotemporal (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 16.3887 | 15.6348 | 0.3705 | 1.0791 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 16.3905 | 15.4704 | 0.3533 | 1.1266 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| linear_z_mag | 17.7429 | 16.0137 | 0.3765 | 1.0891 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z_mag | 17.4096 | 15.7363 | 0.3589 | 1.1476 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_linear_z | 17.7354 | 15.9995 | 0.3761 | 1.0900 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_cubic_z | 17.4118 | 15.7436 | 0.3595 | 1.1454 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| svf_magnitude | 18.2251 | 16.2528 | 0.4401 | 1.0510 | 0.467803 | 0.000000 | 0.8302 | 0.0000 | 0.0393 | 0.4880 | 0.0000 | 0.2848 | 1.9604 | 0.0236 | 0.0370 | 1.9861 |
| metamorphosis_magnitude | 18.2628 | 16.2836 | 0.4403 | 1.0513 | 0.347126 | 0.010275 | 0.8120 | 0.0324 | 0.0448 | 0.4088 | 0.0000 | 0.2350 | 1.7570 | 0.0145 | 0.0273 | 1.8198 |
| gauge_svf_4d | 18.1900 | 16.1948 | 0.4374 | 1.0526 | 0.476515 | 0.000000 | 0.8019 | 0.0000 | 0.0390 | 0.4963 | 0.0000 | 0.2908 | 1.9731 | 0.0247 | 0.0378 | 1.9508 |
| gauge_metamorphosis_4d | 18.2309 | 16.2335 | 0.4384 | 1.0529 | 0.354980 | 0.012569 | 0.7843 | 0.0376 | 0.0439 | 0.4165 | 0.0000 | 0.2404 | 1.7761 | 0.0152 | 0.0280 | 1.7995 |

Clinical summary:

| Method | mean_dice_3d | hidden_mean_dice_3d | myo_dice_3d | hidden_myo_dice_3d | lv_dice_3d | hidden_lv_dice_3d | mean_hd95_mm | hidden_mean_hd95_mm | abs_lv_ef_err_auto_pp | abs_lv_ef_err_oracle_pp | abs_rv_ef_err_oracle_pp | abs_lv_edv_err_ml | abs_lv_esv_err_ml | abs_myo_mass_ed_err_g | missing_seg_frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 0.7507 | 0.6733 | 0.6895 | 0.5995 | 0.8273 | 0.7817 | 12.0387 | nan | 8.9502 | 9.9228 | 13.0037 | 21.0215 | 16.2871 | 17.4968 | 0.0000 |
| cubic_bspline_z | 0.7454 | 0.6615 | 0.6811 | 0.5858 | 0.8223 | 0.7727 | 12.2974 | nan | 8.9237 | 9.5752 | 12.0664 | 20.9799 | 15.4093 | 17.2288 | 0.0000 |
| linear_z_mag | 0.7574 | 0.6929 | 0.6942 | 0.6169 | 0.8344 | 0.7991 | 12.5833 | nan | 8.8071 | 9.5158 | 11.9431 | 20.7100 | 14.9191 | 17.1179 | 0.0000 |
| cubic_bspline_z_mag | 0.7521 | 0.6800 | 0.6858 | 0.5992 | 0.8294 | 0.7889 | 13.0808 | nan | 8.7599 | 9.5425 | 11.3676 | 19.5924 | 14.6755 | 17.1375 | 0.0000 |
| gauge_linear_z | 0.7570 | 0.6917 | 0.6931 | 0.6143 | 0.8343 | 0.7986 | 12.5712 | nan | 8.6742 | 9.5490 | 11.5263 | 20.6501 | 15.0096 | 16.9496 | 0.0000 |
| gauge_cubic_z | 0.7520 | 0.6800 | 0.6855 | 0.5990 | 0.8297 | 0.7899 | 13.0839 | nan | 8.5744 | 9.4543 | 11.4747 | 19.6420 | 14.6090 | 17.0947 | 0.0000 |
| svf_magnitude | 0.7723 | 0.7225 | 0.7117 | 0.6527 | 0.8377 | 0.8052 | nan | nan | 8.7784 | 10.0330 | 11.3118 | 20.0109 | 13.6121 | 16.7099 | 0.0021 |
| metamorphosis_magnitude | 0.7732 | 0.7245 | 0.7124 | 0.6544 | 0.8386 | 0.8071 | nan | nan | 8.6720 | 9.6969 | 10.9814 | 19.7859 | 13.5416 | 16.8021 | 0.0021 |
| gauge_svf_4d | 0.7695 | 0.7164 | 0.7104 | 0.6499 | 0.8363 | 0.8029 | nan | nan | 9.3619 | 10.2642 | 11.4259 | 19.9071 | 14.0338 | 16.8480 | 0.0021 |
| gauge_metamorphosis_4d | 0.7713 | 0.7208 | 0.7107 | 0.6510 | 0.8375 | 0.8053 | nan | nan | 9.0739 | 9.8318 | 10.9832 | 19.5882 | 13.8715 | 17.3673 | 0.0021 |

Paired PSNR comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.4880 | 0.4263 | 72 | 0 | [0.3878, 0.5926] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.4471 | 0.3871 | 71 | 0 | [0.3469, 0.5499] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | 0.5200 | 0.4479 | 73 | 0 | [0.4183, 0.6240] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | 0.4822 | 0.4139 | 73 | 0 | [0.3817, 0.5847] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.0409 | 0.0376 | 74 | 0 | [0.0340, 0.0480] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | 0.0058 | 0.0039 | 43 | 0 | [-0.0019, 0.0140] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0378 | 0.0342 | 72 | 0 | [0.0307, 0.0445] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | -0.0319 | -0.0293 | 2 | 0 | [-0.0369, -0.0274] |

Paired psnr_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.2198 | 0.2350 | 52 | 0 | [0.1244, 0.3131] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.1812 | 0.1924 | 52 | 0 | [0.0890, 0.2703] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | 0.2699 | 0.2855 | 58 | 0 | [0.1701, 0.3643] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | 0.2392 | 0.2327 | 56 | 0 | [0.1410, 0.3323] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.0387 | 0.0337 | 69 | 0 | [0.0298, 0.0472] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | -0.0193 | -0.0179 | 31 | 0 | [-0.0362, 0.0007] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0308 | 0.0282 | 67 | 0 | [0.0233, 0.0381] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | -0.0501 | -0.0396 | 13 | 0 | [-0.0673, -0.0335] |

Paired ssim_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.0619 | 0.0600 | 80 | 0 | [0.0561, 0.0678] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.0610 | 0.0585 | 80 | 0 | [0.0552, 0.0669] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0639 | 0.0593 | 80 | 0 | [0.0577, 0.0699] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0637 | 0.0598 | 80 | 0 | [0.0577, 0.0698] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.0010 | 0.0008 | 51 | 0 | [0.0003, 0.0016] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | -0.0017 | -0.0021 | 23 | 0 | [-0.0026, -0.0008] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0002 | -0.0000 | 40 | 0 | [-0.0004, 0.0008] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | -0.0019 | -0.0018 | 16 | 0 | [-0.0027, -0.0012] |

Paired hfen_roi comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | -0.0361 | -0.0268 | 66 | 0 | [-0.0451, -0.0275] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | -0.0364 | -0.0299 | 65 | 0 | [-0.0454, -0.0277] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | -0.0378 | -0.0295 | 68 | 0 | [-0.0468, -0.0288] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | -0.0381 | -0.0292 | 66 | 0 | [-0.0474, -0.0287] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.0003 | 0.0008 | 34 | 0 | [-0.0008, 0.0014] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | 0.0020 | 0.0020 | 27 | 0 | [0.0005, 0.0033] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0003 | 0.0010 | 34 | 0 | [-0.0007, 0.0015] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | 0.0016 | 0.0013 | 29 | 0 | [0.0004, 0.0029] |

Paired clinical comparisons:

### mean_dice_3d

Paired clinical mean_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.0139 | 0.0164 | 64 | 0 | [0.0094, 0.0183] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.0121 | 0.0130 | 62 | 0 | [0.0072, 0.0168] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0158 | 0.0171 | 66 | 0 | [0.0116, 0.0199] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0150 | 0.0170 | 64 | 0 | [0.0102, 0.0195] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.0018 | 0.0019 | 54 | 0 | [0.0004, 0.0031] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | -0.0010 | -0.0006 | 37 | 0 | [-0.0030, 0.0007] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0009 | 0.0002 | 41 | 0 | [-0.0004, 0.0022] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | -0.0019 | -0.0011 | 31 | 0 | [-0.0035, -0.0003] |

### hidden_mean_dice_3d

Paired clinical hidden_mean_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.0279 | 0.0322 | 64 | 0 | [0.0185, 0.0370] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.0235 | 0.0264 | 61 | 0 | [0.0135, 0.0333] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0316 | 0.0315 | 64 | 0 | [0.0229, 0.0403] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0296 | 0.0350 | 61 | 0 | [0.0196, 0.0393] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.0044 | 0.0038 | 55 | 0 | [0.0016, 0.0073] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | -0.0017 | -0.0004 | 38 | 0 | [-0.0057, 0.0020] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0020 | 0.0006 | 43 | 0 | [-0.0007, 0.0048] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | -0.0037 | -0.0024 | 32 | 0 | [-0.0070, -0.0004] |

### myo_dice_3d

Paired clinical myo_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.0165 | 0.0164 | 71 | 0 | [0.0121, 0.0206] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.0162 | 0.0159 | 67 | 0 | [0.0113, 0.0205] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0182 | 0.0186 | 70 | 0 | [0.0142, 0.0221] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0175 | 0.0165 | 67 | 0 | [0.0131, 0.0217] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.0003 | 0.0009 | 49 | 0 | [-0.0011, 0.0016] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | -0.0010 | -0.0010 | 31 | 0 | [-0.0028, 0.0007] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0007 | 0.0005 | 45 | 0 | [-0.0006, 0.0020] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | -0.0017 | -0.0007 | 33 | 0 | [-0.0033, -0.0001] |

### hidden_myo_dice_3d

Paired clinical hidden_myo_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.0341 | 0.0352 | 71 | 0 | [0.0252, 0.0424] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.0330 | 0.0348 | 67 | 0 | [0.0237, 0.0416] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0375 | 0.0368 | 71 | 0 | [0.0299, 0.0453] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0358 | 0.0350 | 67 | 0 | [0.0272, 0.0441] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.0010 | 0.0020 | 51 | 0 | [-0.0017, 0.0034] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | -0.0017 | -0.0021 | 34 | 0 | [-0.0052, 0.0019] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0018 | 0.0007 | 47 | 0 | [-0.0007, 0.0045] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | -0.0035 | -0.0015 | 32 | 0 | [-0.0066, -0.0003] |

### lv_dice_3d

Paired clinical lv_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.0031 | 0.0049 | 53 | 0 | [-0.0018, 0.0082] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.0019 | 0.0034 | 51 | 0 | [-0.0036, 0.0073] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0042 | 0.0050 | 53 | 0 | [-0.0006, 0.0091] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0033 | 0.0047 | 53 | 0 | [-0.0016, 0.0082] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.0012 | 0.0008 | 51 | 0 | [-0.0005, 0.0029] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | -0.0002 | 0.0001 | 40 | 0 | [-0.0031, 0.0026] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0009 | 0.0003 | 47 | 0 | [-0.0006, 0.0024] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | -0.0011 | -0.0006 | 34 | 0 | [-0.0036, 0.0015] |

### hidden_lv_dice_3d

Paired clinical hidden_lv_dice_3d comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.0063 | 0.0107 | 51 | 0 | [-0.0036, 0.0161] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.0038 | 0.0052 | 50 | 0 | [-0.0066, 0.0144] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0081 | 0.0109 | 50 | 0 | [-0.0019, 0.0177] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0062 | 0.0095 | 53 | 0 | [-0.0038, 0.0164] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.0025 | 0.0014 | 52 | 0 | [-0.0008, 0.0057] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | 0.0001 | 0.0003 | 40 | 0 | [-0.0057, 0.0057] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0019 | 0.0005 | 47 | 0 | [-0.0012, 0.0052] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | -0.0018 | -0.0009 | 34 | 0 | [-0.0068, 0.0032] |

### mean_hd95_mm

Paired clinical mean_hd95_mm comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 79 | 1 | -0.9615 | -0.2903 | 49 | 0 | [-2.2422, -0.0690] |
| gauge_svf_4d - linear_z_mag | 80 | 79 | 1 | -0.9161 | -0.2838 | 48 | 1 | [-2.2209, 0.0013] |
| metamorphosis_magnitude - linear_z_mag | 80 | 79 | 1 | -0.9911 | -0.4062 | 50 | 0 | [-2.3024, -0.1064] |
| svf_magnitude - linear_z_mag | 80 | 79 | 1 | -0.9511 | -0.3344 | 50 | 0 | [-2.2535, -0.0371] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 79 | 1 | -0.0454 | 0.0000 | 38 | 5 | [-0.1480, 0.0581] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 79 | 1 | -0.0103 | 0.0000 | 35 | 7 | [-0.3569, 0.2649] |
| metamorphosis_magnitude - svf_magnitude | 80 | 79 | 1 | -0.0400 | -0.0215 | 46 | 5 | [-0.1694, 0.1028] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 79 | 1 | 0.0297 | 0.0370 | 25 | 3 | [-0.2871, 0.2819] |

### hidden_mean_hd95_mm

Paired clinical hidden_mean_hd95_mm comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 77 | 3 | -1.0970 | -0.8181 | 49 | 0 | [-2.7528, 0.1794] |
| gauge_svf_4d - linear_z_mag | 80 | 77 | 3 | -1.0100 | -0.8424 | 47 | 0 | [-2.6697, 0.3268] |
| metamorphosis_magnitude - linear_z_mag | 80 | 77 | 3 | -1.6923 | -1.5902 | 51 | 0 | [-3.2904, -0.4588] |
| svf_magnitude - linear_z_mag | 80 | 77 | 3 | -1.6565 | -1.1218 | 53 | 0 | [-3.3694, -0.3529] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 79 | 1 | -0.1151 | -0.0257 | 46 | 0 | [-0.4730, 0.2176] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 78 | 2 | 0.5450 | 0.0523 | 33 | 0 | [-0.0381, 1.1440] |
| metamorphosis_magnitude - svf_magnitude | 80 | 78 | 2 | -0.0328 | -0.0428 | 42 | 1 | [-0.3434, 0.2707] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 79 | 1 | 0.4754 | 0.1847 | 31 | 2 | [-0.0455, 1.0412] |

### abs_lv_ef_err_auto_pp

Paired clinical abs_lv_ef_err_auto_pp comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.2668 | 0.3575 | 35 | 0 | [-0.5636, 1.0751] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.5548 | 0.4585 | 32 | 0 | [-0.2893, 1.3739] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | -0.1351 | -0.1122 | 42 | 0 | [-1.0040, 0.6492] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | -0.0287 | -0.0332 | 40 | 0 | [-0.8818, 0.7146] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | -0.2880 | -0.1821 | 50 | 0 | [-0.6535, 0.0750] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | 0.2955 | -0.1412 | 45 | 0 | [-0.1668, 0.8515] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | -0.1063 | -0.1502 | 46 | 0 | [-0.4353, 0.2261] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | 0.4019 | -0.0307 | 44 | 0 | [-0.0426, 0.9263] |

### abs_lv_ef_err_oracle_pp

Paired clinical abs_lv_ef_err_oracle_pp comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.3160 | 0.3175 | 36 | 0 | [-0.5393, 1.1825] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.7485 | 0.5807 | 31 | 0 | [-0.1448, 1.6212] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | 0.1811 | 0.3467 | 38 | 0 | [-0.7162, 1.0416] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | 0.5172 | 0.2726 | 37 | 0 | [-0.3958, 1.4152] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | -0.4325 | -0.1413 | 45 | 0 | [-0.8513, -0.0113] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | -0.2012 | -0.1962 | 47 | 0 | [-0.6887, 0.3115] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | -0.3361 | -0.1737 | 49 | 0 | [-0.6122, -0.0179] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | 0.1348 | -0.0076 | 40 | 0 | [-0.3533, 0.6111] |

### abs_rv_ef_err_oracle_pp

Paired clinical abs_rv_ef_err_oracle_pp comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | -0.9599 | -0.9724 | 45 | 0 | [-2.5151, 0.5922] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | -0.5172 | -0.4321 | 42 | 0 | [-2.0385, 1.0783] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | -0.9617 | -1.1633 | 46 | 0 | [-2.4284, 0.5102] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | -0.6313 | -0.6779 | 46 | 0 | [-2.0468, 0.8322] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | -0.4427 | -0.2534 | 48 | 1 | [-0.8838, 0.0227] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | -0.3286 | -0.0383 | 40 | 1 | [-1.2611, 0.4683] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | -0.3304 | 0.0146 | 38 | 1 | [-0.9218, 0.2161] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | 0.0018 | 0.0651 | 38 | 1 | [-0.7022, 0.7280] |

### abs_lv_edv_err_ml

Paired clinical abs_lv_edv_err_ml comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | -1.1218 | -1.1518 | 49 | 0 | [-2.4547, 0.3374] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | -0.8029 | -0.5778 | 44 | 0 | [-2.2848, 0.7223] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | -0.9241 | -1.5650 | 54 | 0 | [-2.3209, 0.6066] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | -0.6991 | -1.2070 | 50 | 0 | [-2.1904, 0.9505] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | -0.3189 | -0.2817 | 52 | 0 | [-0.6935, 0.0512] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | -0.4227 | -0.2093 | 44 | 1 | [-1.0800, 0.2511] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | -0.2250 | -0.1970 | 50 | 0 | [-0.7087, 0.2852] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | -0.1977 | -0.0110 | 40 | 2 | [-0.7347, 0.3178] |

### abs_lv_esv_err_ml

Paired clinical abs_lv_esv_err_ml comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | -1.0476 | -0.9385 | 45 | 0 | [-2.6603, 0.4167] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | -0.8852 | -0.5526 | 44 | 0 | [-2.4617, 0.5676] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | -1.3775 | -1.0412 | 49 | 0 | [-2.7284, -0.0071] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | -1.3069 | -0.7703 | 50 | 0 | [-2.6117, 0.0031] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | -0.1623 | -0.1653 | 49 | 3 | [-0.6388, 0.2966] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | 0.2594 | 0.0846 | 38 | 1 | [-0.4536, 0.9757] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | -0.0706 | -0.1008 | 43 | 0 | [-0.4180, 0.3134] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | 0.3300 | 0.0253 | 40 | 0 | [-0.3797, 1.0032] |

### abs_myo_mass_ed_err_g

Paired clinical abs_myo_mass_ed_err_g comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.2494 | 0.2482 | 35 | 0 | [-0.8600, 1.3113] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | -0.2698 | -0.1474 | 43 | 0 | [-1.4250, 0.8585] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | -0.3157 | -0.3811 | 46 | 0 | [-1.4135, 0.7972] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | -0.4079 | -0.3162 | 44 | 0 | [-1.4918, 0.7754] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.5192 | 0.2740 | 27 | 2 | [0.2027, 0.8940] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | 0.6573 | 0.6762 | 30 | 0 | [0.0297, 1.3629] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0922 | 0.0548 | 38 | 0 | [-0.2752, 0.4627] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | 0.5651 | 0.3697 | 27 | 2 | [0.0449, 1.0760] |

### missing_seg_frac

Paired clinical missing_seg_frac comparisons:

| Comparison | n | n_valid | n_missing | mean_delta | median_delta | wins | ties | ci95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z_mag | 80 | 80 | 0 | 0.0021 | 0.0000 | 0 | 79 | [0.0000, 0.0063] |
| gauge_svf_4d - linear_z_mag | 80 | 80 | 0 | 0.0021 | 0.0000 | 0 | 79 | [0.0000, 0.0063] |
| metamorphosis_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0021 | 0.0000 | 0 | 79 | [0.0000, 0.0063] |
| svf_magnitude - linear_z_mag | 80 | 80 | 0 | 0.0021 | 0.0000 | 0 | 79 | [0.0000, 0.0063] |
| gauge_metamorphosis_4d - gauge_svf_4d | 80 | 80 | 0 | 0.0000 | 0.0000 | 0 | 80 | [0.0000, 0.0000] |
| gauge_metamorphosis_4d - svf_magnitude | 80 | 80 | 0 | 0.0000 | 0.0000 | 0 | 80 | [0.0000, 0.0000] |
| metamorphosis_magnitude - svf_magnitude | 80 | 80 | 0 | 0.0000 | 0.0000 | 0 | 80 | [0.0000, 0.0000] |
| gauge_metamorphosis_4d - metamorphosis_magnitude | 80 | 80 | 0 | 0.0000 | 0.0000 | 0 | 80 | [0.0000, 0.0000] |

