# Phase 4A.3 Development Report — Physical 4D Volume Synthesis

## Mode: magnitude

### temporal_only (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_periodic | 35.5150 | 30.1377 | 0.9311 | 0.1865 | nan | nan | nan | nan | nan | nan | nan |
| cubic_periodic | 35.1358 | 29.9823 | 0.9305 | 0.1934 | nan | nan | nan | nan | nan | nan | nan |
| fourier_ls | 33.5978 | 28.2237 | 0.9060 | 0.2486 | nan | nan | nan | nan | nan | nan | nan |

### spatial_only (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 15.0144 | 14.5714 | 0.2897 | 1.1078 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 14.4991 | 14.2107 | 0.2962 | 1.1821 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 16.0008 | 15.3567 | 0.3899 | 1.0145 | 0.220007 | 0.000000 | 0.7553 | 0.0000 | 0.0895 | 0.2997 | 0.0000 |
| gauge_metamorphosis_4d | 15.9824 | 15.3620 | 0.3825 | 1.0198 | 0.141836 | 0.004446 | 0.7016 | 0.0592 | 0.1392 | 0.2259 | 0.0000 |
| gauge_svf_4d_aligned | 15.7779 | 15.2221 | 0.3619 | 1.0186 | 0.227963 | 0.000000 | 0.7483 | 0.0000 | 0.0853 | 0.3051 | 0.0000 |
| gauge_metamorphosis_4d_aligned | 15.7692 | 15.1729 | 0.3509 | 1.0306 | 0.147080 | 0.004642 | 0.6920 | 0.0628 | 0.1295 | 0.2298 | 0.0000 |

### joint_spatiotemporal (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 15.0255 | 14.5869 | 0.2972 | 1.1074 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 14.5112 | 14.2250 | 0.3035 | 1.1818 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 16.0073 | 15.3640 | 0.3944 | 1.0150 | 0.219505 | 0.000000 | 0.7553 | 0.0000 | 0.0899 | 0.2991 | 0.0000 |
| gauge_metamorphosis_4d | 15.9892 | 15.3726 | 0.3883 | 1.0204 | 0.141549 | 0.004431 | 0.7016 | 0.0592 | 0.1400 | 0.2256 | 0.0000 |

## Mode: multicoil_R8x

### spatial_only (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 9.0659 | 6.9556 | 0.0497 | 0.9901 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 9.1416 | 6.9837 | 0.0519 | 0.9889 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 9.2608 | 7.0224 | 0.0564 | 0.9774 | 0.324818 | 0.000000 | 0.7563 | 0.0000 | 0.0700 | 0.3825 | 0.0000 |
| gauge_metamorphosis_4d | 9.2636 | 7.0262 | 0.0567 | 0.9769 | 0.223394 | 0.008314 | 0.7239 | 0.0539 | 0.0848 | 0.3011 | 0.0000 |
| gauge_svf_4d_aligned | 9.2557 | 7.0149 | 0.0559 | 0.9815 | 0.332276 | 0.000000 | 0.7593 | 0.0000 | 0.0632 | 0.3852 | 0.0000 |
| gauge_metamorphosis_4d_aligned | 9.2582 | 7.0186 | 0.0562 | 0.9812 | 0.228912 | 0.008427 | 0.7256 | 0.0553 | 0.0708 | 0.3037 | 0.0000 |

### joint_spatiotemporal (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 9.0676 | 6.9651 | 0.0498 | 0.9906 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 9.1421 | 6.9942 | 0.0520 | 0.9895 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 9.2623 | 7.0336 | 0.0563 | 0.9789 | 0.321913 | 0.000000 | 0.7493 | 0.0000 | 0.0676 | 0.3817 | 0.0000 |
| gauge_metamorphosis_4d | 9.2647 | 7.0377 | 0.0567 | 0.9782 | 0.220265 | 0.008412 | 0.7169 | 0.0544 | 0.0888 | 0.2988 | 0.0000 |

