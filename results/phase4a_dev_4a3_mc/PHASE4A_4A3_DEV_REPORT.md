# Phase 4A.3 Development Report — Physical 4D Volume Synthesis

## Mode: multicoil_R8x

### spatial_only (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 15.2516 | 16.3627 | 0.3881 | 1.0449 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 15.6497 | 16.3751 | 0.3941 | 1.0967 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 19.2824 | 18.6724 | 0.4932 | 0.9693 | 0.323798 | 0.000000 | 0.7519 | 0.0000 | 0.0687 | 0.3806 | 0.0000 |
| gauge_metamorphosis_4d | 19.2811 | 18.7178 | 0.4965 | 0.9719 | 0.222507 | 0.008468 | 0.7196 | 0.0551 | 0.0882 | 0.2994 | 0.0000 |
| gauge_svf_4d_aligned | 19.1637 | 18.1654 | 0.4781 | 0.9816 | 0.330887 | 0.000000 | 0.7536 | 0.0000 | 0.0657 | 0.3846 | 0.0000 |
| gauge_metamorphosis_4d_aligned | 19.1859 | 18.2530 | 0.4811 | 0.9825 | 0.227444 | 0.008591 | 0.7197 | 0.0567 | 0.0756 | 0.3023 | 0.0000 |

### joint_spatiotemporal (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 15.2646 | 16.3240 | 0.3775 | 1.0416 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 15.6566 | 16.3423 | 0.3756 | 1.0912 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 19.2857 | 18.6538 | 0.4801 | 0.9688 | 0.318975 | 0.000000 | 0.7464 | 0.0000 | 0.0687 | 0.3782 | 0.0000 |
| gauge_metamorphosis_4d | 19.2678 | 18.7028 | 0.4803 | 0.9735 | 0.218612 | 0.008469 | 0.7144 | 0.0552 | 0.0885 | 0.2966 | 0.0000 |

