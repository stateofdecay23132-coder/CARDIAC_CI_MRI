# Phase 4A.3 Development Report — Physical 4D Volume Synthesis

## Mode: magnitude

### spatial_only (mean over patients)

| Method | psnr_full | psnr_roi | ssim_roi | hfen_roi | transport_energy | source_energy | transport_explained_frac | source_ratio | min_det_j | std_det_j | folding_frac | log_det_j_mean_abs | log_det_j_p99_abs | extreme_deform_frac | inv_cons_mean_mm | inv_cons_max_mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_z | 11.2143 | 14.2479 | 0.3676 | 0.9830 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cubic_bspline_z | 10.7448 | 14.2864 | 0.3863 | 1.0280 | 0.000000 | 0.000000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gauge_svf_4d | 11.4064 | 15.4465 | 0.4666 | 0.8553 | 0.301903 | 0.000000 | 0.6706 | 0.0000 | 0.2131 | 0.3458 | 0.0000 | 0.2542 | 1.0877 | 0.0004 | 0.0358 | 0.6868 |
| gauge_metamorphosis_4d | 11.3317 | 14.8163 | 0.4401 | 0.9337 | 0.214298 | 0.012187 | 0.6419 | 0.0698 | 0.2436 | 0.2912 | 0.0000 | 0.2110 | 0.9540 | 0.0000 | 0.0280 | 0.6606 |

Paired PSNR comparisons:

| Comparison | n | mean_delta | median_delta | wins | ci95 |
|---|---:|---:|---:|---:|---|
| gauge_metamorphosis_4d - linear_z | 1 | 0.1174 | 0.1174 | 1 | None |
| gauge_svf_4d - linear_z | 1 | 0.1921 | 0.1921 | 1 | None |
| gauge_metamorphosis_4d - gauge_svf_4d | 1 | -0.0747 | -0.0747 | 0 | None |

