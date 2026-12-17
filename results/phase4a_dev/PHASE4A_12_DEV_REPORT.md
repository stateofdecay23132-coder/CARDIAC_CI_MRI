# Phase 4A.1 & 4A.2 Development Report

## Stage 4A.1 — 2D+t physics ceiling ablations (mean over scans)

| Regime | Method | sense_psnr_roi | complex_psnr_roi | rss_psnr_roi | ssim_roi | hfen_roi | val_k | runtime_s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| R8x_vista | baseline_3h | 34.0143 | 31.6939 | 31.5861 | 0.8880 | 0.2062 | 0.448689 | 0.758 |
| R8x_vista | ab1_static_phase | 34.0152 | 31.6939 | 31.5907 | 0.8883 | 0.2063 | 0.450548 | 0.717 |
| R8x_vista | ab2_per_harmonic | 33.9437 | 31.6619 | 31.5800 | 0.8881 | 0.2090 | 0.451089 | 0.706 |
| R8x_vista | ab3_8nbr_per_k | 33.9960 | 31.6829 | 31.5784 | 0.8880 | 0.2060 | 0.447460 | 0.731 |
| R8x_vista | ab4_8nbr_vec | 32.7110 | 30.8302 | 30.9082 | 0.8709 | 0.2340 | 0.437522 | 0.780 |
| R8x_vista | ab5_irls_2pass | 33.9683 | 31.7414 | 31.5634 | 0.8869 | 0.2067 | 0.442509 | 1.305 |
| R8x_vista | ab6_pnp_hqs | 33.9551 | 31.7245 | 31.5526 | 0.8867 | 0.2074 | 0.444096 | 1.454 |
| R12x_vista | baseline_3h | 31.4328 | 29.1788 | 30.2383 | 0.8606 | 0.2957 | 0.483146 | 0.703 |
| R12x_vista | ab1_static_phase | 31.4286 | 29.1691 | 30.2467 | 0.8609 | 0.2958 | 0.486453 | 0.682 |
| R12x_vista | ab2_per_harmonic | 31.3600 | 29.1441 | 30.2268 | 0.8609 | 0.2973 | 0.484043 | 0.654 |
| R12x_vista | ab3_8nbr_per_k | 31.4245 | 29.1727 | 30.2344 | 0.8606 | 0.2948 | 0.481240 | 0.772 |
| R12x_vista | ab4_8nbr_vec | 30.3216 | 28.5406 | 29.4679 | 0.8366 | 0.3334 | 0.473513 | 0.740 |
| R12x_vista | ab5_irls_2pass | 31.4314 | 29.2438 | 30.2248 | 0.8606 | 0.2970 | 0.471045 | 1.237 |
| R12x_vista | ab6_pnp_hqs | 31.4243 | 29.2369 | 30.2211 | 0.8603 | 0.2972 | 0.474390 | 1.453 |

## Stage 4A.2 — Leave-50%-Phases-Out continuous synthesis (mean over scans)

| Regime | Method | sense_psnr_roi | complex_psnr_roi | rss_psnr_roi | hfen_roi |
|---|---|---:|---:|---:|---:|
| R1x | linear_periodic | 34.8812 | 32.6999 | 32.0230 | 0.2099 |
| R1x | cubic_periodic | 34.7909 | 32.4563 | 32.0702 | 0.2091 |
| R1x | fourier_sym_nyquist | 34.2077 | 31.8746 | 31.8297 | 0.2255 |
| R1x | fourier_ls | 33.9222 | 31.5559 | 31.6863 | 0.2315 |
| R4x_vista | linear_periodic | 33.0092 | 31.0071 | 30.7540 | 0.2366 |
| R4x_vista | cubic_periodic | 33.2760 | 31.1295 | 30.9061 | 0.2279 |
| R4x_vista | fourier_sym_nyquist | 33.1444 | 30.9485 | 30.8255 | 0.2376 |
| R4x_vista | fourier_ls | 33.1504 | 30.9243 | 30.8167 | 0.2370 |
| R8x_vista | linear_periodic | 30.7611 | 28.6237 | 29.6193 | 0.3238 |
| R8x_vista | cubic_periodic | 30.8585 | 28.6211 | 29.6928 | 0.3189 |
| R8x_vista | fourier_sym_nyquist | 30.8095 | 28.5383 | 29.6660 | 0.3228 |
| R8x_vista | fourier_ls | 30.8121 | 28.5410 | 29.6570 | 0.3215 |

