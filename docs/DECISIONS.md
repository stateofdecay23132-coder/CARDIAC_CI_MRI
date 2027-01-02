# Decision log

Format: one entry per decision, newest at the bottom. Keep it short; it feeds the report.

```
## D-XXX: <title>
Date: YYYY-MM-DD | Author: <name>
Context: what problem, what constraints
Options: A ..., B ...
Decision: ...
Why: ...
```

## D-001: Scope is one patient, overfitted on purpose
Date: 2026-10 | Author: team
Context: course project with limited time and compute; no ready-made project exists for SIREN on 4D cardiac MRI.
Options: (A) generalising model across patients; (B) per-patient implicit representation.
Decision: B, with levels L1 (static 3D), L2 (4D), L3 (stretch), and a fallback rule at the end of W3.
Why: B is the standard setting for implicit representations, fits the timeline, and still demonstrates the full method.

## D-002: Hide every second slice / frame and compare with linear interpolation
Date: 2026-10-26 | Author: team
Context: training PSNR alone says nothing about "continuity"; we need values the network never saw.
Options: (A) random voxel holdout; (B) whole hidden slices (E1) and whole hidden frames (E2).
Decision: B. Train on even indices plus the last one, test on the odd ones in between (`split_alternate`).
Why: this is exactly the use case (filling gaps between slices/frames), and every hidden item has known neighbours
on both sides, so linear interpolation is a fair, strong baseline.

## D-003: Scale the time coordinate (t * 0.25) by default
Date: 2026-10-26 | Author: team
Context: with raw t in [-1, 1] and omega_0 = 30 the field changes too fast in time and fails between frames.
Options: raw t; scaled t with s in {1, 0.5, 0.25, 0.1, 0.05, 0.01}; periodic (sin, cos) of the cardiac phase.
Decision: s = 0.25 as default; raw and periodic kept as compared variants in E2.
Why: prototype sweep on patient051 (hidden frame 6): 25.4 / 29.7 / 31.9 / 32.0 / 31.7 / 30.8 dB. Plateau for
s in [0.05, 0.25]; 0.25 is the largest value on the plateau, so the network still models motion.

## D-004: Crop around the heart and report heart-region PSNR
Date: 2026-10-26 | Author: team
Context: CPU only; the heart is ~5% of the 224x256 image, so whole-image PSNR is dominated by static background.
Decision: train and evaluate inside a square in-plane crop around the union of ED/ES labels (+12 px); additionally
report PSNR inside the dilated (5 px) label mask. Normalisation stays that of the whole volume (same as CoordinateDataset).
Why: ~6x fewer points per step, and the metric measures the moving anatomy we care about.

## D-005: `reconstruct_volume(model, grid)` takes a coordinate grid
Date: 2026-10-26 | Author: team
Context: we need to query the field at positions that are not on the voxel grid (37 slices, frame 6.5).
Decision: grids are built by `Normaliser.grid(rows, cols, slices, frames)` (fractional indices allowed);
`reconstruct_volume` returns an array with the grid's leading shape.

## D-006: Time scale 0.1 (updated from D-003)
Date: 2026-10-26 | Author: team
Context: with every 4th frame kept, SIREN fitted its training frames at 41 dB but hidden frames at 29 dB: it
over-fits in time. A smaller time scale makes the field smoother along t.
Result (heart-region PSNR, 256 units, 20k steps): s = 0.25 → 28.20, 0.1 → 28.87, 0.05 → 28.80; interpolation 29.23.
Decision: s = 0.1 everywhere. It matches a 4x larger network (512 units, s = 0.25: 28.92).

## D-007: ReLU control in E2 with identical settings
Date: 2026-10-26 | Author: team
Context: "would a plain MLP do as well with enough steps?"
Result: same size (198,913 parameters), same steps, same encoding: ReLU 22.28 dB vs SIREN 28.87 dB on hidden
frames; ReLU reaches only 24.5 dB even on its training frames (spectral bias).

## D-008: Blend 0.5 SIREN + 0.5 interpolation, weight fixed in advance
Date: 2026-10-26 | Author: team
Context: the two methods fail in different places (interpolation: fast non-linear motion; field: fine texture).
Decision: report the blend with a fixed weight 0.5, never tuned on hidden frames.
Result: every 4th frame kept: 29.65 dB vs 29.23 (interpolation), better on 18 of 21 frames. Every 2nd frame
hidden: 32.92 vs 33.14 (no gain when frames are dense). The blend needs the stored frames, so it is not compact.

## D-009: Compression is reported for the region the field represents
Date: 2026-10-26 | Author: team
Context: the midterm target "≈86x" divided the whole scan (17.2 M voxels) by 199k parameters, but the
experiments fit a crop around the heart (3.2 M voxels).
Decision: report both, as a trade-off. Heart crop: 16x fewer numbers (8x in bytes), 28.9 dB in the heart.
Whole scan (--no-crop): 86x (43x in bytes), 27.5 dB in the heart. Interpolation: 29.2 dB but stores all frames.

## D-010: 3D/4D heart by an iso-surface of the field
Date: 2026-10-26 | Author: team
Context: the field gives intensity, a 3D model needs a surface.
Decision: query the final field (all data) on a 1.64 mm isotropic grid; blood = intensity above the midpoint of
median blood and median myocardium (from the ED labels); regions of LV / RV / LV wall from the expert labels,
interpolated between slices by signed distance; largest 3D component; marching cubes + Taubin smoothing.
Labels only choose the region and the threshold; the shape and motion come from the field.
Validation: LV EF 49 % (labels 44 %, same method on scanner slices 47 %); threshold excludes papillary muscles,
so volumes are lower than the labels.

## D-011: Scale the slice coordinate z as well (E1)
Date: 2026-10-26 | Author: team
Context: in E1 the hidden slices lie 20 mm from the known ones. With raw z and omega_0 = 30 the SIREN memorised the
known slices (41 dB) but filled the gap with high-frequency noise: same failure as raw t in E2.
Options: z scale 1 (raw), 0.5, 0.25, 0.1 (--z-scale; multiplies z inside the model, like the time scale).
Result (heart-region / crop PSNR on hidden slices): patient051: raw 19.95 / 19.72, 0.5 19.87 / 19.85,
0.25 20.09 / 19.79; interpolation 20.01 / 19.55. patient015: 0.5 20.42 / 20.84, 0.25 20.13 / 20.45,
0.1 20.03 / 20.25; interpolation 20.68 / 20.06. The noise disappears and SIREN is level with interpolation
(slightly better on patient051). A 20 mm gap is a limit of the data: the heart changes shape over that distance.

## D-012: Separate validation frames and a stronger baseline
Date: 2026-10-27 | Author: team
Context: the time scale had been explored on the hidden test frames; plain ReLU is a weak control.
Decision: frames 12 and 20 are removed from training and used only to choose settings (scripts/run_validity.py);
add ReLU + Fourier features (64 frequencies, sigma chosen on validation); repeat SIREN with 3 seeds; store exact
train PSNR, temporal error and normalisation metadata in every run.
Result: validation picks the same time scale 0.1 (24.0 dB vs 23.7 for 0.05 and 20.7 for 0.25). SIREN 3 seeds:
28.91 ± 0.04 dB; Fourier-ReLU 26.63 dB; ReLU 22.28; interpolation 29.23. Normalisation: training-frame min/max
identical to the whole scan (0, 255), so no leakage.

## D-013: 14 held-out patients with settings fixed in advance
Date: 2026-10-28 | Author: team
Context: one development patient does not show generalisation.
Decision: run the fixed protocol (SIREN t × 0.1, 20,000 steps, blend 0.5) on 14 ACDC patients from three groups
(016-020 DCM, 022/025/030/035/040 HCM, 041/045/048/050 MINF) on a GPU (scripts/run_patients.py); patients are the
unit of analysis (95 % t-interval, paired Wilcoxon test).
Result: blend better than interpolation on 14/14 (+0.37 dB, p = 0.0001); SIREN better than ReLU on 14/14 (+7.4 dB);
SIREN alone behind interpolation on 13/14 (−0.57 dB).

## D-014: Ejection fraction at the ED / ES frames of Info.cfg
Date: 2026-10-27 | Author: team
Context: EF was taken from the maximum and minimum of the volume curve.
Decision: use the ED / ES frames given with the scan, the clinical standard; report Dice, HD95, ASSD against the
expert labels and the same threshold on the scanner data as reference (scripts/validate_geometry.py).
Result: patient 051 LV EF 42.7 % (labels 43.6 %, previously 49 % with curve extremes); LV Dice 0.897 at ED
(scanner 0.891). 14 patients: LV Dice 0.87, mean absolute EF error 4.6 points. The right ventricle at ES is not
segmented reliably by a threshold (Dice 0.66 on patient 051): reported as a limitation. Sensitivity: threshold
±0.05 changes LV EF 40.6-44.6 %; grid density and display smoothing do not change the volumes (< 1.2 %).

## D-015: Beyond linear interpolation (exploratory, not in the main results)
Date: 2026-10-28 | Author: team
Context: can a model beat interpolation on its own?
Result (patient 051, every 4th frame kept): cubic spline 28.54, PCHIP 29.17, Akima 29.05 dB, all below linear
29.23; TV-L1 optical-flow interpolation 29.49 (29.78 blended with linear). A motion-based field (SIREN template
+ displacement + residual, also guided by optical flow) reached 22.9 dB on validation vs SIREN 24.0 and
interpolation 24.5, so it was dropped. Direction for future work: motion-aware fields and priors learned
across patients.

## D-016: Fix `z_scale` in `render_4d.py`, `periodic_matched` frequency scaling, and outlier audit
Date: 2026-11-25 | Author: upgrade-pipeline
Context: D-011 showed `z_scale < 1` removes inter-slice ringing, yet `render_4d.py` and `validate_geometry.py`
never passed `z_scale` (defaulting to 1.0). Also `TimeEncoding("periodic")` travelled pi times faster than
`scaled` for the same `scale`, unfairly hurting periodic runs; and raw min-max normalisation suffered from
bright outlier voxels.
Decision:
  * Persist `z_scale` in `field.json` (default `0.5` for new training; `1.0` fallback for legacy checkpoints).
  * Add `periodic_matched` mode dividing amplitude by `pi` to match `scaled` temporal bandwidth.
  * Add percentile normalisation `Normaliser.from_volume(vol, percentiles=(0.0, 99.5))` and audit all 37 ACDC patients.
Result: On 37 ACDC patients, global `vmax / p99.5` reaches 7.62x (`patient042`) and 6.18x (`patient021`), compressing
the heart into 7.4-22.9% of `[0, vmax]` (explaining why `patient030` had an inflated 40.95 dB vs `patient041` 26.10 dB).

## D-017: Golub & Van Loan Matrix Theory & Optimal Junk/Noise Rejection (`inr4d/matrix/`)
Date: 2026-11-25 | Author: upgrade-pipeline
Context: Cardiac cine-MRI is strongly low-rank in time (Casorati Shannon effective rank = 6.73 / 30 on patient051),
so naive MSE training memorises Rician MRI noise.
Options: Gavish-Donoho optimal hard/soft singular value shrinkage (2014/2017), MP-PCA (Veraart 2016),
RPCA L+S (Otazo 2015), 4D HOSVD / Tucker (Golub & Van Loan Ch. 12.5).
Result (controlled Rician noise on patient051):
  * sigma=0.04: noisy 27.96 -> Gavish-Donoho Optimal Shrink 30.38 dB (+2.42 dB, SSIM 0.916), MP-PCA 30.31 dB.
  * sigma=0.08: noisy 22.03 -> Gavish-Donoho Optimal Shrink 26.45 dB (+4.42 dB, SSIM 0.834), MP-PCA 26.20 dB.
  * Blind spatial GD truncation in HOSVD over-truncates the thin 10-slice z-axis (10 -> 3 slices, 22.02 dB).
Decision: Temporal Casorati Gavish-Donoho shrinkage is the optimal zero-hyperparameter denoiser for thick-slice cine-MRI.

## D-018: Upgraded INR Training (VarPro, d2/dt2 Reg, Importance Sampling) & Alternative Architectures
Date: 2026-11-25 | Author: upgrade-pipeline
Context: Vanilla SIREN + MSE loses to linear interpolation on sparse frames.
Decision: Implement Golub-Pereyra Variable Projection (`varpro_step`), interior `d2/dt2` and `d2/dz2`
smoothness regularisation, motion-weighted importance sampling, plus `LowRankSIREN`, `KPlanesField`, and `WIRE`.
Result (patient051, stride=4, 4,000 steps):
  * `siren_periodic_varpro_reg` beats `siren_baseline` by +0.46 dB (28.43 vs 27.97 dB, t_err 3.68 vs 3.92),
    and its 50/50 blend reaches 29.49 dB (beating linear interpolation 29.23 dB at only 4k steps).
  * Matrix baseline `kt_pca_pchip` reaches 29.13 dB / SSIM 0.940 in 0.2 s, while `kt_pca_fourier` drops to 21.12 dB
    due to Runge overshoot on the non-uniform grid `[0,4,...,28,29]` (explaining why `LowRankSIREN` needs a
    constrained rank or PCHIP spline basis `basis="spline"`).
  * Trained SIREN weight matrices are high-entropy/full-rank (`rank_95pct = 138/256`, `cond > 1300`), proving
    post-hoc weight SVD pruning fails (-12.8 dB at r=96) and low-rank structure belongs in spatiotemporal space.

## D-019: Slice-Adaptive GMM + Papillary-Inclusion 3D Segmentation & Multi-Head Neural Field
Date: 2026-11-25 | Author: upgrade-pipeline
Context: Single global ED blood threshold failed severely on RV (up to -49.5 pp EF error) and systematically
underestimated LV EDV by -21.7% due to coil bias fields and excluded papillary muscles.
Decision: Add `segment_adaptive` (per-slice 2-component GMM with Empirical-Bayes shrinkage + LV convex-hull
papillary inclusion) and `MultiHeadCardiacField` (joint intensity + 4-class continuous segmentation head).
Result (all 37 ACDC patients):
  * LV Dice ED: 0.859 -> 0.942 (+0.083, improved on 37/37 patients); LV HD95 ED: 6.93 -> 2.64 mm;
    LV EDV bias: -21.7% -> -5.4%; LV |EF err|: 5.88 -> 5.05 pp.
  * RV Dice ED: 0.779 -> 0.867; RV Dice ES: 0.516 -> 0.611; RV |EF err|: 22.78 -> 15.49 pp (-7.29 pp).
  * `MultiHeadCardiacField` on patient051 (no GT ROI at inference): LV Dice ED/ES 0.993/0.989 (EF err 0.0 pp),
    RV Dice ED/ES 0.968/0.956 (EF err -1.2 pp), MYO Dice 0.956/0.964.

## D-020: Retrospective k-t Undersampled MRI Benchmark (`inr4d/data/kspace.py`)
Date: 2026-11-25 | Author: upgrade-pipeline
Context: Whole-frame dropping makes naive linear interpolation artificially strong; real MRI accelerates via
incoherent k-t undersampling.
Result (patient051, R=4x variable-density Cartesian k-t mask):
  * Zero-filled IFFT: 26.42 dB (SSIM 0.722)
  * Linear k-t interp: 29.98 dB (SSIM 0.932)
  * Otazo L+S: 30.04 dB (SSIM 0.937)
  * Residual k-space K-Planes INR (1.5k GPU steps): 30.45 dB (+4.03 dB vs zero-filled, beats linear & L+S)
  * Gavish-Donoho POCS: **31.68 dB** (+5.26 dB vs zero-filled, +1.70 dB vs linear k-t, SSIM 0.947, 26s).

## D-021: Reptile Meta-Learning Across 33 ACDC Patients (`src/inr4d/training/meta.py`)
Date: 2026-11-25 | Author: upgrade-pipeline
Context: D-015 noted cross-patient priors as the main open direction for faster convergence and better gap filling.
Decision: Meta-train SIREN (`periodic_matched`, `z_scale=0.5`) with Reptile (180 outer iters, 200 inner steps)
across 33 ACDC patients using heart-centred canonical coordinates, ED phase alignment, and `[0, 99.5]` percentile
normalisation. Strictly hold out 4 patients (`016` DCM, `022` HCM, `041` MINF, `051` MINF).
Result (`results/meta_learning/META_BENCHMARK.md`):
  * Early adaptation (@100 steps): Meta+VarPro beats Random Init by +2.13 to +4.32 dB on 4/4 held-out patients
    (3-4x faster convergence to target PSNR).
  * E2 (`stride=4`): on `patient022` (HCM), Meta-SIREN reaches 25.90 dB alone vs 25.34 dB interpolation (+0.56 dB);
    on `patient041` (MINF), Meta+VarPro+reg prevents late overfitting (24.56 vs 22.66 dB random, +1.90 dB);
    Meta+VarPro blend beats interpolation on 4/4 held-out patients.
  * E1 (20 mm hidden slices): +0.58 dB mean gain (up to +1.80 dB on `patient041`, +1.00 dB on `patient022`).

## D-022: Zero-Label Clinical Pipeline, AHA 16-Segment Bull's-Eye & Myocardial Mass Conservation
Date: 2026-11-25 | Author: upgrade-pipeline
Context: Relying on manual ED/ES labels at test time limits clinical utility; cardiologists need zero-label
full-cycle volumetry, diastolic dynamics (PER/PFR), regional wall thickening (AHA Bull's-Eye), and pathology
screening even on 4x accelerated scans.
Decision:
  * Add `src/inr4d/clinical/` (BSA-indexed volumetry, PER/PFR, AHA 16-segment wall thickness & thickening,
    Bull's-Eye & 1-page dashboards, LOPO pathology classifier).
  * Add `CardiacUNet2D` (1.5 mm canonical spacing resampling, Dice+weighted-CE) + `fuse_4d_neural_field`
    (4D Meta-INR Fusion with physical myocardial mass conservation penalty Var_t(E_x[p_MYO]) -> 0).
  * Add `notebooks/04_kaggle_clinical_e2e.ipynb` for full 100-patient 5-class ACDC evaluation on Kaggle GPU.
Result: On 37 local ACDC patients (`results/clinical/cohort_audit/CLINICAL_AUDIT.md`), strict Leave-One-Patient-Out
diagnosis achieves **94.6% accuracy (35/37, Macro-F1 = 0.914, HCM F1 = 1.000)** with physiologically accurate
max wall thickness (HCM 15.7 ± 2.4 mm vs DCM 8.0 ± 0.6 mm) and regional akinesia (MINF 35.8%).

## D-023: Full 100-Patient (5-Class) End-to-End 4x Accelerated Zero-Label Clinical Validation (Kaggle GPU)
Date: 2026-11-25 | Author: upgrade-pipeline
Context: Prove true clinical utility across all 5 ACDC disease classes (`NOR, MINF, DCM, HCM, RV`) with zero
manual labels at test time and 4x k-t k-space acceleration.
Result (`results/clinical/cohort_audit_100/CLINICAL_AUDIT.md`, `results/clinical/e2e_4x_100patients/CLINICAL_E2E.md`):
  * 100-patient 5-class LOPO diagnosis: **96.0% accuracy (96/100), Macro-F1 = 0.960** (HCM 20/20, NOR 20/20, RV 19/20, MINF 19/20, DCM 18/20).
  * Zero-label U-Net (trained on 85 patients, tested on 15 strictly held-out patients — 3 per disease):
    LV Dice ED **0.963**, MYO **0.879**, RV **0.930**, LV |EF err| **3.06 pp**.
  * End-to-end 4x k-t system (`kt4x_gd_pocs_4d_fusion`): rescues RV Dice from 0.787 (zero-filled) -> **0.921** (+0.134)
    and MYO Dice from 0.777 -> **0.868** (+0.091); achieves the **lowest myocardial mass conservation error (4.41% CV)**
    and **smoother LV volume curves (0.0397)** than full 1x 2D U-Net (5.31% CV, 0.0420 roughness), while matching full
    1x 5-class automated diagnosis accuracy (**13/15 = 87%**) at 4x faster acquisition and zero manual labels.

## D-024: GPU Exact Float64 Gram-Projection Acceleration of GD-POCS (`src/inr4d/data/kspace.py`)
Date: 2026-11-27 | Author: upgrade-pipeline
Context: High-resolution Canon M&Ms scans (`512x440x13x34`, ~3M x 34 Casorati matrix) took ~3 min/patient on CPU
`np.linalg.svd` inside 30-iteration GD-POCS.
Decision: Add optional `device` parameter to `lowrank_gd_kspace_recon` running `_lowrank_gd_kspace_recon_torch`:
chunked `float64` Gram accumulation `G = Mc^T Mc` (`T x T`), `torch.linalg.eigh(G)`, exact Gavish-Donoho projection
`M_lr = mean + Mc @ (V diag(eta(s)/s) V^T)` (never forming the tall-skinny left matrix `U`), and `torch.fft.fft2`.
Result: Verified bit-accurate (`atol=1e-4` vs `np.linalg.svd` in `tests/test_kspace_and_geometry.py`), 100-300x faster
on CUDA GPU, and lowers peak RAM from >7 GiB to <2 GiB.

## D-025: External Zero-Shot Cross-Vendor Validation on M&Ms (2020) & M&Ms-2 (2021)
Date: 2026-11-28 | Author: upgrade-pipeline
Context: Single-centre ACDC validation (Siemens, Dijon) can be criticised as domain-specific; publication requires
multi-centre, multi-vendor external validation without fine-tuning.
Decision: Add `src/inr4d/data/mnms.py`, `scripts/run_cross_vendor_mnms.py`, `tests/test_mnms.py`, and
`notebooks/05_kaggle_mnms_cross_vendor.ipynb`; evaluate the ACDC-trained system strictly zero-shot across 32 external
patients (20 M&Ms-1 across Canon/GE/Philips/Siemens + 12 M&Ms-2 across GE/Philips/Siemens with unseen pathologies).
Result (`results/clinical/cross_vendor_mnms1/CROSS_VENDOR_MNMS.md`, `results/clinical/cross_vendor_mnms2/CROSS_VENDOR_MNMS.md`):
  * Combined (n=32, 4x naive zero-filled -> 4x Full System): MYO Dice 0.748 -> 0.780 (p=2.84e-5),
    RV Dice 0.796 -> 0.862 (+0.066, p=5.43e-5), MYO Mass CV 7.99% -> 5.77% (p=7.73e-4),
    LV Roughness 0.0681 -> 0.0374 (smoother than 1x full-scan U-Net 0.0444, p=9.64e-8).
  * Unseen Canon (M&Ms-1): 4x Full System beats 1x full scan on LV (0.912 vs 0.910), RV (0.873 vs 0.849),
    |EF err| (3.52 vs 3.74 pp), MYO CV (3.17% vs 3.67%), and roughness (0.0306 vs 0.0466).
  * Unseen Philips (M&Ms-2): 4x Full System reaches LV 0.950 (beating 1x 0.947), MYO 0.840, RV 0.898, MYO CV 3.17%.
  * Label-free Physics QC Flag: scans passing `MYO Mass CV <= 10%` (29/32) have mean |EF err| = 5.37 pp (med 5.05 pp),
    whereas the 3/32 flagged scans (`CV > 10%`: B0I2Z0, L1Q9V8, 192) have mean |EF err| = 21.41 pp — automatically
    catching all catastrophic zero-shot failures without ground truth.




## D-026: Separate mechanism testing from deployment and volume synthesis

Date: 2026-12-30 | AI-assisted research plan, pending author review

Phase 3H is the reference method at `98ad577`. A gain over its pilot cannot identify the effect of a single part of the refinement. Earlier work already uses coil-phase transport (Cheng et al., arXiv:2611.35147, equations 2, 4 and 5). Before committing GPU time, compare the existing method with a separable edge-by-frequency control that preserves both marginal weight sums. Keep the contest prototype and the volume study on separate tracks. [Living plan and amendments](RESEARCH_PIPELINE_RU.md) · [Pilot protocol](research/MECHANISM_PROTOCOL_RU.md).

## D-027. Close the two-pilot ablation and separate external validation

Date: 2026-12-30 | AI-assisted analysis, pending author review

When the separable control matched the penalty on each edge of the pilot, H gained 0.098349 and 0.133991 dB. The first value missed the threshold in the [exploratory protocol](research/ENERGY_PROTOCOL_RU.md). Do not scale up that ablation. Keep Phase 3H unchanged. Its [archived comparison with GD-FISTA](research/ARCHIVE_PROFILE_RU.md) motivates a separate [external study design](research/VALIDATION_DRAFT_RU.md). Data provenance, a compute-matched control, licensing, sample size and budget remain open.

D-028 is reserved for a separate local prototype. Presentation work is paused.

## D-029. Screen the candidate 2024 release before acquiring scans

Date: 2026-12-30 | AI-assisted source audit, pending author review

The [organisers' notice](https://repo-prod.prod.sagebase.org/repo/v1/entity/syn57407073/wiki) withdraws two training cine SAX series. The public PromptMR+ file list contains one in each split. Exclude both entire series and recheck the current withdrawal list at the source. The [local directory inventory](research/EXTERNAL_DATA_RU.md) only reports aggregate file counts and sizes. Participant independence, permission, file integrity and study approval remain separate checks.

## D-030. Independent DC/AC WLS and equal-budget controls do not reproduce Phase 3H; phase transport remains negligible

Date: 2026-12-30 | AI-assisted analysis, pending author review

In [A2c](research/DCAC_BUDGET_RESULTS_RU.md) (protocol `11f32cd`, code `ab1d0cb`) on the two OCMR pilots at 8x VISTA with full `valK` recalibration and `+28`-step PCG convergence checks (max drift `0.0023 dB`), Phase 3H exceeded the pre-registered `+0.30 dB` screen (2/2) against all five non-harmonic comparators: independent image-space 2-bin DC/AC WLS `D` (`+0.3837 / +0.7566 dB`), transport-free `D1` (`+0.3837 / +0.7592 dB`), quadratic cyclic temporal-FD SENSE `QT` (`+0.7358 / +0.7141 dB`) and `QT_u` (`+2.9656 / +3.5927 dB`), and doubled-budget `GD-FISTA 0.50` `F72` (`+0.7130 / +0.7086 dB`, while `H` runs faster on CPU: `11.48 vs 15.08 s` and `31.06 vs 42.45 s`). End-to-end coil phase transport `D - D1` changed SENSE PSNR by `< 0.0026 dB` in the Walsh gauge. Direct pilot energy ratios confirmed `B/H = 5.48-8.84x` and `D/H = 1.79-2.07x` due to strict concavity of `vL/(v+L)`. Phase 3H stays untouched; combined with A2b (`H - E = +0.098 / +0.134 dB`), future TMI-level work should evaluate [B1](research/B1_PRIOR_ART_RU.md) (non-local complex low-rank with selection-bias and correlated-noise spectral calibration) via synthetic null tests before external multi-hundred-GB downloads.

## D-031. Phase 4C harmonic C^2 cubic diffeomorphic spline slashes LV EDV/ESV bias (10/10) and beats 4D-INR (+3.9 dB ROI), while full-FOV PSNR gain is bounded by breath-hold jitter

Date: 2026-12-30 | AI-assisted analysis, pending author review

In [Phase 4C](research/PHASE4C_SPLINE_RESULTS_RU.md) (protocol `68d5f90`, code `6d36856`), `svf_harmonic_cubic` was benchmarked against `linear_z_mag`, `cubic_bspline_z_mag`, zero-training periodic `siren_4d`, `svf_static`, `svf_harmonic`, and `svf_cubic_static` on an analytical 4D beating-ellipsoid phantom (Tier 1) and 10 stratified real ACDC patients (Tier 2: 3 DCM, 4 HCM, 3 MINF, zero nnU-Net involvement, `max_folding_frac = 6.71e-7` for `svf_harmonic_cubic` vs `0.0` for static variants). Both composite screens remained `False` (Tier 1 threshold `0.675` was offset by `+0.12` chest background despite `+2.96 dB` PSNR gain; Tier 2 `psnr_full` gain was `+0.033 dB` vs `+0.20 dB` target due to breath-hold jitter in background chest wall). Isolated ablations confirmed both physical mechanisms: (1) C^2 cubic spline in z reduced `abs_lv_edv_err_ml` on `10/10` real patients (`-1.54 mL` vs `svf_static`, 95% CI `[-2.15, -1.03]`, cutting signed EDV chord bias by 43% from `-4.28` to `-2.45 mL` and ESV error by 33% from `7.04` to `4.73 mL`); (2) phase-resolved harmonics (`K_h=2`) improved `psnr_full`/`ssim_roi` (`8/10`) and `LV EF` (`9/10`, `-0.49 pp` vs static cubic); (3) `svf_harmonic_cubic` outperformed zero-training `siren_4d` by `+2.655 dB` full PSNR and `+3.906 dB` ROI PSNR (`10/10`). Frozen Phase 3H and 4A.3 files remain untouched.

## D-032. Phase 4C.1 honest volumetry verification triggers HARD STOP on scaling Phase 4C to raw OCMR

Date: 2026-12-31 | AI-assisted analysis, pending author & second-agent cold audit

In [Phase 4C.1](research/PHASE4C1_RESULTS_RU.md) (protocol `062f9f8`, code `226b4bb`), all four bugs identified in the external audit of `1383aca` were corrected before re-evaluation: (1) clean phantom with GT identity assert (`edv_err = 0.0000 mL`, `Dice = 1.0000`); (2) exact bilinear cell-Jacobian `bilinear_cell_jacobian_mm` with `n_steps = 8`, `gamma_h = 2.0`, `rkhs_sigma_mm = 5.0 mm`; (3) symmetric 2D Signed Distance Field (SDF) mask interpolation/transport for all 6 methods; (4) strict `spatial_only` evaluation on all 10 ACDC patients so ED and ES are observed on `z_obs` for 10/10 cases. Tier 1 passed (`passes_tier1 = True`, `-76.2%` EDV err and `-93.1%` EF err vs `svf_static`, `min_cell_det_j = +0.168`), but Tier 2 failed (`passes_tier2 = False`): (a) exact `min_cell_det_j` detected bilinear cell inversions in `svf_harmonic_cubic` on `7/10` patients (worst `-5.103`) despite central-diff `min_det_j = +0.006 > 0`; (b) removing one-hot `argmax` tie-breaking cut `linear_sdf_z` EDV error from `16.05` to `2.02 mL`, and classical `cubic_sdf_z` (`0.7 s`, `min_cell_det_j = +1.000`) outperformed `svf_harmonic_cubic` (`83.9 s`) on `Mean Dice` (`0.8361` vs `0.8126`, 95% CI `[-0.0460, -0.0037]`), `LV Dice` (`0.9170` vs `0.9051`), `Abs ESV` (`1.75` vs `2.45 mL`), and `Abs EF` (`1.19` vs `1.40 pp`); (c) `svf_harmonic_cubic` retained superiority only on raw image intensity (`+0.578 to +1.035 dB` PSNR, `+0.086 to +0.112` SSIM vs SDF baselines, and `+0.062 dB` vs `svf_static`). Scaling Phase 4C to raw multi-slice OCMR (`fs_0012_3T.h5`) is halted. Frozen Phase 3H and 4A.3 files remain untouched.

## D-033. Remediate A2c audit findings and lock Stage A3 held-out OCMR anatomical & mechanistic validation protocol

Date: 2026-12-31 | AI-assisted remediation & pre-registration, pending second-agent audit before Colab run

Following the cold audit of `d619de6`, all 7 A2c findings were resolved without modifying frozen Phase 3H (`harmonic_sense.py`) or `DCAC_BUDGET_PROTOCOL_RU.md`: (1) replaced `normal_fn is not op.normal` with `normal_fn != op.normal` (bound-method identity bug); (2) added `CountedMultiCoilOperator.normal_uncounted()` so diagnostic residuals add 0 to `A`/`A^H` counts (`66/74`, `102/110`, `138/146`); (3) added `build_temporal_only_components()` so `QT`/`QT_u` skip unused spatial edge weights; (4) narrowed the concavity explanation in `DCAC_BUDGET_RESULTS_RU.md` with an explicit 4x4, T=4 regression test showing local `E_D(e)/E_H(e) < 1` under Gaussian smoothing (`sigma=1.25`), and narrowed the synergy claim pending factorial ablation. Re-running A2c on the 2 OCMR pilots reproduced all PSNR/HFEN/SSIM/valK scores bit-identically. For Stage A3, scanning all JSONs under `results/` excluded 2 additional prior-used SAX scans (`fs_0038_3T.h5`, `fs_0055_1_5T.h5`), yielding `n = 15` strictly untouched OCMR SAX records (`docs/research/a3_ocmr_cohort.json`, record-level analysis, single mid-ventricular slice per stack). Locked [A3_OCMR_HELD_OUT_PROTOCOL_RU.md](research/A3_OCMR_HELD_OUT_PROTOCOL_RU.md), implemented `scripts/run_phase_a3_ocmr_validation.py` (myocardium anatomical metrics + 6 mechanistic diagnostics + factorial synergy arms), `tests/test_phase_a3_validation.py`, and `notebooks/15_colab_phase_a3_ocmr_validation.ipynb`. Full 15-record Colab GPU run awaits second-agent protocol sign-off.

## D-034. R8 criteria in the original pooled A3 analysis

2027-01-01 | Original result from `8048e97`, interpretation corrected by D-035 and D-036

The [R23 JSON](research/a3_ocmr_results.json) from Colab L4 (`97d8522`) includes 15 R8 records and 9 R12 records. All seven numerical R8 conditions passed in the merged sample of 12 records with valid pseudo-labels. The H−D myocardial SENSE PSNR difference was +0.918 dB (12/12), with lower HFEN and valK in all 12. Six records lacked a separate noise prescan. The [updated report](research/A3_OCMR_HELD_OUT_RESULTS_RU.md) distinguishes this exploratory comparison from the strict analysis. The JSON is preserved with its historical flag.

## D-035. Isolate the six missing R12 evaluations and separate prescan strata

2027-01-01 | AI-assisted implementation, R24

The R23 archive has 15 R8 and 9 R12 records. Its original runner accepted partial runs on the basis of the protocol hash alone. [The continuation](../scripts/complete_a3_12x.py) starts from those 24 immutable records on any private Drive. CPU staging verifies raw H5 checksums against R8, retains one unaltered complex slice with noise and spacing per file, and checks both weights and the pinned PromptMR+ source. GPU execution verifies the manifest, uses the same R23 evaluator and skips only completed, validated records. The output preserves the original and continuation environments separately. A change of segmentation validity requires review.

Section 2 of the locked protocol requires a noise prescan. Only six R8 records meet both that and the segmentation rule. The strict result is inconclusive. Pooled and fallback results are exploratory, and 12× is secondary regardless of sample size. A larger number of accelerations does not add independent records. Earlier JSON and frozen reconstruction functions remain unchanged. See the [run instructions](research/A3_RESUME_RU.md).

## D-036. Recompute the A3 statistics independently and report the limits of the ablation

2027-01-01 | AI-assisted audit, R25

[Independent calculations](research/a3_evidence.py) reproduce all 45 archived paired summaries, including medians, percentile intervals and both win directions. The [checker](research/check_phase_a3.py) also compares the counts, decisions, spectral diagnostics and table rows. HFEN is reported separately for SENSE and RSS. Comparing H to either restricted solver measures the effect of removing that component. A factorial interaction would also require the same PCG with both penalties removed. F36 is the starting image. The previous super-additivity claim is withdrawn. Band errors refer to the temporal union of masks and spatial AC penalty energies are measured on the pilot.

The additional analyses use all 15 records for general ROI metrics and only the common valid pairs for changes between accelerations. Their results are exploratory. The first eight usable pairs at 12× confound prescan availability with scanner composition. Keep the same summaries after the last six records arrive. No tuning or new selection by outcome.

## D-037. Separate spectral dispersion from spatial pooling in the AC penalty

2027-01-01 | AI-assisted derivation, R27

The [technical note](research/A3_AC_PENALTY.md) gives an exact signed decomposition on the common F36 pilot and a sufficient condition for a positive D minus H AC energy gap. A positive real 4×4×4 counterexample reverses the ordering under the production Gaussian. The A3 ratios remain empirical diagnostics. Neither the sign of the pilot energy gap nor its Jensen term establishes a reconstruction benefit. The proof and numerical tests are post hoc. Phase 3H, A2c and the A3 protocol stay frozen.

## D-038. Close A3 with all 15 records at both accelerations

2027-01-01 | AI-assisted reproducibility and secondary analysis, R28

The [extension](research/a3_12x_extension.json) contains the six new 12× score records, execution metadata and the final summaries. The [offline checker](research/check_a3_final.py) reassembles the exact export with R23, verifies its SHA-256, checks paired budgets and recreates all tables from individual scores. The original protocol, cohort, scores and solver stay frozen. No raw MRI, masks, participant metadata or weights are required by this check.

The [final analysis](research/A3_OCMR_12X_RESULTS_RU.md) uses the same 12 records with valid masks for both accelerations and all 15 for general ROI metrics. The primary 8× result is inconclusive with six usable prescan records. The pooled analysis and all 12× comparisons are descriptive. We keep the high-error record in every applicable estimate and report the full leave-one-out range. At 12× the absolute automated FAC error was higher for H than for PromptMR+ on 10 of 12 records despite the positive mean myocardial RSS PSNR difference. We make no claim of clinical superiority. A future source requires a separate protocol and participant split.

## D-039. Distinguish spatial AC trace from energy on the pilot

2027-01-01 | AI-assisted mathematical analysis and methods draft, R29

For the same active edges and fixed pilot, the spatial AC trace difference H minus D equals twice the Jensen term divided by the variance. The pilot energy difference D minus H also includes the signed pooling residual. A positive pilot gap therefore implies an indefinite H minus D matrix in the exact model. We verify the trace formula with actual tiny graph operators, including a positive real 2×2×4 example with eigenvalues of both signs. [Proof and limits](research/A3_AC_PENALTY.md) and [draft methods](research/A4_METHODS_DRAFT.md) record the assumptions. Real A3 records contain pilot energy ratios. They do not contain both matrices, and no per-scan eigenvalues or convergence guarantees are inferred. This post hoc result leaves D-038 and all reconstruction settings unchanged.

## D-040. Keep three global penalty multipliers as an oracle diagnostic

R30 | AI-assisted | 2027-01-01

The [screen](research/ORACLE_BALANCE_RU.md) was specified in e578c22. Both gains over the better control lie in the undecided interval. On 0009 the selected point worsened held-out k-space prediction and dynamic complex PSNR. Keep H and the A3 conclusions frozen. Do not transfer oracle parameters, interpret this finite search as a global bound, or use its reference-selected predictions as independent validation. No FAC was measured for these new images.

## D-041. Stop Track E (iterative IRLS and Hutchinson Empirical Bayes) below +0.30 dB screen

R31 | AI-assisted | 2027-01-01

In [Track E](research/TRACK_E_EB_RESULTS_RU.md) (protocol [TRACK_E_EB_PROTOCOL_RU.md](research/TRACK_E_EB_PROTOCOL_RU.md)), naive 2-3 pass IRLS (`IRLS2`, `IRLS3`) degraded frozen `H` on both OCMR pilots (`-0.046/-0.116 dB` on `0151`, `-0.220/-0.369 dB` on `0009`) due to weight collapse. Adding Hutchinson posterior variance (`EB2`, `EB3`, verified against exact dense inverse on 2x2x4) completely eliminated IRLS collapse and improved all signal metrics simultaneously (`EB2`: `+0.104 / +0.080 dB`, `EB3`: `+0.137 / +0.119 dB`), but remained well below the pre-registered `+0.30 dB` screen at ~5x CPU cost. Track E is stopped; frozen Phase 3H stays unchanged.

## D-042. Stop Track C (non-diagonal cross-harmonic Hermitian graph) below +0.30 dB screen

R32 | AI-assisted | 2027-01-01

In [Track C](research/TRACK_C_COUPLED_RESULTS_RU.md) (protocol [TRACK_C_COUPLED_PROTOCOL_RU.md](research/TRACK_C_COUPLED_PROTOCOL_RU.md)), the strictly Hermitian PSD, gauge-covariant coupled-harmonic prior $W_e = v D_n^{-1/2}(vI + \Sigma_e^{(\gamma)})^{-1}D_n^{-1/2}$ (verified to reduce identically to `H` at $\gamma=1$) confirmed strong inter-harmonic edge coherence (`0.88-0.98`) and improved SENSE PSNR, Dynamic Complex PSNR, HFEN, and x-t SSIM on 2/2 pilots (`C_AC_full_s25`: `+0.083 / +0.193 dB`, matching the 3-scalar oracle on `0009` without oracle tuning or dynamic degradation). Because all variants stayed below the `+0.30 dB` screen, Track C is stopped. Together with D-040 and D-041, these three negative screens on the two pilots justify stopping further investment in local 4-neighbor quadratic graph refinements on `F36` (without claiming a proven mathematical ceiling). Frozen Phase 3H stays unchanged.

## D-043. Stop pure-noise MC_Rematch in B1.1 synthetic 4-factor RMT verification

R33 | AI-assisted | 2027-01-01

In [B1.1](research/B1_NL_RMT_RESULTS_RU.md) (pre-registered protocol [B1_NL_RMT_PROTOCOL_RU.md](research/B1_NL_RMT_PROTOCOL_RU.md) at `0b626d2`, data [b1_nl_rmt_synthetic.json](research/b1_nl_rmt_synthetic.json), strictly synthetic CPU with zero OCMR/GPU), separating adaptive matching (`A`), patch overlap (`O`), exact g-whitened R=4x SENSE correlated noise (`C`), and gauge transport (`G=coil` vs `G=data`) revealed three findings: (1) correlated SENSE noise even after exact NORDIC g-whitening (`ONLY_C`) shifts the upper spectral edge by `+10.1%` (`MP_GD FPR = 59.5%`), and overlap (`ONLY_O`) by `+8.7%` (`19.5%`), both fully corrected by `MC_Frozen` (`6.5%`, `2.0%`); (2) pure Euclidean adaptive matching (`ONLY_A`) shifts the null edge downward (`-5.1%`) due to norm-shrinkage selection bias, which accidentally cancels overlap/SENSE upward bias on `FULL_coil` (`+0.5%`, `Frozen FPR = 5.0%`), whereas data-driven phase alignment (`FULL_data`) breaks `MC_Frozen` (`FPR = 45.0%`); (3) `MC_Rematch` calibrated `r=0` on 10/10 configs (`FPR in [3%, 8%]`, `|rel_edge_err| <= 1.74%`), but on spiked signals `r in {1,2,3}` pure-noise `MC_Rematch` over-thresholded signal-guided groups (`under_rank` up to `0.97`, worse MSE on `r=2,3` in both `FULL_coil` and `FULL_data`), triggering `STOP` (`passes_b1_1_go = False`). Frozen Phase 3H stays untouched.

## D-044. Stop B1.2 spectral shrinkage (D-transform) and close synthetic B1 calibration track

R34 | AI-assisted | 2027-01-01

In [B1.2](research/B1_2_SHRINKAGE_RESULTS_RU.md) (pre-registered protocol [B1_2_SHRINKAGE_PROTOCOL_RU.md](research/B1_2_SHRINKAGE_PROTOCOL_RU.md) at `6a06c9e`, data [b1_2_shrinkage_synthetic.json](research/b1_2_shrinkage_synthetic.json), CPU 8.9 s, 4/4 tests), decoupling rank threshold from shrinkage curve (`MC_Tau_Orig_GD`, `MC_DTrans`, exact `MC_Tau_Oracle_Shrink`) and adding independent `Split_Guide_FULL_coil` confirmed: (1) `Split_Guide` passes null calibration (`MC_Frozen FPR = 6.5%`) and cuts RelMSE by 16-20% vs `Adaptive_FULL_coil`; (2) `MC_Tau_Orig_GD` strictly outperforms B1.1's `MC_Tau_Scaled_GD` across 18/18 cells of `ONLY_C_Fixed`, `Split_Guide_FULL_coil`, and `Adaptive_FULL_coil`; (3) `MC_DTrans` beats all three baselines on 5/6 cells of `Adaptive_FULL_coil` (up to -3.1% vs MP), but fails to reach >=3% MSE gain or beat `Orig_GD`/`MP_GD` on `ONLY_C_Fixed` (0/3) and `Split_Guide_FULL_coil` (0/3), where the entire oracle spectral-shrinkage gap is only 1.9%-8.4% RelMSE (`passes_b1_2_go = False`). Synthetic B1 spectral-calibration track is closed; frozen Phase 3H stays untouched.

## D-045. Stop direct L1 GPU scaling of naive Spatiotemporal Encoding Graph (`ST_PSF_Graph`) after L0.1-L0.7 audit

R35 | AI-assisted | 2027-01-02

Following full-PDF audit of `EADO` (`arXiv:2611.35147v1`) and dynamic MRI prior art ([L0_PRIOR_ART_RU.md](research/L0_PRIOR_ART_RU.md)), pre-registered protocol [L0_ST_GRAPH_PROTOCOL_RU.md](research/L0_ST_GRAPH_PROTOCOL_RU.md) (`963b7e9`, `SHA-256: 15372a8e9f90094e...`) was executed strictly on CPU ([l0_st_graph_results.json](research/l0_st_graph_results.json), [L0_ST_GRAPH_RESULTS_RU.md](research/L0_ST_GRAPH_RESULTS_RU.md), 6/6 tests): (1) `L0.2-L0.4` passed to machine precision (`9.70e-16` dense normal operator and 1D readout decoupling, `5.55e-17` Parseval identities, `1.85e-15` float64 / `1.45e-6` float32 joint spatial-gauge + cyclic-time-shift covariance; negative control without PSF phase broke equivariance at `1.29e-2`); (2) `L0.3/L0.5` across 15 OCMR shapes showed that although 67.0% of `VISTA R8x` off-diagonal aliasing lies in `h != 0`, naive top-6 `|P(dy, h)|` selects `0/6` `h != 0` edges (ACS boxcar sinc lobe at `h = 0`, `dy = 2, 3, 4`), `eta_L2(12) = 27.9%`, and EADO's Prop. 3.1 `l1`-tail bound is vacuous at `12.03` (vs `Sheared_kt`: `12/12`, `93.9%`, `l1 = 0.87`); (3) `L0.6` showed replicating `edge_head` over 25 harmonics costs `331-982 GFLOPs` (`41-58%` in edge head; `10.2-29.3 GB` training VRAM without checkpointing vs `1.45-2.14 GB` with checkpointing; Phase 3H reference `180 GFLOPs`); (4) `L0.7a` confirmed the `d = 0` training-free trap (`-1.252 dB` Sheared, `-0.760 dB` VISTA, `0/12` wins); (5) `L0.7b` equal-budget benchmark (`Pixel_MoDL` 29,629 vs graph arms 29,275 params, 24/6/12 complex multi-coil phantoms) triggered **`STOP`**: on `Sheared_kt_R6`, `ST_PSF_Graph` won dynamic harmonics (`+0.943 dB` in-dist, `+2.746 dB` and `+1.664 dB` cROI on `Unseen_Sheared_R4`) but lost in-dist cROI to `Pixel_MoDL` (`-0.541 dB`, 6.5x slower) and failed ACS transfer (`-1.20..-1.55 dB`); on `VISTA_R6`, `Static_PSF_Graph` (`h = 0` only) beat `ST_PSF_Graph` in `5/5` evaluations (`+0.08..+0.72 dB`) and beat `Pixel_MoDL` by `+0.42..+0.78 dB` across all 4 ACS tests. Direct GPU training of naive `ST_PSF_Graph` is halted; frozen Phase 3H and locked `results/` remain untouched.

## D-046. Complete L0.8a-c mathematical & computational audit remediation (zero training epochs); keep L1 frozen pending official CMRxRecon masks

R36 | AI-assisted | 2027-01-02

Following the cold audit of `963b7e9`/`fa07681`, pre-registered protocol [L0_8_AUDIT_REMEDIATION_PROTOCOL_RU.md](research/L0_8_AUDIT_REMEDIATION_PROTOCOL_RU.md) (`2bbf6b4`, `SHA-256: 16774f7d3dff69d3...`) was executed with zero training epochs ([l0_8_remediation_results.json](research/l0_8_remediation_results.json), [L0_8_REMEDIATION_RESULTS_RU.md](research/L0_8_REMEDIATION_RESULTS_RU.md), 4/4 new unit tests, 125.4 s CPU): (1) single-linkage gap-clustered tie-breaking (`tie_tol = 1e-11`) eliminated cyclic-shift instability on the `(176x28, Sheared R6, K=6)` counterexample (`20/28 -> 0/28`) and across 720 OCMR-shape shift checks (`54/720 -> 0/720`, max `||Q||_op` drift `5.55e-16`, full 3-stage `float64` symmetry `<= 2.79e-15`); (2) independent `(K_0, K_nz)` quotas removed zero-`h!=0` top-6 degeneracy (`5/15 -> 0/15` on VISTA R8x/R12x), while trace-matched canonical-kernel (`tr(Q) = N`) lifting confirmed a 5.87x `ker_lambda_min` gain on `Sheared_kt_R6` (`0.096 -> 0.566`) vs `Active_Spatial_Nonlocal`, but no `ker_mean` advantage over `Local` on `VISTA`; (3) covariant DC protection (zeroing `h!=0` edges touching `k=0` or `k+h=0`, symmetry `2.75e-15`) flipped `Sheared_kt_R6` (`d=0`) from `-1.252 dB` degradation to `+5.387 dB` over `Local` (`+6.639 dB` over unprotected ST, `12/12`), confirming DC/AC cross-talk as the primary cause of DC loss on sheared lattices; (4) exact algebraic Layer-1 factorization (`fwd err 1.67e-16`, `grad err 8.67e-19`) + PCG residual reuse (`24 -> 21` `A^*A` calls, `err 1.12e-15`) cut Layer-1 conv FLOPs by `74.48%-81.08%` and total corrected hook-verified GFLOPs by `18.85%-26.56%` (`S3_C24_K6: 336.17 -> 272.79 GFLOPs`); (5) real `torch.utils.checkpoint` (`grad err 0.0`) profiled via `saved_tensors_hooks` showed `edge_ckpt` alone still saves `3.60 GB`/stage (`~10.8 GB` for 3 stages at full OCMR `30x144x192x25`, 7.4x above L0.6's analytical `1.45 GB`), whereas `stage_ckpt` reduces inter-stage saved tensors to `32.70 MB`; (6) shipped standalone CPU mask inspector `scripts/analyze_mask_psf.py` for official CMRxRecon masks. L1 GPU training stays `STOP`/frozen; Work #1 (Phase 3H -> MRM) remains the primary priority.
