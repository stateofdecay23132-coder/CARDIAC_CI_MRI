# Training-free cardiac cine MRI reconstruction

Harmonic SENSE reconstructs a heartbeat from undersampled multi-coil MRI measurements. The reconstruction uses the scan itself to estimate coil sensitivities, local image structure and the strength of temporal harmonics. It has no learned weights.

On 32 [OCMR](https://www.ocmr.info/) scans, **Harmonic SENSE scored 1.42 dB higher than pretrained PromptMR+ at 12×** and **1.51 dB lower at 8×**. The study tested both accelerations retrospectively on the same scans. At 12×, Harmonic SENSE scored higher on all eight 3 T scans and on five of the eleven 1.5 T scans.

![Paired heart-region PSNR differences for 32 OCMR scans. Harmonic SENSE scored higher on 11 scans at 8× and 20 at 12×.](docs/figures/ocmr.png)

Each pair shows one scan. Orange circles mark 8× and green diamonds mark 12×. Above zero, Harmonic SENSE scored higher. Scans are ordered by their 8× difference within each field strength.

[Check the numbers](#check-the-numbers) · [Reconstruction](#how-a-slice-is-reconstructed) · [4D experiments](#from-slices-to-a-moving-volume) · [Study limits](#what-the-comparison-can-tell-us)

## How a slice is reconstructed

![Acquired k-space lines → noise and coil calibration → local singular value shrinkage → harmonic SENSE reconstruction](docs/figures/reconstruction.svg)

1. [Calibrate the coils](src/inr4d/recon/multicoil.py). Estimate the noise covariance, whiten the measurements and estimate Walsh sensitivity maps from the available samples.
2. [Estimate a first cine sequence](src/inr4d/recon/vamp.py). Each 12 × 12 patch forms a matrix with one column per cardiac phase. FISTA alternates a data consistency step of 0.50 with [Gavish–Donoho singular value shrinkage](src/inr4d/recon/stein_gd.py).
3. [Refine the complex images](src/inr4d/recon/harmonic_sense.py). Use the first estimate to set spatial and temporal penalties, then solve a quadratic SENSE problem. The spatial penalty accounts for differences in coil-map phase between neighbours. The temporal penalty acts on harmonics of the cardiac cycle.

![Animated 12x VISTA multi-coil OCMR reconstruction: Zero-Filled, LLR-GD-FISTA, Harmonic SENSE, 1x reference, 5x error maps, and x-t motion profile](docs/figures/ocmr_r12x_cine.gif)

<details>
<summary>See the same 1.5 T scan at 8× and 12×</summary>

These examples show the fully sampled reference, intermediate and refined images, error maps and space–time profiles. The last two columns show the predicted RSS after restoring acquired samples and modelling noise in the missing samples. The comparison below uses the plain Harmonic output in the third column.

**8×**

![OCMR 1.5 T scan at 8× including FISTA and Harmonic SENSE](results/phase3h_harmonic_sense/locked/fs_0089_1_5T_R8.png)

**12×**

![Same OCMR scan at 12× including FISTA and Harmonic SENSE](results/phase3h_harmonic_sense/locked/fs_0089_1_5T_R12.png)

</details>

## Check the numbers

Run this from the repository root with Python 3.10 or later. It reads the [per-scan CSV](results/phase3h_harmonic_sense/locked/phase3h_cases.csv) and checks the pooled results against the [archived summary](results/phase3h_harmonic_sense/locked/phase3h_summary.json). It needs only the Python standard library and runs without scan downloads or a GPU.

```bash
python docs/ocmr_comparison.py
```

The table reports mean peak signal-to-noise ratio (PSNR) in the heart region against the fully sampled root-sum-of-squares (RSS) reference. Differences are paired by scan, in dB, with no noise-floor correction. The intervals are descriptive 95% bootstrap intervals for the mean difference.

| Nominal acceleration | Harmonic SENSE | PromptMR+ | Mean difference (95% CI) | Median difference | Higher PSNR with Harmonic |
|:--|--:|--:|--:|--:|--:|
| 8× | 31.19 | 32.70 | −1.51 [−2.35, −0.62] | −1.73 | 11/32 |
| 12× | 30.25 | 28.83 | +1.42 [+0.41, +2.41] | +1.05 | 20/32 |

<details>
<summary>Results by field strength and cohort definition</summary>

| Field strength | Scans | 8× mean difference | 8× wins | 12× mean difference | 12× wins |
|:--|--:|--:|--:|--:|--:|
| 0.55 T | 13 | −2.68 dB | 3/13 | +0.91 dB | 7/13 |
| 1.5 T | 11 | −1.92 dB | 2/11 | −0.11 dB | 5/11 |
| 3 T | 8 | +0.98 dB | 6/8 | +4.35 dB | 8/8 |

We excluded two pilot scans and two additional development checks from the 36 archived scans. The [calculation](docs/ocmr_comparison.py) uses the same 32 scans as the Phase 3H `unseen_by_3h` group for every row. The archived field summaries include development cases. Field strength, scanner and acquisition differences may all contribute to the pattern.

To regenerate the plot, install Matplotlib and run `python docs/ocmr_comparison.py --plot`.

</details>

### What the comparison can tell us

- **Acquisition.** We applied variable-density, VISTA-style masks to fully sampled data. Nominal acceleration describes the mask. These experiments do not measure a reduction in clinical scan time.
- **Signal recovery.** Against its own GD-FISTA starting estimate, Harmonic SENSE improved SENSE PSNR on all 32 scans at both accelerations, by 1.12 dB at 8× and 0.90 dB at 12× on average. The archived PromptMR+ output has no complex phase for an equivalent comparison.
- **Clinical interpretation.** The heart region includes tissue outside the myocardium. The OCMR functional analysis uses automatic segmentations, and the [report](results/phase3h_harmonic_sense/locked/PHASE3H_REPORT.md) records discrepancies in reference frames and areas. Higher PSNR alone does not establish a clinical benefit.

## Held-out OCMR records

A separate check used one short-axis slice from each of 15 further OCMR records at both accelerations. Twelve records had valid automatic myocardial masks. Six of those had a noise prescan, short of the minimum of ten in the [protocol](docs/research/A3_OCMR_HELD_OUT_PROTOCOL_RU.md). The primary 8× result remains **inconclusive**.

Within the 12 masks, Harmonic SENSE improved magnitude SENSE PSNR over its 36-step GD-FISTA input by 0.87 dB at 8× and 0.90 dB at 12× on average. The difference was positive on every record at both accelerations. Against a temporal-only control (QT), the gains were 0.29 and 0.34 dB.

The secondary 12× comparison with PromptMR+ gave mixed results. Harmonic SENSE had higher myocardial RSS PSNR on 9 of 12 records and larger absolute error in automated left ventricular fractional area change on 10 of 12. The reference contours came from a frozen segmentation model. This experiment used no expert contours.

[Paired figure](docs/figures/a3_paired.svg) · [Full results and exclusions](docs/research/A3_OCMR_12X_RESULTS_RU.md) · [Verify all tables offline](docs/research/check_a3_final.py) with `python docs/research/check_a3_final.py`.

## From slices to a moving volume

Can we recover missing slices and cardiac phases together? In a separate experiment we held out both in 80 cases from M&Ms and M&Ms-2, with 20 cases each from Canon, GE, Philips and Siemens. We **simulated** multi-coil measurements at 8× on the observed slices and phases. A frozen nnU-Net segmented the reconstructed volumes for comparison with expert labels.

![Continuous 4D cardiac volume synthesis via VarPro Image Metamorphosis (10 mm to 3.3 mm) with frozen nnU-Net 2D 3D meshes, orthogonal slices, and live LV/RV volumetry](docs/figures/heart_4d_metamorphosis.gif)

| Interpolation of magnitude images | Full-image PSNR (dB) ↑ | Heart-region SSIM ↑ | Hidden 3D Dice ↑ | Absolute LV ejection fraction error (pp) ↓ |
|:--|--:|--:|--:|--:|
| Linear between slices | 17.74 | 0.3765 | 0.6929 | 8.81 |
| Deformation only | 18.23 | 0.4401 | 0.7225 | 8.78 |
| Deformation and intensity change | 18.26 | 0.4403 | 0.7245 | 8.67 |

Allowing tissue to move and change intensity improved full-image PSNR over linear interpolation in 73 of 80 cases. The mean reduction in absolute left ventricular ejection fraction error was only 0.14 percentage points. Its paired 95% interval included zero.

[Volume synthesis code](src/inr4d/recon/metamorphosis4d.py) · [Paired results](results/phase4a_3_mnms80/PHASE4A_4A3_MNMS80_REPORT.md) · [Study summary](results/phase4a_3_mnms80/phase4a_4a3_mnms80_summary.json)

The volume study is on hold. The next question is whether the Harmonic SENSE refinement transfers to an independent source of multi-coil cine MRI. The [draft protocol](docs/research/VALIDATION_DRAFT_RU.md) describes the data and controls needed to test that question.

## Reproduction and earlier work

The [research plan and change log (Russian)](docs/RESEARCH_PIPELINE_RU.md) track the evidence for Harmonic SENSE and the separate 4D study. See the [post-3H experiment history](docs/research/HANDOFF_RU.md).

For the solver tests, run these commands in a fresh Python environment on Linux or macOS.

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src:. python -m pytest -q tests/test_phase3h.py
```

The full studies require separate data access and additional dependencies. The reconstruction is training-free. PromptMR+ and the downstream segmentation model use pretrained weights.

| Experiment | Entry point | Evidence |
|:--|:--|:--|
| OCMR reconstruction | [Benchmark](scripts/run_phase3h.py) | [Protocol](docs/PHASE3H_PROTOCOL_RU.md) · [Run guide](docs/PHASE3H_RUN_RU.md) (Russian) |
| PromptMR+ comparison | [Model wrapper](src/inr4d/models/promptmr_plus.py) | [Retrospective and prospective results](results/phase3d_promptmr_prospective/PHASE3D_PROMPTMR_REPORT.md) |
| Cross-vendor segmentation and quality control | [Evaluation](scripts/run_phase3bc_cross_vendor_qc.py) | [Segmentation](results/phase3bc_cross_vendor_qc/PHASE3B_CROSS_VENDOR_REPORT.md) · [Quality control](results/phase3bc_cross_vendor_qc/PHASE3C_PHYSICS_QC_REPORT.md) |
| Joint slice and phase holdout | [Benchmark](scripts/run_phase4a_4a3.py) | [80-case results](results/phase4a_3_mnms80/) |

<details>
<summary>Project origins</summary>

This project began as a Beihang University group project on continuous representations of cardiac MRI. The current OCMR and M&Ms experiments above use separate, training-free multi-coil and physical 4D pipelines.

[Earlier project overview](https://github.com/stateofdecay23132-coder/CARDIAC_CI_MRI/blob/24d5352819e280a2682ba8cc69e3e9e76143b4e5/README.md) · [References](docs/REFERENCES.md)

</details>

## Citation

Bezborodnikov, D. (2026). *Training-free cardiac cine MRI reconstruction* (version 2026-12-26) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25660520](https://doi.org/10.5281/zenodo.25660520)

## Authorship and rights

© 2026 Danil Bezborodnikov · Beihang University · All rights reserved.

The [license](LICENSE) permits local, noncommercial evaluation and reproduction of the reported experiments. For other uses, contact [Danil Bezborodnikov](https://github.com/stateofdecay23132-coder) for written permission. Third-party materials retain their own terms.

[Author contributions](docs/CONTRIBUTIONS.md) · [Citation metadata](CITATION.cff) · [References](docs/REFERENCES.md)
