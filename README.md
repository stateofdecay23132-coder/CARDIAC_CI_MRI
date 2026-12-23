# CARDIAC_CI_MRI — Training-Free Physics-Guided Multi-Coil & Continuous 4D Cardiac Cine-MRI

A mathematically grounded, **zero-training** reconstruction and continuous 4D volume synthesis framework for accelerated cardiac cine-MRI — combining **Random Matrix Theory (Complex Gavish–Donoho shrinkage)**, **Gauge-Covariant Harmonic SENSE**, **non-circular physics quality control**, and **VarPro Image Metamorphosis** along physical millimeter and cardiac-phase coordinates $\mathcal{H}(x, y, z, \tau)$.

> **Key Result (Real Raw Multi-Coil OCMR, `n = 32` holdout scans, 0.55T / 1.5T / 3.0T):**  
> Without any training dataset or pretrained reconstruction weights, **Gauge-Covariant Harmonic SENSE** outperforms pretrained **PromptMR+** (CMRxRecon24 #1, 92.9M parameters) at **12× VISTA acceleration** by **+1.42 dB RSS PSNR** (`20/32` wins, 95% CI `[+0.41, +2.41] dB`), including **9/9 wins (+4.02 dB)** at 3.0T — using raw, uncorrected complex reconstructions.

---

## Architecture & Mathematical Pipeline

```mermaid
flowchart LR
    K["Raw Multi-Coil k-Space<br/>y (C × H × W × T)"] --> PW["Zero-Leakage Pre-Whitening<br/>& Walsh VBC Coil Maps S"]
    PW --> FISTA["Complex LLR-GD-FISTA<br/>(Marchenko-Pastur / Gavish-Donoho<br/>exact g-factor noise scaling)"]
    FISTA --> HS["Gauge-Covariant Harmonic SENSE<br/>(coil-phase spatial graph +<br/>periodic cardiac harmonic prior)"]
    HS --> VOL["Continuous 4D Volume Synthesis<br/>H(x, y, z, τ)<br/>(Periodic Spline + VarPro<br/>Image Metamorphosis in mm)"]
    VOL --> CLIN["Frozen nnU-Net 2D (Task027_ACDC)<br/>3D Volumetry, EF, HD95 &<br/>Zero-Label DeLong Physics QC"]
```

---

## Headline Results (Verified from Locked JSONs)

### 1. Real Raw Multi-Coil OCMR Showdown vs. Pretrained PromptMR+ (`Phase 3H`)

Evaluated strictly zero-shot on **32 held-out real raw multi-coil OCMR scans** (`unseen_by_3h`, spanning **0.55T, 1.5T, and 3.0T** Siemens scanners) under retrospective **VISTA k-t undersampling**. All metrics below use **uncorrected** magnitude reconstructions (no noise-floor compensation):

| Acceleration / Subset | `n` | Harmonic SENSE (Ours, 0 params) | PromptMR+ v2 (92.9M params) | Δ RSS PSNR (dB) | Wins | 95% Bootstrap CI (dB) | Δ HFEN ↓ |
|---|---:|---:|---:|---:|---:|---|---:|
| **R12× VISTA (All Holdout)** | 32 | **30.247** | 28.828 | **+1.419** | **20/32** | **[+0.413, +2.407]** | **−0.0694** |
| R12× — 0.55T | 14 | **28.947** | 28.212 | +0.735 | 7/14 | [−0.454, +2.085] | −0.0389 |
| R12× — 1.5T | 11 | 29.712 | **29.827** | −0.115 | 5/11 | [−1.556, +1.356] | −0.0392 |
| **R12× — 3.0T** | 9 | **31.715** | 27.699 | **+4.016** | **9/9** | **[+2.968, +5.215]** | **−0.1374** |
| R8× VISTA (All Holdout) | 32 | 31.193 | **32.699** | −1.506 | 11/32 | [−2.353, −0.619] | **−0.0203** |
| **R8× — 3.0T** | 9 | **33.194** | 32.129 | **+1.065** | **7/9** | **[+0.358, +1.851]** | **−0.0503** |

- **Ablation vs. LLR-GD-FISTA 0.50 (`Phase 3H`):** Gauge-Covariant Harmonic SENSE improves over LLR-GD-FISTA on **32/32** scans in SENSE PSNR (**+1.12 dB** at R8×, **+0.91 dB** at R12×) and **32/32** in Complex PSNR.
- Source: [`results/phase3h_harmonic_sense/locked/phase3h_summary.json`](results/phase3h_harmonic_sense/locked/phase3h_summary.json).

<p align="center">
  <img src="results/phase3h_harmonic_sense/locked/fs_0039_3T_R12.png" width="95%" alt="Real 3.0T OCMR R12x VISTA reconstruction comparison (ROI, 5x error, x-t profile)"/>
</p>

---

### 2. Zero-Shot Cross-Vendor Clinical Validation & Physics QC (`Phase 3B + 3C`, `n = 80`)

Evaluated across **80 external patients** from **M&Ms (2020) + M&Ms-2 (2021)** (**20 Canon, 20 GE, 20 Philips, 20 Siemens**) with anti-Shimron spatiotemporal pulsatile multi-coil physics (`8` Biot–Savart coils, correlated complex noise $\rho = 0.30$, `SNR = 20 dB`) and official frozen **`nnU-Net 2D` (`Task027_ACDC`, 98 tensors, `strict=True`)** against expert radiologist ED/ES labels:

| Regime (`n = 80`, 4 vendors) | Method | Mean ED/ES Dice ↑ | LV Dice ↑ | MYO Dice ↑ | RV Dice ↑ | 3D HD95 (mm) ↓ | \|ΔLV EF\| Auto (pp) ↓ | 3-Class EF $\kappa$ ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full 1× (Reference) | Roemer SENSE | 0.8544 | 0.8936 | 0.8151 | 0.8546 | 7.63 | 6.22 | 0.565 |
| R4× (20 dB) | Zero-Filled | — | — | — | — | 18.56 | 21.99 | — |
| **R4× (20 dB)** | **LLR-GD-FISTA (Ours)** | — | — | — | — | **8.08** | **4.74** | — |
| R8× (20 dB) | Zero-Filled | — | — | — | — | 51.11 | 43.01 | — |
| **R8× (20 dB)** | **LLR-GD-FISTA (Ours)** | **0.8502** | **0.8937** | **0.8064** | **0.8507** | **8.64** | **4.95** | **0.692** |

- **Non-Circular Zero-Label Physics QC (`Phase 3C`, Nested 5-Fold CV, single solver):** Detecting severe segmentation failure (`Dice < 0.80`) strictly without clinician labels achieves exact DeLong **AUROC = 0.887** (`95% CI [0.762, 1.000]`, `ECE = 0.044`) at R8× and **AUROC = 0.873** (`[0.751, 0.995]`, `ECE = 0.050`) at R4×.
- Sources: [`results/phase3bc_cross_vendor_qc/phase3b_cross_vendor_stats.json`](results/phase3bc_cross_vendor_qc/phase3b_cross_vendor_stats.json), [`results/phase3bc_cross_vendor_qc/phase3c_qc_stats.json`](results/phase3bc_cross_vendor_qc/phase3c_qc_stats.json).

<p align="center">
  <img src="results/phase3bc_cross_vendor_qc/fig_phase3b_cross_vendor_ef.png" width="95%" alt="Cross-vendor 4-scanner clinical validation and Bland-Altman EF analysis (n=80)"/>
</p>

---

### 3. Continuous 4D Physical Volume Synthesis at `R_total ≈ 27.7×` (`Phase 4A.3`, `n = 80`)

Joint spatiotemporal holdout (`multicoil_R8x` + 50% missing slices → 20 mm inter-slice gaps + 50% missing cardiac phases) across **80 M&Ms patients** (`20 Canon, 20 GE, 20 Philips, 20 Siemens`; `52 M&Ms-1 + 28 M&Ms-2`), comparing classical z-interpolation, diffeomorphic **SVF**, and **VarPro Image Metamorphosis**:

| Comparison (`n = 80`, Joint ST, R8×) | Δ PSNR Full (dB) | Δ PSNR ROI (dB) | Δ SSIM ROI | Δ Hidden 3D Dice | Δ Hidden Myo Dice | Δ Hidden HD95 (mm) ↓ | Δ Oracle \|ΔLV EF\| (pp) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`metamorphosis_magnitude` vs `linear_z_mag`** | **+0.520** (73/80) | **+0.270** (58/80) | **+0.0639** (**80/80**) | **+0.0316** (64/80) | **+0.0375** (**71/80**) | **−1.69** (51/77) | +0.18 (n.s.) |
| **`metamorphosis_magnitude` vs `svf_magnitude`** | **+0.038** (72/80) | **+0.031** (67/80) | +0.0002 (n.s.) | +0.0020 (n.s.) | +0.0018 (n.s.) | −0.03 (n.s.) | **−0.34** (`CI [−0.61, −0.02]`) |
| **`gauge_metamorphosis_4d` vs `gauge_svf_4d`** | **+0.041** (74/80) | **+0.039** (69/80) | **+0.0010** (51/80) | **+0.0044** (55/80) | +0.0010 (n.s.) | −0.12 (n.s.) | **−0.43** (`CI [−0.85, −0.01]`) |

- **Geometric Regularity:** VarPro Image Metamorphosis reduces extreme deformations (`extreme_deform_frac`) by **39%** vs. pure SVF (`0.0145` vs. `0.0236`, with `folding_frac = 0.0000`).
- Sources: [`results/phase4a_3_mnms80/phase4a_4a3_mnms80_summary.json`](results/phase4a_3_mnms80/phase4a_4a3_mnms80_summary.json), [`results/phase4a_3_mnms80/PHASE4A_4A3_MNMS80_REPORT.md`](results/phase4a_3_mnms80/PHASE4A_4A3_MNMS80_REPORT.md).

---

## Scientific Limitations & Honest Boundaries

1. **Acceleration-Dependent Trade-Off (8× vs 12×):** At **8×** on OCMR (`n = 32`), pretrained `PromptMR+` still outperforms our training-free `Harmonic SENSE` in RSS PSNR (`−1.51 dB`, except at 3.0T where Harmonic SENSE leads `+1.07 dB`). Our advantage emerges strongly at **12×** and **3.0T** where learned priors suffer domain/acceleration shift.
2. **Pairwise 2-Slice 20 mm EDV Chord Bias (`Phase 4A.3`):** At `R_total ≈ 27.7×` (20 mm inter-slice gaps), all pairwise 2-slice methods (`linear`, `SVF`, `Metamorphosis`) systematically underestimate LV EDV (`−13 to −14 mL`), causing LV EF MAE to stall near `8.7–8.8 pp` (vs `5.16 pp` Full 1× ceiling). By Jensen's inequality, a chord between two slices of a convex 3D ellipsoid lies strictly inside the curved myocardium.
3. **Complex Phase vs. Magnitude at R8× (`Phase 4A.3`):** `metamorphosis_magnitude` outperformed `gauge_metamorphosis_4d` on `n = 80` (`+0.032 dB` PSNR, `+0.37 pp` Hidden Dice) because residual R8× aliasing phase degrades complex inter-slice blending.
4. **Clinical Downstream Validation:** OCMR functional metrics use automated `nnU-Net 2D` masks; expert manual GT evaluation is performed on M&Ms-1/M&Ms-2 (`n = 80`).

---

## Quickstart & Reproducibility

```bash
git clone https://github.com/stateofdecay23132-coder/CARDIAC_CI_MRI.git
cd CARDIAC_CI_MRI
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt
pip install -e . --no-deps
pytest -q
```

Key entry points:
- **Core solvers:** `src/inr4d/recon/vamp.py` (Complex LLR-GD-FISTA/VAMP), `src/inr4d/recon/harmonic_sense.py` (Gauge-Covariant Harmonic SENSE), `src/inr4d/recon/metamorphosis4d.py` (SVF & VarPro Image Metamorphosis), `src/inr4d/recon/phase4a_temporal.py` (periodic temporal synthesis).
- **Benchmarks & Notebooks:** `scripts/run_phase3bc_cross_vendor_qc.py`, `scripts/run_phase3d_promptmr_and_prospective.py`, `scripts/run_phase4a_4a3.py`, `notebooks/14_colab_phase4a_4d_clinical.ipynb`, `notebooks/14_kaggle_phase4a_4d_clinical.ipynb`.

---

## Roadmap

- [x] **Phase 1–2:** Multi-coil Complex RMT (`LLR-GD-FISTA/VAMP`), OCMR 0.55T / 1.5T / 3.0T benchmark.
- [x] **Phase 3B–3C:** Zero-shot 4-vendor clinical validation (`n = 80` M&Ms) & non-circular DeLong physics QC.
- [x] **Phase 3D–3H:** PromptMR+ showdown & **Gauge-Covariant Harmonic SENSE** (`+1.42 dB` at 12×, `9/9` at 3.0T).
- [x] **Phase 4A.1–4A.3:** Continuous temporal synthesis & 4D Physical Image Metamorphosis (`n = 80` M&Ms).
- [ ] **Phase 4A.4 (Next):** **Zero-Shot Per-Scan 4D INR** $\mathcal{H}(x, y, z, \tau)$ fitted globally across all observed slices & phases simultaneously to overcome the 20 mm pairwise chord-bias ceiling without requiring external training datasets.
- [ ] **Manuscript:** IEEE TMI submission package & reproducible artifact release.

<details>
<summary><b>Archive: Early v1.0 / v2.0 ACDC Milestones (Course Project Origins)</b></summary>

Originally started as a Beihang University Group 4 course project (`v1.0` per-patient SIREN on ACDC → `v2.0` 4× Gavish–Donoho POCS + 4D INR fusion on 15 ACDC & 32 M&Ms cases). Historical dashboards and reports remain archived in `results/clinical/e2e_4x_100patients/CLINICAL_E2E.md`, and exploratory branches are preserved under `archive/*` Git tags (`pilot-4a3-02a1c30`, `archive/chatgpt-phase4a3-chain`, `archive/chatgpt-phase4a3-amp-refit`, `archive/phase3i-sure-harmonic`, `archive/phase4a3-foundation-audit`).

</details>
