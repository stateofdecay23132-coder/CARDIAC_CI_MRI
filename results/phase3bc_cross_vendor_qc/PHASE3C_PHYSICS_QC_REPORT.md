# Phase 3C: Lean Non-Circular Zero-Label Physics QC Audit (Single-Solver, Exact DeLong Tests)

- **Strictly Single-Solver Protocol:** Evaluated exclusively within ONE deployed reconstructor (`LLR-GD-FISTA (Ours)`), separately at each acceleration factor (**ZERO Zero-Filled pooling**, **ZERO mass-conservation optimization**).
- **3 Orthogonal Zero-Label Signals:** Periodic 2nd-diff MYO roughness (`r_myo`), dilated foreground predictive entropy (`fg_entropy`), and multi-coil k-space DC residual (`dc_residual`).
- **Leakage-Free Validation:** Nested Stratified 5-Fold CV (standardization & L2 regularization strictly inside training folds) + Exact DeLong AUROC [95% CI], paired DeLong z-tests, AUPRC, Sens@95%/90%Spec, PPV/NPV, and ECE calibration.

## Regime: `R4x_snr20` (`LLR-GD-FISTA (Ours)`, `n = 80`)

### Failure Event: |ΔLV EF| > 5.0 pp (Primary) — `36/80 (45.0%)`

| QC Signal / Model | DeLong AUROC [95% CI] | AUPRC | Sens@95%Spec (PPV / NPV) | Sens@90%Spec | Spearman ρ (p) | Paired DeLong p vs 3-Sig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Periodic MYO Roughness R_MYO | 0.557 [0.425, 0.689] | 0.567 | 0.11 (1.00/0.58) | 0.19 | +0.122 (2.82e-01) | 0.1725 |
| Foreground Predictive Entropy | 0.550 [0.420, 0.680] | 0.551 | 0.11 (0.67/0.57) | 0.19 | -0.042 (7.09e-01) | 0.2358 |
| k-Space DC Residual | 0.523 [0.393, 0.654] | 0.498 | 0.06 (0.67/0.56) | 0.08 | -0.007 (9.48e-01) | 0.6624 |
| Raw MYO Mass CV% (ablation) | 0.520 [0.391, 0.649] | 0.511 | 0.08 (1.00/0.57) | 0.11 | -0.003 (9.77e-01) | 0.6883 |
| **3-Signal Physics+Entropy (Equal-Weight OOF Z-Score)** | **0.559** [0.428, 0.689] | **0.572** | 0.17 (0.75/0.58) | 0.17 | +0.039 (7.34e-01) | vs Ent: 0.8526 |
| **3-Signal Physics+Entropy (Nested 5-Fold CV Logistic)** | **0.486** [0.354, 0.619] | **0.453** | 0.08 (0.50/0.55) | 0.19 | ECE=0.032 | Reference |

> Mean standardized logistic weights across 5 folds: `{'r_myo': 0.161, 'fg_entropy': 0.1274, 'dc_residual': 0.1091}` | Equal-weight z-score AUROC: `0.559`.

### Failure Event: |ΔLV EF| > 10.0 pp (Severe) — `5/80 (6.2%)`

| QC Signal / Model | DeLong AUROC [95% CI] | AUPRC | Sens@95%Spec (PPV / NPV) | Sens@90%Spec | Spearman ρ (p) | Paired DeLong p vs 3-Sig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Periodic MYO Roughness R_MYO | 0.589 [0.283, 0.895] | 0.125 | 0.20 (0.25/0.95) | 0.20 | +0.122 (2.82e-01) | 0.2129 |
| Foreground Predictive Entropy | 0.253 [0.075, 0.432] | 0.048 | 0.00 (nan/0.94) | 0.00 | -0.042 (7.09e-01) | 0.0001 |
| k-Space DC Residual | 0.248 [0.058, 0.438] | 0.047 | 0.00 (nan/0.94) | 0.00 | -0.007 (9.48e-01) | 0.0000 |
| Raw MYO Mass CV% (ablation) | 0.461 [0.176, 0.747] | 0.071 | 0.00 (nan/0.94) | 0.00 | -0.003 (9.77e-01) | 0.0201 |
| **3-Signal Physics+Entropy (Equal-Weight OOF Z-Score)** | **0.323** [0.023, 0.622] | **0.056** | 0.00 (nan/0.94) | 0.00 | +0.044 (6.97e-01) | vs Ent: 0.4753 |
| **3-Signal Physics+Entropy (Nested 5-Fold CV Logistic)** | **0.805** [0.672, 0.938] | **0.194** | 0.20 (0.33/0.95) | 0.40 | ECE=0.039 | Reference |

> Mean standardized logistic weights across 5 folds: `{'r_myo': 0.6068, 'fg_entropy': -1.6439, 'dc_residual': -1.6525}` | Equal-weight z-score AUROC: `0.323`.

### Failure Event: Mean ED/ES Dice < 0.80 (Anatomical) — `8/80 (10.0%)`

| QC Signal / Model | DeLong AUROC [95% CI] | AUPRC | Sens@95%Spec (PPV / NPV) | Sens@90%Spec | Spearman ρ (p) | Paired DeLong p vs 3-Sig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Periodic MYO Roughness R_MYO | 0.720 [0.488, 0.953] | 0.447 | 0.25 (1.00/0.92) | 0.62 | +0.235 (3.58e-02) | 0.0434 |
| Foreground Predictive Entropy | 0.927 [0.856, 0.998] | 0.634 | 0.38 (0.75/0.93) | 0.75 | +0.601 (3.69e-09) | 0.1167 |
| k-Space DC Residual | 0.505 [0.281, 0.729] | 0.124 | 0.00 (nan/0.90) | 0.12 | -0.032 (7.78e-01) | 0.0225 |
| Raw MYO Mass CV% (ablation) | 0.726 [0.472, 0.980] | 0.526 | 0.38 (1.00/0.94) | 0.50 | +0.198 (7.88e-02) | 0.0841 |
| **3-Signal Physics+Entropy (Equal-Weight OOF Z-Score)** | **0.915** [0.837, 0.993] | **0.514** | 0.50 (0.57/0.95) | 0.75 | +0.452 (2.58e-05) | vs Ent: 0.5477 |
| **3-Signal Physics+Entropy (Nested 5-Fold CV Logistic)** | **0.873** [0.751, 0.995] | **0.539** | 0.50 (0.67/0.95) | 0.62 | ECE=0.050 | Reference |

> Mean standardized logistic weights across 5 folds: `{'r_myo': 0.2512, 'fg_entropy': 0.8955, 'dc_residual': 0.0612}` | Equal-weight z-score AUROC: `0.915`.

## Regime: `R8x_snr20` (`LLR-GD-FISTA (Ours)`, `n = 80`)

### Failure Event: |ΔLV EF| > 5.0 pp (Primary) — `33/80 (41.2%)`

| QC Signal / Model | DeLong AUROC [95% CI] | AUPRC | Sens@95%Spec (PPV / NPV) | Sens@90%Spec | Spearman ρ (p) | Paired DeLong p vs 3-Sig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Periodic MYO Roughness R_MYO | 0.548 [0.416, 0.680] | 0.464 | 0.00 (nan/0.59) | 0.12 | +0.166 (1.41e-01) | 0.0330 |
| Foreground Predictive Entropy | 0.525 [0.393, 0.658] | 0.476 | 0.09 (0.60/0.60) | 0.15 | +0.122 (2.80e-01) | 0.1123 |
| k-Space DC Residual | 0.511 [0.379, 0.642] | 0.452 | 0.03 (1.00/0.59) | 0.12 | +0.029 (7.96e-01) | 0.1396 |
| Raw MYO Mass CV% (ablation) | 0.484 [0.353, 0.614] | 0.452 | 0.09 (0.60/0.60) | 0.12 | +0.061 (5.88e-01) | 0.3525 |
| **3-Signal Physics+Entropy (Equal-Weight OOF Z-Score)** | **0.556** [0.425, 0.688] | **0.477** | 0.06 (0.67/0.60) | 0.09 | +0.177 (1.15e-01) | vs Ent: 0.5512 |
| **3-Signal Physics+Entropy (Nested 5-Fold CV Logistic)** | **0.398** [0.270, 0.527] | **0.364** | 0.00 (0.00/0.58) | 0.03 | ECE=0.016 | Reference |

> Mean standardized logistic weights across 5 folds: `{'r_myo': 0.0647, 'fg_entropy': 0.048, 'dc_residual': 0.0549}` | Equal-weight z-score AUROC: `0.556`.

### Failure Event: |ΔLV EF| > 10.0 pp (Severe) — `6/80 (7.5%)`

| QC Signal / Model | DeLong AUROC [95% CI] | AUPRC | Sens@95%Spec (PPV / NPV) | Sens@90%Spec | Spearman ρ (p) | Paired DeLong p vs 3-Sig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Periodic MYO Roughness R_MYO | 0.590 [0.377, 0.803] | 0.104 | 0.00 (nan/0.93) | 0.00 | +0.166 (1.41e-01) | 0.7338 |
| Foreground Predictive Entropy | 0.435 [0.229, 0.640] | 0.076 | 0.00 (nan/0.93) | 0.00 | +0.122 (2.80e-01) | 0.6304 |
| k-Space DC Residual | 0.372 [0.138, 0.605] | 0.067 | 0.00 (nan/0.93) | 0.00 | +0.029 (7.96e-01) | 0.4309 |
| Raw MYO Mass CV% (ablation) | 0.466 [0.239, 0.694] | 0.079 | 0.00 (nan/0.93) | 0.00 | +0.061 (5.88e-01) | 0.7148 |
| **3-Signal Physics+Entropy (Equal-Weight OOF Z-Score)** | **0.450** [0.173, 0.728] | **0.084** | 0.00 (nan/0.93) | 0.00 | +0.171 (1.28e-01) | vs Ent: 0.8789 |
| **3-Signal Physics+Entropy (Nested 5-Fold CV Logistic)** | **0.536** [0.290, 0.782] | **0.095** | 0.00 (0.00/0.92) | 0.00 | ECE=0.043 | Reference |

> Mean standardized logistic weights across 5 folds: `{'r_myo': 0.5181, 'fg_entropy': -0.5561, 'dc_residual': -0.6781}` | Equal-weight z-score AUROC: `0.450`.

### Failure Event: Mean ED/ES Dice < 0.80 (Anatomical) — `10/80 (12.5%)`

| QC Signal / Model | DeLong AUROC [95% CI] | AUPRC | Sens@95%Spec (PPV / NPV) | Sens@90%Spec | Spearman ρ (p) | Paired DeLong p vs 3-Sig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Periodic MYO Roughness R_MYO | 0.646 [0.426, 0.865] | 0.349 | 0.20 (0.50/0.89) | 0.40 | +0.298 (7.32e-03) | 0.0290 |
| Foreground Predictive Entropy | 0.919 [0.841, 0.996] | 0.690 | 0.60 (0.67/0.94) | 0.70 | +0.613 (1.50e-09) | 0.5601 |
| k-Space DC Residual | 0.647 [0.450, 0.845] | 0.328 | 0.10 (1.00/0.89) | 0.40 | +0.038 (7.36e-01) | 0.0195 |
| Raw MYO Mass CV% (ablation) | 0.654 [0.415, 0.894] | 0.467 | 0.40 (0.80/0.92) | 0.40 | +0.279 (1.22e-02) | 0.0191 |
| **3-Signal Physics+Entropy (Equal-Weight OOF Z-Score)** | **0.861** [0.731, 0.992] | **0.643** | 0.60 (0.75/0.94) | 0.70 | +0.436 (5.28e-05) | vs Ent: 0.2419 |
| **3-Signal Physics+Entropy (Nested 5-Fold CV Logistic)** | **0.887** [0.762, 1.000] | **0.632** | 0.60 (0.67/0.94) | 0.60 | ECE=0.044 | Reference |

> Mean standardized logistic weights across 5 folds: `{'r_myo': 0.1307, 'fg_entropy': 1.0827, 'dc_residual': 0.516}` | Equal-weight z-score AUROC: `0.861`.

## Targeted M&Ms-2 Congenital Shunt/Regurgitation Ablation (`|SV_LV - SV_RV|` Exclusion Proof)

| Regime | Congenital Shunts (TOF/TR/CIA) n | Non-Shunt n | Mean SV Mismatch (Shunt vs Non-Shunt) | False-Flag Rate at >25% on Accurate Cases (`|ΔEF|≤5pp`) |
| :--- | :---: | :---: | :---: | :---: |
| `R4x_snr20` | 8 | 72 | 0.117 vs 0.192 | **0.0%** (shunt) vs 31.6% (non-shunt) |
| `R8x_snr20` | 8 | 72 | 0.115 vs 0.203 | **0.0%** (shunt) vs 34.1% (non-shunt) |
