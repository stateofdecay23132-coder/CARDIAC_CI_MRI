# Frequency-dependent spatial regularization for training-free cardiac cine MRI reconstruction

A4 working text · R29 · AI-assisted draft · 1 January 2027

This draft covers a retrospective experiment on additional OCMR records. The [protocol](A3_OCMR_HELD_OUT_PROTOCOL_RU.md) defines the primary analysis. The [complete report](A3_OCMR_12X_RESULTS_RU.md) separates the primary eligibility decision from the exploratory and secondary analyses. The work has no external cohort or expert contours at this stage.

## Research question

Given the same initial reconstruction of a cardiac cine sequence, does adapting each spatial edge penalty to the temporal harmonic improve myocardial reconstruction over a common penalty for all nonconstant modes? We compared two estimators with the same observation model, pilot, phase transport, temporal term and iterative solution budget. A second comparison assessed whether adding spatial information improves upon a temporal-only estimator. A pretrained reconstruction network provided a separate magnitude-image comparison.

## Methods

### Acquisitions and sampling

We identified 15 fully sampled short-axis cine records in OCMR outside the project's documented development and benchmark records. The [manifest](a3_ocmr_cohort.json) includes two records at 0.55 T, seven at 1.5 T and six at 3 T. We used one slice per record, selecting zero-based index $\lfloor N_z/2\rfloor$ for each stack. Participant identifiers were unavailable for assessing dependence across records.

For each record we applied the same deterministic, variable-density Cartesian mask to all coils. The [mask generator](../../src/inr4d/recon/multicoil.py) uses a central band, a staggered outer pattern and a golden shift over cardiac phases. Each retained phase-encoding line contains a full readout. The target accelerations were 8× (primary) and 12× (secondary). These are retrospective VISTA-style masks. The inverse observed fractions ranged from 7.80 to 8.00 and 11.56 to 12.44, respectively. These fractions do not measure examination time.

### Forward model and calibration

Let $x_{it}$ denote the complex image at pixel $i$ and cardiac phase $t$. With time-independent coil maps $S$, a centered unitary spatial Fourier transform $F_s$ and a binary mask $M$, the encoding operator in whitened coil coordinates is

$$
A x=M F_s(Sx), \qquad y=M W y_{\rm raw}.
$$

Here $W$ acts across coils. We estimated the covariance of centered noise samples and shrank it by 2% toward its mean eigenvalue times the identity. We applied its inverse square root after flooring eigenvalues at $10^{-8}$ times the original mean eigenvalue. With a noise prescan we also estimated the post-whitening power on the observed outer readout margins as $\operatorname{median}(|w|^2)/\ln 2$ and divided by its square root when positive above the numerical floor. The formula assumes circular complex Gaussian noise. Signal at the margins may bias the estimate.

The implementation estimates the covariance from the outer readout margins when the prescan is absent or contains fewer than 16 samples per coil. It takes approximately 10% of the readout at each end, with a minimum of four samples per end. We report these fallback results separately. The pilot and refinement use nominal complex noise variance $v=1$ after calibration. We averaged the nonzero k-space samples across phases for each coil, applied a Gaussian low-pass window, and estimated Walsh sensitivities with a $9\times9$ local covariance window and eight power iterations, aligned the phase to a virtual body coil, and normalized the coil vector at each active pixel.

### Local low-rank pilot

We initialized the cine by periodic linear interpolation in time of measured k-space lines followed by sensitivity combination. Lines with no acquired frames remain zero at initialization. We used the [36th iterate](../../scripts/audit_harmonic_dcac_budget.py) of a FISTA-style scheme with the data step $u=z-0.50 A^*(Az-y)$ and [complex singular value shrinkage](../../src/inr4d/recon/stein_gd.py). The cardiac phase axis spans the columns of each patch matrix. At every iteration a seeded cyclic shift precedes partitioning into nonoverlapping $12\times12$ spatial patches. We used reflection padding, cropped to the original support and reversed the shift.

The shrinker operates on $u/g$ and restores the spatial scale $g$ after denoising. This relative noise map comes from six complex Gaussian pseudo-replicas, each reconstructed with five conjugate gradient iterations and a ridge of 0.05. A $5\times5$ average, normalization to unit root-mean-square and clipping to $[0.4,2.5]$ complete the estimate. The probes and patch shifts use seed zero.

For singular value $s$, set $m=144$, $\beta=T/m$, $\tau=\sqrt{m v_{\rm eff}}$, $a=s/\tau$ and $v_{\rm eff}=v\sqrt{\max(\operatorname{mean}(M),0.05)}$. The implemented shrinker retains modes above $1.001(1+\sqrt{\beta})$ in normalized units and maps them to

$$
\eta(s)=\tau\frac{\sqrt{(a^2-1-\beta)^2-4\beta}}{a}.
$$

Other modes map to zero. The effective variance is an algorithm setting. The pilot residuals need not be independent Gaussian entries. The refinement uses the resulting pilot $p$ without fitting any parameters to reference images. The 72-iteration control uses the same trajectory. A3 does not use a Stein divergence estimate or an Onsager correction.

### Harmonic SENSE refinement

Write $F_t$ for the unitary temporal DFT, $z=F_t x$ and $q=F_t p$. We retain every complex Fourier mode. Each forward edge $e=(i,j)$ on the periodic spatial grid connects nearest neighbors in one of the two coordinate directions. With $s_i$ the coil vector, define

$$
c_e=s_i^*s_j,\qquad
u_e=\frac{c_e}{\max(|c_e|,10^{-8})},\qquad
B_e z_k=z_{ik}-u_e z_{jk}.
$$

For each direction we apply a periodic spatial Gaussian $G$ with standard deviation 1.25 pixels independently to each frequency. Define the pooled pilot power and dynamic image power as

$$
L_{ek}=G\left[\frac{|B_e q_k|^2+|B_e q_{(-k)\bmod T}|^2}{2}\right],
\qquad
P_i=G\left[T^{-1}\sum_t |p_{it}-\bar p_i|^2\right].
$$

We pair opposite frequencies only when estimating power. The paired coefficients need not be complex conjugates. With $n_0=2$, $n_k=3$ for $k\ne 0$, set

$$
w_{ek}=\frac{\mathbf{1}_{|c_e|\ge10^{-8}}}{n_k}\frac{v}{v+L_{ek}},
\qquad
b_{ik}=\frac{v(T^2-1)}{12T(P_i+v/T)n_k}\,4\sin^2(\pi k/T).
$$

The active-edge indicator is applied **after** spatial pooling. The cyclic temporal difference has eigenvalues $4\sin^2(\pi k/T)$. The factor $(T^2-1)/(12T)$ is the trace of the cycle Laplacian pseudoinverse divided by the number of phases.

The [refinement](../../src/inr4d/recon/harmonic_sense.py) freezes these weights and approximately minimizes

$$
\|A F_t^*z-y\|_2^2+
\sum_{i,k} b_{ik}|z_{ik}|^2+
\sum_{e,k} w_{ek}|B_e z_k|^2 .
$$

The prior matrix $Q$ is positive semidefinite. The normal equations have a unique solution if and only if $\ker(A F_t^*)\cap\ker Q=\{0\}$. A time-varying sampling mask generally couples temporal frequencies in the data term. We solve the coupled system by preconditioned conjugate gradients initialized at $q$. The diagonal preconditioner uses $\operatorname{diag}Q+\operatorname{mean}(M)\sum_c |S_c|^2$, floored at $10^{-10}$ before inversion. We capped the solve at 28 steps, with early termination if the squared preconditioned residual norm fell to $10^{-12}$ of its initial value. All logged solves on the full retrospective mask in A3 used 28 steps.

For static unit phases $d_i$, replacing $s_i$ by $\overline{d_i}s_i$ and $p_i$ by $d_i p_i$ maps $u_e$ to $d_i\overline{d_j}u_e$. Each transported difference acquires only $d_i$, leaving the frozen powers invariant. With $z_i$ rephased by $d_i$ the predicted coil data are unchanged. This conditional covariance describes the refinement for a correspondingly transformed pilot and fixed active-edge decisions.

### Matched controls and the sign of the spatial penalty

The DC/AC control D calculates the spatial weight in the image domain. It uses $T|\bar p_i-u_e\bar p_j|^2$ for the DC power before smoothing. Its AC power is the sum of squared transported differences of the mean-subtracted pilot across phases, divided by $T-1$. Parseval's identity gives $m_e=(T-1)^{-1}\sum_{k\ne 0}L_{ek}$ after pooling. D therefore replaces each AC value $L_{ek}$ by $m_e$ with the same temporal term and DC weights as H.

For the temporal-only control QT we set the spatial coefficients to zero and used the unaveraged temporal penalty $3b_{ik}$ for nonzero modes. Separate deletion experiments retained the normalization of H and set either the spatial or temporal term to zero. These comparisons test removing one component at a time. The F36 starting image does not represent a solve with both regularizers removed.

A [post hoc derivation](A3_AC_PENALTY.md#trace-ordering-and-directional-selectivity) distinguishes two questions about strength. For fixed weights, let $Q_H$ and $Q_D$ here denote only the spatial AC parts on a common active edge set. The trace difference in exact arithmetic is

$$
\operatorname{tr}(Q_H-Q_D)=
\frac{2}{3}\sum_{e,k\ne0}
\frac{v(L_{ek}-m_e)^2}{(v+m_e)^2(v+L_{ek})}\ge0.
$$

Indeed each active incidence row has squared norm two. The linear terms in the expansion of $v/(v+L_{ek})$ about $m_e$ sum to zero on each edge. If the pilot gives a smaller spatial AC penalty under H, the difference matrix then has both a negative and a positive eigenvalue. This is a statement about directional weighting. The resulting reconstruction error also depends on sampling, noise and the finite solve. The stored pilot energies allow us to check their ordering, while direct estimation of the per-record trace would require the original weights.

### Reconstruction metrics and controls for information leakage

The [evaluation runner](../../scripts/run_phase_a3_ocmr_validation.py) passed only observed samples and their calibration to the reconstruction methods. For a separate prediction check (valK), it withheld complete observed phase histories of selected outer phase-encoding lines before recomputing whitening, maps, pilot and weights. The selection rule sampled lines more than six indices from center with probability 0.10 and seed 123, choosing the first eligible line if necessary. The residual is the norm of the prediction error on withheld measurements divided by their norm in the training calibration. It evaluates prediction within a scan.

For scoring we whitened the fully sampled measurements with the operator fitted to the observations for that acceleration. The SENSE magnitude reference used Walsh maps estimated from these full measurements. The complex reference projected all coil images onto the observed maps to retain a common phase convention. Myocardial PSNR used the full reference's 99.5th percentile as peak and the mean squared error inside a frame-specific myocardial mask. The dynamic complex metric subtracted the temporal mean of the complex error at each pixel before restricting it to that mask. The high-frequency error norm used the relative error of spatial Laplacian-of-Gaussian responses ($\sigma=1.5$ pixels), evaluated on the full frame before masking.

To decompose complex error into disjoint temporal bands we fixed the spatial support to the union of reference myocardial masks across phases. For each record we summed squared Fourier errors for DC, $|k|=1$ through 3 and $|k|\ge4$, counting the even-length Nyquist bin once. We expressed the reduction in each band relative to D's **total** error on that support. These contributions add to the relative reduction in squared error. The union includes some nonmyocardial tissue at individual phases. The high-frequency band may include genuine motion.

The pretrained [PromptMR+ comparator](../../src/inr4d/models/promptmr_plus.py) used CMRxRecon2024 weights, the same observed whitened data, periodic five-frame windows, aligned masks and the centered calibration region shared by each window. Its output was magnitude only. Comparisons with this network used the common root-sum-of-squares (RSS) reference and downstream segmentations. The myocardial RSS of a physics reconstruction was computed from the predicted coil images. The general heart region used its magnitude under unit-normalized sensitivities. No expected noise floor was added. The comparison concerns this particular checkpoint and sampling distribution.

### Automated segmentation and statistical analysis

A frozen ACDC nnU-Net generated reference masks from fully measured RSS with a separate full-data calibration. Reconstruction did not use these masks. We required at least 20 myocardial pixels summed over phases and nonzero reference left ventricular (LV) areas at end-diastole and end-systole. Records failing this check remained eligible for general heart-region analysis. Mask validity was reassessed at each acceleration. The archive supports comparison of validity and union area but does not store a segmentation digest.

The [segmentation evaluator](../../scripts/run_phase3a_ocmr_downstream.py) compared predictions against the reference labels at reference end-diastole and end-systole. It skipped a structure in a phase when the reference contained fewer than 20 pixels of that class. A nonfinite 95th-percentile Hausdorff distance (HD95) incurred a fixed 50 mm penalty. Distances were averaged over eligible phases per class and then over the available LV and myocardial classes. We computed LV fractional area change (FAC) as $100(A_{\max}-A_{\min})/A_{\max}$ using automatic extrema per sequence, with the implementation's small-area guards. The absolute difference from reference FAC was expressed in percentage points. A supplementary calculation used the reference phases for both sequences. These single-slice measures quantify consistency with automatic segmentations. Volumetric ejection fraction and expert contour accuracy were outside this experiment.

We used paired differences per record with percentile intervals of the mean from 10,000 paired bootstrap draws (seed 2026). The prespecified primary analysis at 8× required a noise prescan and at least ten valid records. It required a mean myocardial SENSE PSNR advantage of at least 0.30 dB over D, a positive lower 95% bound, mean differences at most +0.005 in HFEN and valK, a positive dynamic complex PSNR difference and positive mean PSNR differences against F72 and QT. The available prescan sample fell below the minimum. The pooled, fallback, acceleration-shift and case-deletion analyses are exploratory. The secondary acceleration reuses the same records. Intervals have no multiplicity adjustment and cannot account for unobserved participant clustering.

## Interpretation for the manuscript

On the 12 records with usable pseudo-labels, the average myocardial SENSE PSNR differences H minus D were +0.918 dB at 8× and +1.121 dB at 12×. The corresponding differences against the initial GD-FISTA estimate were +0.872 and +0.901 dB. Against QT the estimates were smaller, +0.289 and +0.342 dB. Mean myocardial HFEN was slightly higher than QT at 8×. Both dynamic bands showed lower complex error for H than D on all 12 records at each acceleration.

At 12×, H exceeded PromptMR+ in myocardial RSS PSNR on nine of 12 records (mean +2.092 dB). QT alone exceeded PromptMR+ by 1.756 dB on average. Absolute automated FAC error was higher for H on ten records. One influential record reversed the sign of the mean FAC contrast. The complete analysis retains it and reports every single-record deletion. The six prescan records with usable masks leave the primary analysis inconclusive.

[Source tables and sensitivity analysis](A3_OCMR_12X_RESULTS_RU.md) · [Earlier work and scope of novelty](PRIOR_ART_RU.md) · [Requirements for an independent source](EXTERNAL_DATA_RU.md)

Before submission, verify the bibliography against primary sources, document dataset permissions and the institutional ethics determination, and agree on the external protocol before opening new test results. The present draft makes no priority, clinical superiority or cross-center generalization claim.
