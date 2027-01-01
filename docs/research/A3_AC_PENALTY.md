# A3 technical note · When does the DC/AC control penalize the pilot more?

R27 / R29 · Post hoc derivation · AI-assisted · 1 January 2027

The global ordering of the two **spatial AC penalties** on a given pilot can reverse under the smoothing used in Phase 3H. The [trace difference](#trace-ordering-and-directional-selectivity) has a fixed sign. The following identity isolates the term that Jensen's inequality leaves out. It evaluates both quadratic forms at one common pilot. It says nothing by itself about the ordering of reconstruction errors after the solve.

[H implementation](../../src/inr4d/recon/harmonic_sense.py) · [D implementation](../../scripts/audit_harmonic_dcac_budget.py) · [Numerical checks](a3_penalty.py) · [Regression tests](../../tests/test_a3_penalty.py)

## Setup

Write $z$ for the unitary temporal DFT of the complex pilot and $v>0$ for the common noise variance parameter. Let $\mathcal E$ include the active forward edges in either spatial direction. The periodic grid and optional restriction to edges touching the temporal union of masks are the same as in A3. On an edge $e=(i,j)$, use $u_e=s_i^*s_j/\max(|s_i^*s_j|,10^{-8})$. Edges with $|s_i^*s_j|<10^{-8}$ are excluded from the sum **after** pooling.

For the $K=T-1$ nonzero frequencies define

$$
q_{ek}=|z_{ik}-u_e z_{jk}|^2,\quad
X_{ek}=\frac{q_{ek}+q_{e,T-k}}{2},\quad
L_{ek}=(G X_{\cdot k})_e,\quad
m_e=K^{-1}\sum_{k=1}^{K} L_{ek}.
$$

$G$ is a spatial Gaussian with standard deviation 1.25 pixels, applied independently to each direction and frequency with periodic boundaries. Pair averaging leaves the weighted energy invariant because H and D assign equal weights to $k$ and $T-k$. The Nyquist bin counts once. This step requires no conjugate symmetry in $z$.

The D implementation computes $m_e$ in the time domain. Removing the temporal mean, summing the squared transported differences, dividing by $K$, and applying $G$ gives the same value by Parseval and linearity. With $f(a)=v/(v+a)$, the two AC energies at the pilot are

$$
E_D=\tfrac13\sum_{e,k} f(m_e)X_{ek},\qquad
E_H=\tfrac13\sum_{e,k} f(L_{ek})X_{ek}.
$$

The common factor $1/3$ is the AC normalization in both implementations. The DC and temporal terms coincide for the two methods and cancel on a common argument.

## Exact sign and a sufficient condition

Subtracting the rational weights gives the identity

$$
E_D-E_H
=\sum_{e,k}\frac{v(L_{ek}-m_e)X_{ek}}{3(v+m_e)(v+L_{ek})}
=\sum_e\frac{Kv}{3(v+m_e)}
\operatorname{Cov}_k\!\left(L_{ek},\frac{X_{ek}}{v+L_{ek}}\right),
$$

where the covariance uses divisor $K$. Thus the ordering is determined by alignment of local pooled power with the normalized power on the evaluated edges.

To separate spectral variation from spatial pooling, add and subtract $L_{ek}$ in the numerator in place of $X_{ek}$. The part containing $L_{ek}$ is the Jensen gap of $g(a)=va/(v+a)$, which is concave. Using $\sum_k(L_{ek}-m_e)=0$ gives

$$
E_D-E_H=J+R,\qquad
J=\sum_{e,k}\frac{v^2(L_{ek}-m_e)^2}{3(v+m_e)^2(v+L_{ek})}\ge 0,
$$

$$
R=\sum_{e,k}\frac{v(L_{ek}-m_e)(X_{ek}-L_{ek})}{3(v+m_e)(v+L_{ek})}.
$$

Without spatial pooling $R=0$. With pooling its sign is unrestricted. Since the deviations $L_{ek}-m_e$ sum to zero, subtracting any edgewise constant times $(v+L_{ek})$ from $X_{ek}-L_{ek}$ leaves $R$ unchanged. The least-squares choice below minimizes the resulting bound.

$$
\theta_e=\frac{\sum_k(X_{ek}-L_{ek})}{K(v+m_e)},\qquad
M=\sum_{e,k}\frac{[X_{ek}-L_{ek}-\theta_e(v+L_{ek})]^2}{3(v+L_{ek})}.
$$

Cauchy–Schwarz yields $|R|\le\sqrt{JM}$ and hence $E_D-E_H\ge J-\sqrt{JM}$. If $J>M$, then $E_D>E_H$. If $J=0$, the energies are equal. The bound may be loose. The covariance expression remains exact in either case.

## A global counterexample on a positive real cine

Take one unit coil, $v=1$, a $4\times4$ spatial grid and four frames. Replicate each row across all four columns. Set $z_0=(50,50,50,50)$, $z_1=z_3=(0,20,0,0)$ and $z_2=(0,5,0,5)$. The unitary inverse DFT gives a real pilot with all values between 7.5 and 47.5. Horizontal differences vanish. The vertical powers for frequencies 1 and 3 are $(400,400,0,0)$ and the power for frequency 2 is 25 everywhere.

For the implemented Gaussian of radius 5, the period-four frequency response is

$$
\lambda=\frac{1-2e^{-32/25}+2e^{-128/25}}{1+2\sum_{j=1}^5 e^{-8j^2/25}},
\qquad 0.14549<\lambda<0.14550.
$$

Set $L_\pm=200(1\pm\lambda)$ and $m_\pm=(2L_\pm+25)/3$. There are eight edges of each type. Therefore

$$
E_D=\frac{8}{3}\left(\frac{825}{1+m_+}+\frac{25}{1+m_-}\right),\qquad
E_H=\frac{8}{3}\left(\frac{800}{1+L_+}+\frac{50}{26}\right).
$$

The interval above gives $E_D-E_H<-0.2839$. The test encloses each exponential using Taylor polynomials of degrees 47 and 48 in rational arithmetic and evaluates a conservative upper bound term by term. It also checks the actual complex64 spatial links in both implementations.

| Spatial pooling | $E_D$ | $E_H$ | $J$ | $R$ | $E_D/E_H$ |
|---|---:|---:|---:|---:|---:|
| None | 15.113872 | 10.448238 | 4.665633 | 0.000000 | 1.446547 |
| Phase 3H | 14.115536 | 14.399569 | 0.145070 | −0.429103 | 0.980275 |

This is a counterexample for the implemented penalty maps on a valid pilot input. It does not establish how frequently such inputs occur after GD-FISTA. In the exploratory [A3 analysis](A3_OCMR_HELD_OUT_RESULTS_RU.md), the observed ratios exceeded one in all 12 valid records at 8×. That empirical observation remains intact. R23 stores the aggregate ratio without the arrays required to separate $J$ and $R$ retrospectively.

Reproduce the example with `python docs/research/a3_penalty.py`. Run `PYTHONPATH=src:. python -m pytest -q tests/test_a3_penalty.py` to compare the identity against both code paths, including odd and even periods, local coil phases, incomplete spatial support and the global sign reversal.

## Trace ordering and directional selectivity

R29 · Post hoc analysis · The statement below concerns the spatial AC matrices with the weights fixed. It holds for a common edge set, including the A3 convention of retaining both endpoints of every selected edge. Both grid dimensions are at least two.

Let $B_{ek}$ denote the row mapping an arbitrary AC coefficient field $w$ to $w_{ik}-u_e w_{jk}$. On active edges $\lVert B_{ek}\rVert_2^2=2$. Define $Q_D$ and $Q_H$ by summing $B_{ek}^* B_{ek}$ with weights $f(m_e)/3$ and $f(L_{ek})/3$, respectively. Thus $E_a=z^*Q_a z$ on the AC part of the pilot.

**Proposition.** In exact arithmetic,

$$
\operatorname{tr}(Q_H-Q_D)=\frac{2J}{v}\ge 0.
$$

Equality holds precisely when the pooled powers are constant across AC bins on every selected active edge. If the pilot has $E_D>E_H$, then $Q_H-Q_D$ has both positive and negative eigenvalues.

**Proof.** The trace difference is $2\sum_{e,k}[f(L_{ek})-f(m_e)]/3$. For each edge the linear term about $m_e$ sums to zero. The exact remaining term is

$$
f(L)-f(m)-f'(m)(L-m)=
\frac{v(L-m)^2}{(v+m)^2(v+L)}.
$$

Summing gives the trace identity above. The equality condition follows term by term. If $E_D>E_H$, the pilot gives a strictly negative quadratic form for $Q_H-Q_D$, so at least one eigenvalue is negative. The nonnegative trace then requires at least one positive eigenvalue. This argument is unaffected by spatial pooling. It makes no assumption about simultaneous diagonalization.

**Interpretation.** For an independent isotropic probe $w$ with $\mathbb E[ww^*]=I$ conditional on the frozen matrices, the expected difference of penalties H minus D equals the trace difference. The realized pilot can have the opposite sign. Where this occurs, reducing all D weights by a common factor cannot reproduce H. If both traces and $E_D$ are positive,

$$
\frac{E_H/\operatorname{tr}(Q_H)}{E_D/\operatorname{tr}(Q_D)}
\le \frac{E_H}{E_D}.
$$

The comparison concerns how the two graphs distribute their penalty across directions. The trace does not measure the effective degrees of freedom of the inverse problem. The actual post-pilot errors are correlated with the fitted weights.

### Two-by-two example

On a $2\times2$ periodic grid with one unit coil, $v=1$ and four phases, set $z_0=4$, $z_2=0$, and $z_1=z_3=(-1)^i\sqrt{3}/2$ for row $i=0,1$. The inverse DFT is real and positive. All vertical edges have AC powers $(3,0,3)$. Spatial pooling preserves them. The vertical D weights are $1/9$ in all bins and the H weights are $(1/12,1/3,1/12)$. Horizontal weights coincide. We obtain

$$
E_D=8/3,\quad E_H=2,\quad
\operatorname{tr}(Q_H-Q_D)=4/3,\quad
\lambda_{\min}(Q_H-Q_D)=-1/9,\quad
\lambda_{\max}(Q_H-Q_D)=8/9.
$$

Each vertical two-node Laplacian has a nonzero eigenvalue equal to four times its forward weight because both periodic forward edges occur. The test assembles all columns from the implemented D and H operators. The shared temporal term cancels. The four-by-four example above gives $E_D<E_H$ while still satisfying the same trace inequality.

### What can be checked in A3

Each valid record has a reported $r=E_D/\max(E_H,10^{-20})>1$ at both accelerations. The table shows $1/r$ computed separately per record and then aggregated. These ratios are upper bounds for the corresponding trace-normalized pilot ratio under the exact model. In particular, $1/\operatorname{mean}(r)$ is a different statistic.

<!-- A3 trace -->
| Acceleration | Valid records | Minimum reciprocal | Mean reciprocal | Maximum reciprocal |
|---|---:|---:|---:|---:|
| 8× | 12 | 0.68356 | 0.77256 | 0.90967 |
| 12× | 12 | 0.62770 | 0.72760 | 0.90361 |

The [checker](check_a3_final.py) reads these numerical ratios from the archived diagnostics. R23 and R24 do not store both graph matrices. The trace and eigenvalues for each real scan have therefore not been remeasured. The exact implication assumes common maps, edge support and arithmetic as above. Separate complex64 and complex128 computations may differ near the overlap cutoff. The proof applies to the selected spatial graph. It gives no PSNR guarantee for PCG or clinical prediction.
