# covcheck

**In plain English:** A covariance matrix measures how multiple variables—like stock returns or sensor readings—move together, and it sits at the core of portfolio optimization, risk modeling, and dimensionality reduction. When you have many variables relative to the number of observations, the raw sample covariance is noisy and unstable, so practitioners rely on "shrinkage" estimators in libraries like `scikit-learn` and `statsmodels` to clean it up. Because those estimators involve tricky ratios and matrix projections, edge cases like whitened inputs, heavy-tailed data, or extreme scales can quietly produce invalid or distorted matrices without raising a warning.

`covcheck` builds exact arbitrary-precision rational references and independent spectral estimators to audit Python covariance libraries (`scikit-learn`, `statsmodels`, `scipy`, `numpy`) across both ordinary and stress regimes:
- **Accurate on standard data, broken on whitened inputs:** On well-scaled, non-isotropic data, `scikit-learn`'s `empirical_covariance`, `ledoit_wolf`, `ShrunkCovariance`, and `oas` match exact rational references to within $10^{-15}$. Yet on ordinary PCA-whitened Gaussian data ($S = I_{10}$), `sklearn.covariance.oas` returns negative shrinkage ($\sim -10^{15}$) in **39.0%** of trials and an invalid non-PSD matrix (`min_eig < 0`) in **29.5%** of trials with zero warnings.
- **Silent scale and formula traps:** At extreme small scales (`1e-100`), `ledoit_wolf` silently collapses to zero shrinkage; omitting `-2/p` from Chen et al. (2010) Eq. 23 inflates `oas` shrinkage by **+69.9%** at $p = 2$, making it worse than raw sample covariance; and `statsmodels.cov_nearest` produces ~**500×** larger Frobenius distortion than exact Higham projection on heteroskedastic matrices.
- **Heavy tails and factor spikes:** Under Student-$t_3$ tails, `ledoit_wolf` tracks the oracle (**86.3%** vs. **12.0%** PRIAL for `oas`), while analytical nonlinear shrinkage (Ledoit & Wolf, 2020) preserves multi-factor spikes and outperforms linear shrinkage on minimum-variance portfolio risk.

<details>
<summary>Key terms (plain English)</summary>

- **Covariance matrix:** A square table recording each variable's variance along the diagonal and how every pair of variables moves together off the diagonal.
- **Positive semi-definite (PSD):** A mathematical requirement for any valid covariance matrix ensuring that no portfolio or linear combination of variables can have a negative variance (i.e., all eigenvalues are $\ge 0$).
- **Shrinkage (Ledoit-Wolf / OAS):** Blending a noisy sample covariance matrix toward a simpler target (like a scaled identity matrix) to reduce estimation error when there are many variables.
- **PCA-whitened data:** Data transformed so that all variables are uncorrelated and have unit variance—meaning the exact sample covariance is the identity matrix.
- **Eigenvalue spectrum & condition number ($\kappa$):** The spread of variances along a dataset's principal directions; a large condition number means some directions have vastly more variance than others, making matrix inversions numerically fragile.
- **Global Minimum Variance (GMV) portfolio:** The asset weights that minimize total portfolio variance given a covariance estimate—a standard downstream test of covariance quality.

</details>

---

## Technical Overview

> Numbers reported by statistical software and ML libraries are rarely checked against an exact or independent reference. `covcheck` builds arbitrary-precision rational (`fractions.Fraction`) references and independent spectral estimators, audits Python covariance libraries across normal and adversarial regimes, measures every gap with bootstrap confidence intervals, and reports null/accurate results alongside real defects.

## What This Project Audits

- **Exact rational (`fractions.Fraction`) references** ([`src/covcheck/exact.py`](src/covcheck/exact.py)):
  - Sample covariance (`ddof=0` and `ddof=1`), linear shrinkage, Ledoit-Wolf (2004) (`lw2004` and `ddof=1` variants), Oracle Approximating Shrinkage (Chen et al., 2010 Eq. 23 vs `scikit-learn`'s omitted-$2/p$ variant), finite-sample oracle linear shrinkage, exact Marchenko-Pastur bulk averaging, and exact Global Minimum Variance (GMV) portfolio weights and out-of-sample risk ratio $\sqrt{w^T \Sigma w / w^{*T} \Sigma w^*}$.
- **Independent spectral & hardened estimators** ([`src/covcheck/estimators.py`](src/covcheck/estimators.py)):
  - Analytical nonlinear shrinkage (Ledoit & Wolf, 2020) with exact Laurent-series Epanechnikov Hilbert transform (eliminating float64 catastrophic cancellation at $\kappa \ge 10^6$) and PAVA isotonic enforcement.
  - Iterative correlation-space Marchenko-Pastur eigenvalue clipping.
  - Scale-invariant, cancellation-safe Ledoit-Wolf and Chen (2010) Eq. (23) OAS.
  - Exact Higham (1988) Frobenius nearest-PSD projection.
- **Audited libraries**: `scikit-learn` (`EmpiricalCovariance`, `LedoitWolf`, `OAS`, `ShrunkCovariance`, `MinCovDet`), `statsmodels` (`cov_nearest`), `scipy`, and `numpy`.

## Key Findings Summary

See [`REPORT.md`](REPORT.md) for the complete deterministic tables, 95% bootstrap confidence intervals, and methodology.

- **Verified accurate (null findings)**: On well-scaled, non-isotropic matrices (including $p > n$), `scikit-learn`'s `empirical_covariance`, `ledoit_wolf`, `ShrunkCovariance`, and `oas` (against its documented omitted-$2/p$ formula) agree with exact `fractions.Fraction` references to within $10^{-15}$.
- **Critical bug in `sklearn.covariance.oas` on PCA-whitened inputs**: On ordinary SVD-whitened Gaussian data ($S = I_{10}$), `oas` returns negative shrinkage ($\sim -10^{15}$) in 39.0% of trials and an indefinite non-PSD covariance matrix (`min_eig < 0`) in 29.5% of trials with zero warnings (see minimal reproducer below and [`audit_oas_whitened_explosion`](src/covcheck/audit.py#L185-L249)).
- **Silent underflow & overflow at extreme scales**: At `1e-100` (normal float64 covariance entries `~1e-200`), `sklearn.covariance.ledoit_wolf` silently collapses to `shrinkage = 0.0`; at `1e80` and `1e100`, both `ledoit_wolf` and `oas` raise `OverflowError`.
- **Small-$p$ OAS formula divergence**: Omitting `-2/p` from Chen et al. (2010) Eq. (23) inflates shrinkage by `+69.9%` at $p=2$ and costs `+11.18%` Frobenius PRIAL (`n=20, p=2`), turning OAS worse than sample covariance.
- **Heavy-tail elliptical breakdown**: Under Student-$t_5$ and $t_3$ (same population $\Sigma$), `sklearn` OAS fails to increase shrinkage (in fact *decreases* it), while Ledoit-Wolf tracks the finite-sample oracle (`86.3%` vs `12.0%` PRIAL under $t_3$). Analytical nonlinear shrinkage (LW 2020) also loses Frobenius gain under $t_3$ because Marchenko-Pastur assumes finite fourth moments.
- **`statsmodels.cov_nearest` distortion**: Projecting in correlation space produces ~500x larger Frobenius distortion than exact Higham (1988) projection on heteroskedastic matrices ($\text{var ratio } 10^6$), and crashes with `LinAlgError` on zero-variance columns.
- **Spiked & ill-conditioned spectra**: On multi-factor spikes and $\kappa = 10^4\text{--}10^8$ spectra, analytical nonlinear shrinkage preserves factor spikes and dominates GMV portfolio risk, whereas linear shrinkage severely inflates GMV risk by pulling up the smallest eigenvalues.

## Minimal Reproducer (`sklearn.covariance.oas` on PCA-Whitened Data)

The following self-contained snippet reproduces the worst case from [`src/covcheck/audit.py`](src/covcheck/audit.py#L185-L249) (seed `10113`, exact sample covariance $S = I_{10}$):

```python
import math
import numpy as np
from sklearn.covariance import oas

rng = np.random.default_rng(10113)
x = rng.standard_normal((50, 10))
xc = x - x.mean(axis=0, keepdims=True)
u, _, _ = np.linalg.svd(xc, full_matrices=False)
x_white = u * math.sqrt(50)  # Exact sample covariance (ddof=0) is I_10

cov, alpha = oas(x_white)
eigs = np.linalg.eigvalsh(0.5 * (cov + cov.T))
print(f"shrinkage={alpha:.3e}, min_eig={eigs[0]:.4f}, max_eig={eigs[-1]:.4f}")
# On scikit-learn 1.10.0 / numpy 2.5.5:
# shrinkage=-1.554e+15, min_eig=-2.6669, max_eig=3.1819
```

Run the full 200-trial audit (along with exact rational references and edge cases) via `uv run covcheck verify`.

## Quickstart & Reproducibility

Requires Python 3.12 and `uv` (uses prebuilt wheels only):

```bash
uv sync --no-build --python 3.12.10
uv run covcheck verify
uv run covcheck study --replicates 500 --n-boot 2000 --seed 202600
uv run covcheck report
uv run pytest
```

Lint and type checks:

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src tests
```

Every number in [`REPORT.md`](REPORT.md) is generated deterministically from `results/*.json` and verified by [`tests/test_report_numbers.py`](tests/test_report_numbers.py).

## Scope & Limitations

- **Pinned library versions**: Persisted audit and study results in `results/*.json` and [`REPORT.md`](REPORT.md) reflect `scikit-learn==1.10.0`, `statsmodels==0.15.0`, `scipy==1.18.1`, and `numpy==2.5.5` on Python `3.12.10` (recorded in [`results/metadata.json`](results/metadata.json)). Floating-point rounding outcomes on near-singular inputs (such as the OAS whitened-matrix sign of `alpha - mu**2 / p`) can vary slightly across BLAS/LAPACK builds.
- **Synthetic DGPs**: The five-panel Monte Carlo study evaluates controlled synthetic models (AR(1) Toeplitz, spiked factor models, rotated geometric ill-conditioned spectra, Gaussian / Student-$t_\nu$ / 10%-contaminated Gaussian) rather than empirical financial or genomic datasets.
- **Reference precision**: Linear shrinkage, OAS, sample covariance, MP bulk averaging, and GMV risk ratios are audited against arbitrary-precision `fractions.Fraction` arithmetic; analytical nonlinear shrinkage (Ledoit & Wolf, 2020) is implemented in `float64` with Laurent-series stabilization rather than multi-precision eigensolvers.

## License

MIT — see [`LICENSE`](LICENSE).
