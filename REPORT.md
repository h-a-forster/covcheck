# Covariance Matrix Estimator Audit Report

Numbers reported by statistical software and ML libraries are rarely checked against an exact arithmetic reference or audited across non-ideal regimes. This report audits `scikit-learn` (1.10.0), `statsmodels` (0.15.0), `scipy` (1.18.1), and `numpy` (2.5.5) on Python 3.12.10 against arbitrary-precision rational (`fractions.Fraction`) references and independent analytical nonlinear shrinkage (Ledoit & Wolf, 2020) / Marchenko-Pastur eigenvalue clipping.

## Executive Summary

### What Works Accurately (Null / Verified Findings)
- **Well-scaled exact agreement**: Across all 20 well-scaled audit matrices (including rank-deficient $p > n$), `sklearn.covariance.empirical_covariance` (max rel. Frobenius error `2.38e-16`), `numpy.cov(ddof=1)` (`1.99e-16`), `sklearn.covariance.ledoit_wolf` (shrinkage abs. error `3.33e-16`, covariance rel. error `3.27e-16`), `ShrunkCovariance(0.25)` (`1.82e-16`), and `sklearn.covariance.oas` (against its own documented omitted-$2/p$ formula, shrinkage abs. error `5.55e-16`) match exact rational references to machine precision.
- **Gaussian linear shrinkage accuracy**: Under well-conditioned Gaussian data (Panel B, $p=40, n=80$), `sklearn` OAS (`21.4% [20.4, 22.4]`, GMV `1.094 [1.091, 1.096]`) and `sklearn` Ledoit-Wolf (`21.5% [20.4, 22.5]`, GMV `1.095 [1.092, 1.097]`) are statistically tied; in the extreme high-dimensional Gaussian regime ($p/n=3.0$, Panel A), OAS edges ahead on GMV risk (`1.101 [1.097, 1.105]` vs `1.116 [1.111, 1.120]`).

### Verified Bugs, Formula Divergences, and Statistical Failures
1. **CRITICAL BUG — `sklearn.covariance.oas` negative-quadrillion shrinkage and indefinite covariance on PCA-whitened data**: Across 200 PCA-whitened Gaussian matrices ($n=50, p=10$, exact sample covariance $I_{10}$), `sklearn` OAS returns **negative shrinkage** in `78/200` (`39.0%`) trials (worst shrinkage `-1.55e+15`) and produces a **non-PSD indefinite covariance matrix** in `59/200` (`29.5%`) trials (worst minimum eigenvalue `-2.667` instead of `1.000`) with zero warnings. Root cause: naive cancellation in `alpha - mu**2 / p` yields `-O(1e-16)`, `den == 0` misses negative denominators, and `min(num / den, 1.0)` lacks a lower clamp at `0.0`. Our cancellation-safe reference fails `0/200` times.
2. **BUG — Silent zero-shrinkage collapse at `1e-100` and overflow at `1e80`/`1e100`**: At scale `1e-100` (where covariance entries `~1e-200` are normal float64 values and exact scale-invariant shrinkage is `0.1645`), `sklearn.covariance.ledoit_wolf` silently returns shrinkage `0.0000` because fourth-power intermediate products underflow to zero. At scales `1e80` and `1e100`, both `ledoit_wolf` (`error:OverflowError`, `error:OverflowError`) and `oas` (`error:OverflowError`, `error:OverflowError`) crash due to fourth-power overflow.
3. **FORMULA DIVERGENCE — `sklearn` OAS omits `-2/p` from Chen et al. (2010) Eq. (23)**: At $p=2$ ($n=25$), omitting `2/p` inflates shrinkage by `+69.9%` (mean $\hat\rho$ `0.2854` vs exact Chen 2010 `0.1712`, covariance Frobenius gap `6.71%`); at $p=3$ by `+32.5%`; fading to `+0.25%` at $p=50$. In Panel D ($n=20, p=2$), this omission costs `11.18% [8.34, 14.38]` Frobenius PRIAL, turning OAS from `7.83%` (beating sample cov) to `-3.35%` (worse than sample cov).
4. **STATISTICAL FAILURE — Heavy-tail breakdown of OAS and nonlinear LW2020 under Student-$t_5$ and $t_3$**: Under Student-$t_5$ (Panel B, $p=40, n=80$), oracle linear shrinkage rises from `0.209` (Gaussian) to `0.342`; Ledoit-Wolf tracks it (`0.383`, PRIAL `52.7%`), while OAS moves in the wrong direction (`0.188`, PRIAL `24.5%`). Under Student-$t_3$ (infinite 4th moment), oracle shrinkage jumps to `0.409`, Ledoit-Wolf reaches `0.541` (PRIAL `86.3%`, GMV `1.061`), whereas OAS drops to `0.147` (PRIAL `12.0%`) and nonlinear LW2020 loses almost all Frobenius gain (PRIAL `1.2%`) because Marchenko-Pastur theory requires finite fourth moments.
5. **GEOMETRIC DISTORTION — `statsmodels.cov_nearest` on heteroskedastic and constant-column inputs**: Because `cov_nearest` projects in correlation space rather than covariance space, on a heteroskedastic non-PSD matrix with variance ratio `1e6` (smallest eigenvalue `-1.500`), exact Higham (1988) Frobenius projection moves the matrix by `1.500`, whereas `cov_nearest(method='clipped')` moves it by `774.07` (`516.0x` distortion) and `method='nearest'` by `740.08` (`493.4x`). On any covariance matrix with a zero-variance column, `cov_nearest` crashes with `error:LinAlgError`.
6. **STRUCTURED, ILL-CONDITIONED, AND CONTAMINATED REGIMES**: On the 3-factor spiked model (Panel C), nonlinear Ledoit-Wolf (2020) achieves GMV risk ratio `1.039` vs `1.172` for linear Ledoit-Wolf and `1.407` for sample covariance. On severely ill-conditioned spectra ($\kappa=10^8$), nonlinear shrinkage (with Laurent-series Hilbert transform eliminating float64 cancellation) achieves PRIAL `-1.1%`, Stein loss `12.86`, and GMV risk ratio `1.397`, whereas linear shrinkage inflates GMV risk ratio to `42.12`. In Panel E ($p=8, n=80$), `MinCovDet` dominates under 10% gross outliers (PRIAL `99.9%`, Stein `1.96`), but suffers severe efficiency loss on clean Gaussian data (PRIAL `-71.2%`).

## 1. Exact Rational Differential Audit (`fractions.Fraction`)

### 1.1 Well-Scaled Agreement and `ddof=0` vs `ddof=1` Scaling

| Library Estimator | Exact Rational Reference | Max Shrinkage Abs. Err | Max Cov Rel. Frob Err |
| --- | --- | ---: | ---: |
| `sklearn.empirical_covariance` | `exact_sample_covariance(ddof=0)` | — | `2.38e-16` |
| `numpy.cov(ddof=1)` | `exact_sample_covariance(ddof=1)` | — | `1.99e-16` |
| `sklearn.ledoit_wolf` | `exact_ledoit_wolf(lw2004)` | `3.33e-16` | `3.27e-16` |
| `sklearn.ShrunkCovariance(0.25)` | `exact_shrunk_covariance(ddof=0, 1/4)` | — | `1.82e-16` |
| `sklearn.oas` | `exact_oas(variant='sklearn')` | `5.55e-16` | `8.09e-16` |

All `scikit-learn` covariance estimators use `1/n` (`ddof=0`, MLE) scaling even when `assume_centered=False`, diverging from `numpy.cov`/`pandas.DataFrame.cov` (`ddof=1`) by exactly $1/n$ relative to $S_{n-1}$:

| $(n, p)$ | Empirical `ddof=0` vs `ddof=1` Rel. Gap | Exact $1/n$ | LW2004 vs `ddof=1` $|\Delta\hat\alpha|$ | LW2004 vs `ddof=1` Cov Rel. Gap |
| --- | ---: | ---: | ---: | ---: |
| (10, 4) | `0.100000` | `0.100000` | `0.054355` | `0.119804` |
| (15, 6) | `0.066667` | `0.066667` | `0.019176` | `0.079181` |
| (25, 8) | `0.040000` | `0.040000` | `0.013008` | `0.047024` |
| (8, 12) | `0.125000` | `0.125000` | `0.060750` | `0.176806` |

### 1.2 OAS Formula Divergence: Chen et al. (2010) Eq. (23) vs `sklearn` Omitted-$2/p$

Evaluated across 50 Gaussian AR(1) ($\rho=0.75$) replicates per dimension at $n=25$:

| $p$ | Mean $\hat\rho$ (Chen 2010) | Mean $\hat\rho$ (`sklearn`) | Mean Abs. Inflation | Max Abs. Inflation | Mean Rel. Inflation | Mean Cov Rel. Frob Gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | `0.1712` | `0.2854` | `+0.1142` | `0.2597` | `+69.89%` | `6.71%` |
| 3 | `0.1581` | `0.2079` | `+0.0498` | `0.0761` | `+32.48%` | `3.69%` |
| 5 | `0.1793` | `0.2028` | `+0.0236` | `0.0292` | `+13.55%` | `2.00%` |
| 10 | `0.2179` | `0.2274` | `+0.0095` | `0.0104` | `+4.44%` | `0.92%` |
| 20 | `0.2989` | `0.3029` | `+0.0040` | `0.0041` | `+1.36%` | `0.44%` |
| 50 | `0.4630` | `0.4641` | `+0.0012` | `0.0012` | `+0.25%` | `0.16%` |

## 2. Edge-Case and Numerical Pathology Audit

### 2.1 `sklearn` OAS Catastrophic Explosion on PCA-Whitened Data

- **Setup**: 200 random Gaussian matrices ($n=50, p=10$) centered and SVD-whitened ($X_{\text{white}} = U\sqrt{n}$) so exact sample covariance is $I_{10}$.
- **`sklearn.covariance.oas`**: `78/200` (`39.0%`) return negative shrinkage; `59/200` (`29.5%`) return an indefinite matrix (`min_eig < 0`).
- **Worst case (seed `10113`)**: `shrinkage = -1.55e+15`, `min_eig = -2.6669`, `max_eig = 3.1819`, `||Sigma_hat - I||_F = 5.3315`.
- **Controls**: `safe_oas_chen2010` failures: `0/200`; `sklearn.covariance.ledoit_wolf` failures: `0/200`.

### 2.2 Extreme Scale Invariance (`1e-100` to `1e100`)

| Scale | Exact LW $\hat\alpha$ | `sklearn` LW Status / $\hat\alpha$ | `sklearn` OAS Status / $\hat\alpha$ | `safe_lw` $|\Delta\hat\alpha|$ | `safe_oas` $|\Delta\hat\alpha|$ | NLW Rescaled Rel. Err |
| ---: | ---: | --- | --- | ---: | ---: | ---: |
| `1e-100` | `0.1645` | ok (`0.0000`) | ok (`1.0000`) | `2.78e-17` | `8.33e-17` | `1.43e-15` |
| `1e-80` | `0.1645` | ok (`0.1646`) | ok (`0.2495`) | `5.55e-17` | `5.55e-17` | `1.50e-15` |
| `1e-20` | `0.1645` | ok (`0.1645`) | ok (`0.2495`) | `5.55e-17` | `5.55e-17` | `1.27e-15` |
| `1e+00` | `0.1645` | ok (`0.1645`) | ok (`0.2495`) | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `1e+20` | `0.1645` | ok (`0.1645`) | ok (`0.2495`) | `0.00e+00` | `8.33e-17` | `1.15e-15` |
| `1e+80` | `0.1645` | `error:OverflowError` | `error:OverflowError` | `0.00e+00` | `2.78e-17` | `1.20e-15` |
| `1e+100` | `0.1645` | `error:OverflowError` | `error:OverflowError` | `0.00e+00` | `5.55e-17` | `1.41e-15` |

### 2.3 `statsmodels.cov_nearest` vs Exact Higham (1988) Frobenius Projection

| Variance Ratio | Input $\lambda_{\min}$ | Higham Frob Dist | `cov_nearest(clipped)` Dist (Ratio) | `cov_nearest(nearest)` Dist (Ratio) | `nearest` Warnings |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1e+00` | `-0.6861` | `0.6861` | `0.852` (`1.2x`) | `0.849` (`1.2x`) | `1` |
| `1e+02` | `-1.4710` | `1.4710` | `7.749` (`5.3x`) | `7.412` (`5.0x`) | `1` |
| `1e+04` | `-1.4997` | `1.4997` | `77.408` (`51.6x`) | `74.009` (`49.3x`) | `1` |
| `1e+06` | `-1.5000` | `1.5000` | `774.070` (`516.0x`) | `740.079` (`493.4x`) | `1` |

### 2.4 Additional Structural & Conditioning Edge Cases

- **Antipodal rank-1 rows (`[v, -v, v, -v]`, exact $\hat\alpha = 0$)**: `sklearn.ledoit_wolf_shrinkage` returns tiny negative shrinkage in `17/100` trials (most negative `-6.41e-17`) due to missing lower clamp at 0 (benign magnitude).
- **Constant column (`X[:, 0] = 5.0`)**: `statsmodels.cov_nearest` crashes (`error:LinAlgError`); `ledoit_wolf` (`min_eig=0.2716`), `oas` (`min_eig=0.3241`), `nonlinear_lw2020` (`min_eig=0.3136`), and `mp_clip` (`min_eig=0.5422`) remain strictly PD.
- **Exact collinear column (`X[:, 1] = 2 * X[:, 0]`)**: sample cov is singular (`min_eig=-1.78e-16`); `ledoit_wolf` (`cond=10.0`), `oas` (`cond=8.6`), and `nonlinear_lw2020` (`cond=3.4`) stay well-conditioned.
- **Rank-deficient $p > n$ ($p=30, n=10$)**: sample cov is singular (`emp_gmv_feasible=False`); condition numbers: `ledoit_wolf=4.09`, `oas=2.39`, `nonlinear_lw2020=3.13`, `mp_clip=7.15`.
- **High-mean offset (`X + 1e9`)**: float64 representation of `X + 1e9` loses ~9 digits before any estimator runs (exact shifted vs exact unshifted rel. Frobenius error `1.47e-08`); given those float64 inputs, `sklearn.ledoit_wolf` matches the exact rational reference within `1.44e-08`.

**Exact Rational GMV vs Float64 Cholesky GMV on Ill-Conditioned Rational Matrices:**

| True $\kappa(\Sigma)$ | Exact Rational GMV Ratio | Float64 GMV Ratio | Abs. Error |
| ---: | ---: | ---: | ---: |
| `1e+04` | `1.003746873876` | `1.003746873876` | `4.44e-16` |
| `1e+08` | `1.003614996863` | `1.003614997111` | `2.48e-10` |
| `1e+12` | `1.000061351007` | `1.000058775999` | `2.58e-06` |

## 3. Monte Carlo Study ($R = 500$ Replicates per Cell, 2000 Bootstrap Draws, 95% CIs)

### 3.1 Panel A: High-Dimensional Aspect Ratios ($p/n \in \{0.1, 0.5, 0.9, 1.5, 3.0\}$, Gaussian AR(1) $\rho=0.7, p=45$)

| $p/n$ ($n$) | Estimator | Frobenius PRIAL (%) [95% CI] | Stein Loss [95% CI] | Median $\kappa(\hat\Sigma)$ | GMV Risk Ratio [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: |
| `0.1` ($n=450$) | `sample_ddof1` | 0.0% [0.0, 0.0] | 2.75 [2.74, 2.77] | `49.5` | 1.053 [1.052, 1.054] |
| `0.1` ($n=450$) | `sample_ddof0` | 0.4% [0.4, 0.5] | 2.76 [2.75, 2.78] | `49.5` | 1.053 [1.052, 1.054] |
| `0.1` ($n=450$) | `sklearn_lw` | 5.2% [4.6, 5.7] | 2.04 [2.03, 2.05] | `33.4` | 1.038 [1.037, 1.039] |
| `0.1` ($n=450$) | `sklearn_oas` | 5.2% [4.6, 5.7] | 2.04 [2.03, 2.05] | `33.4` | 1.038 [1.037, 1.039] |
| `0.1` ($n=450$) | `nonlinear_lw2020` | 6.4% [5.8, 7.0] | 1.94 [1.93, 1.95] | `29.1` | 1.038 [1.037, 1.038] |
| `0.1` ($n=450$) | `mp_clip` | 0.4% [0.4, 0.5] | 2.59 [2.58, 2.60] | `29.7` | 1.050 [1.049, 1.051] |
| `0.5` ($n=90$) | `sample_ddof1` | 0.0% [0.0, 0.0] | 33.59 [33.31, 33.87] | `226.2` | 1.402 [1.393, 1.412] |
| `0.5` ($n=90$) | `sample_ddof0` | 2.1% [2.1, 2.2] | 34.13 [33.84, 34.43] | `226.2` | 1.402 [1.393, 1.411] |
| `0.5` ($n=90$) | `sklearn_lw` | 21.5% [20.6, 22.4] | 7.67 [7.63, 7.70] | `22.1` | 1.094 [1.092, 1.096] |
| `0.5` ($n=90$) | `sklearn_oas` | 21.5% [20.5, 22.4] | 7.67 [7.64, 7.71] | `21.7` | 1.093 [1.090, 1.095] |
| `0.5` ($n=90$) | `nonlinear_lw2020` | 23.0% [22.1, 23.9] | 7.61 [7.57, 7.65] | `23.8` | 1.103 [1.100, 1.105] |
| `0.5` ($n=90$) | `mp_clip` | 0.9% [0.8, 1.0] | 12.52 [12.44, 12.60] | `37.0` | 1.217 [1.212, 1.222] |
| `0.9` ($n=50$) | `sample_ddof1` | 0.0% [0.0, 0.0] | 668.11 [630.85, 709.72] | `6049.4` | 3.317 [3.212, 3.431] |
| `0.9` ($n=50$) | `sample_ddof0` | 3.8% [3.8, 3.9] | 682.49 [643.67, 726.26] | `6049.4` | 3.317 [3.214, 3.432] |
| `0.9` ($n=50$) | `sklearn_lw` | 33.9% [33.0, 34.9] | 11.57 [11.51, 11.63] | `15.9` | 1.112 [1.108, 1.115] |
| `0.9` ($n=50$) | `sklearn_oas` | 34.0% [33.0, 34.9] | 11.60 [11.53, 11.66] | `15.3` | 1.109 [1.106, 1.112] |
| `0.9` ($n=50$) | `nonlinear_lw2020` | 33.3% [32.6, 34.0] | 14.74 [14.31, 15.22] | `48.4` | 1.173 [1.164, 1.184] |
| `0.9` ($n=50$) | `mp_clip` | 1.3% [1.1, 1.4] | 22.96 [22.74, 23.19] | `46.7` | 1.300 [1.293, 1.306] |
| `1.5` ($n=30$) | `sample_ddof1` | 0.0% [0.0, 0.0] | infeasible | `inf` | infeasible |
| `1.5` ($n=30$) | `sample_ddof0` | 6.3% [6.2, 6.4] | infeasible | `inf` | infeasible |
| `1.5` ($n=30$) | `sklearn_lw` | 45.9% [45.0, 46.8] | 15.65 [15.56, 15.73] | `11.5` | 1.119 [1.115, 1.123] |
| `1.5` ($n=30$) | `sklearn_oas` | 46.0% [45.0, 46.9] | 15.68 [15.60, 15.76] | `10.7` | 1.113 [1.109, 1.117] |
| `1.5` ($n=30$) | `nonlinear_lw2020` | 44.0% [43.3, 44.7] | 16.55 [16.39, 16.71] | `15.3` | 1.146 [1.142, 1.151] |
| `1.5` ($n=30$) | `mp_clip` | 2.1% [2.0, 2.3] | 40.46 [39.80, 41.15] | `65.1` | 1.337 [1.328, 1.346] |
| `3.0` ($n=15$) | `sample_ddof1` | 0.0% [0.0, 0.0] | infeasible | `inf` | infeasible |
| `3.0` ($n=15$) | `sample_ddof0` | 12.4% [12.3, 12.5] | infeasible | `inf` | infeasible |
| `3.0` ($n=15$) | `sklearn_lw` | 62.8% [62.1, 63.5] | 21.73 [21.58, 21.89] | `8.9` | 1.116 [1.111, 1.120] |
| `3.0` ($n=15$) | `sklearn_oas` | 63.2% [62.4, 64.0] | 21.46 [21.34, 21.58] | `7.6` | 1.101 [1.097, 1.105] |
| `3.0` ($n=15$) | `nonlinear_lw2020` | 59.2% [58.6, 59.8] | 21.57 [21.47, 21.69] | `9.5` | 1.121 [1.116, 1.125] |
| `3.0` ($n=15$) | `mp_clip` | 4.7% [4.3, 5.2] | 116.68 [109.64, 124.21] | `144.9` | 1.299 [1.287, 1.311] |

### 3.2 Panel B: Heavy-Tailed Elliptical Breakdown (Gaussian vs Student-$t_5$ vs Student-$t_3$, $p=40, n=80$)

All three distributions share the exact same population covariance $\Sigma$ (AR(1), $\rho=0.7$, true $\kappa=30.9$).

| Distribution | Estimator | Mean Shrinkage $\hat\alpha$ [95% CI] | Frobenius PRIAL (%) [95% CI] | Stein Loss [95% CI] | GMV Risk Ratio [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: |
| `gaussian` | `oracle_linear` | 0.209 [0.204, 0.213] | 23.5% [22.4, 24.5] | 7.28 [7.19, 7.38] | 1.102 [1.100, 1.105] |
| `gaussian` | `sklearn_lw` | 0.226 [0.224, 0.227] | 21.5% [20.4, 22.5] | 6.86 [6.83, 6.90] | 1.095 [1.092, 1.097] |
| `gaussian` | `sklearn_oas` | 0.229 [0.228, 0.231] | 21.4% [20.4, 22.4] | 6.87 [6.84, 6.90] | 1.094 [1.091, 1.096] |
| `gaussian` | `oas_chen2010` | 0.228 [0.227, 0.230] | 21.4% [20.4, 22.5] | 6.87 [6.83, 6.90] | 1.094 [1.091, 1.096] |
| `gaussian` | `nonlinear_lw2020` | — | 22.4% [21.6, 23.2] | 6.86 [6.82, 6.90] | 1.105 [1.103, 1.108] |
| `gaussian` | `mp_clip` | — | 1.1% [0.9, 1.2] | 11.29 [11.20, 11.38] | 1.216 [1.212, 1.221] |
| `student_t5` | `oracle_linear` | 0.342 [0.327, 0.356] | 55.1% [48.7, 60.6] | 11.98 [11.41, 12.56] | 1.093 [1.088, 1.098] |
| `student_t5` | `sklearn_lw` | 0.383 [0.375, 0.392] | 52.7% [46.0, 58.8] | 10.26 [10.01, 10.51] | 1.075 [1.072, 1.078] |
| `student_t5` | `sklearn_oas` | 0.188 [0.186, 0.191] | 24.5% [22.8, 26.1] | 9.41 [9.31, 9.51] | 1.125 [1.121, 1.128] |
| `student_t5` | `oas_chen2010` | 0.188 [0.185, 0.190] | 24.4% [22.6, 26.0] | 9.42 [9.32, 9.53] | 1.125 [1.121, 1.128] |
| `student_t5` | `nonlinear_lw2020` | — | 18.0% [15.5, 20.4] | 10.89 [10.78, 11.00] | 1.148 [1.144, 1.152] |
| `student_t5` | `mp_clip` | — | 2.2% [1.9, 2.5] | 20.79 [20.52, 21.08] | 1.264 [1.258, 1.270] |
| `student_t3` | `oracle_linear` | 0.409 [0.386, 0.433] | 87.3% [79.4, 91.4] | 28.64 [25.95, 31.54] | 1.129 [1.116, 1.142] |
| `student_t3` | `sklearn_lw` | 0.541 [0.529, 0.554] | 86.3% [77.1, 90.7] | 15.22 [14.71, 15.77] | 1.061 [1.058, 1.063] |
| `student_t3` | `sklearn_oas` | 0.147 [0.143, 0.150] | 12.0% [10.5, 14.7] | 17.78 [17.39, 18.17] | 1.151 [1.147, 1.156] |
| `student_t3` | `oas_chen2010` | 0.146 [0.142, 0.150] | 11.9% [10.3, 14.6] | 17.85 [17.46, 18.29] | 1.152 [1.147, 1.156] |
| `student_t3` | `nonlinear_lw2020` | — | 1.2% [-0.7, 4.6] | 23.41 [23.00, 23.82] | 1.185 [1.180, 1.191] |
| `student_t3` | `mp_clip` | — | 1.9% [1.4, 2.6] | 46.25 [45.41, 47.05] | 1.303 [1.296, 1.310] |

### 3.3 Panel C: Spiked Factor Models and Ill-Conditioned Spectra ($p=40, n=80$, Gaussian)

| Regime (True $\kappa$) | Estimator | Frobenius PRIAL (%) [95% CI] | Stein Loss [95% CI] | Median $\kappa(\hat\Sigma)$ | GMV Risk Ratio [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: |
| `spiked_3factor` (`42.9`) | `sample_ddof1` | 0.0% [0.0, 0.0] | 30.53 [30.23, 30.81] | `306.7` | 1.407 [1.397, 1.417] |
| `spiked_3factor` (`42.9`) | `sklearn_lw` | 7.7% [5.1, 10.1] | 9.77 [9.67, 9.86] | `90.7` | 1.172 [1.168, 1.176] |
| `spiked_3factor` (`42.9`) | `sklearn_oas` | 7.6% [5.1, 9.9] | 9.62 [9.53, 9.70] | `90.1` | 1.170 [1.167, 1.173] |
| `spiked_3factor` (`42.9`) | `nonlinear_lw2020` | 14.4% [13.4, 15.3] | 2.28 [2.25, 2.31] | `37.6` | 1.039 [1.038, 1.041] |
| `spiked_3factor` (`42.9`) | `mp_clip` | 8.9% [6.2, 11.7] | 4.31 [4.25, 4.38] | `47.4` | 1.075 [1.073, 1.077] |
| `single_spike_50` (`50.0`) | `sample_ddof1` | 0.0% [0.0, 0.0] | 30.48 [30.21, 30.78] | `495.6` | 1.408 [1.398, 1.417] |
| `single_spike_50` (`50.0`) | `sklearn_lw` | 0.7% [-2.7, 3.9] | 14.45 [14.32, 14.59] | `221.6` | 1.230 [1.225, 1.235] |
| `single_spike_50` (`50.0`) | `sklearn_oas` | 0.7% [-2.8, 4.1] | 14.25 [14.16, 14.34] | `217.3` | 1.228 [1.223, 1.232] |
| `single_spike_50` (`50.0`) | `nonlinear_lw2020` | 12.6% [11.6, 13.7] | 0.79 [0.77, 0.81] | `62.1` | 1.013 [1.012, 1.014] |
| `single_spike_50` (`50.0`) | `mp_clip` | -59.5% [-70.5, -49.1] | 4.02 [3.95, 4.10] | `69.1` | 1.076 [1.073, 1.078] |
| `illcond_1e4` (`1.00e+04`) | `sample_ddof1` | 0.0% [0.0, 0.0] | 30.32 [30.01, 30.63] | `2.83e+04` | 1.414 [1.403, 1.425] |
| `illcond_1e4` (`1.00e+04`) | `sklearn_lw` | 11.7% [10.4, 13.0] | 42.86 [42.78, 42.95] | `62.9` | 2.715 [2.698, 2.734] |
| `illcond_1e4` (`1.00e+04`) | `sklearn_oas` | 11.7% [10.4, 13.0] | 43.17 [43.11, 43.25] | `61.5` | 2.732 [2.713, 2.749] |
| `illcond_1e4` (`1.00e+04`) | `nonlinear_lw2020` | 14.9% [13.7, 16.0] | 11.93 [11.85, 12.00] | `4454.5` | 1.366 [1.357, 1.374] |
| `illcond_1e4` (`1.00e+04`) | `mp_clip` | 0.1% [0.1, 0.1] | 30.89 [30.65, 31.12] | `1980.3` | 2.124 [2.110, 2.137] |
| `illcond_1e6` (`1.00e+06`) | `sample_ddof1` | 0.0% [0.0, 0.0] | 30.39 [30.08, 30.71] | `2.40e+06` | 1.409 [1.399, 1.419] |
| `illcond_1e6` (`1.00e+06`) | `sklearn_lw` | 7.0% [5.3, 8.8] | 96.48 [96.31, 96.64] | `128.7` | 14.838 [14.753, 14.928] |
| `illcond_1e6` (`1.00e+06`) | `sklearn_oas` | 7.0% [5.3, 8.9] | 96.81 [96.70, 96.93] | `126.7` | 14.908 [14.823, 14.999] |
| `illcond_1e6` (`1.00e+06`) | `nonlinear_lw2020` | 5.7% [4.3, 7.0] | 12.67 [12.59, 12.74] | `4.34e+05` | 1.393 [1.384, 1.403] |
| `illcond_1e6` (`1.00e+06`) | `mp_clip` | 0.0% [0.0, 0.0] | 43.12 [42.82, 43.43] | `3.18e+04` | 6.583 [6.510, 6.657] |
| `illcond_1e8` (`1.00e+08`) | `sample_ddof1` | 0.0% [0.0, 0.0] | 30.15 [29.85, 30.43] | `2.30e+08` | 1.412 [1.402, 1.423] |
| `illcond_1e8` (`1.00e+08`) | `sklearn_lw` | 6.0% [3.9, 8.0] | 162.34 [162.11, 162.57] | `210.8` | 42.117 [41.739, 42.480] |
| `illcond_1e8` (`1.00e+08`) | `sklearn_oas` | 5.9% [3.8, 7.9] | 162.75 [162.59, 162.89] | `205.9` | 42.424 [42.078, 42.787] |
| `illcond_1e8` (`1.00e+08`) | `nonlinear_lw2020` | -1.1% [-2.5, 0.3] | 12.86 [12.79, 12.94] | `4.53e+07` | 1.397 [1.388, 1.407] |
| `illcond_1e8` (`1.00e+08`) | `mp_clip` | 0.0% [0.0, 0.0] | 63.97 [63.53, 64.44] | `3.11e+05` | 7.052 [6.926, 7.169] |

### 3.4 Panel D: Small-$p$ OAS Empirical Test — Chen et al. (2010) Eq. (23) vs `sklearn` ($n=20$, AR(1) $\rho=0.75$)

| $p$ | `oas_chen2010` PRIAL (%) | `sklearn_oas` PRIAL (%) | Paired $\Delta$PRIAL (Chen $-$ `sklearn`) [95% CI] | `sklearn_lw` PRIAL (%) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 7.83% [1.73, 13.26] | -3.35% [-12.20, 5.01] | 11.18% [8.34, 14.38] | -5.99% [-14.59, 2.34] |
| 3 | 4.94% [-2.08, 11.46] | 0.22% [-8.38, 7.91] | 4.72% [3.18, 6.54] | -0.11% [-8.27, 7.42] |
| 5 | 4.37% [-2.07, 10.08] | 2.36% [-4.93, 8.36] | 2.01% [1.34, 2.76] | 2.54% [-3.94, 8.68] |
| 10 | 18.27% [13.93, 22.11] | 17.94% [13.45, 22.25] | 0.33% [0.17, 0.50] | 17.85% [13.56, 21.63] |

### 3.5 Panel E: Robust `MinCovDet` vs Shrinkage ($p=8, n=80$, AR(1) $\rho=0.7$)

| Regime | Estimator | Frobenius PRIAL (%) [95% CI] | Stein Loss [95% CI] | GMV Risk Ratio [95% CI] |
| --- | --- | ---: | ---: | ---: |
| `robust_gaussian` | `sample_ddof1` | 0.0% [0.0, 0.0] | 0.56 [0.55, 0.58] | 1.048 [1.045, 1.050] |
| `robust_gaussian` | `sklearn_lw` | 4.6% [1.6, 7.3] | 0.41 [0.40, 0.42] | 1.030 [1.029, 1.032] |
| `robust_gaussian` | `sklearn_oas` | 4.5% [1.6, 7.5] | 0.41 [0.40, 0.42] | 1.030 [1.028, 1.031] |
| `robust_gaussian` | `nonlinear_lw2020` | -6.0% [-7.2, -4.8] | 0.43 [0.42, 0.44] | 1.036 [1.035, 1.038] |
| `robust_gaussian` | `sklearn_mcd` | -71.2% [-82.2, -61.4] | 2.02 [1.94, 2.11] | 1.117 [1.111, 1.124] |
| `robust_student_t3` | `sample_ddof1` | 0.0% [0.0, 0.0] | 2.77 [2.68, 2.86] | 1.117 [1.110, 1.125] |
| `robust_student_t3` | `sklearn_lw` | 78.5% [46.2, 84.1] | 1.71 [1.59, 1.84] | 1.040 [1.038, 1.042] |
| `robust_student_t3` | `sklearn_oas` | 7.8% [7.4, 8.8] | 1.58 [1.52, 1.63] | 1.076 [1.071, 1.082] |
| `robust_student_t3` | `nonlinear_lw2020` | -3.8% [-4.3, -1.8] | 1.98 [1.91, 2.04] | 1.095 [1.089, 1.101] |
| `robust_student_t3` | `sklearn_mcd` | 71.3% [-21.3, 88.1] | 21.47 [20.94, 21.99] | 1.139 [1.132, 1.147] |
| `robust_contaminated_10pct` | `sample_ddof1` | 0.0% [0.0, 0.0] | 9.01 [8.93, 9.09] | 1.448 [1.427, 1.469] |
| `robust_contaminated_10pct` | `sklearn_lw` | 56.6% [55.8, 57.3] | 14.87 [14.73, 15.01] | 1.051 [1.048, 1.055] |
| `robust_contaminated_10pct` | `sklearn_oas` | 11.1% [11.0, 11.3] | 10.36 [10.26, 10.46] | 1.221 [1.210, 1.233] |
| `robust_contaminated_10pct` | `nonlinear_lw2020` | -0.6% [-0.8, -0.4] | 9.49 [9.40, 9.57] | 1.384 [1.366, 1.403] |
| `robust_contaminated_10pct` | `sklearn_mcd` | 99.9% [99.9, 99.9] | 1.96 [1.87, 2.04] | 1.120 [1.112, 1.127] |

## 4. Reproducibility and Methodology

Every figure in this report is generated deterministically from `results/*.json` and verified by `tests/test_report_numbers.py`.

```bash
uv sync --no-build --python 3.12.10
uv run covcheck verify
uv run covcheck study --replicates 500 --n-boot 2000 --seed 202600
uv run covcheck report
uv run pytest
```

- **Environment**: Python `3.12.10`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `statsmodels==0.15.0`.
- **Study runtime**: `116.4s` across `500` replicates per cell.
