# AGENTS.md

## Purpose
Independent exact-arithmetic (`fractions.Fraction`) reference and empirical differential audit of covariance matrix estimators in Python (`scikit-learn`, `statsmodels`, `scipy`, `numpy`), plus analytical nonlinear shrinkage (Ledoit & Wolf, 2020) and Marchenko-Pastur eigenvalue clipping.

## Verify
```bash
uv sync --no-build --python 3.12.10
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src tests
uv run pytest
```

Regenerate results and `REPORT.md`:
```bash
uv run covcheck verify
uv run covcheck study --replicates 500 --n-boot 2000 --seed 202600
uv run covcheck report
```

## Invariants
- Never hand-edit `REPORT.md` numbers; always generate via `uv run covcheck report` from `results/*.json`.
- `tests/test_report_numbers.py` asserts byte-for-byte identity between `REPORT.md` and `render_report(results/*.json)` and independently checks every reported table and CI.
- Prebuilt wheels only (`uv sync --no-build`); do not add source-compiled dependencies.
- All Monte Carlo studies use explicit deterministic `np.random.default_rng` seeds and paired percentile bootstrap CIs (`R >= 500` for persisted results).
- Report null/accurate library results alongside bugs and failures; no fabricated data.
- Keep `results/metadata.json` and all committed files free of personal paths, machine names, and attribution tags.

## Architecture
- `src/covcheck/exact.py`: Arbitrary-precision `fractions.Fraction` reference estimators (`exact_sample_covariance`, `exact_ledoit_wolf`, `exact_oas`, `exact_oracle_linear_shrinkage`, `exact_gmv_weights`, `exact_gmv_risk_ratio`, `exact_mp_clip_eigenvalues`).
- `src/covcheck/estimators.py`: Analytical nonlinear shrinkage (Ledoit & Wolf 2020), correlation-space MP clipping, scale-invariant cancellation-safe linear shrinkage (`safe_ledoit_wolf`, `safe_oas_chen2010`), Higham (1988) Frobenius PSD projection, and library wrappers.
- `src/covcheck/dgps.py`: AR(1) Toeplitz, single- and multi-factor spiked models, rotated geometric ill-conditioned spectra ($\kappa = 10^4\text{--}10^8$), Gaussian / Student-$t_\nu$ / contaminated-Gaussian samplers.
- `src/covcheck/metrics.py`: Frobenius PRIAL, Stein loss, condition number, GMV risk ratio, paired/percentile bootstrap CIs.
- `src/covcheck/audit.py`: Exact rational differential audit and numerical pathology stress suite.
- `src/covcheck/study.py`: Five-panel Monte Carlo study engine.
- `src/covcheck/report.py` & `src/covcheck/cli.py`: Deterministic Markdown report renderer and CLI (`verify`, `study`, `report`).

## Traps
- `sklearn.covariance.oas` omits `-2/p` from Chen et al. (2010) Eq. (23) AND lacks a lower clamp at `0.0` on a naive `alpha - mu^2/p` denominator; on PCA-whitened inputs ($S = I_p$) it returns negative quadrillion shrinkage and indefinite matrices ~30% of the time.
- `sklearn.covariance.ledoit_wolf` forms unscaled fourth powers (`X**2`), silently returning `shrinkage=0` at scale `1e-100` and overflowing at `1e80`/`1e100`.
- `statsmodels.stats.correlation_tools.cov_nearest` projects in correlation space rather than covariance space (large Frobenius distortion on heteroskedastic inputs) and raises `LinAlgError` on zero-variance columns unless `min_diag` is set.
- All `scikit-learn` covariance estimators use `ddof=0` ($1/n$); `numpy.cov` defaults to `ddof=1` ($1/(n-1)$).
