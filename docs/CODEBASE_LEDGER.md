# Codebase ledger

## Local verification on 2026-12-31

The release verification entry point is `./scripts/verify.sh`. It rejects hosted
workflows and tracked runner files, checks formatting and Clippy, runs the
release suite, builds both binaries and fits the Treasury panel. It then checks
the compressed and decompressed FF49 digests, reruns three empirical fits,
measures the likelihoods and checks the published README tables. Normal runs
write to `target/release/results.json`. Use `--record` to refresh the tracked
[report](../benchmarks/results.json) and tables together.

| Path | Responsibility and checks |
|---|---|
| [data](../data/MANIFEST.md) | Exact staged FF49 extract, observation vintage, dimensions and two SHA-256 digests. The earlier Treasury panel remains a regression fixture. |
| `crates/dccgarch-core/src/input.rs` | CSV records, numeric JSON arrays, gzip, strict missing checks and aligned listwise deletion. A dropped level resets the differencing state. |
| `margin.rs` | Scaled GARCH(1,1), analytic gradients, BFGS, compensated objective sum and forecasts. Tests check gradients, units and degenerate series. |
| `lib.rs` | Public API and allocation-free Gaussian pair likelihood. Sixteen-date determinant blocks and a final partial block preserve the chronology. |
| `dcc.rs` | Ledoit–Wolf target, copula scores, stationary ADCC, dense and composite objectives, conditional HAC covariance and forecasts. Bivariate likelihood checks cover all three laws and both copulas. Outer-product replay checks the filter and terminal state. |
| `law.rs` | Covariance-scaled densities and analytic loss tails. Tests use SciPy Bessel and quantile values. |
| `simulation.rs` | Seeded paths, cached first Cholesky factor, empirical quantile mapping, period covariance and cumulative loss tails. |
| `go.rs` | Numerical rank from thin SVD, FastICA or RADICAL, independent factor variances and full asset projection. Tests include redundant loadings. |
| `diagnostics.rs` | Causal holdout replay, exception tests, QLIKE, calibration sandwich estimators, block resampling for calibration and complete two-stage refits. |
| `crates/dccgarch-core/tests/empirical.rs` | Missing values, FF49 forecast timing, invalid inference, repeatable bootstrap and comparison to statsmodels and direct SciPy residual-maker calculations. |
| `crates/dccgarch-cli/src/main.rs` | File options, estimator selection, covariance and risk CSV, holdout and HAC diagnostics on stderr. |
| `crates/dccgarch-cli/src/bin/bench.rs` | Scoped Rust workers, contiguous per-asset innovations, ordered reduction and per-pair outputs. |
| `benchmarks/check.py`, `reference.c`, `reference.R`, `report.py` | Same payload, compiler flags, samples, checksums, parity assertions, empirical outputs and table rendering. |

## Interpretation

- The Apple M4 measurement compares two fixed Gaussian objectives on 6,748 dates. Rust and Clang used four threads. NumPy and base R used vector operations over pairs. Each engine supplied nine timed results after warmup. The maximum absolute per-pair discrepancy was 4.37e−11. The timed region excludes all model estimation.
- The three fitted models used 6,496 dates for training and 252 one-day forecasts. All converged. No 99% VaR exceptions occurred. The independence statistic is undefined for that holdout. Calibration errors and conditional DCC errors estimate different quantities.
- HAC inference holds stage one and the targets fixed. The block bootstrap refits them. Neither diagnoses misspecification automatically. Multistep analytic values use plug-in moments. Copula correlations are latent, and the empirical margins have bounded support.
- The 500-column regression test shifts windows of real yields. The largest timed portfolio has 49 distinct industries. No package-level comparison with rmgarch was run.
