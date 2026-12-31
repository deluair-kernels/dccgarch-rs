# dccgarch-rs

Rust library and command line for multivariate volatility, dynamic correlations and portfolio loss forecasts. The default estimator fits GARCH margins in parallel and optimizes a common DCC process over adjacent asset pairs. Full likelihood, all pairs, asymmetric shocks, empirical copulas and independent component models are available.

## Run

Use a current stable Rust toolchain. The workspace builds two executables, `dccgarch` and the in-process benchmark `bench`.

```sh
cargo build --release --locked
target/release/dccgarch data/ff49.csv.gz --dated --holdout 252 --hac 5 --horizon 5
target/release/dccgarch benchmarks/sveny.csv --differences --horizon 5
target/release/dccgarch returns.csv --estimator all --adcc --law student:7 --horizon 10
target/release/dccgarch returns.csv --copula --law student:7 --paths 20000 --horizon 5 --seed 42
target/release/dccgarch returns.json --estimator fastica --horizon 5
target/release/dccgarch --help
```

Pass aligned zero-mean returns, oldest first. Use a numeric headerless CSV, a CSV with header and leading date label (`--dated`), or a `.json` array of numeric rows. Either format can have a `.gz` suffix. The CLI preserves file order and assumes dates are already aligned. `--differences` takes consecutive changes in levels and implies `--dated` for CSV. The Treasury example measures yield changes in percentage points.

Missing values are errors by default. `--drop-missing` removes entire incomplete rows (CSV blank cells, NA, N/A, NaN, null or a dot, JSON null). Missing levels break both adjoining differences. Malformed numbers and ragged rows are errors. With dropped returns the next retained date advances the recursion by one step regardless of the calendar gap.

Weights default to equal shares. `--weights 0.6,0.4` sets two exposures without rescaling. `--confidence` defaults to 0.99. CSV output contains a one-based horizon, portfolio volatility, loss VaR, expected shortfall and the lower triangle of the **single-period** covariance matrix in input units squared. Risk is per period unless `--paths` is specified, when it covers the sum of returns through each horizon. Diagnostics go to stderr. Check convergence before using estimates.

## Library

Add `dccgarch-core` as a path dependency pointing to `crates/dccgarch-core`. This example takes a time-by-asset matrix and returns one risk estimate per forecast date.

```rust
use dccgarch_core::{fit, Config, DMatrix, Law, Risk};

fn weekly(x: &DMatrix<f64>, weights: &[f64]) -> Result<Vec<Risk>, String> {
    let law = Law::Student(7.0);
    let model = fit(x, Config { law, asymmetric: true, ..Config::default() })?;
    if !model.converged {
        return Err("check margin and DCC convergence".into());
    }
    model.forecast(5)?.iter().map(|h| law.risk(h, weights, 0.99)).collect()
}
```

`Fit::filtered_correlations` streams fitted matrices to a callback. `Fit::correlations` projects future correlations. `Fit::simulate(weights, confidence, horizon, paths, seed)` returns path-based risk and covariance. For GO-GARCH, use `go::fit` with `Ica::FastIca` or `Ica::Radical`.

## Estimation

- **Margins.** Gaussian quasi-maximum likelihood with analytic gradients, two BFGS starts and a constant-variance candidate. Each series follows `h[t+1] = ω + α x[t]² + β h[t]` with positive intercept and `α + β < 1`. Initial variance is the sample second moment. Standardized shocks are `z = x / √h`.
- **Target.** Ledoit-Wolf shrinkage gives `S = (1−λ) C + λ I` for the sample correlation C. For centered unit-RMS rows y, λ is the ratio of `Σ ||y yᵀ − C||²_F / T²` to `||C − I||²_F`, clipped to [0, 1]. A fixed `--shrinkage` overrides it.
- **DCC and ADCC.** Initialize Q at S. With `u = min(z, 0)` and M the sample mean of `u uᵀ`, update `Q' = (1−a−b) S − g M + a z zᵀ + b Q + g u uᵀ`. Normalize Q to unit diagonal for R. The scalar asymmetric model enforces `a + b + g λmax(M,S) < 1` using the generalized eigenvalue. Ordinary DCC fixes g at zero.
- **Stage two.** Two-start constrained Nelder-Mead minimizes the dense Cholesky likelihood or the mean bivariate negative log likelihood. With T dates and N assets, each objective costs O(TN³) for full, O(TN²) for all pairs or O(TN) for adjacent pairs. Ordering matters for adjacent pairs. Target construction and final dense filtering still cost O(TN²), with O(N³) matrix checks. Rayon parallelizes margins and pair blocks.
- **Innovations.** Gaussian, covariance-standardized Student t with fixed ν > 2, or symmetric multivariate Laplace. The last integrates a Gaussian variance mixture with unit-mean exponential mixing in log scale. A zero joint shock is singular for the multivariate Laplace density. Gaussian and Student copulas transform empirical mid-ranks into latent scores and subtract marginal log densities.
- **GO-GARCH.** Center and whiten by thin SVD, retaining singular values above σ₁ max(T,N) ε. Estimate orthogonal rotations with symmetric tanh FastICA or RADICAL spacing entropy over jittered pair rotations. Fit each factor separately and project `A diag(h) Aᵀ`. Requires two independent factors and nonconstant columns. Redundant assets retain their loadings and the projected covariance can be singular. RADICAL grid searches are serial. The CLI reports Gaussian risk on centered innovations.
- **Risk.** One-step DCC covariance is `D R D`, with conditional standard deviations in D. Later horizons substitute conditional moments before normalizing Q. For elliptical shocks the negative cross moment is `[√(1−ρ²) + ρ acos(−ρ)] / (2π)`. Analytic VaR and ES scale unit-variance loss quantiles and tail means by `√(wᵀ H w)`. Multi-step analytic values are plug-in approximations. Simulation updates both volatility and dependence on each draw. Copula return forecasts require simulation through restandardized empirical quantiles. Empirical tails stop at observed extremes.

Method references include the [rmgarch model specification](https://bioconductor.statistik.tu-dortmund.de/cran/web/packages/rmgarch/vignettes/The_rmgarch_models.pdf), [Pakel, Shephard, Sheppard and Engle on composite likelihood](https://shephard.scholars.harvard.edu/sites/g/files/omnuum7741/files/shephard/files/vastarch-revised.pdf), [FastICA](https://www.cs.helsinki.fi/u/ahyvarin/papers/NN00new.pdf) and [RADICAL](https://www.jmlr.org/papers/volume4/learned-miller03a/learned-miller03a.pdf).

## Forecast evaluation and inference

`--holdout K` reserves the final K usable rows and fits the remaining history once. The forecast CSV always starts at the training cutoff. The backtest on stderr separately forecasts one day ahead before updating Q and each variance with the realized shock. Parameters, targets and portfolio weights stay fixed. This mode requires analytic DCC or ADCC return forecasts.

- `Fit::parameter_covariance(L)` and `--hac L` use a central-difference Hessian and date-level scores summed over the joint likelihood or averaged across pairs. The sandwich uses Bartlett weights through lag L. L = 0 allows contemporaneous pair dependence. The covariance order is a, b, then g for ADCC. This conditions on fitted margins, ranks and targets. Boundary solutions, nonconvergence and poorly conditioned curvature return errors.
- `diagnostics::bootstrap_parameters(&returns, config, block, draws, seed)` resamples circular blocks of entire dates, refits both stages and returns the sample covariance of the parameter draws. A failed draw stops the procedure. Choose a block length appropriate for persistence.
- `Fit::backtest` reports one-step losses, Kupiec coverage, Christoffersen independence and QLIKE (mean log variance plus squared loss divided by variance). `Backtest::calibration` estimates the Mincer–Zarnowitz regression of squared loss on forecast variance with an intercept. Use `diagnostics::Se` for HC0–HC3, CRV1–CRV3 with user-supplied date groups, Bartlett HAC or a circular pairs bootstrap. CRV2 uses inverse square-root residual makers. CRV3 uses inverse residual makers with (G−1)/G scaling. These options concern the calibration regression. The CLI reports its HAC errors with the requested lag or zero.

## 49 US industry portfolios

The [pinned French panel](data/MANIFEST.md) has 330,652 daily decimal returns. Each model uses 6,496 dates from January 3, 2000 through October 29, 2025 and tests on 252 dates through October 30, 2026. Returns are modeled with zero conditional mean. The portfolio holds 1/49 in each industry. First-day risk is for October 30, 2025. The regression uses five HAC lags.

<!-- fits -->
| Model | a | b | g | First 99% VaR | First 99% ES | Breaches | QLIKE | Calibration slope (HAC SE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Adjacent Gaussian | 0.02921 | 0.96368 | 0.00000 | 1.933% | 2.215% | 0 | -8.685143 | 0.292 (0.269) |
| All pairs Gaussian | 0.02872 | 0.96380 | 0.00000 | 1.941% | 2.223% | 0 | -8.683573 | 0.289 (0.269) |
| Adjacent ADCC t(7) | 0.02579 | 0.96239 | 0.01133 | 2.115% | 2.660% | 0 | -8.684888 | 0.338 (0.276) |
<!-- /fits -->

All three fits converged. Zero exceptions against 2.52 expected gives an asymptotic Kupiec p-value of 0.0244. With so few expected breaches, the approximation is fragile. Under independent 1% breaches the probability of zero is 0.99²⁵², about 8%. Independence cannot be tested with no breaches. The small QLIKE differences on this single window give little basis for ranking the models.

## Local verification and performance

Run `./scripts/verify.sh` with stable Rust, rustfmt, Clippy, Clang, Python 3.11+ with NumPy and SciPy, and optionally Rscript. The script uses `/tmp/sota-venv/bin/python` if present and includes R whenever available. It runs tests, the fits above and the benchmark locally. It verifies the published tables and writes fresh measurements under `target/release/`. Use `./scripts/verify.sh --record` to replace [results.json](benchmarks/results.json) and regenerate both tables.

The benchmark measures the Gaussian DCC composite negative log likelihood without constants for a = 0.025, b = 0.96. The score sums 6,748 dates and averages pairs. All engines receive the same SciPy-standardized columns and Pearson target. Adjacent pairs cover 48 recursions. All 1,176 pairs cover 7,935,648 pair-dates. Each implementation warms up once and times nine in-process calls.

<!-- speed -->
| Pairs | Engine | Median ms | Time / Rust | Checksum | Absolute difference | Max pair difference |
|---:|---|---:|---:|---:|---:|---:|
| 48 | rust | 0.420416 | 1.00× | 4865.846969837985 | 0 | 0 |
| 48 | clang | 0.431000 | 1.03× | 4865.846969837985 | 0 | 0 |
| 48 | R | 17.000000 | 40.44× | 4865.846969837983 | 1.82e-12 | 2.91e-11 |
| 48 | numpy | 45.241375 | 107.61× | 4865.846969837984 | 9.09e-13 | 2.91e-11 |
| 1176 | rust | 8.108291 | 1.00× | 5461.231587819216 | 0 | 0 |
| 1176 | clang | 9.432000 | 1.16× | 5461.231587819216 | 0 | 0 |
| 1176 | R | 170.000000 | 20.97× | 5461.231587819213 | 2.73e-12 | 4.37e-11 |
| 1176 | numpy | 115.380125 | 14.23× | 5461.231587819213 | 2.73e-12 | 4.37e-11 |
<!-- /speed -->

Rust and Clang use four workers with the same static partition, including thread creation, and combine 16 determinants per logarithm. Rust uses native CPU tuning and fat LTO. C uses `-O3 -mcpu=native` with floating-point contraction disabled. NumPy and byte-compiled base R vectorize across pairs with one log per observation. R elapsed times have millisecond resolution. The gate compares each pair and the composite checksum with Rust to absolute tolerance 1e−10.

These are kernel timings on one Apple M4. They exclude startup, input preparation, margin fitting, optimization, inference and forecasting. No R volatility packages were installed on this host. These measurements compare implementations of the same recursion and do not establish end-to-end speedups over rmgarch. The 500-column test uses overlapping windows of observed Treasury changes to check dimensions. It does not supply 500 independent assets. Joint simulation still requires dense factorization after the first period. Student degrees of freedom are fixed and empirical copulas cannot extrapolate beyond the sample.
