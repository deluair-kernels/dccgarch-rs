# dccgarch-rs

Rust library and CSV command line for multivariate volatility, dynamic correlations and portfolio loss forecasts. The default estimator fits GARCH margins in parallel and optimizes a common DCC process over adjacent asset pairs. Full likelihood, all pairs, asymmetric shocks, empirical copulas and independent component models are available.

## Run

Use a current stable Rust toolchain. The workspace builds two executables, `dccgarch` and the in-process benchmark `bench`.

```sh
cargo build --release --locked
target/release/dccgarch benchmarks/sveny.csv --differences --horizon 5
target/release/dccgarch returns.csv --estimator all --adcc --law student:7 --horizon 10
target/release/dccgarch returns.csv --copula --law student:7 --paths 20000 --horizon 5 --seed 42
target/release/dccgarch returns.csv --estimator fastica --horizon 5
target/release/dccgarch --help
```

Supply a headerless numeric CSV of aligned, zero-mean returns, earliest first, one asset per column. No missing cells. With `--differences`, supply a header and a leading date column. The CLI drops that column and differences consecutive rows. The bundled example measures changes in fitted Treasury yields in percentage points. It does not represent a trading portfolio.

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
- **GO-GARCH.** Center and whiten by thin QR. Estimate orthogonal rotations with symmetric tanh FastICA or RADICAL spacing entropy over jittered pair rotations. Fit each factor separately and project `A diag(h) Aᵀ`. Requires full column rank and T > N. RADICAL grid searches are serial. The CLI reports Gaussian risk on centered innovations.
- **Risk.** One-step DCC covariance is `D R D`, with conditional standard deviations in D. Later horizons substitute conditional moments before normalizing Q. For elliptical shocks the negative cross moment is `[√(1−ρ²) + ρ acos(−ρ)] / (2π)`. Analytic VaR and ES scale unit-variance loss quantiles and tail means by `√(wᵀ H w)`. Multi-step analytic values are plug-in approximations. Simulation updates both volatility and dependence on each draw. Copula return forecasts require simulation through restandardized empirical quantiles. Empirical tails stop at observed extremes.

Method references include the [rmgarch model specification](https://bioconductor.statistik.tu-dortmund.de/cran/web/packages/rmgarch/vignettes/The_rmgarch_models.pdf), [Pakel, Shephard, Sheppard and Engle on composite likelihood](https://shephard.scholars.harvard.edu/sites/g/files/omnuum7741/files/shephard/files/vastarch-revised.pdf), [FastICA](https://www.cs.helsinki.fi/u/ahyvarin/papers/NN00new.pdf) and [RADICAL](https://www.jmlr.org/papers/volume4/learned-miller03a/learned-miller03a.pdf).

## Local verification and performance

Run `scripts/verify.sh` with Cargo, rustfmt, Clippy, Clang and uv installed. It runs the release tests, builds the binaries, checks a CLI fit, rejects hosted workflows and regenerates [the measurements](benchmarks/results.json). No hosted CI.

The benchmark uses 1,250 standardized first differences of [Federal Reserve fitted nominal Treasury yields](https://www.federalreserve.gov/data/nominal-yield-curve.htm), SVENY01 through SVENY30, on complete dates in 2020–2024. Each call sums the Gaussian DCC negative log likelihood without constants over 435 pairs, with a = 0.025 and b = 0.96. Each implementation warms up once and records 11 in-process calls. Input preparation, compilation, startup, estimation and forecasting are excluded.

[Apple M5 Max results](benchmarks/results.json), measured 2026-12-31 UTC. All three checksums were exactly `-56830.17839481689`.

| Serial kernel | Median (ms) | Time / Rust time |
|---|---:|---:|
| Rust release | 2.190 | 1.00× |
| Clang C -O3 | 2.667 | 1.22× |
| NumPy with SciPy preprocessing | 9.056 | 4.14× |

The table covers this kernel and host only. The Python implementation vectorizes over pairs. Different math libraries can change the last bits and fail the strict checksum gate. The 500-column release test uses overlapping windows of observed yields to exercise dimensions. It is not evidence of forecast accuracy on 500 distinct assets. There are no parameter uncertainty intervals or out-of-sample risk backtests. Dense joint simulation requires a Cholesky factorization per path and period.
