# Codebase ledger

## Module map

| Path | Responsibility |
|---|---|
| `crates/dccgarch-core/src/lib.rs` | Public exports and streaming Gaussian pair likelihood |
| `margin.rs` | RMS-scaled stationary GARCH, analytic BFGS scores and variance forecasts |
| `dcc.rs` | Target shrinkage, rank transforms, full and composite DCC/ADCC estimation, filtering and conditional moments |
| `law.rs` | Covariance-scaled densities, log-scale Laplace quadrature and analytic loss tails |
| `simulation.rs` | Seeded joint paths, empirical quantiles, period covariance and cumulative risk |
| `go.rs` | QR whitening, FastICA and RADICAL, independent GARCH factors and covariance projection |
| `crates/dccgarch-cli/src` | CSV interface and separate in-process benchmark binary |
| `benchmarks/` | Federal Reserve panel, C and NumPy references, checksum gate and measured timings |

## VERIFIED 2026-12-30 America/New_York

- `scripts/verify.sh` exited 0 locally. Formatting and strict Clippy passed. All 12 release tests passed. The 30-column CLI fit converged. No hosted workflows.
- Full and pair objectives agree in two dimensions for all three laws and both copulas. The ADCC intercept is positive definite in the fitted test. Independent outer-product replay checks every filtered correlation and the terminal Q. Symmetric multiplication order fixed a one-bit forecast asymmetry.
- Tests cover margin gradients and units, ICA separation and covariance reconstruction, invalid inputs, empirical copula paths and a 500-column shrinkage stress case using overlapping windows of observed changes. SciPy scaled Bessel K values check Laplace quadrature up to dimension 500. Tail checks use independent quantiles and integration.
- [Measured parity](../benchmarks/results.json) on [Federal Reserve data](https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv) matched exactly across Rust, Clang and NumPy. The JSON records the panel digest, versions, raw samples and medians. UTC measurement date is 2026-12-31.
- Forecast covariance is per period. Simulated loss is cumulative. Estimated copula correlations are latent. Student degrees of freedom are fixed. Adjacent pair results depend on column order. Multi-step analytic correlations use a conditional-moment approximation.
