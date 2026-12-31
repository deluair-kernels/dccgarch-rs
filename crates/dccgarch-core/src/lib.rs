//! Multivariate conditional volatility with dates in rows and assets in columns.
//! Start with [fit] for DCC or [go::fit] for independent factors.

/// Gaussian bivariate negative log likelihood without the additive constant.
/// Inputs must have equal length, |rho| < 1 and nonnegative a,b with a+b < 1.
/// This low-level kernel assumes finite standardized innovations.
pub fn pair_nll(x: &[f64], y: &[f64], rho: f64, a: f64, b: f64) -> f64 {
    assert_eq!(x.len(), y.len());
    let (mut xx, mut yy, mut xy) = (1.0_f64, 1.0_f64, rho);
    let c = 1. - a - b;
    let mut sum = 0.;
    // The smallest positive binary64 value of 1 - r*r for |r| < 1
    // is 2^-52. A product of 16 such determinants remains normal.
    let mut block = |xs: &[f64], ys: &[f64]| {
        let (mut product, mut quad) = (1., 0.);
        for (&u, &v) in xs.iter().zip(ys) {
            let r = xy / (xx * yy).sqrt();
            let det = 1. - r * r;
            product *= det.max(0.);
            quad += (u * u + v * v - 2. * r * u * v) / det;
            xx = c + a * (u * u) + b * xx;
            yy = c + a * (v * v) + b * yy;
            xy = c * rho + a * (u * v) + b * xy;
        }
        sum += product.ln() + quad;
    };
    let (xs, xr) = x.as_chunks::<16>();
    let (ys, yr) = y.as_chunks::<16>();
    for (u, v) in xs.iter().zip(ys) {
        block(u, v)
    }
    block(xr, yr);
    0.5 * sum
}

mod law;
pub mod margin;
pub use law::{Law, Risk};
pub use nalgebra::DMatrix;
mod dcc;
pub use dcc::*;
pub mod go;
mod simulation;
pub use simulation::Scenario;
pub mod diagnostics;
pub mod input;
