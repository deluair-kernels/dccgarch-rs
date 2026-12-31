use crate::DMatrix;
use statrs::{
    distribution::{Continuous, ContinuousCDF, Normal, StudentsT},
    function::gamma::ln_gamma,
};
use std::f64::consts::{PI, SQRT_2};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Law {
    Gaussian,
    Student(f64),
    Laplace,
}

#[derive(Debug, Clone, Copy)]
pub struct Risk {
    pub volatility: f64,
    pub var: f64,
    pub es: f64,
}

impl Law {
    pub(crate) fn validate(self) -> Result<(), String> {
        if matches!(self,Self::Student(v) if !v.is_finite() || v<=2.) {
            return Err("Student degrees of freedom must be finite and exceed two".into());
        }
        Ok(())
    }
    /// Loss quantile and upper-tail conditional mean for a zero-mean linear portfolio.
    pub fn risk(
        self,
        cov: &DMatrix<f64>,
        weights: &[f64],
        confidence: f64,
    ) -> Result<Risk, String> {
        self.validate()?;
        if weights.is_empty()
            || cov.shape() != (weights.len(), weights.len())
            || !(0.5..1.).contains(&confidence)
        {
            return Err("check covariance dimensions and confidence in [0.5,1)".into());
        }
        let variance = cov
            .column_iter()
            .zip(weights)
            .map(|(col, w)| w * col.iter().zip(weights).map(|(h, v)| h * v).sum::<f64>())
            .sum::<f64>();
        if !variance.is_finite() || variance < 0. {
            return Err("invalid portfolio variance".into());
        }
        let volatility = variance.sqrt();
        let tail = 1. - confidence;
        let (q, e) = match self {
            Self::Gaussian => {
                let d = Normal::standard();
                let q = -d.inverse_cdf(tail);
                (q, d.pdf(q) / tail)
            }
            Self::Student(df) => {
                let d = StudentsT::new(0., 1., df).unwrap();
                let x = -d.inverse_cdf(tail);
                let s = ((df - 2.) / df).sqrt();
                (s * x, s * (df + x * x) / (df - 1.) * d.pdf(x) / tail)
            }
            Self::Laplace => {
                let q = -(2. * tail).ln() / SQRT_2;
                (q, q + 1. / SQRT_2)
            }
        };
        if !(q.is_finite() && e.is_finite()) {
            return Err("tail calculation overflow".into());
        }
        Ok(Risk {
            volatility,
            var: q * volatility,
            es: e * volatility,
        })
    }
}

pub(crate) struct Density {
    law: Law,
    n: f64,
    constant: f64,
}
impl Density {
    pub fn new(law: Law, dim: usize) -> Self {
        let n = dim as f64;
        let constant = match law {
            Law::Student(v) => {
                0.5 * n * ((v - 2.) * PI).ln() + ln_gamma(v / 2.) - ln_gamma((v + n) / 2.)
            }
            _ => 0.5 * n * (2. * PI).ln(),
        };
        Self { law, n, constant }
    }
    #[inline]
    pub fn nll(&self, logdet: f64, q: f64) -> f64 {
        self.constant
            + 0.5 * logdet
            + match self.law {
                Law::Gaussian => 0.5 * q,
                Law::Student(v) => 0.5 * (v + self.n) * (q / (v - 2.)).ln_1p(),
                Law::Laplace => -log_mix(self.n, q),
            }
    }
}

// Integral of w^(-n/2) exp(-w-q/(2w)) dw in log w coordinates.
// Shift to the mode and scale the infinite trapezoid by local curvature.
fn log_mix(n: f64, q: f64) -> f64 {
    if q <= 0. || !q.is_finite() {
        return f64::NEG_INFINITY;
    }
    let k = 1. - n * 0.5;
    let curvature = k.hypot(SQRT_2 * q.sqrt());
    let w = q / (curvature - k);
    let u = w - k;
    let step = 0.25 / curvature.max(1.).sqrt();
    let mut sum = 1.;
    for sign in [-1., 1.] {
        let mut x = sign * step;
        loop {
            let delta = k * x - w * x.exp_m1() - u * (-x).exp_m1();
            if delta < -38. || !delta.is_finite() {
                break;
            }
            sum += delta.exp();
            x += sign * step;
        }
    }
    k * w.ln() - curvature + (sum * step).ln()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn laplace_matches_scaled_bessel_k() {
        // Independent scipy.special.kve(1-n/2, sqrt(2q)) evaluations.
        for (n, q, expected) in [
            (2, 0.01, 0.4088465096188723),
            (2, 4., 4.305530830887561),
            (5, 8., 9.185478532904344),
            (500, 500., 712.3127357701403),
        ] {
            let value = Density::new(Law::Laplace, n).nll(0., q);
            assert!((value - expected).abs() < 1e-10, "{value} vs {expected}");
        }
    }
    #[test]
    fn tails_match_scipy_quadrature() {
        for (law, q, e) in [
            (Law::Gaussian, 2.3263478740408408, 2.6652142203458076),
            (Law::Student(7.), 2.533731522208959, 3.186169663348432),
            (
                Law::Laplace,
                -0.02_f64.ln() / SQRT_2,
                (1. - 0.02_f64.ln()) / SQRT_2,
            ),
        ] {
            let risk = law.risk(&DMatrix::identity(1, 1), &[1.], 0.99).unwrap();
            assert!(
                (risk.var - q).abs() < 1e-9 && (risk.es - e).abs() < 1e-9,
                "{risk:?}"
            );
        }
    }
}
