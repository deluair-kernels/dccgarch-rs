//! Fixed-parameter walk-forward diagnostics and portfolio variance calibration.
use crate::{DMatrix, Fit, Risk};
use nalgebra::{Matrix2, Vector2};
use rand::{Rng, SeedableRng, rngs::SmallRng};
use statrs::distribution::{ChiSquared, ContinuousCDF};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct Observation {
    pub forecast: Risk,
    pub loss: f64,
}

#[derive(Debug)]
pub struct Backtest {
    pub observations: Vec<Observation>,
    pub breaches: usize,
    pub kupiec_p: f64,
    /// Undefined if one transition row is empty.
    pub independence_p: Option<f64>,
    /// Average log variance plus squared loss divided by variance.
    pub qlike: f64,
}

fn ll(hits: usize, total: usize, p: f64) -> f64 {
    let term = |n: usize, x: f64| if n == 0 { 0. } else { n as f64 * x.ln() };
    term(hits, p) + term(total - hits, 1. - p)
}

impl Fit {
    /// Forecast before each update. Only data following the estimation sample
    /// belong here. Raw returns are assumed to have conditional mean zero.
    pub fn backtest(
        &self,
        test: &DMatrix<f64>,
        weights: &[f64],
        confidence: f64,
    ) -> Result<Backtest, String> {
        let (t, n) = test.shape();
        if self.config.copula
            || t < 2
            || n != self.margins.len()
            || weights.len() != n
            || !test.iter().all(|x| x.is_finite())
        {
            return Err(
                "need at least two aligned finite holdout rows and analytic return margins".into(),
            );
        }
        let mut q = self.next_q.clone();
        let c = self.intercept();
        let p = self.params;
        let mut h: Vec<_> = self.margins.iter().map(|m| m.next).collect();
        let mut scale = vec![0.; n];
        let mut z = vec![0.; n];
        let mut cov = q.clone();
        let mut observations = Vec::with_capacity(t);
        let mut hits = 0;
        let mut trans = [[0usize; 2]; 2];
        let mut previous = None::<usize>;
        let mut qlike = 0.;
        for row in test.row_iter() {
            for i in 0..n {
                scale[i] = (h[i] / q[(i, i)]).sqrt()
            }
            for j in 0..n {
                for i in 0..n {
                    cov[(i, j)] = q[(i, j)] * (scale[i] * scale[j])
                }
            }
            let forecast = self.config.law.risk(&cov, weights, confidence)?;
            let loss = -row.iter().zip(weights).map(|(x, w)| x * w).sum::<f64>();
            let variance = forecast.volatility.powi(2);
            qlike += variance.ln() + loss * loss / variance;
            if !qlike.is_finite() {
                return Err("invalid loss or zero portfolio variance".into());
            }
            let hit = usize::from(loss > forecast.var);
            if let Some(last) = previous {
                trans[last][hit] += 1
            }
            previous = Some(hit);
            hits += hit;
            observations.push(Observation { forecast, loss });
            for (i, m) in self.margins.iter().enumerate() {
                z[i] = row[i] / h[i].sqrt();
                h[i] = m.omega + m.alpha * row[i].powi(2) + m.beta * h[i];
            }
            for j in 0..n {
                for i in 0..n {
                    q[(i, j)] = c[(i, j)]
                        + p.a * (z[i] * z[j])
                        + p.b * q[(i, j)]
                        + p.g * (z[i].min(0.) * z[j].min(0.));
                }
            }
        }
        let chi = ChiSquared::new(1.).unwrap();
        let mle = |k, n| ll(k, n, k as f64 / n as f64);
        let kupiec_p = chi.sf((2. * (mle(hits, t) - ll(hits, t, 1. - confidence))).max(0.));
        let [[a, b], [c, d]] = trans;
        let independence_p = (a + b > 0 && c + d > 0)
            .then(|| chi.sf((2. * (mle(b, a + b) + mle(d, c + d) - mle(b + d, t - 1))).max(0.)));
        Ok(Backtest {
            observations,
            breaches: hits,
            kupiec_p,
            independence_p,
            qlike: qlike / t as f64,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Se<'a> {
    HC0,
    HC1,
    HC2,
    HC3,
    /// One group label per held-out date.
    CRV1(&'a [usize]),
    CRV2(&'a [usize]),
    CRV3(&'a [usize]),
    Hac(usize),
    /// Circular pairs bootstrap, refitting the calibration regression.
    Bootstrap {
        block: usize,
        draws: usize,
        seed: u64,
    },
}

pub struct Calibration {
    /// Intercept and slope of squared loss on forecast variance.
    pub coefficients: Vector2<f64>,
    pub covariance: Matrix2<f64>,
}
impl Calibration {
    pub fn se(&self) -> Vector2<f64> {
        self.covariance.diagonal().map(|v| v.sqrt())
    }
}

/// Bartlett long-run score cross product, without a sample-size divisor.
pub(crate) fn hac(s: &DMatrix<f64>, lags: usize) -> Result<DMatrix<f64>, String> {
    let n = s.nrows();
    if lags >= n {
        return Err("HAC lag must be below sample length".into());
    }
    let mut out = s.tr_mul(s);
    for k in 1..=lags {
        let v = s.rows(k, n - k).tr_mul(&s.rows(0, n - k));
        out += (&v + v.transpose()) * (1. - k as f64 / (lags + 1) as f64);
    }
    Ok(out)
}

type V = Vector2<f64>;
type M = Matrix2<f64>;

impl Backtest {
    /// Mincer-Zarnowitz regression in orthonormal coordinates. Transform
    /// coefficients and their sandwich covariance back to original units.
    pub fn calibration(&self, se: Se<'_>) -> Result<Calibration, String> {
        let n = self.observations.len();
        let t = n as f64;
        let x: Vec<_> = self
            .observations
            .iter()
            .map(|v| v.forecast.volatility.powi(2))
            .collect();
        let mean = x.iter().sum::<f64>() / t;
        let norm = x.iter().map(|u| (u - mean).powi(2)).sum::<f64>().sqrt();
        if n <= 2 || norm <= f64::EPSILON * t * mean.abs() {
            return Err("rank-deficient variance regression".into());
        }
        let transform = M::new(1. / t.sqrt(), -mean / norm, 0., 1. / norm);
        let design: Vec<_> = x
            .iter()
            .map(|v| V::new(1. / t.sqrt(), (v - mean) / norm))
            .collect();
        let y: Vec<_> = self.observations.iter().map(|v| v.loss.powi(2)).collect();
        let beta: V = design.iter().zip(&y).map(|(u, v)| u * *v).sum();
        let score: Vec<_> = design
            .iter()
            .zip(&y)
            .map(|(u, v)| u * (v - u.dot(&beta)))
            .collect();
        let outer = |v: V| v * v.transpose();
        let meat = match se {
            Se::HC0 | Se::HC1 | Se::HC2 | Se::HC3 => {
                let mut m = M::zeros();
                for (u, v) in design.iter().zip(&score) {
                    let d = 1. - u.norm_squared();
                    if matches!(se, Se::HC2 | Se::HC3) && d <= 1e-12 {
                        return Err("unit leverage".into());
                    }
                    m += outer(*v)
                        * match se {
                            Se::HC1 => t / (t - 2.),
                            Se::HC2 => 1. / d,
                            Se::HC3 => 1. / (d * d),
                            _ => 1.,
                        };
                }
                m
            }
            Se::Hac(lags) => {
                let m = hac(&DMatrix::from_fn(n, 2, |i, j| score[i][j]), lags)?;
                M::from_column_slice(m.as_slice())
            }
            Se::CRV1(ids) | Se::CRV2(ids) | Se::CRV3(ids) => {
                if ids.len() != n {
                    return Err("need one cluster per date".into());
                }
                let mut groups = BTreeMap::new();
                for ((id, u), v) in ids.iter().zip(&design).zip(&score) {
                    let (gram, sum) = groups.entry(id).or_insert((M::zeros(), V::zeros()));
                    *gram += outer(*u);
                    *sum += v;
                }
                let g = groups.len() as f64;
                if g < 2. {
                    return Err("need two or more clusters".into());
                }
                let mut m = M::zeros();
                for (gram, v) in groups.values() {
                    // U' f(I - UU') = f(I - U'U) U'. Only a 2x2
                    // eigensystem is needed even for large clusters.
                    if matches!(se, Se::CRV1(_)) {
                        m += outer(*v);
                        continue;
                    }
                    let eig = (M::identity() - gram).symmetric_eigen();
                    if eig.eigenvalues.min() <= 1e-12 {
                        return Err("singular leave-cluster-out design".into());
                    }
                    let power = if matches!(se, Se::CRV2(_)) { -0.5 } else { -1. };
                    let d = M::from_diagonal(&eig.eigenvalues.map(|v| v.powf(power)));
                    m += outer(eig.eigenvectors * d * eig.eigenvectors.transpose() * v);
                }
                m * match se {
                    Se::CRV1(_) => g / (g - 1.) * (t - 1.) / (t - 2.),
                    Se::CRV3(_) => (g - 1.) / g,
                    _ => 1.,
                }
            }
            Se::Bootstrap { block, draws, seed } => {
                if block == 0 || block >= n || draws < 2 {
                    return Err("invalid bootstrap controls".into());
                }
                let mut rng = SmallRng::seed_from_u64(seed);
                let mut avg = V::zeros();
                let mut m = M::zeros();
                for k in 1..=draws {
                    let mut gram = M::zeros();
                    let mut rhs = V::zeros();
                    for start in (0..n).step_by(block) {
                        let offset = rng.random_range(0..n);
                        for j in 0..block.min(n - start) {
                            let i = (offset + j) % n;
                            gram += outer(design[i]);
                            rhs += design[i] * y[i];
                        }
                    }
                    if gram.determinant() <= 1e-12 {
                        return Err("rank-deficient bootstrap sample".into());
                    }
                    let delta = gram.try_inverse().ok_or("singular bootstrap")? * rhs - avg;
                    avg += delta / k as f64;
                    m += outer(delta) * ((k - 1) as f64 / k as f64);
                }
                m / (draws - 1) as f64
            }
        };
        let covariance = transform * meat * transform.transpose();
        if !covariance.iter().all(|x| x.is_finite()) || covariance.diagonal().min() < 0. {
            return Err("invalid calibration covariance".into());
        }
        Ok(Calibration {
            coefficients: transform * beta,
            covariance,
        })
    }
}

/// Circular moving-block bootstrap of the complete two-stage estimator.
/// Resample entire dates to preserve cross-asset dependence. Fail on any
/// unsuccessful refit instead of silently conditioning on convergence.
pub fn bootstrap_parameters(
    returns: &DMatrix<f64>,
    config: crate::Config,
    block: usize,
    draws: usize,
    seed: u64,
) -> Result<DMatrix<f64>, String> {
    let (t, n) = returns.shape();
    if t < 4
        || n < 2
        || block == 0
        || block >= t
        || draws < 2
        || !returns.iter().all(|x| x.is_finite())
    {
        return Err("invalid bootstrap data or controls".into());
    }
    let k = if config.asymmetric { 3 } else { 2 };
    let mut avg = nalgebra::DVector::zeros(k);
    let mut scatter = DMatrix::zeros(k, k);
    let mut sample = DMatrix::zeros(t, n);
    let mut rng = SmallRng::seed_from_u64(seed);
    for d in 1..=draws {
        for i in (0..t).step_by(block) {
            let mut pos = rng.random_range(0..t);
            for j in i..i + block.min(t - i) {
                sample.row_mut(j).copy_from(&returns.row(pos));
                pos = (pos + 1) % t;
            }
        }
        let model = crate::fit(&sample, config).map_err(|e| format!("bootstrap draw {d}: {e}"))?;
        if !model.converged {
            return Err(format!("bootstrap draw {d} did not converge"));
        }
        let p = model.params;
        let delta = nalgebra::DVector::from_column_slice(&[p.a, p.b, p.g][..k]) - &avg;
        avg += &delta / d as f64;
        scatter.ger((d - 1) as f64 / d as f64, &delta, &delta, 1.);
    }
    Ok(scatter / (draws - 1) as f64)
}
