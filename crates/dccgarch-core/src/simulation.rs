use crate::{DMatrix, Fit, Law, Risk};
use rand::{SeedableRng, rngs::SmallRng};
use rand_distr::{ChiSquared, Distribution, Exp1, StandardNormal};
use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

#[derive(Debug)]
pub struct Scenario {
    /// Covariance of the single period at this horizon.
    pub covariance: DMatrix<f64>,
    /// Loss on the sum of period returns up to this horizon.
    pub cumulative: Risk,
}

impl Fit {
    /// Joint paths with daily GARCH and DCC feedback. Empirical margins are
    /// re-centered and scaled to unit variance before inverse-CDF sampling.
    pub fn simulate(
        &self,
        weights: &[f64],
        confidence: f64,
        h: usize,
        paths: usize,
        seed: u64,
    ) -> Result<Vec<Scenario>, String> {
        let n = self.margins.len();
        if weights.len() != n
            || !weights.iter().all(|x| x.is_finite())
            || !(0.5..1.).contains(&confidence)
            || h == 0
            || paths < 2
        {
            return Err("check portfolio weights, confidence, paths and horizon".into());
        }
        let mut rng = SmallRng::seed_from_u64(seed);
        let student = match self.config.law {
            Law::Student(df) => Some((
                ChiSquared::new(df).unwrap(),
                StudentsT::new(0., ((df - 2.) / df).sqrt(), df).unwrap(),
                df,
            )),
            _ => None,
        };
        let mut empirical = Vec::new();
        if self.config.copula {
            for m in &self.margins {
                let mut x = m.z.clone();
                x.sort_unstable_by(f64::total_cmp);
                let mean = x.iter().sum::<f64>() / x.len() as f64;
                let sd =
                    (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
                for v in &mut x {
                    *v = (*v - mean) / sd
                }
                empirical.push(x);
            }
        }
        let mut losses = (0..h)
            .map(|_| Vec::with_capacity(paths))
            .collect::<Vec<_>>();
        let mut cov = vec![DMatrix::<f64>::zeros(n, n); h];
        let mut mean = vec![vec![0.; n]; h];
        let c = self.intercept();
        let p = self.params;
        let mut q = self.next_q.clone();
        // All paths start from the same conditional covariance.
        let initial = q.clone().cholesky().ok_or("singular forecast state")?.l();
        let mut l = q.clone();
        let mut var = vec![0.; n];
        let mut normals = vec![0.; n];
        let mut z = vec![0.; n];
        let mut returns = vec![0.; n];
        for _ in 0..paths {
            q.copy_from(&self.next_q);
            for (v, m) in var.iter_mut().zip(&self.margins) {
                *v = m.next
            }
            let mut loss = 0.;
            for step in 0..h {
                let multiplier = if let Some((chi, _, df)) = &student {
                    ((df - 2.) / chi.sample(&mut rng)).sqrt()
                } else if self.config.law == Law::Laplace {
                    let w: f64 = Exp1.sample(&mut rng);
                    w.sqrt()
                } else {
                    1.
                };
                for i in 0..n {
                    normals[i] = StandardNormal.sample(&mut rng);
                    let mut draw = 0.;
                    for j in 0..=i {
                        if step == 0 {
                            draw += initial[(i, j)] * normals[j];
                            continue;
                        }
                        let mut v = q[(i, j)];
                        for k in 0..j {
                            v -= l[(i, k)] * l[(j, k)]
                        }
                        l[(i, j)] = if i == j { v.sqrt() } else { v / l[(j, j)] };
                        draw += l[(i, j)] * normals[j];
                    }
                    z[i] = multiplier * draw / q[(i, i)].sqrt();
                    if !z[i].is_finite() {
                        return Err("nonfinite simulated innovation".into());
                    }
                    let shock = if self.config.copula {
                        let u = if let Some((_, t, _)) = &student {
                            t.cdf(z[i])
                        } else {
                            Normal::standard().cdf(z[i])
                        };
                        let x = &empirical[i];
                        x[((u * x.len() as f64) as usize).min(x.len() - 1)]
                    } else {
                        z[i]
                    };
                    let r = var[i].sqrt() * shock;
                    returns[i] = r;
                    let m = &self.margins[i];
                    var[i] = m.omega + m.alpha * r * r + m.beta * var[i];
                    loss -= weights[i] * r;
                    mean[step][i] += r;
                    for j in 0..=i {
                        cov[step][(i, j)] += r * returns[j];
                        if step + 1 == h {
                            continue;
                        }
                        q[(i, j)] = c[(i, j)]
                            + p.a * z[i] * z[j]
                            + p.b * q[(i, j)]
                            + p.g * z[i].min(0.) * z[j].min(0.);
                    }
                }
                if !loss.is_finite() {
                    return Err("simulated loss overflow".into());
                }
                losses[step].push(loss);
            }
        }
        let count = paths as f64;
        let tail = count * (1. - confidence);
        let k = tail.floor() as usize;
        let mut result = Vec::with_capacity(h);
        for ((mut covariance, mu), mut samples) in cov.into_iter().zip(mean).zip(losses) {
            for i in 0..n {
                for j in 0..=i {
                    covariance[(i, j)] =
                        (covariance[(i, j)] - mu[i] * mu[j] / count) / (count - 1.);
                }
            }
            covariance.fill_upper_triangle_with_lower_triangle();
            samples.sort_unstable_by(|x, y| y.total_cmp(x));
            let var = samples[k];
            let es = (samples[..k].iter().sum::<f64>() + tail.fract() * var) / tail;
            let avg = samples.iter().sum::<f64>() / count;
            let volatility =
                (samples.iter().map(|x| (x - avg).powi(2)).sum::<f64>() / (count - 1.)).sqrt();
            if !volatility.is_finite()
                || !es.is_finite()
                || !covariance.iter().all(|x| x.is_finite())
            {
                return Err("simulation moment overflow".into());
            }
            result.push(Scenario {
                covariance,
                cumulative: Risk {
                    volatility,
                    var,
                    es,
                },
            });
        }
        Ok(result)
    }
}
