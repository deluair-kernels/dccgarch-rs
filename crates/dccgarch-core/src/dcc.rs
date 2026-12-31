use crate::{
    DMatrix, Law,
    law::Density,
    margin::{self, Margin},
    pair_nll,
};
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Estimator {
    /// One dense Cholesky factorization per observation.
    Full,
    /// Average over all unordered asset pairs.
    AllPairs,
    /// Average over consecutive columns. Ordering affects the estimate.
    Adjacent,
}
#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub estimator: Estimator,
    pub law: Law,
    pub asymmetric: bool,
    /// Empirical marginal CDFs with mid-ranks. Gaussian or Student only.
    pub copula: bool,
    /// None selects Ledoit-Wolf, Some(0.) uses the sample correlation.
    pub shrinkage: Option<f64>,
    pub max_iter: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            estimator: Estimator::Adjacent,
            law: Law::Gaussian,
            asymmetric: false,
            copula: false,
            shrinkage: None,
            max_iter: 200,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Params {
    pub a: f64,
    pub b: f64,
    pub g: f64,
}

#[derive(Debug)]
pub struct Fit {
    pub params: Params,
    pub margins: Vec<Margin>,
    pub target: DMatrix<f64>,
    pub negative_target: DMatrix<f64>,
    pub next_q: DMatrix<f64>,
    pub shrinkage: f64,
    pub converged: bool,
    /// Total over dates, averaged across pairs for composite estimation.
    pub nll: f64,
    pub config: Config,
    pub asymmetry_bound: f64,
}

fn scores(z: &[f64], law: Law) -> Vec<f64> {
    let mut idx: Vec<_> = (0..z.len()).collect();
    idx.sort_unstable_by(|&i, &j| z[i].total_cmp(&z[j]));
    let mut out = vec![0.; z.len()];
    let mut start = 0;
    while start < z.len() {
        let mut end = start + 1;
        while end < z.len() && z[idx[end]] == z[idx[start]] {
            end += 1
        }
        let p = (start + end) as f64 / (2. * z.len() as f64);
        let s = match law {
            Law::Gaussian => Normal::standard().inverse_cdf(p),
            Law::Student(v) => StudentsT::new(0., ((v - 2.) / v).sqrt(), v)
                .unwrap()
                .inverse_cdf(p),
            _ => unreachable!(),
        };
        for &i in &idx[start..end] {
            out[i] = s
        }
        start = end;
    }
    out
}

/// Linear shrinkage toward identity on centered, unit-RMS columns.
pub fn correlation_target(
    data: &DMatrix<f64>,
    fixed: Option<f64>,
) -> Result<(DMatrix<f64>, f64), String> {
    let (t, n) = data.shape();
    if t < 2 || n < 2 || fixed.is_some_and(|s| !(0.0..=1.).contains(&s)) {
        return Err("invalid dimensions or shrinkage".into());
    }
    let mut x = data.clone();
    let mut norms = vec![0.; t];
    for mut col in x.column_iter_mut() {
        let mean = col.sum() / t as f64;
        col.add_scalar_mut(-mean);
        let scale = (col.norm_squared() / t as f64).sqrt();
        if !scale.is_finite() || scale == 0. {
            return Err("constant or nonfinite innovations".into());
        }
        col /= scale;
        for (s, v) in norms.iter_mut().zip(col.iter()) {
            *s += v * v
        }
    }
    let mut r = x.tr_mul(&x) / t as f64;
    let norm = r.norm_squared();
    let lambda = fixed.unwrap_or_else(|| {
        let delta = norm - n as f64;
        if delta <= 0. {
            1.
        } else {
            ((norms.iter().map(|x| x * x).sum::<f64>() / t as f64 - norm) / (t as f64 * delta))
                .clamp(0., 1.)
        }
    });
    r *= 1. - lambda;
    r.fill_diagonal(1.);
    if r.clone().cholesky().is_none() {
        return Err("singular target, use positive shrinkage".into());
    }
    Ok((r, lambda))
}

struct Problem {
    z: DMatrix<f64>,
    s: DMatrix<f64>,
    neg: DMatrix<f64>,
    bound: f64,
    pairs: Vec<(usize, usize)>,
    cfg: Config,
    offset: f64,
}
impl Problem {
    fn new(m: &[Margin], cfg: Config) -> Result<(Self, f64), String> {
        let n = m.len();
        let t = m[0].z.len();
        let mut z = DMatrix::zeros(t, n);
        let mut offset = 0.;
        let univ = Density::new(cfg.law, 1);
        let mut pairs = Vec::new();
        for (j, margin) in m.iter().enumerate() {
            if cfg.copula {
                z.column_mut(j).copy_from_slice(&scores(&margin.z, cfg.law))
            } else {
                z.column_mut(j).copy_from_slice(&margin.z)
            }
            match cfg.estimator {
                Estimator::AllPairs => pairs.extend((0..j).map(|i| (i, j))),
                Estimator::Adjacent if j > 0 => pairs.push((j - 1, j)),
                _ => (),
            }
        }
        if cfg.copula {
            let marginal: Vec<f64> = z
                .column_iter()
                .map(|c| c.iter().map(|x| univ.nll(0., x * x)).sum())
                .collect();
            offset = if pairs.is_empty() {
                marginal.iter().sum()
            } else {
                pairs
                    .iter()
                    .map(|&(i, j)| marginal[i] + marginal[j])
                    .sum::<f64>()
                    / pairs.len() as f64
            };
        }
        let (s, lambda) = correlation_target(&z, cfg.shrinkage)?;
        let (neg, bound) = if cfg.asymmetric {
            let u = z.map(|v| v.min(0.));
            let neg = u.tr_mul(&u) / t as f64;
            let inv = s
                .clone()
                .cholesky()
                .unwrap()
                .l()
                .try_inverse()
                .ok_or("singular target")?;
            let bound = (&inv * &neg * inv.transpose())
                .symmetric_eigen()
                .eigenvalues
                .max();
            (neg, bound)
        } else {
            (DMatrix::zeros(n, n), 0.)
        };
        Ok((
            Self {
                z,
                s,
                neg,
                bound,
                pairs,
                cfg,
                offset,
            },
            lambda,
        ))
    }
    fn loss(&self, p: Params) -> f64 {
        if p.a < 0. || p.b < 0. || p.g < 0. || p.a + p.b + p.g * self.bound >= 1. - 1e-10 {
            return f64::INFINITY;
        }
        let value = if self.pairs.is_empty() {
            self.full(p, None)
        } else {
            let d = Density::new(self.cfg.law, 2);
            let total = self.pair_sum(&self.pairs, p, &d);
            total / self.pairs.len() as f64
        } - self.offset;
        if value.is_finite() {
            value
        } else {
            f64::INFINITY
        }
    }
    // Fixed split order keeps the objective independent of thread scheduling.
    fn pair_sum(&self, pairs: &[(usize, usize)], p: Params, d: &Density) -> f64 {
        if pairs.len() <= 16 {
            return pairs
                .iter()
                .map(|&(i, j)| self.pair(i, j, p, d, None))
                .sum();
        }
        let (x, y) = pairs.split_at(pairs.len() / 2);
        let (a, b) = rayon::join(|| self.pair_sum(x, p, d), || self.pair_sum(y, p, d));
        a + b
    }
    fn pair(
        &self,
        i: usize,
        j: usize,
        p: Params,
        d: &Density,
        mut daily: Option<&mut [f64]>,
    ) -> f64 {
        let x = self.z.column(i);
        let y = self.z.column(j);
        let rho = self.s[(i, j)];
        if daily.is_none() && p.g == 0. && self.cfg.law == Law::Gaussian {
            return pair_nll(x.as_slice(), y.as_slice(), rho, p.a, p.b)
                + x.len() as f64 * (2. * std::f64::consts::PI).ln();
        }
        let c = 1. - p.a - p.b;
        let (cx, cy, cxy) = (
            c - p.g * self.neg[(i, i)],
            c - p.g * self.neg[(j, j)],
            c * rho - p.g * self.neg[(i, j)],
        );
        let (mut xx, mut yy, mut xy, mut sum) = (1.0_f64, 1.0_f64, rho, 0.);
        for (t, (&v, &w)) in x.iter().zip(y.iter()).enumerate() {
            let r = xy / (xx * yy).sqrt();
            let det = 1. - r * r;
            let value = d.nll(det.ln(), (v * v + w * w - 2. * r * v * w) / det);
            if let Some(ref mut out) = daily {
                out[t] += value
            }
            sum += value;
            let (u, h) = (v.min(0.), w.min(0.));
            xx = cx + p.a * v * v + p.b * xx + p.g * u * u;
            yy = cy + p.a * w * w + p.b * yy + p.g * h * h;
            xy = cxy + p.a * v * w + p.b * xy + p.g * u * h;
        }
        sum
    }
    fn intercept(&self, p: Params) -> DMatrix<f64> {
        &self.s * (1. - p.a - p.b) - &self.neg * p.g
    }
    fn full(&self, p: Params, mut daily: Option<&mut [f64]>) -> f64 {
        let n = self.s.nrows();
        let density = Density::new(self.cfg.law, n);
        let mut q = self.s.clone();
        let c = self.intercept(p);
        let mut l = DMatrix::zeros(n, n);
        let mut y = vec![0.; n];
        let mut sum = 0.;
        for (t, row) in self.z.row_iter().enumerate() {
            // Solve L y = diag(Q)^0.5 z directly, avoiding the construction of R.
            let mut ld = 0.;
            let mut norm = 0.;
            for j in 0..n {
                let diag = q[(j, j)];
                y[j] = row[j] * diag.sqrt();
                for i in j..n {
                    let mut v = q[(i, j)];
                    for k in 0..j {
                        v -= l[(i, k)] * l[(j, k)]
                    }
                    if i == j {
                        if v <= 0. {
                            return f64::INFINITY;
                        }
                        ld += (v / diag).ln();
                        l[(j, j)] = v.sqrt();
                    } else {
                        l[(i, j)] = v / l[(j, j)]
                    }
                    q[(i, j)] = c[(i, j)]
                        + p.a * row[i] * row[j]
                        + p.b * q[(i, j)]
                        + p.g * row[i].min(0.) * row[j].min(0.);
                }
                for k in 0..j {
                    y[j] -= l[(j, k)] * y[k]
                }
                y[j] /= l[(j, j)];
                norm += y[j] * y[j];
            }
            let value = density.nll(ld, norm);
            if let Some(ref mut out) = daily {
                out[t] = value
            }
            sum += value;
        }
        sum
    }
    fn last(&self, p: Params) -> DMatrix<f64> {
        let mut q = self.s.clone();
        let c = self.intercept(p);
        let n = q.nrows();
        q.as_mut_slice()
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(j, col)| {
                for i in j..n {
                    let mut v = col[i];
                    for (&x, &y) in self.z.column(i).iter().zip(self.z.column(j).iter()) {
                        v = c[(i, j)] + p.a * x * y + p.b * v + p.g * x.min(0.) * y.min(0.);
                    }
                    col[i] = v;
                }
            });
        q.fill_upper_triangle_with_lower_triangle();
        q
    }
}

// Nelder-Mead on (news, persistence, generalized negative-news contribution).
// Reflect negative coordinates to allow optima on the axes.
fn minimize(pb: &Problem, start: [f64; 3]) -> (Params, f64, bool) {
    let dim = if pb.cfg.asymmetric && pb.bound > 0. {
        3
    } else {
        2
    };
    let decode = |x: [f64; 3]| Params {
        a: x[0].abs(),
        b: x[1].abs(),
        g: if dim == 3 { x[2].abs() / pb.bound } else { 0. },
    };
    let score = |x| (x, pb.loss(decode(x)));
    let mut simplex = vec![score(start)];
    for i in 0..dim {
        let mut x = start;
        x[i] += if i == 1 { -0.09 } else { 0.02 };
        simplex.push(score(x));
    }
    let mut ok = false;
    for _ in 0..pb.cfg.max_iter {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (best, f) = simplex[0];
        if !f.is_finite() {
            break;
        }
        if simplex[dim].1 - f < 1e-10 * (1. + f.abs())
            && simplex
                .iter()
                .all(|(x, _)| (0..dim).all(|i| (x[i] - best[i]).abs() < 1e-6))
        {
            ok = true;
            break;
        }
        let center: [f64; 3] = std::array::from_fn(|i| {
            simplex[..dim].iter().map(|s| s.0[i]).sum::<f64>() / dim as f64
        });
        let worst = simplex[dim];
        let trial = |s: f64| {
            score(std::array::from_fn(|i| {
                center[i] + s * (center[i] - worst.0[i])
            }))
        };
        let r = trial(1.);
        if r.1 < f {
            let e = trial(2.);
            simplex[dim] = if e.1 < r.1 { e } else { r };
        } else if r.1 < simplex[dim - 1].1 {
            simplex[dim] = r
        } else {
            let c = trial(if r.1 < worst.1 { 0.5 } else { -0.5 });
            if c.1 < r.1.min(worst.1) {
                simplex[dim] = c
            } else {
                for v in &mut simplex[1..] {
                    *v = score(std::array::from_fn(|i| 0.5 * (v.0[i] + best[i])))
                }
            }
        }
    }
    let (x, f) = simplex
        .into_iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    (decode(x), f, ok)
}

/// Rows are dates, columns are zero-mean returns in consistent units.
pub fn fit(data: &DMatrix<f64>, config: Config) -> Result<Fit, String> {
    config.law.validate()?;
    if config.max_iter == 0
        || data.ncols() < 2
        || data.nrows() < 4
        || (config.copula && config.law == Law::Laplace)
    {
        return Err("need T >= 4, N >= 2, positive iteration limit and supported copula".into());
    }
    let margins: Vec<_> = (0..data.ncols())
        .into_par_iter()
        .map(|j| margin::fit(data.column(j).as_slice()).map_err(|e| format!("column {j}: {e}")))
        .collect::<Result<_, _>>()?;
    let (pb, shrinkage) = Problem::new(&margins, config)?;
    let mut best = (Params::default(), pb.loss(Params::default()), true);
    for start in [[0.03, 0.90, 0.02], [0.15, 0.45, 0.08]] {
        let opt = minimize(&pb, start);
        if opt.1 < best.1 {
            best = opt
        }
    }
    let (params, nll, ok) = best;
    if !nll.is_finite() {
        return Err("no finite likelihood (check for zero Laplace observations)".into());
    }
    let next_q = pb.last(params);
    let converged = ok && margins.iter().all(|m| m.converged);
    Ok(Fit {
        params,
        margins,
        target: pb.s,
        negative_target: pb.neg,
        next_q,
        shrinkage,
        converged,
        nll,
        config,
        asymmetry_bound: pb.bound,
    })
}

pub(crate) fn normalize(q: &DMatrix<f64>) -> DMatrix<f64> {
    let scale = q.diagonal().map(|x| 1. / x.sqrt());
    DMatrix::from_fn(q.nrows(), q.ncols(), |i, j| {
        if i == j {
            1.
        } else {
            (q[(i, j)] * (scale[i] * scale[j])).clamp(-1., 1.)
        }
    })
}

impl Fit {
    /// Conditional stage-two sandwich covariance in (a,b[,g]) order.
    /// Margins, empirical transforms and targets are held fixed. Bartlett
    /// lag zero gives the date-clustered outer product of scores.
    pub fn parameter_covariance(&self, lags: usize) -> Result<DMatrix<f64>, String> {
        if !self.converged {
            return Err("fit has not converged".into());
        }
        if lags >= self.margins[0].z.len() {
            return Err("HAC lag must be below sample length".into());
        }
        let (pb, _) = Problem::new(&self.margins, self.config)?;
        let k = if self.config.asymmetric { 3 } else { 2 };
        let p = self.params;
        let slack = 1. - p.a - p.b - p.g * pb.bound;
        let mut step = [0.; 3];
        for (j, &v) in [p.a, p.b, p.g].iter().take(k).enumerate() {
            let scale = if j == 2 { pb.bound } else { 1. };
            if scale <= 0. || (v * scale).min(slack) < 1e-5 {
                return Err("nonregular DCC boundary".into());
            }
            step[j] = 1e-5_f64.min(0.1 * (v * scale).min(slack)) / scale;
        }
        // Per-date contributions, aggregated across pairs before forming
        // the meat. Constant copula offsets cancel from every difference.
        let t = pb.z.nrows();
        let evaluate = |i: usize, u: f64, j: usize, v: f64| {
            let mut x = [p.a, p.b, p.g];
            x[i] += u * step[i];
            x[j] += v * step[j];
            let theta = Params {
                a: x[0],
                b: x[1],
                g: x[2],
            };
            let mut out = vec![0.; t];
            if pb.pairs.is_empty() {
                if !pb.full(theta, Some(&mut out)).is_finite() {
                    out.fill(f64::NAN)
                }
            } else {
                let density = Density::new(pb.cfg.law, 2);
                for &(i, j) in &pb.pairs {
                    pb.pair(i, j, theta, &density, Some(&mut out));
                }
                for x in &mut out {
                    *x /= pb.pairs.len() as f64
                }
            }
            out
        };
        let base = evaluate(0, 0., 0, 0.);
        let mut score = DMatrix::zeros(t, k);
        let mut h = DMatrix::zeros(k, k);
        for i in 0..k {
            let plus = evaluate(i, 1., 0, 0.);
            let minus = evaluate(i, -1., 0, 0.);
            for d in 0..t {
                score[(d, i)] = (plus[d] - minus[d]) / (2. * step[i]);
                h[(i, i)] += ((plus[d] - base[d]) + (minus[d] - base[d])) / step[i].powi(2);
            }
            for j in 0..i {
                let pp = evaluate(i, 1., j, 1.);
                let pm = evaluate(i, 1., j, -1.);
                let mp = evaluate(i, -1., j, 1.);
                let mm = evaluate(i, -1., j, -1.);
                h[(i, j)] = (0..t)
                    .map(|d| (pp[d] - pm[d]) - (mp[d] - mm[d]))
                    .sum::<f64>()
                    / (4. * step[i] * step[j]);
                h[(j, i)] = h[(i, j)];
            }
        }
        if !h.iter().all(|x: &f64| x.is_finite()) {
            return Err("nonfinite curvature".into());
        }
        let eig = h.clone().symmetric_eigen().eigenvalues;
        if eig.min() <= eig.max() * 1e-10 {
            return Err("weak or indefinite curvature".into());
        }
        let inv = h.cholesky().ok_or("singular Hessian")?.inverse();
        let cov = &inv * crate::diagnostics::hac(&score, lags)? * inv.transpose();
        if cov.diagonal().min() < 0. || !cov.iter().all(|v| v.is_finite()) {
            return Err("invalid score covariance".into());
        }
        Ok(cov)
    }

    pub(crate) fn intercept(&self) -> DMatrix<f64> {
        &self.target * (1. - self.params.a - self.params.b) - &self.negative_target * self.params.g
    }
    /// Stream in-sample conditional correlations in chronological order.
    /// Copula models return latent correlations. The matrix is reused each date.
    pub fn filtered_correlations(&self, mut visit: impl FnMut(usize, &DMatrix<f64>)) {
        let mut q = self.target.clone();
        let c = self.intercept();
        let mut r = q.clone();
        let n = q.nrows();
        let mut scale = vec![0.; n];
        let Params { a, b, g } = self.params;
        let latent: Vec<_> = if self.config.copula {
            self.margins
                .iter()
                .map(|m| scores(&m.z, self.config.law))
                .collect()
        } else {
            Vec::new()
        };
        let mut z = vec![0.; n];
        for (t, _) in self.margins[0].z.iter().enumerate() {
            for i in 0..n {
                scale[i] = 1. / q[(i, i)].sqrt();
                z[i] = if self.config.copula {
                    latent[i][t]
                } else {
                    self.margins[i].z[t]
                };
            }
            for j in 0..n {
                for i in j..n {
                    let v = q[(i, j)];
                    r[(i, j)] = if i == j {
                        1.
                    } else {
                        (v * (scale[i] * scale[j])).clamp(-1., 1.)
                    };
                    r[(j, i)] = r[(i, j)];
                    q[(i, j)] =
                        c[(i, j)] + a * z[i] * z[j] + b * v + g * z[i].min(0.) * z[j].min(0.);
                }
            }
            visit(t, &r);
        }
    }
    /// One-step exact, then plug-in conditional second moments. Copula correlations
    /// are latent. Use simulate for empirical-margin return covariance.
    pub fn correlations(&self, h: usize) -> Vec<DMatrix<f64>> {
        let mut q = self.next_q.clone();
        let c = self.intercept();
        let Params { a, b, g } = self.params;
        (0..h)
            .map(|_| {
                let r = normalize(&q);
                for ((v, &s), &rho) in q.iter_mut().zip(c.iter()).zip(r.iter()) {
                    let neg = if g > 0. {
                        ((1. - rho * rho).sqrt() + rho * (-rho).acos()) / std::f64::consts::TAU
                    } else {
                        0.
                    };
                    *v = s + a * rho + b * *v + g * neg;
                }
                r
            })
            .collect()
    }
    /// Conditional return covariance for each period, starting one step ahead.
    pub fn forecast(&self, h: usize) -> Result<Vec<DMatrix<f64>>, String> {
        if self.config.copula {
            return Err("use simulate for empirical copula margins".into());
        }
        let mut out = self.correlations(h);
        let variance: Vec<_> = self.margins.iter().map(|m| m.forecast(h)).collect();
        for (k, cov) in out.iter_mut().enumerate() {
            for j in 0..cov.ncols() {
                for i in 0..cov.nrows() {
                    cov[(i, j)] *= variance[i][k].sqrt() * variance[j][k].sqrt()
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn panel(t: usize, n: usize) -> DMatrix<f64> {
        let levels: Vec<Vec<f64>> = include_str!("../../../benchmarks/sveny.csv")
            .lines()
            .skip(1)
            .map(|line| {
                line.split(',')
                    .skip(1)
                    .map(|x| x.parse().unwrap())
                    .collect()
            })
            .collect();
        // Overlapping windows of observed yield changes for dimension stress tests.
        DMatrix::from_fn(t, n, |i, j| {
            let k = i + j / 30;
            levels[k + 1][j % 30] - levels[k][j % 30]
        })
    }
    #[test]
    fn bivariate_objectives_agree() {
        let data = panel(130, 30);
        let m: Vec<_> = [0, 29]
            .iter()
            .map(|&j| margin::fit(data.column(j).as_slice()).unwrap())
            .collect();
        for law in [Law::Gaussian, Law::Student(6.), Law::Laplace] {
            for copula in [false, true] {
                if copula && law == Law::Laplace {
                    continue;
                }
                let (mut pb, _) = Problem::new(
                    &m,
                    Config {
                        law,
                        copula,
                        asymmetric: true,
                        ..Config::default()
                    },
                )
                .unwrap();
                for g in [0., 0.03 / pb.bound] {
                    let p = Params { a: 0.04, b: 0.8, g };
                    let pair = pb.loss(p);
                    pb.pairs.clear();
                    let full = pb.loss(p);
                    assert!((pair - full).abs() < 1e-9, "{pair} {full}");
                    pb.pairs.push((0, 1));
                }
            }
        }
    }
    #[test]
    fn adcc_filter_forecast_and_paths() {
        let data = panel(180, 5);
        let f = fit(
            &data,
            Config {
                asymmetric: true,
                estimator: Estimator::AllPairs,
                law: Law::Student(8.),
                ..Config::default()
            },
        )
        .unwrap();
        let p = f.params;
        assert!(p.a + p.b + f.asymmetry_bound * p.g < 1.);
        let c = f.intercept();
        assert!(c.clone().cholesky().is_some());
        let mut q = f.target.clone();
        f.filtered_correlations(|t, r| {
            assert!((normalize(&q) - r).amax() < 1e-12);
            let x = nalgebra::DVector::from_fn(5, |i, _| f.margins[i].z[t]);
            let u = x.map(|v| v.min(0.));
            q = &c + p.b * &q + p.a * &x * x.transpose() + p.g * &u * u.transpose();
        });
        assert!((q - &f.next_q).amax() < 1e-12);
        let forecasts = f.forecast(4).unwrap();
        for (k, cov) in forecasts.iter().enumerate() {
            assert!(cov.clone().cholesky().is_some());
            assert_eq!(cov[(0, 1)], cov[(1, 0)]);
            assert!((cov[(1, 1)] - f.margins[1].forecast(4)[k]).abs() < 1e-12);
        }
        let paths = f.simulate(&[0.2; 5], 0.95, 2, 20000, 123).unwrap();
        assert!((paths[0].covariance[(2, 2)] / forecasts[0][(2, 2)] - 1.).abs() < 0.06);
        assert!(paths[1].cumulative.es >= paths[1].cumulative.var);
    }
    #[test]
    fn empirical_copula_paths() {
        for law in [Law::Gaussian, Law::Student(5.)] {
            let f = fit(
                &panel(120, 3),
                Config {
                    copula: true,
                    law,
                    ..Config::default()
                },
            )
            .unwrap();
            assert!(f.forecast(1).is_err());
            let a = f.simulate(&[0.5, 0.3, 0.2], 0.975, 3, 400, 4).unwrap();
            assert_eq!(a.len(), 3);
            assert!(a.iter().all(|x| x.covariance.clone().cholesky().is_some()
                && x.cumulative.es >= x.cumulative.var));
        }
    }
    #[test]
    fn wide_panel() {
        let model = fit(&panel(120, 500), Config::default()).unwrap();
        assert!(model.shrinkage > 0. && model.nll.is_finite());
        assert!(model.forecast(1).unwrap().remove(0).cholesky().is_some());
    }
    #[test]
    fn invalid_inputs() {
        let data = panel(15, 3);
        for config in [
            Config {
                law: Law::Student(2.),
                ..Config::default()
            },
            Config {
                shrinkage: Some(-0.1),
                ..Config::default()
            },
            Config {
                law: Law::Laplace,
                copula: true,
                ..Config::default()
            },
        ] {
            assert!(fit(&data, config).is_err());
        }
    }
}
