//! Generalized orthogonal GARCH with constant asset loadings.
use crate::margin::{self, Margin};
use nalgebra::{DMatrix, DVector};
use rand::{SeedableRng, rngs::SmallRng};
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use std::f64::consts::FRAC_PI_2;

#[derive(Clone, Copy, Debug)]
pub enum Ica {
    /// Symmetric tanh fixed points. Tolerance measures 1 - |cosine|.
    FastIca { max_iter: usize, tol: f64 },
    /// Gaussian replication in whitened units. Noise is a standard deviation.
    Radical {
        sweeps: usize,
        angles: usize,
        replicas: usize,
        noise: f64,
        seed: u64,
    },
}

#[derive(Clone, Debug)]
pub struct GoGarch {
    pub mean: DVector<f64>,
    /// Centered returns = factors times mixing transpose.
    pub mixing: DMatrix<f64>,
    pub factors: DMatrix<f64>,
    pub margins: Vec<Margin>,
    pub iterations: usize,
    /// RADICAL converges when a complete sweep makes no grid rotations.
    pub converged: bool,
}

impl GoGarch {
    /// Conditional covariance for each step 1 through h.
    pub fn forecast(&self, h: usize) -> Vec<DMatrix<f64>> {
        let variances: Vec<_> = self.margins.iter().map(|m| m.forecast(h)).collect();
        let transposed = self.mixing.transpose();
        let mut scaled = transposed.clone();
        (0..h)
            .map(|k| {
                for (i, v) in variances.iter().enumerate() {
                    scaled.row_mut(i).copy_from(&transposed.row(i));
                    scaled.row_mut(i).scale_mut(v[k].sqrt());
                }
                scaled.tr_mul(&scaled)
            })
            .collect()
    }
}

/// Whiten the numerical column space using a thin SVD. Inspect convergence before use.
pub fn fit(returns: &DMatrix<f64>, method: Ica) -> Result<GoGarch, String> {
    let (t, n) = returns.shape();
    if t < 4 || n < 2 || returns.iter().any(|x| !x.is_finite()) {
        return Err("GO-GARCH requires finite T by N returns, T >= 4 and N >= 2".into());
    }
    let mean = returns.row_mean().transpose();
    let mut centered = returns.clone();
    for (mut col, mu) in centered.column_iter_mut().zip(mean.iter()) {
        if col.iter().all(|v| *v == col[0]) {
            return Err("constant return series".into());
        }
        col.add_scalar_mut(-mu);
    }
    if !centered.iter().all(|x| x.is_finite()) {
        return Err("centering overflow".into());
    }
    let svd = centered
        .try_svd(true, true, 5. * f64::EPSILON, 100 * t.min(n))
        .ok_or("whitening SVD failed")?;
    let root = (t as f64).sqrt();
    let d = svd.singular_values;
    let cutoff = d[0] * t.max(n) as f64 * f64::EPSILON;
    let rank = d.iter().take_while(|&&v| v > cutoff).count();
    if rank < 2 {
        return Err("GO-GARCH requires at least two independent factors".into());
    }
    let z = svd.u.unwrap().columns(0, rank) * root;
    let mut r = svd.v_t.unwrap().rows(0, rank).into_owned();
    for (mut row, &sigma) in r.row_iter_mut().zip(d.iter()) {
        row.scale_mut(sigma)
    }
    let (rotation, iterations, converged) = match method {
        Ica::FastIca { max_iter, tol } => fast_ica(&z, max_iter, tol)?,
        Ica::Radical {
            sweeps,
            angles,
            replicas,
            noise,
            seed,
        } => radical(&z, sweeps, angles, replicas, noise, seed)?,
    };
    let factors = z * &rotation;
    let mixing = r.tr_mul(&rotation) / root;
    let margins = factors
        .as_slice()
        .par_chunks_exact(t)
        .map(margin::fit)
        .collect::<Result<_, _>>()?;
    Ok(GoGarch {
        mean,
        mixing,
        factors,
        margins,
        iterations,
        converged,
    })
}

fn normal_stream(seed: u64) -> impl FnMut() -> f64 {
    let mut rng = SmallRng::seed_from_u64(seed);
    move || StandardNormal.sample(&mut rng)
}

fn fast_ica(
    z: &DMatrix<f64>,
    max_iter: usize,
    tol: f64,
) -> Result<(DMatrix<f64>, usize, bool), String> {
    if max_iter == 0 || !(0. < tol && tol < 1.) {
        return Err("invalid FastICA iteration limit or tolerance".into());
    }
    let (t, n) = z.shape();
    let mut normal = normal_stream(0);
    let mut w = DMatrix::from_fn(n, n, |_, _| normal()).qr().q();
    let mut g = DMatrix::zeros(t, n);
    for iter in 1..=max_iter {
        g.gemm(1., z, &w, 0.);
        g.apply(|v| *v = v.tanh());
        // Omit the common 1/T factor, which cancels in the polar decomposition.
        let mut update = z.tr_mul(&g);
        for j in 0..n {
            let derivative = t as f64 - g.column(j).norm_squared();
            update.column_mut(j).axpy(-derivative, &w.column(j), 1.);
        }
        let svd = update
            .try_svd_unordered(true, true, f64::EPSILON * 5., 100 * n)
            .ok_or("FastICA polar decomposition failed")?;
        if svd.singular_values.min() <= f64::EPSILON * t as f64 {
            return Err("degenerate FastICA update".into());
        }
        let next = svd.u.unwrap() * svd.v_t.unwrap();
        let converged = (0..n).all(|i| 1. - w.column(i).dot(&next.column(i)).abs() <= tol);
        w = next;
        if converged {
            return Ok((w, iter, true));
        }
    }
    Ok((w, max_iter, false))
}

fn rotate(matrix: &mut DMatrix<f64>, i: usize, j: usize, s: f64, c: f64) {
    let rows = matrix.nrows();
    let (left, right) = matrix.as_mut_slice().split_at_mut(j * rows);
    for (x, y) in left[i * rows..(i + 1) * rows].iter_mut().zip(right) {
        (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
    }
}

// Angle-independent normalization and bias terms drop out of the comparison.
fn entropy(samples: &mut [f64], spacing: usize) -> f64 {
    samples.sort_unstable_by(f64::total_cmp);
    samples
        .iter()
        .zip(&samples[spacing..])
        .map(|(lo, hi)| (hi - lo).max(f64::EPSILON).ln())
        .sum()
}

fn radical(
    z: &DMatrix<f64>,
    sweeps: usize,
    angles: usize,
    replicas: usize,
    noise: f64,
    seed: u64,
) -> Result<(DMatrix<f64>, usize, bool), String> {
    let (t, n) = z.shape();
    if sweeps == 0
        || angles < 2
        || replicas == 0
        || !noise.is_finite()
        || noise < 0.
        || (replicas > 1 && noise == 0.)
    {
        return Err("invalid RADICAL grid or replication controls".into());
    }
    let len = t
        .checked_mul(replicas)
        .ok_or("RADICAL sample size overflow")?;
    if len > isize::MAX as usize / 8 / n || angles > isize::MAX as usize / 16 {
        return Err("RADICAL workspace size overflow".into());
    }
    let spacing = (t as f64).sqrt().round() as usize;
    let mut normal = normal_stream(seed);
    let mut y = DMatrix::from_fn(len, n, |i, j| z[(i % t, j)] + noise * normal());
    if y.iter().any(|v| !v.is_finite()) {
        return Err("RADICAL jitter overflow".into());
    }
    let mut w = DMatrix::identity(n, n);
    let grid: Vec<_> = (0..angles)
        .map(|k| (FRAC_PI_2 * k as f64 / angles as f64).sin_cos())
        .collect();
    let mut u = vec![0.; len];
    let mut v = vec![0.; len];
    for iter in 1..=sweeps {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                let mut best = f64::INFINITY;
                let mut choice = 0;
                let a = y.column(i);
                let b = y.column(j);
                for (k, &(s, c)) in grid.iter().enumerate() {
                    for l in 0..len {
                        u[l] = c * a[l] - s * b[l];
                        v[l] = s * a[l] + c * b[l];
                    }
                    let score = entropy(&mut u, spacing) + entropy(&mut v, spacing);
                    if score < best {
                        best = score;
                        choice = k;
                    }
                }
                if choice != 0 {
                    let (s, c) = grid[choice];
                    rotate(&mut y, i, j, s, c);
                    rotate(&mut w, i, j, s, c);
                    changed = true;
                }
            }
        }
        if !changed {
            return Ok((w, iter, true));
        }
    }
    Ok((w, sweeps, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FAST: Ica = Ica::FastIca {
        max_iter: 100,
        tol: 1e-10,
    };

    #[test]
    fn separates_rotated_walsh_basis_and_projects_variance() {
        let basis = DMatrix::from_fn(64, 2, |i, j| if i & (1 << j) == 0 { 1. } else { -1. });
        let mut rotated = basis.clone();
        let (s, c) = std::f64::consts::FRAC_PI_8.sin_cos();
        rotate(&mut rotated, 0, 1, s, c);
        rotated.column_mut(0).scale_mut(3.);
        let x = rotated.add_scalar(2.);
        for method in [
            FAST,
            Ica::Radical {
                sweeps: 4,
                angles: 16,
                replicas: 3,
                noise: 0.02,
                seed: 1,
            },
        ] {
            let model = fit(&x, method).unwrap();
            assert!(model.converged);
            assert!((&model.factors * model.mixing.transpose() - &rotated).amax() < 1e-10);
            let corr = basis.tr_mul(&model.factors) / 64.;
            for col in corr.column_iter() {
                assert!(col.amax() > 0.99999);
            }
            let forecast = model.forecast(3);
            assert_eq!(forecast.len(), 3);
            for (i, h) in forecast.iter().enumerate() {
                let mut expected = DMatrix::zeros(2, 2);
                for (m, col) in model.margins.iter().zip(model.mixing.column_iter()) {
                    expected += col * col.transpose() * m.forecast(3)[i];
                }
                assert!((h - expected).amax() < 1e-10);
                assert!(h.clone().cholesky().is_some());
            }
        }
    }

    #[test]
    fn duplicate_asset_keeps_every_loading() {
        let x = DMatrix::from_fn(64, 3, |i, j| if i & (1 << (j % 2)) == 0 { 1. } else { -1. });
        let m = fit(&x, FAST).unwrap();
        assert_eq!(m.mixing.shape(), (3, 2));
        assert!((&m.factors * m.mixing.transpose() - x).amax() < 1e-10);
        let h = m.forecast(1);
        assert!((h[0].row(0) - h[0].row(2)).amax() < 1e-10);
    }

    #[test]
    fn rank_and_controls() {
        let x = DMatrix::from_fn(32, 2, |i, j| (i * (j + 1)) as f64);
        assert!(fit(&x, FAST).is_err());
        let y = x.map(|v| v.sin());
        assert!(
            fit(
                &y,
                Ica::FastIca {
                    max_iter: 0,
                    tol: 1e-6
                }
            )
            .is_err()
        );
        assert!(
            fit(
                &y,
                Ica::Radical {
                    sweeps: 1,
                    angles: 0,
                    replicas: 1,
                    noise: 0.,
                    seed: 0
                }
            )
            .is_err()
        );
    }
}
