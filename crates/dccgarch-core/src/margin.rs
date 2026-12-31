//! Zero-mean GARCH(1,1) fitted by Gaussian quasi-maximum likelihood.

/// Conditional variances are in squared input units.
#[derive(Clone, Debug)]
pub struct Margin {
    pub omega: f64,
    pub alpha: f64,
    pub beta: f64,
    /// One-step variance after processing the last observation.
    pub next: f64,
    /// In-sample standardized innovations, in time order.
    pub z: Vec<f64>,
    /// The winning candidate met the stopping criterion.
    pub converged: bool,
}

impl Margin {
    /// Expected conditional variances for horizons 1 through `h`.
    pub fn forecast(&self, h: usize) -> Vec<f64> {
        let mut v = self.next;
        (0..h)
            .map(|_| {
                let current = v;
                v = self.omega + (self.alpha + self.beta) * v;
                current
            })
            .collect()
    }
}

type Point = [f64; 3];

fn dot(x: Point, y: Point) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

const CAP: f64 = 1.0 - 1e-9;
const FLOOR: f64 = 1e-12;

// Softmax relative to the unallocated persistence; shift before exponentiation.
fn coefficients([log_w, u, v]: Point) -> Point {
    let m = u.max(v).max(0.);
    let (a, b) = ((u - m).exp(), (v - m).exp());
    let factor = CAP / ((-m).exp() + a + b);
    [FLOOR + log_w.exp(), a * factor, b * factor]
}

// Mean negative log likelihood without the Gaussian constant and its gradient.
// h[0] is fixed at unity after normalization, so all initial sensitivities vanish.
fn evaluate(squares: &[f64], p: Point) -> (f64, Point) {
    let [w, a, b] = coefficients(p);
    let mut h: f64 = 1.;
    let (mut dw, mut da, mut db) = (0., 0., 0.);
    let (mut f, mut gw, mut ga, mut gb) = (0., 0., 0., 0.);
    // Armijo comparisons near the optimum are sensitive to the last
    // few bits of the objective on long histories.
    let mut correction = 0.;
    for &x in squares {
        let inv = h.recip();
        let ratio = x * inv;
        let term = (h.ln() + ratio) - correction;
        let new_f = f + term;
        correction = (new_f - f) - term;
        f = new_f;
        let d = (1. - ratio) * inv;
        gw += d * dw;
        ga += d * da;
        gb += d * db;
        dw = 1. + b * dw;
        da = x + b * da;
        db = h + b * db;
        h = w + a * x + b * h;
    }
    let common = (a * ga + b * gb) / CAP;
    let c = 0.5 / squares.len() as f64;
    (
        c * f,
        [
            c * gw * (w - FLOOR),
            c * a * (ga - common),
            c * b * (gb - common),
        ],
    )
}

fn optimize(squares: &[f64], a: f64, b: f64) -> (f64, Point, bool) {
    let slack = CAP - a - b;
    let mut p = [(1. - a - b).ln(), (a / slack).ln(), (b / slack).ln()];
    let (mut f, mut g) = evaluate(squares, p);
    let identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let mut inverse = identity;
    for _ in 0..120 {
        if dot(g, g) <= 1e-16 {
            return (f, coefficients(p), true);
        }
        let mut direction = inverse.map(|row| -dot(row, g));
        if dot(direction, g) >= 0. {
            inverse = identity;
            direction = g.map(|x| -x);
        }
        // Bound displacement in log coordinates to avoid saturating the softmax.
        let mut step = (5. / dot(direction, direction).sqrt()).min(1.);
        let (new_p, new_f, new_g, s) = loop {
            let s = direction.map(|x| step * x);
            let q = std::array::from_fn(|i| p[i] + s[i]);
            let (value, gradient) = evaluate(squares, q);
            if value <= f + 1e-4 * dot(g, s) {
                break (q, value, gradient, s);
            }
            step *= 0.5;
            if step < 1e-16 {
                return (f, coefficients(p), false);
            }
        };
        let y = std::array::from_fn(|i| new_g[i] - g[i]);
        let ys = dot(y, s);
        // Inverse BFGS update, skipping nonpositive curvature.
        if ys > 1e-18 {
            let hy = inverse.map(|row| dot(row, y));
            let k = 1. + dot(y, hy) / ys;
            for i in 0..3 {
                for j in 0..3 {
                    inverse[i][j] += (k * s[i] * s[j] - hy[i] * s[j] - s[i] * hy[j]) / ys;
                }
            }
        }
        p = new_p;
        f = new_f;
        g = new_g;
    }
    (f, coefficients(p), false)
}

/// Fit a pre-centered series using two BFGS starts and a constant-variance
/// candidate. The first conditional variance is the sample second moment.
/// Check `converged` before using an estimate in production.
pub fn fit(x: &[f64]) -> Result<Margin, String> {
    if x.len() < 4 || !x.iter().all(|u| u.is_finite()) {
        return Err("GARCH requires at least four finite observations".into());
    }
    let peak = x.iter().fold(0.0_f64, |m, u| m.max(u.abs()));
    let rms = peak * (x.iter().map(|u| (u / peak).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
    let scale = rms * rms;
    if !scale.is_normal() {
        return Err("GARCH requires a nonzero representable second moment".into());
    }
    let squares: Vec<_> = x.iter().map(|u| (u / rms).powi(2)).collect();
    let mut best = (0.5, [1., 0., 0.], true);
    for (a, b) in [(0.05, 0.9), (0.25, 0.45)] {
        let candidate = optimize(&squares, a, b);
        if candidate.0 < best.0 {
            best = candidate;
        }
    }
    let (_, [w, alpha, beta], converged) = best;
    let mut h: f64 = 1.;
    let z = x
        .iter()
        .zip(squares)
        .map(|(u, square)| {
            let residual = (u / rms) / h.sqrt();
            h = w + alpha * square + beta * h;
            residual
        })
        .collect();
    let next = h * scale;
    let omega = w * scale;
    if !(next.is_finite() && next > 0. && omega.is_finite() && omega > 0.) {
        return Err("GARCH variance out of range, rescale input".into());
    }
    Ok(Margin {
        omega,
        alpha,
        beta,
        next,
        z,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_matches_central_difference() {
        let x = [0., 0.5, 0.25, 2., 1.25, 2.];
        let p = [-2., -0.8, 1.5];
        let (_, g) = evaluate(&x, p);
        for i in 0..3 {
            let mut q = p;
            q[i] += 1e-5;
            let plus = evaluate(&x, q).0;
            q[i] -= 2e-5;
            let minus = evaluate(&x, q).0;
            assert!(((plus - minus) / 2e-5 - g[i]).abs() < 1e-8);
        }
    }

    #[test]
    fn recursion_and_units() {
        let x = [1., -1., 1., -1., 4., -4., 4., -4., 1., -1., 1., -1.];
        let m = fit(&x).unwrap();
        let scaled = fit(&x.map(|u| 8. * u)).unwrap();
        assert!(m.converged && m.alpha + m.beta < 1. && m.omega > 0.);
        assert!((scaled.next / 64. - m.next).abs() < 1e-10);
        let mut h: f64 = x.iter().map(|u| u * u).sum::<f64>() / x.len() as f64;
        for (u, z) in x.iter().zip(m.z.iter()) {
            assert!((u / h.sqrt() - z).abs() < 1e-10);
            h = m.omega + m.alpha * u * u + m.beta * h;
        }
        let values = m.forecast(2);
        assert!((values[0] - h).abs() < 1e-10);
        assert!((values[1] - m.omega - (m.alpha + m.beta) * h).abs() < 1e-10);
    }

    #[test]
    fn constant_squared_returns_and_invalid_input() {
        assert_eq!(fit(&[2., -2., 2., -2.]).unwrap().forecast(3), vec![4.; 3]);
        assert!(fit(&[0.; 4]).is_err());
        assert!(fit(&[f64::NAN; 4]).is_err());
        assert!(fit(&[]).is_err());
    }
}
