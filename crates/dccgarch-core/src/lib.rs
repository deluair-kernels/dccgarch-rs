pub fn pair_nll(x: &[f64], y: &[f64], rho: f64, a: f64, b: f64) -> f64 {
    assert_eq!(x.len(), y.len());
    let (mut xx, mut yy, mut xy, mut sum) = (1.0_f64, 1.0_f64, rho, 0.0);
    let c = 1. - a - b;
    for (&x, &y) in x.iter().zip(y) {
        let r = xy / (xx * yy).sqrt();
        let d = 1. - r * r;
        sum += d.ln() + (x * x + y * y - 2. * r * x * y) / d;
        xx = c + a * (x * x) + b * xx;
        yy = c + a * (y * y) + b * yy;
        xy = c * rho + a * (x * y) + b * xy;
    }
    0.5 * sum
}
