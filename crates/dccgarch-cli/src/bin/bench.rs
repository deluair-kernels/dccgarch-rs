//! In-process serial pairwise Gaussian DCC benchmark. Driven by benchmarks/check.py.
use dccgarch_core::pair_nll;
use std::{
    hint::black_box,
    io::{self, Read},
    time::Instant,
};

const N: usize = 30;
const T: usize = 1250;

fn kernel(data: &[f64]) -> f64 {
    let (z, rho) = data.split_at(N * T);
    let mut total = 0.;
    for (i, x) in z.as_chunks::<T>().0.iter().enumerate() {
        for (j, y) in z.as_chunks::<T>().0.iter().enumerate().skip(i + 1) {
            total += pair_nll(x, y, rho[i * N + j], 0.025, 0.96);
        }
    }
    total
}

fn main() -> io::Result<()> {
    let mut input = vec![0; 8 * N * (T + N)];
    io::stdin().read_exact(&mut input)?;
    let data: Vec<_> = input
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(f64::from_ne_bytes)
        .collect();
    black_box(kernel(black_box(&data)));
    for _ in 0..11 {
        let start = Instant::now();
        let checksum = black_box(kernel(black_box(&data)));
        let ns = start.elapsed().as_nanos();
        println!("{ns} {checksum:.17e}");
    }
    Ok(())
}
