//! In-process Gaussian DCC composite likelihood, native-endian SoA panel.
use dccgarch_core::pair_nll;
use std::{
    hint::black_box,
    io::{self, Read},
    thread,
    time::Instant,
};

fn main() -> io::Result<()> {
    let [t, n, workers, runs, offset]: [usize; 5] = std::env::args()
        .skip(1)
        .map(|v| v.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes)?;
    let data: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(f64::from_ne_bytes)
        .collect();
    let (z, rho) = data.split_at(t * n);
    assert_eq!(rho.len(), n * n);
    let pairs: Vec<_> = (0..n)
        .flat_map(|i| (i + 1..n).take(offset).map(move |j| (i, j)))
        .collect();
    let mut scores = vec![0.; pairs.len()];
    let size = pairs.len().div_ceil(workers);
    for run in 0..=runs {
        let start = Instant::now();
        thread::scope(|s| {
            for (block, out) in pairs.chunks(size).zip(scores.chunks_mut(size)) {
                s.spawn(move || {
                    for (&(i, j), v) in block.iter().zip(out) {
                        *v = pair_nll(
                            &z[i * t..][..t],
                            &z[j * t..][..t],
                            rho[i * n + j],
                            0.025,
                            0.96,
                        );
                    }
                });
            }
        });
        let value = black_box(scores.iter().sum::<f64>() / pairs.len() as f64);
        let ns = start.elapsed().as_nanos();
        if run > 0 {
            println!("{ns} {value:.17e}")
        }
    }
    for s in scores {
        println!("{s:.17e}")
    }
    Ok(())
}
