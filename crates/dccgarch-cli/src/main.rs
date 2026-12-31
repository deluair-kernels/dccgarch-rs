use dccgarch_core::{Config, DMatrix, Estimator, Law, Risk, fit, go};
use std::{
    env, fs,
    io::{self, Write},
    process::ExitCode,
};

const USAGE: &str = "dccgarch FILE [--estimator adjacent|all|full|fastica|radical] [--law gaussian|student:DF|laplace] [--adcc] [--copula] [--shrinkage VALUE] [--horizon H] [--weights W1,W2,...] [--confidence P] [--paths COUNT] [--seed N] [--differences]\nInput: headerless numeric return CSV, or dated levels with header for --differences. Paths yield cumulative portfolio losses. GO uses Gaussian factor risk.";

fn read(path: &str, diff: bool) -> Result<DMatrix<f64>, String> {
    let input = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut rows = Vec::new();
    let mut cols = 0;
    let mut prev = Vec::new();
    for (i, line) in input.lines().enumerate().skip(diff as usize) {
        let row: Vec<f64> = line
            .split(',')
            .skip(diff as usize)
            .map(|s| {
                s.trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| format!("invalid number on line {}", i + 1))
            })
            .collect::<Result<_, _>>()?;
        if cols == 0 {
            cols = row.len()
        }
        if cols < 2 || row.len() != cols {
            return Err(format!("invalid width on line {}", i + 1));
        }
        if diff {
            if !prev.is_empty() {
                rows.extend(row.iter().zip(&prev).map(|(x, y): (&f64, &f64)| x - y))
            }
            prev = row;
        } else {
            rows.extend(row)
        }
    }
    if rows.is_empty() {
        return Err("empty panel".into());
    }
    Ok(DMatrix::from_row_slice(rows.len() / cols, cols, &rows))
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let path = args.next().ok_or(USAGE)?;
    if path == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let mut cfg = Config::default();
    let (mut h, mut confidence, mut seed, mut paths) = (1, 0.99, 42, 0);
    let mut weights = None;
    let mut method = None;
    let mut diff = false;
    while let Some(key) = args.next() {
        let mut next = || {
            args.next()
                .ok_or_else(|| format!("missing value for {key}"))
        };
        match key.as_str() {
            "--estimator" => match next()?.as_str() {
                "adjacent" => cfg.estimator = Estimator::Adjacent,
                "all" => cfg.estimator = Estimator::AllPairs,
                "full" => cfg.estimator = Estimator::Full,
                "fastica" => method = Some(false),
                "radical" => method = Some(true),
                _ => return Err(USAGE.into()),
            },
            "--law" => {
                cfg.law = match next()?.as_str() {
                    "gaussian" => Law::Gaussian,
                    "laplace" => Law::Laplace,
                    s => Law::Student(
                        s.strip_prefix("student:")
                            .ok_or(USAGE)?
                            .parse()
                            .map_err(|_| USAGE)?,
                    ),
                }
            }
            "--adcc" => cfg.asymmetric = true,
            "--copula" => cfg.copula = true,
            "--differences" => diff = true,
            "--horizon" => h = next()?.parse().map_err(|_| USAGE)?,
            "--confidence" => confidence = next()?.parse().map_err(|_| USAGE)?,
            "--paths" => paths = next()?.parse().map_err(|_| USAGE)?,
            "--seed" => seed = next()?.parse().map_err(|_| USAGE)?,
            "--shrinkage" => cfg.shrinkage = Some(next()?.parse().map_err(|_| USAGE)?),
            "--weights" => {
                weights = Some(
                    next()?
                        .split(',')
                        .map(|v| v.parse::<f64>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| USAGE)?,
                )
            }
            _ => return Err(USAGE.into()),
        }
    }
    let data = read(&path, diff)?;
    let n = data.ncols();
    let w = weights.unwrap_or_else(|| vec![1. / n as f64; n]);
    if h == 0
        || w.len() != n
        || !w.iter().all(|x| x.is_finite())
        || !(0.5..1.).contains(&confidence)
    {
        return Err(USAGE.into());
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    let period = if paths > 0 { "cumulative" } else { "period" };
    let mut emit = |step: usize, cov: DMatrix<f64>, risk: Risk| -> io::Result<()> {
        if step == 0 {
            writeln!(
                out,
                "horizon,{period}_volatility,{period}_var,{period}_es,{}",
                (0..n)
                    .flat_map(|i| (0..=i).map(move |j| format!("cov_{}_{}", i + 1, j + 1)))
                    .collect::<Vec<_>>()
                    .join(",")
            )?;
        }
        write!(
            out,
            "{},{},{},{}",
            step + 1,
            risk.volatility,
            risk.var,
            risk.es
        )?;
        for i in 0..n {
            for j in 0..=i {
                write!(out, ",{}", cov[(i, j)])?
            }
        }
        writeln!(out)
    };
    let forecasts = if let Some(radical) = method {
        if cfg.asymmetric
            || cfg.copula
            || cfg.law != Law::Gaussian
            || cfg.shrinkage.is_some()
            || paths != 0
        {
            return Err("unsupported GO options".into());
        }
        let algo = if radical {
            go::Ica::Radical {
                sweeps: 5,
                angles: 64,
                replicas: 4,
                noise: 0.1,
                seed,
            }
        } else {
            go::Ica::FastIca {
                max_iter: 500,
                tol: 1e-7,
            }
        };
        let model = go::fit(&data, algo)?;
        eprintln!(
            "iterations={} converged={}",
            model.iterations,
            model.converged && model.margins.iter().all(|m| m.converged)
        );
        model.forecast(h)
    } else {
        let model = fit(&data, cfg)?;
        eprintln!(
            "a={} b={} g={} shrinkage={} nll={} converged={}",
            model.params.a,
            model.params.b,
            model.params.g,
            model.shrinkage,
            model.nll,
            model.converged
        );
        if paths > 0 {
            for (step, s) in model
                .simulate(&w, confidence, h, paths, seed)?
                .into_iter()
                .enumerate()
            {
                emit(step, s.covariance, s.cumulative).map_err(|e| e.to_string())?
            }
            return out.flush().map_err(|e| e.to_string());
        }
        model.forecast(h)?
    };
    for (step, cov) in forecasts.into_iter().enumerate() {
        let risk = cfg.law.risk(&cov, &w, confidence)?;
        emit(step, cov, risk).map_err(|e| e.to_string())?
    }
    out.flush().map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
