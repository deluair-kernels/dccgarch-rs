use dccgarch_core::{
    Config, Law,
    diagnostics::{Backtest, Observation, Se},
    fit,
    input::{self, Options},
};
use std::fs;

#[test]
fn missing_levels_break_differences() {
    let dir = std::env::temp_dir().join(format!("dcc-panel-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    for (name, text) in [
        (
            "x.csv",
            "date,x,y\n1,2,3\n2,4,6\n3,NaN,9\n4,5,6\n5,\"8\",7\n",
        ),
        ("x.json", "[[2,3],[4,6],[null,9],[5,6],[8,7]]"),
    ] {
        let path = dir.join(name);
        fs::write(&path, text).unwrap();
        let mut opts = Options {
            differences: true,
            ..Default::default()
        };
        assert!(input::load(&path, opts).is_err());
        opts.drop_missing = true;
        let panel = input::load(&path, opts).unwrap();
        assert_eq!(panel.missing_rows, 1);
        assert_eq!(panel.returns.as_slice(), &[2., 3., 3., 1.]);
        fs::remove_file(path).unwrap();
    }
    let path = dir.join("invalid.csv");
    for invalid in ["1,2\n3,4,5", "1,2\n3,inf", "bad,2", ""] {
        fs::write(&path, invalid).unwrap();
        assert!(
            input::load(
                &path,
                Options {
                    drop_missing: true,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[test]
fn holdout_is_causal() {
    let raw = input::load(
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/ff49.csv.gz"),
        Options {
            dated: true,
            ..Default::default()
        },
    )
    .unwrap()
    .returns;
    assert_eq!(raw.shape(), (6748, 49));
    let f = fit(&raw.rows(0, 6496).into_owned(), Config::default()).unwrap();
    assert!(f.converged);
    let se = f.parameter_covariance(5).unwrap();
    assert!(se.clone().cholesky().is_some());
    assert!((se[(0, 0)].sqrt() - 0.00251837).abs() < 1e-5);
    assert!(f.parameter_covariance(6496).is_err());
    let w = [1. / 49.; 49];
    let mut test = raw.rows(6496, 252).into_owned();
    let bt = f.backtest(&test, &w, 0.99).unwrap();
    let risk = Law::Gaussian
        .risk(&f.forecast(1).unwrap()[0], &w, 0.99)
        .unwrap();
    assert!((bt.observations[0].forecast.var - risk.var).abs() < 1e-13);
    assert_eq!(bt.breaches, 0);
    assert!(bt.independence_p.is_none());
    assert!((bt.kupiec_p - 0.024408504664068437).abs() < 1e-10);
    test.row_mut(100).fill(-0.2);
    let stress = f.backtest(&test, &w, 0.99).unwrap();
    assert_eq!(
        stress.observations[100].forecast.var,
        bt.observations[100].forecast.var
    );
    assert!(stress.observations[101].forecast.var > bt.observations[101].forecast.var);
    assert!(stress.independence_p.is_some());
    assert!(f.backtest(&test, &[0.; 49], 0.99).is_err());
    let mut boundary = f;
    boundary.params.a = 0.;
    assert!(boundary.parameter_covariance(0).is_err());
}

#[test]
fn calibration_matches_statsmodels_and_dense_cluster_corrections() {
    let observations = [1., 2., 3., 2., 3., 5., 6., 4., 3., 5., 6., 2.]
        .into_iter()
        .zip([1., 2., 1., 2., 3., 3., 1., 2., 1., 3., 4., 1.])
        .map(|(v, loss): (f64, f64)| Observation {
            forecast: Risk {
                volatility: v.sqrt(),
                var: 0.,
                es: 0.,
            },
            loss,
        })
        .collect();
    use dccgarch_core::Risk;
    let mut b = Backtest {
        observations,
        breaches: 0,
        kupiec_p: 0.,
        independence_p: None,
        qlike: 0.,
    };
    let ids: Vec<_> = (0..12).map(|i| i / 3).collect();
    // statsmodels OLS robust covariance, plus SciPy fractional_matrix_power
    // applied to the three-by-three within-cluster residual makers.
    for (method, a, s) in [
        (Se::HC0, 2.4042469042881436, 0.8800561922325246),
        (Se::HC1, 2.6337205265811607, 0.9640532567157128),
        (Se::HC2, 2.7808183666482824, 1.0362149369720934),
        (Se::HC3, 3.228021222919241, 1.2209835610432993),
        (Se::Hac(2), 2.6100115747834134, 0.9326364548284863),
        (Se::CRV1(&ids), 2.8949605403950627, 1.1536378991201985),
        (Se::CRV2(&ids), 3.0152020252141014, 1.2230681851416683),
        (Se::CRV3(&ids), 3.3147612266123723, 1.3644532484649574),
    ] {
        let fit = b.calibration(method).unwrap();
        assert!((fit.coefficients[1] - 1.612903225806452).abs() < 1e-12);
        assert!(
            (fit.se()[0] - a).abs() < 1e-10 && (fit.se()[1] - s).abs() < 1e-10,
            "{method:?}"
        );
    }
    let boot = Se::Bootstrap {
        block: 3,
        draws: 99,
        seed: 43,
    };
    assert_eq!(
        b.calibration(boot).unwrap().se(),
        b.calibration(boot).unwrap().se()
    );
    assert!(b.calibration(Se::CRV2(&[0; 12])).is_err());
    assert!(b.calibration(Se::Hac(12)).is_err());
    for v in &mut b.observations {
        v.forecast.volatility = 1.
    }
    assert!(b.calibration(Se::HC0).is_err())
}

#[test]
fn bootstrap_refits_reproducibly() {
    use dccgarch_core::diagnostics::bootstrap_parameters;
    let series = input::load(
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/ff49.csv.gz"),
        Options {
            dated: true,
            ..Default::default()
        },
    )
    .unwrap()
    .returns;
    let data = series.view((0, 0), (1000, 3)).into_owned();
    let run = |block| bootstrap_parameters(&data, Config::default(), block, 6, 42);
    let a = run(50).unwrap();
    assert_eq!(a, run(50).unwrap());
    assert!(a.cholesky().is_some());
    assert!(run(1000).is_err());
}
