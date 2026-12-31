"""Collect untimed CLI fits and render the README tables from the JSON report."""

import csv
import io
import json
import math
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "Adjacent Gaussian": [],
    "All pairs Gaussian": ["--estimator", "all"],
    "Adjacent ADCC t(7)": ["--adcc", "--law", "student:7"],
}


def empirical():
    out = {}
    for label, flags in MODELS.items():
        args = [
            "data/ff49.csv.gz",
            "--dated",
            "--holdout",
            "252",
            "--hac",
            "5",
            "--horizon",
            "5",
            "--confidence",
            "0.99",
            *flags,
        ]
        run = subprocess.run(
            [ROOT / "target/release/dccgarch", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        fields = dict(token.split("=", 1) for token in run.stderr.split())
        if fields.pop("converged") != "true" or fields["train"] != "6496":
            raise ValueError(run.stderr)
        metrics = {k: float(v) if v != "NA" else None for k, v in fields.items()}
        rows = list(csv.DictReader(io.StringIO(run.stdout)))
        if len(rows) != 5 or any(len(row) != 1229 for row in rows):
            raise ValueError("wrong forecast dimensions")
        if not all(math.isfinite(float(v)) for row in rows for v in row.values()):
            raise ValueError("nonfinite forecast")
        out[label] = {
            "args": args,
            "converged": True,
            "metrics": metrics,
            "forecasts": [
                {k: float(v) for k, v in row.items() if not k.startswith("cov_")}
                for row in rows
            ],
        }
    return out


def tables(report):
    fits = [
        "| Model | a | b | g | First 99% VaR | First 99% ES | Breaches | QLIKE | Calibration slope (HAC SE) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, fit in report["empirical"].items():
        m, f = fit["metrics"], fit["forecasts"][0]
        fits.append(
            f"| {label} | {m['a']:.5f} | {m['b']:.5f} | {m['g']:.5f} | "
            f"{f['period_var']:.3%} | {f['period_es']:.3%} | {m['breaches']:.0f} | "
            f"{m['qlike']:.6f} | {m['mz_slope']:.3f} ({m['mz_slope_se']:.3f}) |"
        )
    speed = [
        "| Pairs | Engine | Median ms | Time / Rust | Checksum | Absolute difference | Max pair difference |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for workload in report["workloads"].values():
        engines = workload["engines"]
        rust = engines["rust"]
        for name, engine in engines.items():
            ms = statistics.median(engine["samples_ns"]) / 1e6
            err = abs(engine["checksum"] - rust["checksum"])
            ratio = ms / rust["median_ms"]
            if (
                len(engine["samples_ns"]) != report["runs"]
                or ms != engine["median_ms"]
                or ratio != engine["time_over_rust"]
                or err != engine["checksum_error"]
                or max(err, engine["max_pair_error"]) > 1e-10
            ):
                raise ValueError("invalid recorded benchmark")
            speed.append(
                f"| {workload['pairs']} | {name} | {ms:.6f} | {ratio:.2f}× | "
                f"{engine['checksum']!r} | {err:.3g} | {engine['max_pair_error']:.3g} |"
            )
    return {"fits": fits, "speed": speed}


def publish(path, record):
    readme = ROOT / "README.md"
    original = text = readme.read_text()
    for tag, rows in tables(json.loads(path.read_text())).items():
        start, end = f"<!-- {tag} -->", f"<!-- /{tag} -->"
        prefix, remainder = text.split(start)
        _, suffix = remainder.split(end)
        text = prefix + start + "\n" + "\n".join(rows) + "\n" + end + suffix
    if record:
        readme.write_text(text)
    elif text != original:
        raise ValueError("published tables differ from benchmarks/results.json")
