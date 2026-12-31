"""Benchmark the serial Gaussian DCC pair objective, excluding data preparation."""

import hashlib
import json
import platform
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
from scipy.stats import zscore

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "sveny.csv"
# Date,SVENY01..30 from 2020 through 2024, omitting rows where all yields are NA.
SOURCE = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
SHA256 = "fecee6c5533e43012275e14eae8434b1a145875f08226b166befefb9ae3c2c73"
RUNS = 11


def kernel(x, y, target):
    """Advance all pairs together, keeping a separate running score per pair."""
    a, b = 0.025, 0.96
    c = 1.0 - a - b
    intercept = c * target
    xx = yy = np.ones_like(target)
    xy = target
    score = np.zeros_like(target)
    for u, v in zip(x, y, strict=True):
        r = xy / np.sqrt(xx * yy)
        d = 1.0 - r * r
        uu, vv = u * u, v * v
        score += np.log(d) + (uu + vv - 2.0 * r * u * v) / d
        xx = c + a * uu + b * xx
        yy = c + a * vv + b * yy
        xy = intercept + a * (u * v) + b * xy
    return float(np.add.accumulate(0.5 * score)[-1])


def summarize(samples):
    ns, scores = zip(*samples, strict=True)
    if len(ns) != RUNS or min(ns) <= 0 or len(set(scores)) != 1:
        raise ValueError("invalid timings or unstable checksum")
    return {"median_ns": statistics.median(ns), "samples_ns": ns, "checksum": scores[0]}


def native(executable, payload):
    output = subprocess.check_output([executable], input=payload)
    return summarize(
        (int(ns), float(score)) for ns, score in map(bytes.split, output.splitlines())
    )


def version(executable):
    return subprocess.check_output([executable, "--version"], text=True).splitlines()[0]


def main():
    if hashlib.sha256(FIXTURE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("unexpected Federal Reserve data snapshot")
    yields = np.loadtxt(FIXTURE, delimiter=",", skiprows=1, usecols=range(1, 31))
    z = zscore(np.diff(yields, axis=0), axis=0)
    if z.shape != (1250, 30) or not np.isfinite(z).all():
        raise ValueError("bad panel")
    corr = np.corrcoef(z.T)
    i, j = np.triu_indices(z.shape[1], 1)
    x, y = np.ascontiguousarray(z[:, i]), np.ascontiguousarray(z[:, j])
    target = corr[i, j]
    payload = z.T.tobytes() + corr.tobytes()
    release = HERE.parent / "target/release"
    reference = release / "dcc-reference"
    flags = ["-O3", "-std=c11", "-ffp-contract=off", "-fno-math-errno"]
    subprocess.run(
        ["clang", *flags, HERE / "reference.c", "-lm", "-o", reference], check=True
    )
    rust = native(release / "bench", payload)
    c = native(reference, payload)
    kernel(x, y, target)
    samples = []
    for _ in range(RUNS):
        start = perf_counter_ns()
        score = kernel(x, y, target)
        samples.append((perf_counter_ns() - start, score))
    python = summarize(samples)
    for result in (c, python):
        if (
            not np.isfinite(result["checksum"])
            or result["checksum"] != rust["checksum"]
        ):
            raise ValueError(
                f"checksum mismatch: {result['checksum']} != {rust['checksum']}"
            )
    results = {
        "kernel": "serial all-pairs Gaussian DCC negative log likelihood, no constants",
        "source": SOURCE,
        "sha256": SHA256,
        "inputs": "SVENY01..30 complete dates 2020-2024, first differences z-scored",
        "observations": len(z),
        "pairs": len(target),
        "a": 0.025,
        "b": 0.96,
        "warmups": 1,
        "runs": RUNS,
        "host": platform.platform(),
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cpu": (
            subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if sys.platform == "darwin"
            else platform.processor() or platform.machine()
        ),
        "rustc": version("rustc"),
        "clang": version("clang"),
        "clang_flags": flags,
        "python_version": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "rust": rust,
        "c": c,
        "python": python,
        "speedup_vs_c": c["median_ns"] / rust["median_ns"],
        "speedup_vs_python": python["median_ns"] / rust["median_ns"],
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        f"checksum {score}, median ns: Rust {rust['median_ns']}, "
        f"C {c['median_ns']}, Python {python['median_ns']}"
    )


if __name__ == "__main__":
    main()
