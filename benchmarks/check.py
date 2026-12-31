"""In-process comparisons. Use --record to replace the published snapshot."""

import gzip
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
from report import empirical, publish
from scipy.stats import zscore

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIXTURE = ROOT / "data/ff49.csv.gz"
SHA = "b49ece100f727e68ee07029f38b2f64ea13e00c22c0b0a2ea870cb7afeb3b7ca"
RAW = "b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951"
RUNS, WORKERS = 9, 4
RELEASE = ROOT / "target/release"
PAYLOAD = RELEASE / "ff49.bin"


def kernel(x, y, target):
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
    score *= 0.5
    return float(score.mean()), score


def summarize(samples, scores):
    ns, checks = zip(*samples, strict=True)
    if len(ns) != RUNS or min(ns) <= 0 or len(set(checks)) != 1:
        raise ValueError("invalid timing or unstable checksum")
    if not np.isfinite(scores).all() or abs(scores.mean() - checks[0]) > 1e-10:
        raise ValueError("invalid pair output")
    return {
        "median_ms": statistics.median(ns) / 1e6,
        "samples_ns": ns,
        "checksum": checks[0],
    }, scores


def external(command, payload=None):
    lines = subprocess.check_output(command, input=payload).splitlines()
    samples = [(int(ns), float(value)) for ns, value in map(bytes.split, lines[:RUNS])]
    return summarize(samples, np.array(lines[RUNS:], dtype=float))


def line(*cmd):
    return subprocess.check_output(cmd, text=True).splitlines()[0]


def measure(z, corr, payload, width, rscript):
    t, n = z.shape
    args = list(map(str, (t, n, WORKERS, RUNS, width)))
    results = {
        "rust": external([RELEASE / "bench", *args], payload),
        "clang": external([RELEASE / "dcc-reference", *args], payload),
    }
    if rscript:
        results["R"] = external(
            [rscript, "--vanilla", HERE / "reference.R", PAYLOAD, *args]
        )
    i, j = np.triu_indices(n, 1)
    keep = j - i <= width
    i, j = i[keep], j[keep]
    x, y = np.ascontiguousarray(z[:, i]), np.ascontiguousarray(z[:, j])
    target = corr[i, j]
    kernel(x, y, target)
    samples = []
    for _ in range(RUNS):
        start = perf_counter_ns()
        value, scores = kernel(x, y, target)
        samples.append((perf_counter_ns() - start, value))
    results["numpy"] = summarize(samples, scores)
    rust, reference = results["rust"]
    for name, (data, pair) in results.items():
        if pair.shape != target.shape or not np.isfinite(data["checksum"]):
            raise ValueError(name)
        data["max_pair_error"] = float(np.abs(pair - reference).max())
        data["checksum_error"] = abs(data["checksum"] - rust["checksum"])
        data["time_over_rust"] = data["median_ms"] / rust["median_ms"]
        print(width, name, data, flush=True)
        if max(data["checksum_error"], data["max_pair_error"]) > 1e-10:
            raise ValueError("parity failed")
    return {
        "pairs": len(i),
        "pair_dates": t * len(i),
        "engines": {k: v[0] for k, v in results.items()},
    }


def main():
    packed = FIXTURE.read_bytes()
    if (
        hashlib.sha256(packed).hexdigest() != SHA
        or hashlib.sha256(gzip.decompress(packed)).hexdigest() != RAW
    ):
        raise ValueError("unexpected FF49 vintage")
    panel = np.loadtxt(FIXTURE, delimiter=",", skiprows=1)
    if (
        panel.shape != (6748, 50)
        or not np.isfinite(panel).all()
        or not (np.diff(panel[:, 0]) > 0).all()
    ):
        raise ValueError("bad panel")
    z = zscore(panel[:, 1:], axis=0)
    corr = np.corrcoef(z.T)
    payload = z.T.tobytes() + corr.tobytes()
    PAYLOAD.write_bytes(payload)
    native = (
        "-mcpu=native"
        if platform.machine() in ("arm64", "aarch64")
        else "-march=native"
    )
    flags = [
        "-O3",
        native,
        "-std=c11",
        "-ffp-contract=off",
        "-fno-math-errno",
        "-pthread",
    ]
    subprocess.run(
        ["clang", *flags, HERE / "reference.c", "-lm", "-o", RELEASE / "dcc-reference"],
        check=True,
    )
    rscript = shutil.which("Rscript")
    mac = sys.platform == "darwin"
    report = {
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "cpu": line("sysctl", "-n", "machdep.cpu.brand_string")
        if mac
        else platform.processor(),
        "ram_bytes": int(line("sysctl", "-n", "hw.memsize")) if mac else None,
        "rustc": line("rustc", "--version"),
        "rustflags": os.getenv("RUSTFLAGS", ""),
        "clang": line("clang", "--version"),
        "clang_flags": flags,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "R": line(rscript, "--version") if rscript else None,
        "dataset": "data/ff49.csv.gz",
        "sha256": SHA,
        "raw_sha256": RAW,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "dates": [int(panel[0, 0]), int(panel[-1, 0])],
        "observations": len(z),
        "assets": z.shape[1],
        "inputs": "SciPy column zscore ddof=0, Pearson target, no margin fitting",
        "kernel": "Gaussian DCC NLL excluding constants, sum over dates, mean over pairs",
        "a": 0.025,
        "b": 0.96,
        "runs": RUNS,
        "warmups": 1,
        "native_workers": WORKERS,
        "empirical": empirical(),
        "workloads": {
            k: measure(z, corr, payload, w, rscript)
            for k, w in (("adjacent", 1), ("all", 49))
        },
    }
    record = "--record" in sys.argv
    output = HERE if record else RELEASE
    (output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    publish(HERE / "results.json", record)


if __name__ == "__main__":
    main()
