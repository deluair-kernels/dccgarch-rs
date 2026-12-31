#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export RUSTFLAGS="-C target-cpu=native"
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -iname '*.yml' -o -iname '*.yaml' \) -print -quit)" ]]; then
    echo "Hosted workflows are prohibited" >&2
    exit 1
fi
if git ls-files | grep -Ei '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|[^/]*\.(DONE|log|dta)|target/.*|__pycache__/.*|\.github/workflows/.*\.ya?ml)$'; then
    echo "Unexpected tracked artifact" >&2
    exit 1
fi
python=/tmp/sota-venv/bin/python
if [[ ! -x "$python" ]]; then python=python3; fi
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
target/release/dccgarch benchmarks/sveny.csv --differences --horizon 3 > /dev/null
"$python" benchmarks/check.py "$@"
