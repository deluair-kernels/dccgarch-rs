#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -iname '*.yml' -o -iname '*.yaml' \) -print -quit)" ]]; then
    echo "Hosted workflows are prohibited" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|[^/]*\.DONE|target/.*|__pycache__/.*|\.github/workflows/.*\.ya?ml)$'; then
    echo "Unexpected tracked artifact" >&2
    exit 1
fi
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
target/release/dccgarch benchmarks/sveny.csv --differences --horizon 3 > /dev/null
uv run --no-project --python ">=3.11" --with numpy --with scipy python benchmarks/check.py
