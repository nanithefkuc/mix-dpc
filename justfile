# Standalone `mix-dpc` tooling. Run `just --list` for the public surface.

set shell := ["bash", "-uc"]
set positional-arguments

_default:
    @just --list --unsorted

# Verify required tools and toolchains are installed on this node.
doctor:
    @command -v cargo >/dev/null || (echo "missing cargo" >&2; exit 1)
    @command -v rustc >/dev/null || (echo "missing rustc" >&2; exit 1)
    @rustc --version
    @cargo --version
    @cargo fmt --version >/dev/null 2>&1 || echo "note: rustfmt not installed"
    @cargo clippy --version >/dev/null 2>&1 || echo "note: clippy not installed"
    @command -v cargo-nextest >/dev/null 2>&1 || echo "note: cargo-nextest not installed (falling back to cargo test)"
    @command -v cargo-llvm-cov >/dev/null 2>&1 || echo "note: cargo-llvm-cov not installed"
    @command -v cargo-public-api >/dev/null 2>&1 || echo "note: cargo-public-api not installed (needed for 'just validate api')"

# Run the crate test suite (`--all-features` by default, or `just test tiers`).
test *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "${1:-}" == "tiers" ]]; then
        shift
        for tier in v4 v3 v2 v1 scalar; do
            echo "── SIMD_BACKEND=${tier}"
            if command -v cargo-nextest >/dev/null 2>&1; then
                SIMD_BACKEND="${tier}" cargo nextest run --all-features "$@"
            else
                SIMD_BACKEND="${tier}" cargo test --all-features "$@"
            fi
        done
        cargo test --doc --all-features
    elif command -v cargo-nextest >/dev/null 2>&1; then
        cargo nextest run --all-features "$@"
        cargo test --doc --all-features
    else
        cargo test --all-features "$@"
    fi

# Run the PR validation gate (`all`), or one check (lint, deps, doc, features, examples, coverage, cross, api).
validate CHECK="all":
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{CHECK}}" in
        all)
            just validate lint
            just validate deps
            just validate doc
            just validate features
            just validate examples
            just validate coverage
            echo "mix-dpc: validated"
            ;;
        deps)
            allowed=$(printf '%s\n' archmage rayon simdispatch fgf butterfly-fft poly-ring polymat gfm structmat fgraph softmetric lattica ratematch order-domain funcfield linear-code key-equation-engine gs-engine fengrao-engine reliability-engine bp-engine lattice-engine lattica-engine sc-engine grs-codec ag-codes contort multiplicity alternant reed-muller streaming-rs mix-dpc ccrlnc raptor-q ldpc ldpc-codec polar polar-codes latticode gldlc | sort -u)
            tree=$(cargo tree -e normal --all-features --depth 1 --prefix none 2>/dev/null)
            found=$(echo "${tree}" | awk 'NF {print $1}' | sed 's/^[^a-zA-Z0-9_-]*//' | sort -u)
            extra=$(comm -23 <(echo "${found}") <(echo "${allowed}"))
            if [[ -n "${extra}" ]]; then
                echo "unapproved runtime dependencies (U5):" >&2
                echo "${extra}" >&2
                exit 1
            fi
            dups=$(cargo tree -e normal --all-features --duplicates)
            dup_crates=$(echo "${dups}" | awk '/^[a-zA-Z0-9_]/ {print $1}' | sort -u)
            bad_dups=$(comm -12 <(echo "${dup_crates}") <(echo "${allowed}" | grep -vx 'rayon'))
            if [[ -n "${bad_dups}" ]]; then
                echo "duplicate ecosystem/SIMD runtime dependency versions detected (U4):" >&2
                echo "${dups}" >&2
                exit 1
            fi
            echo "runtime dependency set is within the allowlist"
            ;;
        lint)
            cargo fmt --all --check
            cargo clippy --all-targets --no-default-features -- -D warnings
            cargo clippy --all-targets --no-default-features --features std -- -D warnings
            cargo clippy --all-targets -- -D warnings
            cargo clippy --all-targets --features internals -- -D warnings
            cargo clippy --all-targets --features simd512 -- -D warnings
            cargo clippy --all-targets --all-features -- -D warnings
            ;;
        doc)
            RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
            RUSTDOCFLAGS="-D warnings" cargo doc --no-default-features --no-deps
            RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
            ;;
        features)
            for flags in "--no-default-features" "--no-default-features --features std" "" "--features internals" "--features simd512" "--all-features"; do
                if command -v cargo-nextest >/dev/null 2>&1; then
                    # shellcheck disable=SC2086
                    cargo nextest run --locked $flags
                else
                    # shellcheck disable=SC2086
                    cargo test --locked $flags
                fi
                # shellcheck disable=SC2086
                cargo test --doc --locked $flags
            done
            ;;
        examples)
            cargo run --locked --release --example sim_4g --all-features
            cargo check --locked --example sim_4g
            ;;
        coverage)
            cargo llvm-cov clean --workspace
            if grep -qw avx512vl /proc/cpuinfo 2>/dev/null; then
                cov_features="--all-features"
                cov_tiers=(scalar v1 v2 v3 v4)
            else
                cov_features="--all-features"
                cov_tiers=(scalar v1 v2 v3)
            fi
            if command -v cargo-nextest >/dev/null 2>&1; then
                for tier in "${cov_tiers[@]}"; do
                    # shellcheck disable=SC2086
                    CARGO_PROFILE_TEST_OPT_LEVEL=0 SIMD_BACKEND="$tier" cargo llvm-cov nextest --locked $cov_features --no-report
                done
            else
                for tier in "${cov_tiers[@]}"; do
                    # shellcheck disable=SC2086
                    CARGO_PROFILE_TEST_OPT_LEVEL=0 SIMD_BACKEND="$tier" cargo llvm-cov test --locked $cov_features --no-report
                done
            fi
            cargo llvm-cov report --summary-only --fail-under-lines 95
            ;;
        cross)
            cargo build --locked --lib --target aarch64-unknown-linux-gnu --no-default-features
            cargo build --locked --lib --target aarch64-unknown-linux-gnu --all-features
            cargo build --locked --lib --target wasm32-wasip1 --no-default-features
            RUSTFLAGS="-C target-feature=+simd128" cargo build --locked --lib --target wasm32-wasip1 --no-default-features --features std,simd
            ;;
        api)
            if [[ ! -f api/surface.txt ]]; then
                echo "api: missing api/surface.txt (run 'just api-update' to generate committed surface)" >&2
                exit 1
            fi
            command -v cargo-public-api >/dev/null 2>&1 || {
                echo "api: missing cargo-public-api (install cargo-public-api@0.52.0)" >&2
                exit 2
            }
            tmp=$(mktemp)
            trap 'rm -f "$tmp"' EXIT
            cargo +nightly-2026-09-30 public-api -s --color never -p mix-dpc --all-features > "$tmp"
            if ! diff -u api/surface.txt "$tmp"; then
                echo "api: public surface differs from committed api/surface.txt; authorized changes run 'just api-update'" >&2
                exit 1
            fi
            echo "api: public surface matches api/surface.txt"
            ;;
        *)
            printf 'validate: unknown check "%s"\n' "{{CHECK}}" >&2
            printf 'valid checks: all lint deps doc features examples coverage cross api\n' >&2
            exit 2
            ;;
    esac

# Advisory audit of open release-target Issues and PRs before cutting a release (U9).
release-preflight VERSION BASE="":
    @scripts/release-preflight.sh "{{VERSION}}" "{{BASE}}"

# Regenerate committed api/surface.txt (run only inside an authorized API change).
api-update:
    #!/usr/bin/env bash
    set -euo pipefail
    command -v cargo-public-api >/dev/null 2>&1 || {
        echo "api-update: missing cargo-public-api (install cargo-public-api@0.52.0)" >&2
        exit 2
    }
    mkdir -p api
    tmp=$(mktemp)
    trap 'rm -f "$tmp"' EXIT
    cargo +nightly-2026-09-30 public-api -s --color never -p mix-dpc --all-features > "$tmp"
    cp "$tmp" api/surface.txt
    echo "api: updated api/surface.txt; review git diff -- api/surface.txt"

# Run criterion benchmarks (run under the target host benchmark lock and core pin).
bench *ARGS:
    cargo bench --all-features "$@"
