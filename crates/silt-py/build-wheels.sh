#!/bin/sh
# Builds the silt-memory wheels into target/wheels: macOS universal2 (Intel and Apple silicon)
# here, and Linux x86_64 and aarch64 (manylinux2014, glibc 2.17 and newer) in maturin's image
# through Docker. One abi3 wheel per platform serves every Python from 3.9.
#   crates/silt-py/build-wheels.sh      (from the repository; needs maturin, rustup and Docker)
set -eu
cd "$(dirname "$0")/../.."
out="$PWD/target/wheels"
mkdir -p "$out"
rustup target add x86_64-apple-darwin aarch64-apple-darwin >/dev/null
maturin build --release -m crates/silt-py/Cargo.toml --target universal2-apple-darwin --out "$out"
docker run --rm -v "$PWD":/io:ro -v "$out":/out -v silt-wheel-target:/target -e CARGO_TARGET_DIR=/target -w /io \
  --entrypoint sh ghcr.io/pyo3/maturin:v1.16.0 -c '
    maturin build --release -m crates/silt-py/Cargo.toml --out /out
    rustup target add x86_64-unknown-linux-gnu >/dev/null 2>&1
    command -v zig >/dev/null || pip install -q ziglang
    maturin build --release -m crates/silt-py/Cargo.toml --target x86_64-unknown-linux-gnu --zig --compatibility manylinux2014 --out /out'
ls "$out"
