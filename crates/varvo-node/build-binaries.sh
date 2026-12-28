#!/bin/sh
# Builds the four native files the npm package ships, next to index.js, which loads the one for
# its platform: macOS arm64 and x64 here, Linux x64 and arm64 (glibc 2.17 and newer, through zig)
# in maturin's image through Docker.
#   crates/varvo-node/build-binaries.sh      (needs npm, rustup and Docker)
set -eu
cd "$(dirname "$0")"
rustup target add x86_64-apple-darwin aarch64-apple-darwin >/dev/null
npx napi build --platform --release --target aarch64-apple-darwin
npx napi build --platform --release --target x86_64-apple-darwin
cd ../..
docker run --rm -v "$PWD":/io:ro -v "$PWD/crates/varvo-node":/out -v varvo-node-target:/target -e CARGO_TARGET_DIR=/target -w /io \
  --entrypoint sh ghcr.io/pyo3/maturin:v1.16.0 -c '
    pip install -q ziglang cargo-zigbuild
    for t in x86_64 aarch64; do
      rustup target add $t-unknown-linux-gnu >/dev/null 2>&1
      cargo zigbuild --release -p varvo-node --target $t-unknown-linux-gnu.2.17
    done
    cp /target/x86_64-unknown-linux-gnu/release/libvarvo_node.so /out/varvo.linux-x64-gnu.node
    cp /target/aarch64-unknown-linux-gnu/release/libvarvo_node.so /out/varvo.linux-arm64-gnu.node'
ls crates/varvo-node/*.node
