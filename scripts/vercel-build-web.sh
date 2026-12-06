#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"

# Vercel's web build image may not have Rust. rustup reads rust-toolchain.toml.
if ! command -v rustup >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/astro-rustup-init.sh
  sh /tmp/astro-rustup-init.sh -y --profile minimal --default-toolchain none
fi
rustup toolchain install
rustup target add wasm32-unknown-unknown

# Keep this version aligned with packages/astro-wasm/build-wasm.ts.
if ! command -v wasm-bindgen >/dev/null 2>&1 || [ "$(wasm-bindgen --version)" != "wasm-bindgen 0.2.130" ]; then
  cargo install wasm-bindgen-cli --version 0.2.130 --locked
fi

bun run build:wasm
bun run --cwd apps/web build
