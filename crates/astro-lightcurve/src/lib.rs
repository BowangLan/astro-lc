//! Shared light-curve binning for native Rust, Python/PyO3, and WASM callers.
//! Neither the kernel nor its adapters import scientific reference-output arrays.

pub mod bin;
pub mod fold_input;
pub mod transit;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
