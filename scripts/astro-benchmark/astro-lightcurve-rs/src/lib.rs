//! Shared light-curve binning for native Rust and Python/PyO3 benchmark providers.
//! Neither the kernel nor its adapters import scientific reference-output arrays.

pub mod bin;
pub mod fold_input;
pub mod transit;
