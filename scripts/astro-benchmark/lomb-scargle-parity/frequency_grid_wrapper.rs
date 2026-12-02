#![allow(dead_code, unexpected_cfgs)]
//! Test-only transport for the actual production explicit-frequency kernel.
//! It does not implement LS and is never used as a scientific oracle.
#[path = "../rust-provider/src/ops/mod.rs"]
mod ops;
#[path = "../rust-provider/src/protocol.rs"]
mod protocol;
use std::io::Read;
fn main() {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let value: serde_json::Value = serde_json::from_str(&input).unwrap();
    let array = |key: &str| -> Vec<f64> {
        value[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let result = ops::lomb_scargle::amplitude_on_frequency_grid(
        &array("time"),
        &array("flux"),
        &array("frequency"),
    );
    match result {
        Ok(power) => println!("{}", serde_json::json!({"power": power})),
        Err(error) => println!("{}", serde_json::json!({"error": error})),
    }
}
