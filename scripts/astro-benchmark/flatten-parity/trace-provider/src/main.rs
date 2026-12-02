// Test-only observer; executes the production kernel, not a second implementation.
#[path = "../../../rust-provider/src/ops/mod.rs"]
mod ops;
#[path = "../../../rust-provider/src/protocol.rs"]
mod protocol;
use std::io::{self, Read};

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let request: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let dataset = protocol::decode_dataset(&request["dataset"]).unwrap();
    let mut trace = ops::flatten::FlattenTrace::default();
    let result = ops::flatten::run_with_trace(
        &dataset,
        request["options"].as_object().unwrap(),
        Some(&mut trace),
    );
    let backend = if cfg!(feature = "native-accelerate") {
        "native-accelerate"
    } else {
        "portable"
    };
    let response = match result {
        Ok(output) => {
            serde_json::json!({"status":"ok", "backend":backend, "fields":output.to_validation_output().fields, "trace":trace})
        }
        Err(error) => {
            serde_json::json!({"status":"error", "backend":backend, "error":error, "trace":trace})
        }
    };
    println!("{}", serde_json::to_string(&response).unwrap());
}
