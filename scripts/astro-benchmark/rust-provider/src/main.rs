mod ops;
mod protocol;

use ops::OpOutput;
use protocol::{
    decode_dataset, measure_benchmark, BenchmarkDataset, BenchmarkProvider, BenchmarkRequest,
    BenchmarkResponse,
};
use serde_json::{Map, Value};
use std::fs;
use std::io::{self, Read, Write};
use std::time::Instant;

const SUPPORTED_OPS: &[&str] = &[
    "workflow.transit",
    "lightcurve.bin",
    "correctors.pld",
    "correctors.sff",
    "correctors.cbv",
    "lightcurve.flatten",
    "periodogram.bls",
    "periodogram.lomb-scargle",
];

fn provider_meta() -> BenchmarkProvider {
    BenchmarkProvider {
        id: "rust".to_string(),
        version: format!(
            "{}+astro-lightcurve.{}{}",
            env!("CARGO_PKG_VERSION"),
            astro_lightcurve::VERSION,
            if cfg!(feature = "native-accelerate") { "+apple-accelerate-newlapack-ilp64" } else { "+portable" }
        ),
        runtime: format!("Rust native ({})", std::env::consts::ARCH),
        timing_boundary:
            "native Rust algorithm API; excludes JSON parsing, IO, and process startup".to_string(),
    }
}

fn run_operation(
    operation: &str,
    dataset: &BenchmarkDataset,
    options: &Map<String, Value>,
) -> Result<OpOutput, String> {
    match operation {
        "workflow.transit" => ops::transit::run(dataset, options),
        "lightcurve.bin" => ops::bin::run(dataset, options),
        "correctors.pld" => ops::pld::run(dataset, options),
        "correctors.sff" => ops::sff::run(dataset, options),
        "correctors.cbv" => ops::cbv::run(dataset, options),
        "lightcurve.flatten" => ops::flatten::run(dataset, options),
        "periodogram.bls" => ops::bls::run(dataset, options),
        "periodogram.lomb-scargle" => ops::lomb_scargle::run(dataset, options),
        _ => Err(format!("Unsupported Rust operation: {operation}")),
    }
}

fn handle_request(req: BenchmarkRequest) -> BenchmarkResponse {
    let provider = provider_meta();
    if req.schema_version != 1 {
        return BenchmarkResponse {
            schema_version: 1,
            provider,
            case_id: req.case.id,
            status: "error".to_string(),
            setup_ms: None,
            warmup_ms: None,
            calibration_ms: None,
            samples: None,
            summary: None,
            output: None,
            validation_output: None,
            validation_error: None,
            error: Some("Unsupported schemaVersion".to_string()),
            reason: None,
            warnings: None,
            notes: None,
        };
    }

    if !SUPPORTED_OPS.contains(&req.case.operation.as_str()) {
        return BenchmarkResponse {
            schema_version: 1,
            provider,
            case_id: req.case.id,
            status: "unsupported".to_string(),
            setup_ms: None,
            warmup_ms: None,
            calibration_ms: None,
            samples: None,
            summary: None,
            output: None,
            validation_output: None,
            validation_error: None,
            error: None,
            reason: Some(format!(
                "Rust provider targets operations where Lightkurve beats TypeScript; {} is not implemented here.",
                req.case.operation
            )),
            warnings: None,
            notes: None,
        };
    }

    let setup_start = Instant::now();
    let raw_text = match fs::read_to_string(&req.dataset_path) {
        Ok(s) => s,
        Err(e) => {
            return error_response(
                provider,
                req.case.id,
                format!("Failed to read dataset: {e}"),
            )
        }
    };
    let raw_json: Value = match serde_json::from_str(&raw_text) {
        Ok(v) => v,
        Err(e) => {
            return error_response(
                provider,
                req.case.id,
                format!("Failed to parse dataset JSON: {e}"),
            )
        }
    };
    let dataset = match decode_dataset(&raw_json) {
        Ok(d) => d,
        Err(e) => return error_response(provider, req.case.id, e),
    };
    if dataset.id != req.case.dataset_id {
        return error_response(
            provider,
            req.case.id,
            "Case datasetId does not match dataset.id.".to_string(),
        );
    }
    let dataset = match prepare_operation(&req.case.operation, dataset, &req.case.options) {
        Ok(dataset) => dataset,
        Err(error) => return error_response(provider, req.case.id, error),
    };
    let setup_ms = setup_start.elapsed().as_secs_f64() * 1000.0;

    let op = req.case.operation.clone();
    let options = req.case.options.clone();
    let measured = match measure_benchmark(|| run_operation(&op, &dataset, &options), &req) {
        Ok(m) => m,
        Err(e) => return error_response(provider, req.case.id, e),
    };

    let output = match measured.last_output.summarize() {
        Ok(s) => s,
        Err(e) => return error_response(provider, req.case.id, e),
    };

    // Fresh, seeded untimed validation execution
    let mut val_options = req.case.options.clone();
    if matches!(op.as_str(), "correctors.pld" | "correctors.sff")
        && !val_options.contains_key("random_seed")
    {
        val_options.insert("random_seed".to_string(), Value::from(42));
    }
    let (validation_output, validation_error) = match decode_dataset(&raw_json)
        .and_then(|fresh| prepare_operation(&op, fresh, &val_options))
        .and_then(|fresh| run_operation(&op, &fresh, &val_options))
    {
        Ok(res) => (Some(res.to_validation_output()), None),
        Err(e) => (None, Some(e)),
    };

    BenchmarkResponse {
        schema_version: 1,
        provider,
        case_id: req.case.id,
        status: "ok".to_string(),
        setup_ms: Some(setup_ms),
        warmup_ms: Some(measured.warmup_ms),
        calibration_ms: Some(measured.calibration_ms),
        samples: Some(measured.samples),
        summary: Some(measured.summary),
        output: Some(output),
        validation_output,
        validation_error,
        error: None,
        reason: None,
        warnings: Some(Vec::new()),
        notes: Some(vec![if op == "workflow.transit" {
            "Known-period workflow: existing native flatten API, time masking, iterative clipping, compensated folding, binning and all owned stage outputs are timed; exact represented source values are prepared as float64 outside timing.".to_string()
        } else if op == "lightcurve.bin" {
            "Scalar bin reductions preserve separate multiply/add arithmetic; folding and float64 input preparation are outside timing.".to_string()
        } else {
            "Standalone native Rust provider using hardware FMA (f64::mul_add).".to_string()
        }]),
    }
}

fn prepare_operation(
    operation: &str,
    dataset: BenchmarkDataset,
    options: &Map<String, Value>,
) -> Result<BenchmarkDataset, String> {
    if operation == "lightcurve.bin" {
        ops::bin::prepare(dataset, options)
    } else if operation == "workflow.transit" {
        Ok(ops::transit::prepare(dataset))
    } else {
        Ok(dataset)
    }
}

fn error_response(
    provider: BenchmarkProvider,
    case_id: String,
    error: String,
) -> BenchmarkResponse {
    BenchmarkResponse {
        schema_version: 1,
        provider,
        case_id,
        status: "error".to_string(),
        setup_ms: None,
        warmup_ms: None,
        calibration_ms: None,
        samples: None,
        summary: None,
        output: None,
        validation_output: None,
        validation_error: None,
        error: Some(error),
        reason: None,
        warnings: None,
        notes: None,
    }
}

fn main() {
    let mut stdin_buf = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut stdin_buf) {
        let resp = error_response(
            provider_meta(),
            "invalid-request".to_string(),
            format!("stdin read failed: {e}"),
        );
        let _ = writeln!(io::stdout(), "{}", serde_json::to_string(&resp).unwrap());
        std::process::exit(1);
    }
    let req: BenchmarkRequest = match serde_json::from_str(&stdin_buf) {
        Ok(r) => r,
        Err(e) => {
            let resp = error_response(
                provider_meta(),
                "invalid-request".to_string(),
                format!("invalid request JSON: {e}"),
            );
            let _ = writeln!(io::stdout(), "{}", serde_json::to_string(&resp).unwrap());
            std::process::exit(1);
        }
    };
    let resp = handle_request(req);
    let is_err = resp.status == "error";
    writeln!(io::stdout(), "{}", serde_json::to_string(&resp).unwrap()).unwrap();
    if is_err {
        std::process::exit(1);
    }
}
