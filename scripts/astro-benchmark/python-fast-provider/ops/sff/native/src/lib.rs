//! Compiled SFF kernel shared with the standalone Rust provider. No Python calls
//! or subprocesses occur inside the port; PyO3 only adapts the input/output lists.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::{Map, Value};

#[allow(dead_code)]
#[path = "../../../../../rust-provider/src/protocol.rs"]
mod protocol;
mod ops {
    pub enum OpOutput {
        LightCurve {
            flux: Vec<f64>,
            flux_error: Vec<f64>,
            trend: Option<Vec<f64>>,
        },
    }
}
#[allow(dead_code)]
#[path = "../../../../../rust-provider/src/ops/sff.rs"]
mod sff;

fn float_array(values: Vec<f64>, is_f32: bool) -> protocol::FloatArray {
    if is_f32 {
        protocol::FloatArray::F32(values.into_iter().map(|v| v as f32).collect())
    } else {
        protocol::FloatArray::F64(values)
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn sff_correct_core(
    time: Vec<f64>,
    flux: Vec<f64>,
    flux_error: Vec<f64>,
    flux_is_f32: bool,
    flux_error_is_f32: bool,
    centroid_col: Vec<f64>,
    centroid_row: Vec<f64>,
    windows: i64,
    bins: i64,
    timescale: f64,
    restore_trend: bool,
    random_seed: i64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if windows < 1
        || windows > 100_000
        || bins < 1
        || bins > 2048
        || !timescale.is_finite()
        || timescale <= 0.0
    {
        return Err(PyValueError::new_err(
            "SFF windows, bins, or timescale settings are invalid.",
        ));
    }
    let dataset = protocol::BenchmarkDataset {
        id: String::new(),
        kind: String::new(),
        mission: None,
        time,
        flux: Some(float_array(flux, flux_is_f32)),
        flux_error: if flux_error.is_empty() {
            None
        } else {
            Some(float_array(flux_error, flux_error_is_f32))
        },
        centroid_col: Some(centroid_col),
        centroid_row: Some(centroid_row),
        cadenceno: None,
        source_indices: Vec::new(),
        pixel_frames: None,
        cbvs: None,
        unit: Some("electron / s".into()),
    };
    let mut options = Map::new();
    options.insert("windows".into(), Value::from(windows));
    options.insert("bins".into(), Value::from(bins));
    options.insert("timescale".into(), Value::from(timescale));
    options.insert("restore_trend".into(), Value::from(restore_trend));
    options.insert("random_seed".into(), Value::from(random_seed));
    let ops::OpOutput::LightCurve {
        flux, flux_error, ..
    } = sff::run(&dataset, &options).map_err(PyValueError::new_err)?;
    Ok((flux, flux_error))
}

#[pymodule]
fn fa_sff_core_sff_correct_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sff_correct_core, m)?)?;
    Ok(())
}
