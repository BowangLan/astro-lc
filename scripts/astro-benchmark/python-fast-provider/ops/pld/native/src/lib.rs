//! Native PLD computation shared with the standalone provider; no Python callbacks.
#![allow(dead_code)]
use protocol::{BenchmarkDataset, FloatArray, PixelFrames};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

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
#[path = "../../../../../rust-provider/src/ops/pld.rs"]
mod pld;

fn float_array(values: Vec<f64>, single: bool) -> FloatArray {
    if single {
        FloatArray::F32(values.into_iter().map(|v| v as f32).collect())
    } else {
        FloatArray::F64(values)
    }
}

#[pyfunction]
fn pld_extract_core(
    time: Vec<f64>,
    pixel_values: Vec<f64>,
    pixel_errors: Vec<f64>,
    values_is_f32: bool,
    errors_is_f32: bool,
    width: i64,
    height: i64,
    cadence_rows: Vec<i64>,
    pipeline_mask: Vec<bool>,
    mission: &str,
    pld_order: i64,
    pca_components: i64,
    random_seed: i64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if width <= 0 || height <= 0 {
        return Err(PyValueError::new_err(
            "Pixel frame dimensions must be positive.",
        ));
    }
    if cadence_rows.len() != time.len() {
        return Err(PyValueError::new_err(
            "Pixel rows and observation times are not aligned.",
        ));
    }
    if time.is_empty() {
        return Err(PyValueError::new_err(
            "PLD has no cadences with valid flux and uncertainties.",
        ));
    }
    if pixel_values.is_empty() || pixel_errors.len() != pixel_values.len() {
        return Err(PyValueError::new_err(
            "PLD requires pixel flux values and uncertainties of matching length.",
        ));
    }
    let frame_size = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| PyValueError::new_err("Pixel frame dimensions must be positive."))?;
    let mut rows = Vec::with_capacity(cadence_rows.len());
    for row in cadence_rows {
        if row < 0
            || row > u32::MAX as i64
            || (row as usize)
                .checked_add(1)
                .and_then(|r| r.checked_mul(frame_size))
                .is_none_or(|end| end > pixel_values.len())
        {
            return Err(PyValueError::new_err(
                "Cadence row index is out of bounds for pixel cube.",
            ));
        }
        rows.push(row as u32);
    }
    if pld_order < 0 || pca_components < 0 {
        return Err(PyValueError::new_err(
            "PLD order, PCA, spline, clipping, or iteration settings are invalid.",
        ));
    }
    let dataset = BenchmarkDataset {
        id: String::new(),
        kind: "pixels".into(),
        mission: Some(mission.into()),
        time,
        flux: None,
        flux_error: None,
        centroid_col: None,
        centroid_row: None,
        cadenceno: None,
        source_indices: Vec::new(),
        cbvs: None,
        unit: None,
        pixel_frames: Some(PixelFrames {
            width: width as usize,
            height: height as usize,
            values: float_array(pixel_values, values_is_f32),
            errors: Some(float_array(pixel_errors, errors_is_f32)),
            background: None,
            cadence_rows: rows,
            pipeline_mask: Some(pipeline_mask),
            column: 0.0,
            row: 0.0,
        }),
    };
    let mut options = serde_json::Map::new();
    if pld_order != 0 {
        options.insert("pld_order".into(), pld_order.into());
    }
    if pca_components != 0 {
        options.insert("pca_components".into(), pca_components.into());
    }
    options.insert("random_seed".into(), random_seed.into());
    let ops::OpOutput::LightCurve {
        flux, flux_error, ..
    } = pld::run(&dataset, &options).map_err(PyValueError::new_err)?;
    Ok((flux, flux_error))
}

#[pymodule]
fn fa_pld_core_pld_extract_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pld_extract_core, m)?)?;
    Ok(())
}
