//! Hand-written PyO3 boundary over shared Rust bin and transit helpers.
//! Python list extraction and result construction are included in Python API timings.
use astro_lightcurve::bin::BinnedLightCurve;
use astro_lightcurve::transit::{complete_transit_workflow, CurveColumns, TransitOptions};
use astro_lightcurve::{bin::bin_light_curve, fold_input::prepare_folded_input};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Direct portable mask helper for independent upstream comparisons.
#[pyfunction]
fn outlier_mask_core(flux: Vec<f64>, sigma: f64) -> PyResult<Vec<bool>> {
    astro_lightcurve::transit::outlier_mask(&flux, sigma).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (time, flux, flux_error, source_indices, bin_size))]
fn bin_lightcurve_core(
    py: Python<'_>,
    time: Vec<f64>,
    flux: Vec<f64>,
    flux_error: Option<Vec<f64>>,
    source_indices: Vec<u32>,
    bin_size: f64,
) -> PyResult<Py<PyDict>> {
    let result = bin_light_curve(
        &time,
        &flux,
        flux_error.as_deref(),
        &source_indices,
        bin_size,
    )
    .map_err(PyValueError::new_err)?;
    bin_to_dict(py, result)
}

fn bin_to_dict(py: Python<'_>, result: BinnedLightCurve) -> PyResult<Py<PyDict>> {
    let output = PyDict::new(py);
    output.set_item("time", result.time)?;
    output.set_item("flux", result.flux)?;
    output.set_item("fluxError", result.flux_error)?;
    output.set_item("counts", result.counts)?;
    output.set_item("memberOffsets", result.member_offsets)?;
    output.set_item("memberSourceIndices", result.member_source_indices)?;
    output.set_item("binStart", result.bin_start)?;
    output.set_item("binSize", result.bin_size)?;
    Ok(output.unbind())
}

#[pyfunction]
#[pyo3(signature = (time, flux, flux_error, source_indices, period, epoch))]
fn fold_lightcurve_core(
    py: Python<'_>,
    time: Vec<f64>,
    flux: Vec<f64>,
    flux_error: Option<Vec<f64>>,
    source_indices: Vec<u32>,
    period: f64,
    epoch: f64,
) -> PyResult<Py<PyDict>> {
    let result = prepare_folded_input(
        &time,
        &flux,
        flux_error.as_deref(),
        &source_indices,
        period,
        epoch,
    )
    .map_err(PyValueError::new_err)?;
    let output = PyDict::new(py);
    output.set_item("time", result.time)?;
    output.set_item("originalTime", result.original_time)?;
    output.set_item("flux", result.flux)?;
    output.set_item("fluxError", result.flux_error)?;
    output.set_item("sourceIndices", result.source_indices)?;
    Ok(output.unbind())
}

fn curve_to_dict(py: Python<'_>, curve: CurveColumns) -> PyResult<Bound<'_, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("time", curve.time)?;
    output.set_item("flux", curve.flux)?;
    output.set_item("fluxError", curve.flux_error)?;
    output.set_item("sourceIndices", curve.source_indices)?;
    Ok(output)
}

/// The existing flatten binding is called first in the same timed Python API.
/// All native selections, folding, binning, and Python stage outputs follow here.
#[pyfunction]
fn transit_from_flattened_core(
    py: Python<'_>,
    time: Vec<f64>,
    flux: Vec<f64>,
    flux_error: Vec<f64>,
    source_indices: Vec<u32>,
    exclude_time_ranges: Vec<[f64; 2]>,
    outlier_sigma: f64,
    period: f64,
    epoch: f64,
    bin_size: f64,
) -> PyResult<Py<PyDict>> {
    let result = complete_transit_workflow(
        CurveColumns {
            time,
            flux,
            flux_error,
            source_indices,
        },
        &TransitOptions {
            exclude_time_ranges,
            outlier_sigma,
            period,
            epoch,
            bin_size,
        },
    )
    .map_err(PyValueError::new_err)?;
    let output = PyDict::new(py);
    output.set_item("flattened", curve_to_dict(py, result.flattened)?)?;
    output.set_item("masked", curve_to_dict(py, result.masked)?)?;
    output.set_item("clipped", curve_to_dict(py, result.clipped)?)?;
    let folded = curve_to_dict(py, result.folded)?;
    folded.set_item("originalTime", result.original_time)?;
    folded.set_item("period", result.period)?;
    folded.set_item("epoch", result.epoch)?;
    output.set_item("folded", folded)?;
    output.set_item("binned", bin_to_dict(py, result.binned)?)?;
    Ok(output.unbind())
}

#[pyfunction]
fn implementation_version() -> String {
    format!(
        "astro-lightcurve/{};astro-python/{}",
        astro_lightcurve::VERSION,
        env!("CARGO_PKG_VERSION")
    )
}

#[pymodule]
fn fa_bin_core_bin_lightcurve_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(implementation_version, m)?)?;
    m.add_function(wrap_pyfunction!(outlier_mask_core, m)?)?;
    m.add_function(wrap_pyfunction!(bin_lightcurve_core, m)?)?;
    m.add_function(wrap_pyfunction!(fold_lightcurve_core, m)?)?;
    m.add_function(wrap_pyfunction!(transit_from_flattened_core, m)?)?;
    Ok(())
}
