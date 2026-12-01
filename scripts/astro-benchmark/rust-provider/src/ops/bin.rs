use super::OpOutput;
use crate::protocol::BenchmarkDataset;
use astro_lightcurve::{bin::bin_light_curve, fold_input::prepare_folded_input};
use serde_json::{Map, Value};

fn option(options: &Map<String, Value>, name: &str) -> Result<f64, String> {
    options
        .get(name)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("Binning requires numeric {name}."))
}

/// Fold once during adapter setup; only the bin kernel is timed.
pub fn prepare(
    mut dataset: BenchmarkDataset,
    options: &Map<String, Value>,
) -> Result<BenchmarkDataset, String> {
    let flux = dataset
        .flux
        .as_ref()
        .ok_or("Binning requires dataset.flux.")?
        .to_f64_vec();
    let errors = dataset
        .flux_error
        .as_ref()
        .map(|values| values.to_f64_vec());
    let folded = prepare_folded_input(
        &dataset.time,
        &flux,
        errors.as_deref(),
        &dataset.source_indices,
        option(options, "period")?,
        option(options, "epoch")?,
    )?;
    dataset.time = folded.time;
    dataset.flux = Some(crate::protocol::FloatArray::F64(folded.flux));
    dataset.flux_error = folded.flux_error.map(crate::protocol::FloatArray::F64);
    dataset.source_indices = folded.source_indices;
    Ok(dataset)
}

pub fn run(dataset: &BenchmarkDataset, options: &Map<String, Value>) -> Result<OpOutput, String> {
    // Dataset was promoted and folded outside timing, so borrow resident arrays.
    let crate::protocol::FloatArray::F64(flux) =
        dataset.flux.as_ref().ok_or("Binning requires flux.")?
    else {
        return Err("Binning input was not prepared.".into());
    };
    let errors = match &dataset.flux_error {
        Some(crate::protocol::FloatArray::F64(values)) => Some(values.as_slice()),
        None => None,
        _ => return Err("Binning errors were not prepared.".into()),
    };
    Ok(OpOutput::BinnedLightCurve(bin_light_curve(
        &dataset.time,
        flux,
        errors,
        &dataset.source_indices,
        option(options, "binSize")?,
    )?))
}
