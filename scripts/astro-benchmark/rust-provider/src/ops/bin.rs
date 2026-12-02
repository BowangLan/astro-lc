use super::OpOutput;
use crate::protocol::BenchmarkDataset;
use astro_lightcurve::{bin::bin_folded_input, fold_input::prepare_folded_input};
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
    dataset.prepared_folded_bin = Some(folded);
    Ok(dataset)
}

pub fn run(dataset: &BenchmarkDataset, options: &Map<String, Value>) -> Result<OpOutput, String> {
    // Fold construction/promotion is untimed; borrow the resident prepared state.
    let folded = dataset
        .prepared_folded_bin
        .as_ref()
        .ok_or("Binning input was not prepared.")?;
    Ok(OpOutput::BinnedLightCurve(bin_folded_input(
        folded,
        option(options, "binSize")?,
    )?))
}
