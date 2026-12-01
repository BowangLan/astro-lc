use super::{flatten, OpOutput};
use crate::protocol::{BenchmarkDataset, FloatArray};
use astro_lightcurve::transit::{complete_transit_workflow, CurveColumns, TransitOptions};
use serde_json::{Map, Value};

pub fn prepare(mut dataset: BenchmarkDataset) -> BenchmarkDataset {
    // Exact represented source values become resident f64 inputs, as in the
    // TypeScript/PyO3 adapters. FITS >f4 also takes SciPy's f64 filtering path.
    dataset.flux = dataset
        .flux
        .map(|values| FloatArray::F64(values.to_f64_vec()));
    dataset.flux_error = dataset
        .flux_error
        .map(|values| FloatArray::F64(values.to_f64_vec()));
    dataset
}

fn numeric(options: &Map<String, Value>, key: &str) -> Result<f64, String> {
    options
        .get(key)
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("Transit workflow requires finite {key}."))
}

pub fn run(dataset: &BenchmarkDataset, options: &Map<String, Value>) -> Result<OpOutput, String> {
    let ranges: Vec<[f64; 2]> = serde_json::from_value(
        options
            .get("excludeTimeRanges")
            .ok_or("Transit workflow requires excludeTimeRanges.")?
            .clone(),
    )
    .map_err(|error| format!("Invalid excludeTimeRanges: {error}"))?;
    let settings = TransitOptions {
        exclude_time_ranges: ranges,
        outlier_sigma: numeric(options, "outlierSigma")?,
        period: numeric(options, "period")?,
        epoch: numeric(options, "epoch")?,
        bin_size: numeric(options, "binSize")?,
    };
    let mut flatten_options = Map::new();
    flatten_options.insert(
        "windowLength".into(),
        options
            .get("windowLength")
            .ok_or("Transit workflow requires windowLength.")?
            .clone(),
    );
    let OpOutput::LightCurve {
        flux, flux_error, ..
    } = flatten::run(dataset, &flatten_options)?
    else {
        return Err("Flatten returned an unexpected output variant.".into());
    };
    Ok(OpOutput::Transit(complete_transit_workflow(
        CurveColumns {
            time: dataset.time.clone(),
            flux,
            flux_error,
            source_indices: dataset.source_indices.clone(),
        },
        &settings,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::decode_dataset;
    #[test]
    fn full_operation_serializes_all_required_stages_and_lineage() {
        let raw = serde_json::json!({"schemaVersion":1,"id":"synthetic","kind":"lightcurve",
            "time":{"dtype":"float64","values":[0.,1.,2.,3.,4.]},
            "flux":{"dtype":"float32","byteOrder":">","values":[100.,100.,100.,100.,100.]},
            "fluxError":{"dtype":"float32","byteOrder":">","values":[1.,1.,1.,1.,1.]},
            "sourceIndices":{"dtype":"uint32","values":[10,20,30,40,50]}});
        let dataset = prepare(decode_dataset(&raw).unwrap());
        let options = serde_json::json!({"windowLength":1001,"excludeTimeRanges":[[1.,2.]],"outlierSigma":6.,"period":2.,"epoch":0.,"binSize":0.5});
        let output = run(&dataset, options.as_object().unwrap()).unwrap();
        let validation = output.to_validation_output();
        assert_eq!(validation.fields.len(), 27);
        assert_eq!(
            validation.fields["flattened.flux"],
            serde_json::json!([1., 1., 1., 1., 1.])
        );
        assert_eq!(
            validation.fields["masked.sourceIndices"],
            serde_json::json!([10., 40., 50.])
        );
        assert_eq!(
            validation.fields["folded.sourceIndices"],
            serde_json::json!([40., 10., 50.])
        );
        assert_eq!(
            validation.fields["folded.originalTime"],
            serde_json::json!([3., 0., 4.])
        );
        assert_eq!(
            validation.fields["binned.counts"],
            serde_json::json!([1., 2.])
        );
        assert_eq!(
            validation.fields["binned.memberOffsets"],
            serde_json::json!([0., 1., 3.])
        );
        assert_eq!(validation.fields["period"], serde_json::json!([2.]));
        assert!(output.summarize().is_ok());
    }
}
