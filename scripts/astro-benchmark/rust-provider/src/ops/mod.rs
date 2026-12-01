pub mod bin;
pub mod bls;
pub mod cbv;
pub mod flatten;
pub mod lomb_scargle;
pub mod pld;
pub mod sff;
pub mod transit;

use crate::protocol::{encode_validation_values, ValidationOutput};
use serde_json::{Map, Value};

pub enum OpOutput {
    Transit(astro_lightcurve::transit::TransitOutput),
    BinnedLightCurve(astro_lightcurve::bin::BinnedLightCurve),
    LightCurve {
        flux: Vec<f64>,
        flux_error: Vec<f64>,
        trend: Option<Vec<f64>>,
    },
    Bls {
        period: Vec<f64>,
        power: Vec<f64>,
        transit_time: Vec<f64>,
        duration: Vec<f64>,
    },
    LombScargle {
        period: Vec<f64>,
        power: Vec<f64>,
    },
}

impl OpOutput {
    pub fn summarize(&self) -> Result<Value, String> {
        match self {
            OpOutput::Transit(output) => Ok(serde_json::json!({
                "flattenedSamples": output.flattened.time.len(),
                "maskedSamples": output.masked.time.len(),
                "clippedSamples": output.clipped.time.len(),
                "foldedSamples": output.folded.time.len(),
                "bins": output.binned.time.len(),
            })),
            OpOutput::LightCurve { flux, .. }
            | OpOutput::BinnedLightCurve(astro_lightcurve::bin::BinnedLightCurve {
                flux, ..
            }) => {
                let mut finite_flux = 0usize;
                let mut flux_sum = 0.0f64;
                for &v in flux {
                    if v.is_finite() {
                        finite_flux += 1;
                        flux_sum += v;
                    }
                }
                if finite_flux == 0 {
                    return Err("Algorithm returned no finite flux samples.".to_string());
                }
                Ok(serde_json::json!({
                    "samples": flux.len(),
                    "finiteFlux": finite_flux,
                    "fluxSum": flux_sum,
                }))
            }
            OpOutput::Bls { period, power, .. } | OpOutput::LombScargle { period, power } => {
                let finite_power = power.iter().filter(|v| v.is_finite()).count();
                if power.is_empty() || finite_power == 0 {
                    return Err("Period search returned no finite trials.".to_string());
                }
                Ok(serde_json::json!({
                    "trialCount": period.len(),
                    "finitePower": finite_power,
                }))
            }
        }
    }

    pub fn to_validation_output(&self) -> ValidationOutput {
        let mut fields = Map::new();
        match self {
            OpOutput::Transit(output) => {
                for (stage, curve) in [
                    ("flattened", &output.flattened),
                    ("masked", &output.masked),
                    ("clipped", &output.clipped),
                    ("folded", &output.folded),
                ] {
                    for (name, values) in [
                        ("time", &curve.time),
                        ("flux", &curve.flux),
                        ("fluxError", &curve.flux_error),
                    ] {
                        fields.insert(format!("{stage}.{name}"), encode_validation_values(values));
                    }
                    fields.insert(
                        format!("{stage}.sourceIndices"),
                        encode_validation_values(
                            &curve
                                .source_indices
                                .iter()
                                .map(|&v| v as f64)
                                .collect::<Vec<_>>(),
                        ),
                    );
                }
                fields.insert(
                    "folded.originalTime".into(),
                    encode_validation_values(&output.original_time),
                );
                fields.insert("period".into(), encode_validation_values(&[output.period]));
                fields.insert("epoch".into(), encode_validation_values(&[output.epoch]));
                insert_bin_fields(&mut fields, "binned.", &output.binned);
            }
            OpOutput::BinnedLightCurve(curve) => {
                insert_bin_fields(&mut fields, "", curve);
            }
            OpOutput::LightCurve {
                flux,
                flux_error,
                trend,
            } => {
                fields.insert("flux".to_string(), encode_validation_values(flux));
                fields.insert(
                    "fluxError".to_string(),
                    encode_validation_values(flux_error),
                );
                if let Some(t) = trend {
                    fields.insert("trend".to_string(), encode_validation_values(t));
                }
            }
            OpOutput::Bls {
                period,
                power,
                transit_time,
                duration,
            } => {
                let mut order: Vec<usize> = (0..period.len()).collect();
                order.sort_by(|&a, &b| period[a].total_cmp(&period[b]));
                let p: Vec<f64> = order.iter().map(|&i| period[i]).collect();
                let pw: Vec<f64> = order.iter().map(|&i| power[i]).collect();
                let tt: Vec<f64> = order.iter().map(|&i| transit_time[i]).collect();
                let dur: Vec<f64> = order.iter().map(|&i| duration[i]).collect();
                fields.insert("period".to_string(), encode_validation_values(&p));
                fields.insert("power".to_string(), encode_validation_values(&pw));
                fields.insert("transitTime".to_string(), encode_validation_values(&tt));
                fields.insert("duration".to_string(), encode_validation_values(&dur));
            }
            OpOutput::LombScargle { period, power } => {
                let mut order: Vec<usize> = (0..period.len()).collect();
                order.sort_by(|&a, &b| period[a].total_cmp(&period[b]));
                let p: Vec<f64> = order.iter().map(|&i| period[i]).collect();
                let pw: Vec<f64> = order.iter().map(|&i| power[i]).collect();
                fields.insert("period".to_string(), encode_validation_values(&p));
                fields.insert("power".to_string(), encode_validation_values(&pw));
            }
        }
        ValidationOutput {
            schema_version: 1,
            fields,
        }
    }
}

fn insert_bin_fields(
    fields: &mut Map<String, Value>,
    prefix: &str,
    curve: &astro_lightcurve::bin::BinnedLightCurve,
) {
    for (name, values) in [
        ("time", curve.time.as_slice()),
        ("flux", &curve.flux),
        ("fluxError", &curve.flux_error),
        ("binStart", &[curve.bin_start]),
        ("binSize", &[curve.bin_size]),
    ] {
        fields.insert(format!("{prefix}{name}"), encode_validation_values(values));
    }
    for (name, values) in [
        ("counts", &curve.counts),
        ("memberOffsets", &curve.member_offsets),
        ("memberSourceIndices", &curve.member_source_indices),
    ] {
        fields.insert(
            format!("{prefix}{name}"),
            encode_validation_values(&values.iter().map(|&v| v as f64).collect::<Vec<_>>()),
        );
    }
}
