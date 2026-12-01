pub mod bls;
pub mod cbv;
pub mod flatten;
pub mod lomb_scargle;
pub mod pld;
pub mod sff;

use serde_json::{Map, Value};
use crate::protocol::{encode_validation_values, ValidationOutput};

pub enum OpOutput {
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
            OpOutput::LightCurve { flux, .. } => {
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
            OpOutput::LightCurve { flux, flux_error, trend } => {
                fields.insert("flux".to_string(), encode_validation_values(flux));
                fields.insert("fluxError".to_string(), encode_validation_values(flux_error));
                if let Some(t) = trend {
                    fields.insert("trend".to_string(), encode_validation_values(t));
                }
            }
            OpOutput::Bls { period, power, transit_time, duration } => {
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
