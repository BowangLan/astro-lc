use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::time::Instant;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkRequest {
    pub schema_version: u32,
    pub case: BenchmarkCase,
    pub dataset_path: String,
    pub warmup: usize,
    pub samples: usize,
    pub min_sample_ms: f64,
    pub max_batch_iterations: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkCase {
    pub id: String,
    pub operation: String,
    pub dataset_id: String,
    pub options: Map<String, Value>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkSample {
    pub total_ms: f64,
    pub iterations: usize,
    pub ms_per_iteration: f64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkSummary {
    pub median_ms: f64,
    pub p95_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkProvider {
    pub id: String,
    pub version: String,
    pub runtime: String,
    pub timing_boundary: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ValidationOutput {
    pub schema_version: u32,
    pub fields: Map<String, Value>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkResponse {
    pub schema_version: u32,
    pub provider: BenchmarkProvider,
    pub case_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub setup_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warmup_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub samples: Option<Vec<BenchmarkSample>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<BenchmarkSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validation_output: Option<ValidationOutput>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validation_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warnings: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notes: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub enum FloatArray {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl FloatArray {
    pub fn len(&self) -> usize {
        match self {
            FloatArray::F32(v) => v.len(),
            FloatArray::F64(v) => v.len(),
        }
    }

    pub fn is_f32(&self) -> bool {
        matches!(self, FloatArray::F32(_))
    }

    pub fn to_f64_vec(&self) -> Vec<f64> {
        match self {
            FloatArray::F32(v) => v.iter().map(|&x| x as f64).collect(),
            FloatArray::F64(v) => v.clone(),
        }
    }

    #[inline]
    pub fn get_f64(&self, idx: usize) -> f64 {
        match self {
            FloatArray::F32(v) => v[idx] as f64,
            FloatArray::F64(v) => v[idx],
        }
    }
}

#[derive(Debug, Clone)]
pub struct PixelFrames {
    pub width: usize,
    pub height: usize,
    pub values: FloatArray,
    pub errors: Option<FloatArray>,
    pub background: Option<FloatArray>,
    pub cadence_rows: Vec<u32>,
    pub pipeline_mask: Option<Vec<bool>>,
    pub column: f64,
    pub row: f64,
}

#[derive(Debug, Clone)]
pub struct CbvSet {
    pub cbv_type: String,
    pub band: Option<i64>,
    pub time: Vec<f64>,
    pub cadenceno: Vec<i32>,
    pub vectors: HashMap<usize, Vec<f64>>,
}

#[derive(Debug, Clone)]
pub struct BenchmarkDataset {
    /// Untimed operation-owned input; never decoded from the JSON wire dataset.
    pub prepared_folded_bin: Option<astro_lightcurve::fold_input::FoldedBinInput>,
    pub id: String,
    pub kind: String,
    pub mission: Option<String>,
    pub time: Vec<f64>,
    pub flux: Option<FloatArray>,
    pub flux_error: Option<FloatArray>,
    pub centroid_col: Option<Vec<f64>>,
    pub centroid_row: Option<Vec<f64>>,
    pub cadenceno: Option<Vec<i32>>,
    pub source_indices: Vec<u32>,
    pub pixel_frames: Option<PixelFrames>,
    pub cbvs: Option<Vec<CbvSet>>,
    pub unit: Option<String>,
}

fn decode_float_array(val: &Value, field: &str) -> Result<FloatArray, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{field} must be an object"))?;
    let dtype = obj
        .get("dtype")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("{field}.dtype missing"))?;
    let arr = obj
        .get("values")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{field}.values missing"))?;
    match dtype {
        "float32" => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                if item.is_null() {
                    out.push(f32::NAN);
                } else {
                    let x = item
                        .as_f64()
                        .ok_or_else(|| format!("{field}.values contains non-number"))?;
                    out.push(x as f32);
                }
            }
            Ok(FloatArray::F32(out))
        }
        "float64" => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                if item.is_null() {
                    out.push(f64::NAN);
                } else {
                    let x = item
                        .as_f64()
                        .ok_or_else(|| format!("{field}.values contains non-number"))?;
                    out.push(x);
                }
            }
            Ok(FloatArray::F64(out))
        }
        other => Err(format!("{field} unsupported float dtype: {other}")),
    }
}

fn decode_f64_vec(val: &Value, field: &str) -> Result<Vec<f64>, String> {
    Ok(decode_float_array(val, field)?.to_f64_vec())
}

fn decode_u32_vec(val: &Value, field: &str) -> Result<Vec<u32>, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{field} must be an object"))?;
    let arr = obj
        .get("values")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{field}.values missing"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(x) = item.as_u64() {
            out.push(x as u32);
        } else if let Some(f) = item.as_f64() {
            if f.is_finite() && f >= 0.0 && f <= (u32::MAX as f64) && f.fract() == 0.0 {
                out.push(f as u32);
            } else {
                return Err(format!("{field}.values contains non-uint: {f}"));
            }
        } else {
            return Err(format!("{field}.values contains non-uint"));
        }
    }
    Ok(out)
}

fn decode_i32_vec(val: &Value, field: &str) -> Result<Vec<i32>, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{field} must be an object"))?;
    let arr = obj
        .get("values")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{field}.values missing"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(x) = item.as_i64() {
            out.push(x as i32);
        } else if let Some(f) = item.as_f64() {
            if f.is_finite() && f >= (i32::MIN as f64) && f <= (i32::MAX as f64) && f.fract() == 0.0
            {
                out.push(f as i32);
            } else {
                return Err(format!("{field}.values contains non-int: {f}"));
            }
        } else {
            return Err(format!("{field}.values contains non-int"));
        }
    }
    Ok(out)
}

pub fn decode_dataset(val: &Value) -> Result<BenchmarkDataset, String> {
    let obj = val.as_object().ok_or("Dataset must be an object")?;
    let id = obj
        .get("id")
        .and_then(|v| v.as_str())
        .ok_or("dataset.id missing")?
        .to_string();
    let kind = obj
        .get("kind")
        .and_then(|v| v.as_str())
        .ok_or("dataset.kind missing")?
        .to_string();
    let mission = obj
        .get("mission")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let unit = obj
        .get("unit")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let time = decode_f64_vec(obj.get("time").ok_or("time missing")?, "time")?;
    let source_indices = decode_u32_vec(
        obj.get("sourceIndices").ok_or("sourceIndices missing")?,
        "sourceIndices",
    )?;
    let flux = match obj.get("flux") {
        Some(v) if !v.is_null() => Some(decode_float_array(v, "flux")?),
        _ => None,
    };
    let flux_error = match obj.get("fluxError") {
        Some(v) if !v.is_null() => Some(decode_float_array(v, "fluxError")?),
        _ => None,
    };
    let centroid_col = match obj.get("centroidCol") {
        Some(v) if !v.is_null() => Some(decode_f64_vec(v, "centroidCol")?),
        _ => None,
    };
    let centroid_row = match obj.get("centroidRow") {
        Some(v) if !v.is_null() => Some(decode_f64_vec(v, "centroidRow")?),
        _ => None,
    };
    let cadenceno = match obj.get("cadenceno") {
        Some(v) if !v.is_null() => Some(decode_i32_vec(v, "cadenceno")?),
        _ => None,
    };
    let pixel_frames = match obj.get("pixelFrames") {
        Some(v) if !v.is_null() => {
            let pf = v.as_object().ok_or("pixelFrames must be object")?;
            let width = pf.get("width").and_then(|x| x.as_u64()).ok_or("width")? as usize;
            let height = pf.get("height").and_then(|x| x.as_u64()).ok_or("height")? as usize;
            let values = decode_float_array(
                pf.get("values").ok_or("pixelFrames.values")?,
                "pixelFrames.values",
            )?;
            let errors = match pf.get("errors") {
                Some(e) if !e.is_null() => Some(decode_float_array(e, "pixelFrames.errors")?),
                _ => None,
            };
            let background = match pf.get("background") {
                Some(b) if !b.is_null() => Some(decode_float_array(b, "pixelFrames.background")?),
                _ => None,
            };
            let cadence_rows = decode_u32_vec(
                pf.get("cadenceRows").ok_or("pixelFrames.cadenceRows")?,
                "pixelFrames.cadenceRows",
            )?;
            let pipeline_mask = match pf.get("pipelineMask") {
                Some(pm) if !pm.is_null() => {
                    let arr = pm.as_array().ok_or("pipelineMask must be array")?;
                    Some(arr.iter().map(|b| b.as_bool().unwrap_or(false)).collect())
                }
                _ => None,
            };
            let column = pf.get("column").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let row = pf.get("row").and_then(|x| x.as_f64()).unwrap_or(0.0);
            Some(PixelFrames {
                width,
                height,
                values,
                errors,
                background,
                cadence_rows,
                pipeline_mask,
                column,
                row,
            })
        }
        _ => None,
    };
    let cbvs = match obj.get("cbvs") {
        Some(v) if !v.is_null() => {
            let arr = v.as_array().ok_or("cbvs must be array")?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let c = item.as_object().ok_or("cbv item must be object")?;
                let cbv_type = c
                    .get("cbvType")
                    .and_then(|x| x.as_str())
                    .ok_or("cbvType missing")?
                    .to_string();
                let band = c.get("band").and_then(|x| x.as_i64());
                let cbv_time = decode_f64_vec(c.get("time").ok_or("cbv.time")?, "cbv.time")?;
                let cbv_cad =
                    decode_i32_vec(c.get("cadenceno").ok_or("cbv.cadenceno")?, "cbv.cadenceno")?;
                let vecs_obj = c
                    .get("vectors")
                    .and_then(|x| x.as_object())
                    .ok_or("cbv.vectors")?;
                let mut vectors = HashMap::new();
                for (k, col) in vecs_obj {
                    let idx: usize = k.parse().map_err(|_| format!("invalid cbv key {k}"))?;
                    vectors.insert(idx, decode_f64_vec(col, &format!("cbv.vectors.{k}"))?);
                }
                out.push(CbvSet {
                    cbv_type,
                    band,
                    time: cbv_time,
                    cadenceno: cbv_cad,
                    vectors,
                });
            }
            Some(out)
        }
        _ => None,
    };
    Ok(BenchmarkDataset {
        prepared_folded_bin: None,
        id,
        kind,
        mission,
        time,
        flux,
        flux_error,
        centroid_col,
        centroid_row,
        cadenceno,
        source_indices,
        pixel_frames,
        cbvs,
        unit,
    })
}

pub fn encode_validation_values(values: &[f64]) -> Value {
    let arr: Vec<Value> = values
        .iter()
        .map(|&v| {
            if v.is_nan() {
                Value::String("NaN".to_string())
            } else if v.is_infinite() {
                if v.is_sign_positive() {
                    Value::String("+Infinity".to_string())
                } else {
                    Value::String("-Infinity".to_string())
                }
            } else if v == 0.0 && v.is_sign_negative() {
                Value::String("-0".to_string())
            } else {
                serde_json::Number::from_f64(v)
                    .map(Value::Number)
                    .unwrap_or_else(|| Value::String("NaN".to_string()))
            }
        })
        .collect();
    Value::Array(arr)
}

pub fn summarize_benchmark(samples: &[BenchmarkSample]) -> BenchmarkSummary {
    let mut values: Vec<f64> = samples.iter().map(|s| s.ms_per_iteration).collect();
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    let median_ms = if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    };
    let p95_idx = ((n as f64) * 0.95).ceil() as usize;
    let p95_ms = values[p95_idx.saturating_sub(1).min(n - 1)];
    let mean_ms = values.iter().sum::<f64>() / (n as f64);
    BenchmarkSummary {
        median_ms,
        p95_ms,
        min_ms: values[0],
        max_ms: values[n - 1],
        mean_ms,
    }
}

pub struct MeasuredResult<T> {
    pub warmup_ms: f64,
    pub calibration_ms: f64,
    pub samples: Vec<BenchmarkSample>,
    pub summary: BenchmarkSummary,
    pub last_output: T,
}

pub fn measure_benchmark<T, F>(
    mut f: F,
    req: &BenchmarkRequest,
) -> Result<MeasuredResult<T>, String>
where
    F: FnMut() -> Result<T, String>,
{
    let mut warmup_ms = 0.0;
    let mut calibration_ms = 0.0;
    let mut estimate_ms = 0.0;
    let mut last_output: Option<T> = None;

    for _ in 0..req.warmup {
        let t0 = Instant::now();
        let out = std::hint::black_box(f()?);
        estimate_ms = t0.elapsed().as_secs_f64() * 1000.0;
        warmup_ms += estimate_ms;
        last_output = Some(out);
    }
    if req.warmup == 0 {
        let t0 = Instant::now();
        let out = std::hint::black_box(f()?);
        estimate_ms = t0.elapsed().as_secs_f64() * 1000.0;
        calibration_ms = estimate_ms;
        last_output = Some(out);
    }

    let raw_iters = (req.min_sample_ms / estimate_ms.max(0.001)).ceil() as usize;
    let iterations = raw_iters.max(1).min(req.max_batch_iterations);

    let mut samples = Vec::with_capacity(req.samples);
    for _ in 0..req.samples {
        let t0 = Instant::now();
        for _ in 0..iterations {
            let out = std::hint::black_box(f()?);
            last_output = Some(out);
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        samples.push(BenchmarkSample {
            total_ms,
            iterations,
            ms_per_iteration: total_ms / (iterations as f64),
        });
    }
    let summary = summarize_benchmark(&samples);
    Ok(MeasuredResult {
        warmup_ms,
        calibration_ms,
        samples,
        summary,
        last_output: last_output.ok_or("No output produced")?,
    })
}
