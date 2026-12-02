// Adapted from Lightkurve gap-aware flattening (MIT); SciPy interpolation (BSD-3-Clause).
// https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py
// https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/interpolate/_interpolate.py
// Upstream license texts: ../../licenses/flatten.
use crate::ops::OpOutput;
use crate::protocol::{BenchmarkDataset, FloatArray};
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::cmp::Ordering;

#[cfg(feature = "native-accelerate")]
use astro_numerics::native_savgol::SavgolFilter;

/// Precomputed Savitzky-Golay filter data for a given `(window, order)`.
#[cfg(not(feature = "native-accelerate"))]
struct SavgolFilter {
    window: usize,
    half: usize,
    order: usize,
    /// Orthonormal polynomial basis Q of shape `(order + 1) x window` (row-major).
    /// Used for exact O(order * window) left and right edge polynomial fits.
    q_basis: Vec<f64>,
    /// Centered symmetric convolution kernel of length `half + 1` (only built for `order >= 4`):
    /// `center_kernel[u]` is the weight for offsets `±u` (`u = 0..=half`).
    center_kernel: Vec<f64>,
    /// Analytical quadratic interior weights `c(u) = alpha + beta * u^2` for `order in 2..=3`.
    alpha: f64,
    beta: f64,
}

#[cfg(not(feature = "native-accelerate"))]
impl SavgolFilter {
    fn new(window: usize, order: usize) -> Result<Self, String> {
        let half = (window - 1) / 2;
        let deg = order.min(window - 1);
        let cols = deg + 1;
        let center = half as f64;
        let scale = center.max(1.0);
        let inv_scale = scale.recip();

        // Build Vandermonde basis and orthonormalize via two-pass Modified Gram-Schmidt
        // so Q^T Q = I to full f64 precision (condition number 1.0 for projection Q Q^T).
        let mut q_basis = vec![0.0f64; cols * window];
        for k in 0..cols {
            let row = &mut q_basis[k * window..(k + 1) * window];
            match k {
                0 => row.fill(1.0),
                1 => {
                    for m in 0..window {
                        row[m] = (m as f64 - center) * inv_scale;
                    }
                }
                _ => {
                    for m in 0..window {
                        let x = (m as f64 - center) * inv_scale;
                        row[m] = x.powi(k as i32);
                    }
                }
            }
            // Two-pass MGS for machine-precision orthogonality
            for _ in 0..2 {
                for prev in 0..k {
                    let (left, right) = q_basis.split_at_mut(k * window);
                    let prev_row = &left[prev * window..(prev + 1) * window];
                    let cur_row = &mut right[0..window];
                    let mut dot = 0.0f64;
                    for m in 0..window {
                        dot = prev_row[m].mul_add(cur_row[m], dot);
                    }
                    for m in 0..window {
                        cur_row[m] = (-dot).mul_add(prev_row[m], cur_row[m]);
                    }
                }
            }
            let cur_row = &mut q_basis[k * window..(k + 1) * window];
            let mut norm_sq = 0.0f64;
            for &v in cur_row.iter() {
                norm_sq = v.mul_add(v, norm_sq);
            }
            if !(norm_sq > 0.0) || !norm_sq.is_finite() {
                return Err("Could not fit the flattening polynomial.".to_string());
            }
            let inv_norm = norm_sq.sqrt().recip();
            for v in cur_row.iter_mut() {
                *v *= inv_norm;
            }
        }

        // Only needed for direct symmetric convolution when order >= 4.
        let mut center_kernel = Vec::new();
        if deg >= 4 {
            center_kernel.resize(half + 1, 0.0);
            for k in 0..cols {
                let q_center = q_basis[k * window + half];
                if q_center.abs() < 1e-18 {
                    continue;
                }
                let row = &q_basis[k * window..(k + 1) * window];
                for u in 0..=half {
                    center_kernel[u] = q_center.mul_add(row[half + u], center_kernel[u]);
                }
            }
        }

        // Exact analytical quadratic interior coefficients c(u) = alpha + beta * u^2
        // for polyorder 2 or 3 (odd terms vanish at window center).
        let h = half as f64;
        let denom = (2.0 * h - 1.0) * (2.0 * h + 1.0) * (2.0 * h + 3.0);
        let alpha = 3.0 * (3.0 * h * h + 3.0 * h - 1.0) / denom;
        let beta = -15.0 / denom;

        Ok(Self {
            window,
            half,
            order: deg,
            q_basis,
            center_kernel,
            alpha,
            beta,
        })
    }

    /// Apply Savitzky-Golay filter to a contiguous segment `y` of length `>= self.window`.
    fn apply_segment(
        &self,
        y: &[f64],
        out: &mut [f64],
        scratch: &mut Vec<f64>,
    ) -> Result<(), String> {
        let size = y.len();
        let w = self.window;
        let half = self.half;
        let cols = self.order + 1;

        debug_assert!(size >= w);
        debug_assert_eq!(out.len(), size);

        // 1. Left edge: fit polynomial once on y[0..w], evaluate at 0..half.
        //    Projection is y_hat = Q (Q^T y_left).
        let mut coeffs = [0.0f64; 6];
        for k in 0..cols {
            let q_row = &self.q_basis[k * w..(k + 1) * w];
            let mut dot = 0.0f64;
            for m in 0..w {
                dot = q_row[m].mul_add(y[m], dot);
            }
            coeffs[k] = dot;
        }
        for j in 0..half {
            let mut val = 0.0f64;
            for k in 0..cols {
                val = coeffs[k].mul_add(self.q_basis[k * w + j], val);
            }
            out[j] = val;
        }

        // 2. Right edge: fit polynomial once on y[size - w .. size], evaluate at half+1..w.
        let right_base = size - w;
        let y_right = &y[right_base..size];
        for k in 0..cols {
            let q_row = &self.q_basis[k * w..(k + 1) * w];
            let mut dot = 0.0f64;
            for m in 0..w {
                dot = q_row[m].mul_add(y_right[m], dot);
            }
            coeffs[k] = dot;
        }
        for offset in (half + 1)..w {
            let mut val = 0.0f64;
            for k in 0..cols {
                val = coeffs[k].mul_add(self.q_basis[k * w + offset], val);
            }
            out[right_base + offset] = val;
        }

        // 3. Interior points: j in half .. (size - half).
        let interior_end = size - half;
        if self.order <= 1 {
            // Moving average: O(N) sliding sum with periodic re-anchoring on mean-centered data.
            let seg_mean = y.iter().sum::<f64>() / (size as f64);
            let inv_w = 1.0 / (w as f64);
            scratch.clear();
            scratch.extend(y.iter().map(|&v| v - seg_mean));
            let z = scratch.as_slice();

            const REANCHOR: usize = 128;
            let mut block_start = half;
            while block_start < interior_end {
                let block_end = (block_start + REANCHOR).min(interior_end);
                let mut s0 = z[block_start];
                for u in 1..=half {
                    s0 += z[block_start - u] + z[block_start + u];
                }
                out[block_start] = seg_mean + s0 * inv_w;
                for j in (block_start + 1)..block_end {
                    s0 = s0 - z[j - 1 - half] + z[j + half];
                    out[j] = seg_mean + s0 * inv_w;
                }
                block_start = block_end;
            }
        } else if self.order <= 3 {
            // Quadratic / cubic centered Savitzky-Golay: kernel c(u) = alpha + beta * u^2.
            // O(N) sliding moments (S0, S1, S2) on mean-centered data with block re-anchoring
            // to eliminate floating-point drift while keeping a tight branchless inner loop.
            let seg_mean = y.iter().sum::<f64>() / (size as f64);
            scratch.clear();
            scratch.extend(y.iter().map(|&v| v - seg_mean));
            let z = scratch.as_slice();

            let h = half as f64;
            let hp1 = (half + 1) as f64;
            let h_sq = h * h;
            let hp1_sq = hp1 * hp1;
            let alpha = self.alpha;
            let beta = self.beta;

            const REANCHOR: usize = 128;
            let mut block_start = half;
            while block_start < interior_end {
                let block_end = (block_start + REANCHOR).min(interior_end);

                // Anchor moments directly at block_start using symmetric pairs.
                let mut s0 = z[block_start];
                let mut s1 = 0.0f64;
                let mut s2 = 0.0f64;
                for u in 1..=half {
                    let uf = u as f64;
                    let zp = z[block_start + u];
                    let zm = z[block_start - u];
                    let sum_pair = zp + zm;
                    let diff_pair = zp - zm;
                    s0 += sum_pair;
                    s1 = uf.mul_add(diff_pair, s1);
                    s2 = (uf * uf).mul_add(sum_pair, s2);
                }
                out[block_start] = seg_mean + alpha.mul_add(s0, beta * s2);

                // Tight branchless sliding recurrence for block_start + 1 .. block_end.
                for j in (block_start + 1)..block_end {
                    let z_out = z[j - 1 - half];
                    let z_in = z[j + half];
                    let next_s0 = s0 - z_out + z_in;
                    let next_s1 = (s1 - s0) + hp1.mul_add(z_out, h * z_in);
                    let next_s2 =
                        (-2.0f64).mul_add(s1, s2 + s0) + (-hp1_sq).mul_add(z_out, h_sq * z_in);
                    s0 = next_s0;
                    s1 = next_s1;
                    s2 = next_s2;
                    out[j] = seg_mean + alpha.mul_add(s0, beta * s2);
                }

                block_start = block_end;
            }
        } else {
            // Higher order (4 or 5): direct symmetric convolution using center_kernel.
            let ck = &self.center_kernel;
            let c0 = ck[0];
            for j in half..interior_end {
                let mut acc = c0 * y[j];
                for u in 1..=half {
                    acc = ck[u].mul_add(y[j - u] + y[j + u], acc);
                }
                out[j] = acc;
            }
        }
        Ok(())
    }
}

/// Fast comparator for strictly finite `f64` slices (avoids bit-cast overhead of `total_cmp`).
#[inline(always)]
fn cmp_finite(a: &f64, b: &f64) -> Ordering {
    if a < b {
        Ordering::Less
    } else if a > b {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Linear-time exact median via `select_nth_unstable_by` (requires all values finite).
#[inline]
fn median_in_place(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    if n % 2 == 1 {
        let (_, &mut val, _) = buf.select_nth_unstable_by(mid, cmp_finite);
        val
    } else {
        let (left, &mut hi, _) = buf.select_nth_unstable_by(mid, cmp_finite);
        let mut lo = f64::NEG_INFINITY;
        for &v in left.iter() {
            if v > lo {
                lo = v;
            }
        }
        0.5 * (lo + hi)
    }
}

fn parse_int_option(
    options: &Map<String, Value>,
    key: &str,
    alt_key: Option<&str>,
    default: i64,
    err_msg: &str,
) -> Result<i64, String> {
    let raw = options
        .get(key)
        .or_else(|| alt_key.and_then(|k| options.get(k)));
    let Some(val) = raw else {
        return Ok(default);
    };
    if let Some(i) = val.as_i64() {
        return Ok(i);
    }
    if let Some(f) = val.as_f64() {
        if f.is_finite() && f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
            return Ok(f as i64);
        }
    }
    Err(err_msg.to_string())
}

#[derive(Default, serde::Serialize)]
pub struct FlattenTrace {
    pub iterations: Vec<FlattenIterationTrace>,
}

#[derive(serde::Serialize)]
pub struct FlattenIterationTrace {
    pub rows: Vec<usize>,
    pub segments: Vec<[usize; 2]>,
    pub anchors: Vec<usize>,
}

pub fn run(dataset: &BenchmarkDataset, options: &Map<String, Value>) -> Result<OpOutput, String> {
    run_with_trace(dataset, options, None)
}

/// Optional observation of fit membership for independent differential tests.
/// The normal production/benchmark path neither allocates nor returns a trace.
pub fn run_with_trace(
    dataset: &BenchmarkDataset,
    options: &Map<String, Value>,
    mut trace: Option<&mut FlattenTrace>,
) -> Result<OpOutput, String> {
    for key in options.keys() {
        if !matches!(
            key.as_str(),
            "windowLength"
                | "window_length"
                | "polyorder"
                | "iterations"
                | "sigma"
                | "breakTolerance"
                | "break_tolerance"
                | "random_seed"
        ) {
            return Err(format!("Unsupported flatten option: {key}."));
        }
    }
    let window_i64 = parse_int_option(
        options,
        "windowLength",
        Some("window_length"),
        101,
        "Flatten window must be an odd integer between 3 and 1001 cadences.",
    )?;
    if window_i64 < 3 || window_i64 % 2 != 1 || window_i64 > 1001 {
        return Err(
            "Flatten window must be an odd integer between 3 and 1001 cadences.".to_string(),
        );
    }
    let window = window_i64 as usize;

    let order_i64 = parse_int_option(
        options,
        "polyorder",
        None,
        2,
        "Flatten polynomial order must be between 0 and 5 and below the window length.",
    )?;
    if order_i64 < 0 || order_i64 >= window_i64 || order_i64 > 5 {
        return Err(
            "Flatten polynomial order must be between 0 and 5 and below the window length."
                .to_string(),
        );
    }
    let order = order_i64 as usize;

    let iterations_i64 = parse_int_option(
        options,
        "iterations",
        None,
        3,
        "Flatten iterations must be an integer between 1 and 20.",
    )?;
    if iterations_i64 < 1 || iterations_i64 > 20 {
        return Err("Flatten iterations must be an integer between 1 and 20.".to_string());
    }
    let iterations = iterations_i64 as usize;

    let sigma = match options.get("sigma") {
        None => 3.0f64,
        Some(v) => v
            .as_f64()
            .ok_or_else(|| "Flatten sigma must be finite and positive.".to_string())?,
    };
    if !(sigma > 0.0) || !sigma.is_finite() {
        return Err("Flatten sigma must be finite and positive.".to_string());
    }

    let break_tol_raw = options
        .get("breakTolerance")
        .or_else(|| options.get("break_tolerance"));
    let break_tolerance = match break_tol_raw {
        None => 5.0f64,
        Some(Value::Null) => f64::NAN,
        Some(v) => {
            let bt = v.as_f64().ok_or_else(|| {
                "Flatten gap tolerance must be finite and positive, or null.".to_string()
            })?;
            if !(bt > 0.0) || !bt.is_finite() {
                return Err(
                    "Flatten gap tolerance must be finite and positive, or null.".to_string(),
                );
            }
            bt
        }
    };

    let time = &dataset.time;
    let n = time.len();
    let flux_arr = dataset
        .flux
        .as_ref()
        .ok_or_else(|| "This operation requires dataset.flux.".to_string())?;
    if flux_arr.len() != n
        || dataset.source_indices.len() != n
        || dataset.flux_error.as_ref().is_some_and(|fe| fe.len() != n)
    {
        return Err("Flux columns must have matching lengths.".to_string());
    }

    for i in 0..n {
        let t = time[i];
        if !t.is_finite() || (i > 0 && t < time[i - 1]) {
            return Err(
                "Flattening requires finite timestamps sorted in ascending order.".to_string(),
            );
        }
    }

    if n == 0 {
        return Ok(OpOutput::LightCurve {
            flux: Vec::new(),
            flux_error: Vec::new(),
            trend: Some(Vec::new()),
        });
    }

    // Borrow f64 directly or promote f32 -> f64 (matching curveInput() in typescript-provider.ts).
    let flux: Cow<'_, [f64]> = match flux_arr {
        FloatArray::F64(v) => Cow::Borrowed(v.as_slice()),
        FloatArray::F32(v) => Cow::Owned(v.iter().map(|&x| x as f64).collect()),
    };

    // Global initial outlier clip
    let mut scratch = Vec::with_capacity(n);
    #[cfg(not(feature = "native-accelerate"))]
    let mut global_sum = 0.0f64;
    for &v in flux.iter() {
        if v.is_finite() {
            scratch.push(v);
            #[cfg(not(feature = "native-accelerate"))]
            {
                global_sum += v;
            }
        }
    }
    if scratch.is_empty() {
        return Err("No finite samples remain for flattening.".to_string());
    }
    let finite_len = scratch.len() as f64;
    #[cfg(feature = "native-accelerate")]
    let global_mean = {
        // np.nanstd replaces NaNs with zero before its contiguous reduction;
        // retain their positions in the pairwise tree rather than compacting.
        let values: Vec<f64> = flux
            .iter()
            .map(|&v| if v.is_nan() { 0.0 } else { v })
            .collect();
        astro_numerics::pairwise_sum(&values) / finite_len
    };
    #[cfg(not(feature = "native-accelerate"))]
    let global_mean = global_sum / finite_len;
    #[cfg(feature = "native-accelerate")]
    let global_std = {
        let squared: Vec<f64> = flux
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    0.0
                } else {
                    let d = v - global_mean;
                    d * d
                }
            })
            .collect();
        (astro_numerics::pairwise_sum(&squared) / finite_len).sqrt()
    };
    #[cfg(not(feature = "native-accelerate"))]
    let global_std = {
        let mut global_var = 0.0f64;
        for &v in &scratch {
            let d = v - global_mean;
            global_var = d.mul_add(d, global_var);
        }
        (global_var / finite_len).sqrt()
    };
    let global_center = median_in_place(&mut scratch);
    let global_thresh = sigma * global_std;

    let mut kept = vec![0u8; n];
    for i in 0..n {
        let v = flux[i];
        if v.is_finite() && (v - global_center).abs() <= global_thresh {
            kept[i] = 1;
        }
    }

    let filter = SavgolFilter::new(window, order)?;

    let mut rows: Vec<usize> = Vec::with_capacity(n);
    let mut rows_flux: Vec<f64> = Vec::with_capacity(n);
    let mut fitted: Vec<f64> = Vec::with_capacity(n);
    let mut anchors: Vec<usize> = Vec::with_capacity(n);

    for iteration in 0..iterations {
        rows.clear();
        rows_flux.clear();
        for i in 0..n {
            if kept[i] != 0 {
                rows.push(i);
                rows_flux.push(flux[i]);
            }
        }
        let m = rows.len();
        if m == 0 {
            return Err("No finite samples remain for flattening.".to_string());
        }

        let gap_limit = if break_tolerance.is_nan() || m <= 1 {
            f64::NAN
        } else {
            scratch.clear();
            for i in 0..(m - 1) {
                scratch.push(time[rows[i + 1]] - time[rows[i]]);
            }
            break_tolerance * median_in_place(&mut scratch)
        };

        fitted.resize(m, 0.0);
        let mut segment_start = 0usize;
        let mut trace_segments = trace.as_ref().map(|_| Vec::new());
        for end in 1..=m {
            if end < m && !(time[rows[end]] - time[rows[end - 1]] > gap_limit) {
                continue;
            }
            if let Some(segments) = trace_segments.as_mut() {
                segments.push([segment_start, end]);
            }
            let size = end - segment_start;
            if size < window || (size as f64) < break_tolerance {
                scratch.clear();
                scratch.extend_from_slice(&rows_flux[segment_start..end]);
                let baseline = median_in_place(&mut scratch);
                fitted[segment_start..end].fill(baseline);
            } else {
                filter.apply_segment(
                    &rows_flux[segment_start..end],
                    &mut fitted[segment_start..end],
                    &mut scratch,
                )?;
            }
            segment_start = end;
        }

        // Reuse `scratch` for residuals.
        scratch.clear();
        #[cfg(not(feature = "native-accelerate"))]
        let mut res_sum = 0.0f64;
        for j in 0..m {
            let r = rows_flux[j] - fitted[j];
            scratch.push(r);
            #[cfg(not(feature = "native-accelerate"))]
            {
                res_sum += r;
            }
        }
        #[cfg(not(feature = "native-accelerate"))]
        let inv_m = 1.0 / (m as f64);
        #[cfg(feature = "native-accelerate")]
        let res_mean = astro_numerics::pairwise_sum(&scratch) / m as f64;
        #[cfg(not(feature = "native-accelerate"))]
        let res_mean = res_sum * inv_m;
        #[cfg(feature = "native-accelerate")]
        let res_std = {
            let squared: Vec<f64> = scratch
                .iter()
                .map(|&r| {
                    let d = r - res_mean;
                    d * d
                })
                .collect();
            (astro_numerics::pairwise_sum(&squared) / m as f64).sqrt()
        };
        #[cfg(not(feature = "native-accelerate"))]
        let res_std = {
            let mut res_var = 0.0f64;
            for &r in &scratch {
                let d = r - res_mean;
                res_var = d.mul_add(d, res_var);
            }
            (res_var * inv_m).sqrt()
        };
        let clip_thresh = sigma * res_std + 1e-14;

        anchors.clear();
        let mut changed = false;
        for j in 0..m {
            if scratch[j].abs() < clip_thresh {
                anchors.push(j);
            } else {
                kept[rows[j]] = 0;
                changed = true;
            }
        }
        if anchors.is_empty() {
            return Err(
                "No usable trend samples remain after flattening sigma clipping.".to_string(),
            );
        }

        if let Some(observation) = trace.as_mut() {
            observation.iterations.push(FlattenIterationTrace {
                rows: rows.clone(),
                segments: trace_segments.take().unwrap_or_default(),
                anchors: anchors.iter().map(|&j| rows[j]).collect(),
            });
        }
        if !changed || iteration + 1 == iterations {
            break;
        }
    }

    // Interpolate trend once from the final iteration's retained fit anchors,
    // using SciPy's two-weight de Boor linear interpolation / extrapolation formula.
    let mut trend = vec![0.0f64; n];
    if anchors.len() == 1 {
        trend.fill(fitted[anchors[0]]);
    } else {
        let mut right = 1usize;
        let last_anchor = anchors.len() - 1;
        for i in 0..n {
            let t = time[i];
            while right < last_anchor && time[rows[anchors[right]]] < t {
                right += 1;
            }
            let left_anchor = anchors[right - 1];
            let right_anchor = anchors[right];
            let left_time = time[rows[left_anchor]];
            let right_time = time[rows[right_anchor]];
            let delta = right_time - left_time;
            trend[i] = if delta > 0.0 {
                ((t - left_time) / delta) * fitted[right_anchor]
                    + ((right_time - t) / delta) * fitted[left_anchor]
            } else {
                fitted[left_anchor]
            };
        }
    }

    for &value in &trend {
        if !value.is_finite() || value == 0.0 {
            return Err(
                "Flattening produced a zero or non-finite trend. Disable Flatten or choose a different window."
                    .to_string(),
            );
        }
    }

    let out_flux: Vec<f64> = flux
        .iter()
        .zip(trend.iter())
        .map(|(&f, &t)| f / t)
        .collect();
    let out_flux_error = match &dataset.flux_error {
        Some(FloatArray::F32(fe)) => fe
            .iter()
            .zip(trend.iter())
            .map(|(&e, &t)| (e as f64) / t)
            .collect(),
        Some(FloatArray::F64(fe)) => fe.iter().zip(trend.iter()).map(|(&e, &t)| e / t).collect(),
        None => vec![f64::NAN; n],
    };

    Ok(OpOutput::LightCurve {
        flux: out_flux,
        flux_error: out_flux_error,
        trend: Some(trend),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::decode_dataset;
    use std::fs;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn decode_validation_field(val: &Value) -> Vec<f64> {
        val.as_array()
            .expect("validation field must be an array")
            .iter()
            .map(|item| {
                if let Some(s) = item.as_str() {
                    match s {
                        "NaN" => f64::NAN,
                        "+Infinity" => f64::INFINITY,
                        "-Infinity" => f64::NEG_INFINITY,
                        "-0" => -0.0,
                        other => panic!("unexpected validation string: {other}"),
                    }
                } else {
                    item.as_f64().expect("validation value must be number")
                }
            })
            .collect()
    }

    fn compare_field(
        name: &str,
        actual: &[f64],
        expected: &[f64],
        rtol: f64,
        atol: f64,
    ) -> (f64, f64) {
        assert_eq!(actual.len(), expected.len(), "{name}: length mismatch");
        let mut max_abs = 0.0f64;
        let mut max_rel = 0.0f64;
        for i in 0..actual.len() {
            let a = actual[i];
            let e = expected[i];
            if !a.is_finite() || !e.is_finite() {
                assert!(
                    (a.is_nan() && e.is_nan())
                        || (a.is_infinite()
                            && e.is_infinite()
                            && a.is_sign_positive() == e.is_sign_positive()),
                    "{name}[{i}]: nonfinite mismatch: actual={a}, expected={e}"
                );
                continue;
            }
            if a == 0.0 && e == 0.0 {
                assert_eq!(
                    a.to_bits(),
                    e.to_bits(),
                    "{name}[{i}]: signed zero mismatch"
                );
            }
            let abs_diff = (a - e).abs();
            let rel_diff = if e != 0.0 {
                abs_diff / e.abs()
            } else {
                abs_diff
            };
            if abs_diff > max_abs {
                max_abs = abs_diff;
            }
            if rel_diff > max_rel {
                max_rel = rel_diff;
            }
            let limit = atol + rtol * e.abs();
            assert!(
                abs_diff <= limit,
                "{name}[{i}]: abs_diff={abs_diff:e} exceeds limit={limit:e} (actual={a}, expected={e}, rel={rel_diff:e})"
            );
        }
        (max_abs, max_rel)
    }

    fn normalize_int_array(val: &mut Value) {
        if let Some(arr) = val.get_mut("values").and_then(|v| v.as_array_mut()) {
            for item in arr.iter_mut() {
                if item.as_i64().is_none() && item.as_u64().is_none() {
                    if let Some(f) = item.as_f64() {
                        if f.fract() == 0.0 {
                            *item = Value::from(f as i64);
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires prepared .cache datasets and policy-verified.json; use benchmark.py for fresh parity"]
    fn flatten_matches_lightkurve() {
        let root = repo_root();
        let ds_path = root.join(".cache/astro-benchmark/datasets/tess-curve-4096.json");
        let run_path = root.join(".cache/astro-benchmark/runs/policy-verified.json");

        let mut ds_json: Value =
            serde_json::from_str(&fs::read_to_string(&ds_path).unwrap()).unwrap();
        if let Some(obj) = ds_json.as_object_mut() {
            if let Some(si) = obj.get_mut("sourceIndices") {
                normalize_int_array(si);
            }
            if let Some(cad) = obj.get_mut("cadenceno") {
                normalize_int_array(cad);
            }
        }
        let dataset = decode_dataset(&ds_json).unwrap();
        let run_json: Value =
            serde_json::from_str(&fs::read_to_string(&run_path).unwrap()).unwrap();
        let results = run_json["results"].as_array().unwrap();

        let cases = [
            ("flatten-tess-window101", 101i64, 1e-11f64, 1e-12f64),
            ("flatten-tess-window301", 301i64, 1e-10f64, 1e-12f64),
        ];

        for (case_id, window_length, rtol, atol) in cases {
            let lk_entry = results
                .iter()
                .find(|r| r["caseId"] == case_id && r["provider"]["id"] == "lightkurve")
                .unwrap_or_else(|| panic!("missing lightkurve reference for {case_id}"));
            let fields = &lk_entry["validationOutput"]["fields"];
            let ref_flux = decode_validation_field(&fields["flux"]);
            let ref_err = decode_validation_field(&fields["fluxError"]);
            let ref_trend = decode_validation_field(&fields["trend"]);

            let mut opts = Map::new();
            opts.insert("windowLength".to_string(), Value::from(window_length));
            opts.insert("polyorder".to_string(), Value::from(2));
            opts.insert("breakTolerance".to_string(), Value::from(5));
            opts.insert("iterations".to_string(), Value::from(3));
            opts.insert("sigma".to_string(), Value::from(3));

            let out = run(&dataset, &opts).expect("flatten failed");
            let OpOutput::LightCurve {
                flux,
                flux_error,
                trend,
            } = out
            else {
                panic!("expected LightCurve output");
            };
            let trend = trend.expect("trend must be Some");

            let (flux_abs, flux_rel) = compare_field("flux", &flux, &ref_flux, rtol, atol);
            let (err_abs, err_rel) = compare_field("fluxError", &flux_error, &ref_err, rtol, atol);
            let (trend_abs, trend_rel) = compare_field("trend", &trend, &ref_trend, rtol, atol);

            println!(
                "[{case_id}] flux(abs={flux_abs:.3e}, rel={flux_rel:.3e}) | fluxError(abs={err_abs:.3e}, rel={err_rel:.3e}) | trend(abs={trend_abs:.3e}, rel={trend_rel:.3e})"
            );
        }
    }

    #[cfg(not(feature = "native-accelerate"))]
    #[test]
    fn flatten_savgol_sliding_matches_direct_convolution_across_orders() {
        let n = 1024usize;
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let x = i as f64;
                23000.0 + 150.0 * (x * 0.017).sin() + 0.08 * x - 1e-4 * x * x
            })
            .collect();
        for &window in &[11usize, 51, 101, 301] {
            for order in 0..=5 {
                let filter = SavgolFilter::new(window, order).unwrap();
                let mut fast_out = vec![0.0; n];
                let mut scratch = Vec::new();
                filter
                    .apply_segment(&y, &mut fast_out, &mut scratch)
                    .unwrap();

                // Compute reference center kernel directly from q_basis
                let half = (window - 1) / 2;
                let cols = order + 1;
                let mut ck = vec![0.0f64; half + 1];
                for k in 0..cols {
                    let qc = filter.q_basis[k * window + half];
                    let row = &filter.q_basis[k * window..(k + 1) * window];
                    for u in 0..=half {
                        ck[u] = qc.mul_add(row[half + u], ck[u]);
                    }
                }

                let mut max_rel = 0.0f64;
                for j in half..(n - half) {
                    let mut direct = ck[0] * y[j];
                    for u in 1..=half {
                        direct = ck[u].mul_add(y[j - u] + y[j + u], direct);
                    }
                    let rel = (fast_out[j] - direct).abs() / direct.abs().max(1.0);
                    if rel > max_rel {
                        max_rel = rel;
                    }
                }
                assert!(
                    max_rel < 1e-13,
                    "window={window}, order={order}: max_rel={max_rel:e}"
                );
            }
        }
    }
}
