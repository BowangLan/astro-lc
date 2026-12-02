// Adapted from Astropy fast BLS (BSD-3-Clause).
// https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/bls/bls.c
// https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/bls/core.py
// Upstream license texts: ../../licenses/bls.
use crate::ops::OpOutput;
use crate::protocol::{BenchmarkDataset, FloatArray};
use serde_json::{Map, Value};

const MAXIMUM_TRIAL_COUNT: usize = 75_000;
const MAXIMUM_SAMPLE_TRIALS: usize = 250_000_000;
const OVERSAMPLE: usize = 10;

#[inline]
fn median_in_place(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    let mid = n / 2;
    let (_, mid_val, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
    let upper = *mid_val;
    if n % 2 == 1 {
        upper
    } else {
        let mut lower = f64::NEG_INFINITY;
        for &v in &buf[..mid] {
            if v > lower {
                lower = v;
            }
        }
        (lower + upper) * 0.5
    }
}

fn validate_period_search_input(
    time: &[f64],
    flux: &[f64],
    flux_error: Option<&[f64]>,
    source_indices_len: usize,
) -> Result<(), String> {
    if time.len() < 5 {
        return Err("Period search needs at least five usable observations.".to_string());
    }
    if flux.len() != time.len()
        || source_indices_len != time.len()
        || flux_error.map_or(false, |fe| fe.len() != time.len())
    {
        return Err("Flux input columns must have matching lengths.".to_string());
    }
    for i in 0..time.len() {
        if !time[i].is_finite() || !flux[i].is_finite() {
            return Err("Period search requires finite time and flux values.".to_string());
        }
        if i > 0 && time[i] < time[i - 1] {
            return Err("Period search requires timestamps sorted in ascending order.".to_string());
        }
    }
    let first = flux[0];
    if flux.iter().all(|&v| v == first) {
        return Err(
            "This flux layer is constant; there is no periodic signal to search.".to_string(),
        );
    }
    Ok(())
}

fn float_array_to_f64(arr: &FloatArray) -> Vec<f64> {
    arr.to_f64_vec()
}

fn parse_durations(options: &Map<String, Value>) -> Result<Vec<f64>, String> {
    let arr = options
        .get("durations")
        .and_then(|v| v.as_array())
        .ok_or("Transit durations must be an array of finite positive values in days.")?;
    let mut durations = Vec::with_capacity(arr.len());
    for item in arr {
        let v = item
            .as_f64()
            .ok_or("Transit durations must be finite positive values in days.")?;
        if !(v > 0.0) || !v.is_finite() {
            return Err("Transit durations must be finite positive values in days.".to_string());
        }
        durations.push(v);
    }
    if durations.is_empty() {
        return Err("Transit durations must be finite positive values in days.".to_string());
    }
    Ok(durations)
}

fn build_period_grid(
    time: &[f64],
    durations: &[f64],
    minimum_period: Option<f64>,
    maximum_period: Option<f64>,
    frequency_factor: f64,
) -> Result<Vec<f64>, String> {
    let n = time.len();
    let span = time[n - 1] - time[0];
    if !(span > 0.0) {
        return Err("Period search needs observations at different times.".to_string());
    }
    let mut shortest = f64::INFINITY;
    let mut longest = f64::NEG_INFINITY;
    for &d in durations {
        if d < shortest {
            shortest = d;
        }
        if d > longest {
            longest = d;
        }
    }
    let minimum = match minimum_period {
        Some(m) => m,
        None => {
            let mut gaps = Vec::with_capacity(n - 1);
            for i in 1..n {
                let dt = time[i] - time[i - 1];
                if dt > 0.0 {
                    gaps.push(dt);
                }
            }
            let cadence = median_in_place(&mut gaps);
            (4.0 * cadence).max(longest + cadence)
        }
    };
    let maximum = maximum_period.unwrap_or(span / 3.0);
    if !(minimum > 0.0) || !(maximum > minimum) || !(minimum + maximum).is_finite() {
        return Err(
            "Maximum period must exceed the positive minimum period. Set a wider range or load a longer observation."
                .to_string(),
        );
    }
    if !(frequency_factor > 0.0) || !frequency_factor.is_finite() {
        return Err("Frequency factor must be finite and positive.".to_string());
    }
    if shortest >= minimum {
        return Err("The shortest transit duration must be below the minimum period.".to_string());
    }
    let step = (frequency_factor * shortest) / (span * span);
    let inv_min = 1.0 / minimum;
    let inv_max = 1.0 / maximum;
    let raw_count = ((inv_min - inv_max) / step).floor();
    if !raw_count.is_finite() || raw_count < 1.0 {
        return Err(
            "This grid has fewer than two trial periods. Reduce the frequency factor or widen the period range."
                .to_string(),
        );
    }
    // Check in floating point before converting; f64-to-usize saturates and
    // adding one could overflow for extremely small positive frequency factors.
    if raw_count >= MAXIMUM_TRIAL_COUNT as f64 {
        return Err("Search is too large; increase the frequency factor or narrow the period range; no trials have been silently removed.".to_string());
    }
    let count = 1usize + (raw_count as usize);
    if count < 2 {
        return Err(
            "This grid has fewer than two trial periods. Reduce the frequency factor or widen the period range."
                .to_string(),
        );
    }
    if count > MAXIMUM_TRIAL_COUNT || count.saturating_mul(n) > MAXIMUM_SAMPLE_TRIALS {
        return Err(format!(
            "Search is too large ({count} trials x {n} samples). Increase the frequency factor or narrow the period range; no trials have been silently removed."
        ));
    }
    let mut periods = Vec::with_capacity(count);
    for i in 0..count {
        periods.push(1.0 / (inv_min - step * (i as f64)));
    }
    Ok(periods)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn finish_trial(
    acc_slice: &mut [[f64; 2]],
    bins: usize,
    total: f64,
    weight_sum: f64,
    bin_duration: f64,
    period: f64,
    t0: f64,
    dur_specs: &[(usize, f64, f64)],
) -> (f64, f64, f64) {
    use std::arch::aarch64::*;

    unsafe {
        let base = acc_slice.as_mut_ptr() as *mut f64;
        // Reproduce Astropy run_bls boundary wrap convention (including partial last bin).
        let wrap_base = bins - OVERSAMPLE;
        for k in 0..OVERSAMPLE {
            let v = vld1q_f64(base.add((k + 1) * 2));
            vst1q_f64(base.add((wrap_base + k) * 2), v);
        }

        // Prefix sums using 128-bit NEON addition.
        let mut prev = vld1q_f64(base);
        for n in 1..=bins {
            let p = base.add(n * 2);
            prev = vaddq_f64(prev, vld1q_f64(p));
            vst1q_f64(p, prev);
        }

        // Box scan across candidate durations.
        let tot_vec = vld1q_f64([total, weight_sum].as_ptr());
        let mut best = f64::NEG_INFINITY;
        let mut best_dur = 0.0f64;
        let mut best_half_dur = 0.0f64;
        let mut best_start = usize::MAX;

        for &(width, dur, half_dur) in dur_specs {
            if width > bins {
                continue;
            }
            let limit = bins - width;
            let w_off = width * 2;
            for start in 0..=limit {
                let lo_ptr = base.add(start * 2);
                let hi = vld1q_f64(lo_ptr.add(w_off));
                let lo = vld1q_f64(lo_ptr);
                let inside = vsubq_f64(hi, lo);
                let outside = vsubq_f64(tot_vec, inside);
                let weights = vtrn2q_f64(inside, outside);
                if vminvq_f64(weights) < f64::EPSILON {
                    continue;
                }
                // Compute both inside_mean and outside_mean in a single NEON fdiv.2d.
                let sums = vtrn1q_f64(inside, outside);
                let means = vdivq_f64(sums, weights);
                let inside_mean = vgetq_lane_f64::<0>(means);
                let outside_mean = vgetq_lane_f64::<1>(means);
                let inside_weight = vgetq_lane_f64::<0>(weights);
                let depth = outside_mean - inside_mean;
                let score = 0.5 * inside_weight * depth * depth;
                if score > best && outside_mean >= inside_mean {
                    best = score;
                    best_dur = dur;
                    best_half_dur = half_dur;
                    best_start = start;
                }
            }
        }

        if best_start != usize::MAX {
            let tt = ((best_start as f64).mul_add(bin_duration, best_half_dur) % period) + t0;
            (best, best_dur, tt)
        } else {
            (best, 0.0, t0)
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn finish_trial(
    acc_slice: &mut [[f64; 2]],
    bins: usize,
    total: f64,
    weight_sum: f64,
    bin_duration: f64,
    period: f64,
    t0: f64,
    dur_specs: &[(usize, f64, f64)],
) -> (f64, f64, f64) {
    // Reproduce Astropy run_bls boundary wrap convention (including partial last bin).
    let wrap_base = bins - OVERSAMPLE;
    for k in 0..OVERSAMPLE {
        unsafe {
            *acc_slice.get_unchecked_mut(wrap_base + k) = *acc_slice.get_unchecked(k + 1);
        }
    }

    // Prefix sums.
    let mut prev_s = unsafe { acc_slice.get_unchecked(0)[0] };
    let mut prev_w = unsafe { acc_slice.get_unchecked(0)[1] };
    for slot in &mut acc_slice[1..=bins] {
        prev_s += slot[0];
        prev_w += slot[1];
        slot[0] = prev_s;
        slot[1] = prev_w;
    }

    // Box scan across candidate durations.
    let mut best = f64::NEG_INFINITY;
    let mut best_dur = 0.0f64;
    let mut best_half_dur = 0.0f64;
    let mut best_start = usize::MAX;

    for &(width, dur, half_dur) in dur_specs {
        if width > bins {
            continue;
        }
        let limit = bins - width;
        for start in 0..=limit {
            let hi = unsafe { *acc_slice.get_unchecked(start + width) };
            let lo = unsafe { *acc_slice.get_unchecked(start) };
            let inside_sum = hi[0] - lo[0];
            let inside_weight = hi[1] - lo[1];
            let outside_sum = total - inside_sum;
            let outside_weight = weight_sum - inside_weight;
            if inside_weight < f64::EPSILON || outside_weight < f64::EPSILON {
                continue;
            }
            let inside_mean = inside_sum / inside_weight;
            let outside_mean = outside_sum / outside_weight;
            let depth = outside_mean - inside_mean;
            let score = 0.5 * inside_weight * depth * depth;
            if score > best && outside_mean >= inside_mean {
                best = score;
                best_dur = dur;
                best_half_dur = half_dur;
                best_start = start;
            }
        }
    }

    if best_start != usize::MAX {
        let tt = ((best_start as f64).mul_add(bin_duration, best_half_dur) % period) + t0;
        (best, best_dur, tt)
    } else {
        (best, 0.0, t0)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn bin_four_trials(
    rel_time: &[f64],
    cw: &[[f64; 2]],
    q0_end: usize,
    n: usize,
    p0: f64,
    p1: f64,
    p2: f64,
    p3: f64,
    bin_duration: f64,
    inv_bin_duration: f64,
    s0: &mut [[f64; 2]],
    s1: &mut [[f64; 2]],
    s2: &mut [[f64; 2]],
    s3: &mut [[f64; 2]],
) {
    use std::arch::aarch64::*;

    const SAFE_FACTOR: f64 = 1.0 - 1e-12;
    const SAFE_DEV: f64 = 0.499_999_999;

    let np01 = vld1q_f64([-p0, -p1].as_ptr());
    let np23 = vld1q_f64([-p2, -p3].as_ptr());
    let inv_bd = vdupq_n_f64(inv_bin_duration);
    let half = vdupq_n_f64(0.5);
    let one = vdupq_n_f64(1.0);

    let mut q0 = 0.0f64;
    let mut q1 = 0.0f64;
    let mut q2 = 0.0f64;
    let mut q3 = 0.0f64;
    let mut q01 = vdupq_n_f64(0.0);
    let mut q23 = vdupq_n_f64(0.0);

    let mut hi0 = p0 * SAFE_FACTOR;
    let mut hi1 = p1 * SAFE_FACTOR;
    let mut hi2 = p2 * SAFE_FACTOR;
    let mut hi3 = p3 * SAFE_FACTOR;
    let mut min_hi = hi0.min(hi1).min(hi2).min(hi3);

    let b0_p1 = s0.as_mut_ptr().add(1);
    let b1_p1 = s1.as_mut_ptr().add(1);
    let b2_p1 = s2.as_mut_ptr().add(1);
    let b3_p1 = s3.as_mut_ptr().add(1);

    let time_ptr = rel_time.as_ptr();
    let cw_ptr = cw.as_ptr() as *const f64;

    for i in q0_end..n {
        let t = *time_ptr.add(i);
        if t >= min_hi {
            if t >= hi0 {
                q0 = (t / p0).floor();
                hi0 = (q0 + 1.0) * p0 * SAFE_FACTOR;
            }
            if t >= hi1 {
                q1 = (t / p1).floor();
                hi1 = (q1 + 1.0) * p1 * SAFE_FACTOR;
            }
            if t >= hi2 {
                q2 = (t / p2).floor();
                hi2 = (q2 + 1.0) * p2 * SAFE_FACTOR;
            }
            if t >= hi3 {
                q3 = (t / p3).floor();
                hi3 = (q3 + 1.0) * p3 * SAFE_FACTOR;
            }
            min_hi = hi0.min(hi1).min(hi2).min(hi3);
            q01 = vld1q_f64([q0, q1].as_ptr());
            q23 = vld1q_f64([q2, q3].as_ptr());
        }

        let t_vec = vdupq_n_f64(t);
        let ph01 = vfmaq_f64(t_vec, np01, q01);
        let ph23 = vfmaq_f64(t_vec, np23, q23);

        let ap01 = vmulq_f64(ph01, inv_bd);
        let ap23 = vmulq_f64(ph23, inv_bd);

        let tr01 = vrndq_f64(ap01);
        let tr23 = vrndq_f64(ap23);

        let d01 = vabsq_f64(vsubq_f64(vsubq_f64(ap01, tr01), half));
        let d23 = vabsq_f64(vsubq_f64(vsubq_f64(ap23, tr23), half));
        let dmax = vmaxq_f64(d01, d23);

        let cw_vec = vld1q_f64(cw_ptr.add(i * 2));
        let c1 = vtrn1q_f64(cw_vec, one);
        let w_dup = vdupq_laneq_f64::<1>(cw_vec);

        if vmaxvq_f64(dmax) < SAFE_DEV {
            let idx01 = vcvtq_u64_f64(tr01);
            let idx23 = vcvtq_u64_f64(tr23);

            let p_r0 = b0_p1.add(vgetq_lane_u64::<0>(idx01) as usize) as *mut f64;
            let p_r1 = b1_p1.add(vgetq_lane_u64::<1>(idx01) as usize) as *mut f64;
            let p_r2 = b2_p1.add(vgetq_lane_u64::<0>(idx23) as usize) as *mut f64;
            let p_r3 = b3_p1.add(vgetq_lane_u64::<1>(idx23) as usize) as *mut f64;

            vst1q_f64(p_r0, vfmaq_f64(vld1q_f64(p_r0), c1, w_dup));
            vst1q_f64(p_r1, vfmaq_f64(vld1q_f64(p_r1), c1, w_dup));
            vst1q_f64(p_r2, vfmaq_f64(vld1q_f64(p_r2), c1, w_dup));
            vst1q_f64(p_r3, vfmaq_f64(vld1q_f64(p_r3), c1, w_dup));
        } else {
            let ph0 = vgetq_lane_f64::<0>(ph01);
            let ph1 = vgetq_lane_f64::<1>(ph01);
            let ph2 = vgetq_lane_f64::<0>(ph23);
            let ph3 = vgetq_lane_f64::<1>(ph23);
            let k0 = ((ph0 / bin_duration).trunc() as isize + 1) as usize;
            let k1 = ((ph1 / bin_duration).trunc() as isize + 1) as usize;
            let k2 = ((ph2 / bin_duration).trunc() as isize + 1) as usize;
            let k3 = ((ph3 / bin_duration).trunc() as isize + 1) as usize;

            let p_r0 = s0.as_mut_ptr().add(k0) as *mut f64;
            let p_r1 = s1.as_mut_ptr().add(k1) as *mut f64;
            let p_r2 = s2.as_mut_ptr().add(k2) as *mut f64;
            let p_r3 = s3.as_mut_ptr().add(k3) as *mut f64;

            vst1q_f64(p_r0, vfmaq_f64(vld1q_f64(p_r0), c1, w_dup));
            vst1q_f64(p_r1, vfmaq_f64(vld1q_f64(p_r1), c1, w_dup));
            vst1q_f64(p_r2, vfmaq_f64(vld1q_f64(p_r2), c1, w_dup));
            vst1q_f64(p_r3, vfmaq_f64(vld1q_f64(p_r3), c1, w_dup));
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn bin_four_trials(
    rel_time: &[f64],
    cw: &[[f64; 2]],
    q0_end: usize,
    n: usize,
    p0: f64,
    p1: f64,
    p2: f64,
    p3: f64,
    bin_duration: f64,
    inv_bin_duration: f64,
    s0: &mut [[f64; 2]],
    s1: &mut [[f64; 2]],
    s2: &mut [[f64; 2]],
    s3: &mut [[f64; 2]],
) {
    const SAFE_FACTOR: f64 = 1.0 - 1e-12;
    const SAFE_DEV: f64 = 0.499_999_999;

    let np0 = -p0;
    let np1 = -p1;
    let np2 = -p2;
    let np3 = -p3;

    let mut q0 = 0.0f64;
    let mut q1 = 0.0f64;
    let mut q2 = 0.0f64;
    let mut q3 = 0.0f64;

    let mut hi0 = p0 * SAFE_FACTOR;
    let mut hi1 = p1 * SAFE_FACTOR;
    let mut hi2 = p2 * SAFE_FACTOR;
    let mut hi3 = p3 * SAFE_FACTOR;
    let mut min_hi = hi0.min(hi1).min(hi2).min(hi3);

    for i in q0_end..n {
        let t = *rel_time.get_unchecked(i);
        if t >= min_hi {
            if t >= hi0 {
                q0 = (t / p0).floor();
                hi0 = (q0 + 1.0) * p0 * SAFE_FACTOR;
            }
            if t >= hi1 {
                q1 = (t / p1).floor();
                hi1 = (q1 + 1.0) * p1 * SAFE_FACTOR;
            }
            if t >= hi2 {
                q2 = (t / p2).floor();
                hi2 = (q2 + 1.0) * p2 * SAFE_FACTOR;
            }
            if t >= hi3 {
                q3 = (t / p3).floor();
                hi3 = (q3 + 1.0) * p3 * SAFE_FACTOR;
            }
            min_hi = hi0.min(hi1).min(hi2).min(hi3);
        }

        let ph0 = np0.mul_add(q0, t);
        let ph1 = np1.mul_add(q1, t);
        let ph2 = np2.mul_add(q2, t);
        let ph3 = np3.mul_add(q3, t);

        let ap0 = ph0 * inv_bin_duration;
        let ap1 = ph1 * inv_bin_duration;
        let ap2 = ph2 * inv_bin_duration;
        let ap3 = ph3 * inv_bin_duration;

        let tr0 = ap0.trunc();
        let tr1 = ap1.trunc();
        let tr2 = ap2.trunc();
        let tr3 = ap3.trunc();

        let d0 = ((ap0 - tr0) - 0.5).abs();
        let d1 = ((ap1 - tr1) - 0.5).abs();
        let d2 = ((ap2 - tr2) - 0.5).abs();
        let d3 = ((ap3 - tr3) - 0.5).abs();

        let (b0, b1, b2, b3) =
            if (d0 < SAFE_DEV) & (d1 < SAFE_DEV) & (d2 < SAFE_DEV) & (d3 < SAFE_DEV) {
                (
                    (tr0 as usize) + 1,
                    (tr1 as usize) + 1,
                    (tr2 as usize) + 1,
                    (tr3 as usize) + 1,
                )
            } else {
                (
                    ((ph0 / bin_duration).trunc() as isize + 1) as usize,
                    ((ph1 / bin_duration).trunc() as isize + 1) as usize,
                    ((ph2 / bin_duration).trunc() as isize + 1) as usize,
                    ((ph3 / bin_duration).trunc() as isize + 1) as usize,
                )
            };

        let [c, w] = *cw.get_unchecked(i);
        let r0 = s0.get_unchecked_mut(b0);
        r0[0] = c.mul_add(w, r0[0]);
        r0[1] += w;
        let r1 = s1.get_unchecked_mut(b1);
        r1[0] = c.mul_add(w, r1[0]);
        r1[1] += w;
        let r2 = s2.get_unchecked_mut(b2);
        r2[0] = c.mul_add(w, r2[0]);
        r2[1] += w;
        let r3 = s3.get_unchecked_mut(b3);
        r3[0] = c.mul_add(w, r3[0]);
        r3[1] += w;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn bin_eight_trials(
    rel_time: &[f64],
    cw: &[[f64; 2]],
    q0_end: usize,
    n: usize,
    p: [f64; 8],
    bin_duration: f64,
    inv_bin_duration: f64,
    s: [&mut [[f64; 2]]; 8],
) {
    use std::arch::aarch64::*;

    const SAFE_FACTOR: f64 = 1.0 - 1e-12;
    const SAFE_DEV: f64 = 0.499_999_999;

    let np01 = vld1q_f64([-p[0], -p[1]].as_ptr());
    let np23 = vld1q_f64([-p[2], -p[3]].as_ptr());
    let np45 = vld1q_f64([-p[4], -p[5]].as_ptr());
    let np67 = vld1q_f64([-p[6], -p[7]].as_ptr());
    let inv_bd = vdupq_n_f64(inv_bin_duration);
    let half = vdupq_n_f64(0.5);
    let one = vdupq_n_f64(1.0);

    let mut q = [0.0f64; 8];
    let mut q01 = vdupq_n_f64(0.0);
    let mut q23 = vdupq_n_f64(0.0);
    let mut q45 = vdupq_n_f64(0.0);
    let mut q67 = vdupq_n_f64(0.0);

    let mut hi = [
        p[0] * SAFE_FACTOR,
        p[1] * SAFE_FACTOR,
        p[2] * SAFE_FACTOR,
        p[3] * SAFE_FACTOR,
        p[4] * SAFE_FACTOR,
        p[5] * SAFE_FACTOR,
        p[6] * SAFE_FACTOR,
        p[7] * SAFE_FACTOR,
    ];
    let mut min_hi = hi[0]
        .min(hi[1])
        .min(hi[2])
        .min(hi[3])
        .min(hi[4])
        .min(hi[5])
        .min(hi[6])
        .min(hi[7]);

    let b0 = s[0].as_mut_ptr().add(1);
    let b1 = s[1].as_mut_ptr().add(1);
    let b2 = s[2].as_mut_ptr().add(1);
    let b3 = s[3].as_mut_ptr().add(1);
    let b4 = s[4].as_mut_ptr().add(1);
    let b5 = s[5].as_mut_ptr().add(1);
    let b6 = s[6].as_mut_ptr().add(1);
    let b7 = s[7].as_mut_ptr().add(1);

    let time_ptr = rel_time.as_ptr();
    let cw_ptr = cw.as_ptr() as *const f64;

    for i in q0_end..n {
        let t = *time_ptr.add(i);
        if t >= min_hi {
            let mut m = f64::INFINITY;
            for lane in 0..8 {
                if t >= hi[lane] {
                    q[lane] = (t / p[lane]).floor();
                    hi[lane] = (q[lane] + 1.0) * p[lane] * SAFE_FACTOR;
                }
                if hi[lane] < m {
                    m = hi[lane];
                }
            }
            min_hi = m;
            q01 = vld1q_f64(q.as_ptr());
            q23 = vld1q_f64(q.as_ptr().add(2));
            q45 = vld1q_f64(q.as_ptr().add(4));
            q67 = vld1q_f64(q.as_ptr().add(6));
        }

        let t_vec = vdupq_n_f64(t);
        let ph01 = vfmaq_f64(t_vec, np01, q01);
        let ph23 = vfmaq_f64(t_vec, np23, q23);
        let ph45 = vfmaq_f64(t_vec, np45, q45);
        let ph67 = vfmaq_f64(t_vec, np67, q67);

        let ap01 = vmulq_f64(ph01, inv_bd);
        let ap23 = vmulq_f64(ph23, inv_bd);
        let ap45 = vmulq_f64(ph45, inv_bd);
        let ap67 = vmulq_f64(ph67, inv_bd);

        let tr01 = vrndq_f64(ap01);
        let tr23 = vrndq_f64(ap23);
        let tr45 = vrndq_f64(ap45);
        let tr67 = vrndq_f64(ap67);

        let d01 = vabsq_f64(vsubq_f64(vsubq_f64(ap01, tr01), half));
        let d23 = vabsq_f64(vsubq_f64(vsubq_f64(ap23, tr23), half));
        let d45 = vabsq_f64(vsubq_f64(vsubq_f64(ap45, tr45), half));
        let d67 = vabsq_f64(vsubq_f64(vsubq_f64(ap67, tr67), half));
        let dmax = vmaxq_f64(vmaxq_f64(d01, d23), vmaxq_f64(d45, d67));

        let cw_vec = vld1q_f64(cw_ptr.add(i * 2));
        let c1 = vtrn1q_f64(cw_vec, one);
        let w_dup = vdupq_laneq_f64::<1>(cw_vec);

        if vmaxvq_f64(dmax) < SAFE_DEV {
            let idx01 = vcvtq_u64_f64(tr01);
            let idx23 = vcvtq_u64_f64(tr23);
            let idx45 = vcvtq_u64_f64(tr45);
            let idx67 = vcvtq_u64_f64(tr67);

            let r0 = b0.add(vgetq_lane_u64::<0>(idx01) as usize) as *mut f64;
            let r1 = b1.add(vgetq_lane_u64::<1>(idx01) as usize) as *mut f64;
            let r2 = b2.add(vgetq_lane_u64::<0>(idx23) as usize) as *mut f64;
            let r3 = b3.add(vgetq_lane_u64::<1>(idx23) as usize) as *mut f64;
            let r4 = b4.add(vgetq_lane_u64::<0>(idx45) as usize) as *mut f64;
            let r5 = b5.add(vgetq_lane_u64::<1>(idx45) as usize) as *mut f64;
            let r6 = b6.add(vgetq_lane_u64::<0>(idx67) as usize) as *mut f64;
            let r7 = b7.add(vgetq_lane_u64::<1>(idx67) as usize) as *mut f64;

            vst1q_f64(r0, vfmaq_f64(vld1q_f64(r0), c1, w_dup));
            vst1q_f64(r1, vfmaq_f64(vld1q_f64(r1), c1, w_dup));
            vst1q_f64(r2, vfmaq_f64(vld1q_f64(r2), c1, w_dup));
            vst1q_f64(r3, vfmaq_f64(vld1q_f64(r3), c1, w_dup));
            vst1q_f64(r4, vfmaq_f64(vld1q_f64(r4), c1, w_dup));
            vst1q_f64(r5, vfmaq_f64(vld1q_f64(r5), c1, w_dup));
            vst1q_f64(r6, vfmaq_f64(vld1q_f64(r6), c1, w_dup));
            vst1q_f64(r7, vfmaq_f64(vld1q_f64(r7), c1, w_dup));
        } else {
            let phs = [
                vgetq_lane_f64::<0>(ph01),
                vgetq_lane_f64::<1>(ph01),
                vgetq_lane_f64::<0>(ph23),
                vgetq_lane_f64::<1>(ph23),
                vgetq_lane_f64::<0>(ph45),
                vgetq_lane_f64::<1>(ph45),
                vgetq_lane_f64::<0>(ph67),
                vgetq_lane_f64::<1>(ph67),
            ];
            for lane in 0..8 {
                let k = ((phs[lane] / bin_duration).trunc() as isize + 1) as usize;
                let r = s[lane].as_mut_ptr().add(k) as *mut f64;
                vst1q_f64(r, vfmaq_f64(vld1q_f64(r), c1, w_dup));
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn bin_eight_trials(
    rel_time: &[f64],
    cw: &[[f64; 2]],
    q0_end: usize,
    n: usize,
    p: [f64; 8],
    bin_duration: f64,
    inv_bin_duration: f64,
    s: [&mut [[f64; 2]]; 8],
) {
    let [s0, s1, s2, s3, s4, s5, s6, s7] = s;
    bin_four_trials(
        rel_time,
        cw,
        q0_end,
        n,
        p[0],
        p[1],
        p[2],
        p[3],
        bin_duration,
        inv_bin_duration,
        s0,
        s1,
        s2,
        s3,
    );
    bin_four_trials(
        rel_time,
        cw,
        q0_end,
        n,
        p[4],
        p[5],
        p[6],
        p[7],
        bin_duration,
        inv_bin_duration,
        s4,
        s5,
        s6,
        s7,
    );
}

fn search_bls(
    rel_time: &[f64],
    cw: &[[f64; 2]],
    total: f64,
    weight_sum: f64,
    periods: &[f64],
    durations: &[f64],
    t0: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let mut shortest = f64::INFINITY;
    let mut longest = f64::NEG_INFINITY;
    for &d in durations {
        if d < shortest {
            shortest = d;
        }
        if d > longest {
            longest = d;
        }
    }
    if shortest < f64::EPSILON || longest > periods[0] {
        return Err(
            "BLS durations must be at least machine epsilon and not exceed any trial period."
                .to_string(),
        );
    }
    let bin_duration = shortest / (OVERSAMPLE as f64);
    let inv_bin_duration = 1.0 / bin_duration;
    let max_bins = (periods[periods.len() - 1] / bin_duration).ceil() as usize + OVERSAMPLE;
    if max_bins > 100_000 {
        return Err(
            "BLS phase grid exceeds 100,000 bins per period. Reduce maximum period or increase the shortest transit duration."
                .to_string(),
        );
    }

    let n = rel_time.len();
    let num_trials = periods.len();

    // Precompute box widths and corresponding durations once across all trials.
    let dur_specs: Vec<(usize, f64, f64)> = durations
        .iter()
        .map(|&req| {
            let width = (req / bin_duration).round() as usize;
            let dur = (width as f64) * bin_duration;
            let half_dur = 0.5 * dur;
            (width, dur, half_dur)
        })
        .collect();

    // 8 independent non-aliasing accumulator scratch buffers for 8-way batched binning.
    let mut acc0 = vec![[0.0f64; 2]; max_bins + 1];
    let mut acc1 = vec![[0.0f64; 2]; max_bins + 1];
    let mut acc2 = vec![[0.0f64; 2]; max_bins + 1];
    let mut acc3 = vec![[0.0f64; 2]; max_bins + 1];
    let mut acc4 = vec![[0.0f64; 2]; max_bins + 1];
    let mut acc5 = vec![[0.0f64; 2]; max_bins + 1];
    let mut acc6 = vec![[0.0f64; 2]; max_bins + 1];
    let mut acc7 = vec![[0.0f64; 2]; max_bins + 1];
    let mut q0_acc = vec![[0.0f64; 2]; max_bins + 1];

    let mut power = vec![0.0f64; num_trials];
    let mut duration_out = vec![0.0f64; num_trials];
    let mut transit_time = vec![t0; num_trials];

    let mut q0_end = 0usize;
    let mut q0_max_bin = 0usize;

    const SAFE_FACTOR: f64 = 1.0 - 1e-12;
    const SAFE_DEV: f64 = 0.499_999_999;

    let mut trial = 0usize;
    while trial + 8 <= num_trials {
        let p = [
            periods[trial],
            periods[trial + 1],
            periods[trial + 2],
            periods[trial + 3],
            periods[trial + 4],
            periods[trial + 5],
            periods[trial + 6],
            periods[trial + 7],
        ];
        let bins = [
            (p[0] / bin_duration).ceil() as usize + OVERSAMPLE,
            (p[1] / bin_duration).ceil() as usize + OVERSAMPLE,
            (p[2] / bin_duration).ceil() as usize + OVERSAMPLE,
            (p[3] / bin_duration).ceil() as usize + OVERSAMPLE,
            (p[4] / bin_duration).ceil() as usize + OVERSAMPLE,
            (p[5] / bin_duration).ceil() as usize + OVERSAMPLE,
            (p[6] / bin_duration).ceil() as usize + OVERSAMPLE,
            (p[7] / bin_duration).ceil() as usize + OVERSAMPLE,
        ];

        // Advance the shared q == 0 prefix up to p[0] (the smallest of the 8 ascending periods).
        let safe_p0 = p[0] * SAFE_FACTOR;
        if q0_end < n && rel_time[q0_end] < safe_p0 {
            let new_q0_end = q0_end + rel_time[q0_end..].partition_point(|&t| t < safe_p0);
            for j in q0_end..new_q0_end {
                let t = unsafe { *rel_time.get_unchecked(j) };
                let approx = t * inv_bin_duration;
                let tr = approx.trunc();
                let bin = if ((approx - tr) - 0.5).abs() < SAFE_DEV {
                    (tr as usize) + 1
                } else {
                    ((t / bin_duration).trunc() as isize + 1) as usize
                };
                let [c, w] = unsafe { *cw.get_unchecked(j) };
                let slot = unsafe { q0_acc.get_unchecked_mut(bin) };
                slot[0] = c.mul_add(w, slot[0]);
                slot[1] += w;
                if bin > q0_max_bin {
                    q0_max_bin = bin;
                }
            }
            q0_end = new_q0_end;
        }

        let slices = [
            &mut acc0[..=bins[0]],
            &mut acc1[..=bins[1]],
            &mut acc2[..=bins[2]],
            &mut acc3[..=bins[3]],
            &mut acc4[..=bins[4]],
            &mut acc5[..=bins[5]],
            &mut acc6[..=bins[6]],
            &mut acc7[..=bins[7]],
        ];
        for lane in 0..8 {
            let b = bins[lane];
            let copy_end = q0_max_bin.min(b);
            slices[lane][..=copy_end].copy_from_slice(&q0_acc[..=copy_end]);
            if copy_end < b {
                slices[lane][copy_end + 1..=b].fill([0.0, 0.0]);
            }
        }

        let [s0, s1, s2, s3, s4, s5, s6, s7] = slices;
        unsafe {
            bin_eight_trials(
                rel_time,
                cw,
                q0_end,
                n,
                p,
                bin_duration,
                inv_bin_duration,
                [s0, s1, s2, s3, s4, s5, s6, s7],
            );
        }

        let slices = [
            &mut acc0[..=bins[0]],
            &mut acc1[..=bins[1]],
            &mut acc2[..=bins[2]],
            &mut acc3[..=bins[3]],
            &mut acc4[..=bins[4]],
            &mut acc5[..=bins[5]],
            &mut acc6[..=bins[6]],
            &mut acc7[..=bins[7]],
        ];
        for (lane, s) in slices.into_iter().enumerate() {
            let (pw, du, tt) = finish_trial(
                s,
                bins[lane],
                total,
                weight_sum,
                bin_duration,
                p[lane],
                t0,
                &dur_specs,
            );
            power[trial + lane] = pw;
            duration_out[trial + lane] = du;
            transit_time[trial + lane] = tt;
        }

        trial += 8;
    }

    while trial + 4 <= num_trials {
        let p0 = periods[trial];
        let p1 = periods[trial + 1];
        let p2 = periods[trial + 2];
        let p3 = periods[trial + 3];

        let bins0 = (p0 / bin_duration).ceil() as usize + OVERSAMPLE;
        let bins1 = (p1 / bin_duration).ceil() as usize + OVERSAMPLE;
        let bins2 = (p2 / bin_duration).ceil() as usize + OVERSAMPLE;
        let bins3 = (p3 / bin_duration).ceil() as usize + OVERSAMPLE;

        let s0 = &mut acc0[..=bins0];
        let s1 = &mut acc1[..=bins1];
        let s2 = &mut acc2[..=bins2];
        let s3 = &mut acc3[..=bins3];
        s0.fill([0.0, 0.0]);
        s1.fill([0.0, 0.0]);
        s2.fill([0.0, 0.0]);
        s3.fill([0.0, 0.0]);

        unsafe {
            bin_four_trials(
                rel_time,
                cw,
                0,
                n,
                p0,
                p1,
                p2,
                p3,
                bin_duration,
                inv_bin_duration,
                s0,
                s1,
                s2,
                s3,
            );
        }

        for (lane, (s, (b, p))) in [
            (s0, (bins0, p0)),
            (s1, (bins1, p1)),
            (s2, (bins2, p2)),
            (s3, (bins3, p3)),
        ]
        .into_iter()
        .enumerate()
        {
            let (pw, du, tt) =
                finish_trial(s, b, total, weight_sum, bin_duration, p, t0, &dur_specs);
            power[trial + lane] = pw;
            duration_out[trial + lane] = du;
            transit_time[trial + lane] = tt;
        }
        trial += 4;
    }

    // Handle remaining 0..3 trials.
    while trial < num_trials {
        let period = periods[trial];
        let bins = (period / bin_duration).ceil() as usize + OVERSAMPLE;
        let s0 = &mut acc0[..=bins];
        s0.fill([0.0, 0.0]);

        let neg_period = -period;
        let mut q = 0.0f64;
        let mut safe_hi = period * SAFE_FACTOR;
        for i in 0..n {
            let t = unsafe { *rel_time.get_unchecked(i) };
            if t >= safe_hi {
                q = (t / period).floor();
                safe_hi = (q + 1.0) * period * SAFE_FACTOR;
            }
            let phase = neg_period.mul_add(q, t);
            let approx = phase * inv_bin_duration;
            let tr = approx.trunc();
            let bin = if ((approx - tr) - 0.5).abs() < SAFE_DEV {
                (tr as usize) + 1
            } else {
                ((phase / bin_duration).trunc() as isize + 1) as usize
            };
            let [c, w] = unsafe { *cw.get_unchecked(i) };
            let slot = unsafe { s0.get_unchecked_mut(bin) };
            slot[0] = c.mul_add(w, slot[0]);
            slot[1] += w;
        }

        let (pw, du, tt) = finish_trial(
            s0,
            bins,
            total,
            weight_sum,
            bin_duration,
            period,
            t0,
            &dur_specs,
        );
        power[trial] = pw;
        duration_out[trial] = du;
        transit_time[trial] = tt;
        trial += 1;
    }

    Ok((power, duration_out, transit_time))
}

pub fn run(dataset: &BenchmarkDataset, options: &Map<String, Value>) -> Result<OpOutput, String> {
    for key in options.keys() {
        if !matches!(
            key.as_str(),
            "durations"
                | "minimumPeriod"
                | "maximumPeriod"
                | "frequencyFactor"
                | "flatten"
                | "windowLength"
                | "random_seed"
        ) {
            return Err(format!("Unsupported BLS option: {key}."));
        }
    }
    let flatten = match options.get("flatten") {
        None => false,
        Some(value) => value.as_bool().ok_or("BLS flatten must be a boolean.")?,
    };
    // Validate supplied values even when preprocessing is disabled; do not silently
    // reinterpret malformed options as defaults.
    if let Some(window) = options.get("windowLength") {
        let window = window
            .as_i64()
            .ok_or("BLS flatten window must be an odd integer between 3 and 1001 cadences.")?;
        if window < 3 || window > 1001 || window % 2 == 0 {
            return Err(
                "BLS flatten window must be an odd integer between 3 and 1001 cadences."
                    .to_string(),
            );
        }
    }
    let parse_bound = |name: &str| -> Result<Option<f64>, String> {
        match options.get(name) {
            None => Ok(None),
            Some(value) => value
                .as_f64()
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(Some)
                .ok_or_else(|| format!("BLS {name} must be finite and positive.")),
        }
    };
    let minimum_period = parse_bound("minimumPeriod")?;
    let maximum_period = parse_bound("maximumPeriod")?;
    let raw_flux = dataset
        .flux
        .as_ref()
        .ok_or("This operation requires dataset.flux.")?;
    let mut flux = float_array_to_f64(raw_flux);
    let time = &dataset.time;

    let raw_fe_len = dataset.flux_error.as_ref().map(|fe| fe.len());
    if time.len() < 5 {
        return Err("Period search needs at least five usable observations.".to_string());
    }
    if flux.len() != time.len()
        || dataset.source_indices.len() != time.len()
        || raw_fe_len.map_or(false, |l| l != time.len())
    {
        return Err("Flux input columns must have matching lengths.".to_string());
    }
    validate_period_search_input(time, &flux, None, dataset.source_indices.len())?;

    let mut flat_flux_error: Option<Vec<f64>> = None;
    if flatten {
        let mut flat_opts = Map::new();
        if let Some(wl) = options.get("windowLength") {
            flat_opts.insert("windowLength".to_string(), wl.clone());
        }
        match crate::ops::flatten::run(dataset, &flat_opts)? {
            OpOutput::LightCurve {
                flux: f,
                flux_error: fe,
                ..
            } => {
                flux = f;
                flat_flux_error = Some(fe);
            }
            _ => return Err("Unexpected output from flatten".to_string()),
        }
    }

    let durations = parse_durations(options)?;
    let frequency_factor = options
        .get("frequencyFactor")
        .and_then(|v| v.as_f64())
        .ok_or("Frequency factor must be finite and positive.")?;

    let period = build_period_grid(
        time,
        &durations,
        minimum_period,
        maximum_period,
        frequency_factor,
    )?;

    let n = time.len();
    let mut median_buf = flux.clone();
    let baseline = median_in_place(&mut median_buf);

    let mut cw = Vec::with_capacity(n);
    let mut weight_sum = 0.0f64;
    let mut weighted_sum = 0.0f64;
    let mut total = 0.0f64;

    if let Some(ref fe) = flat_flux_error {
        let weighted = fe.iter().all(|&v| v.is_finite() && v > 0.0);
        if weighted {
            for i in 0..n {
                let e = fe[i];
                let w = 1.0 / (e * e);
                let c = flux[i] - baseline;
                cw.push([c, w]);
                weight_sum += w;
                weighted_sum += c * w;
                total = c.mul_add(w, total);
            }
        } else {
            for i in 0..n {
                let c = flux[i] - baseline;
                cw.push([c, 1.0]);
                weighted_sum += c;
                total = c.mul_add(1.0, total);
            }
            weight_sum = n as f64;
        }
    } else if let Some(ref fe_arr) = dataset.flux_error {
        let weighted = match fe_arr {
            FloatArray::F32(v) => v.iter().all(|&x| (x as f64).is_finite() && x > 0.0),
            FloatArray::F64(v) => v.iter().all(|&x| x.is_finite() && x > 0.0),
        };
        if weighted {
            match fe_arr {
                FloatArray::F32(v) => {
                    for i in 0..n {
                        let e = v[i] as f64;
                        let w = 1.0 / (e * e);
                        let c = flux[i] - baseline;
                        cw.push([c, w]);
                        weight_sum += w;
                        weighted_sum += c * w;
                        total = c.mul_add(w, total);
                    }
                }
                FloatArray::F64(v) => {
                    for i in 0..n {
                        let e = v[i];
                        let w = 1.0 / (e * e);
                        let c = flux[i] - baseline;
                        cw.push([c, w]);
                        weight_sum += w;
                        weighted_sum += c * w;
                        total = c.mul_add(w, total);
                    }
                }
            }
        } else {
            for i in 0..n {
                let c = flux[i] - baseline;
                cw.push([c, 1.0]);
                weighted_sum += c;
                total = c.mul_add(1.0, total);
            }
            weight_sum = n as f64;
        }
    } else {
        for i in 0..n {
            let c = flux[i] - baseline;
            cw.push([c, 1.0]);
            weighted_sum += c;
            total = c.mul_add(1.0, total);
        }
        weight_sum = n as f64;
    }

    if !weight_sum.is_finite() {
        return Err("Flux uncertainties are too small for a stable weighted search.".to_string());
    }

    let mean = weighted_sum / weight_sum;
    let mut variance = 0.0f64;
    for &[c, w] in &cw {
        let d = c - mean;
        variance += w * (d * d);
    }
    if !(variance > 0.0) {
        return Err(
            "This flux layer is constant; there is no periodic signal to search.".to_string(),
        );
    }

    let t0 = time[0];
    let rel_time: Vec<f64> = time.iter().map(|&t| t - t0).collect();

    let (power, duration, transit_time) =
        search_bls(&rel_time, &cw, total, weight_sum, &period, &durations, t0)?;

    let mut best_index = 0usize;
    for i in 1..power.len() {
        if power[i] > power[best_index] {
            best_index = i;
        }
    }
    if !(power[best_index] > 0.0) {
        return Err("No finite positive-power period was found for this flux layer.".to_string());
    }

    Ok(OpOutput::Bls {
        period,
        power,
        transit_time,
        duration,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::decode_dataset;
    use std::fs;

    fn decode_validation_array(val: &Value) -> Vec<f64> {
        val.as_array()
            .expect("expected array")
            .iter()
            .map(|v| match v {
                Value::Number(n) => n.as_f64().unwrap(),
                Value::String(s) => match s.as_str() {
                    "NaN" => f64::NAN,
                    "+Infinity" => f64::INFINITY,
                    "-Infinity" => f64::NEG_INFINITY,
                    "-0" => -0.0,
                    other => panic!("unexpected string token: {other}"),
                },
                other => panic!("unexpected value: {other}"),
            })
            .collect()
    }

    #[test]
    #[ignore = "requires prepared .cache datasets and policy-verified.json; use benchmark.py for fresh parity"]
    fn bls_tess_grid1024_exact_parity() {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let repo_root = repo_root.display();
        let ds_path = format!("{repo_root}/.cache/astro-benchmark/datasets/tess-curve-4096.json");
        let run_path = format!("{repo_root}/.cache/astro-benchmark/runs/policy-verified.json");

        let ds_json: Value =
            serde_json::from_str(&fs::read_to_string(&ds_path).expect("read dataset"))
                .expect("parse dataset");
        let dataset = decode_dataset(&ds_json).expect("decode dataset");

        let run_json: Value =
            serde_json::from_str(&fs::read_to_string(&run_path).expect("read run"))
                .expect("parse run");

        let case_obj = run_json["cases"]
            .as_array()
            .expect("cases array")
            .iter()
            .find(|c| c["id"].as_str() == Some("bls-tess-grid1024"))
            .expect("bls-tess-grid1024 case");
        let options = case_obj["options"].as_object().expect("options").clone();

        let lk_result = run_json["results"]
            .as_array()
            .expect("results array")
            .iter()
            .find(|r| {
                r["caseId"].as_str() == Some("bls-tess-grid1024")
                    && r["provider"]["id"].as_str() == Some("lightkurve")
            })
            .expect("lightkurve bls-tess-grid1024 result");

        let fields = &lk_result["validationOutput"]["fields"];
        let expected_period = decode_validation_array(&fields["period"]);
        let expected_power = decode_validation_array(&fields["power"]);
        let expected_tt = decode_validation_array(&fields["transitTime"]);
        let expected_dur = decode_validation_array(&fields["duration"]);

        let output = run(&dataset, &options).expect("bls::run succeeded");
        let val_out = output.to_validation_output();

        let got_period = decode_validation_array(&val_out.fields["period"]);
        let got_power = decode_validation_array(&val_out.fields["power"]);
        let got_tt = decode_validation_array(&val_out.fields["transitTime"]);
        let got_dur = decode_validation_array(&val_out.fields["duration"]);

        for (name, got, expected) in [
            ("period", &got_period, &expected_period),
            ("power", &got_power, &expected_power),
            ("transitTime", &got_tt, &expected_tt),
            ("duration", &got_dur, &expected_dur),
        ] {
            assert_eq!(got.len(), expected.len(), "{name} length mismatch");
            let mut mismatches = 0usize;
            for i in 0..got.len() {
                if got[i].to_bits() != expected[i].to_bits() {
                    if mismatches < 5 {
                        eprintln!(
                            "MISMATCH {name}[{i}]: got={:.17e} (0x{:016x}), expected={:.17e} (0x{:016x})",
                            got[i],
                            got[i].to_bits(),
                            expected[i],
                            expected[i].to_bits()
                        );
                    }
                    mismatches += 1;
                }
            }
            assert_eq!(mismatches, 0, "{name} had {mismatches} bitwise mismatches");
        }
    }
}
