//! NumPy-compatible pairwise summation with 8 accumulators and 128-value leaf blocks.
//!
//! Ported from `apps/web/src/lib/photometry/sap/sap-numerics.ts` (originally adapted
//! from NumPy's `loops_utils.h.src`, BSD-3-Clause).

/// NumPy contiguous `float64` pairwise summation (8 accumulators, 128-value blocks).
#[inline]
pub fn pairwise_sum(values: &[f64]) -> f64 {
    let length = values.len();
    if length < 8 {
        let mut sum = -0.0_f64;
        for &v in values {
            sum += v;
        }
        return sum;
    }
    if length <= 128 {
        let mut sums = [
            values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7],
        ];
        let mut i = 8;
        while i + 8 <= length {
            let chunk = &values[i..i + 8];
            sums[0] += chunk[0];
            sums[1] += chunk[1];
            sums[2] += chunk[2];
            sums[3] += chunk[3];
            sums[4] += chunk[4];
            sums[5] += chunk[5];
            sums[6] += chunk[6];
            sums[7] += chunk[7];
            i += 8;
        }
        let mut sum =
            ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
        while i < length {
            sum += values[i];
            i += 1;
        }
        return sum;
    }
    let mut middle = length / 2;
    middle -= middle % 8;
    pairwise_sum(&values[..middle]) + pairwise_sum(&values[middle..])
}

/// Pairwise summation with `f32` rounding after every addition, matching
/// `pairwiseSum(values, 0, values.length, Math.fround)` on `Float32Array` inputs.
#[inline]
pub fn pairwise_sum_f32_rounded(values: &[f64]) -> f64 {
    #[inline(always)]
    fn fround(v: f64) -> f64 {
        (v as f32) as f64
    }

    let length = values.len();
    if length < 8 {
        let mut sum = -0.0_f64;
        for &v in values {
            sum = fround(sum + v);
        }
        return sum;
    }
    if length <= 128 {
        let mut sums = [
            values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7],
        ];
        let mut i = 8;
        while i + 8 <= length {
            let chunk = &values[i..i + 8];
            for lane in 0..8 {
                sums[lane] = fround(sums[lane] + chunk[lane]);
            }
            i += 8;
        }
        let mut sum = fround(
            fround(fround(sums[0] + sums[1]) + fround(sums[2] + sums[3]))
                + fround(fround(sums[4] + sums[5]) + fround(sums[6] + sums[7])),
        );
        while i < length {
            sum = fround(sum + values[i]);
            i += 1;
        }
        return sum;
    }
    let mut middle = length / 2;
    middle -= middle % 8;
    fround(pairwise_sum_f32_rounded(&values[..middle]) + pairwise_sum_f32_rounded(&values[middle..]))
}

/// Pairwise summation directly over `&[f32]`, returning `f64` with `f32` rounding
/// after every addition (identical to `pairwiseSum(float32Array, 0, len, Math.fround)`).
#[inline]
pub fn pairwise_sum_f32(values: &[f32]) -> f64 {
    #[inline(always)]
    fn fround(v: f64) -> f64 {
        (v as f32) as f64
    }

    let length = values.len();
    if length < 8 {
        let mut sum = -0.0_f64;
        for &v in values {
            sum = fround(sum + (v as f64));
        }
        return sum;
    }
    if length <= 128 {
        let mut sums = [
            values[0] as f64,
            values[1] as f64,
            values[2] as f64,
            values[3] as f64,
            values[4] as f64,
            values[5] as f64,
            values[6] as f64,
            values[7] as f64,
        ];
        let mut i = 8;
        while i + 8 <= length {
            let chunk = &values[i..i + 8];
            for lane in 0..8 {
                sums[lane] = fround(sums[lane] + (chunk[lane] as f64));
            }
            i += 8;
        }
        let mut sum = fround(
            fround(fround(sums[0] + sums[1]) + fround(sums[2] + sums[3]))
                + fround(fround(sums[4] + sums[5]) + fround(sums[6] + sums[7])),
        );
        while i < length {
            sum = fround(sum + (values[i] as f64));
            i += 1;
        }
        return sum;
    }
    let mut middle = length / 2;
    middle -= middle % 8;
    fround(pairwise_sum_f32(&values[..middle]) + pairwise_sum_f32(&values[middle..]))
}
