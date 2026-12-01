//! Canonical packed 64-value DDOT arithmetic matching native ARM64 Accelerate.
//!
//! Ported from `apps/web/src/lib/numerics/blas/blas-packed-dot.ts`.

/// Dot product of exactly 64 independently packed values per operand, using
/// fixed-size array references to eliminate all bounds checks.
#[inline]
pub fn packed_dot64_arr(left: &[f64; 64], right: &[f64; 64]) -> f64 {
    let mut prefix_low = left[0] * right[0];
    let mut prefix_high = left[1] * right[1];
    let mut tail_low = left[62] * right[62];
    let mut tail_high = left[63] * right[63];
    let mut early_low = 0.0_f64;
    let mut early_high = 0.0_f64;
    let mut middle_low = 0.0_f64;
    let mut middle_high = 0.0_f64;

    let mut offset = 2usize;
    while offset < 58 {
        early_low = left[offset].mul_add(right[offset], early_low);
        early_high = left[offset + 1].mul_add(right[offset + 1], early_high);
        middle_low = left[offset + 2].mul_add(right[offset + 2], middle_low);
        middle_high = left[offset + 3].mul_add(right[offset + 3], middle_high);
        prefix_low = left[offset + 4].mul_add(right[offset + 4], prefix_low);
        prefix_high = left[offset + 5].mul_add(right[offset + 5], prefix_high);
        tail_low = left[offset + 6].mul_add(right[offset + 6], tail_low);
        tail_high = left[offset + 7].mul_add(right[offset + 7], tail_high);
        offset += 8;
    }

    prefix_low = early_low + prefix_low;
    prefix_high = early_high + prefix_high;
    tail_low = middle_low + tail_low;
    tail_high = middle_high + tail_high;

    prefix_low = left[58].mul_add(right[58], prefix_low);
    prefix_high = left[59].mul_add(right[59], prefix_high);
    tail_low = left[60].mul_add(right[60], tail_low);
    tail_high = left[61].mul_add(right[61], tail_high);

    (tail_low + prefix_low) + (tail_high + prefix_high)
}

/// Dot product of exactly 64 independently packed values per operand.
///
/// Panics if either slice does not have length 64.
#[inline]
pub fn packed_dot64(left: &[f64], right: &[f64]) -> f64 {
    let l: &[f64; 64] = left
        .try_into()
        .expect("Packed DDOT64 requires exactly 64 values per operand.");
    let r: &[f64; 64] = right
        .try_into()
        .expect("Packed DDOT64 requires exactly 64 values per operand.");
    packed_dot64_arr(l, r)
}
