//! IEEE-754 binary64 fused multiply-add matching hardware FMADD / ARM64 Accelerate.

/// Round the exact `a * b + c` once using IEEE-754 round-to-nearest-even.
///
/// On ARM64, `f64::mul_add` lowers directly to hardware `fmadd`.
#[inline(always)]
pub fn fused_multiply_add(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

/// Short alias for [`fused_multiply_add`].
#[inline(always)]
pub fn fma(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}
