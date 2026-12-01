//! Dense matrix × matrix arithmetic used by randomized centered PCA.
//!
//! Ported from `apps/web/src/lib/numerics/blas/blas-dense-matrix-product.ts`.

use crate::error::NumericsError;

/// Multiply row-major dense matrices (`left_rows`: `rows × inner`, `right_rows`: `inner × width`).
///
/// Each output entry accumulates along increasing inner index using a single FMA accumulator.
#[inline]
pub fn multiply_dense_matrices<L: AsRef<[f64]>, R: AsRef<[f64]>>(
    left_rows: &[L],
    right_rows: &[R],
) -> Result<Vec<Vec<f64>>, NumericsError> {
    let inner = right_rows.len();
    let width = if inner == 0 {
        0
    } else {
        right_rows[0].as_ref().len()
    };
    if left_rows.iter().any(|row| row.as_ref().len() != inner)
        || right_rows.iter().any(|row| row.as_ref().len() != width)
    {
        return Err(NumericsError::DimensionMismatch(
            "Dense matrix product dimensions must agree.",
        ));
    }
    let mut out = Vec::with_capacity(left_rows.len());
    for left_row in left_rows {
        let left = left_row.as_ref();
        let mut result = vec![0.0_f64; width];
        for index in 0..inner {
            let l = left[index];
            let right = right_rows[index].as_ref();
            for col in 0..width {
                result[col] = l.mul_add(right[col], result[col]);
            }
        }
        out.push(result);
    }
    Ok(out)
}

/// Multiply flat row-major dense matrices (`left`: `rows × inner`, `right`: `inner × width`)
/// into `out` (`rows × width`).
#[inline]
pub fn multiply_dense_matrices_flat_into(
    left: &[f64],
    right: &[f64],
    rows: usize,
    inner: usize,
    width: usize,
    out: &mut [f64],
) -> Result<(), NumericsError> {
    if left.len() != rows.saturating_mul(inner)
        || right.len() != inner.saturating_mul(width)
        || out.len() != rows.saturating_mul(width)
    {
        return Err(NumericsError::DimensionMismatch(
            "Dense matrix product dimensions must agree.",
        ));
    }
    out.fill(0.0);
    for row in 0..rows {
        let left_row = &left[row * inner..(row + 1) * inner];
        let out_row = &mut out[row * width..(row + 1) * width];
        for k in 0..inner {
            let l = left_row[k];
            let right_row = &right[k * width..(k + 1) * width];
            for col in 0..width {
                out_row[col] = l.mul_add(right_row[col], out_row[col]);
            }
        }
    }
    Ok(())
}

/// Multiply flat row-major dense matrices (`left`: `rows × inner`, `right`: `inner × width`),
/// returning a flat row-major `Vec<f64>` of length `rows * width`.
#[inline]
pub fn multiply_dense_matrices_flat(
    left: &[f64],
    right: &[f64],
    rows: usize,
    inner: usize,
    width: usize,
) -> Result<Vec<f64>, NumericsError> {
    let mut out = vec![0.0_f64; rows.saturating_mul(width)];
    multiply_dense_matrices_flat_into(left, right, rows, inner, width, &mut out)?;
    Ok(out)
}
