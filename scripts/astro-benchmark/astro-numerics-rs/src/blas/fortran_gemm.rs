//! Binary64 Fortran-output matrix multiplication for native SVD composition.
//!
//! Ported from `apps/web/src/lib/numerics/blas/blas-fortran-matrix-product.ts`
//! (DGEMM semantics: LAPACK/BLAS, BSD-3-Clause).

use crate::error::NumericsError;

/// Compute the last column using the exact F-column-major GEMV blocking schedule
/// when `!large && width % 2 != 0 && rows >= 8 && rows * inner >= 1024`.
#[inline]
fn fill_vector_last_column<FLeft, FRight>(
    left_at: FLeft,
    right_last_at: FRight,
    rows: usize,
    inner: usize,
    width: usize,
    out: &mut [f64],
) where
    FLeft: Fn(usize, usize) -> f64,
    FRight: Fn(usize) -> f64,
{
    let last_col = width - 1;
    let mut start = 0usize;
    for block in [256usize, 128, 64, 32, 16, 8, 4, 2, 1] {
        let count = (256 / block).min(8);
        while start + block <= rows {
            for row in start..start + block {
                let mut lanes = [0.0_f64; 8];
                match count {
                    1 => {
                        let mut acc = 0.0_f64;
                        for k in 0..inner {
                            acc = left_at(row, k).mul_add(right_last_at(k), acc);
                        }
                        lanes[0] = acc;
                    }
                    2 => {
                        for k in 0..inner {
                            let lane = k & 1;
                            lanes[lane] = left_at(row, k).mul_add(right_last_at(k), lanes[lane]);
                        }
                        lanes[0] += lanes[1];
                    }
                    4 => {
                        for k in 0..inner {
                            let lane = k & 3;
                            lanes[lane] = left_at(row, k).mul_add(right_last_at(k), lanes[lane]);
                        }
                        lanes[0] = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
                    }
                    8 => {
                        for k in 0..inner {
                            let lane = k & 7;
                            lanes[lane] = left_at(row, k).mul_add(right_last_at(k), lanes[lane]);
                        }
                        let a0 = lanes[0] + lanes[4];
                        let a1 = lanes[1] + lanes[5];
                        let a2 = lanes[2] + lanes[6];
                        let a3 = lanes[3] + lanes[7];
                        lanes[0] = (a0 + a2) + (a1 + a3);
                    }
                    _ => unreachable!(),
                }
                out[row * width + last_col] = lanes[0];
            }
            start += block;
        }
    }
}

/// Multiply flat row-major matrices (`left`: `rows × inner`, `right`: `inner × width`)
/// using the native positive-alpha/zero-beta Fortran DGEMM reduction schedules,
/// writing into `out` (`rows × width`).
#[inline]
pub fn multiply_fortran_matrices_flat_into(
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
            "Fortran matrix product dimensions must agree.",
        ));
    }
    if rows == 0 || width == 0 {
        return Ok(());
    }
    let minimum = rows.min(width);
    let threshold = if minimum < 8 { 6400 } else { 3072 };
    let large = minimum >= 4
        && rows
            .saturating_mul(width)
            .saturating_mul(inner)
            >= threshold;

    if large {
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
        return Ok(());
    }

    let use_vector_column = width % 2 != 0 && rows >= 8 && rows.saturating_mul(inner) >= 1024;
    if use_vector_column {
        fill_vector_last_column(
            |r, k| left[r * inner + k],
            |k| right[k * width + (width - 1)],
            rows,
            inner,
            width,
            out,
        );
    }

    let row_limit = rows - (rows % 4);
    let col_limit = width - (width % 2);
    let paired_end = inner - (inner % 2);
    let regular_cols = if use_vector_column { width - 1 } else { width };

    for row in 0..rows {
        let left_row = &left[row * inner..(row + 1) * inner];
        let out_row = &mut out[row * width..(row + 1) * width];
        if row < row_limit {
            for col in 0..col_limit {
                let mut low = 0.0_f64;
                let mut high = 0.0_f64;
                let mut k = 0usize;
                while k < paired_end {
                    low = left_row[k].mul_add(right[k * width + col], low);
                    high = left_row[k + 1].mul_add(right[(k + 1) * width + col], high);
                    k += 2;
                }
                let mut sum = low + high;
                if paired_end < inner {
                    sum = left_row[paired_end].mul_add(right[paired_end * width + col], sum);
                }
                out_row[col] = sum;
            }
            for col in col_limit..regular_cols {
                let mut sum = 0.0_f64;
                for k in 0..inner {
                    sum = left_row[k].mul_add(right[k * width + col], sum);
                }
                out_row[col] = sum;
            }
        } else {
            for col in 0..regular_cols {
                let mut sum = 0.0_f64;
                for k in 0..inner {
                    sum = left_row[k].mul_add(right[k * width + col], sum);
                }
                out_row[col] = sum;
            }
        }
    }

    Ok(())
}

/// Multiply flat row-major matrices (`left`: `rows × inner`, `right`: `inner × width`)
/// using the native Fortran DGEMM reduction schedules, returning a flat row-major `Vec<f64>`.
#[inline]
pub fn multiply_fortran_matrices_flat(
    left: &[f64],
    right: &[f64],
    rows: usize,
    inner: usize,
    width: usize,
) -> Result<Vec<f64>, NumericsError> {
    let mut out = vec![0.0_f64; rows.saturating_mul(width)];
    multiply_fortran_matrices_flat_into(left, right, rows, inner, width, &mut out)?;
    Ok(out)
}

/// Multiply row-major matrices (`left_rows`: `rows × inner`, `right_rows`: `inner × width`)
/// using the native Fortran DGEMM reduction schedules.
#[inline]
pub fn multiply_fortran_matrices<L: AsRef<[f64]>, R: AsRef<[f64]>>(
    left_rows: &[L],
    right_rows: &[R],
) -> Result<Vec<Vec<f64>>, NumericsError> {
    let rows = left_rows.len();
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
            "Fortran matrix product dimensions must agree.",
        ));
    }
    let mut left_flat = Vec::with_capacity(rows * inner);
    for row in left_rows {
        left_flat.extend_from_slice(row.as_ref());
    }
    let mut right_flat = Vec::with_capacity(inner * width);
    for row in right_rows {
        right_flat.extend_from_slice(row.as_ref());
    }
    let flat_out = multiply_fortran_matrices_flat(&left_flat, &right_flat, rows, inner, width)?;
    if width == 0 {
        return Ok(vec![Vec::new(); rows]);
    }
    Ok(flat_out.chunks_exact(width).map(|c| c.to_vec()).collect())
}
