//! F-column-major matrix × vector arithmetic matching native NumPy/Accelerate GEMV.
//!
//! Ported from `apps/web/src/lib/numerics/blas/blas-dense-column-major.ts`.

/// Shared column-major GEMV core parameterized by a column-slice accessor.
#[inline]
fn multiply_dense_column_major_impl<'a, F>(
    get_col: F,
    coefficients: &[f64],
    rows: usize,
    out: &mut [f64],
) where
    F: Fn(usize) -> &'a [f64],
{
    assert!(
        out.len() >= rows,
        "Output buffer length {} is smaller than rows {rows}.",
        out.len()
    );
    let width = coefficients.len();
    let optimized = rows >= 8 && rows.saturating_mul(width) >= 1024;
    let mut start = 0usize;
    for block in [256usize, 128, 64, 32, 16, 8, 4, 2, 1] {
        let count = if optimized { (256 / block).min(8) } else { 1 };
        while start + block <= rows {
            match count {
                1 => {
                    let out_slice = &mut out[start..start + block];
                    out_slice.fill(0.0);
                    for col in 0..width {
                        let c = coefficients[col];
                        let col_slice = &get_col(col)[start..start + block];
                        for i in 0..block {
                            out_slice[i] = col_slice[i].mul_add(c, out_slice[i]);
                        }
                    }
                }
                2 => {
                    // `count == 2` only occurs when `block == 128`.
                    let mut l0 = [0.0_f64; 128];
                    let mut l1 = [0.0_f64; 128];
                    for col in 0..width {
                        let c = coefficients[col];
                        let col_slice = &get_col(col)[start..start + 128];
                        let target = if (col & 1) == 0 { &mut l0 } else { &mut l1 };
                        for i in 0..128 {
                            target[i] = col_slice[i].mul_add(c, target[i]);
                        }
                    }
                    let out_slice = &mut out[start..start + 128];
                    for i in 0..128 {
                        out_slice[i] = l0[i] + l1[i];
                    }
                }
                4 => {
                    // `count == 4` only occurs when `block == 64`.
                    let mut lanes = [[0.0_f64; 64]; 4];
                    for col in 0..width {
                        let c = coefficients[col];
                        let col_slice = &get_col(col)[start..start + 64];
                        let target = &mut lanes[col & 3];
                        for i in 0..64 {
                            target[i] = col_slice[i].mul_add(c, target[i]);
                        }
                    }
                    let out_slice = &mut out[start..start + 64];
                    for i in 0..64 {
                        out_slice[i] = (lanes[0][i] + lanes[2][i]) + (lanes[1][i] + lanes[3][i]);
                    }
                }
                8 => {
                    // `count == 8` only occurs when `block <= 32`.
                    let mut lanes = [[0.0_f64; 32]; 8];
                    for col in 0..width {
                        let c = coefficients[col];
                        let col_slice = &get_col(col)[start..start + block];
                        let target = &mut lanes[col & 7][..block];
                        for i in 0..block {
                            target[i] = col_slice[i].mul_add(c, target[i]);
                        }
                    }
                    let out_slice = &mut out[start..start + block];
                    for i in 0..block {
                        let a0 = lanes[0][i] + lanes[4][i];
                        let a1 = lanes[1][i] + lanes[5][i];
                        let a2 = lanes[2][i] + lanes[6][i];
                        let a3 = lanes[3][i] + lanes[7][i];
                        out_slice[i] = (a0 + a2) + (a1 + a3);
                    }
                }
                _ => unreachable!(),
            }
            start += block;
        }
    }
}

/// F-column-major matrix × vector multiply writing into `out[..rows]`.
///
/// `columns[col][row]` is the logical matrix entry.
#[inline]
pub fn multiply_dense_column_major_into<C: AsRef<[f64]>>(
    columns: &[C],
    coefficients: &[f64],
    rows: usize,
    out: &mut [f64],
) {
    assert!(
        columns.len() >= coefficients.len(),
        "Not enough columns ({}) for {} coefficients.",
        columns.len(),
        coefficients.len()
    );
    multiply_dense_column_major_impl(|col| columns[col].as_ref(), coefficients, rows, out);
}

/// F-column-major matrix × vector multiply returning a newly allocated `Vec<f64>`.
///
/// `columns[col][row]` is the logical matrix entry.
#[inline]
pub fn multiply_dense_column_major<C: AsRef<[f64]>>(
    columns: &[C],
    coefficients: &[f64],
    rows: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows];
    multiply_dense_column_major_into(columns, coefficients, rows, &mut out);
    out
}

/// F-column-major matrix × vector multiply over a flat column-major buffer
/// (`columns[col * rows + row]`), writing into `out[..rows]`.
#[inline]
pub fn multiply_dense_column_major_flat_into(
    columns: &[f64],
    coefficients: &[f64],
    rows: usize,
    out: &mut [f64],
) {
    let width = coefficients.len();
    assert!(
        columns.len() >= rows.saturating_mul(width),
        "Flat column-major buffer too small: {} < {} * {}.",
        columns.len(),
        rows,
        width
    );
    multiply_dense_column_major_impl(
        |col| &columns[col * rows..(col + 1) * rows],
        coefficients,
        rows,
        out,
    );
}

/// F-column-major matrix × vector multiply over a flat column-major buffer
/// (`columns[col * rows + row]`), returning `Vec<f64>`.
#[inline]
pub fn multiply_dense_column_major_flat(
    columns: &[f64],
    coefficients: &[f64],
    rows: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows];
    multiply_dense_column_major_flat_into(columns, coefficients, rows, &mut out);
    out
}
