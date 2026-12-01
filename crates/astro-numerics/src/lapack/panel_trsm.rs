//! Unit-lower triangular panel solve adapted from LAPACK's DTRSM contract.
//!
//! Ported from `apps/web/src/lib/numerics/lapack/lapack-panel-trsm.ts`
//! (LAPACK, BSD-3-Clause).

use crate::blas::schur_complement::schur_complement_update_strided_in_place;
use crate::error::NumericsError;

/// In-place strided unit-lower triangular panel solve `L * X = B` for disjoint `lower` and `x`.
///
/// - `lower` is `m × m` with row stride `lower_stride`, `m <= 64`.
/// - `x` is `m × n` with row stride `x_stride`, overwritten in place with the solution.
#[inline]
pub(crate) fn solve_unit_lower_panel_strided_in_place(
    lower: &[f64],
    lower_stride: usize,
    x: &mut [f64],
    x_stride: usize,
    m: usize,
    n: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    if m >= 64 && n < 8 {
        let mut start = 0usize;
        while start < m {
            let end = m.min(start + 32);
            let block = end - start;
            let (top_x, bottom_x) = x.split_at_mut(end * x_stride);
            solve_unit_lower_panel_strided_in_place(
                &lower[start * lower_stride + start..],
                lower_stride,
                &mut top_x[start * x_stride..],
                x_stride,
                block,
                n,
            );
            if end < m {
                schur_complement_update_strided_in_place(
                    &lower[end * lower_stride + start..],
                    lower_stride,
                    &top_x[start * x_stride..],
                    x_stride,
                    bottom_x,
                    x_stride,
                    m - end,
                    block,
                    n,
                );
            }
            start += 32;
        }
        return;
    }

    if m >= 24 && n >= 8 {
        for k in 0..m {
            for i in (k + 1)..m {
                let neg_l = -lower[i * lower_stride + k];
                let (head, tail) = x.split_at_mut(i * x_stride);
                let x_k = &head[k * x_stride..k * x_stride + n];
                let x_i = &mut tail[..n];
                for j in 0..n {
                    x_i[j] = neg_l.mul_add(x_k[j], x_i[j]);
                }
            }
        }
        return;
    }

    let mut start = 0usize;
    let prefix = m % 4;
    while start < m {
        let count = if start == 0 && prefix != 0 { prefix } else { 4 };
        let end = start + count;
        for i in start..end {
            let l_row = &lower[i * lower_stride..];
            for j in 0..n {
                let mut sum = 0.0_f64;
                for k in 0..start {
                    sum = l_row[k].mul_add(x[k * x_stride + j], sum);
                }
                x[i * x_stride + j] -= sum;
            }
        }
        for j in 0..n {
            if count == 2 {
                x[(start + 1) * x_stride + j] -=
                    lower[(start + 1) * lower_stride + start] * x[start * x_stride + j];
            } else if count == 3 {
                x[(start + 1) * x_stride + j] -=
                    lower[(start + 1) * lower_stride + start] * x[start * x_stride + j];
                let last = lower[(start + 2) * lower_stride + (start + 1)]
                    * x[(start + 1) * x_stride + j];
                x[(start + 2) * x_stride + j] -=
                    lower[(start + 2) * lower_stride + start].mul_add(x[start * x_stride + j], last);
            } else if count == 4 {
                for k in start..end {
                    let x_kj = x[k * x_stride + j];
                    for i in (k + 1)..end {
                        x[i * x_stride + j] =
                            (-lower[i * lower_stride + k]).mul_add(x_kj, x[i * x_stride + j]);
                    }
                }
            }
        }
        start = end;
    }
}

/// Zero-copy in-place unit-lower triangular panel solve directly inside a flat LU matrix:
/// solves `lu[row_off..row_off+m, col_off..col_off+m] * X = lu[row_off..row_off+m, x_col..x_col+n]`.
#[inline]
pub(crate) fn solve_unit_lower_panel_lu_in_place(
    lu: &mut [f64],
    stride: usize,
    row_off: usize,
    col_off: usize,
    x_col: usize,
    m: usize,
    n: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    if m >= 64 && n < 8 {
        let mut start = 0usize;
        while start < m {
            let end = m.min(start + 32);
            let block = end - start;
            solve_unit_lower_panel_lu_in_place(
                lu,
                stride,
                row_off + start,
                col_off + start,
                x_col,
                block,
                n,
            );
            if end < m {
                let split_row = row_off + end;
                let (top, bottom) = lu.split_at_mut(split_row * stride);
                let rows = m - end;
                let right = &top[(row_off + start) * stride + x_col..];
                // Update each row `i` in `0..rows`:
                // `bottom[i, x_col..x_col+n] -= bottom[i, col_off+start..col_off+end] * right[0..block, 0..n]`
                // `col_off + end <= x_col` holds for LU panels, so split_at_mut(x_col) separates them cleanly.
                let large = rows.saturating_mul(n).saturating_mul(block) >= 3072
                    && rows >= 8
                    && n >= 6;
                if large {
                    for i in 0..rows {
                        let row_slice = &mut bottom[i * stride..(i + 1) * stride];
                        let (left_part, target_part) = row_slice.split_at_mut(x_col);
                        let l_row = &left_part[col_off + start..col_off + end];
                        let t_row = &mut target_part[..n];
                        for k in 0..block {
                            let neg_l = -l_row[k];
                            let r_row = &right[k * stride..k * stride + n];
                            for j in 0..n {
                                t_row[j] = neg_l.mul_add(r_row[j], t_row[j]);
                            }
                        }
                    }
                } else {
                    // Since `m <= 64`, `rows <= 32` and `block <= 32`, `rows * block <= 1024`.
                    // Copy `left` into a tiny stack buffer (at most 32 * 32 = 1024 f64s) and reuse
                    // the exact strided Schur complement implementation.
                    let mut left_buf = [0.0_f64; 1024];
                    for i in 0..rows {
                        left_buf[i * block..(i + 1) * block].copy_from_slice(
                            &bottom[i * stride + col_off + start..i * stride + col_off + end],
                        );
                    }
                    schur_complement_update_strided_in_place(
                        &left_buf[..rows * block],
                        block,
                        right,
                        stride,
                        &mut bottom[x_col..],
                        stride,
                        rows,
                        block,
                        n,
                    );
                }
            }
            start += 32;
        }
        return;
    }

    if m >= 24 && n >= 8 {
        for k in 0..m {
            let k_row = row_off + k;
            for i in (k + 1)..m {
                let i_row = row_off + i;
                let neg_l = -lu[i_row * stride + (col_off + k)];
                let (head, tail) = lu.split_at_mut(i_row * stride);
                let x_k = &head[k_row * stride + x_col..k_row * stride + x_col + n];
                let x_i = &mut tail[x_col..x_col + n];
                for j in 0..n {
                    x_i[j] = neg_l.mul_add(x_k[j], x_i[j]);
                }
            }
        }
        return;
    }

    let mut start = 0usize;
    let prefix = m % 4;
    while start < m {
        let count = if start == 0 && prefix != 0 { prefix } else { 4 };
        let end = start + count;
        for i in start..end {
            let i_row = row_off + i;
            for j in 0..n {
                let mut sum = 0.0_f64;
                for k in 0..start {
                    sum = lu[i_row * stride + (col_off + k)]
                        .mul_add(lu[(row_off + k) * stride + (x_col + j)], sum);
                }
                lu[i_row * stride + (x_col + j)] -= sum;
            }
        }
        for j in 0..n {
            let col = x_col + j;
            if count == 2 {
                let r0 = row_off + start;
                let r1 = r0 + 1;
                lu[r1 * stride + col] -= lu[r1 * stride + (col_off + start)] * lu[r0 * stride + col];
            } else if count == 3 {
                let r0 = row_off + start;
                let r1 = r0 + 1;
                let r2 = r0 + 2;
                lu[r1 * stride + col] -= lu[r1 * stride + (col_off + start)] * lu[r0 * stride + col];
                let last = lu[r2 * stride + (col_off + start + 1)] * lu[r1 * stride + col];
                lu[r2 * stride + col] -=
                    lu[r2 * stride + (col_off + start)].mul_add(lu[r0 * stride + col], last);
            } else if count == 4 {
                for k in start..end {
                    let x_kj = lu[(row_off + k) * stride + col];
                    for i in (k + 1)..end {
                        let i_row = row_off + i;
                        lu[i_row * stride + col] = (-lu[i_row * stride + (col_off + k)])
                            .mul_add(x_kj, lu[i_row * stride + col]);
                    }
                }
            }
        }
        start = end;
    }
}

/// Solve `L * X = B` for a unit-lower triangular panel `lower` (`size × size`, `size <= 64`)
/// and right-hand side `rhs` (`size × width`), both stored in flat row-major order.
#[inline]
pub fn solve_unit_lower_panel_flat(
    lower: &[f64],
    rhs: &[f64],
    size: usize,
    width: usize,
) -> Result<Vec<f64>, NumericsError> {
    if size > 64 || lower.len() != size * size || rhs.len() != size * width {
        return Err(NumericsError::DimensionMismatch(
            "Unit-lower LU panels must be square, at most 64 rows, with matching RHS rows.",
        ));
    }
    if size == 0 {
        return Ok(Vec::new());
    }
    let mut x = rhs.to_vec();
    solve_unit_lower_panel_strided_in_place(lower, size, &mut x, width, size, width);
    Ok(x)
}

/// Solve `L * X = B` for a unit-lower triangular panel `lower` (`size × size`, `size <= 64`)
/// and right-hand side `rhs` (`size × width`) given as row slices.
#[inline]
pub fn solve_unit_lower_panel<L: AsRef<[f64]>, R: AsRef<[f64]>>(
    lower: &[L],
    rhs: &[R],
) -> Result<Vec<Vec<f64>>, NumericsError> {
    let size = lower.len();
    let width = rhs.first().map_or(0, |r| r.as_ref().len());
    if size > 64
        || rhs.len() != size
        || lower.iter().any(|row| row.as_ref().len() != size)
        || rhs.iter().any(|row| row.as_ref().len() != width)
    {
        return Err(NumericsError::DimensionMismatch(
            "Unit-lower LU panels must be square, at most 64 rows, with matching RHS rows.",
        ));
    }
    if size == 0 {
        return Ok(Vec::new());
    }
    let mut lower_flat = Vec::with_capacity(size * size);
    for row in lower {
        lower_flat.extend_from_slice(row.as_ref());
    }
    let mut rhs_flat = Vec::with_capacity(size * width);
    for row in rhs {
        rhs_flat.extend_from_slice(row.as_ref());
    }
    let solved = solve_unit_lower_panel_flat(&lower_flat, &rhs_flat, size, width)?;
    if width == 0 {
        return Ok(vec![Vec::new(); size]);
    }
    Ok(solved.chunks_exact(width).map(|c| c.to_vec()).collect())
}
