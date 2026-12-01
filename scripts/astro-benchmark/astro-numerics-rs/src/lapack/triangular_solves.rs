//! Single-RHS triangular solves adapted from LAPACK DGETRS.
//!
//! Ported from `apps/web/src/lib/numerics/lapack/lapack-triangular-solves.ts`
//! (LAPACK, BSD-3-Clause).

use crate::blas::packed_dot::packed_dot64;
use crate::lapack::panel_trsm::solve_unit_lower_panel_strided_in_place;

/// Solve unit-lower triangular system `L * y = input` on a flat row-major packed LU matrix.
#[inline]
pub fn solve_lower_vector_flat(lower: &[f64], size: usize, input: &[f64]) -> Vec<f64> {
    assert_eq!(input.len(), size);
    assert_eq!(lower.len(), size * size);
    let mut result = input.to_vec();
    if size == 0 {
        return result;
    }
    if size < 64 {
        solve_unit_lower_panel_strided_in_place(lower, size, &mut result, 1, size, 1);
        return result;
    }

    let mut start = 0usize;
    while start < size {
        let end = (start + 64).min(size);
        let count = end - start;
        if count > 32 && count < 64 {
            solve_unit_lower_panel_strided_in_place(
                &lower[start * size + start..],
                size,
                &mut result[start..start + 32],
                1,
                32,
                1,
            );
            let middle = start + 32;
            for row in middle..end {
                let l_row = &lower[row * size..];
                let mut sum = 0.0_f64;
                for k in start..middle {
                    sum = l_row[k].mul_add(result[k], sum);
                }
                result[row] -= sum;
            }
            solve_unit_lower_panel_strided_in_place(
                &lower[middle * size + middle..],
                size,
                &mut result[middle..end],
                1,
                count - 32,
                1,
            );
        } else {
            solve_unit_lower_panel_strided_in_place(
                &lower[start * size + start..],
                size,
                &mut result[start..end],
                1,
                count,
                1,
            );
        }
        let bulk = size - ((size - end) % 8);
        for row in end..size {
            if row < bulk {
                let l_row = &lower[row * size..];
                let mut acc = result[row];
                for k in start..end {
                    acc = (-l_row[k]).mul_add(result[k], acc);
                }
                result[row] = acc;
            } else {
                result[row] -= packed_dot64(
                    &lower[row * size + start..row * size + end],
                    &result[start..end],
                );
            }
        }
        start += 64;
    }

    result
}

/// Solve unit-lower triangular system `L * y = input` on a row-slice packed LU matrix.
#[inline]
pub fn solve_lower_vector<R: AsRef<[f64]>>(lower: &[R], input: &[f64]) -> Vec<f64> {
    let size = input.len();
    assert_eq!(lower.len(), size);
    let mut flat = Vec::with_capacity(size * size);
    for row in lower {
        assert_eq!(row.as_ref().len(), size);
        flat.extend_from_slice(row.as_ref());
    }
    solve_lower_vector_flat(&flat, size, input)
}

#[inline]
fn solve_upper_block_in_place(a: &[f64], stride: usize, offset: usize, x: &mut [f64]) {
    let n = x.len();
    assert!(n < 64, "Small upper kernel requires fewer than 64 rows.");
    if n == 0 {
        return;
    }
    let a_at = |r: usize, c: usize| a[(offset + r) * stride + (offset + c)];
    let prefix = n % 4;
    if prefix != 0 {
        x[n - 1] *= 1.0 / a_at(n - 1, n - 1);
        if prefix >= 2 {
            x[n - 2] = (x[n - 2] - a_at(n - 2, n - 1) * x[n - 1]) * (1.0 / a_at(n - 2, n - 2));
        }
        if prefix == 3 {
            x[n - 3] = (x[n - 3]
                - a_at(n - 3, n - 1).mul_add(x[n - 1], a_at(n - 3, n - 2) * x[n - 2]))
                * (1.0 / a_at(n - 3, n - 3));
        }
    }
    let mut end = n - prefix;
    while end > 0 {
        let start = end - 4;
        for row in start..end {
            let mut sum = 0.0_f64;
            for col in end..n {
                sum = a_at(row, col).mul_add(x[col], sum);
            }
            x[row] -= sum;
        }
        for row in (start..end).rev() {
            for col in ((row + 1)..end).rev() {
                x[row] = (-a_at(row, col)).mul_add(x[col], x[row]);
            }
            x[row] *= 1.0 / a_at(row, row);
        }
        end = start;
    }
}

#[inline]
fn eight_seed(a: &[f64], x: &[f64], initial: f64) -> f64 {
    let mut s = [0.0_f64; 8];
    s[0] = initial;
    for (k, (&av, &xv)) in a.iter().zip(x.iter()).enumerate() {
        let lane = k & 7;
        s[lane] = (-av).mul_add(xv, s[lane]);
    }
    let a0 = s[0] + s[4];
    let a1 = s[1] + s[5];
    let a2 = s[2] + s[6];
    let a3 = s[3] + s[7];
    (a0 + a2) + (a1 + a3)
}

/// Solve upper triangular system `U * x = rhs` on a flat row-major packed LU matrix.
#[inline]
pub fn solve_upper_vector_flat(a: &[f64], size: usize, rhs: &[f64]) -> Vec<f64> {
    assert_eq!(rhs.len(), size);
    assert_eq!(a.len(), size * size);
    let n = size;
    let mut result = rhs.to_vec();
    if n < 64 {
        solve_upper_block_in_place(a, size, 0, &mut result);
        return result;
    }

    let tail = n % 8;
    let remainder = n % 64;
    let mut end = n;
    while end >= 64 {
        let start = end - 64;
        let mid = end - 32;
        solve_upper_block_in_place(a, size, mid, &mut result[mid..end]);
        for row in start..mid {
            result[row] = eight_seed(
                &a[row * size + mid..row * size + end],
                &result[mid..end],
                result[row],
            );
        }
        solve_upper_block_in_place(a, size, start, &mut result[start..mid]);
        for row in 0..start {
            let weights = &a[row * size + start..row * size + end];
            if row >= remainder - tail && row < remainder {
                result[row] -= packed_dot64(weights, &result[start..end]);
            } else {
                let mut acc = result[row];
                let solved = &result[start..end];
                for k in 0..64 {
                    acc = (-weights[k]).mul_add(solved[k], acc);
                }
                result[row] = acc;
            }
        }
        end = start;
    }

    if end > 32 {
        let split = end - 32;
        solve_upper_block_in_place(a, size, split, &mut result[split..end]);
        for row in 0..split {
            let weights = &a[row * size + split..row * size + end];
            let solved = &result[split..end];
            let mut dot = 0.0_f64;
            for k in 0..32 {
                dot = weights[k].mul_add(solved[k], dot);
            }
            result[row] -= dot;
        }
        end = split;
    }

    if end > 0 {
        solve_upper_block_in_place(a, size, 0, &mut result[..end]);
    }

    result
}

/// Solve upper triangular system `U * x = rhs` on a row-slice packed LU matrix.
#[inline]
pub fn solve_upper_vector<R: AsRef<[f64]>>(a: &[R], rhs: &[f64]) -> Vec<f64> {
    let size = rhs.len();
    assert_eq!(a.len(), size);
    let mut flat = Vec::with_capacity(size * size);
    for row in a {
        assert_eq!(row.as_ref().len(), size);
        flat.extend_from_slice(row.as_ref());
    }
    solve_upper_vector_flat(&flat, size, rhs)
}
