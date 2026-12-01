//! Dense LU factorization adapted from LAPACK's blocked DGETRF and recursive DGETRF2.
//!
//! Ported from `apps/web/src/lib/numerics/lapack/lapack-lu-factorization.ts`
//! (LAPACK, BSD-3-Clause).

use crate::blas::schur_complement::schur_complement_update_lu_in_place;
use crate::error::NumericsError;
use crate::lapack::lu_types::LuFactorization;
use crate::lapack::panel_trsm::solve_unit_lower_panel_lu_in_place;

#[inline]
fn triangular(lu: &mut [f64], size: usize, start: usize, end: usize, last: usize) {
    if end >= last {
        return;
    }
    solve_unit_lower_panel_lu_in_place(lu, size, start, start, end, end - start, last - end);
}

#[inline]
fn update(lu: &mut [f64], size: usize, start: usize, middle: usize, end: usize) {
    if middle >= size || middle >= end {
        return;
    }
    schur_complement_update_lu_in_place(lu, size, start, middle, end);
}

fn recurse(
    lu: &mut [f64],
    pivots: &mut [usize],
    info: &mut usize,
    size: usize,
    start: usize,
    end: usize,
) {
    if end - start == 1 {
        let col = start;
        let mut pivot = col;
        let mut pivot_abs = lu[col * size + col].abs();
        for row in (col + 1)..size {
            let v = lu[row * size + col].abs();
            if v > pivot_abs {
                pivot = row;
                pivot_abs = v;
            }
        }
        pivots[col] = pivot;
        if pivot != col {
            let (top, bottom) = lu.split_at_mut(pivot * size);
            top[col * size..(col + 1) * size].swap_with_slice(&mut bottom[..size]);
        }
        let diagonal = lu[col * size + col];
        if diagonal == 0.0 {
            if *info == 0 {
                *info = col + 1;
            }
        } else if diagonal.abs() >= f64::MIN_POSITIVE {
            // `f64::MIN_POSITIVE` is exactly `2^-1022` in IEEE-754 binary64.
            let inverse = 1.0 / diagonal;
            for row in (col + 1)..size {
                lu[row * size + col] *= inverse;
            }
        } else {
            for row in (col + 1)..size {
                lu[row * size + col] /= diagonal;
            }
        }
        return;
    }
    let middle = start + (end - start) / 2;
    recurse(lu, pivots, info, size, start, middle);
    triangular(lu, size, start, middle, end);
    update(lu, size, start, middle, end);
    recurse(lu, pivots, info, size, middle, end);
}

/// Pivoted LU factorization of a square flat row-major matrix (`size × size`).
///
/// The input slice is never mutated.
#[inline]
pub fn factor_lu_flat(matrix: &[f64], size: usize) -> Result<LuFactorization, NumericsError> {
    if matrix.len() != size.saturating_mul(size) {
        return Err(NumericsError::DimensionMismatch(
            "LU factorization requires a square matrix.",
        ));
    }
    let mut lu = matrix.to_vec();
    let mut pivots = vec![0usize; size];
    let mut info = 0usize;

    let mut start = 0usize;
    while start < size {
        let end = size.min(start + 64);
        recurse(&mut lu, &mut pivots, &mut info, size, start, end);
        triangular(&mut lu, size, start, end, size);
        update(&mut lu, size, start, end, size);
        start += 64;
    }

    Ok(LuFactorization {
        size,
        lu,
        pivots,
        info,
    })
}

/// Pivoted LU factorization of a square logical row-major matrix (`matrix[row][col]`).
///
/// The input is never mutated.
#[inline]
pub fn factor_lu<R: AsRef<[f64]>>(matrix: &[R]) -> Result<LuFactorization, NumericsError> {
    let size = matrix.len();
    if matrix.iter().any(|row| row.as_ref().len() != size) {
        return Err(NumericsError::DimensionMismatch(
            "LU factorization requires a square matrix.",
        ));
    }
    let mut flat = Vec::with_capacity(size * size);
    for row in matrix {
        flat.extend_from_slice(row.as_ref());
    }
    factor_lu_flat(&flat, size)
}
