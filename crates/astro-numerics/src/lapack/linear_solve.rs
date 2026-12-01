//! Dense real single-RHS linear solver adapted from LAPACK DGESV/DGETRS.
//!
//! Ported from `apps/web/src/lib/numerics/lapack/lapack-linear-solve.ts`
//! (LAPACK, BSD-3-Clause).

use crate::error::NumericsError;
use crate::lapack::lu_factorization::{factor_lu, factor_lu_flat};
use crate::lapack::lu_types::LuFactorization;
use crate::lapack::triangular_solves::{solve_lower_vector_flat, solve_upper_vector_flat};

/// Solve `A * x = target` with already-computed packed LU factors, without mutating either input.
#[inline]
pub fn solve_lu_factors(
    factor: &LuFactorization,
    target: &[f64],
) -> Result<Vec<f64>, NumericsError> {
    let size = factor.size;
    if target.len() != size
        || factor.pivots.len() != size
        || factor.lu.len() != size.saturating_mul(size)
    {
        return Err(NumericsError::DimensionMismatch(
            "LU factors and target dimensions must agree.",
        ));
    }
    if factor.info != 0 {
        return Err(NumericsError::SingularMatrix { pivot: factor.info });
    }
    if size == 0 {
        return Ok(Vec::new());
    }
    let mut permuted = target.to_vec();
    for row in 0..size {
        let pivot = factor.pivots[row];
        permuted.swap(row, pivot);
    }
    let y = solve_lower_vector_flat(&factor.lu, size, &permuted);
    Ok(solve_upper_vector_flat(&factor.lu, size, &y))
}

/// Pivoted binary64 solve of a square flat row-major matrix (`size × size`) and one target vector.
#[inline]
pub fn solve_dense_linear_system_flat(
    matrix: &[f64],
    target: &[f64],
) -> Result<Vec<f64>, NumericsError> {
    let size = target.len();
    if matrix.len() != size.saturating_mul(size) {
        return Err(NumericsError::DimensionMismatch(
            "Matrix and target dimensions must agree.",
        ));
    }
    let factor = factor_lu_flat(matrix, size)?;
    solve_lu_factors(&factor, target)
}

/// Pivoted binary64 solve of a square logical row-major matrix (`matrix[row][col]`) and one target vector.
#[inline]
pub fn solve_dense_linear_system<R: AsRef<[f64]>>(
    matrix: &[R],
    target: &[f64],
) -> Result<Vec<f64>, NumericsError> {
    if matrix.len() != target.len() {
        return Err(NumericsError::DimensionMismatch(
            "Matrix and target dimensions must agree.",
        ));
    }
    let factor = factor_lu(matrix)?;
    solve_lu_factors(&factor, target)
}
