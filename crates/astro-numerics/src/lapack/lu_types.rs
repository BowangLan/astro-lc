//! Library-owned packed LU contract, using LAPACK's zero-based pivot indices.
//!
//! Ported from `apps/web/src/lib/numerics/lapack/lapack-lu-types.ts`.

/// Packed LU factorization of a square matrix (`size × size`), stored in flat row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct LuFactorization {
    /// Dimension of the square matrix.
    pub size: usize,
    /// Flat row-major packed LU factors (`size * size`): unit-diagonal `L` strictly
    /// below the diagonal, and `U` on and above the diagonal.
    pub lu: Vec<f64>,
    /// Sequential row swaps: at step `i`, exchange rows `i` and `pivots[i]`.
    pub pivots: Vec<usize>,
    /// Zero on success; otherwise the one-based index of the first zero pivot.
    pub info: usize,
}

impl LuFactorization {
    /// Read element `(row, col)` of the packed LU matrix.
    #[inline(always)]
    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.lu[row * self.size + col]
    }

    /// Borrow row `row` of the packed LU matrix.
    #[inline(always)]
    pub fn row(&self, row: usize) -> &[f64] {
        &self.lu[row * self.size..(row + 1) * self.size]
    }
}
