//! Shared IEEE-754 FMA, BLAS, LAPACK, and pairwise summation numerics matching
//! ARM64 Lightkurve / NumPy / Accelerate / OpenBLAS bit-for-bit (0 ULP).

pub mod blas;
pub mod error;
pub mod ieee754;
pub mod lapack;
#[cfg(feature = "native-accelerate")]
pub mod native_accelerate;
#[cfg(feature = "native-accelerate")]
pub mod native_savgol;
pub mod numpy_random;
pub mod summation;

pub use blas::{
    multiply_dense_column_major, multiply_dense_column_major_flat,
    multiply_dense_column_major_flat_into, multiply_dense_column_major_into,
    multiply_dense_matrices, multiply_dense_matrices_flat, multiply_dense_matrices_flat_into,
    multiply_dense_row_major, multiply_dense_row_major_flat_cols,
    multiply_dense_row_major_flat_cols_into, multiply_dense_row_major_flat_rows,
    multiply_dense_row_major_flat_rows_into, multiply_dense_row_major_into,
    multiply_fortran_matrices, multiply_fortran_matrices_flat, multiply_fortran_matrices_flat_into,
    packed_dot64, packed_dot64_arr, schur_complement_update, schur_complement_update_flat,
};
pub use error::NumericsError;
pub use ieee754::{fma, fused_multiply_add};
pub use lapack::{
    factor_lu, factor_lu_flat, solve_dense_linear_system, solve_dense_linear_system_flat,
    solve_lower_vector, solve_lower_vector_flat, solve_lu_factors, solve_unit_lower_panel,
    solve_unit_lower_panel_flat, solve_upper_vector, solve_upper_vector_flat, LuFactorization,
};
pub use summation::{pairwise_sum, pairwise_sum_f32, pairwise_sum_f32_rounded};
