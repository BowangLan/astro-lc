//! Dense BLAS kernels matching ARM64 Accelerate / NumPy / OpenBLAS bit-for-bit.

pub mod column_major;
pub mod dense_gemm;
pub mod fortran_gemm;
pub mod packed_dot;
pub mod row_major;
pub mod schur_complement;

pub use column_major::{
    multiply_dense_column_major, multiply_dense_column_major_flat,
    multiply_dense_column_major_flat_into, multiply_dense_column_major_into,
};
pub use dense_gemm::{
    multiply_dense_matrices, multiply_dense_matrices_flat, multiply_dense_matrices_flat_into,
};
pub use fortran_gemm::{
    multiply_fortran_matrices, multiply_fortran_matrices_flat,
    multiply_fortran_matrices_flat_into,
};
pub use packed_dot::{packed_dot64, packed_dot64_arr};
pub use row_major::{
    multiply_dense_row_major, multiply_dense_row_major_flat_cols,
    multiply_dense_row_major_flat_cols_into, multiply_dense_row_major_flat_rows,
    multiply_dense_row_major_flat_rows_into, multiply_dense_row_major_into,
};
pub use schur_complement::{schur_complement_update, schur_complement_update_flat};
