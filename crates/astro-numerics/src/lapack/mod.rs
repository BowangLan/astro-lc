//! Dense LU factorization, triangular solves, and linear system solver adapted from LAPACK.

pub mod linear_solve;
pub mod lu_factorization;
pub mod lu_types;
pub mod panel_trsm;
pub mod triangular_solves;

pub use linear_solve::{solve_dense_linear_system, solve_dense_linear_system_flat, solve_lu_factors};
pub use lu_factorization::{factor_lu, factor_lu_flat};
pub use lu_types::LuFactorization;
pub use panel_trsm::{solve_unit_lower_panel, solve_unit_lower_panel_flat};
pub use triangular_solves::{
    solve_lower_vector, solve_lower_vector_flat, solve_upper_vector, solve_upper_vector_flat,
};
