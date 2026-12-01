use std::fmt;

/// Error returned by dense BLAS/LAPACK routines on invalid shapes or singular systems.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NumericsError {
    DimensionMismatch(&'static str),
    SingularMatrix { pivot: usize },
}

impl fmt::Display for NumericsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NumericsError::DimensionMismatch(msg) => write!(f, "{msg}"),
            NumericsError::SingularMatrix { pivot } => {
                write!(f, "Singular matrix (zero pivot {pivot}).")
            }
        }
    }
}

impl std::error::Error for NumericsError {}
