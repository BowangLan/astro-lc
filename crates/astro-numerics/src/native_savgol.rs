//! Optional float64 Savitzky–Golay filtering through public macOS Accelerate.
//!
//! Adapted from SciPy 1.18.1 (BSD-3-Clause), pinned to:
//! https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/signal/_savitzky_golay.py
//! https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/signal/_polyutils.py
//! https://github.com/scipy/scipy/blob/e4e854eaa8f18d807cd3496028e257e36caa93cc/scipy/ndimage/src/ni_filters.c
//! License notices: ../SCIPY-LICENSE and ../SCIPY-NDIMAGE-LICENSE.
//!
//! SciPy's pinned build uses NEWLAPACK **LP64** DGELSD, separately from NumPy's
//! ILP64 routines in `native_accelerate`. No Python or venv library is loaded.

#[cfg(not(target_os = "macos"))]
compile_error!("native-accelerate Savitzky–Golay filtering requires macOS Accelerate");

use std::ffi::c_int;

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    #[link_name = "dgelsd$NEWLAPACK"]
    fn dgelsd(
        m: *const c_int,
        n: *const c_int,
        nrhs: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        b: *mut f64,
        ldb: *const c_int,
        s: *mut f64,
        rcond: *const f64,
        rank: *mut c_int,
        work: *mut f64,
        lwork: *const c_int,
        iwork: *mut c_int,
        info: *mut c_int,
    );
}

/// A bounded one-RHS DGELSD solve with column-major input. SG matrices have at
/// most six polynomial coefficients, so the divide-and-conquer problem is small
/// even for the longest supported window. Query both floating/integer workspace
/// sizes instead of relying on a particular LAPACK implementation's block sizes.
fn least_squares(
    matrix: &[f64],
    rows: usize,
    cols: usize,
    rhs: &[f64],
    rcond: f64,
) -> Result<Vec<f64>, String> {
    if rows == 0
        || cols == 0
        || rows.max(cols) > 1001
        || rows.min(cols) > 6
        || rows.checked_mul(cols) != Some(matrix.len())
        || rhs.len() != rows
        || matrix.iter().chain(rhs).any(|v| !v.is_finite())
        || !rcond.is_finite()
        || rcond <= 0.0
    {
        return Err("Native SG least squares requires finite aligned bounded inputs.".into());
    }
    let (m, n, ldb) = (rows as c_int, cols as c_int, rows.max(cols) as c_int);
    let mut a = matrix.to_vec();
    let mut b = vec![0.0; ldb as usize];
    b[..rows].copy_from_slice(rhs);
    let mut singular = vec![0.0; rows.min(cols)];
    let (mut rank, mut info) = (0, 0);
    let mut query = [0.0];
    let mut integer_query = [0];
    // SAFETY: A is m*n column-major, B has max(m,n) elements, S has min(m,n).
    // The public LP64 query contract writes only WORK[0] and IWORK[0]. Shapes
    // above fit c_int and all mutable buffers are owned and disjoint.
    unsafe {
        dgelsd(
            &m,
            &n,
            &1,
            a.as_mut_ptr(),
            &m,
            b.as_mut_ptr(),
            &ldb,
            singular.as_mut_ptr(),
            &rcond,
            &mut rank,
            query.as_mut_ptr(),
            &-1,
            integer_query.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0
        || !query[0].is_finite()
        || !(1.0..=1_000_000.0).contains(&query[0])
        || !(1..=1_000_000).contains(&integer_query[0])
    {
        return Err(format!(
            "Native SG DGELSD workspace query failed (info={info})."
        ));
    }
    let length = query[0].ceil() as c_int;
    let mut work = vec![0.0; length as usize];
    let mut integers = vec![0; integer_query[0] as usize];
    // SAFETY: Owned input/output buffers retain the validated dimensions. WORK
    // and IWORK have the capacities returned by the preceding LAPACK query.
    unsafe {
        dgelsd(
            &m,
            &n,
            &1,
            a.as_mut_ptr(),
            &m,
            b.as_mut_ptr(),
            &ldb,
            singular.as_mut_ptr(),
            &rcond,
            &mut rank,
            work.as_mut_ptr(),
            &length,
            integers.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 || b[..cols].iter().any(|v| !v.is_finite()) {
        return Err(format!("Native SG DGELSD solve failed (info={info})."));
    }
    b.truncate(cols);
    Ok(b)
}

/// Reusable default-mode SG operator for the Studio window/order domain.
/// Coefficients and the scaled edge design matrix are reused across segments.
pub struct SavgolFilter {
    window: usize,
    order: usize,
    coefficients: Vec<f64>,
    edge_matrix: Vec<f64>,
    edge_scale: Vec<f64>,
    symmetry: i8,
}

impl SavgolFilter {
    pub fn new(window: usize, order: usize) -> Result<Self, String> {
        if !(3..=1001).contains(&window) || window % 2 != 1 || order >= window || order > 5 {
            return Err(
                "Native SG requires an odd window in 3..=1001 and order in 0..=5 below the window."
                    .into(),
            );
        }
        let count = order + 1;
        let half = window / 2;
        let mut matrix = vec![0.0; count * window];
        for j in 0..window {
            let x = half as f64 - j as f64;
            for i in 0..count {
                matrix[j * count + i] = x.powf(i as f64);
            }
        }
        let mut rhs = vec![0.0; count];
        rhs[0] = 1.0;
        let coefficients = least_squares(&matrix, count, window, &rhs, f64::EPSILON)?;
        let symmetric = (1..=half)
            .all(|j| (coefficients[half + j] - coefficients[half - j]).abs() <= f64::EPSILON);
        let antisymmetric = (1..=half)
            .all(|j| (coefficients[half + j] + coefficients[half - j]).abs() <= f64::EPSILON);
        let symmetry = if symmetric {
            1
        } else if antisymmetric {
            -1
        } else {
            0
        };
        let mut edge_matrix = vec![0.0; window * count];
        let mut edge_scale = vec![0.0; count];
        for j in 0..count {
            // np.sum(lhs * lhs, axis=0) reduces this C-order matrix's strided
            // columns in sample order; it does not use contiguous pairwise sum.
            let mut sum = 0.0;
            for i in 0..window {
                let v = (i as f64).powf((order - j) as f64);
                edge_matrix[j * window + i] = v;
                sum += v * v;
            }
            edge_scale[j] = sum.sqrt();
            for i in 0..window {
                edge_matrix[j * window + i] /= edge_scale[j];
            }
        }
        Ok(Self {
            window,
            order,
            coefficients,
            edge_matrix,
            edge_scale,
            symmetry,
        })
    }

    /// Apply scipy.signal.savgol_filter's default `mode="interp"` contract.
    /// `scratch` has the same interface as the portable provider's operator.
    pub fn apply_segment(
        &self,
        y: &[f64],
        out: &mut [f64],
        _scratch: &mut Vec<f64>,
    ) -> Result<(), String> {
        if y.len() < self.window || out.len() != y.len() || y.iter().any(|v| !v.is_finite()) {
            return Err(
                "Native SG filtering requires aligned finite input at least one window long."
                    .into(),
            );
        }
        let half = self.window / 2;
        for i in half..y.len() - half {
            let mut value = y[i] * self.coefficients[half];
            if self.symmetry != 0 {
                for j in (1..=half).rev() {
                    let pair = if self.symmetry > 0 {
                        y[i - j] + y[i + j]
                    } else {
                        y[i - j] - y[i + j]
                    };
                    value = pair.mul_add(self.coefficients[half + j], value);
                }
            } else {
                value = y[i + half] * self.coefficients[0];
                for j in 0..self.window - 1 {
                    value = y[i + j - half].mul_add(self.coefficients[self.window - 1 - j], value);
                }
            }
            out[i] = value;
        }
        for right in [false, true] {
            let base = if right { y.len() - self.window } else { 0 };
            let mut polynomial = least_squares(
                &self.edge_matrix,
                self.window,
                self.order + 1,
                &y[base..base + self.window],
                self.window as f64 * f64::EPSILON,
            )?;
            for (value, scale) in polynomial.iter_mut().zip(&self.edge_scale) {
                *value /= scale;
            }
            let positions = if right {
                half + 1..self.window
            } else {
                0..half
            };
            for j in positions {
                let mut value = 0.0;
                for &coefficient in &polynomial {
                    // NumPy polyval evaluates separate multiply/add ufuncs.
                    value = value * j as f64 + coefficient;
                }
                out[base + j] = value;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_shapes_before_lapack() {
        for (window, order) in [(0, 0), (2, 0), (4, 2), (1003, 2), (3, 3), (7, 6)] {
            assert!(SavgolFilter::new(window, order).is_err());
        }
        assert!(least_squares(&[1.0], 1, 2, &[1.0], f64::EPSILON).is_err());
        assert!(least_squares(&[f64::NAN], 1, 1, &[1.0], f64::EPSILON).is_err());
        let filter = SavgolFilter::new(3, 2).unwrap();
        assert!(filter
            .apply_segment(&[1., 2.], &mut [0.; 2], &mut Vec::new())
            .is_err());
        assert!(filter
            .apply_segment(&[1., f64::NAN, 3.], &mut [0.; 3], &mut Vec::new())
            .is_err());
        assert!(filter
            .apply_segment(&[1., 2., 3.], &mut [0.; 2], &mut Vec::new())
            .is_err());
    }

    #[test]
    fn preserves_polynomial_orientation_and_edges() {
        let input: Vec<f64> = (0..73)
            .map(|i| 2.0 + 0.25 * i as f64 + 0.01 * (i * i) as f64)
            .collect();
        let mut output = vec![0.; input.len()];
        for window in [3, 5, 31, 71] {
            let filter = SavgolFilter::new(window, 2).unwrap();
            filter
                .apply_segment(&input, &mut output, &mut Vec::new())
                .unwrap();
            for (&actual, &expected) in output.iter().zip(&input) {
                assert!((actual - expected).abs() <= 1e-10 * expected.abs());
            }
        }
    }
}
