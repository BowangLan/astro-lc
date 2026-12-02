//! Optional native macOS numerical backend. No Python or reference-output calls.
//!
//! This explicitly selects Apple's public Accelerate NEWLAPACK ILP64 ABI, the
//! numerical backend reported by the pinned NumPy reference build. Unlike the
//! portable kernels, it is not available to WebAssembly. LAPACK algorithm/API:
//! https://www.netlib.org/lapack/explore-html/d1/d7f/group__gesdd.html
//! https://www.netlib.org/lapack/explore-html/d8/da6/group__gesv.html

#[cfg(not(target_os = "macos"))]
compile_error!("native-accelerate requires macOS and its system Accelerate framework");

use std::ffi::{c_char, c_int};

pub const BACKEND_ID: &str = "apple-accelerate-newlapack-ilp64";

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    #[link_name = "dgesv$NEWLAPACK$ILP64"]
    fn dgesv(
        n: *const i64,
        nrhs: *const i64,
        a: *mut f64,
        lda: *const i64,
        ipiv: *mut i64,
        b: *mut f64,
        ldb: *const i64,
        info: *mut i64,
    );
    #[link_name = "dgesdd$NEWLAPACK$ILP64"]
    fn dgesdd(
        jobz: *const c_char,
        m: *const i64,
        n: *const i64,
        a: *mut f64,
        lda: *const i64,
        s: *mut f64,
        u: *mut f64,
        ldu: *const i64,
        vt: *mut f64,
        ldvt: *const i64,
        work: *mut f64,
        lwork: *const i64,
        iwork: *mut i64,
        info: *mut i64,
    );
    #[link_name = "dgeqrf$NEWLAPACK$ILP64"]
    fn dgeqrf(
        m: *const i64,
        n: *const i64,
        a: *mut f64,
        lda: *const i64,
        tau: *mut f64,
        work: *mut f64,
        lwork: *const i64,
        info: *mut i64,
    );
    #[link_name = "dorgqr$NEWLAPACK$ILP64"]
    fn dorgqr(
        m: *const i64,
        n: *const i64,
        k: *const i64,
        a: *mut f64,
        lda: *const i64,
        tau: *const f64,
        work: *mut f64,
        lwork: *const i64,
        info: *mut i64,
    );
    #[link_name = "cblas_dgemv$NEWLAPACK$ILP64"]
    fn dgemv(
        layout: c_int,
        transpose: c_int,
        m: i64,
        n: i64,
        alpha: f64,
        a: *const f64,
        lda: i64,
        x: *const f64,
        incx: i64,
        beta: f64,
        y: *mut f64,
        incy: i64,
    );
    #[link_name = "cblas_ddot$NEWLAPACK$ILP64"]
    fn ddot(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64;
    #[link_name = "cblas_dsyrk$NEWLAPACK$ILP64"]
    fn dsyrk(
        layout: c_int,
        uplo: c_int,
        transpose: c_int,
        n: i64,
        k: i64,
        alpha: f64,
        a: *const f64,
        lda: i64,
        beta: f64,
        c: *mut f64,
        ldc: i64,
    );

}

/// Dot product through the same public BLAS ABI as the pinned NumPy build.
/// Empty vectors have dot product zero; nonfinite or misaligned inputs are rejected.
pub fn dot(left: &[f64], right: &[f64]) -> Result<f64, String> {
    if left.len() != right.len()
        || left.len() > i64::MAX as usize
        || left.iter().chain(right).any(|value| !value.is_finite())
    {
        return Err("Native dot requires aligned finite vectors.".into());
    }
    if left.is_empty() {
        return Ok(0.0);
    }
    // SAFETY: Both finite input slices contain n elements, strides are one,
    // and n is checked to fit the selected ILP64 integer ABI.
    Ok(unsafe { ddot(left.len() as i64, left.as_ptr(), 1, right.as_ptr(), 1) })
}

fn dimension(n: usize) -> Result<i64, String> {
    if n == 0 || n > 2048 {
        return Err("Native LAPACK dimension must be in 1..=2048.".into());
    }
    Ok(n as i64)
}

/// Invert a finite square row-major matrix using one multi-RHS DGESV call,
/// matching NumPy's inv implementation. Return row-major storage.
pub fn inverse(matrix: &[f64], n: usize) -> Result<Vec<f64>, String> {
    let ni = dimension(n)?;
    if matrix.len() != n * n || matrix.iter().any(|x| !x.is_finite()) {
        return Err("Native inverse requires a finite aligned square matrix.".into());
    }
    let mut a = vec![0.; n * n];
    let mut b = vec![0.; n * n];
    for i in 0..n {
        b[i * n + i] = 1.;
        for j in 0..n {
            a[j * n + i] = matrix[i * n + j];
        }
    }
    let mut pivots = vec![0i64; n];
    let mut info = 0;
    // SAFETY: Every array has the documented n*n/n capacity, and all leading
    // dimensions and the integer ABI are validated above.
    unsafe {
        dgesv(
            &ni,
            &ni,
            a.as_mut_ptr(),
            &ni,
            pivots.as_mut_ptr(),
            b.as_mut_ptr(),
            &ni,
            &mut info,
        );
    }
    if info != 0 {
        return Err(format!("Native DGESV inverse failed (info={info})."));
    }
    let mut out = vec![0.; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = b[j * n + i];
        }
    }
    Ok(out)
}

/// Singular values and full row-major V^T of a finite square matrix. DGESDD's
/// divide-and-conquer vectors are required for reproducible seeded Gaussian draws.
pub fn square_svd(matrix: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let ni = dimension(n)?;
    if matrix.len() != n * n || matrix.iter().any(|x| !x.is_finite()) {
        return Err("Native SVD requires a finite aligned square matrix.".into());
    }
    let mut a = vec![0.; n * n];
    for i in 0..n {
        for j in 0..n {
            a[j * n + i] = matrix[i * n + j];
        }
    }
    let mut singular = vec![0.; n];
    let mut u = vec![0.; n * n];
    let mut vt = vec![0.; n * n];
    let mut integers = vec![0i64; 8 * n];
    let mut query = [0.];
    let mut info = 0;
    let job = b'A' as c_char;
    let query_len = -1i64;
    // SAFETY: Workspace query uses a one-element WORK array as required by LAPACK.
    unsafe {
        dgesdd(
            &job,
            &ni,
            &ni,
            a.as_mut_ptr(),
            &ni,
            singular.as_mut_ptr(),
            u.as_mut_ptr(),
            &ni,
            vt.as_mut_ptr(),
            &ni,
            query.as_mut_ptr(),
            &query_len,
            integers.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 || !query[0].is_finite() || query[0] < 1. || query[0] > 100_000_000. {
        return Err(format!(
            "Native DGESDD workspace query failed (info={info})."
        ));
    }
    let length = query[0].ceil() as i64;
    let mut work = vec![0.; length as usize];
    // SAFETY: WORK has the queried capacity; U/VT/A have n*n elements and IWORK
    // has 8*n elements, and all leading dimensions use the same validated n.
    unsafe {
        dgesdd(
            &job,
            &ni,
            &ni,
            a.as_mut_ptr(),
            &ni,
            singular.as_mut_ptr(),
            u.as_mut_ptr(),
            &ni,
            vt.as_mut_ptr(),
            &ni,
            work.as_mut_ptr(),
            &length,
            integers.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 {
        return Err(format!("Native DGESDD failed (info={info})."));
    }
    let mut out = vec![0.; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = vt[j * n + i];
        }
    }
    Ok((singular, out))
}

/// Economy SVD for bounded rectangular matrices, returning row-major U/S/V^T.
/// This is used only where the portable reference-arithmetic SVD has no coverage.
pub fn thin_svd(
    matrix: &[f64],
    rows: usize,
    cols: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    if rows == 0
        || cols == 0
        || rows.min(cols) > 2048
        || rows
            .checked_mul(cols)
            .is_none_or(|size| size > 8_000_000 || size != matrix.len())
        || matrix.iter().any(|v| !v.is_finite())
    {
        return Err("Native thin SVD requires finite bounded rectangular input.".into());
    }
    let (m, n, k) = (rows as i64, cols as i64, rows.min(cols));
    let ki = k as i64;
    let mut a = vec![0.; matrix.len()];
    for i in 0..rows {
        for j in 0..cols {
            a[j * rows + i] = matrix[i * cols + j];
        }
    }
    let mut values = vec![0.; k];
    let mut left = vec![0.; rows * k];
    let mut right = vec![0.; k * cols];
    let mut integers = vec![0i64; 8 * k];
    let mut query = [0.];
    let mut info = 0;
    let job = b'S' as c_char;
    // SAFETY: All matrices use their documented Fortran leading dimensions and
    // capacities. The query uses one WORK element and a validated ILP64 ABI.
    unsafe {
        dgesdd(
            &job,
            &m,
            &n,
            a.as_mut_ptr(),
            &m,
            values.as_mut_ptr(),
            left.as_mut_ptr(),
            &m,
            right.as_mut_ptr(),
            &ki,
            query.as_mut_ptr(),
            &-1,
            integers.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 || !query[0].is_finite() || !(1. ..=100_000_000.).contains(&query[0]) {
        return Err(format!(
            "Native economy SVD workspace query failed (info={info})."
        ));
    }
    let length = query[0].ceil() as i64;
    let mut work = vec![0.; length as usize];
    // SAFETY: WORK has exactly the queried capacity; other matrices remain owned
    // and aligned, and their dimensions have not changed since the query.
    unsafe {
        dgesdd(
            &job,
            &m,
            &n,
            a.as_mut_ptr(),
            &m,
            values.as_mut_ptr(),
            left.as_mut_ptr(),
            &m,
            right.as_mut_ptr(),
            &ki,
            work.as_mut_ptr(),
            &length,
            integers.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 {
        return Err(format!("Native economy SVD failed (info={info})."));
    }
    let mut u = vec![0.; rows * k];
    let mut vt = vec![0.; k * cols];
    for i in 0..rows {
        for j in 0..k {
            u[i * k + j] = left[j * rows + i];
        }
    }
    for i in 0..k {
        for j in 0..cols {
            vt[i * cols + j] = right[j * k + i];
        }
    }
    Ok((u, values, vt))
}

/// Economic Q of a tall matrix via DGEQRF/DORGQR; no full rows*rows allocation.
pub fn orthogonal_q(matrix: &[f64], rows: usize, cols: usize) -> Result<Vec<f64>, String> {
    if cols == 0
        || cols > rows
        || cols > 2048
        || rows
            .checked_mul(cols)
            .is_none_or(|size| size > 8_000_000 || size != matrix.len())
        || matrix.iter().any(|v| !v.is_finite())
    {
        return Err("Native QR requires finite bounded tall input.".into());
    }
    let (m, n) = (rows as i64, cols as i64);
    let mut a = vec![0.; matrix.len()];
    for i in 0..rows {
        for j in 0..cols {
            a[j * rows + i] = matrix[i * cols + j];
        }
    }
    let mut tau = vec![0.; cols];
    let mut query = [0.];
    let mut info = 0;
    // SAFETY: Finite, owned m*n column-major matrix with m>=n, n tau elements,
    // and a single WORK element for the documented query mode.
    unsafe {
        dgeqrf(
            &m,
            &n,
            a.as_mut_ptr(),
            &m,
            tau.as_mut_ptr(),
            query.as_mut_ptr(),
            &-1,
            &mut info,
        );
    }
    if info != 0 || !query[0].is_finite() || !(1. ..=100_000_000.).contains(&query[0]) {
        return Err(format!("Native QR workspace query failed (info={info})."));
    }
    let length = query[0].ceil() as i64;
    let mut work = vec![0.; length as usize];
    // SAFETY: WORK uses the queried capacity and A/TAU retain their dimensions.
    unsafe {
        dgeqrf(
            &m,
            &n,
            a.as_mut_ptr(),
            &m,
            tau.as_mut_ptr(),
            work.as_mut_ptr(),
            &length,
            &mut info,
        );
    }
    if info != 0 {
        return Err(format!("Native QR factorization failed (info={info})."));
    }
    // SAFETY: Packed QR reflectors and tau are returned by the preceding LAPACK
    // call; economic Q has m*n capacity and k=n<=m.
    unsafe {
        dorgqr(
            &m,
            &n,
            &n,
            a.as_mut_ptr(),
            &m,
            tau.as_ptr(),
            query.as_mut_ptr(),
            &-1,
            &mut info,
        );
    }
    if info != 0 || !query[0].is_finite() || !(1. ..=100_000_000.).contains(&query[0]) {
        return Err(format!("Native Q workspace query failed (info={info})."));
    }
    let length = query[0].ceil() as i64;
    let mut work = vec![0.; length as usize];
    // SAFETY: Q/TAU remain valid reflectors and WORK uses queried DORGQR capacity.
    unsafe {
        dorgqr(
            &m,
            &n,
            &n,
            a.as_mut_ptr(),
            &m,
            tau.as_ptr(),
            work.as_mut_ptr(),
            &length,
            &mut info,
        );
    }
    if info != 0 {
        return Err(format!("Native Q construction failed (info={info})."));
    }
    let mut out = vec![0.; matrix.len()];
    for i in 0..rows {
        for j in 0..cols {
            out[i * cols + j] = a[j * rows + i];
        }
    }
    Ok(out)
}

/// Row vector times a finite n*n row-major matrix, using the native CBLAS
/// transpose route used by NumPy's dot(vector, matrix).
pub fn row_vector_matrix(vector: &[f64], matrix: &[f64]) -> Result<Vec<f64>, String> {
    let n = vector.len();
    let ni = dimension(n)?;
    if matrix.len() != n * n || matrix.iter().chain(vector).any(|v| !v.is_finite()) {
        return Err("Native GEMV requires finite aligned inputs.".into());
    }
    let mut out = vec![0.; n];
    // SAFETY: CblasRowMajor=101, CblasTrans=112; input/output capacities and the
    // leading dimension are validated above, with no aliasing references.
    unsafe {
        dgemv(
            101,
            112,
            ni,
            ni,
            1.,
            matrix.as_ptr(),
            ni,
            vector.as_ptr(),
            1,
            0.,
            out.as_mut_ptr(),
            1,
        );
    }
    Ok(out)
}

/// Row-major X^T X, returning a full row-major cols*cols matrix. NumPy's
/// dot(X.T, X) selects SYRK when the operands share their underlying buffer.
/// https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/common/cblasfuncs.c
pub fn gram_matrix(matrix: &[f64], rows: usize, cols: usize) -> Result<Vec<f64>, String> {
    let ni = dimension(cols)?;
    let ki = i64::try_from(rows).map_err(|_| "Native Gram row count exceeds ILP64 capacity.")?;
    if rows == 0
        || rows.checked_mul(cols) != Some(matrix.len())
        || matrix.iter().any(|v| !v.is_finite())
    {
        return Err("Native Gram matrix requires finite aligned nonempty row-major input.".into());
    }
    let mut out = vec![0.0; cols * cols];
    // SAFETY: RowMajor=101, Upper=121, Trans=112. X has rows*cols
    // elements and C has cols*cols; leading dimensions are validated cols.
    unsafe {
        dsyrk(
            101,
            121,
            112,
            ni,
            ki,
            1.0,
            matrix.as_ptr(),
            ni,
            0.0,
            out.as_mut_ptr(),
            ni,
        );
    }
    for i in 0..cols {
        for j in i + 1..cols {
            out[j * cols + i] = out[i * cols + j];
        }
    }
    Ok(out)
}

/// Cached NumPy RandomState multivariate-normal SVD transform. Reuse a caller's
/// RNG to preserve state advancement across PCA and uncertainty propagation.
pub struct MultivariateNormal {
    mean: Vec<f64>,
    transform: Vec<f64>,
}

impl MultivariateNormal {
    pub fn new(mean: &[f64], covariance: &[f64]) -> Result<Self, String> {
        if mean.iter().any(|v| !v.is_finite()) {
            return Err("Multivariate normal means must be finite.".into());
        }
        let n = mean.len();
        let (singular, mut transform) = square_svd(covariance, n)?;
        for i in 0..n {
            let scale = singular[i].sqrt();
            for j in 0..n {
                transform[i * n + j] *= scale;
            }
        }
        Ok(Self {
            mean: mean.to_vec(),
            transform,
        })
    }

    pub fn sample(&self, rng: &mut crate::numpy_random::NumpyMt19937) -> Result<Vec<f64>, String> {
        let noise: Vec<f64> = (0..self.mean.len()).map(|_| rng.next_normal()).collect();
        let mut draw = row_vector_matrix(&noise, &self.transform)?;
        for (value, mean) in draw.iter_mut().zip(&self.mean) {
            *value += mean;
        }
        Ok(draw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seeded_gaussian_draws_match_numpy_randomstate() {
        let sampler =
            MultivariateNormal::new(&[1., 2., 3.], &[2., 0.3, 0.5, 0.3, 1., 0.1, 0.5, 0.1, 3.])
                .unwrap();
        let mut rng = crate::numpy_random::NumpyMt19937::new(42);
        for expected in [
            [0.6526825148079509, 1.2711160347073194, 2.2489678508233855],
            [-0.4231761908919893, 1.8746429394288977, 0.6344762912673385],
            [
                0.6709667417672797,
                2.4356126514444947,
                -0.007466840336720626,
            ],
        ] {
            assert_eq!(sampler.sample(&mut rng).unwrap(), expected);
        }
        assert!(inverse(&[f64::NAN], 1).is_err());
        assert!(row_vector_matrix(&[f64::INFINITY], &[1.]).is_err());
        assert!(MultivariateNormal::new(&[1.], &[]).is_err());
    }

    #[test]
    fn native_primitives_preserve_shapes_and_orientation() {
        assert_eq!(dot(&[1., 2., 3.], &[4., 5., 6.]).unwrap(), 32.);
        assert_eq!(dot(&[], &[]).unwrap(), 0.);
        assert!(dot(&[1.], &[]).is_err());
        assert!(dot(&[f64::NAN], &[1.]).is_err());
        assert_eq!(
            gram_matrix(&[1., 2., 3., 4., 5., 6.], 3, 2).unwrap(),
            [35., 44., 44., 56.]
        );
        assert!(gram_matrix(&[f64::NAN], 1, 1).is_err());
        assert!(gram_matrix(&[], 0, 1).is_err());
        assert_eq!(inverse(&[2., 0., 0., 4.], 2).unwrap(), [0.5, 0., 0., 0.25]);
        assert_eq!(
            row_vector_matrix(&[2., 3.], &[1., 2., 3., 4.]).unwrap(),
            [11., 16.]
        );
        let (values, _) = square_svd(&[4., 0., 0., 2.], 2).unwrap();
        assert_eq!(values, [4., 2.]);
        assert!(inverse(&[1., 1., 1., 1.], 2).is_err());
        assert!(square_svd(&[], 0).is_err());
    }
}
