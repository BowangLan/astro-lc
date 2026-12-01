use std::fs;
use std::path::PathBuf;

use astro_numerics::{
    factor_lu, factor_lu_flat, fma, fused_multiply_add, multiply_dense_column_major,
    multiply_dense_column_major_flat, multiply_dense_matrices, multiply_dense_matrices_flat,
    multiply_dense_row_major, multiply_dense_row_major_flat_cols,
    multiply_dense_row_major_flat_rows, multiply_fortran_matrices, multiply_fortran_matrices_flat,
    packed_dot64, pairwise_sum, pairwise_sum_f32, pairwise_sum_f32_rounded,
    schur_complement_update, schur_complement_update_flat, solve_dense_linear_system,
    solve_dense_linear_system_flat, solve_lu_factors, solve_unit_lower_panel,
    solve_unit_lower_panel_flat, NumericsError,
};
use serde::Deserialize;

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../apps/web/tests/fixtures")
        .join(name)
}

fn read_fixture<T: for<'de> Deserialize<'de>>(name: &str) -> T {
    let path = fixture_path(name);
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("Failed to read fixture {}: {err}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|err| panic!("Failed to parse fixture {}: {err}", path.display()))
}

/// Minimal pure-Rust SHA-256 implementation for verifying fixture digests with zero extra crates.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

fn sha256_f64_slice(values: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    sha256_hex(&bytes)
}

fn assert_bits_eq(actual: f64, expected: f64, ctx: &str) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{ctx}: actual={actual:?} (0x{:016x}) != expected={expected:?} (0x{:016x})",
        actual.to_bits(),
        expected.to_bits()
    );
}

// ---------------------------------------------------------------------------
// 1. IEEE-754 FMA tests
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct FmaNormalFixture {
    cases: Vec<FmaNormalCase>,
}

#[derive(Deserialize)]
struct FmaNormalCase {
    index: usize,
    bits: [String; 4],
}

#[test]
fn test_ieee754_fma_edge_cases_and_normal_fixture() {
    let a = 1.0 + 2.0_f64.powi(-27);
    let b = 1.0 - 2.0_f64.powi(-27);
    assert_eq!(a * b - 1.0, 0.0);
    assert_bits_eq(fused_multiply_add(a, b, -1.0), -2.0_f64.powi(-54), "residual");
    assert_bits_eq(fma(a, b, -1.0), -2.0_f64.powi(-54), "fma alias");

    // Cancellation across intermediate overflow
    assert_bits_eq(fused_multiply_add(f64::MAX, 2.0, -f64::MAX), f64::MAX, "overflow pos");
    assert_bits_eq(fused_multiply_add(-f64::MAX, 2.0, f64::MAX), -f64::MAX, "overflow neg");

    // Subnormal halfway tie-to-even
    let min_sub = f64::from_bits(1);
    assert_bits_eq(fused_multiply_add(min_sub, 0.5, min_sub), 2.0 * min_sub, "subnormal tie up");
    assert_bits_eq(fused_multiply_add(min_sub, 0.5, 0.0), 0.0, "subnormal tie even 0");
    assert_bits_eq(fused_multiply_add(-min_sub, 0.5, -0.0), -0.0, "subnormal tie neg 0");

    // Nonfinite & signed zero
    assert!(fused_multiply_add(f64::INFINITY, 0.0, 1.0).is_nan());
    assert_bits_eq(fused_multiply_add(f64::INFINITY, 2.0, 1.0), f64::INFINITY, "inf");
    assert_bits_eq(fused_multiply_add(-0.0, 2.0, -0.0), -0.0, "neg zero");

    // Verify f64::MIN_POSITIVE == 2^-1022 used by factor_lu
    assert_eq!(f64::MIN_POSITIVE.to_bits(), 2.0_f64.powi(-1022).to_bits());

    // Normal-range fixture (0 ULP exact bit match)
    let fixture: FmaNormalFixture = read_fixture("ieee754-fma-normal-reference.json");
    assert_eq!(fixture.cases.len(), 18);
    for case in &fixture.cases {
        let vals: Vec<f64> = case
            .bits
            .iter()
            .map(|hex| f64::from_bits(u64::from_str_radix(hex, 16).unwrap()))
            .collect();
        let actual = fused_multiply_add(vals[0], vals[1], vals[2]);
        assert_bits_eq(actual, vals[3], &format!("fma normal case {}", case.index));
    }
}

// ---------------------------------------------------------------------------
// 2. Column-major & Row-major GEMV closure fixtures
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct GemvClosureFixture {
    cases: Vec<GemvClosureCase>,
}

#[derive(Deserialize)]
struct GemvClosureCase {
    id: String,
    shape: [usize; 2],
    row: usize,
    values: Vec<f64>,
    coefficients: Vec<f64>,
    expected: f64,
}

#[test]
fn test_column_gemv_closure_reference_exact_0_ulp() {
    let fixture: GemvClosureFixture = read_fixture("column-gemv-closure-reference.json");
    assert_eq!(fixture.cases.len(), 172);
    for case in &fixture.cases {
        let rows = case.shape[0];
        let cols = case.values.len();
        let mut columns: Vec<Vec<f64>> = Vec::with_capacity(cols);
        let mut flat_cols = vec![0.0_f64; rows * cols];
        for (c, &val) in case.values.iter().enumerate() {
            let mut col = vec![0.0_f64; rows];
            col[case.row] = val;
            columns.push(col);
            flat_cols[c * rows + case.row] = val;
        }
        let actual = multiply_dense_column_major(&columns, &case.coefficients, rows);
        assert_bits_eq(actual[case.row], case.expected, &format!("col-gemv {}", case.id));

        let actual_flat = multiply_dense_column_major_flat(&flat_cols, &case.coefficients, rows);
        assert_bits_eq(
            actual_flat[case.row],
            case.expected,
            &format!("col-gemv-flat {}", case.id),
        );
    }
}

#[test]
fn test_dense_gemv_closure_reference_exact_0_ulp() {
    let fixture: GemvClosureFixture = read_fixture("dense-gemv-closure-reference.json");
    assert_eq!(fixture.cases.len(), 172);
    for case in &fixture.cases {
        let rows = case.shape[0];
        let cols = case.values.len();
        let mut columns: Vec<Vec<f64>> = Vec::with_capacity(cols);
        let mut flat_cols = vec![0.0_f64; rows * cols];
        let mut flat_rows = vec![0.0_f64; rows * cols];
        for (c, &val) in case.values.iter().enumerate() {
            let mut col = vec![0.0_f64; rows];
            col[case.row] = val;
            columns.push(col);
            flat_cols[c * rows + case.row] = val;
            flat_rows[case.row * cols + c] = val;
        }
        let actual = multiply_dense_row_major(&columns, &case.coefficients, rows);
        assert_bits_eq(actual[case.row], case.expected, &format!("row-gemv {}", case.id));

        let actual_fc = multiply_dense_row_major_flat_cols(&flat_cols, &case.coefficients, rows);
        assert_bits_eq(
            actual_fc[case.row],
            case.expected,
            &format!("row-gemv-flat-cols {}", case.id),
        );

        let actual_fr = multiply_dense_row_major_flat_rows(&flat_rows, &case.coefficients, rows);
        assert_bits_eq(
            actual_fr[case.row],
            case.expected,
            &format!("row-gemv-flat-rows {}", case.id),
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Dense PCA matrix product
// ---------------------------------------------------------------------------

#[test]
fn test_dense_matrix_product() {
    let delta = 2.0_f64.powi(-27);
    let left = vec![vec![-1.0, 1.0 + delta], vec![-1.0, 1.0 - delta]];
    let right = vec![vec![1.0, 1.0], vec![1.0 - delta, 1.0 + delta]];
    let expected = vec![
        vec![-2.0_f64.powi(-54), 2.0 * delta + delta * delta],
        vec![-2.0 * delta + delta * delta, -2.0_f64.powi(-54)],
    ];
    let actual = multiply_dense_matrices(&left, &right).unwrap();
    for r in 0..2 {
        for c in 0..2 {
            assert_bits_eq(actual[r][c], expected[r][c], &format!("dense-gemm ({r},{c})"));
        }
    }

    let left_flat = vec![-1.0, 1.0 + delta, -1.0, 1.0 - delta];
    let right_flat = vec![1.0, 1.0, 1.0 - delta, 1.0 + delta];
    let actual_flat = multiply_dense_matrices_flat(&left_flat, &right_flat, 2, 2, 2).unwrap();
    for r in 0..2 {
        for c in 0..2 {
            assert_bits_eq(
                actual_flat[r * 2 + c],
                expected[r][c],
                &format!("dense-gemm-flat ({r},{c})"),
            );
        }
    }

    let rect = multiply_dense_matrices(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).unwrap();
    assert_eq!(rect, vec![vec![22.0, 28.0], vec![49.0, 64.0]]);
    assert!(matches!(
        multiply_dense_matrices(&[[1.0, 2.0]], &[[1.0]]),
        Err(NumericsError::DimensionMismatch(_))
    ));
}

// ---------------------------------------------------------------------------
// 4. Fortran DGEMM closure fixture
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct FortranGemmFixture {
    cancellation: FortranCancellationCase,
    cases: Vec<FortranGemmCase>,
}

#[derive(Deserialize)]
struct FortranCancellationCase {
    left: Vec<Vec<f64>>,
    right: Vec<Vec<f64>>,
    expected: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct FortranGemmCase {
    shape: [usize; 3],
    family: String,
    seed: u32,
    #[serde(rename = "inputSha256")]
    input_sha256: String,
    #[serde(rename = "expectedSha256")]
    expected_sha256: String,
}

#[test]
fn test_fortran_gemm_reference_exact_0_ulp() {
    let fixture: FortranGemmFixture = read_fixture("fortran-gemm-reference.json");
    assert_eq!(fixture.cases.len(), 66);

    for case in &fixture.cases {
        let mut state = case.seed;
        let mut next = || -> f64 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let result = (state as f64) / 4_294_967_296.0 - 0.5;
            if case.family == "positive" {
                result.abs()
            } else if case.family == "scaled" {
                let exp = ((state % 49) as i32) - 24;
                result * 2.0_f64.powi(exp)
            } else {
                result
            }
        };
        let [rows, inner, width] = case.shape;
        let mut left_flat = Vec::with_capacity(rows * inner);
        for _ in 0..(rows * inner) {
            left_flat.push(next());
        }
        let mut right_flat = Vec::with_capacity(inner * width);
        for _ in 0..(inner * width) {
            right_flat.push(next());
        }

        let mut combined = Vec::with_capacity(left_flat.len() + right_flat.len());
        combined.extend_from_slice(&left_flat);
        combined.extend_from_slice(&right_flat);
        assert_eq!(
            sha256_f64_slice(&combined),
            case.input_sha256,
            "input hash mismatch for {:?} {}",
            case.shape,
            case.family
        );

        let actual_flat =
            multiply_fortran_matrices_flat(&left_flat, &right_flat, rows, inner, width).unwrap();
        assert_eq!(
            sha256_f64_slice(&actual_flat),
            case.expected_sha256,
            "output hash mismatch for {:?} {}",
            case.shape,
            case.family
        );

        let left_rows: Vec<&[f64]> = left_flat.chunks_exact(inner).collect();
        let right_rows: Vec<&[f64]> = right_flat.chunks_exact(width).collect();
        let actual_rows = multiply_fortran_matrices(&left_rows, &right_rows).unwrap();
        let flattened: Vec<f64> = actual_rows.into_iter().flatten().collect();
        assert_eq!(sha256_f64_slice(&flattened), case.expected_sha256);
    }

    // Cancellation fixture
    let actual_cancel =
        multiply_fortran_matrices(&fixture.cancellation.left, &fixture.cancellation.right).unwrap();
    assert_eq!(actual_cancel.len(), fixture.cancellation.expected.len());
    for (r, (ar, er)) in actual_cancel
        .iter()
        .zip(fixture.cancellation.expected.iter())
        .enumerate()
    {
        for (c, (&av, &ev)) in ar.iter().zip(er.iter()).enumerate() {
            assert_bits_eq(av, ev, &format!("fortran cancel ({r},{c})"));
        }
    }
    assert_bits_eq(actual_cancel[0][0], 0.0, "cancel [0][0]");
    assert_bits_eq(actual_cancel[4][0], -2.0_f64.powi(-54), "cancel [4][0]");

    assert!(matches!(
        multiply_fortran_matrices(&[[1.0, 2.0]], &[[1.0]]),
        Err(NumericsError::DimensionMismatch(_))
    ));
}

// ---------------------------------------------------------------------------
// 5. Packed DDOT64 fixture
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct PackedDotFixture {
    cases: Vec<PackedDotCase>,
}

#[derive(Deserialize)]
struct PackedDotCase {
    id: String,
    left: Vec<f64>,
    right: Vec<f64>,
    expected: f64,
}

#[test]
fn test_packed_dot64_reference_exact_0_ulp() {
    let fixture: PackedDotFixture = read_fixture("packed-dot64-reference.json");
    assert_eq!(fixture.cases.len(), 32);
    for case in &fixture.cases {
        let actual = packed_dot64(&case.left, &case.right);
        assert_bits_eq(actual, case.expected, &format!("packed-dot64 {}", case.id));
    }
}

#[test]
#[should_panic(expected = "64 values")]
fn test_packed_dot64_rejects_short_slice() {
    let _ = packed_dot64(&vec![0.0; 63], &vec![0.0; 64]);
}

// ---------------------------------------------------------------------------
// 6. LAPACK LU factorization fixture
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct LapackLuFixture {
    cases: Vec<LapackLuCase>,
}

#[derive(Deserialize)]
struct LapackLuCase {
    id: String,
    normal: Vec<Vec<f64>>,
    lu: Vec<Vec<f64>>,
    pivots: Vec<usize>,
    info: usize,
}

#[test]
fn test_lapack_lu_reference_exact_0_ulp() {
    let fixture: LapackLuFixture = read_fixture("lapack-lu-reference.json");
    assert_eq!(fixture.cases.len(), 6);
    for case in &fixture.cases {
        let result = factor_lu(&case.normal).unwrap();
        assert_eq!(result.info, case.info, "info mismatch for {}", case.id);
        assert_eq!(result.pivots, case.pivots, "pivots mismatch for {}", case.id);
        let n = case.normal.len();
        assert_eq!(result.size, n);
        for row in 0..n {
            for col in 0..n {
                assert_bits_eq(
                    result.get(row, col),
                    case.lu[row][col],
                    &format!("lu {} ({row},{col})", case.id),
                );
            }
        }
    }

    // Singular matrix reports 1-based pivot info
    let singular = factor_lu(&[[1.0, 2.0], [2.0, 4.0]]).unwrap();
    assert_eq!(singular.info, 2);
    assert!(singular.lu.iter().all(|v| v.is_finite()));

    // Subnormal pivots divide without reciprocal overflow
    let tiny = f64::from_bits(1);
    let sub = factor_lu(&[[tiny, 0.0], [0.0, tiny]]).unwrap();
    assert_eq!(sub.info, 0);
    assert_eq!(sub.lu, vec![tiny, 0.0, 0.0, tiny]);

    // Non-square matrix rejected
    assert!(matches!(
        factor_lu(&[[1.0, 2.0]]),
        Err(NumericsError::DimensionMismatch(_))
    ));
}

// ---------------------------------------------------------------------------
// 7. LAPACK linear solve closure fixture
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct LapackSolveFixture {
    cases: Vec<LapackSolveCase>,
}

#[derive(Deserialize)]
struct LapackSolveCase {
    family: String,
    n: usize,
    seed: u32,
    #[serde(rename = "inputSha256")]
    input_sha256: String,
    expected: Vec<f64>,
}

fn generate_solve_inputs(n: usize, seed: u32, family: &str) -> (Vec<f64>, Vec<f64>) {
    let mut state = seed;
    let mut next = || -> f64 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state as f64) / 4_294_967_296.0 - 0.5
    };
    let mut matrix = Vec::with_capacity(n * n);
    for row in 0..n {
        for col in 0..n {
            let mut val = next();
            if family == "diagonal" && row == col {
                val += n as f64;
            }
            matrix.push(val);
        }
    }
    let mut target = Vec::with_capacity(n);
    for _ in 0..n {
        target.push(next());
    }
    (matrix, target)
}

#[test]
fn test_lapack_solve_reference_exact_0_ulp() {
    let fixture: LapackSolveFixture = read_fixture("lapack-solve-reference.json");
    assert_eq!(fixture.cases.len(), 120);

    for case in &fixture.cases {
        let (matrix_flat, target) = generate_solve_inputs(case.n, case.seed, &case.family);
        let mut combined = Vec::with_capacity(matrix_flat.len() + target.len());
        combined.extend_from_slice(&matrix_flat);
        combined.extend_from_slice(&target);
        assert_eq!(
            sha256_f64_slice(&combined),
            case.input_sha256,
            "solve input hash mismatch for {} n={}",
            case.family,
            case.n
        );

        let actual_flat = solve_dense_linear_system_flat(&matrix_flat, &target).unwrap();
        assert_eq!(actual_flat.len(), case.expected.len());
        for (i, (&av, &ev)) in actual_flat.iter().zip(case.expected.iter()).enumerate() {
            assert_bits_eq(av, ev, &format!("solve-flat {} n={} [{i}]", case.family, case.n));
        }

        let matrix_rows: Vec<&[f64]> = matrix_flat.chunks_exact(case.n).collect();
        let actual_rows = solve_dense_linear_system(&matrix_rows, &target).unwrap();
        for (i, (&av, &ev)) in actual_rows.iter().zip(case.expected.iter()).enumerate() {
            assert_bits_eq(av, ev, &format!("solve-rows {} n={} [{i}]", case.family, case.n));
        }
    }

    // Already-factorized solve preserves factors & pivots
    let case14 = fixture
        .cases
        .iter()
        .find(|c| c.n == 14 && c.family == "signed")
        .unwrap();
    let (m14, t14) = generate_solve_inputs(case14.n, case14.seed, &case14.family);
    let factor = factor_lu_flat(&m14, case14.n).unwrap();
    let factor_clone = factor.clone();
    let solved = solve_lu_factors(&factor, &t14).unwrap();
    for (i, (&av, &ev)) in solved.iter().zip(case14.expected.iter()).enumerate() {
        assert_bits_eq(av, ev, &format!("solve_lu_factors [{i}]"));
    }
    assert_eq!(factor, factor_clone);

    // Edge & error cases
    assert!(matches!(
        solve_dense_linear_system(&[[1.0, 2.0]], &[1.0]),
        Err(NumericsError::DimensionMismatch(_))
    ));
    assert!(matches!(
        solve_dense_linear_system(&[[1.0]], &[1.0, 2.0]),
        Err(NumericsError::DimensionMismatch(_))
    ));
    assert!(matches!(
        solve_dense_linear_system(&[[1.0, 2.0], [2.0, 4.0]], &[1.0, 2.0]),
        Err(NumericsError::SingularMatrix { pivot: 2 })
    ));
    let empty_rows: &[&[f64]] = &[];
    assert_eq!(solve_dense_linear_system(empty_rows, &[]).unwrap(), Vec::<f64>::new());
    assert_eq!(solve_dense_linear_system_flat(&[], &[]).unwrap(), Vec::<f64>::new());
}

// ---------------------------------------------------------------------------
// 8. Schur complement, panel TRSM, and pairwise summation unit tests
// ---------------------------------------------------------------------------

#[test]
fn test_schur_and_panel_trsm_consistency() {
    let left = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let right = vec![vec![5.0, 6.0], vec![7.0, 8.0]];
    let init = vec![vec![100.0, 200.0], vec![300.0, 400.0]];
    let out = schur_complement_update(&left, &right, &init);
    let out_flat = schur_complement_update_flat(
        &[1.0, 2.0, 3.0, 4.0],
        &[5.0, 6.0, 7.0, 8.0],
        &[100.0, 200.0, 300.0, 400.0],
        2,
        2,
        2,
    );
    assert_eq!(out, vec![vec![81.0, 178.0], vec![257.0, 350.0]]);
    assert_eq!(out_flat, vec![81.0, 178.0, 257.0, 350.0]);

    let lower = vec![vec![1.0, 0.0, 0.0], vec![2.0, 1.0, 0.0], vec![3.0, 4.0, 1.0]];
    let rhs = vec![vec![1.0, 2.0], vec![5.0, 7.0], vec![18.0, 26.0]];
    let solved = solve_unit_lower_panel(&lower, &rhs).unwrap();
    let solved_flat = solve_unit_lower_panel_flat(
        &[1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 3.0, 4.0, 1.0],
        &[1.0, 2.0, 5.0, 7.0, 18.0, 26.0],
        3,
        2,
    )
    .unwrap();
    assert_eq!(solved, vec![vec![1.0, 2.0], vec![3.0, 3.0], vec![3.0, 8.0]]);
    assert_eq!(solved_flat, vec![1.0, 2.0, 3.0, 3.0, 3.0, 8.0]);
}

#[test]
fn test_pairwise_sum_semantics() {
    assert_bits_eq(pairwise_sum(&[]), -0.0, "empty pairwise sum");
    assert_bits_eq(pairwise_sum(&[-0.0, -0.0]), -0.0, "neg zero pairwise sum");
    assert_bits_eq(pairwise_sum(&[1.0, 2.0, 3.0]), 6.0, "short pairwise sum");

    // 8..=128 block and >128 recursive split
    let v8: Vec<f64> = (1..=8).map(|i| i as f64).collect();
    assert_bits_eq(pairwise_sum(&v8), 36.0, "len 8");
    let v128: Vec<f64> = (1..=128).map(|i| i as f64).collect();
    assert_bits_eq(pairwise_sum(&v128), 8256.0, "len 128");
    let v300: Vec<f64> = (1..=300).map(|i| i as f64).collect();
    assert_bits_eq(pairwise_sum(&v300), 45150.0, "len 300");

    // f32 rounded consistency
    let f32_vals: Vec<f32> = (1..=200).map(|i| (i as f32) * 0.1).collect();
    let f64_vals: Vec<f64> = f32_vals.iter().map(|&v| v as f64).collect();
    assert_bits_eq(
        pairwise_sum_f32(&f32_vals),
        pairwise_sum_f32_rounded(&f64_vals),
        "f32 vs f32_rounded",
    );
}
