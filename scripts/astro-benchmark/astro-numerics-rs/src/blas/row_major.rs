//! C-row-major model matrix × vector arithmetic matching native NumPy/Accelerate GEMV.
//!
//! Ported from `apps/web/src/lib/numerics/blas/blas-dense-row-major.ts`.

#[inline(always)]
fn reduce_32_lanes(lanes: &mut [f64; 32]) -> f64 {
    for lane in 0..16 {
        lanes[lane] += lanes[lane + 16];
    }
    for lane in 0..8 {
        lanes[lane] += lanes[lane + 8];
    }
    for lane in 0..4 {
        lanes[lane] += lanes[lane + 4];
    }
    ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3]
}

/// Shared C-row-major GEMV kernel for column-oriented input storage (`columns[col][row]`).
#[inline]
fn multiply_dense_row_major_cols_impl<'a, F>(
    get_col: F,
    coefficients: &[f64],
    rows: usize,
    out: &mut [f64],
) where
    F: Fn(usize) -> &'a [f64],
{
    assert!(
        out.len() >= rows,
        "Output buffer length {} is smaller than rows {rows}.",
        out.len()
    );
    let width = coefficients.len();
    if rows == 0 {
        return;
    }
    if rows == 1 {
        let mut sum = 0.0_f64;
        for col in 0..width {
            sum += get_col(col)[0] * coefficients[col];
        }
        out[0] = sum;
        return;
    }

    if rows >= 8 && rows.saturating_mul(width) >= 1024 {
        // Process rows in tiles of 32 for contiguous column-slice access and NEON vectorization.
        const ROW_TILE: usize = 32;
        let mut r_start = 0usize;
        while r_start < rows {
            let chunk = (rows - r_start).min(ROW_TILE);
            let mut lanes = [[0.0_f64; ROW_TILE]; 32];
            for col in 0..width {
                let c = coefficients[col];
                let col_slice = &get_col(col)[r_start..r_start + chunk];
                let lane_buf = &mut lanes[col & 31][..chunk];
                for r in 0..chunk {
                    lane_buf[r] = col_slice[r].mul_add(c, lane_buf[r]);
                }
            }
            for r in 0..chunk {
                let mut row_lanes = [0.0_f64; 32];
                for lane in 0..32 {
                    row_lanes[lane] = lanes[lane][r];
                }
                out[r_start + r] = reduce_32_lanes(&mut row_lanes);
            }
            r_start += chunk;
        }
        return;
    }

    for row in 0..rows {
        let mut sum = 0.0_f64;
        let mut start = 0usize;
        while start < width {
            let end = (start + 256).min(width);
            let length = end - start;
            let mut low = 0.0_f64;
            let mut high = 0.0_f64;
            if length < 4 {
                for col in start..end {
                    low += get_col(col)[row] * coefficients[col];
                }
            } else {
                let contracted_end = end - if length % 2 == 0 { 2 } else { 1 };
                let mut col = start;
                while col < contracted_end {
                    low = get_col(col)[row].mul_add(coefficients[col], low);
                    high = get_col(col + 1)[row].mul_add(coefficients[col + 1], high);
                    col += 2;
                }
                if length % 2 == 0 {
                    low += get_col(end - 2)[row] * coefficients[end - 2];
                }
                high += get_col(end - 1)[row] * coefficients[end - 1];
            }
            sum += low + high;
            start += 256;
        }
        out[row] = sum;
    }
}

/// C-row-major GEMV kernel over column slices (`columns[col][row]`), writing into `out[..rows]`.
#[inline]
pub fn multiply_dense_row_major_into<C: AsRef<[f64]>>(
    columns: &[C],
    coefficients: &[f64],
    rows: usize,
    out: &mut [f64],
) {
    assert!(
        columns.len() >= coefficients.len(),
        "Not enough columns ({}) for {} coefficients.",
        columns.len(),
        coefficients.len()
    );
    multiply_dense_row_major_cols_impl(|col| columns[col].as_ref(), coefficients, rows, out);
}

/// C-row-major GEMV kernel over column slices (`columns[col][row]`), returning `Vec<f64>`.
#[inline]
pub fn multiply_dense_row_major<C: AsRef<[f64]>>(
    columns: &[C],
    coefficients: &[f64],
    rows: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows];
    multiply_dense_row_major_into(columns, coefficients, rows, &mut out);
    out
}

/// C-row-major GEMV kernel over a flat column-major buffer (`columns[col * rows + row]`),
/// writing into `out[..rows]`.
#[inline]
pub fn multiply_dense_row_major_flat_cols_into(
    columns: &[f64],
    coefficients: &[f64],
    rows: usize,
    out: &mut [f64],
) {
    let width = coefficients.len();
    assert!(
        columns.len() >= rows.saturating_mul(width),
        "Flat column-major buffer too small: {} < {} * {}.",
        columns.len(),
        rows,
        width
    );
    multiply_dense_row_major_cols_impl(
        |col| &columns[col * rows..(col + 1) * rows],
        coefficients,
        rows,
        out,
    );
}

/// C-row-major GEMV kernel over a flat column-major buffer (`columns[col * rows + row]`),
/// returning `Vec<f64>`.
#[inline]
pub fn multiply_dense_row_major_flat_cols(
    columns: &[f64],
    coefficients: &[f64],
    rows: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows];
    multiply_dense_row_major_flat_cols_into(columns, coefficients, rows, &mut out);
    out
}

/// C-row-major GEMV kernel over a flat row-major buffer (`matrix[row * width + col]`),
/// writing into `out[..rows]`.
#[inline]
pub fn multiply_dense_row_major_flat_rows_into(
    matrix_row_major: &[f64],
    coefficients: &[f64],
    rows: usize,
    out: &mut [f64],
) {
    assert!(
        out.len() >= rows,
        "Output buffer length {} is smaller than rows {rows}.",
        out.len()
    );
    let width = coefficients.len();
    assert!(
        matrix_row_major.len() >= rows.saturating_mul(width),
        "Flat row-major buffer too small: {} < {} * {}.",
        matrix_row_major.len(),
        rows,
        width
    );
    if rows == 0 {
        return;
    }
    if rows == 1 {
        let row_slice = &matrix_row_major[..width];
        let mut sum = 0.0_f64;
        for col in 0..width {
            sum += row_slice[col] * coefficients[col];
        }
        out[0] = sum;
        return;
    }

    if rows >= 8 && rows.saturating_mul(width) >= 1024 {
        for row in 0..rows {
            let row_slice = &matrix_row_major[row * width..(row + 1) * width];
            let mut lanes = [0.0_f64; 32];
            let full = width & !31;
            let mut col = 0usize;
            while col < full {
                let r = &row_slice[col..col + 32];
                let c = &coefficients[col..col + 32];
                for lane in 0..32 {
                    lanes[lane] = r[lane].mul_add(c[lane], lanes[lane]);
                }
                col += 32;
            }
            for lane in 0..(width - full) {
                lanes[lane] = row_slice[full + lane].mul_add(coefficients[full + lane], lanes[lane]);
            }
            out[row] = reduce_32_lanes(&mut lanes);
        }
        return;
    }

    for row in 0..rows {
        let row_slice = &matrix_row_major[row * width..(row + 1) * width];
        let mut sum = 0.0_f64;
        let mut start = 0usize;
        while start < width {
            let end = (start + 256).min(width);
            let length = end - start;
            let mut low = 0.0_f64;
            let mut high = 0.0_f64;
            if length < 4 {
                for col in start..end {
                    low += row_slice[col] * coefficients[col];
                }
            } else {
                let contracted_end = end - if length % 2 == 0 { 2 } else { 1 };
                let mut col = start;
                while col < contracted_end {
                    low = row_slice[col].mul_add(coefficients[col], low);
                    high = row_slice[col + 1].mul_add(coefficients[col + 1], high);
                    col += 2;
                }
                if length % 2 == 0 {
                    low += row_slice[end - 2] * coefficients[end - 2];
                }
                high += row_slice[end - 1] * coefficients[end - 1];
            }
            sum += low + high;
            start += 256;
        }
        out[row] = sum;
    }
}

/// C-row-major GEMV kernel over a flat row-major buffer (`matrix[row * width + col]`),
/// returning `Vec<f64>`.
#[inline]
pub fn multiply_dense_row_major_flat_rows(
    matrix_row_major: &[f64],
    coefficients: &[f64],
    rows: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows];
    multiply_dense_row_major_flat_rows_into(matrix_row_major, coefficients, rows, &mut out);
    out
}
