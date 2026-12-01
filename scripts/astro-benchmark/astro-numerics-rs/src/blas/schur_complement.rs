//! Schur complement update `C - A * B` for dense LU panels.
//!
//! Ported from `apps/web/src/lib/numerics/blas/blas-schur-complement.ts`.

/// O(1) equivalent of the native `[256, 128, 64, 32, 16, 8, 4, 2, 1]` lane schedule.
#[inline(always)]
fn vector_lanes_for_row(rows: usize, row: usize) -> usize {
    let b256 = rows & !255;
    if row < b256 {
        return 1;
    }
    let b128 = b256 + (rows & 128);
    if row < b128 {
        return 2;
    }
    let b64 = b128 + (rows & 64);
    if row < b64 {
        return 4;
    }
    8
}

/// Core strided in-place Schur complement update:
/// `target[i, j] = target[i, j] - sum_k left[i, k] * right[k, j]`
/// using exact native BLAS contraction and reduction order.
///
/// `left` has shape `(rows, inner)` with row stride `left_stride`.
/// `right` has shape `(inner, width)` with row stride `right_stride`.
/// `target` has shape `(rows, width)` with row stride `target_stride`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn schur_complement_update_strided_in_place(
    left: &[f64],
    left_stride: usize,
    right: &[f64],
    right_stride: usize,
    target: &mut [f64],
    target_stride: usize,
    rows: usize,
    inner: usize,
    width: usize,
) {
    if rows == 0 || width == 0 {
        return;
    }
    let large = rows
        .saturating_mul(width)
        .saturating_mul(inner)
        >= 3072
        && rows >= 8
        && width >= 6;

    if large {
        for i in 0..rows {
            let l_row = &left[i * left_stride..i * left_stride + inner];
            let t_row = &mut target[i * target_stride..i * target_stride + width];
            for k in 0..inner {
                let neg_l = -l_row[k];
                let r_row = &right[k * right_stride..k * right_stride + width];
                for j in 0..width {
                    t_row[j] = neg_l.mul_add(r_row[j], t_row[j]);
                }
            }
        }
        return;
    }

    let has_vector_lanes = rows >= 8 && rows.saturating_mul(inner) >= 1024;
    let odd_width = width % 2 != 0;
    let row_limit = rows - (rows % 4);
    let col_limit = width - (width % 2);
    let paired_end = inner - (inner % 2);

    for i in 0..rows {
        let l_row = &left[i * left_stride..i * left_stride + inner];
        let t_row = &mut target[i * target_stride..i * target_stride + width];
        let use_vec_last = odd_width && has_vector_lanes;
        let regular_end = if use_vec_last { width - 1 } else { width };

        if i < row_limit {
            for j in 0..col_limit {
                let mut low = 0.0_f64;
                let mut high = 0.0_f64;
                let mut k = 0usize;
                while k < paired_end {
                    low = l_row[k].mul_add(right[k * right_stride + j], low);
                    high = l_row[k + 1].mul_add(right[(k + 1) * right_stride + j], high);
                    k += 2;
                }
                let mut sum = low + high;
                if paired_end < inner {
                    sum = l_row[paired_end].mul_add(right[paired_end * right_stride + j], sum);
                }
                t_row[j] -= sum;
            }
            for j in col_limit..regular_end {
                let mut sum = 0.0_f64;
                for k in 0..inner {
                    sum = l_row[k].mul_add(right[k * right_stride + j], sum);
                }
                t_row[j] -= sum;
            }
        } else {
            for j in 0..regular_end {
                let mut sum = 0.0_f64;
                for k in 0..inner {
                    sum = l_row[k].mul_add(right[k * right_stride + j], sum);
                }
                t_row[j] -= sum;
            }
        }

        if use_vec_last {
            let j = width - 1;
            let count = vector_lanes_for_row(rows, i);
            let mut sums = [0.0_f64; 8];
            sums[0] = t_row[j];
            match count {
                1 => {
                    for k in 0..inner {
                        sums[0] = (-l_row[k]).mul_add(right[k * right_stride + j], sums[0]);
                    }
                }
                2 => {
                    for k in 0..inner {
                        let lane = k & 1;
                        sums[lane] = (-l_row[k]).mul_add(right[k * right_stride + j], sums[lane]);
                    }
                    sums[0] += sums[1];
                }
                4 => {
                    for k in 0..inner {
                        let lane = k & 3;
                        sums[lane] = (-l_row[k]).mul_add(right[k * right_stride + j], sums[lane]);
                    }
                    sums[0] = (sums[0] + sums[2]) + (sums[1] + sums[3]);
                }
                8 => {
                    for k in 0..inner {
                        let lane = k & 7;
                        sums[lane] = (-l_row[k]).mul_add(right[k * right_stride + j], sums[lane]);
                    }
                    let a0 = sums[0] + sums[4];
                    let a1 = sums[1] + sums[5];
                    let a2 = sums[2] + sums[6];
                    let a3 = sums[3] + sums[7];
                    sums[0] = (a0 + a2) + (a1 + a3);
                }
                _ => unreachable!(),
            }
            t_row[j] = sums[0];
        }
    }
}

/// Zero-copy in-place Schur complement directly on a single flat row-major LU matrix:
/// `lu[middle..size, middle..end] -= lu[middle..size, start..middle] * lu[start..middle, middle..end]`.
#[inline]
pub(crate) fn schur_complement_update_lu_in_place(
    lu: &mut [f64],
    size: usize,
    start: usize,
    middle: usize,
    end: usize,
) {
    let rows = size - middle;
    let inner = middle - start;
    let width = end - middle;
    if rows == 0 || inner == 0 || width == 0 {
        return;
    }

    let (top, bottom) = lu.split_at_mut(middle * size);
    let right_base = start * size + middle;

    let large = rows
        .saturating_mul(width)
        .saturating_mul(inner)
        >= 3072
        && rows >= 8
        && width >= 6;

    if large {
        for i in 0..rows {
            let row_slice = &mut bottom[i * size..(i + 1) * size];
            let (left_part, target_part) = row_slice.split_at_mut(middle);
            let l_row = &left_part[start..middle];
            let t_row = &mut target_part[..width];
            for k in 0..inner {
                let neg_l = -l_row[k];
                let r_row = &top[right_base + k * size..right_base + k * size + width];
                for j in 0..width {
                    t_row[j] = neg_l.mul_add(r_row[j], t_row[j]);
                }
            }
        }
        return;
    }

    let has_vector_lanes = rows >= 8 && rows.saturating_mul(inner) >= 1024;
    let odd_width = width % 2 != 0;
    let row_limit = rows - (rows % 4);
    let col_limit = width - (width % 2);
    let paired_end = inner - (inner % 2);

    for i in 0..rows {
        let row_slice = &mut bottom[i * size..(i + 1) * size];
        let (left_part, target_part) = row_slice.split_at_mut(middle);
        let l_row = &left_part[start..middle];
        let t_row = &mut target_part[..width];
        let use_vec_last = odd_width && has_vector_lanes;
        let regular_end = if use_vec_last { width - 1 } else { width };

        if i < row_limit {
            for j in 0..col_limit {
                let mut low = 0.0_f64;
                let mut high = 0.0_f64;
                let mut k = 0usize;
                while k < paired_end {
                    low = l_row[k].mul_add(top[right_base + k * size + j], low);
                    high = l_row[k + 1].mul_add(top[right_base + (k + 1) * size + j], high);
                    k += 2;
                }
                let mut sum = low + high;
                if paired_end < inner {
                    sum = l_row[paired_end].mul_add(top[right_base + paired_end * size + j], sum);
                }
                t_row[j] -= sum;
            }
            for j in col_limit..regular_end {
                let mut sum = 0.0_f64;
                for k in 0..inner {
                    sum = l_row[k].mul_add(top[right_base + k * size + j], sum);
                }
                t_row[j] -= sum;
            }
        } else {
            for j in 0..regular_end {
                let mut sum = 0.0_f64;
                for k in 0..inner {
                    sum = l_row[k].mul_add(top[right_base + k * size + j], sum);
                }
                t_row[j] -= sum;
            }
        }

        if use_vec_last {
            let j = width - 1;
            let count = vector_lanes_for_row(rows, i);
            let mut sums = [0.0_f64; 8];
            sums[0] = t_row[j];
            match count {
                1 => {
                    for k in 0..inner {
                        sums[0] = (-l_row[k]).mul_add(top[right_base + k * size + j], sums[0]);
                    }
                }
                2 => {
                    for k in 0..inner {
                        let lane = k & 1;
                        sums[lane] =
                            (-l_row[k]).mul_add(top[right_base + k * size + j], sums[lane]);
                    }
                    sums[0] += sums[1];
                }
                4 => {
                    for k in 0..inner {
                        let lane = k & 3;
                        sums[lane] =
                            (-l_row[k]).mul_add(top[right_base + k * size + j], sums[lane]);
                    }
                    sums[0] = (sums[0] + sums[2]) + (sums[1] + sums[3]);
                }
                8 => {
                    for k in 0..inner {
                        let lane = k & 7;
                        sums[lane] =
                            (-l_row[k]).mul_add(top[right_base + k * size + j], sums[lane]);
                    }
                    let a0 = sums[0] + sums[4];
                    let a1 = sums[1] + sums[5];
                    let a2 = sums[2] + sums[6];
                    let a3 = sums[3] + sums[7];
                    sums[0] = (a0 + a2) + (a1 + a3);
                }
                _ => unreachable!(),
            }
            t_row[j] = sums[0];
        }
    }
}

/// Schur complement update `initial - left * right` on flat row-major slices.
#[inline]
pub fn schur_complement_update_flat(
    left: &[f64],
    right: &[f64],
    initial: &[f64],
    rows: usize,
    inner: usize,
    width: usize,
) -> Vec<f64> {
    assert_eq!(left.len(), rows * inner);
    assert_eq!(right.len(), inner * width);
    assert_eq!(initial.len(), rows * width);
    let mut out = initial.to_vec();
    schur_complement_update_strided_in_place(
        left, inner, right, width, &mut out, width, rows, inner, width,
    );
    out
}

/// Schur complement update `initial - left * right` on row-slice matrices.
#[inline]
pub fn schur_complement_update<L: AsRef<[f64]>, R: AsRef<[f64]>, I: AsRef<[f64]>>(
    left: &[L],
    right: &[R],
    initial: &[I],
) -> Vec<Vec<f64>> {
    let rows = left.len();
    let inner = right.len();
    let width = if inner == 0 {
        0
    } else {
        right[0].as_ref().len()
    };
    let mut left_flat = Vec::with_capacity(rows * inner);
    for row in left {
        left_flat.extend_from_slice(row.as_ref());
    }
    let mut right_flat = Vec::with_capacity(inner * width);
    for row in right {
        right_flat.extend_from_slice(row.as_ref());
    }
    let mut initial_flat = Vec::with_capacity(rows * width);
    for row in initial {
        initial_flat.extend_from_slice(row.as_ref());
    }
    let flat_out =
        schur_complement_update_flat(&left_flat, &right_flat, &initial_flat, rows, inner, width);
    if width == 0 {
        return vec![Vec::new(); rows];
    }
    flat_out.chunks_exact(width).map(|c| c.to_vec()).collect()
}
