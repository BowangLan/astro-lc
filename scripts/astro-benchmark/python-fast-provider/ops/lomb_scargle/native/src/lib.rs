// Adapted from Astropy fast LS/NUFFT (BSD-3-Clause); Lightkurve amplitude normalization (MIT).
// https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/lombscargle/implementations/fast_impl.py
// https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/timeseries/periodograms/lombscargle/implementations/utils.py
// https://github.com/lightkurve/lightkurve/blob/3d79898eff31b261189bd936d4fad8d2f2e4610a/src/lightkurve/periodogram.py
// Upstream license texts: ../...
//! Ultra-fast Rust PyO3 port of lomb_scargle_core.lomb_scargle_core.
//! Implements Astropy 8 low-rank NUFFT Lomb-Scargle (rank K=15, Nfft=next_fast_length(count))
//! + Lightkurve equal-weight amplitude normalization, using 16-wide SIMD-batched radix-4/2/3
//! Stockham IFFT with final-stage pruning, cached plans/scratch buffers, and Stable ABI I/O.

use std::cell::RefCell;
use std::f64::consts::PI;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyList;

const MAX_RANK: usize = 15;
const LANES: usize = 16; // 15 active lanes + 1 zero pad -> 8 NEON f64x2 vectors, zero tail
const TWO_PI: f64 = 2.0 * PI;
const SQRT3_OVER_2: f64 = 0.86602540378443864676372317075294;

type Vec16 = [f64; LANES];

#[inline(always)]
fn sin_cos_libm(x: f64) -> (f64, f64) {
    let s = x.sin();
    let c = std::hint::black_box(x).cos();
    (s, c)
}

struct FftStage {
    radix: usize,
    m_cur: usize,
    tw_c: Vec<f64>,
    tw_s: Vec<f64>,
}

struct FftPlan {
    size: usize,
    stages: Vec<FftStage>,
}

impl FftPlan {
    fn new(size: usize) -> Self {
        let mut factors = Vec::with_capacity(16);
        let mut rem = size;
        let mut twos = 0usize;
        while rem % 2 == 0 {
            twos += 1;
            rem /= 2;
        }
        if twos % 2 == 1 {
            factors.push(2);
            twos -= 1;
        }
        for _ in 0..(twos / 2) {
            factors.push(4);
        }
        while rem % 3 == 0 {
            factors.push(3);
            rem /= 3;
        }

        let mut stages = Vec::with_capacity(factors.len());
        let mut m_cur = 1usize;
        for r in factors {
            let tw_len = if m_cur == 1 { 0 } else { m_cur * (r - 1) };
            let mut tw_c = vec![0.0; tw_len];
            let mut tw_s = vec![0.0; tw_len];
            if m_cur > 1 {
                let step_angle = TWO_PI / ((m_cur * r) as f64);
                for j in 1..r {
                    let base = (j - 1) * m_cur;
                    for k in 0..m_cur {
                        let (s, c) = sin_cos_libm(step_angle * ((j * k) as f64));
                        tw_c[base + k] = c;
                        tw_s[base + k] = s;
                    }
                }
            }
            stages.push(FftStage {
                radix: r,
                m_cur,
                tw_c,
                tw_s,
            });
            m_cur *= r;
        }
        Self { size, stages }
    }
}

struct Scratch {
    plan: Option<FftPlan>,
    t_vals: Vec<f64>,
    y_vals: Vec<f64>,
    shifted: Vec<f64>,
    centered: Vec<f64>,
    indices: Vec<usize>,
    errors: Vec<f64>,
    t_out_flat: Vec<[f64; MAX_RANK]>,
    t_out_key: (usize, usize),
    // 16-wide batched grids [size][16]
    yh_b_re: Vec<Vec16>,
    yh_b_im: Vec<Vec16>,
    w1_b_re: Vec<Vec16>,
    w1_b_im: Vec<Vec16>,
    w2_b_re: Vec<Vec16>,
    w2_b_im: Vec<Vec16>,
    // 16-wide batched FFT ping-pong buffers [size][16]
    buf_a_re: Vec<Vec16>,
    buf_a_im: Vec<Vec16>,
    buf_b_re: Vec<Vec16>,
    buf_b_im: Vec<Vec16>,
    // Pruned 16-wide outputs [count][16]
    yh_f_re: Vec<Vec16>,
    yh_f_im: Vec<Vec16>,
    w1_f_re: Vec<Vec16>,
    w1_f_im: Vec<Vec16>,
    w2_f_re: Vec<Vec16>,
    w2_f_im: Vec<Vec16>,
    // Scalar rank-1 buffers
    s_in_re: Vec<f64>,
    s_in_im: Vec<f64>,
    s_in2_re: Vec<f64>,
    s_in2_im: Vec<f64>,
    s_a_re: Vec<f64>,
    s_a_im: Vec<f64>,
    s_b_re: Vec<f64>,
    s_b_im: Vec<f64>,
    s_out_re: Vec<f64>,
    s_out_im: Vec<f64>,
    s_out2_re: Vec<f64>,
    s_out2_im: Vec<f64>,
    // Final trig sums [count]
    yh_re: Vec<f64>,
    yh_im: Vec<f64>,
    w1_re: Vec<f64>,
    w1_im: Vec<f64>,
    w2_re: Vec<f64>,
    w2_im: Vec<f64>,
    period: Vec<f64>,
    amplitude: Vec<f64>,
}

impl Scratch {
    fn new() -> Self {
        Self {
            plan: None,
            t_vals: Vec::new(),
            y_vals: Vec::new(),
            shifted: Vec::new(),
            centered: Vec::new(),
            indices: Vec::new(),
            errors: Vec::new(),
            t_out_flat: Vec::new(),
            t_out_key: (0, 0),
            yh_b_re: Vec::new(),
            yh_b_im: Vec::new(),
            w1_b_re: Vec::new(),
            w1_b_im: Vec::new(),
            w2_b_re: Vec::new(),
            w2_b_im: Vec::new(),
            buf_a_re: Vec::new(),
            buf_a_im: Vec::new(),
            buf_b_re: Vec::new(),
            buf_b_im: Vec::new(),
            yh_f_re: Vec::new(),
            yh_f_im: Vec::new(),
            w1_f_re: Vec::new(),
            w1_f_im: Vec::new(),
            w2_f_re: Vec::new(),
            w2_f_im: Vec::new(),
            s_in_re: Vec::new(),
            s_in_im: Vec::new(),
            s_in2_re: Vec::new(),
            s_in2_im: Vec::new(),
            s_a_re: Vec::new(),
            s_a_im: Vec::new(),
            s_b_re: Vec::new(),
            s_b_im: Vec::new(),
            s_out_re: Vec::new(),
            s_out_im: Vec::new(),
            s_out2_re: Vec::new(),
            s_out2_im: Vec::new(),
            yh_re: Vec::new(),
            yh_im: Vec::new(),
            w1_re: Vec::new(),
            w1_im: Vec::new(),
            w2_re: Vec::new(),
            w2_im: Vec::new(),
            period: Vec::new(),
            amplitude: Vec::new(),
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
}

const FACT: [f64; 37] = [
    1.0,
    1.0,
    2.0,
    6.0,
    24.0,
    120.0,
    720.0,
    5040.0,
    40320.0,
    362880.0,
    3628800.0,
    39916800.0,
    479001600.0,
    6227020800.0,
    87178291200.0,
    1307674368000.0,
    20922789888000.0,
    355687428096000.0,
    6402373705728000.0,
    121645100408832000.0,
    2432902008176640000.0,
    51090942171709440000.0,
    1124000727777607680000.0,
    25852016738884976640000.0,
    620448401733239439360000.0,
    15511210043330985984000000.0,
    403291461126605635584000000.0,
    10888869450418352160768000000.0,
    304888344611713860501504000000.0,
    8841761993739701954543616000000.0,
    265252859812191058636308480000000.0,
    8222838654177922817725562880000000.0,
    263130836933693530167218012160000000.0,
    8683317618811886495518194401280000000.0,
    295232799039604140847618609643520000000.0,
    10333147966386144929666651337523200000000.0,
    371993326789901217467999448150835200000000.0,
];

#[inline]
fn next_fast_length(target: usize) -> usize {
    let mut size = target.next_power_of_two();
    if (size / 16) * 9 > target {
        size = (size / 16) * 9;
    } else if (size / 128) * 81 > target {
        size = (size / 128) * 81;
    } else if (size / 4) * 3 > target {
        size = (size / 4) * 3;
    } else if (size / 32) * 27 > target {
        size = (size / 32) * 27;
    }
    size
}

#[inline]
fn build_c_matrix(rank: usize, gamma: f64, c_mat: &mut [f64; MAX_RANK * MAX_RANK]) {
    c_mat.fill(0.0);
    let arg = -gamma * PI * 0.5;
    let half_arg = 0.5 * arg;
    let neg_half_sq = -(half_arg * half_arg);

    let mut j_vals = [0.0f64; MAX_RANK];
    let mut pow_m = 1.0f64;
    for m in 0..rank {
        let mut num = pow_m;
        let mut acc = 0.0f64;
        for kk in 0..8 {
            acc += num / (FACT[kk] * FACT[m + kk]);
            num *= neg_half_sq;
        }
        j_vals[m] = acc;
        pow_m *= half_arg;
    }

    for p in 0..rank {
        for q in 0..rank {
            if ((q as isize - p as isize) & 1) != 0 {
                continue;
            }
            let m1 = (p + q) >> 1;
            let diff = q as isize - p as isize;
            let m2 = (diff.unsigned_abs()) >> 1;
            let j2 = if diff < 0 && (m2 & 1) != 0 {
                -j_vals[m2]
            } else {
                j_vals[m2]
            };
            let mut val = 4.0 * j_vals[m1] * j2;
            if p == 0 {
                val *= 0.5;
            }
            if q == 0 {
                val *= 0.5;
            }
            if (q & 3) >= 2 {
                val = -val;
            }
            c_mat[p * rank + q] = val;
        }
    }
}

/// 16-wide batched radix-4 butterfly (no twiddles, m_cur == 1).
#[inline(always)]
fn butterfly4_notw_16(
    a0r: &Vec16,
    a0i: &Vec16,
    a1r: &Vec16,
    a1i: &Vec16,
    a2r: &Vec16,
    a2i: &Vec16,
    a3r: &Vec16,
    a3i: &Vec16,
    o0r: &mut Vec16,
    o0i: &mut Vec16,
    o1r: &mut Vec16,
    o1i: &mut Vec16,
    o2r: &mut Vec16,
    o2i: &mut Vec16,
    o3r: &mut Vec16,
    o3i: &mut Vec16,
) {
    for p in 0..LANES {
        let x0r = a0r[p];
        let x0i = a0i[p];
        let x1r = a1r[p];
        let x1i = a1i[p];
        let x2r = a2r[p];
        let x2i = a2i[p];
        let x3r = a3r[p];
        let x3i = a3i[p];
        let s0r = x0r + x2r;
        let s0i = x0i + x2i;
        let d0r = x0r - x2r;
        let d0i = x0i - x2i;
        let s1r = x1r + x3r;
        let s1i = x1i + x3i;
        let d1r = x1r - x3r;
        let d1i = x1i - x3i;
        o0r[p] = s0r + s1r;
        o0i[p] = s0i + s1i;
        o1r[p] = d0r - d1i;
        o1i[p] = d0i + d1r;
        o2r[p] = s0r - s1r;
        o2i[p] = s0i - s1i;
        o3r[p] = d0r + d1i;
        o3i[p] = d0i - d1r;
    }
}

/// 16-wide batched radix-4 butterfly with scalar twiddles.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn butterfly4_tw_16(
    a0r: &Vec16,
    a0i: &Vec16,
    a1r: &Vec16,
    a1i: &Vec16,
    a2r: &Vec16,
    a2i: &Vec16,
    a3r: &Vec16,
    a3i: &Vec16,
    c1: f64,
    s1: f64,
    c2: f64,
    s2: f64,
    c3: f64,
    s3: f64,
    o0r: &mut Vec16,
    o0i: &mut Vec16,
    o1r: &mut Vec16,
    o1i: &mut Vec16,
    o2r: &mut Vec16,
    o2i: &mut Vec16,
    o3r: &mut Vec16,
    o3i: &mut Vec16,
) {
    for p in 0..LANES {
        let x0r = a0r[p];
        let x0i = a0i[p];
        let b1r = a1r[p];
        let b1i = a1i[p];
        let b2r = a2r[p];
        let b2i = a2i[p];
        let b3r = a3r[p];
        let b3i = a3i[p];
        let x1r = b1r * c1 - b1i * s1;
        let x1i = b1r * s1 + b1i * c1;
        let x2r = b2r * c2 - b2i * s2;
        let x2i = b2r * s2 + b2i * c2;
        let x3r = b3r * c3 - b3i * s3;
        let x3i = b3r * s3 + b3i * c3;
        let s0r = x0r + x2r;
        let s0i = x0i + x2i;
        let d0r = x0r - x2r;
        let d0i = x0i - x2i;
        let s1r = x1r + x3r;
        let s1i = x1i + x3i;
        let d1r = x1r - x3r;
        let d1i = x1i - x3i;
        o0r[p] = s0r + s1r;
        o0i[p] = s0i + s1i;
        o1r[p] = d0r - d1i;
        o1i[p] = d0i + d1r;
        o2r[p] = s0r - s1r;
        o2i[p] = s0i - s1i;
        o3r[p] = d0r + d1i;
        o3i[p] = d0i - d1r;
    }
}

/// 16-wide batched Stockham mixed-radix (4, 2, 3) unnormalized IFFT, pruning final stage to `0..count`.
fn ifft_batched16_pruned(
    plan: &FftPlan,
    in_re: &[Vec16],
    in_im: &[Vec16],
    buf_a_re: &mut [Vec16],
    buf_a_im: &mut [Vec16],
    buf_b_re: &mut [Vec16],
    buf_b_im: &mut [Vec16],
    out_re: &mut [Vec16],
    out_im: &mut [Vec16],
    count: usize,
) {
    let size = plan.size;
    let num_stages = plan.stages.len();

    let mut src_is_in = true;
    let mut src_is_a = false;

    for (stage_idx, stage) in plan.stages.iter().enumerate() {
        let is_last = stage_idx + 1 == num_stages;
        let r = stage.radix;
        let m_cur = stage.m_cur;
        let l_cur = size / (r * m_cur);

        let (src_re, src_im, dst_re, dst_im): (&[Vec16], &[Vec16], &mut [Vec16], &mut [Vec16]) =
            if src_is_in {
                if is_last {
                    (in_re, in_im, out_re, out_im)
                } else {
                    (in_re, in_im, buf_a_re, buf_a_im)
                }
            } else if src_is_a {
                if is_last {
                    (buf_a_re, buf_a_im, out_re, out_im)
                } else {
                    (buf_a_re, buf_a_im, buf_b_re, buf_b_im)
                }
            } else if is_last {
                (buf_b_re, buf_b_im, out_re, out_im)
            } else {
                (buf_b_re, buf_b_im, buf_a_re, buf_a_im)
            };

        if is_last {
            match r {
                4 => {
                    let q1 = m_cur;
                    let q2 = 2 * m_cur;
                    let q3 = 3 * m_cur;
                    if m_cur == 1 {
                        let mut o0r = [0.0; LANES];
                        let mut o0i = [0.0; LANES];
                        let mut o1r = [0.0; LANES];
                        let mut o1i = [0.0; LANES];
                        let mut o2r = [0.0; LANES];
                        let mut o2i = [0.0; LANES];
                        let mut o3r = [0.0; LANES];
                        let mut o3i = [0.0; LANES];
                        butterfly4_notw_16(
                            &src_re[0],
                            &src_im[0],
                            &src_re[1],
                            &src_im[1],
                            &src_re[2],
                            &src_im[2],
                            &src_re[3],
                            &src_im[3],
                            &mut o0r,
                            &mut o0i,
                            &mut o1r,
                            &mut o1i,
                            &mut o2r,
                            &mut o2i,
                            &mut o3r,
                            &mut o3i,
                        );
                        if count > 0 {
                            dst_re[0] = o0r;
                            dst_im[0] = o0i;
                        }
                        if count > 1 {
                            dst_re[1] = o1r;
                            dst_im[1] = o1i;
                        }
                        if count > 2 {
                            dst_re[2] = o2r;
                            dst_im[2] = o2i;
                        }
                        if count > 3 {
                            dst_re[3] = o3r;
                            dst_im[3] = o3i;
                        }
                    } else if count == size {
                        let tw1_c = &stage.tw_c[0..m_cur];
                        let tw1_s = &stage.tw_s[0..m_cur];
                        let tw2_c = &stage.tw_c[m_cur..2 * m_cur];
                        let tw2_s = &stage.tw_s[m_cur..2 * m_cur];
                        let tw3_c = &stage.tw_c[2 * m_cur..3 * m_cur];
                        let tw3_s = &stage.tw_s[2 * m_cur..3 * m_cur];
                        let (d_re_h, d_re_t) = dst_re.split_at_mut(2 * m_cur);
                        let (d0_re, d1_re) = d_re_h.split_at_mut(m_cur);
                        let (d2_re, d3_re) = d_re_t.split_at_mut(m_cur);
                        let (d_im_h, d_im_t) = dst_im.split_at_mut(2 * m_cur);
                        let (d0_im, d1_im) = d_im_h.split_at_mut(m_cur);
                        let (d2_im, d3_im) = d_im_t.split_at_mut(m_cur);
                        for kk in 0..m_cur {
                            butterfly4_tw_16(
                                &src_re[kk],
                                &src_im[kk],
                                &src_re[q1 + kk],
                                &src_im[q1 + kk],
                                &src_re[q2 + kk],
                                &src_im[q2 + kk],
                                &src_re[q3 + kk],
                                &src_im[q3 + kk],
                                tw1_c[kk],
                                tw1_s[kk],
                                tw2_c[kk],
                                tw2_s[kk],
                                tw3_c[kk],
                                tw3_s[kk],
                                &mut d0_re[kk],
                                &mut d0_im[kk],
                                &mut d1_re[kk],
                                &mut d1_im[kk],
                                &mut d2_re[kk],
                                &mut d2_im[kk],
                                &mut d3_re[kk],
                                &mut d3_im[kk],
                            );
                        }
                    } else if count <= m_cur {
                        let tw1_c = &stage.tw_c[0..count];
                        let tw1_s = &stage.tw_s[0..count];
                        let tw2_c = &stage.tw_c[m_cur..m_cur + count];
                        let tw2_s = &stage.tw_s[m_cur..m_cur + count];
                        let tw3_c = &stage.tw_c[2 * m_cur..2 * m_cur + count];
                        let tw3_s = &stage.tw_s[2 * m_cur..2 * m_cur + count];
                        for kk in 0..count {
                            let c1 = tw1_c[kk];
                            let s1 = tw1_s[kk];
                            let c2 = tw2_c[kk];
                            let s2 = tw2_s[kk];
                            let c3 = tw3_c[kk];
                            let s3 = tw3_s[kk];
                            let a0r = &src_re[kk];
                            let a0i = &src_im[kk];
                            let a1r = &src_re[q1 + kk];
                            let a1i = &src_im[q1 + kk];
                            let a2r = &src_re[q2 + kk];
                            let a2i = &src_im[q2 + kk];
                            let a3r = &src_re[q3 + kk];
                            let a3i = &src_im[q3 + kk];
                            let o0r = &mut dst_re[kk];
                            let o0i = &mut dst_im[kk];
                            for p in 0..LANES {
                                let x0r = a0r[p];
                                let x0i = a0i[p];
                                let x1r = a1r[p] * c1 - a1i[p] * s1;
                                let x1i = a1r[p] * s1 + a1i[p] * c1;
                                let x2r = a2r[p] * c2 - a2i[p] * s2;
                                let x2i = a2r[p] * s2 + a2i[p] * c2;
                                let x3r = a3r[p] * c3 - a3i[p] * s3;
                                let x3i = a3r[p] * s3 + a3i[p] * c3;
                                o0r[p] = (x0r + x2r) + (x1r + x3r);
                                o0i[p] = (x0i + x2i) + (x1i + x3i);
                            }
                        }
                    } else {
                        let tw1_c = &stage.tw_c[0..m_cur];
                        let tw1_s = &stage.tw_s[0..m_cur];
                        let tw2_c = &stage.tw_c[m_cur..2 * m_cur];
                        let tw2_s = &stage.tw_s[m_cur..2 * m_cur];
                        let tw3_c = &stage.tw_c[2 * m_cur..3 * m_cur];
                        let tw3_s = &stage.tw_s[2 * m_cur..3 * m_cur];
                        let mut o0r = [0.0; LANES];
                        let mut o0i = [0.0; LANES];
                        let mut o1r = [0.0; LANES];
                        let mut o1i = [0.0; LANES];
                        let mut o2r = [0.0; LANES];
                        let mut o2i = [0.0; LANES];
                        let mut o3r = [0.0; LANES];
                        let mut o3i = [0.0; LANES];
                        for kk in 0..m_cur {
                            butterfly4_tw_16(
                                &src_re[kk],
                                &src_im[kk],
                                &src_re[q1 + kk],
                                &src_im[q1 + kk],
                                &src_re[q2 + kk],
                                &src_im[q2 + kk],
                                &src_re[q3 + kk],
                                &src_im[q3 + kk],
                                tw1_c[kk],
                                tw1_s[kk],
                                tw2_c[kk],
                                tw2_s[kk],
                                tw3_c[kk],
                                tw3_s[kk],
                                &mut o0r,
                                &mut o0i,
                                &mut o1r,
                                &mut o1i,
                                &mut o2r,
                                &mut o2i,
                                &mut o3r,
                                &mut o3i,
                            );
                            dst_re[kk] = o0r;
                            dst_im[kk] = o0i;
                            if q1 + kk < count {
                                dst_re[q1 + kk] = o1r;
                                dst_im[q1 + kk] = o1i;
                            }
                            if q2 + kk < count {
                                dst_re[q2 + kk] = o2r;
                                dst_im[q2 + kk] = o2i;
                            }
                            if q3 + kk < count {
                                dst_re[q3 + kk] = o3r;
                                dst_im[q3 + kk] = o3i;
                            }
                        }
                    }
                }
                2 => {
                    let half = m_cur;
                    if m_cur == 1 {
                        let a0r = &src_re[0];
                        let a0i = &src_im[0];
                        let a1r = &src_re[1];
                        let a1i = &src_im[1];
                        if count > 0 {
                            for p in 0..LANES {
                                dst_re[0][p] = a0r[p] + a1r[p];
                                dst_im[0][p] = a0i[p] + a1i[p];
                            }
                        }
                        if count > 1 {
                            for p in 0..LANES {
                                dst_re[1][p] = a0r[p] - a1r[p];
                                dst_im[1][p] = a0i[p] - a1i[p];
                            }
                        }
                    } else {
                        let tw_c = &stage.tw_c;
                        let tw_s = &stage.tw_s;
                        for kk in 0..m_cur {
                            let tc = tw_c[kk];
                            let ts = tw_s[kk];
                            let a0r = &src_re[kk];
                            let a0i = &src_im[kk];
                            let a1r = &src_re[half + kk];
                            let a1i = &src_im[half + kk];
                            if half + kk < count {
                                let (d0r, d1r) = dst_re.split_at_mut(half);
                                let (d0i, d1i) = dst_im.split_at_mut(half);
                                let o0r = &mut d0r[kk];
                                let o0i = &mut d0i[kk];
                                let o1r = &mut d1r[kk];
                                let o1i = &mut d1i[kk];
                                for p in 0..LANES {
                                    let tr = a1r[p] * tc - a1i[p] * ts;
                                    let ti = a1r[p] * ts + a1i[p] * tc;
                                    o0r[p] = a0r[p] + tr;
                                    o0i[p] = a0i[p] + ti;
                                    o1r[p] = a0r[p] - tr;
                                    o1i[p] = a0i[p] - ti;
                                }
                            } else if kk < count {
                                let o0r = &mut dst_re[kk];
                                let o0i = &mut dst_im[kk];
                                for p in 0..LANES {
                                    let tr = a1r[p] * tc - a1i[p] * ts;
                                    let ti = a1r[p] * ts + a1i[p] * tc;
                                    o0r[p] = a0r[p] + tr;
                                    o0i[p] = a0i[p] + ti;
                                }
                            }
                        }
                    }
                }
                3 => {
                    let third = m_cur;
                    let two_third = 2 * m_cur;
                    if m_cur == 1 {
                        let a0r = &src_re[0];
                        let a0i = &src_im[0];
                        let a1r = &src_re[1];
                        let a1i = &src_im[1];
                        let a2r = &src_re[2];
                        let a2i = &src_im[2];
                        for p in 0..LANES {
                            let t1r = a1r[p] + a2r[p];
                            let t1i = a1i[p] + a2i[p];
                            let t2r = a0r[p] - 0.5 * t1r;
                            let t2i = a0i[p] - 0.5 * t1i;
                            let t3r = SQRT3_OVER_2 * (a1r[p] - a2r[p]);
                            let t3i = SQRT3_OVER_2 * (a1i[p] - a2i[p]);
                            if count > 0 {
                                dst_re[0][p] = a0r[p] + t1r;
                                dst_im[0][p] = a0i[p] + t1i;
                            }
                            if count > 1 {
                                dst_re[1][p] = t2r - t3i;
                                dst_im[1][p] = t2i + t3r;
                            }
                            if count > 2 {
                                dst_re[2][p] = t2r + t3i;
                                dst_im[2][p] = t2i - t3r;
                            }
                        }
                    } else {
                        let tw1_c = &stage.tw_c[0..m_cur];
                        let tw1_s = &stage.tw_s[0..m_cur];
                        let tw2_c = &stage.tw_c[m_cur..2 * m_cur];
                        let tw2_s = &stage.tw_s[m_cur..2 * m_cur];
                        let mut o0r = [0.0; LANES];
                        let mut o0i = [0.0; LANES];
                        let mut o1r = [0.0; LANES];
                        let mut o1i = [0.0; LANES];
                        let mut o2r = [0.0; LANES];
                        let mut o2i = [0.0; LANES];
                        for kk in 0..m_cur {
                            let c1 = tw1_c[kk];
                            let s1 = tw1_s[kk];
                            let c2 = tw2_c[kk];
                            let s2 = tw2_s[kk];
                            let a0r = &src_re[kk];
                            let a0i = &src_im[kk];
                            let a1r = &src_re[third + kk];
                            let a1i = &src_im[third + kk];
                            let a2r = &src_re[two_third + kk];
                            let a2i = &src_im[two_third + kk];
                            for p in 0..LANES {
                                let x0r = a0r[p];
                                let x0i = a0i[p];
                                let x1r = a1r[p] * c1 - a1i[p] * s1;
                                let x1i = a1r[p] * s1 + a1i[p] * c1;
                                let x2r = a2r[p] * c2 - a2i[p] * s2;
                                let x2i = a2r[p] * s2 + a2i[p] * c2;
                                let t1r = x1r + x2r;
                                let t1i = x1i + x2i;
                                let t2r = x0r - 0.5 * t1r;
                                let t2i = x0i - 0.5 * t1i;
                                let t3r = SQRT3_OVER_2 * (x1r - x2r);
                                let t3i = SQRT3_OVER_2 * (x1i - x2i);
                                o0r[p] = x0r + t1r;
                                o0i[p] = x0i + t1i;
                                o1r[p] = t2r - t3i;
                                o1i[p] = t2i + t3r;
                                o2r[p] = t2r + t3i;
                                o2i[p] = t2i - t3r;
                            }
                            if kk < count {
                                dst_re[kk] = o0r;
                                dst_im[kk] = o0i;
                            }
                            if third + kk < count {
                                dst_re[third + kk] = o1r;
                                dst_im[third + kk] = o1i;
                            }
                            if two_third + kk < count {
                                dst_re[two_third + kk] = o2r;
                                dst_im[two_third + kk] = o2i;
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
            return;
        }

        // Non-final Stockham stages.
        match r {
            4 => {
                let q1 = size / 4;
                let q2 = 2 * q1;
                let q3 = 3 * q1;
                if m_cur == 1 {
                    for jj in 0..l_cur {
                        let ob = jj * 4;
                        let (d_re_h, d_re_t) = dst_re[ob..ob + 4].split_at_mut(2);
                        let (d0_re, d1_re) = d_re_h.split_at_mut(1);
                        let (d2_re, d3_re) = d_re_t.split_at_mut(1);
                        let (d_im_h, d_im_t) = dst_im[ob..ob + 4].split_at_mut(2);
                        let (d0_im, d1_im) = d_im_h.split_at_mut(1);
                        let (d2_im, d3_im) = d_im_t.split_at_mut(1);
                        butterfly4_notw_16(
                            &src_re[jj],
                            &src_im[jj],
                            &src_re[q1 + jj],
                            &src_im[q1 + jj],
                            &src_re[q2 + jj],
                            &src_im[q2 + jj],
                            &src_re[q3 + jj],
                            &src_im[q3 + jj],
                            &mut d0_re[0],
                            &mut d0_im[0],
                            &mut d1_re[0],
                            &mut d1_im[0],
                            &mut d2_re[0],
                            &mut d2_im[0],
                            &mut d3_re[0],
                            &mut d3_im[0],
                        );
                    }
                } else {
                    let tw1_c = &stage.tw_c[0..m_cur];
                    let tw1_s = &stage.tw_s[0..m_cur];
                    let tw2_c = &stage.tw_c[m_cur..2 * m_cur];
                    let tw2_s = &stage.tw_s[m_cur..2 * m_cur];
                    let tw3_c = &stage.tw_c[2 * m_cur..3 * m_cur];
                    let tw3_s = &stage.tw_s[2 * m_cur..3 * m_cur];
                    let m4 = 4 * m_cur;
                    for jj in 0..l_cur {
                        let in0 = jj * m_cur;
                        let in1 = in0 + q1;
                        let in2 = in0 + q2;
                        let in3 = in0 + q3;
                        let out0 = jj * m4;
                        let (d_re_h, d_re_t) = dst_re[out0..out0 + m4].split_at_mut(2 * m_cur);
                        let (d0_re, d1_re) = d_re_h.split_at_mut(m_cur);
                        let (d2_re, d3_re) = d_re_t.split_at_mut(m_cur);
                        let (d_im_h, d_im_t) = dst_im[out0..out0 + m4].split_at_mut(2 * m_cur);
                        let (d0_im, d1_im) = d_im_h.split_at_mut(m_cur);
                        let (d2_im, d3_im) = d_im_t.split_at_mut(m_cur);
                        for kk in 0..m_cur {
                            butterfly4_tw_16(
                                &src_re[in0 + kk],
                                &src_im[in0 + kk],
                                &src_re[in1 + kk],
                                &src_im[in1 + kk],
                                &src_re[in2 + kk],
                                &src_im[in2 + kk],
                                &src_re[in3 + kk],
                                &src_im[in3 + kk],
                                tw1_c[kk],
                                tw1_s[kk],
                                tw2_c[kk],
                                tw2_s[kk],
                                tw3_c[kk],
                                tw3_s[kk],
                                &mut d0_re[kk],
                                &mut d0_im[kk],
                                &mut d1_re[kk],
                                &mut d1_im[kk],
                                &mut d2_re[kk],
                                &mut d2_im[kk],
                                &mut d3_re[kk],
                                &mut d3_im[kk],
                            );
                        }
                    }
                }
            }
            2 => {
                let half = size / 2;
                if m_cur == 1 {
                    for jj in 0..l_cur {
                        let ob = jj * 2;
                        let (d0r, d1r) = dst_re[ob..ob + 2].split_at_mut(1);
                        let (d0i, d1i) = dst_im[ob..ob + 2].split_at_mut(1);
                        let a0r = &src_re[jj];
                        let a0i = &src_im[jj];
                        let a1r = &src_re[half + jj];
                        let a1i = &src_im[half + jj];
                        for p in 0..LANES {
                            d0r[0][p] = a0r[p] + a1r[p];
                            d0i[0][p] = a0i[p] + a1i[p];
                            d1r[0][p] = a0r[p] - a1r[p];
                            d1i[0][p] = a0i[p] - a1i[p];
                        }
                    }
                } else {
                    let tw_c = &stage.tw_c;
                    let tw_s = &stage.tw_s;
                    let m2 = 2 * m_cur;
                    for jj in 0..l_cur {
                        let in0 = jj * m_cur;
                        let in1 = in0 + half;
                        let out0 = jj * m2;
                        let (d0_re, d1_re) = dst_re[out0..out0 + m2].split_at_mut(m_cur);
                        let (d0_im, d1_im) = dst_im[out0..out0 + m2].split_at_mut(m_cur);
                        for kk in 0..m_cur {
                            let tc = tw_c[kk];
                            let ts = tw_s[kk];
                            let a0r = &src_re[in0 + kk];
                            let a0i = &src_im[in0 + kk];
                            let a1r = &src_re[in1 + kk];
                            let a1i = &src_im[in1 + kk];
                            let o0r = &mut d0_re[kk];
                            let o0i = &mut d0_im[kk];
                            let o1r = &mut d1_re[kk];
                            let o1i = &mut d1_im[kk];
                            for p in 0..LANES {
                                let tr = a1r[p] * tc - a1i[p] * ts;
                                let ti = a1r[p] * ts + a1i[p] * tc;
                                o0r[p] = a0r[p] + tr;
                                o0i[p] = a0i[p] + ti;
                                o1r[p] = a0r[p] - tr;
                                o1i[p] = a0i[p] - ti;
                            }
                        }
                    }
                }
            }
            3 => {
                let third = size / 3;
                let two_third = 2 * third;
                if m_cur == 1 {
                    for jj in 0..l_cur {
                        let ob = jj * 3;
                        let (d0r, d_rest_r) = dst_re[ob..ob + 3].split_at_mut(1);
                        let (d1r, d2r) = d_rest_r.split_at_mut(1);
                        let (d0i, d_rest_i) = dst_im[ob..ob + 3].split_at_mut(1);
                        let (d1i, d2i) = d_rest_i.split_at_mut(1);
                        let a0r = &src_re[jj];
                        let a0i = &src_im[jj];
                        let a1r = &src_re[third + jj];
                        let a1i = &src_im[third + jj];
                        let a2r = &src_re[two_third + jj];
                        let a2i = &src_im[two_third + jj];
                        for p in 0..LANES {
                            let t1r = a1r[p] + a2r[p];
                            let t1i = a1i[p] + a2i[p];
                            let t2r = a0r[p] - 0.5 * t1r;
                            let t2i = a0i[p] - 0.5 * t1i;
                            let t3r = SQRT3_OVER_2 * (a1r[p] - a2r[p]);
                            let t3i = SQRT3_OVER_2 * (a1i[p] - a2i[p]);
                            d0r[0][p] = a0r[p] + t1r;
                            d0i[0][p] = a0i[p] + t1i;
                            d1r[0][p] = t2r - t3i;
                            d1i[0][p] = t2i + t3r;
                            d2r[0][p] = t2r + t3i;
                            d2i[0][p] = t2i - t3r;
                        }
                    }
                } else {
                    let tw1_c = &stage.tw_c[0..m_cur];
                    let tw1_s = &stage.tw_s[0..m_cur];
                    let tw2_c = &stage.tw_c[m_cur..2 * m_cur];
                    let tw2_s = &stage.tw_s[m_cur..2 * m_cur];
                    let m3 = 3 * m_cur;
                    for jj in 0..l_cur {
                        let in0 = jj * m_cur;
                        let in1 = in0 + third;
                        let in2 = in0 + two_third;
                        let out0 = jj * m3;
                        let (d0_re, d_re_rest) = dst_re[out0..out0 + m3].split_at_mut(m_cur);
                        let (d1_re, d2_re) = d_re_rest.split_at_mut(m_cur);
                        let (d0_im, d_im_rest) = dst_im[out0..out0 + m3].split_at_mut(m_cur);
                        let (d1_im, d2_im) = d_im_rest.split_at_mut(m_cur);
                        for kk in 0..m_cur {
                            let c1 = tw1_c[kk];
                            let s1 = tw1_s[kk];
                            let c2 = tw2_c[kk];
                            let s2 = tw2_s[kk];
                            let a0r = &src_re[in0 + kk];
                            let a0i = &src_im[in0 + kk];
                            let a1r = &src_re[in1 + kk];
                            let a1i = &src_im[in1 + kk];
                            let a2r = &src_re[in2 + kk];
                            let a2i = &src_im[in2 + kk];
                            let o0r = &mut d0_re[kk];
                            let o0i = &mut d0_im[kk];
                            let o1r = &mut d1_re[kk];
                            let o1i = &mut d1_im[kk];
                            let o2r = &mut d2_re[kk];
                            let o2i = &mut d2_im[kk];
                            for p in 0..LANES {
                                let x0r = a0r[p];
                                let x0i = a0i[p];
                                let x1r = a1r[p] * c1 - a1i[p] * s1;
                                let x1i = a1r[p] * s1 + a1i[p] * c1;
                                let x2r = a2r[p] * c2 - a2i[p] * s2;
                                let x2i = a2r[p] * s2 + a2i[p] * c2;
                                let t1r = x1r + x2r;
                                let t1i = x1i + x2i;
                                let t2r = x0r - 0.5 * t1r;
                                let t2i = x0i - 0.5 * t1i;
                                let t3r = SQRT3_OVER_2 * (x1r - x2r);
                                let t3i = SQRT3_OVER_2 * (x1i - x2i);
                                o0r[p] = x0r + t1r;
                                o0i[p] = x0i + t1i;
                                o1r[p] = t2r - t3i;
                                o1i[p] = t2i + t3r;
                                o2r[p] = t2r + t3i;
                                o2i[p] = t2i - t3r;
                            }
                        }
                    }
                }
            }
            _ => unreachable!(),
        }

        if src_is_in {
            src_is_in = false;
            src_is_a = true;
        } else {
            src_is_a = !src_is_a;
        }
    }
}

/// Scalar 1-lane Stockham IFFT for the rare rank == 1 (uniform grid) case.
fn ifft_scalar_pruned(
    plan: &FftPlan,
    in_re: &[f64],
    in_im: &[f64],
    buf_a_re: &mut [f64],
    buf_a_im: &mut [f64],
    buf_b_re: &mut [f64],
    buf_b_im: &mut [f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    count: usize,
) {
    let size = plan.size;
    let num_stages = plan.stages.len();
    let mut src_is_in = true;
    let mut src_is_a = false;

    for (stage_idx, stage) in plan.stages.iter().enumerate() {
        let is_last = stage_idx + 1 == num_stages;
        let r = stage.radix;
        let m_cur = stage.m_cur;
        let l_cur = size / (r * m_cur);

        let (src_re, src_im, dst_re, dst_im): (&[f64], &[f64], &mut [f64], &mut [f64]) =
            if src_is_in {
                if is_last {
                    (in_re, in_im, out_re, out_im)
                } else {
                    (in_re, in_im, buf_a_re, buf_a_im)
                }
            } else if src_is_a {
                if is_last {
                    (buf_a_re, buf_a_im, out_re, out_im)
                } else {
                    (buf_a_re, buf_a_im, buf_b_re, buf_b_im)
                }
            } else if is_last {
                (buf_b_re, buf_b_im, out_re, out_im)
            } else {
                (buf_b_re, buf_b_im, buf_a_re, buf_a_im)
            };

        let write_out = |dst_r: &mut [f64], dst_i: &mut [f64], idx: usize, vr: f64, vi: f64| {
            if !is_last || idx < count {
                dst_r[idx] = vr;
                dst_i[idx] = vi;
            }
        };

        match r {
            4 => {
                let q1 = size / 4;
                let q2 = 2 * q1;
                let q3 = 3 * q1;
                for jj in 0..l_cur {
                    let in0 = jj * m_cur;
                    let out0 = jj * 4 * m_cur;
                    for kk in 0..m_cur {
                        let x0r = src_re[in0 + kk];
                        let x0i = src_im[in0 + kk];
                        let (x1r, x1i, x2r, x2i, x3r, x3i) = if m_cur == 1 {
                            (
                                src_re[in0 + q1],
                                src_im[in0 + q1],
                                src_re[in0 + q2],
                                src_im[in0 + q2],
                                src_re[in0 + q3],
                                src_im[in0 + q3],
                            )
                        } else {
                            let b1r = src_re[in0 + q1 + kk];
                            let b1i = src_im[in0 + q1 + kk];
                            let b2r = src_re[in0 + q2 + kk];
                            let b2i = src_im[in0 + q2 + kk];
                            let b3r = src_re[in0 + q3 + kk];
                            let b3i = src_im[in0 + q3 + kk];
                            let c1 = stage.tw_c[kk];
                            let s1 = stage.tw_s[kk];
                            let c2 = stage.tw_c[m_cur + kk];
                            let s2 = stage.tw_s[m_cur + kk];
                            let c3 = stage.tw_c[2 * m_cur + kk];
                            let s3 = stage.tw_s[2 * m_cur + kk];
                            (
                                b1r * c1 - b1i * s1,
                                b1r * s1 + b1i * c1,
                                b2r * c2 - b2i * s2,
                                b2r * s2 + b2i * c2,
                                b3r * c3 - b3i * s3,
                                b3r * s3 + b3i * c3,
                            )
                        };
                        let s0r = x0r + x2r;
                        let s0i = x0i + x2i;
                        let d0r = x0r - x2r;
                        let d0i = x0i - x2i;
                        let s1r = x1r + x3r;
                        let s1i = x1i + x3i;
                        let d1r = x1r - x3r;
                        let d1i = x1i - x3i;
                        write_out(dst_re, dst_im, out0 + kk, s0r + s1r, s0i + s1i);
                        write_out(dst_re, dst_im, out0 + m_cur + kk, d0r - d1i, d0i + d1r);
                        write_out(dst_re, dst_im, out0 + 2 * m_cur + kk, s0r - s1r, s0i - s1i);
                        write_out(dst_re, dst_im, out0 + 3 * m_cur + kk, d0r + d1i, d0i - d1r);
                    }
                }
            }
            2 => {
                let half = size / 2;
                for jj in 0..l_cur {
                    let in0 = jj * m_cur;
                    let out0 = jj * 2 * m_cur;
                    for kk in 0..m_cur {
                        let ar = src_re[in0 + kk];
                        let ai = src_im[in0 + kk];
                        let (tr, ti) = if m_cur == 1 {
                            (src_re[in0 + half], src_im[in0 + half])
                        } else {
                            let br = src_re[in0 + half + kk];
                            let bi = src_im[in0 + half + kk];
                            let tc = stage.tw_c[kk];
                            let ts = stage.tw_s[kk];
                            (br * tc - bi * ts, br * ts + bi * tc)
                        };
                        write_out(dst_re, dst_im, out0 + kk, ar + tr, ai + ti);
                        write_out(dst_re, dst_im, out0 + m_cur + kk, ar - tr, ai - ti);
                    }
                }
            }
            3 => {
                let third = size / 3;
                let two_third = 2 * third;
                for jj in 0..l_cur {
                    let in0 = jj * m_cur;
                    let out0 = jj * 3 * m_cur;
                    for kk in 0..m_cur {
                        let x0r = src_re[in0 + kk];
                        let x0i = src_im[in0 + kk];
                        let (x1r, x1i, x2r, x2i) = if m_cur == 1 {
                            (
                                src_re[in0 + third],
                                src_im[in0 + third],
                                src_re[in0 + two_third],
                                src_im[in0 + two_third],
                            )
                        } else {
                            let b1r = src_re[in0 + third + kk];
                            let b1i = src_im[in0 + third + kk];
                            let b2r = src_re[in0 + two_third + kk];
                            let b2i = src_im[in0 + two_third + kk];
                            let c1 = stage.tw_c[kk];
                            let s1 = stage.tw_s[kk];
                            let c2 = stage.tw_c[m_cur + kk];
                            let s2 = stage.tw_s[m_cur + kk];
                            (
                                b1r * c1 - b1i * s1,
                                b1r * s1 + b1i * c1,
                                b2r * c2 - b2i * s2,
                                b2r * s2 + b2i * c2,
                            )
                        };
                        let t1r = x1r + x2r;
                        let t1i = x1i + x2i;
                        let t2r = x0r - 0.5 * t1r;
                        let t2i = x0i - 0.5 * t1i;
                        let t3r = SQRT3_OVER_2 * (x1r - x2r);
                        let t3i = SQRT3_OVER_2 * (x1i - x2i);
                        write_out(dst_re, dst_im, out0 + kk, x0r + t1r, x0i + t1i);
                        write_out(dst_re, dst_im, out0 + m_cur + kk, t2r - t3i, t2i + t3r);
                        write_out(dst_re, dst_im, out0 + 2 * m_cur + kk, t2r + t3i, t2i - t3r);
                    }
                }
            }
            _ => unreachable!(),
        }

        if src_is_in {
            src_is_in = false;
            src_is_a = true;
        } else {
            src_is_a = !src_is_a;
        }
    }
}

/// Fast extraction of a Python float list into a reusable Vec<f64> using Stable ABI calls.
fn extract_f64_sequence(obj: &Bound<'_, PyAny>, out: &mut Vec<f64>) -> PyResult<()> {
    out.clear();
    if obj.is_instance_of::<PyList>() {
        let ptr = obj.as_ptr();
        unsafe {
            let len = ffi::PyList_Size(ptr);
            if len < 0 {
                return Err(PyErr::fetch(obj.py()));
            }
            let n = len as usize;
            out.reserve(n);
            for i in 0..len {
                let item = ffi::PyList_GetItem(ptr, i);
                if item.is_null() {
                    return Err(PyErr::fetch(obj.py()));
                }
                let val = ffi::PyFloat_AsDouble(item);
                if val == -1.0 && !ffi::PyErr_Occurred().is_null() {
                    return Err(PyErr::fetch(obj.py()));
                }
                out.push(val);
            }
        }
        Ok(())
    } else {
        let v: Vec<f64> = obj.extract()?;
        out.extend_from_slice(&v);
        Ok(())
    }
}

/// Fast construction of a Python tuple (list[float], list[float]) using Stable ABI calls.
fn build_py_result_tuple(py: Python<'_>, a: &[f64], b: &[f64]) -> PyResult<Py<PyAny>> {
    unsafe {
        let list_a = ffi::PyList_New(a.len() as ffi::Py_ssize_t);
        if list_a.is_null() {
            return Err(PyErr::fetch(py));
        }
        for (i, &val) in a.iter().enumerate() {
            let f = ffi::PyFloat_FromDouble(val);
            if f.is_null() {
                ffi::Py_DECREF(list_a);
                return Err(PyErr::fetch(py));
            }
            ffi::PyList_SetItem(list_a, i as ffi::Py_ssize_t, f);
        }

        let list_b = ffi::PyList_New(b.len() as ffi::Py_ssize_t);
        if list_b.is_null() {
            ffi::Py_DECREF(list_a);
            return Err(PyErr::fetch(py));
        }
        for (i, &val) in b.iter().enumerate() {
            let f = ffi::PyFloat_FromDouble(val);
            if f.is_null() {
                ffi::Py_DECREF(list_a);
                ffi::Py_DECREF(list_b);
                return Err(PyErr::fetch(py));
            }
            ffi::PyList_SetItem(list_b, i as ffi::Py_ssize_t, f);
        }

        let tup = ffi::PyTuple_New(2);
        if tup.is_null() {
            ffi::Py_DECREF(list_a);
            ffi::Py_DECREF(list_b);
            return Err(PyErr::fetch(py));
        }
        ffi::PyTuple_SetItem(tup, 0, list_a);
        ffi::PyTuple_SetItem(tup, 1, list_b);
        Ok(Bound::from_owned_ptr(py, tup).unbind())
    }
}

fn empty_result(py: Python<'_>) -> PyResult<Py<PyAny>> {
    build_py_result_tuple(py, &[], &[])
}

#[pyfunction]
fn lomb_scargle_core(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    flux: &Bound<'_, PyAny>,
    min_period: f64,
    max_period: f64,
    frequency_factor: f64,
) -> PyResult<Py<PyAny>> {
    SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();

        extract_f64_sequence(time, &mut s.shifted)?;
        extract_f64_sequence(flux, &mut s.centered)?;

        let raw_len = s.shifted.len();
        if raw_len != s.centered.len() || raw_len < 3 {
            return empty_result(py);
        }
        if !min_period.is_finite() || !max_period.is_finite() || !frequency_factor.is_finite() {
            return empty_result(py);
        }
        if min_period <= 0.0 || max_period <= min_period || frequency_factor <= 0.0 {
            return empty_result(py);
        }

        s.t_vals.clear();
        s.y_vals.clear();
        s.t_vals.reserve(raw_len);
        s.y_vals.reserve(raw_len);
        for i in 0..raw_len {
            let ti = s.shifted[i];
            let yi = s.centered[i];
            if ti.is_finite() && yi.is_finite() {
                s.t_vals.push(ti);
                s.y_vals.push(yi);
            }
        }

        let n = s.t_vals.len();
        if n < 3 {
            return empty_result(py);
        }

        let span = s.t_vals[n - 1] - s.t_vals[0];
        if !span.is_finite() || span <= 0.0 {
            return empty_result(py);
        }

        let step = frequency_factor / (5.0 * span);
        if !step.is_finite() || step <= 0.0 {
            return empty_result(py);
        }

        let inv_min = 1.0 / min_period;
        let inv_max = 1.0 / max_period;
        let raw_count = (inv_min - inv_max) / step;
        if !raw_count.is_finite() || raw_count < 1.0 || raw_count >= 75000.0 {
            return empty_result(py);
        }

        let count = 1usize + (raw_count.floor() as usize);
        if count < 2 || count > 75000 {
            return empty_result(py);
        }

        s.period.resize(count, 0.0);
        for i in 0..count {
            s.period[i] = 1.0 / (inv_min - step * (i as f64));
        }

        let f0 = 1.0 / s.period[count - 1];
        let df = 1.0 / s.period[count - 2] - f0;
        if !(f0.is_finite() && df.is_finite() && df > 0.0) {
            return empty_result(py);
        }

        let t0 = s.t_vals[0];
        s.shifted.resize(n, 0.0);
        let mut min_t = f64::INFINITY;
        let mut max_t = f64::NEG_INFINITY;
        for i in 0..n {
            let v = s.t_vals[i] - t0;
            s.shifted[i] = v;
            if v < min_t {
                min_t = v;
            }
            if v > max_t {
                max_t = v;
            }
        }
        let max_t_rel = max_t - min_t;

        let size = next_fast_length(count);
        let check_val = max_t_rel * (2.0 * df) * (size as f64);
        if !check_val.is_finite() || check_val > 1e14 {
            return empty_result(py);
        }

        let inv_n = 1.0 / (n as f64);
        let mut mean = 0.0f64;
        for i in 0..n {
            mean += s.y_vals[i] * inv_n;
        }
        s.centered.resize(n, 0.0);
        for i in 0..n {
            s.centered[i] = (s.y_vals[i] - mean) * inv_n;
        }

        if s.plan.as_ref().map_or(true, |p| p.size != size) {
            s.plan = Some(FftPlan::new(size));
        }

        if s.t_out_key != (size, count) {
            s.t_out_flat.resize(count, [0.0; MAX_RANK]);
            let inv_size_2 = 2.0 / (size as f64);
            for k in 0..count {
                let xk = inv_size_2 * (k as f64) - 1.0;
                let row = &mut s.t_out_flat[k];
                row[0] = 1.0;
                row[1] = xk;
                let two_xk = 2.0 * xk;
                for q in 1..(MAX_RANK - 1) {
                    row[q + 1] = two_xk * row[q] - row[q - 1];
                }
            }
            s.t_out_key = (size, count);
        }

        s.indices.resize(n, 0);
        s.errors.resize(n, 0.0);
        s.yh_re.resize(count, 0.0);
        s.yh_im.resize(count, 0.0);
        s.w1_re.resize(count, 0.0);
        s.w1_im.resize(count, 0.0);
        s.w2_re.resize(count, 0.0);
        s.w2_im.resize(count, 0.0);
        s.amplitude.resize(count, 0.0);

        let need_phase = min_t != 0.0;
        let size_i64 = size as i64;
        let size_f64 = size as f64;

        let Scratch {
            plan,
            shifted,
            centered,
            indices,
            errors,
            t_out_flat,
            yh_b_re,
            yh_b_im,
            w1_b_re,
            w1_b_im,
            w2_b_re,
            w2_b_im,
            buf_a_re,
            buf_a_im,
            buf_b_re,
            buf_b_im,
            yh_f_re,
            yh_f_im,
            w1_f_re,
            w1_f_im,
            w2_f_re,
            w2_f_im,
            s_in_re,
            s_in_im,
            s_in2_re,
            s_in2_im,
            s_a_re,
            s_a_im,
            s_b_re,
            s_b_im,
            s_out_re,
            s_out_im,
            s_out2_re,
            s_out2_im,
            yh_re,
            yh_im,
            w1_re,
            w1_im,
            w2_re,
            w2_im,
            period,
            amplitude,
            ..
        } = &mut *s;
        let plan = plan.as_ref().unwrap();

        let mut c_mat = [0.0f64; MAX_RANK * MAX_RANK];

        for pass_idx in 0..2 {
            let f_base = if pass_idx == 0 { f0 } else { f0 * 2.0 };
            let df_cur = if pass_idx == 0 { df } else { df * 2.0 };
            let scale_x = df_cur * size_f64;

            let mut gamma = 0.0f64;
            for i in 0..n {
                let x = (shifted[i] - min_t) * scale_x;
                let nearest = x.round_ties_even();
                let idx = (nearest as i64).rem_euclid(size_i64) as usize;
                let err = x - nearest;
                indices[i] = idx;
                errors[i] = err;
                let ae = err.abs();
                if ae > gamma {
                    gamma = ae;
                }
            }

            let rank = if gamma <= 5e-13 { 1 } else { MAX_RANK };
            build_c_matrix(rank, gamma, &mut c_mat);

            let inv_gamma = if gamma == 0.0 { 0.0 } else { 1.0 / gamma };
            let two_pi_fbase = TWO_PI * f_base;

            if rank == MAX_RANK {
                buf_a_re.resize(size, [0.0; LANES]);
                buf_a_im.resize(size, [0.0; LANES]);
                buf_b_re.resize(size, [0.0; LANES]);
                buf_b_im.resize(size, [0.0; LANES]);

                if pass_idx == 0 {
                    yh_b_re.resize(size, [0.0; LANES]);
                    yh_b_im.resize(size, [0.0; LANES]);
                    w1_b_re.resize(size, [0.0; LANES]);
                    w1_b_im.resize(size, [0.0; LANES]);
                    yh_b_re[..size].fill([0.0; LANES]);
                    yh_b_im[..size].fill([0.0; LANES]);
                    w1_b_re[..size].fill([0.0; LANES]);
                    w1_b_im[..size].fill([0.0; LANES]);

                    for i in 0..n {
                        let err = errors[i];
                        let u = err * inv_gamma;
                        let two_u = 2.0 * u;
                        let mut tp = [0.0f64; LANES];
                        tp[0] = 1.0;
                        tp[1] = u;
                        for p in 1..(MAX_RANK - 1) {
                            tp[p + 1] = two_u * tp[p] - tp[p - 1];
                        }
                        let phi = two_pi_fbase * (shifted[i] - min_t) + PI * err;
                        let (sp, cp) = sin_cos_libm(phi);
                        let idx = indices[i];
                        let hi = centered[i];
                        let a_y = hi * cp;
                        let b_y = hi * sp;
                        let a_w = inv_n * cp;
                        let b_w = inv_n * sp;

                        let ry_re = &mut yh_b_re[idx];
                        let ry_im = &mut yh_b_im[idx];
                        let rw_re = &mut w1_b_re[idx];
                        let rw_im = &mut w1_b_im[idx];
                        for p in 0..LANES {
                            let w_p = tp[p];
                            ry_re[p] += w_p * a_y;
                            ry_im[p] += w_p * b_y;
                            rw_re[p] += w_p * a_w;
                            rw_im[p] += w_p * b_w;
                        }
                    }

                    yh_f_re.resize(count, [0.0; LANES]);
                    yh_f_im.resize(count, [0.0; LANES]);
                    w1_f_re.resize(count, [0.0; LANES]);
                    w1_f_im.resize(count, [0.0; LANES]);

                    ifft_batched16_pruned(
                        plan,
                        &yh_b_re[..size],
                        &yh_b_im[..size],
                        &mut buf_a_re[..size],
                        &mut buf_a_im[..size],
                        &mut buf_b_re[..size],
                        &mut buf_b_im[..size],
                        &mut yh_f_re[..count],
                        &mut yh_f_im[..count],
                        count,
                    );
                    ifft_batched16_pruned(
                        plan,
                        &w1_b_re[..size],
                        &w1_b_im[..size],
                        &mut buf_a_re[..size],
                        &mut buf_a_im[..size],
                        &mut buf_b_re[..size],
                        &mut buf_b_im[..size],
                        &mut w1_f_re[..count],
                        &mut w1_f_im[..count],
                        count,
                    );

                    for k in 0..count {
                        let t_row = &t_out_flat[k];
                        let yf_r = &yh_f_re[k];
                        let yf_i = &yh_f_im[k];
                        let wf_r = &w1_f_re[k];
                        let wf_i = &w1_f_im[k];

                        let mut re_y = 0.0f64;
                        let mut im_y = 0.0f64;
                        let mut re_w = 0.0f64;
                        let mut im_w = 0.0f64;

                        // Even p: 0, 2, 4, 6, 8, 10, 12, 14 (8 terms)
                        for p in (0..MAX_RANK).step_by(2) {
                            let row = p * MAX_RANK;
                            let wp = c_mat[row] * t_row[0]
                                + c_mat[row + 2] * t_row[2]
                                + c_mat[row + 4] * t_row[4]
                                + c_mat[row + 6] * t_row[6]
                                + c_mat[row + 8] * t_row[8]
                                + c_mat[row + 10] * t_row[10]
                                + c_mat[row + 12] * t_row[12]
                                + c_mat[row + 14] * t_row[14];
                            re_y += wp * yf_r[p];
                            im_y += wp * yf_i[p];
                            re_w += wp * wf_r[p];
                            im_w += wp * wf_i[p];
                        }
                        // Odd p: 1, 3, 5, 7, 9, 11, 13 (7 terms)
                        for p in (1..MAX_RANK).step_by(2) {
                            let row = p * MAX_RANK;
                            let wp = c_mat[row + 1] * t_row[1]
                                + c_mat[row + 3] * t_row[3]
                                + c_mat[row + 5] * t_row[5]
                                + c_mat[row + 7] * t_row[7]
                                + c_mat[row + 9] * t_row[9]
                                + c_mat[row + 11] * t_row[11]
                                + c_mat[row + 13] * t_row[13];
                            re_y += wp * yf_i[p];
                            im_y -= wp * yf_r[p];
                            re_w += wp * wf_i[p];
                            im_w -= wp * wf_r[p];
                        }
                        if need_phase {
                            let (sp_k, cp_k) =
                                sin_cos_libm(TWO_PI * min_t * (f_base + df_cur * (k as f64)));
                            yh_re[k] = re_y * cp_k - im_y * sp_k;
                            yh_im[k] = re_y * sp_k + im_y * cp_k;
                            w1_re[k] = re_w * cp_k - im_w * sp_k;
                            w1_im[k] = re_w * sp_k + im_w * cp_k;
                        } else {
                            yh_re[k] = re_y;
                            yh_im[k] = im_y;
                            w1_re[k] = re_w;
                            w1_im[k] = im_w;
                        }
                    }
                } else {
                    w2_b_re.resize(size, [0.0; LANES]);
                    w2_b_im.resize(size, [0.0; LANES]);
                    w2_b_re[..size].fill([0.0; LANES]);
                    w2_b_im[..size].fill([0.0; LANES]);

                    for i in 0..n {
                        let err = errors[i];
                        let u = err * inv_gamma;
                        let two_u = 2.0 * u;
                        let mut tp = [0.0f64; LANES];
                        tp[0] = 1.0;
                        tp[1] = u;
                        for p in 1..(MAX_RANK - 1) {
                            tp[p + 1] = two_u * tp[p] - tp[p - 1];
                        }
                        let phi = two_pi_fbase * (shifted[i] - min_t) + PI * err;
                        let (sp, cp) = sin_cos_libm(phi);
                        let idx = indices[i];
                        let a_w = inv_n * cp;
                        let b_w = inv_n * sp;

                        let rw_re = &mut w2_b_re[idx];
                        let rw_im = &mut w2_b_im[idx];
                        for p in 0..LANES {
                            let w_p = tp[p];
                            rw_re[p] += w_p * a_w;
                            rw_im[p] += w_p * b_w;
                        }
                    }

                    w2_f_re.resize(count, [0.0; LANES]);
                    w2_f_im.resize(count, [0.0; LANES]);

                    ifft_batched16_pruned(
                        plan,
                        &w2_b_re[..size],
                        &w2_b_im[..size],
                        &mut buf_a_re[..size],
                        &mut buf_a_im[..size],
                        &mut buf_b_re[..size],
                        &mut buf_b_im[..size],
                        &mut w2_f_re[..count],
                        &mut w2_f_im[..count],
                        count,
                    );

                    for k in 0..count {
                        let t_row = &t_out_flat[k];
                        let wf_r = &w2_f_re[k];
                        let wf_i = &w2_f_im[k];
                        let mut re_w2 = 0.0f64;
                        let mut im_w2 = 0.0f64;
                        for p in (0..MAX_RANK).step_by(2) {
                            let row = p * MAX_RANK;
                            let wp = c_mat[row] * t_row[0]
                                + c_mat[row + 2] * t_row[2]
                                + c_mat[row + 4] * t_row[4]
                                + c_mat[row + 6] * t_row[6]
                                + c_mat[row + 8] * t_row[8]
                                + c_mat[row + 10] * t_row[10]
                                + c_mat[row + 12] * t_row[12]
                                + c_mat[row + 14] * t_row[14];
                            re_w2 += wp * wf_r[p];
                            im_w2 += wp * wf_i[p];
                        }
                        for p in (1..MAX_RANK).step_by(2) {
                            let row = p * MAX_RANK;
                            let wp = c_mat[row + 1] * t_row[1]
                                + c_mat[row + 3] * t_row[3]
                                + c_mat[row + 5] * t_row[5]
                                + c_mat[row + 7] * t_row[7]
                                + c_mat[row + 9] * t_row[9]
                                + c_mat[row + 11] * t_row[11]
                                + c_mat[row + 13] * t_row[13];
                            re_w2 += wp * wf_i[p];
                            im_w2 -= wp * wf_r[p];
                        }
                        if need_phase {
                            let (sp_k, cp_k) =
                                sin_cos_libm(TWO_PI * min_t * (f_base + df_cur * (k as f64)));
                            w2_re[k] = re_w2 * cp_k - im_w2 * sp_k;
                            w2_im[k] = re_w2 * sp_k + im_w2 * cp_k;
                        } else {
                            w2_re[k] = re_w2;
                            w2_im[k] = im_w2;
                        }
                    }
                }
            } else {
                // Rank == 1 scalar fast path.
                s_in_re.resize(size, 0.0);
                s_in_im.resize(size, 0.0);
                s_a_re.resize(size, 0.0);
                s_a_im.resize(size, 0.0);
                s_b_re.resize(size, 0.0);
                s_b_im.resize(size, 0.0);
                s_out_re.resize(count, 0.0);
                s_out_im.resize(count, 0.0);
                let c00 = c_mat[0];

                if pass_idx == 0 {
                    s_in2_re.resize(size, 0.0);
                    s_in2_im.resize(size, 0.0);
                    s_out2_re.resize(count, 0.0);
                    s_out2_im.resize(count, 0.0);
                    s_in_re[..size].fill(0.0);
                    s_in_im[..size].fill(0.0);
                    s_in2_re[..size].fill(0.0);
                    s_in2_im[..size].fill(0.0);
                    for i in 0..n {
                        let phi = two_pi_fbase * (shifted[i] - min_t) + PI * errors[i];
                        let (sp, cp) = sin_cos_libm(phi);
                        let idx = indices[i];
                        let hi = centered[i];
                        s_in_re[idx] += hi * cp;
                        s_in_im[idx] += hi * sp;
                        s_in2_re[idx] += inv_n * cp;
                        s_in2_im[idx] += inv_n * sp;
                    }
                    ifft_scalar_pruned(
                        plan,
                        &s_in_re[..size],
                        &s_in_im[..size],
                        &mut s_a_re[..size],
                        &mut s_a_im[..size],
                        &mut s_b_re[..size],
                        &mut s_b_im[..size],
                        &mut s_out_re[..count],
                        &mut s_out_im[..count],
                        count,
                    );
                    ifft_scalar_pruned(
                        plan,
                        &s_in2_re[..size],
                        &s_in2_im[..size],
                        &mut s_a_re[..size],
                        &mut s_a_im[..size],
                        &mut s_b_re[..size],
                        &mut s_b_im[..size],
                        &mut s_out2_re[..count],
                        &mut s_out2_im[..count],
                        count,
                    );
                    for k in 0..count {
                        let re_y = c00 * s_out_re[k];
                        let im_y = c00 * s_out_im[k];
                        let re_w = c00 * s_out2_re[k];
                        let im_w = c00 * s_out2_im[k];
                        if need_phase {
                            let (sp_k, cp_k) =
                                sin_cos_libm(TWO_PI * min_t * (f_base + df_cur * (k as f64)));
                            yh_re[k] = re_y * cp_k - im_y * sp_k;
                            yh_im[k] = re_y * sp_k + im_y * cp_k;
                            w1_re[k] = re_w * cp_k - im_w * sp_k;
                            w1_im[k] = re_w * sp_k + im_w * cp_k;
                        } else {
                            yh_re[k] = re_y;
                            yh_im[k] = im_y;
                            w1_re[k] = re_w;
                            w1_im[k] = im_w;
                        }
                    }
                } else {
                    s_in_re[..size].fill(0.0);
                    s_in_im[..size].fill(0.0);
                    for i in 0..n {
                        let phi = two_pi_fbase * (shifted[i] - min_t) + PI * errors[i];
                        let (sp, cp) = sin_cos_libm(phi);
                        let idx = indices[i];
                        s_in_re[idx] += inv_n * cp;
                        s_in_im[idx] += inv_n * sp;
                    }
                    ifft_scalar_pruned(
                        plan,
                        &s_in_re[..size],
                        &s_in_im[..size],
                        &mut s_a_re[..size],
                        &mut s_a_im[..size],
                        &mut s_b_re[..size],
                        &mut s_b_im[..size],
                        &mut s_out_re[..count],
                        &mut s_out_im[..count],
                        count,
                    );
                    for k in 0..count {
                        let re_w2 = c00 * s_out_re[k];
                        let im_w2 = c00 * s_out_im[k];
                        if need_phase {
                            let (sp_k, cp_k) =
                                sin_cos_libm(TWO_PI * min_t * (f_base + df_cur * (k as f64)));
                            w2_re[k] = re_w2 * cp_k - im_w2 * sp_k;
                            w2_im[k] = re_w2 * sp_k + im_w2 * cp_k;
                        } else {
                            w2_re[k] = re_w2;
                            w2_im[k] = im_w2;
                        }
                    }
                }
            }
        }

        // Lightkurve equal-weight amplitude spectrum (floating mean).
        let sqrt_half = (0.5f64).sqrt();
        let sqrt_4_over_n = (4.0 / (n as f64)).sqrt();
        let half_n = 0.5 * (n as f64);

        for k in 0..count {
            let s_val = w1_im[k];
            let c_val = w1_re[k];
            let s2_val = w2_im[k];
            let c2_val = w2_re[k];
            let num_tan = s2_val - 2.0 * s_val * c_val;
            let den_tan = c2_val - (c_val * c_val - s_val * s_val);

            let (s2w, c2w) = if den_tan == 0.0 {
                if num_tan > 0.0 {
                    (1.0, 0.0)
                } else if num_tan < 0.0 {
                    (-1.0, 0.0)
                } else {
                    (0.0, 1.0)
                }
            } else {
                let tangent = num_tan / den_tan;
                if tangent.abs() > 1e150 {
                    (if tangent > 0.0 { 1.0 } else { -1.0 }, 0.0)
                } else {
                    let denom = (1.0 + tangent * tangent).sqrt();
                    (tangent / denom, 1.0 / denom)
                }
            };

            let one_plus = 1.0 + c2w;
            let one_minus = 1.0 - c2w;
            let cw = sqrt_half * (if one_plus > 0.0 { one_plus } else { 0.0 }).sqrt();
            let sign_s2w = if s2w > 0.0 {
                1.0
            } else if s2w < 0.0 {
                -1.0
            } else {
                0.0
            };
            let sw = sqrt_half * sign_s2w * (if one_minus > 0.0 { one_minus } else { 0.0 }).sqrt();

            let yc = yh_re[k] * cw + yh_im[k] * sw;
            let ys = yh_im[k] * cw - yh_re[k] * sw;
            let cc_term = c_val * cw + s_val * sw;
            let ss_term = s_val * cw - c_val * sw;
            let cc = 0.5 * (1.0 + c2_val * c2w + s2_val * s2w) - cc_term * cc_term;
            let ss = 0.5 * (1.0 - c2_val * c2w - s2_val * s2w) - ss_term * ss_term;

            let term_c = if cc > 0.0 { (yc * yc) / cc } else { 0.0 };
            let term_s = if ss > 0.0 { (ys * ys) / ss } else { 0.0 };
            let psd = (term_c + term_s) * half_n;
            amplitude[count - 1 - k] = (if psd > 0.0 { psd } else { 0.0 }).sqrt() * sqrt_4_over_n;
        }

        build_py_result_tuple(py, &period[..count], &amplitude[..count])
    })
}

#[pymodule]
fn fa_lomb_scargle_core_lomb_scargle_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lomb_scargle_core, m)?)?;
    Ok(())
}
