/*! Source-dtype reductions for Lightkurve aperture photometry.
 * Copyright (c) 2018-2021 The Lightkurve Authors. MIT License; see LICENSE.
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/targetpixelfile.py
 * Pairwise reduction adapted from NumPy, Copyright (c) 2005-2025 NumPy Developers.
 * BSD-3-Clause; see NUMPY-LICENSE.
 * https://github.com/numpy/numpy/blob/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy/_core/src/umath/loops_utils.h.src
 */

export type SourceRound = (value: number) => number;

export function sourceRound(values: ArrayLike<number>): SourceRound {
  return values instanceof Float32Array ? Math.fround : (value) => value;
}

/** NumPy's contiguous reduction uses eight accumulators and 128-value blocks.
 * Aperture gathers are strided instead; their sums use sequential accumulation.
 * Keeping these two orders distinct matters even when every input is float64.
 */
export function pairwiseSum(
  values: ArrayLike<number>,
  start = 0,
  length = values.length,
  round: SourceRound = (value) => value,
): number {
  if (length < 8) {
    let sum = -0;
    for (let i = 0; i < length; i++) sum = round(sum + values[start + i]);
    return sum;
  }
  if (length <= 128) {
    const sums = Array.from({ length: 8 }, (_, i) => values[start + i]);
    let i = 8;
    for (; i <= length - 8; i += 8) {
      for (let lane = 0; lane < 8; lane++)
        sums[lane] = round(sums[lane] + values[start + i + lane]);
    }
    let sum = round(
      round(round(sums[0] + sums[1]) + round(sums[2] + sums[3])) +
        round(round(sums[4] + sums[5]) + round(sums[6] + sums[7])),
    );
    for (; i < length; i++) sum = round(sum + values[start + i]);
    return sum;
  }
  let middle = Math.floor(length / 2);
  middle -= middle % 8;
  return round(
    pairwiseSum(values, start, middle, round) +
      pairwiseSum(values, start + middle, length - middle, round),
  );
}
