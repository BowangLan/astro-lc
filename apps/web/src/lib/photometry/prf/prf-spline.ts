/*! Kepler PRF channel mapping, bicubic spline interpolation, and KeplerPRF model
 * adapted from Lightkurve, Copyright (c) 2018-2021 The Authors.
 * MIT License; see LICENSE.
 * Sources pinned to the port's reference revision:
 * KeplerPRF:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/prf/prfmodel.py
 * channel_to_module_output:
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/utils.py
 */
import { pairwiseSum } from "../sap/sap-numerics";
import type { PrfCalibrationData } from "./prf-types";

/**
 * Exact Kepler science CCD channel (1..84) to (module, output) lookup table,
 * matching `_get_channel_lookup_array()` in `lightkurve/utils.py`.
 * Modules 1, 5, 21, 25 are FGS guide-star CCDs (channels 85..88) and do not have science PRFs.
 */
const KEPLER_SCIENCE_MODULES = [
  2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24,
] as const;

const MIN_PRF_WEIGHT = 1e-6;

/**
 * Converts a Kepler science CCD channel number (1..84) to its (module, output) pair.
 * Throws a `RangeError` for non-integer or out-of-range channel numbers.
 */
export function channelToModuleOutput(channel: number): { module: number; output: number } {
  if (!Number.isInteger(channel) || channel < 1 || channel > 84) {
    throw new RangeError(
      `Kepler science channel must be an integer in the range 1-84 (received ${String(channel)}).`,
    );
  }
  const zeroBased = channel - 1;
  const moduleIndex = Math.floor(zeroBased / 4);
  const output = (zeroBased % 4) + 1;
  return {
    module: KEPLER_SCIENCE_MODULES[moduleIndex],
    output,
  };
}

/**
 * Returns the canonical STScI Kepler PRF calibration FITS filename for a channel,
 * e.g. `"kplr02.1_2011265_prf.fits"` (channel 1) or `"kplr13.4_2011265_prf.fits"` (channel 44).
 */
export function keplerPrfFilename(channel: number): string {
  const { module, output } = channelToModuleOutput(channel);
  const prefix = module < 10 ? "kplr0" : "kplr";
  return `${prefix}${module}.${output}_2011265_prf.fits`;
}

interface BandedLU {
  n: number;
  kl: number;
  ku: number;
  ab: Float64Array;
  ipiv: Int32Array;
}

/** Factors an n x n banded matrix (lower bandwidth kl, upper bandwidth ku) with partial pivoting. */
function factorBandedLU(ab: Float64Array, n: number, kl: number, ku: number): BandedLU {
  const ipiv = new Int32Array(n);
  const bw = kl + ku;
  for (let j = 0; j < n; j++) {
    const iMax = Math.min(n - 1, j + kl);
    let pivotRow = j;
    let pivotAbs = Math.abs(ab[bw * n + j]);
    for (let i = j + 1; i <= iMax; i++) {
      const val = Math.abs(ab[(bw + i - j) * n + j]);
      if (val > pivotAbs) {
        pivotAbs = val;
        pivotRow = i;
      }
    }
    ipiv[j] = pivotRow;
    if (pivotAbs === 0) {
      throw new Error("Singular banded collocation matrix while constructing bicubic PRF spline.");
    }
    const kMax = Math.min(n - 1, j + bw);
    if (pivotRow !== j) {
      for (let k = j; k <= kMax; k++) {
        const idx1 = (bw + j - k) * n + k;
        const idx2 = (bw + pivotRow - k) * n + k;
        const tmp = ab[idx1];
        ab[idx1] = ab[idx2];
        ab[idx2] = tmp;
      }
    }
    const pivot = ab[bw * n + j];
    for (let i = j + 1; i <= iMax; i++) {
      const multIdx = (bw + i - j) * n + j;
      const mult = ab[multIdx] / pivot;
      ab[multIdx] = mult;
      for (let k = j + 1; k <= kMax; k++) {
        ab[(bw + i - k) * n + k] -= mult * ab[(bw + j - k) * n + k];
      }
    }
  }
  return { n, kl, ku, ab, ipiv };
}

/** Solves A * x = b in-place using a factored banded LU matrix. */
function solveBandedLUInPlace(lu: BandedLU, b: Float64Array): void {
  const { n, kl, ku, ab, ipiv } = lu;
  const bw = kl + ku;
  for (let j = 0; j < n; j++) {
    const p = ipiv[j];
    if (p !== j) {
      const tmp = b[j];
      b[j] = b[p];
      b[p] = tmp;
    }
    const bj = b[j];
    const iMax = Math.min(n - 1, j + kl);
    for (let i = j + 1; i <= iMax; i++) {
      b[i] -= ab[(bw + i - j) * n + j] * bj;
    }
  }
  for (let j = n - 1; j >= 0; j--) {
    let sum = b[j];
    const kMax = Math.min(n - 1, j + bw);
    for (let k = j + 1; k <= kMax; k++) {
      sum -= ab[(bw + j - k) * n + k] * b[k];
    }
    b[j] = sum / ab[bw * n + j];
  }
}

/** Builds a clamped not-a-knot B-spline knot vector matching FITPACK / scipy.interpolate.RectBivariateSpline. */
function buildNotAKnotVector(coords: Float64Array, degree: number): Float64Array {
  const n = coords.length;
  const knots = new Float64Array(n + degree + 1);
  const start = coords[0];
  const end = coords[n - 1];
  for (let i = 0; i <= degree; i++) {
    knots[i] = start;
    knots[n + i] = end;
  }
  const interiorCount = n - degree - 1;
  const interiorOffset = Math.floor((degree + 1) / 2);
  for (let m = 0; m < interiorCount; m++) {
    knots[degree + 1 + m] = coords[interiorOffset + m];
  }
  return knots;
}

/** Finds knot span index in [degree, n - 1] such that knots[span] <= u <= knots[span + 1]. */
function findKnotSpan(knots: Float64Array, n: number, degree: number, u: number): number {
  if (u <= knots[degree]) return degree;
  if (u >= knots[n]) return n - 1;
  let low = degree;
  let high = n;
  while (low + 1 < high) {
    const mid = (low + high) >>> 1;
    if (u < knots[mid]) {
      high = mid;
    } else {
      low = mid;
    }
  }
  return low;
}

/**
 * Evaluates the (degree + 1) non-zero B-spline basis functions (and optional 1st derivative)
 * at parameter u within knot span `span`.
 */
function evalBasis1D(
  knots: Float64Array,
  degree: number,
  span: number,
  u: number,
  derivOrder: 0 | 1,
  basisOut: Float64Array,
  leftBuf: Float64Array,
  rightBuf: Float64Array,
): void {
  if (degree === 0) {
    basisOut[0] = derivOrder === 0 ? 1 : 0;
    return;
  }
  basisOut[0] = 1;
  for (let p = 1; p <= degree; p++) {
    leftBuf[p] = u - knots[span + 1 - p];
    rightBuf[p] = knots[span + p] - u;

    if (derivOrder === 1 && p === degree) {
      // Compute exact 1st derivatives from the degree-(degree - 1) basis values currently in basisOut[0..degree-1].
      // Compute right-to-left so we don't overwrite basisOut[r - 1] before reading it.
      for (let r = degree; r >= 0; r--) {
        let deriv = 0;
        if (r > 0) {
          const denomLeft = knots[span + r] - knots[span - degree + r];
          if (denomLeft !== 0) {
            deriv += (degree / denomLeft) * basisOut[r - 1];
          }
        }
        if (r < degree) {
          const denomRight = knots[span + r + 1] - knots[span - degree + r + 1];
          if (denomRight !== 0) {
            deriv -= (degree / denomRight) * basisOut[r];
          }
        }
        basisOut[r] = deriv;
      }
      return;
    }

    let saved = 0;
    for (let r = 0; r < p; r++) {
      const denom = rightBuf[r + 1] + leftBuf[p - r];
      const temp = denom === 0 ? 0 : basisOut[r] / denom;
      basisOut[r] = saved + rightBuf[r + 1] * temp;
      saved = leftBuf[p - r] * temp;
    }
    basisOut[p] = saved;
  }
}

/** Factors the 1D B-spline collocation matrix on `coords` for solving spline coefficients. */
function factorCollocation1D(
  coords: Float64Array,
  knots: Float64Array,
  degree: number,
): BandedLU | null {
  const n = coords.length;
  if (n <= 1) return null;
  const kl = Math.min(degree, n - 1);
  const ku = Math.min(degree, n - 1);
  const ldab = 2 * kl + ku + 1;
  const bw = kl + ku;
  const ab = new Float64Array(ldab * n);
  const basis = new Float64Array(degree + 1);
  const leftBuf = new Float64Array(degree + 1);
  const rightBuf = new Float64Array(degree + 1);

  for (let i = 0; i < n; i++) {
    const u = coords[i];
    const span = findKnotSpan(knots, n, degree, u);
    evalBasis1D(knots, degree, span, u, 0, basis, leftBuf, rightBuf);
    for (let r = 0; r <= degree; r++) {
      const j = span - degree + r;
      if (j >= 0 && j < n && Math.abs(i - j) <= degree) {
        ab[(bw + i - j) * n + j] = basis[r];
      }
    }
  }
  return factorBandedLU(ab, n, kl, ku);
}

/**
 * 2D tensor-product not-a-knot bicubic B-spline interpolator over a rectilinear grid,
 * matching `scipy.interpolate.RectBivariateSpline(x, y, z, kx=3, ky=3, s=0)`.
 */
export class BivariateCubicSpline {
  readonly xMin: number;
  readonly xMax: number;
  readonly yMin: number;
  readonly yMax: number;
  readonly nx: number;
  readonly ny: number;
  private readonly kx: number;
  private readonly ky: number;
  private readonly tx: Float64Array;
  private readonly ty: Float64Array;
  private readonly coeffs: Float64Array;
  private readonly bx: Float64Array;
  private readonly by: Float64Array;
  private readonly leftX: Float64Array;
  private readonly rightX: Float64Array;
  private readonly leftY: Float64Array;
  private readonly rightY: Float64Array;

  constructor(x: Float64Array, y: Float64Array, z: Float64Array) {
    const nx = x.length;
    const ny = y.length;
    if (nx < 1 || ny < 1) {
      throw new RangeError("Spline grid dimensions must be at least 1x1.");
    }
    if (z.length !== nx * ny) {
      throw new RangeError(`Expected ${nx * ny} grid values, received ${z.length}.`);
    }
    for (let i = 1; i < nx; i++) {
      if (!(x[i] > x[i - 1])) {
        throw new RangeError("Spline x coordinates must be strictly increasing.");
      }
    }
    for (let j = 1; j < ny; j++) {
      if (!(y[j] > y[j - 1])) {
        throw new RangeError("Spline y coordinates must be strictly increasing.");
      }
    }

    this.nx = nx;
    this.ny = ny;
    this.xMin = x[0];
    this.xMax = x[nx - 1];
    this.yMin = y[0];
    this.yMax = y[ny - 1];
    this.kx = Math.min(3, nx - 1);
    this.ky = Math.min(3, ny - 1);
    this.tx = buildNotAKnotVector(x, this.kx);
    this.ty = buildNotAKnotVector(y, this.ky);
    this.bx = new Float64Array(this.kx + 1);
    this.by = new Float64Array(this.ky + 1);
    this.leftX = new Float64Array(this.kx + 1);
    this.rightX = new Float64Array(this.kx + 1);
    this.leftY = new Float64Array(this.ky + 1);
    this.rightY = new Float64Array(this.ky + 1);

    const coeffs = new Float64Array(nx * ny);
    for (let i = 0; i < z.length; i++) {
      coeffs[i] = Number.isFinite(z[i]) ? z[i] : 0;
    }

    // Solve along y for each x row.
    const luY = factorCollocation1D(y, this.ty, this.ky);
    if (luY !== null) {
      const rowBuf = new Float64Array(ny);
      for (let ix = 0; ix < nx; ix++) {
        const offset = ix * ny;
        for (let iy = 0; iy < ny; iy++) {
          rowBuf[iy] = coeffs[offset + iy];
        }
        solveBandedLUInPlace(luY, rowBuf);
        for (let iy = 0; iy < ny; iy++) {
          coeffs[offset + iy] = rowBuf[iy];
        }
      }
    }

    // Solve along x for each y column.
    const luX = factorCollocation1D(x, this.tx, this.kx);
    if (luX !== null) {
      const colBuf = new Float64Array(nx);
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          colBuf[ix] = coeffs[ix * ny + iy];
        }
        solveBandedLUInPlace(luX, colBuf);
        for (let ix = 0; ix < nx; ix++) {
          coeffs[ix * ny + iy] = colBuf[ix];
        }
      }
    }

    this.coeffs = coeffs;
  }

  /**
   * Evaluates the spline (or partial derivative `dx`, `dy` in `{0, 1}`) at `(qx, qy)`.
   * Out-of-bounds queries are clamped to the grid domain, matching `scipy.interpolate.RectBivariateSpline`.
   */
  evaluate(qx: number, qy: number, dx: 0 | 1 = 0, dy: 0 | 1 = 0): number {
    const ux = qx < this.xMin ? this.xMin : qx > this.xMax ? this.xMax : qx;
    const uy = qy < this.yMin ? this.yMin : qy > this.yMax ? this.yMax : qy;
    const spanX = findKnotSpan(this.tx, this.nx, this.kx, ux);
    const spanY = findKnotSpan(this.ty, this.ny, this.ky, uy);
    evalBasis1D(this.tx, this.kx, spanX, ux, dx, this.bx, this.leftX, this.rightX);
    evalBasis1D(this.ty, this.ky, spanY, uy, dy, this.by, this.leftY, this.rightY);

    let total = 0;
    const xStart = spanX - this.kx;
    const yStart = spanY - this.ky;
    const ny = this.ny;
    const coeffs = this.coeffs;
    for (let a = 0; a <= this.kx; a++) {
      const rowOffset = (xStart + a) * ny + yStart;
      let rowSum = 0;
      for (let b = 0; b <= this.ky; b++) {
        rowSum += this.by[b] * coeffs[rowOffset + b];
      }
      total += this.bx[a] * rowSum;
    }
    return total;
  }
}

export interface KeplerPrfGradient {
  centerCol: Float64Array;
  centerRow: Float64Array;
  flux: Float64Array;
  scaleCol: Float64Array;
  scaleRow: Float64Array;
  rotationAngle: Float64Array;
}

/**
 * Port of `lightkurve.prf.KeplerPRF`: interpolates a calibrated Kepler PRF onto detector
 * pixel coordinates parameterized by centroid, flux, focus scales, and rotation angle.
 */
export class KeplerPrfModel {
  readonly channel: number;
  readonly module: number;
  readonly output: number;
  /** `[height, width]` i.e. `[rowdim, coldim]`, matching `KeplerPRF.shape`. */
  readonly shape: readonly [number, number];
  readonly column: number;
  readonly row: number;
  readonly colCoord: Float64Array;
  readonly rowCoord: Float64Array;
  readonly supersampledPrf: Float64Array;
  readonly supersampledShape: readonly [number, number];
  readonly spline: BivariateCubicSpline;

  constructor(
    calibration: PrfCalibrationData,
    shape: readonly [number, number],
    column: number,
    row: number,
  ) {
    const { module, output } = channelToModuleOutput(calibration.channel);
    const [rowdim, coldim] = shape;
    if (!Number.isInteger(rowdim) || rowdim <= 0 || !Number.isInteger(coldim) || coldim <= 0) {
      throw new RangeError(
        `PRF image shape must be positive integers (received ${rowdim}x${coldim}).`,
      );
    }
    if (!Number.isFinite(column) || !Number.isFinite(row)) {
      throw new RangeError("PRF reference column and row must be finite numbers.");
    }
    if (!calibration.hdus || calibration.hdus.length === 0) {
      throw new Error("PRF calibration data must include at least one HDU.");
    }

    const first = calibration.hdus[0];
    const hduHeight = first.height;
    const hduWidth = first.width;
    const hduSize = hduHeight * hduWidth;
    if (
      !Number.isInteger(hduHeight) ||
      hduHeight <= 0 ||
      !Number.isInteger(hduWidth) ||
      hduWidth <= 0
    ) {
      throw new RangeError("PRF calibration HDU dimensions must be positive integers.");
    }
    if (!(first.cdelt1p > 0) || !(first.cdelt2p > 0)) {
      throw new RangeError("PRF calibration CDELT1P and CDELT2P must be positive.");
    }

    // Inverse-distance weighted interpolation across calibration HDUs to target stamp center.
    const prf = new Float64Array(hduSize);
    const refColumn = column + 0.5 * coldim;
    const refRow = row + 0.5 * rowdim;

    // Lightkurve stores header coordinates and its weighted accumulator as float32,
    // even when input calibration images are float64. NumPy weak scalar promotion
    // also evaluates the distance arithmetic in float32. Preserve those stages
    // before promoting to the float64 spline coefficients.
    const singlePrecisionImages = calibration.hdus.every((hdu) => hdu.data instanceof Float32Array);
    for (let i = 0; i < calibration.hdus.length; i++) {
      const hdu = calibration.hdus[i];
      if (hdu.height !== hduHeight || hdu.width !== hduWidth) {
        throw new RangeError("All PRF calibration HDUs must have identical dimensions.");
      }
      if (hdu.data.length !== hduSize) {
        throw new RangeError(
          `PRF calibration HDU ${i} data length (${hdu.data.length}) does not match ${hduWidth}x${hduHeight}.`,
        );
      }
      const dx = Math.fround(refColumn - Math.fround(hdu.crval1p));
      const dy = Math.fround(refRow - Math.fround(hdu.crval2p));
      let prfWeight = Math.sqrt(Math.fround(Math.fround(dx * dx) + Math.fround(dy * dy)));
      if (prfWeight < MIN_PRF_WEIGHT) {
        prfWeight = MIN_PRF_WEIGHT;
      }
      const divisor = singlePrecisionImages ? Math.fround(prfWeight) : prfWeight;
      const src = hdu.data;
      for (let p = 0; p < hduSize; p++) {
        const weighted = singlePrecisionImages ? Math.fround(src[p] / divisor) : src[p] / divisor;
        prf[p] = Math.fround(prf[p] + weighted);
      }
    }

    const summands = Float32Array.from(prf, (value) => (Number.isNaN(value) ? 0 : value));
    const prfSum = pairwiseSum(summands, 0, summands.length, Math.fround);
    const cdeltCol = Math.fround(first.cdelt1p);
    const cdeltRow = Math.fround(first.cdelt2p);
    const normFactor = Math.fround(Math.fround(prfSum * cdeltCol) * cdeltRow);
    if (!Number.isFinite(normFactor) || normFactor <= 0) {
      throw new Error("Calibrated PRF normalization integral must be finite and positive.");
    }
    for (let p = 0; p < hduSize; p++) {
      prf[p] = Math.fround(prf[p] / normFactor);
    }

    const prfCol = new Float64Array(hduWidth);
    for (let c = 0; c < hduWidth; c++) {
      prfCol[c] = (c + 0.5 - hduWidth / 2) * cdeltCol;
    }
    const prfRow = new Float64Array(hduHeight);
    for (let r = 0; r < hduHeight; r++) {
      prfRow[r] = (r + 0.5 - hduHeight / 2) * cdeltRow;
    }

    const colCoord = new Float64Array(coldim);
    for (let c = 0; c < coldim; c++) {
      colCoord[c] = column + 0.5 + c;
    }
    const rowCoord = new Float64Array(rowdim);
    for (let r = 0; r < rowdim; r++) {
      rowCoord[r] = row + 0.5 + r;
    }

    this.channel = calibration.channel;
    this.module = module;
    this.output = output;
    this.shape = [rowdim, coldim];
    this.column = column;
    this.row = row;
    this.colCoord = colCoord;
    this.rowCoord = rowCoord;
    this.supersampledPrf = prf;
    this.supersampledShape = [hduHeight, hduWidth];
    this.spline = new BivariateCubicSpline(prfRow, prfCol, prf);
  }

  /**
   * Evaluates the PRF model onto detector pixel coordinates (row-major flat array of length `height * width`).
   * Matches `KeplerPRF.evaluate()` in `lightkurve/prf/prfmodel.py`.
   */
  evaluate(
    centerCol: number,
    centerRow: number,
    flux = 1,
    scaleCol = 1,
    scaleRow = 1,
    rotationAngle = 0,
    out?: Float64Array,
  ): Float64Array {
    const [rowdim, coldim] = this.shape;
    const result = out ?? new Float64Array(rowdim * coldim);
    result.fill(0);
    this.evaluateAdd(centerCol, centerRow, flux, scaleCol, scaleRow, rotationAngle, result);
    return result;
  }

  /** Adds this star's evaluated PRF image into `accum` in-place (for multi-star TPF models). */
  evaluateAdd(
    centerCol: number,
    centerRow: number,
    flux: number,
    scaleCol: number,
    scaleRow: number,
    rotationAngle: number,
    accum: Float64Array,
  ): void {
    const [rowdim, coldim] = this.shape;
    const cosa = Math.cos(rotationAngle);
    const sina = Math.sin(rotationAngle);
    const colCoord = this.colCoord;
    const rowCoord = this.rowCoord;
    const spline = this.spline;

    for (let r = 0; r < rowdim; r++) {
      const deltaRow = rowCoord[r] - centerRow;
      const drCos = deltaRow * cosa;
      const drSin = deltaRow * sina;
      const rowOffset = r * coldim;
      for (let c = 0; c < coldim; c++) {
        const deltaCol = colCoord[c] - centerCol;
        const rotRow = drCos - deltaCol * sina;
        const rotCol = drSin + deltaCol * cosa;
        accum[rowOffset + c] += flux * spline.evaluate(rotRow * scaleRow, rotCol * scaleCol, 0, 0);
      }
    }
  }

  /**
   * Evaluates partial derivatives of the PRF model with respect to
   * `(centerCol, centerRow, flux, scaleCol, scaleRow, rotationAngle)`.
   * Matches `KeplerPRF.gradient()` in `lightkurve/prf/prfmodel.py`.
   */
  gradient(
    centerCol: number,
    centerRow: number,
    flux = 1,
    scaleCol = 1,
    scaleRow = 1,
    rotationAngle = 0,
  ): KeplerPrfGradient {
    const [rowdim, coldim] = this.shape;
    const size = rowdim * coldim;
    const derivCenterCol = new Float64Array(size);
    const derivCenterRow = new Float64Array(size);
    const derivFlux = new Float64Array(size);
    const derivScaleCol = new Float64Array(size);
    const derivScaleRow = new Float64Array(size);
    const derivRotationAngle = new Float64Array(size);

    const cosa = Math.cos(rotationAngle);
    const sina = Math.sin(rotationAngle);
    const colCoord = this.colCoord;
    const rowCoord = this.rowCoord;
    const spline = this.spline;

    for (let r = 0; r < rowdim; r++) {
      const deltaRow = rowCoord[r] - centerRow;
      const rowOffset = r * coldim;
      for (let c = 0; c < coldim; c++) {
        const deltaCol = colCoord[c] - centerCol;
        const rotRow = deltaRow * cosa - deltaCol * sina;
        const rotCol = deltaRow * sina + deltaCol * cosa;
        const qx = rotRow * scaleRow;
        const qy = rotCol * scaleCol;

        const val = spline.evaluate(qx, qy, 0, 0);
        const interpDx = spline.evaluate(qx, qy, 1, 0);
        const interpDy = spline.evaluate(qx, qy, 0, 1);

        const scaleRowDx = scaleRow * interpDx;
        const scaleColDy = scaleCol * interpDy;
        const idx = rowOffset + c;

        derivFlux[idx] = val;
        derivCenterCol[idx] = -flux * (cosa * scaleColDy - sina * scaleRowDx);
        derivCenterRow[idx] = -flux * (sina * scaleColDy + cosa * scaleRowDx);
        derivScaleRow[idx] = flux * interpDx * rotRow;
        derivScaleCol[idx] = flux * interpDy * rotCol;
        derivRotationAngle[idx] =
          flux *
          (scaleColDy * (deltaRow * cosa - deltaCol * sina) -
            scaleRowDx * (deltaRow * sina + deltaCol * cosa));
      }
    }

    return {
      centerCol: derivCenterCol,
      centerRow: derivCenterRow,
      flux: derivFlux,
      scaleCol: derivScaleCol,
      scaleRow: derivScaleRow,
      rotationAngle: derivRotationAngle,
    };
  }
}

/** Factory helper constructing a `KeplerPrfModel` from calibration HDUs and stamp geometry. */
export function createKeplerPrfModel(
  calibration: PrfCalibrationData,
  shape: readonly [number, number],
  column: number,
  row: number,
): KeplerPrfModel {
  return new KeplerPrfModel(calibration, shape, column, row);
}
