import { expect, test } from "bun:test";
import {
  evaluatePrior,
  gaussianNegativeLogLikelihood,
  minimizeNelderMead,
  minimizePowell,
  poissonNegativeLogLikelihood,
  priorMean,
} from "../src/lib/photometry/prf/prf-optimizer";
import { extractPrfLightCurve, TpfModel } from "../src/lib/photometry/prf/prf-photometry";
import {
  BivariateCubicSpline,
  channelToModuleOutput,
  createKeplerPrfModel,
  keplerPrfFilename,
} from "../src/lib/photometry/prf/prf-spline";
import type {
  PrfCalibrationData,
  PrfCalibrationHdu,
  PrfInput,
} from "../src/lib/photometry/prf/prf-types";

/** Creates a synthetic 5-HDU Kepler PRF calibration object on a supersampled grid. */
function makeSyntheticCalibration(
  channel = 44,
  options: {
    gridSize?: number;
    cdelt?: number;
    sigmaCol?: number;
    sigmaRow?: number;
    hduSigmas?: readonly [number, number, number, number, number];
  } = {},
): PrfCalibrationData {
  const { module, output } = channelToModuleOutput(channel);
  const gridSize = options.gridSize ?? 55;
  const cdelt = options.cdelt ?? 0.2;
  const baseSigmaCol = options.sigmaCol ?? 0.9;
  const baseSigmaRow = options.sigmaRow ?? 0.9;
  const positions: readonly [number, number][] = [
    [12, 20],
    [1088, 20],
    [12, 1020],
    [1088, 1020],
    [550, 520],
  ];

  const hdus: PrfCalibrationHdu[] = positions.map(([crval1p, crval2p], idx) => {
    const data = new Float64Array(gridSize * gridSize);
    const sigC = options.hduSigmas ? options.hduSigmas[idx] : baseSigmaCol;
    const sigR = options.hduSigmas ? options.hduSigmas[idx] : baseSigmaRow;
    for (let r = 0; r < gridSize; r++) {
      const y = (r + 0.5 - gridSize / 2) * cdelt;
      for (let c = 0; c < gridSize; c++) {
        const x = (c + 0.5 - gridSize / 2) * cdelt;
        data[r * gridSize + c] = Math.exp(
          -0.5 * ((x * x) / (sigC * sigC) + (y * y) / (sigR * sigR)),
        );
      }
    }
    return {
      width: gridSize,
      height: gridSize,
      data,
      crval1p,
      crval2p,
      cdelt1p: cdelt,
      cdelt2p: cdelt,
    };
  });

  return { channel, module, output, hdus };
}

test("channelToModuleOutput and keplerPrfFilename match Kepler CCD channel table", () => {
  expect(channelToModuleOutput(1)).toEqual({ module: 2, output: 1 });
  expect(channelToModuleOutput(12)).toEqual({ module: 4, output: 4 });
  expect(channelToModuleOutput(13)).toEqual({ module: 6, output: 1 });
  expect(channelToModuleOutput(44)).toEqual({ module: 13, output: 4 });
  expect(channelToModuleOutput(72)).toEqual({ module: 20, output: 4 });
  expect(channelToModuleOutput(73)).toEqual({ module: 22, output: 1 });
  expect(channelToModuleOutput(84)).toEqual({ module: 24, output: 4 });

  expect(keplerPrfFilename(1)).toBe("kplr02.1_2011265_prf.fits");
  expect(keplerPrfFilename(44)).toBe("kplr13.4_2011265_prf.fits");
  expect(keplerPrfFilename(84)).toBe("kplr24.4_2011265_prf.fits");

  expect(() => channelToModuleOutput(0)).toThrow(RangeError);
  expect(() => channelToModuleOutput(85)).toThrow(RangeError);
  expect(() => channelToModuleOutput(-3)).toThrow(RangeError);
  expect(() => channelToModuleOutput(44.5)).toThrow(RangeError);
});

test("BivariateCubicSpline accurately interpolates polynomials, Gaussians, derivatives, and clamps out-of-bounds", () => {
  const n = 15;
  const x = Float64Array.from({ length: n }, (_, i) => -3 + (6 * i) / (n - 1));
  const y = Float64Array.from({ length: n }, (_, j) => -2 + (4 * j) / (n - 1));

  // Exact reproduction of a bicubic polynomial f(x, y) = x^3 - 2 x y^2 + 3 y - 1
  const poly = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      poly[i * n + j] = x[i] ** 3 - 2 * x[i] * y[j] ** 2 + 3 * y[j] - 1;
    }
  }
  const polySpline = new BivariateCubicSpline(x, y, poly);
  const qx = 0.73;
  const qy = -0.41;
  expect(polySpline.evaluate(qx, qy)).toBeCloseTo(qx ** 3 - 2 * qx * qy ** 2 + 3 * qy - 1, 10);
  expect(polySpline.evaluate(qx, qy, 1, 0)).toBeCloseTo(3 * qx ** 2 - 2 * qy ** 2, 10);
  expect(polySpline.evaluate(qx, qy, 0, 1)).toBeCloseTo(-4 * qx * qy + 3, 10);

  // Smooth 2D Gaussian and out-of-bounds clamping (matching scipy.interpolate.RectBivariateSpline)
  const gauss = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      gauss[i * n + j] = Math.exp(-(x[i] * x[i] + y[j] * y[j]));
    }
  }
  const gaussSpline = new BivariateCubicSpline(x, y, gauss);
  // Exact parity with scipy.interpolate.RectBivariateSpline(x, y, gauss, kx=3, ky=3, s=0)
  expect(gaussSpline.evaluate(0.3, -0.4)).toBeCloseTo(0.7778788803729253, 12);
  expect(gaussSpline.evaluate(0.3, -0.4, 1, 0)).toBeCloseTo(-0.46242604306537727, 12);
  expect(gaussSpline.evaluate(0.3, -0.4, 0, 1)).toBeCloseTo(0.6229961269886347, 12);
  expect(gaussSpline.evaluate(0.3, -0.4)).toBeCloseTo(Math.exp(-(0.09 + 0.16)), 2);
  expect(gaussSpline.evaluate(10, 0)).toBeCloseTo(gaussSpline.evaluate(3, 0), 12);
  expect(gaussSpline.evaluate(0, -10)).toBeCloseTo(gaussSpline.evaluate(0, -2), 12);
});

test("createKeplerPrfModel weights 5 HDUs by inverse distance, normalizes flux, and handles scale, rotation, and gradient", () => {
  // Give HDU 0 (at 12, 20) a sharper PSF (sigma=0.6) and HDU 3 (at 1088, 1020) a wider PSF (sigma=1.5)
  const cal = makeSyntheticCalibration(44, {
    hduSigmas: [0.6, 1.0, 1.0, 1.5, 1.0],
  });
  const nearCorner0 = createKeplerPrfModel(cal, [9, 9], 8, 16);
  const nearCorner3 = createKeplerPrfModel(cal, [9, 9], 1084, 1016);

  const img0 = nearCorner0.evaluate(12.5, 20.5, 1000);
  const img3 = nearCorner3.evaluate(1088.5, 1020.5, 1000);

  // Peak pixel near sharper HDU 0 must be significantly higher than near wider HDU 3
  const peak0 = Math.max(...img0);
  const peak3 = Math.max(...img3);
  expect(peak0).toBeGreaterThan(peak3 * 3);

  // Total integrated flux on a 9x9 stamp should recover ~1000
  const sum0 = img0.reduce((a, b) => a + b, 0);
  expect(sum0).toBeCloseTo(1000, -1);

  // Elliptical PSF rotated by pi/2 should swap row and col axes
  const ellipticalCal = makeSyntheticCalibration(44, { sigmaCol: 1.4, sigmaRow: 0.7 });
  const ellModel = createKeplerPrfModel(ellipticalCal, [9, 9], 545, 515);
  const unrotated = ellModel.evaluate(549.5, 519.5, 1000, 1, 1, 0);
  const rotated90 = ellModel.evaluate(549.5, 519.5, 1000, 1, 1, Math.PI / 2);
  // Pixel (row=4, col=6) unrotated should match pixel (row=6, col=4) when rotated by 90 deg
  expect(rotated90[6 * 9 + 4]).toBeCloseTo(unrotated[4 * 9 + 6], 4);

  // Scale stretch narrows the profile when scale > 1
  const stretched = ellModel.evaluate(549.5, 519.5, 1000, 1.3, 1.3, 0);
  expect(stretched[4 * 9 + 6]).toBeLessThan(unrotated[4 * 9 + 6]);

  // Gradient matches central finite differences
  const eps = 1e-5;
  const c0 = 549.3;
  const r0 = 519.7;
  const f0 = 1200;
  const sc0 = 1.05;
  const sr0 = 0.95;
  const ang0 = 0.25;
  const grad = ellModel.gradient(c0, r0, f0, sc0, sr0, ang0);
  const pIdx = 4 * 9 + 5;
  const fdCol =
    (ellModel.evaluate(c0 + eps, r0, f0, sc0, sr0, ang0)[pIdx] -
      ellModel.evaluate(c0 - eps, r0, f0, sc0, sr0, ang0)[pIdx]) /
    (2 * eps);
  const fdRow =
    (ellModel.evaluate(c0, r0 + eps, f0, sc0, sr0, ang0)[pIdx] -
      ellModel.evaluate(c0, r0 - eps, f0, sc0, sr0, ang0)[pIdx]) /
    (2 * eps);
  const fdAng =
    (ellModel.evaluate(c0, r0, f0, sc0, sr0, ang0 + eps)[pIdx] -
      ellModel.evaluate(c0, r0, f0, sc0, sr0, ang0 - eps)[pIdx]) /
    (2 * eps);
  expect(grad.centerCol[pIdx]).toBeCloseTo(fdCol, 4);
  expect(grad.centerRow[pIdx]).toBeCloseTo(fdRow, 4);
  expect(grad.rotationAngle[pIdx]).toBeCloseTo(fdAng, 4);
});

test("priors, likelihoods, and Powell/Nelder-Mead optimizers behave accurately", () => {
  expect(evaluatePrior({ kind: "fixed", value: 3 }, 3)).toBe(0);
  expect(evaluatePrior({ kind: "fixed", value: 3 }, 3.1)).toBe(Infinity);
  expect(evaluatePrior({ kind: "uniform", lower: 0, upper: 10 }, 5)).toBeCloseTo(Math.log(10), 12);
  expect(evaluatePrior({ kind: "uniform", lower: 0, upper: 10 }, -0.1)).toBe(Infinity);
  expect(evaluatePrior({ kind: "gaussian", mean: 2, variance: 4 }, 2)).toBeCloseTo(
    0.5 * Math.log(8 * Math.PI),
    12,
  );
  expect(priorMean({ kind: "uniform", lower: 2, upper: 8 })).toBe(5);

  expect(poissonNegativeLogLikelihood([10, 20], [10, 20])).toBeCloseTo(
    10 - 10 * Math.log(10) + 20 - 20 * Math.log(20),
    12,
  );
  expect(poissonNegativeLogLikelihood([10, 20], [10, 0])).toBe(Infinity);
  expect(poissonNegativeLogLikelihood([10, 20], [10, -1])).toBe(Infinity);
  expect(gaussianNegativeLogLikelihood([10, 20], [11, 18], [2, 2])).toBeCloseTo(
    0.5 * (0.25 + 1.0),
    12,
  );

  // Minimize Rosenbrock-like bowl with both optimizers
  const bowl = (x: Float64Array) => (x[0] - 2.5) ** 2 + 4 * (x[1] + 1.25) ** 2;
  const powell = minimizePowell(bowl, [0, 0], { tol: 1e-6 });
  const nm = minimizeNelderMead(bowl, [0, 0], { tol: 1e-6 });
  expect(powell.x[0]).toBeCloseTo(2.5, 4);
  expect(powell.x[1]).toBeCloseTo(-1.25, 4);
  expect(nm.x[0]).toBeCloseTo(2.5, 4);
  expect(nm.x[1]).toBeCloseTo(-1.25, 4);
});

test("extractPrfLightCurve accurately recovers true star flux curve, background, and motion", () => {
  const cal = makeSyntheticCalibration(44);
  const width = 9;
  const height = 9;
  const col0 = 545;
  const row0 = 515;
  const prfModel = createKeplerPrfModel(cal, [height, width], col0, row0);

  const nCadences = 12;
  const frameSize = width * height;
  const values = new Float64Array(nCadences * frameSize);
  const background = new Float64Array(nCadences * frameSize);
  const posCorr1 = new Float64Array(nCadences);
  const posCorr2 = new Float64Array(nCadences);
  const trueFlux = new Float64Array(nCadences);
  const trueBg = new Float64Array(nCadences);
  const baseCol = col0 + 4.3;
  const baseRow = row0 + 4.7;

  for (let c = 0; c < nCadences; c++) {
    const flux = c >= 4 && c <= 7 ? 45000 : 50000 + 800 * Math.sin(c * 0.5);
    const bg = 120 + 5 * Math.cos(c * 0.4);
    const dx = 0.15 * Math.sin(c * 0.6);
    const dy = -0.12 * Math.cos(c * 0.5);
    trueFlux[c] = flux;
    trueBg[c] = bg;
    posCorr1[c] = dx;
    posCorr2[c] = dy;

    const starImg = prfModel.evaluate(baseCol + dx, baseRow + dy, flux);
    for (let p = 0; p < frameSize; p++) {
      values[c * frameSize + p] = starImg[p];
      background[c * frameSize + p] = bg;
    }
  }

  const input: PrfInput = {
    mission: "Kepler",
    channel: 44,
    targetId: 8462852,
    time: Float64Array.from({ length: nCadences }, (_, i) => 100 + i * 0.02),
    pixelFrames: {
      width,
      height,
      values,
      background,
      cadenceRows: Uint32Array.from({ length: nCadences }, (_, i) => i),
      column: col0,
      row: row0,
    },
    posCorr1,
    posCorr2,
    calibration: cal,
  };

  const result = extractPrfLightCurve(input, { fit_background: true, fit_motion: false });

  expect(result.diagnostics.method).toBe("prf");
  expect(result.diagnostics.channel).toBe(44);
  expect(result.diagnostics.module).toBe(13);
  expect(result.diagnostics.output).toBe(4);
  expect(result.diagnostics.fittedCadences).toBe(nCadences);
  expect(result.diagnostics.warnings.some((w) => w.toLowerCase().includes("experimental"))).toBe(
    true,
  );

  for (let c = 0; c < nCadences; c++) {
    expect(Math.abs(result.flux[c] - trueFlux[c]) / trueFlux[c]).toBeLessThan(2e-3);
    // Gaussian background prior centered at median(bg) introduces mild Bayesian MAP shrinkage (~1 e-/s)
    expect(Math.abs(result.diagnostics.backgroundFlux[c] - trueBg[c])).toBeLessThan(1.5);
    expect(result.diagnostics.starCol[c]).toBeCloseTo(baseCol, 2);
    expect(result.diagnostics.starRow[c]).toBeCloseTo(baseRow, 2);
    expect(result.fluxError[c]).toBeGreaterThan(0);
    expect(Number.isFinite(result.fluxError[c])).toBe(true);
  }

  // With a flat uniform background prior, background recovery is unbiased to < 0.05 e-/s
  const flatBgResult = extractPrfLightCurve(input, {
    fit_background: true,
    background_prior: { flux: { kind: "uniform", lower: 1, upper: 500 } },
  });
  for (let c = 0; c < nCadences; c++) {
    expect(Math.abs(flatBgResult.flux[c] - trueFlux[c]) / trueFlux[c]).toBeLessThan(5e-4);
    expect(Math.abs(flatBgResult.diagnostics.backgroundFlux[c] - trueBg[c])).toBeLessThan(0.05);
  }
});

test("supports multi-star fitting, fit_focus, fit_motion, cadences subset, fixed priors, and Nelder-Mead", () => {
  const cal = makeSyntheticCalibration(13, { sigmaCol: 1.0, sigmaRow: 0.8 });
  const width = 11;
  const height = 11;
  const col0 = 540;
  const row0 = 510;
  const prfModel = createKeplerPrfModel(cal, [height, width], col0, row0);

  const nCadences = 6;
  const frameSize = width * height;
  const values = new Float64Array(nCadences * frameSize);

  const star1Col = col0 + 3.8;
  const star1Row = row0 + 5.2;
  const star2Col = col0 + 7.4;
  const star2Row = row0 + 6.1;
  const star1Flux = [30000, 29000, 28000, 31000, 30500, 29500];
  const star2Flux = [12000, 12500, 13000, 11500, 12200, 12800];
  const trueBg = 80;

  for (let c = 0; c < nCadences; c++) {
    const img1 = prfModel.evaluate(star1Col, star1Row, star1Flux[c]);
    const img2 = prfModel.evaluate(star2Col, star2Row, star2Flux[c]);
    for (let p = 0; p < frameSize; p++) {
      values[c * frameSize + p] = img1[p] + img2[p] + trueBg;
    }
  }

  const input: PrfInput = {
    mission: "K2",
    channel: 13,
    targetId: 201367065,
    time: Float64Array.from({ length: nCadences }, (_, i) => 2000 + i * 0.02),
    pixelFrames: {
      width,
      height,
      values,
      background: null,
      cadenceRows: Uint32Array.from({ length: nCadences }, (_, i) => i),
      column: col0,
      row: row0,
    },
    calibration: cal,
  };

  const twoStarPriors = [
    {
      col: { kind: "fixed" as const, value: star1Col },
      row: { kind: "fixed" as const, value: star1Row },
      flux: { kind: "uniform" as const, lower: 0, upper: 100000 },
      targetId: "star-1",
    },
    {
      col: { kind: "gaussian" as const, mean: star2Col + 0.1, variance: 0.5 },
      row: { kind: "gaussian" as const, mean: star2Row - 0.1, variance: 0.5 },
      flux: { kind: "uniform" as const, lower: 0, upper: 100000 },
      targetId: "star-2",
    },
  ];

  // Fit subset of cadences [1, 3, 5] and return star 0 with Powell
  const powellRes = extractPrfLightCurve(input, {
    cadences: [1, 3, 5],
    star_priors: twoStarPriors,
    background_prior: { flux: { kind: "gaussian", mean: 80, variance: 25 } },
    fit_background: true,
    optimizer_method: "powell",
    star_index: 0,
  });

  expect(powellRes.diagnostics.fittedCadences).toBe(3);
  expect(powellRes.diagnostics.starCount).toBe(2);
  expect(Number.isNaN(powellRes.flux[0])).toBe(true);
  expect(Number.isNaN(powellRes.flux[2])).toBe(true);
  expect(Number.isNaN(powellRes.flux[4])).toBe(true);
  for (const c of [1, 3, 5]) {
    expect(Math.abs(powellRes.flux[c] - star1Flux[c]) / star1Flux[c]).toBeLessThan(2e-3);
    // Fixed prior must remain strictly exact
    expect(powellRes.diagnostics.starCol[c]).toBe(star1Col);
    expect(powellRes.diagnostics.starRow[c]).toBe(star1Row);
  }

  // Return star 1 using Nelder-Mead
  const nmRes = extractPrfLightCurve(input, {
    cadences: [1, 3],
    star_priors: twoStarPriors,
    background_prior: { flux: { kind: "gaussian", mean: 80, variance: 25 } },
    fit_background: true,
    optimizer_method: "nelder-mead",
    star_index: 1,
  });
  for (const c of [1, 3]) {
    expect(Math.abs(nmRes.flux[c] - star2Flux[c]) / star2Flux[c]).toBeLessThan(5e-3);
    expect(nmRes.diagnostics.starCol[c]).toBeCloseTo(star2Col, 2);
    expect(nmRes.diagnostics.starRow[c]).toBeCloseTo(star2Row, 2);
  }

  // Verify fit_focus and fit_motion modes on a single shifted + slightly scaled frame via TpfModel
  const shiftedImg = prfModel.evaluate(star1Col + 0.2, star1Row - 0.15, 25000, 1.03, 0.98, 0.05);
  for (let p = 0; p < frameSize; p++) shiftedImg[p] += 50;

  const focusMotionModel = new TpfModel({
    starPriors: [
      {
        col: { kind: "fixed", value: star1Col },
        row: { kind: "fixed", value: star1Row },
        flux: { kind: "uniform", lower: 0, upper: 80000 },
      },
    ],
    backgroundPrior: { flux: { kind: "gaussian", mean: 50, variance: 100 } },
    focusPrior: {
      scale_col: { kind: "gaussian", mean: 1.0, variance: 0.01 },
      scale_row: { kind: "gaussian", mean: 1.0, variance: 0.01 },
      rotation_angle: { kind: "uniform", lower: -1, upper: 1 },
    },
    motionPrior: {
      shift_col: { kind: "gaussian", mean: 0, variance: 1.0 },
      shift_row: { kind: "gaussian", mean: 0, variance: 1.0 },
    },
    prfModel,
    fitBackground: true,
    fitFocus: true,
    fitMotion: true,
  });
  const fitFM = focusMotionModel.fit(shiftedImg, {
    lossFunction: "gaussian",
    optimizerMethod: "powell",
    tol: 1e-5,
  });
  expect(Math.abs(fitFM.parameters.stars[0].flux - 25000) / 25000).toBeLessThan(5e-3);
  expect(fitFM.parameters.motion.shift_col).toBeCloseTo(0.2, 2);
  expect(fitFM.parameters.motion.shift_row).toBeCloseTo(-0.15, 2);
  expect(fitFM.parameters.focus.scale_col).toBeCloseTo(1.03, 2);
  expect(fitFM.parameters.focus.scale_row).toBeCloseTo(0.98, 2);
});

test("rejects TESS mission, missing/invalid channels, and missing calibration data", () => {
  const cal = makeSyntheticCalibration(44);
  const baseInput: PrfInput = {
    mission: "Kepler",
    channel: 44,
    time: new Float64Array([0]),
    pixelFrames: {
      width: 5,
      height: 5,
      values: new Float64Array(25).fill(100),
      cadenceRows: new Uint32Array([0]),
      column: 545,
      row: 515,
    },
    calibration: cal,
  };

  expect(() => extractPrfLightCurve({ ...baseInput, mission: "TESS" })).toThrow("Kepler and K2");
  expect(() => extractPrfLightCurve({ ...baseInput, mission: null })).toThrow("Kepler and K2");
  expect(() => extractPrfLightCurve({ ...baseInput, channel: null })).toThrow("channel");
  expect(() => extractPrfLightCurve({ ...baseInput, channel: 0 })).toThrow(RangeError);
  expect(() => extractPrfLightCurve({ ...baseInput, channel: 85 })).toThrow(RangeError);
  expect(() => extractPrfLightCurve({ ...baseInput, calibration: null })).toThrow("calibration");
  expect(() =>
    extractPrfLightCurve({ ...baseInput, calibration: makeSyntheticCalibration(12) }),
  ).toThrow("does not match");
  expect(() => extractPrfLightCurve({ ...baseInput, pixelFrames: null })).toThrow("pixel frames");
});
