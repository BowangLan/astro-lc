import { describe, expect, test } from "bun:test";
import { correctCbvLightCurve } from "../src/lib/correctors/cbvcorrector/cbvcorrector";
import {
  alignCbvSet,
  brentMinimizeBounded,
  createPrng,
  defaultLombScargleFrequencies,
  fitElasticNet,
  interpolateCbvSet,
  lombScarglePower,
  median,
  overfitMetricLombScargle,
  pchipInterpolate,
  underfitMetricNeighbors,
} from "../src/lib/correctors/cbvcorrector/cbv-numerics";
import type { CbvInput, CbvSet } from "../src/lib/correctors/cbvcorrector/cbv-types";

function rmsCentered(values: Float64Array, mask?: readonly boolean[]): number {
  const finite: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (mask && !mask[i]) continue;
    if (Number.isFinite(values[i])) finite.push(values[i]);
  }
  const mean = finite.reduce((sum, v) => sum + v, 0) / finite.length;
  const sq = finite.reduce((sum, v) => sum + (v - mean) ** 2, 0);
  return Math.sqrt(sq / finite.length);
}

function makeGaussianNoise(length: number, sigma: number, seed: number): Float64Array {
  const rng = createPrng(seed);
  const out = new Float64Array(length);
  for (let i = 0; i < length; i++) {
    const u1 = Math.max(Number.MIN_VALUE, rng());
    const u2 = rng();
    out[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * sigma;
  }
  return out;
}

function makeSyntheticSystem(count = 240) {
  const time = Float64Array.from({ length: count }, (_, i) => 1500 + i * 0.02);
  const cadenceno = Int32Array.from({ length: count }, (_, i) => 10000 + i);

  // Orthonormal zero-mean basis vectors (matching SVD-derived Kepler/TESS CBVs, ||v_k||_2 = 1)
  const norm = Math.sqrt(2 / count);
  const v1 = new Float64Array(count);
  const v2 = new Float64Array(count);
  const v3 = new Float64Array(count);
  const v4 = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const theta = (2 * Math.PI * i) / count;
    v1[i] = Math.sin(theta) * norm;
    v2[i] = Math.cos(theta) * norm;
    v3[i] = Math.sin(2 * theta) * norm;
    v4[i] = Math.cos(2 * theta) * norm;
  }

  // True astrophysical flux: constant baseline + transit dip at cadences 110..118
  const trueFlux = new Float64Array(count);
  const noise = makeGaussianNoise(count, 2.0, 42);
  for (let i = 0; i < count; i++) {
    const transit = i >= 110 && i < 118 ? -120 : 0;
    trueFlux[i] = 10000 + transit + noise[i];
  }

  // Inject large systematic trends from v1 and v2 (peak ~420 and ~260 e-/s)
  const sysAmp1 = 420 / norm;
  const sysAmp2 = -260 / norm;
  const observedFlux = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    observedFlux[i] = trueFlux[i] + sysAmp1 * v1[i] + sysAmp2 * v2[i];
  }

  const fluxError = new Float64Array(count).fill(2.0);
  const singleScaleCbv: CbvSet = {
    cbvType: "SingleScale",
    time,
    cadenceno,
    gapIndicators: new Array<boolean>(count).fill(false),
    vectors: { 1: v1, 2: v2, 3: v3, 4: v4 },
  };

  // Neighboring stars sharing the same CBV systematics with varying amplitudes + independent noise
  const neighborFluxes: Float64Array[] = [];
  for (let k = 0; k < 12; k++) {
    const nNoise = makeGaussianNoise(count, 3.0, 100 + k);
    const a1 = (300 + 35 * k) / norm;
    const a2 = (-200 - 20 * (k % 4)) / norm;
    const arr = new Float64Array(count);
    for (let i = 0; i < count; i++) {
      arr[i] = 8000 + 500 * k + a1 * v1[i] + a2 * v2[i] + nNoise[i];
    }
    neighborFluxes.push(arr);
  }

  const input: CbvInput = {
    time,
    flux: observedFlux,
    fluxError,
    cadenceno,
    unit: "e-/s",
    mission: "TESS",
    cbvs: [singleScaleCbv],
    neighborFluxes,
  };

  const transitMask = Array.from({ length: count }, (_, i) => !(i >= 108 && i < 120));

  return { input, trueFlux, transitMask, v1, v2, v3, v4, singleScaleCbv, sysAmp1, sysAmp2 };
}

describe("CBV alignment and PCHIP interpolation", () => {
  test("alignCbvSet aligns by cadenceno, NaNs missing cadences, and warns when poorly aligned", () => {
    const cbv: CbvSet = {
      cbvType: "SingleScale",
      time: Float64Array.of(10, 11, 12, 13, 14),
      cadenceno: Int32Array.of(100, 101, 102, 103, 104),
      gapIndicators: [false, false, true, false, false],
      vectors: {
        1: Float64Array.of(0.1, 0.2, 0.3, 0.4, 0.5),
        2: Float64Array.of(-0.5, -0.4, -0.3, -0.2, -0.1),
      },
    };

    const warnings: string[] = [];
    const aligned = alignCbvSet(cbv, Int32Array.of(101, 102, 105, 104), (m) => warnings.push(m));
    expect(Array.from(aligned.cadenceno)).toEqual([101, 102, 105, 104]);
    expect(aligned.vectors[1][0]).toBeCloseTo(0.2, 12);
    expect(aligned.vectors[1][1]).toBeCloseTo(0.3, 12);
    expect(Number.isNaN(aligned.vectors[1][2])).toBe(true);
    expect(aligned.vectors[1][3]).toBeCloseTo(0.5, 12);
    expect(aligned.gapIndicators).toEqual([false, true, true, false]);
    expect(warnings).toHaveLength(0);

    // Poor alignment (>50% missing) triggers warning
    const poorWarnings: string[] = [];
    alignCbvSet(cbv, Int32Array.of(100, 200, 201, 202), (m) => poorWarnings.push(m));
    expect(poorWarnings.length).toBeGreaterThan(0);
    expect(poorWarnings[0]).toContain("interpolate_cbvs");
  });

  test("pchipInterpolate preserves monotonicity and handles extrapolate=false vs true", () => {
    // Monotone step-like data (classic Fritsch-Carlson overshoot test)
    const x = Float64Array.of(0, 1, 2, 3, 4, 5);
    const y = Float64Array.of(0, 0, 0, 1, 1, 1);
    const xQuery = Float64Array.of(-0.5, 0, 0.5, 2.25, 2.5, 2.75, 4.5, 5, 5.5);

    const noExtrap = pchipInterpolate(x, y, xQuery, false);
    expect(Number.isNaN(noExtrap[0])).toBe(true);
    expect(Number.isNaN(noExtrap[8])).toBe(true);
    // Exact at knots
    expect(noExtrap[1]).toBeCloseTo(0, 12);
    expect(noExtrap[7]).toBeCloseTo(1, 12);
    // Zero overshoot on flat segments and exact SciPy PchipInterpolator values on transition [2, 3]
    expect(noExtrap[2]).toBeCloseTo(0, 12);
    expect(noExtrap[6]).toBeCloseTo(1, 12);
    expect(noExtrap[3]).toBeCloseTo(0.15625, 10);
    expect(noExtrap[4]).toBeCloseTo(0.5, 10);
    expect(noExtrap[5]).toBeCloseTo(0.84375, 10);

    // Linear function is reproduced exactly including extrapolation
    const xLin = Float64Array.of(1, 2, 4, 7);
    const yLin = Float64Array.from(xLin, (v) => 3 * v - 5);
    const xOut = Float64Array.of(0, 1.5, 5.5, 9);
    const extrap = pchipInterpolate(xLin, yLin, xOut, true);
    xOut.forEach((v, idx) => expect(extrap[idx]).toBeCloseTo(3 * v - 5, 10));
  });

  test("interpolateCbvSet skips gapped cadences and respects extrapolate flag", () => {
    const cbv: CbvSet = {
      cbvType: "SingleScale",
      time: Float64Array.of(10, 11, 12, 13, 14),
      cadenceno: Int32Array.of(1, 2, 3, 4, 5),
      gapIndicators: [false, false, true, false, false],
      vectors: {
        // Index 2 is gapped with bogus huge value that must be ignored
        1: Float64Array.of(0, 1, 9999, 3, 4),
      },
    };

    const targetTime = Float64Array.of(9, 10.5, 12, 13.5, 15);
    const warnNoExtrap: string[] = [];
    const interpNoExtrap = interpolateCbvSet(cbv, targetTime, false, null, (m) =>
      warnNoExtrap.push(m),
    );
    expect(interpNoExtrap.vectors[1][0]).toBe(0);
    expect(interpNoExtrap.vectors[1][1]).toBeCloseTo(0.5, 6);
    expect(interpNoExtrap.vectors[1][2]).toBeCloseTo(2.0, 6);
    expect(interpNoExtrap.vectors[1][3]).toBeCloseTo(3.5, 6);
    expect(interpNoExtrap.vectors[1][4]).toBe(0);
    expect(warnNoExtrap.length).toBeGreaterThan(0);

    const interpExtrap = interpolateCbvSet(cbv, targetTime, true);
    expect(interpExtrap.vectors[1][0]).toBeCloseTo(-1.0, 6);
    expect(interpExtrap.vectors[1][4]).toBeCloseTo(5.0, 6);
  });

  test("correctCbvLightCurve interpolates CBVs onto shifted timestamps (extrapolate false vs true)", () => {
    // CBVs defined on a coarser time grid [1001..1009]
    const nCbv = 81;
    const cbvTime = Float64Array.from({ length: nCbv }, (_, i) => 1001 + i * 0.1);
    const cbvCad = Int32Array.from({ length: nCbv }, (_, i) => i + 1);
    const cbvVec = Float64Array.from(cbvTime, (t) => (t - 1005) / 4);

    // Light curve extends slightly beyond CBV time range: [1000.6 .. 1009.4]
    const nLc = 111;
    const lcTime = Float64Array.from({ length: nLc }, (_, i) => 1000.6 + i * 0.08);
    const trueSys = Float64Array.from(lcTime, (t) => 500 * ((t - 1005) / 4));
    const lcFlux = Float64Array.from(trueSys, (s) => 10000 + s);
    const lcErr = new Float64Array(nLc).fill(1.0);

    const input: CbvInput = {
      time: lcTime,
      flux: lcFlux,
      fluxError: lcErr,
      unit: "e-/s",
      mission: "TESS",
      cbvs: [
        {
          cbvType: "SingleScale",
          time: cbvTime,
          cadenceno: cbvCad,
          vectors: { 1: cbvVec },
        },
      ],
    };

    const noExtrap = correctCbvLightCurve(input, {
      solver: "gaussian_prior",
      interpolate_cbvs: true,
      extrapolate_cbvs: false,
      cbv_type: ["SingleScale"],
      cbv_indices: [[1]],
      alpha: 1e-12,
    });
    expect(noExtrap.diagnostics.interpolated).toBe(true);
    expect(noExtrap.diagnostics.extrapolated).toBe(false);
    expect(noExtrap.diagnostics.warnings.length).toBeGreaterThan(0);

    const withExtrap = correctCbvLightCurve(input, {
      solver: "gaussian_prior",
      interpolate_cbvs: true,
      extrapolate_cbvs: true,
      cbv_type: ["SingleScale"],
      cbv_indices: [[1]],
      alpha: 1e-12,
    });
    expect(withExtrap.diagnostics.interpolated).toBe(true);
    expect(withExtrap.diagnostics.extrapolated).toBe(true);
    // Linear trend extrapolated across all cadences recovers flat 10000 e-/s everywhere
    expect(rmsCentered(withExtrap.flux)).toBeLessThan(1e-6);
    expect(rmsCentered(withExtrap.flux)).toBeLessThan(rmsCentered(noExtrap.flux));
  });
});

describe("CBV solvers: gaussian_prior, elasticnet, and goodness-optimized correct", () => {
  test("gaussian_prior removes systematics, preserves transit and median, and propagates errors", () => {
    const { input, trueFlux, transitMask, sysAmp1, sysAmp2 } = makeSyntheticSystem();
    const fluxBefore = input.flux.slice();

    const rawErrRms = rmsCentered(Float64Array.from(input.flux, (v, i) => v - trueFlux[i]));
    const result = correctCbvLightCurve(input, {
      solver: "gaussian_prior",
      cbv_type: ["SingleScale"],
      cbv_indices: [[1, 2, 3, 4]],
      cadence_mask: transitMask,
      alpha: 1e-20,
      propagate_errors: true,
      random_seed: 77,
    });

    const corrErrRms = rmsCentered(Float64Array.from(result.flux, (v, i) => v - trueFlux[i]));
    expect(corrErrRms).toBeLessThan(rawErrRms / 50);
    // Model is zero-median so baseline flux level is preserved
    expect(Math.abs(median(result.diagnostics.model))).toBeLessThan(1e-10);
    expect(Math.abs(median(result.flux) - median(trueFlux))).toBeLessThan(20);
    // Transit depth around cadence 114 is preserved
    const transitDepth = median(result.flux) - result.flux[114];
    expect(transitDepth).toBeGreaterThan(100);
    expect(transitDepth).toBeLessThan(140);
    // Fit mask excludes masked transit cadences
    expect(result.diagnostics.fitMask.slice(108, 120).every((on) => !on)).toBe(true);
    expect(result.diagnostics.coefficients).toHaveLength(5); // 4 CBVs + Constant
    expect(Math.abs(result.diagnostics.coefficients[0] - sysAmp1)).toBeLessThan(15);
    expect(Math.abs(result.diagnostics.coefficients[1] - sysAmp2)).toBeLessThan(15);
    expect(result.diagnostics.overFittingScore).toBeNull();
    expect(result.diagnostics.underFittingScore).toBeNull();

    // Reproducible uncertainty propagation increases fluxError slightly
    const repeat = correctCbvLightCurve(input, {
      solver: "gaussian_prior",
      cbv_type: ["SingleScale"],
      cbv_indices: [[1, 2, 3, 4]],
      cadence_mask: transitMask,
      alpha: 1e-20,
      propagate_errors: true,
      random_seed: 77,
    });
    expect(result.fluxError).toEqual(repeat.fluxError);
    expect(result.fluxError.some((e, i) => e > input.fluxError![i])).toBe(true);
    // Input arrays were not mutated
    expect(input.flux).toEqual(fluxBefore);
  });

  test("gaussian_prior supports alpha = 0 (unregularized) and maps NaN cadences cleanly", () => {
    const { input, trueFlux } = makeSyntheticSystem();
    const fluxWithNaN = input.flux.slice();
    fluxWithNaN[5] = NaN;
    fluxWithNaN[50] = NaN;

    const result = correctCbvLightCurve(
      { ...input, flux: fluxWithNaN },
      {
        solver: "gaussian_prior",
        cbv_type: ["SingleScale"],
        cbv_indices: [[1, 2]],
        alpha: 0,
      },
    );

    expect(result.flux).toHaveLength(input.time.length);
    expect(Number.isNaN(result.flux[5])).toBe(true);
    expect(Number.isNaN(result.flux[50])).toBe(true);
    expect(result.diagnostics.fitMask[5]).toBe(false);
    expect(result.diagnostics.retainedCadenceIndices).not.toContain(5);
    expect(result.diagnostics.retainedCadenceIndices).not.toContain(50);

    const diff = Float64Array.from(result.flux, (v, i) => v - trueFlux[i]);
    expect(rmsCentered(diff)).toBeLessThan(15);
  });

  test("elasticnet removes systematics, preserves median, and shrinks coefficients under stronger L1/L2", () => {
    const { input, trueFlux, transitMask, sysAmp1, sysAmp2 } = makeSyntheticSystem();
    const rawErrRms = rmsCentered(Float64Array.from(input.flux, (v, i) => v - trueFlux[i]));

    const weakReg = correctCbvLightCurve(input, {
      solver: "elasticnet",
      cbv_type: ["SingleScale"],
      cbv_indices: [[1, 2, 3, 4]],
      cadence_mask: transitMask,
      alpha: 1e-8,
      l1_ratio: 0.01,
      max_iter: 2000,
      tol: 1e-6,
    });

    const corrErrRms = rmsCentered(Float64Array.from(weakReg.flux, (v, i) => v - trueFlux[i]));
    expect(corrErrRms).toBeLessThan(rawErrRms / 50);
    // Model excludes trailing constant and is zero-median, preserving baseline flux level
    expect(Math.abs(median(weakReg.diagnostics.model))).toBeLessThan(1e-10);
    expect(Math.abs(median(weakReg.flux) - median(trueFlux))).toBeLessThan(20);
    expect(Math.abs(weakReg.diagnostics.coefficients[0] - sysAmp1)).toBeLessThan(15);
    expect(Math.abs(weakReg.diagnostics.coefficients[1] - sysAmp2)).toBeLessThan(15);
    expect(Math.abs(weakReg.diagnostics.coefficients[2])).toBeLessThan(20);
    expect(Math.abs(weakReg.diagnostics.coefficients[3])).toBeLessThan(20);

    const strongLasso = correctCbvLightCurve(input, {
      solver: "elasticnet",
      cbv_type: ["SingleScale"],
      cbv_indices: [[1, 2, 3, 4]],
      cadence_mask: transitMask,
      alpha: 0.1,
      l1_ratio: 1.0,
      max_iter: 2000,
    });
    // Pure L1 (Lasso) zeroes out irrelevant CBV 3 and CBV 4 while shrinking active CBVs
    expect(Math.abs(strongLasso.diagnostics.coefficients[2])).toBe(0);
    expect(Math.abs(strongLasso.diagnostics.coefficients[3])).toBe(0);
    expect(Math.abs(strongLasso.diagnostics.coefficients[0])).toBeLessThan(
      Math.abs(weakReg.diagnostics.coefficients[0]),
    );
  });

  test("correct solver optimizes alpha with neighborFluxes and improves under-fitting score", () => {
    const { input, trueFlux, transitMask } = makeSyntheticSystem();
    const rawUnderScore = underfitMetricNeighbors(input.flux, input.neighborFluxes!);
    // For n=240 cadences with 12 strongly correlated neighbors, upstream sigmoidInv sits near ~0.37
    expect(rawUnderScore).toBeLessThan(0.5);

    const result = correctCbvLightCurve(input, {
      solver: "correct",
      cbv_type: ["SingleScale"],
      cbv_indices: [[1, 2, 3, 4]],
      cadence_mask: transitMask,
      alpha_bounds: [1e-4, 10],
      target_over_score: 0.5,
      target_under_score: 0.8,
      max_iter: 40,
      random_seed: 123,
    });

    expect(result.diagnostics.solver).toBe("correct");
    expect(result.diagnostics.alpha).toBeGreaterThanOrEqual(1e-4);
    expect(result.diagnostics.alpha).toBeLessThanOrEqual(10);
    expect(result.diagnostics.overFittingScore).not.toBeNull();
    expect(result.diagnostics.underFittingScore).not.toBeNull();
    expect(result.diagnostics.overFittingScore!).toBeGreaterThanOrEqual(0.5);
    expect(result.diagnostics.underFittingScore!).toBeGreaterThan(0.8);

    const rawErrRms = rmsCentered(Float64Array.from(input.flux, (v, i) => v - trueFlux[i]));
    const corrErrRms = rmsCentered(Float64Array.from(result.flux, (v, i) => v - trueFlux[i]));
    expect(corrErrRms).toBeLessThan(rawErrRms / 20);
  });

  test("correct solver gracefully handles missing neighborFluxes with a warning", () => {
    const { input } = makeSyntheticSystem();
    const noNeighborsInput: CbvInput = { ...input, neighborFluxes: null };

    const result = correctCbvLightCurve(noNeighborsInput, {
      solver: "correct",
      cbv_type: ["SingleScale"],
      cbv_indices: [[1, 2]],
      alpha_bounds: [1e-4, 1e4],
      target_over_score: 0.5,
      target_under_score: 0.5,
      max_iter: 25,
      random_seed: 11,
    });

    expect(result.diagnostics.overFittingScore).not.toBeNull();
    expect(result.diagnostics.overFittingScore!).toBeGreaterThanOrEqual(0);
    expect(result.diagnostics.overFittingScore!).toBeLessThanOrEqual(1);
    expect(result.diagnostics.underFittingScore).toBeNull();
    expect(result.diagnostics.warnings.some((w) => w.includes("neighboring"))).toBe(true);
    expect(result.flux.every(Number.isFinite)).toBe(true);
  });
});

describe("TESS multi-type CBVs and extra design matrices", () => {
  test("supports ['SingleScale', 'Spike'] with 'ALL' indices on TESS", () => {
    const count = 200;
    const time = Float64Array.from({ length: count }, (_, i) => 2000 + i * 0.02);
    const cadenceno = Int32Array.from({ length: count }, (_, i) => 500 + i);
    const drift = Float64Array.from({ length: count }, (_, i) => i / count - 0.5);
    const spike1 = new Float64Array(count);
    const spike2 = new Float64Array(count);
    spike1[40] = 1;
    spike2[130] = 1;

    const noise = makeGaussianNoise(count, 0.5, 99);
    const flux = Float64Array.from(
      { length: count },
      (_, i) => 5000 + 300 * drift[i] + 150 * spike1[i] - 90 * spike2[i] + noise[i],
    );

    const result = correctCbvLightCurve(
      {
        time,
        flux,
        fluxError: new Float64Array(count).fill(0.5),
        cadenceno,
        unit: "electron / second",
        mission: "TESS",
        cbvs: [
          { cbvType: "SingleScale", time, cadenceno, vectors: { 1: drift } },
          { cbvType: "Spike", time, cadenceno, vectors: { 1: spike1, 2: spike2 } },
        ],
      },
      {
        solver: "gaussian_prior",
        cbv_type: ["SingleScale", "Spike"],
        cbv_indices: [[1], "ALL"],
        alpha: 1e-16,
      },
    );

    expect(result.diagnostics.cbvTypesUsed).toEqual(["SingleScale", "Spike"]);
    expect(result.diagnostics.vectorCount).toBe(3);
    expect(result.diagnostics.coefficients[0]).toBeCloseTo(300, 0);
    expect(result.diagnostics.coefficients[1]).toBeCloseTo(150, 0);
    expect(result.diagnostics.coefficients[2]).toBeCloseTo(-90, 0);
    expect(rmsCentered(result.flux)).toBeLessThan(1.0);
  });

  test("supports ['MultiScale1', 'MultiScale2'] bands on TESS", () => {
    const count = 180;
    const time = Float64Array.from({ length: count }, (_, i) => 2100 + i * 0.02);
    const cadenceno = Int32Array.from({ length: count }, (_, i) => 1 + i);
    const b1v1 = Float64Array.from({ length: count }, (_, i) =>
      Math.sin((2 * Math.PI * i) / count),
    );
    const b2v1 = Float64Array.from({ length: count }, (_, i) =>
      Math.cos((6 * Math.PI * i) / count),
    );
    const b2v2 = Float64Array.from({ length: count }, (_, i) =>
      Math.sin((8 * Math.PI * i) / count),
    );

    const flux = Float64Array.from(
      { length: count },
      (_, i) => 12000 + 180 * b1v1[i] - 95 * b2v1[i] + 60 * b2v2[i],
    );

    const result = correctCbvLightCurve(
      {
        time,
        flux,
        fluxError: new Float64Array(count).fill(1),
        cadenceno,
        unit: "e- s-1",
        mission: "TESS",
        cbvs: [
          { cbvType: "MultiScale", band: 1, time, cadenceno, vectors: { 1: b1v1 } },
          { cbvType: "MultiScale", band: 2, time, cadenceno, vectors: { 1: b2v1, 2: b2v2 } },
        ],
      },
      {
        solver: "gaussian_prior",
        cbv_type: ["MultiScale1", "MultiScale2"],
        cbv_indices: ["ALL", [1, 2]],
        alpha: 1e-16,
      },
    );

    expect(result.diagnostics.cbvTypesUsed).toEqual(["MultiScale1", "MultiScale2"]);
    expect(result.diagnostics.vectorCount).toBe(3);
    expect(rmsCentered(result.flux)).toBeLessThan(1e-4);
  });

  test("supports ext_dm alone when cbv_type and cbv_indices are both null", () => {
    const count = 100;
    const time = Float64Array.from({ length: count }, (_, i) => i * 0.1);
    const reg = Float64Array.from({ length: count }, (_, i) => Math.sin(i * 0.1));
    const flux = Float64Array.from({ length: count }, (_, i) => 4000 + 75 * reg[i]);
    const extDm = Array.from({ length: count }, (_, i) => [reg[i]]);

    const result = correctCbvLightCurve(
      {
        time,
        flux,
        fluxError: new Float64Array(count).fill(1),
        unit: "e-/s",
        cbvs: [],
      },
      {
        solver: "gaussian_prior",
        cbv_type: null,
        cbv_indices: null,
        ext_dm: extDm,
        alpha: 1e-16,
      },
    );

    expect(result.diagnostics.cbvTypesUsed).toEqual([]);
    expect(result.diagnostics.vectorCount).toBe(1);
    expect(rmsCentered(result.flux)).toBeLessThan(1e-4);
  });
});

describe("Numerical helpers: Brent, Lomb-Scargle, overfit/underfit metrics, ElasticNet", () => {
  test("brentMinimizeBounded finds interior and boundary minima accurately", () => {
    const interior = brentMinimizeBounded((x) => (x - 3.7) ** 2 + 2, -5, 10, 100, 1e-7);
    expect(interior.x).toBeCloseTo(3.7, 6);
    expect(interior.fun).toBeCloseTo(2, 10);
    expect(interior.converged).toBe(true);

    const boundary = brentMinimizeBounded((x) => (x - 1) ** 2, 3, 4, 100, 1e-5);
    expect(boundary.x).toBeCloseTo(3, 4);
  });

  test("lombScarglePower detects injected sinusoid on both FFT and direct paths", () => {
    const n = 256;
    const time = Float64Array.from({ length: n }, (_, i) => 100 + i * 0.05);
    const targetFreq = 2.3; // cycles/day
    const flux = Float64Array.from(time, (t) => 1.5 * Math.sin(2 * Math.PI * targetFreq * t));
    const freqs = defaultLombScargleFrequencies(time, 5, 1);

    // Regular grid (n=256, nf>=64) uses Press & Rybicki FFT path
    const fftPower = lombScarglePower(time, flux, freqs, "amplitude");
    let peakIdx = 0;
    for (let i = 1; i < fftPower.length; i++) {
      if (fftPower[i] > fftPower[peakIdx]) peakIdx = i;
    }
    expect(freqs[peakIdx]).toBeCloseTo(targetFreq, 1);
    expect(fftPower[peakIdx]).toBeGreaterThan(1.3);

    // Irregular subset uses exact direct path and agrees closely at peak frequency
    const localFreqs = Float64Array.of(targetFreq - 0.5, targetFreq, targetFreq + 0.5);
    const directPower = lombScarglePower(time, flux, localFreqs, "amplitude");
    expect(directPower[1]).toBeCloseTo(1.5, 1);
    expect(directPower[1]).toBeGreaterThan(directPower[0] * 5);
  });

  test("overfitMetricLombScargle penalizes injected noise and scores identical curve as 1", () => {
    const n = 200;
    const time = Float64Array.from({ length: n }, (_, i) => i * 0.02);
    const base = Float64Array.from({ length: n }, () => 10000);
    const err = new Float64Array(n).fill(5);
    const extraNoise = makeGaussianNoise(n, 40, 9);
    const noisy = Float64Array.from(base, (v, i) => v + extraNoise[i]);

    const perfect = overfitMetricLombScargle(time, base, base, err, 5, createPrng(1));
    const overfit = overfitMetricLombScargle(time, base, noisy, err, 5, createPrng(1));
    expect(perfect).toBeCloseTo(1.0, 10);
    expect(overfit).toBeLessThan(0.3);
  });

  test("fitElasticNet recovers exact Ridge solution when l1_ratio = 0", () => {
    const n = 50;
    const x1 = Float64Array.from({ length: n }, (_, i) => (i - 25) / 10);
    const ones = new Float64Array(n).fill(1);
    const y = Float64Array.from({ length: n }, (_, i) => 5 + 3 * x1[i]);
    const w = fitElasticNet([x1, ones], y, 0, 0, 500, 1e-8);
    expect(w[0]).toBeCloseTo(3, 8);
    expect(w[1]).toBeCloseTo(5, 8);
  });
});

describe("Upstream CBVCorrector constraint validations", () => {
  test("rejects non-e-/s flux units and accepts compatible e-/s unit strings", () => {
    const { input } = makeSyntheticSystem(60);

    for (const badUnit of ["ppm", "mag", "erg/s/cm2", "counts", ""]) {
      expect(() =>
        correctCbvLightCurve({ ...input, unit: badUnit }, { solver: "gaussian_prior" }),
      ).toThrow("e-/s");
    }

    for (const goodUnit of ["e-/s", "electron/s", "electron / s", "electron / second", "e- s-1"]) {
      const res = correctCbvLightCurve(
        { ...input, unit: goodUnit },
        { solver: "gaussian_prior", cbv_indices: [[1, 2]] },
      );
      expect(res.flux).toHaveLength(60);
    }
  });

  test("rejects extrapolate_cbvs=true when interpolate_cbvs=false", () => {
    const { input } = makeSyntheticSystem(60);
    expect(() =>
      correctCbvLightCurve(input, {
        solver: "gaussian_prior",
        interpolate_cbvs: false,
        extrapolate_cbvs: true,
      }),
    ).toThrow("interpolate_cbvs");
  });

  test("rejects mismatched nullability of cbv_type and cbv_indices", () => {
    const { input } = makeSyntheticSystem(60);
    expect(() =>
      correctCbvLightCurve(input, {
        solver: "gaussian_prior",
        cbv_type: null,
        cbv_indices: [[1]],
      }),
    ).toThrow("Both cbv_type and cbv_indices");

    expect(() =>
      correctCbvLightCurve(input, {
        solver: "gaussian_prior",
        cbv_type: ["SingleScale"],
        cbv_indices: null,
      }),
    ).toThrow("Both cbv_type and cbv_indices");
  });

  test("enforces mission constraints for Kepler/K2 and multiple CBV types", () => {
    const { input } = makeSyntheticSystem(60);

    // Kepler rejects Spike and MultiScale
    expect(() =>
      correctCbvLightCurve(
        { ...input, mission: "Kepler" },
        { solver: "gaussian_prior", cbv_type: ["Spike"], cbv_indices: [[1]] },
      ),
    ).toThrow("SingleScale");

    // K2 rejects MultiScale1
    expect(() =>
      correctCbvLightCurve(
        { ...input, mission: "K2" },
        { solver: "gaussian_prior", cbv_type: ["MultiScale1"], cbv_indices: [[1]] },
      ),
    ).toThrow("SingleScale");

    // Multiple CBV types rejected for non-TESS missions
    expect(() =>
      correctCbvLightCurve(
        { ...input, mission: "Kepler" },
        {
          solver: "gaussian_prior",
          cbv_type: ["SingleScale", "Spike"],
          cbv_indices: [[1], [1]],
        },
      ),
    ).toThrow("SingleScale");

    expect(() =>
      correctCbvLightCurve(
        { ...input, mission: "Custom" },
        {
          solver: "gaussian_prior",
          cbv_type: ["SingleScale", "Spike"],
          cbv_indices: [[1], [1]],
        },
      ),
    ).toThrow("TESS");
  });

  test("rejects 0-based cbv_indices and length mismatch between cbv_type and cbv_indices", () => {
    const { input } = makeSyntheticSystem(60);

    expect(() =>
      correctCbvLightCurve(input, {
        solver: "gaussian_prior",
        cbv_type: ["SingleScale"],
        cbv_indices: [[0, 1, 2]],
      }),
    ).toThrow("1-based");

    expect(() =>
      correctCbvLightCurve(input, {
        solver: "gaussian_prior",
        cbv_type: ["SingleScale", "Spike"],
        cbv_indices: [[1, 2]],
      }),
    ).toThrow("same length");
  });
});
