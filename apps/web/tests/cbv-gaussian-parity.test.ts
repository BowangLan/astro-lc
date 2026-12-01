import { expect, test } from "bun:test";
import { correctCbvLightCurve } from "../src/lib/correctors/cbvcorrector/cbvcorrector";
import reference from "./fixtures/cbv-gaussian-reference.json";

// Independent synthetic inputs, reproduced by generate-cbv-gaussian-reference.py.
// Exact native expectations exercise division order, both GEMV layouts, GEMM,
// pivoted LU, noncontiguous fit masks, clipping, and the unregularized case.
for (const fixture of reference.cases) {
  test(`CBV Gaussian prior exactly matches native ${fixture.rows}×${fixture.vectors} synthetic fit`, () => {
    let state = fixture.seed >>> 0;
    const next = () => {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return state / 2 ** 32 - 0.5;
    };
    const columns = Array.from({ length: fixture.vectors }, (_, col) =>
      Float64Array.from({ length: fixture.rows }, () => next() + (col + 1) / 10),
    );
    const errors = Float64Array.from({ length: fixture.rows }, () => 1.3 + next());
    const flux = Float64Array.from({ length: fixture.rows }, (_, row) => {
      let value = 50000 + next();
      for (let col = 0; col < fixture.vectors; col++) value += columns[col][row] * (col + 1) * 3.7;
      if (fixture.clip && row === 23) value += 1000;
      return value;
    });
    const time = Float64Array.from({ length: fixture.rows }, (_, row) => row + 1);
    const cadenceno = Int32Array.from({ length: fixture.rows }, (_, row) => row);
    const cadenceMask = Array.from({ length: fixture.rows }, (_, row) => row % 11 !== 0);
    const vectors = Object.fromEntries(columns.map((column, col) => [col + 1, column]));
    const before = {
      columns: columns.map((column) => column.slice()),
      flux: flux.slice(),
      errors: errors.slice(),
    };
    const result = correctCbvLightCurve(
      {
        time,
        flux,
        fluxError: errors,
        cadenceno,
        unit: "e-/s",
        mission: "Kepler",
        cbvs: [{ cbvType: "SingleScale", time, cadenceno, vectors }],
      },
      {
        solver: "gaussian_prior",
        cbv_indices: [columns.map((_, col) => col + 1)],
        alpha: fixture.alpha,
        cadence_mask: cadenceMask,
        niters: 5,
      },
    );
    expect(Array.from(result.diagnostics.coefficients)).toEqual(fixture.expected.coefficients);
    expect(Array.from(result.diagnostics.model)).toEqual(fixture.expected.model);
    expect(Array.from(result.flux)).toEqual(fixture.expected.flux);
    expect(Array.from(result.fluxError)).toEqual(fixture.expected.fluxError);
    expect(result.diagnostics.fitMask).toEqual(fixture.expected.fitMask);
    if (fixture.clip) expect(result.diagnostics.fitMask[23]).toBe(false);
    expect(flux).toEqual(before.flux);
    expect(errors).toEqual(before.errors);
    expect(columns).toEqual(before.columns);
  });
}

test("CBV Gaussian prior rejects singular unregularized designs like native DGESV", () => {
  const time = Float64Array.of(1, 2, 3, 4);
  const cadenceno = Int32Array.of(1, 2, 3, 4);
  // An all-zero CBV has an exactly zero pivot when alpha = 0.
  expect(() =>
    correctCbvLightCurve(
      {
        time,
        cadenceno,
        flux: Float64Array.of(10, 11, 10, 9),
        fluxError: new Float64Array(4).fill(1),
        unit: "e-/s",
        mission: "Kepler",
        cbvs: [{ cbvType: "SingleScale", time, cadenceno, vectors: { 1: new Float64Array(4) } }],
      },
      { solver: "gaussian_prior", cbv_indices: [[1]], alpha: 0 },
    ),
  ).toThrow("Singular");
});
