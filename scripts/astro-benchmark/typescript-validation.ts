import type { BenchmarkValidationOutput, BenchmarkValidationValue } from "./benchmark-protocol";

export function encodeValidationValues(values: ArrayLike<number>): BenchmarkValidationValue[] {
  return Array.from(values, (value) => {
    if (Number.isNaN(value)) return "NaN";
    if (value === Infinity) return "+Infinity";
    if (value === -Infinity) return "-Infinity";
    if (Object.is(value, -0)) return "-0";
    return value;
  });
}

/** Compare scientific columns, excluding implementation-specific diagnostics and storage dtypes. */
export function canonicalTypeScriptOutput(
  operation: string,
  output: unknown,
): BenchmarkValidationOutput {
  const fields: BenchmarkValidationOutput["fields"] = {};
  function column(name: string, values: unknown) {
    if (values !== undefined && values !== null)
      fields[name] = encodeValidationValues(values as ArrayLike<number>);
  }
  if (operation === "lightcurve.outliers") {
    column("mask", output);
    return { schemaVersion: 1, fields };
  }
  const result = output as Record<string, unknown>;
  if (operation.startsWith("periodogram.")) {
    // Ascending period is the canonical order; fast native LS emits the reverse order.
    const periods = result.period as Float64Array;
    const order = Array.from(periods, (_, i) => i).sort((a, b) => periods[a] - periods[b]);
    const names =
      operation === "periodogram.bls"
        ? ["period", "power", "transitTime", "duration"]
        : ["period", "power"];
    for (const name of names) {
      const values = result[name] as Float64Array;
      column(
        name,
        Float64Array.from(order, (i) => values[i]),
      );
    }
  } else {
    const curve = (result.curve ?? result) as Record<string, unknown>;
    column("flux", curve.flux);
    column("fluxError", curve.fluxError);
    if (operation === "photometry.sap") {
      column("centroidCol", result.centroidCol);
      column("centroidRow", result.centroidRow);
    }
    if (operation === "lightcurve.flatten") column("trend", result.trend);
    if (operation === "lightcurve.fold") {
      for (const name of ["time", "originalTime", "sourceIndices"]) column(name, result[name]);
      column("period", [result.period]);
      column("epoch", [result.epoch]);
    }
  }
  return { schemaVersion: 1, fields };
}
