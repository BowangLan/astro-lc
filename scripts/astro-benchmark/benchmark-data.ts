import type { CbvSet } from "../../apps/web/src/lib/correctors/cbvcorrector/cbv-types";
import type { LightCurveTimeMetadata } from "../../apps/web/src/lib/lightcurve/light-curve-data";
import type {
  PrfCalibrationData,
  PrfPixelFrames,
} from "../../apps/web/src/lib/photometry/prf/prf-types";

export interface BenchmarkArray {
  dtype: "float32" | "float64" | "int32" | "uint32";
  /** Optional NumPy/FITS storage metadata; JS values are decoded numerically on the host. */
  byteOrder?: "<" | ">" | "=" | "|";
  /** JSON null represents a missing floating-point value, never a numeric zero. */
  values: (number | null)[];
}

export interface BenchmarkDataset {
  schemaVersion: 1;
  id: string;
  kind: "pixels" | "lightcurve" | "prf" | "cbv";
  mission?: string;
  time: Float64Array;
  flux?: Float32Array | Float64Array;
  fluxError?: Float32Array | Float64Array;
  centroidCol?: Float64Array;
  centroidRow?: Float64Array;
  cadenceno?: Int32Array;
  sourceIndices: Uint32Array;
  pixelFrames?: PrfPixelFrames;
  calibration?: PrfCalibrationData;
  cbvs?: CbvSet[];
  channel?: number;
  targetId?: string | number | null;
  posCorr1?: Float64Array;
  posCorr2?: Float64Array;
  unit?: string | null;
  timeMetadata?: LightCurveTimeMetadata;
}

function record(value: unknown, field: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${field} must be an object.`);
  }
  return value as Record<string, unknown>;
}

/** One language-neutral dataset encoding shared with Python and future native executables. */
export function decodeBenchmarkArray(value: unknown, field: string) {
  const descriptor = record(value, field);
  if (
    descriptor.byteOrder !== undefined &&
    !["<", ">", "=", "|"].includes(String(descriptor.byteOrder))
  )
    throw new Error(`${field}.byteOrder is not supported.`);
  const values = descriptor.values;
  if (
    !Array.isArray(values) ||
    values.some((item) => item !== null && (typeof item !== "number" || !Number.isFinite(item)))
  ) {
    throw new Error(`${field}.values must be an array of finite numbers or null.`);
  }
  const scalar = (item: number | null) => (item === null ? NaN : item);
  switch (descriptor.dtype) {
    case "float32":
      return Float32Array.from(values, scalar);
    case "float64":
      return Float64Array.from(values, scalar);
    case "int32":
    case "uint32": {
      const minimum = descriptor.dtype === "int32" ? -(2 ** 31) : 0;
      const maximum = descriptor.dtype === "int32" ? 2 ** 31 - 1 : 2 ** 32 - 1;
      if (values.some((item) => !Number.isInteger(item) || item < minimum || item > maximum)) {
        throw new Error(`${field}.values must fit ${descriptor.dtype}; null is not an integer.`);
      }
      return descriptor.dtype === "int32" ? Int32Array.from(values) : Uint32Array.from(values);
    }
    default:
      throw new Error(`${field}.dtype is not a supported numerical dtype.`);
  }
}

function floats(value: unknown, field: string) {
  const array = decodeBenchmarkArray(value, field);
  if (!(array instanceof Float32Array) && !(array instanceof Float64Array)) {
    throw new Error(`${field} must use a floating-point dtype.`);
  }
  return array;
}

function float64(value: unknown, field: string) {
  const array = floats(value, field);
  return array instanceof Float64Array ? array : Float64Array.from(array);
}

function uint32(value: unknown, field: string) {
  const array = decodeBenchmarkArray(value, field);
  if (!(array instanceof Uint32Array)) throw new Error(`${field} must use uint32.`);
  return array;
}

function int32(value: unknown, field: string) {
  const array = decodeBenchmarkArray(value, field);
  if (!(array instanceof Int32Array)) throw new Error(`${field} must use int32.`);
  return array;
}

function dimension(value: unknown, field: string): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${field} must be a positive integer.`);
  }
  return value;
}

export function decodeBenchmarkDataset(value: unknown): BenchmarkDataset {
  const data = record(value, "dataset");
  if (data.schemaVersion !== 1 || typeof data.id !== "string" || !data.id) {
    throw new Error("Dataset must have schemaVersion 1 and a nonempty id.");
  }
  if (!["pixels", "lightcurve", "prf", "cbv"].includes(String(data.kind))) {
    throw new Error("Dataset kind is not supported.");
  }
  const time = float64(data.time, "time");
  const result: BenchmarkDataset = {
    schemaVersion: 1,
    id: data.id,
    kind: data.kind as BenchmarkDataset["kind"],
    mission: data.mission as string | undefined,
    time,
    sourceIndices: uint32(data.sourceIndices, "sourceIndices"),
    unit: data.unit as string | null | undefined,
    timeMetadata: data.timeMetadata as LightCurveTimeMetadata | undefined,
    channel: data.channel as number | undefined,
    targetId: data.targetId as string | number | null | undefined,
  };
  for (const field of ["flux", "fluxError"] as const) {
    if (data[field] != null) result[field] = floats(data[field], field);
  }
  for (const field of ["centroidCol", "centroidRow", "posCorr1", "posCorr2"] as const) {
    if (data[field] != null) result[field] = float64(data[field], field);
  }
  if (data.cadenceno != null) result.cadenceno = int32(data.cadenceno, "cadenceno");
  for (const field of [
    "sourceIndices",
    "flux",
    "fluxError",
    "centroidCol",
    "centroidRow",
    "posCorr1",
    "posCorr2",
    "cadenceno",
  ] as const) {
    if (result[field] && result[field].length !== time.length) {
      throw new Error(`Dataset ${field} length does not match time.length.`);
    }
  }
  if (data.pixelFrames != null) {
    const frames = record(data.pixelFrames, "pixelFrames");
    const width = dimension(frames.width, "pixelFrames.width");
    const height = dimension(frames.height, "pixelFrames.height");
    const values = floats(frames.values, "pixelFrames.values");
    const cadenceRows = uint32(frames.cadenceRows, "pixelFrames.cadenceRows");
    if (
      cadenceRows.length !== time.length ||
      values.length % (width * height) ||
      cadenceRows.some((row) => row >= values.length / (width * height))
    ) {
      throw new Error("Pixel cube dimensions or cadenceRows do not match the stored samples.");
    }
    const errors = frames.errors == null ? undefined : floats(frames.errors, "pixelFrames.errors");
    const background =
      frames.background == null ? undefined : floats(frames.background, "pixelFrames.background");
    if (
      (errors && errors.length !== values.length) ||
      (background && background.length !== values.length)
    ) {
      throw new Error("Pixel error/background columns do not match pixelFrames.values.");
    }
    const pipelineMask = frames.pipelineMask as boolean[] | undefined;
    if (
      pipelineMask &&
      (pipelineMask.length !== width * height ||
        pipelineMask.some((value) => typeof value !== "boolean"))
    ) {
      throw new Error("pixelFrames.pipelineMask must contain one boolean per pixel.");
    }
    result.pixelFrames = {
      width,
      height,
      values,
      cadenceRows,
      errors,
      background,
      pipelineMask,
      column: Number(frames.column ?? 0),
      row: Number(frames.row ?? 0),
    };
  }
  if (data.calibration != null) {
    const calibration = record(data.calibration, "calibration");
    if (!Array.isArray(calibration.hdus)) throw new Error("calibration.hdus must be an array.");
    result.calibration = {
      channel: Number(calibration.channel),
      module: Number(calibration.module),
      output: Number(calibration.output),
      hdus: calibration.hdus.map((value, index) => {
        const hdu = record(value, `calibration.hdus[${index}]`);
        const width = dimension(hdu.width, "calibration HDU width");
        const height = dimension(hdu.height, "calibration HDU height");
        const pixels = floats(hdu.data, "calibration HDU data");
        if (pixels.length !== width * height)
          throw new Error("Calibration HDU dimensions do not match its data.");
        return {
          width,
          height,
          data: pixels,
          crval1p: Number(hdu.crval1p),
          crval2p: Number(hdu.crval2p),
          cdelt1p: Number(hdu.cdelt1p),
          cdelt2p: Number(hdu.cdelt2p),
        };
      }),
    };
  }
  if (data.cbvs != null) {
    if (!Array.isArray(data.cbvs)) throw new Error("cbvs must be an array.");
    result.cbvs = data.cbvs.map((value, index) => {
      const cbv = record(value, `cbvs[${index}]`);
      const vectors = record(cbv.vectors, `cbvs[${index}].vectors`);
      const cbvTime = float64(cbv.time, "CBV time");
      const cadenceno = int32(cbv.cadenceno, "CBV cadenceno");
      const decoded = Object.fromEntries(
        Object.entries(vectors).map(([key, column]) => {
          const values = float64(column, `CBV vector ${key}`);
          if (!Number.isInteger(Number(key)) || Number(key) < 1 || values.length !== cbvTime.length)
            throw new Error("CBV vector indices or lengths are invalid.");
          return [key, values];
        }),
      );
      if (cadenceno.length !== cbvTime.length)
        throw new Error("CBV cadence and time columns must align.");
      return {
        cbvType: cbv.cbvType as CbvSet["cbvType"],
        band: cbv.band as number | undefined,
        time: cbvTime,
        cadenceno,
        vectors: decoded,
      };
    });
  }
  return result;
}
