import { keyword, readImageValue, readNumericColumn, readTable } from "./fits-file";
import type { FitsFile, FitsHdu, FitsHeader } from "./fits-file";
import { extractPldFlux } from "../../../lib/correctors/pldcorrector/pldcorrector";

export interface FluxSeries {
  name: string;
  unit: string | null;
  flux: Float64Array;
  fluxError?: Float64Array;
  processing?: {
    method: "pld";
    status: "ready" | "unavailable";
    message?: string;
    weighting?: "weighted" | "unweighted";
  };
}

export interface FitsPixelFrames {
  width: number;
  height: number;
  unit: string | null;
  // FITS table row order, with the first spatial axis varying fastest.
  values: Float32Array | Float64Array;
  errors?: Float32Array | Float64Array | null;
  background?: Float32Array | Float64Array | null;
  posCorr1?: Float64Array | null;
  posCorr2?: Float64Array | null;
  column?: number;
  row?: number;
  // null means no valid APERTURE extension; an all-false mask is retained as such.
  pipelineMask?: readonly boolean[] | null;
  cadenceRows: Uint32Array;
  median: Float64Array;
  min: number;
  max: number;
}

export interface FitsObservationMetadata {
  targetId: string | number | null;
  telescope: string | null;
  obsMode: string | null;
  quarter: number | null;
  campaign: number | null;
  channel: number | null;
  module: number | null;
  output: number | null;
  sector: number | null;
  camera: number | null;
  ccd: number | null;
  ra: number | null;
  dec: number | null;
  bjdRef: number | null;
  hasRealCadenceNo: boolean;
  fastCadence: boolean;
}

export interface FitsObservation {
  target: string | null;
  mission?: string | null;
  filename?: string | null;
  time: Float64Array;
  timeLabel: string;
  /** Stored FITS time unit (TUNIT/TIMEUNIT), before any analysis conversion. */
  timeUnit?: string | null;
  series: FluxSeries[];
  quality: { name: string; flags: Float64Array } | null;
  cadenceno?: Int32Array | null;
  centroids?: { col: Float64Array; row: Float64Array; source: string } | null;
  metadata?: FitsObservationMetadata;
  aperture: {
    kind: "pipeline" | "full stamp" | "threshold";
    pixelCount: number;
    pixels?: readonly number[];
  } | null;
  pixelFrames: FitsPixelFrames | null;
}

function apertureImage(hdus: FitsHdu[]) {
  return hdus.find(
    ({ kind, header }) => kind === "image" && header.get("EXTNAME")?.toUpperCase() === "APERTURE",
  );
}

function pipelinePixels(view: DataView, aperture: FitsHdu | undefined, pixelCount: number) {
  if (
    !aperture ||
    aperture.axes.length !== 2 ||
    aperture.elements !== pixelCount ||
    ![8, 16, 32, 64].includes(aperture.bitpix)
  )
    return null;

  const pixels: number[] = [];
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    // Kepler and TESS set the bit with value 2 for the pipeline photometry aperture.
    if (Number(readImageValue(view, aperture, pixel).raw) & 2) pixels.push(pixel);
  }
  return pixels;
}

type PixelColumn = NonNullable<ReturnType<typeof readNumericColumn>>;

function pixelShape(column: PixelColumn, aperture: FitsHdu | undefined) {
  const match = /^\(\s*(\d+)\s*,\s*(\d+)\s*\)$/.exec(column.dimensions ?? "");
  const axes = match ? [Number(match[1]), Number(match[2])] : aperture?.axes;
  if (axes?.length === 2 && axes[0] > 0 && axes[1] > 0 && axes[0] * axes[1] === column.repeat) {
    return { width: axes[0], height: axes[1] };
  }
  if (column.repeat === 1) return { width: 1, height: 1 };
  return null;
}

function readPixelFrames(
  column: PixelColumn,
  errorColumn: PixelColumn | null,
  backgroundColumn: PixelColumn | null,
  header: FitsHeader,
  rowCount: number,
  cadenceRows: Uint32Array,
  { width, height }: { width: number; height: number },
): FitsPixelFrames {
  const pixelCount = width * height;
  const storageFor = (source: PixelColumn) =>
    source.type === "E" &&
    keyword(header, `TSCAL${source.index}`, 1) === 1 &&
    keyword(header, `TZERO${source.index}`, 0) === 0
      ? Float32Array
      : Float64Array;
  const values = new (storageFor(column))(rowCount * pixelCount);
  const roundFlux = values instanceof Float32Array ? Math.fround : (value: number) => value;
  // Preserve each source column's precision: widening FLUX_ERR changes the
  // source-dtype quadrature used by SAP and the uncertainties weighting PLD.
  // Scaled columns still need float64 to retain their decoded physical values.
  const errors = errorColumn ? new (storageFor(errorColumn))(rowCount * pixelCount) : null;
  const background = backgroundColumn
    ? new (storageFor(backgroundColumn))(rowCount * pixelCount)
    : null;
  const median = new Float64Array(pixelCount);
  const samples = new Float64Array(rowCount);
  let min = Infinity;
  let max = -Infinity;
  for (let row = 0; row < rowCount; row++) {
    for (let pixel = 0; pixel < pixelCount; pixel++) {
      const value = column.value(row, pixel);
      values[row * pixelCount + pixel] = value;
      if (errors && errorColumn) errors[row * pixelCount + pixel] = errorColumn.value(row, pixel);
      if (background && backgroundColumn) {
        background[row * pixelCount + pixel] = backgroundColumn.value(row, pixel);
      }
      if (!Number.isFinite(value)) continue;
      min = Math.min(min, value);
      max = Math.max(max, value);
    }
  }
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    let count = 0;
    for (let row = 0; row < rowCount; row++) {
      const value = values[row * pixelCount + pixel];
      if (Number.isFinite(value)) samples[count++] = value;
    }
    const sorted = samples.subarray(0, count).sort();
    const middle = Math.floor(count / 2);
    median[pixel] = roundFlux(
      count % 2 ? sorted[middle] : sorted[middle - 1] / 2 + sorted[middle] / 2,
    );
  }
  const colOrigin = optionalNumber(header, `1CRV${column.index}P`, header, "1CRV5P") ?? 0;
  const rowOrigin = optionalNumber(header, `2CRV${column.index}P`, header, "2CRV5P") ?? 0;
  return {
    width,
    height,
    unit: column.unit,
    values,
    errors,
    background,
    column: colOrigin,
    row: rowOrigin,
    cadenceRows,
    median,
    min,
    max,
  };
}

function optionalNumber(
  primary: FitsHeader,
  key: string,
  secondary?: FitsHeader,
  fallbackKey?: string,
): number | null {
  const candidates: [FitsHeader | undefined, string | undefined][] = [
    [primary, key],
    [secondary, key],
    [primary, fallbackKey],
    [secondary, fallbackKey],
  ];
  for (const [hdr, name] of candidates) {
    if (!hdr || !name || !hdr.has(name)) continue;
    const value = keyword(hdr, name, NaN);
    if (Number.isFinite(value)) return value;
  }
  return null;
}

function optionalInt(primary: FitsHeader, key: string, secondary?: FitsHeader): number | null {
  const value = optionalNumber(primary, key, secondary);
  return value !== null && Number.isInteger(value) ? value : null;
}

function detectMission(primary: FitsHeader, header: FitsHeader): string | null {
  const explicit = primary.get("MISSION") || header.get("MISSION");
  if (explicit) return explicit;
  const telescop = (primary.get("TELESCOP") || header.get("TELESCOP") || "").toUpperCase();
  if (telescop === "TESS") return "TESS";
  if (telescop === "K2") return "K2";
  if (telescop === "KEPLER") {
    return optionalInt(primary, "CAMPAIGN", header) !== null ? "K2" : "Kepler";
  }
  return null;
}

function detectFastCadence(time: Float64Array, filename?: string | null): boolean {
  if (filename && filename.toLowerCase().includes("fast")) return true;
  if (time.length < 3) return false;
  const diffs: number[] = [];
  for (let i = 1; i < Math.min(time.length, 200); i++) {
    const dt = time[i] - time[i - 1];
    if (Number.isFinite(dt) && dt > 0) diffs.push(dt);
  }
  if (!diffs.length) return false;
  diffs.sort((a, b) => a - b);
  const medianDtSeconds = diffs[Math.floor(diffs.length / 2)] * 86400;
  return medianDtSeconds > 0 && medianDtSeconds < 35;
}

const timeColumns = ["TIME", "TMID_BJD", "BJD", "BTJD", "BKJD", "MJD", "T"];
const preferredFlux = [
  "PDCSAP_FLUX",
  "KSPSAP_FLUX",
  "FLUX_CORR",
  "CORR_FLUX",
  "CAL_PSF_FLUX",
  "PSF_FLUX_COR",
  "FCOR",
  "IRM1",
  "SAP_FLUX",
  "FLUX",
];

function fluxRank(name: string) {
  const rank = preferredFlux.indexOf(name);
  return rank === -1 ? preferredFlux.length : rank;
}

function isFlux(name: string) {
  if (/ERR|UNCERT|BKG|BACKGROUND/.test(name)) return false;
  return /(?:^|_)FLUX(?:_|$)|^(?:FCOR|FRAW|FLUX|IRM\d+|TFA\d+|PCA\d+|IFL\d+)$/.test(name);
}

function timeAxisLabel(name: string, unit: string | null, header: FitsHeader, primary: FitsHeader) {
  const source = header.has("BJDREFI") || header.has("BJDREF") ? header : primary;
  const reference = keyword(
    source,
    "BJDREF",
    keyword(source, "BJDREFI", 0) + keyword(source, "BJDREFF", 0),
  );
  const units =
    unit ?? header.get("TIMEUNIT") ?? primary.get("TIMEUNIT") ?? (reference ? "d" : null);
  const displayUnit = units === "d" || units === "day" ? "days" : units;
  if (reference && (displayUnit === "days" || /^(?:BJD|JD)\s*-/i.test(units ?? ""))) {
    return `BJD − ${reference} (days)`;
  }
  return displayUnit ? `${name} (${displayUnit})` : name;
}

export function extractObservation({ view, hdus }: FitsFile): FitsObservation | null {
  const primary = hdus[0].header;
  for (const hdu of hdus) {
    if (
      (hdu.kind !== "binary-table" && hdu.kind !== "ascii-table") ||
      hdu.header.get("ZIMAGE") === "T" ||
      hdu.header.get("ZTABLE") === "T"
    )
      continue;

    const { header } = hdu;
    // A file can have tabular data unrelated to photometry. Leave those tables to the inspector.
    const names = [...header.entries()]
      .filter(([key]) => /^TTYPE\d+$/.test(key))
      .map(([, name]) => name.toUpperCase());
    if (!names.some((name) => timeColumns.includes(name)) || !names.some(isFlux)) continue;
    const table = readTable(hdu);
    if (!table.rowWidth || !table.rowCount) continue;
    const columns = new Map(
      table.columns.flatMap((column) => {
        const readable = readNumericColumn(view, table, column);
        const name = column.name.toUpperCase();
        return readable ? [[name, { ...readable, name }] as const] : [];
      }),
    );
    const timeColumn = timeColumns
      .map((name) => columns.get(name))
      .find((col) => col?.repeat === 1);
    const fluxColumns = [...columns.values()]
      .filter(({ name, repeat }) => repeat === 1 && isFlux(name))
      .sort((a, b) => fluxRank(a.name) - fluxRank(b.name));
    const pixelFlux = columns.get("FLUX");
    const pixelErrors = columns.get("FLUX_ERR");
    const pixelBackground = columns.get("FLUX_BKG");
    const posCorr1Column = columns.get("POS_CORR1");
    const posCorr2Column = columns.get("POS_CORR2");
    const cadenceNoColumn = columns.get("CADENCENO");
    if (!timeColumn || (!fluxColumns.length && !pixelFlux)) continue;
    const extension = header.get("EXTNAME")?.toUpperCase();
    const isPixelFile =
      pixelFlux !== undefined &&
      hdu.kind === "binary-table" &&
      (pixelFlux.repeat > 1 || extension === "TARGETTABLES" || extension === "PIXELS");
    const qualityColumn = ["QUALITY", "SAP_QUALITY", "DQUALITY", "TESS_FLAGS"]
      .map((name) => columns.get(name))
      .find((col) => col?.repeat === 1);

    const rows: { time: number; index: number }[] = [];
    for (let row = 0; row < table.rowCount; row++) {
      const time = timeColumn.value(row);
      if (Number.isFinite(time)) rows.push({ time, index: row });
    }
    rows.sort((a, b) => a.time - b.time);

    let pixelFrames: FitsPixelFrames | null = null;
    let series: FluxSeries[];
    if (isPixelFile) {
      const image = apertureImage(hdus);
      const shape = pixelShape(pixelFlux, image);
      if (shape) {
        const cadenceRows = Uint32Array.from(rows, ({ index }) => index);
        pixelFrames = readPixelFrames(
          pixelFlux,
          pixelErrors?.repeat === pixelFlux.repeat ? pixelErrors : null,
          pixelBackground?.repeat === pixelFlux.repeat ? pixelBackground : null,
          header,
          table.rowCount,
          cadenceRows,
          shape,
        );
        if (posCorr1Column?.repeat === 1) {
          pixelFrames.posCorr1 = Float64Array.from(rows, (row) => posCorr1Column.value(row.index));
        }
        if (posCorr2Column?.repeat === 1) {
          pixelFrames.posCorr2 = Float64Array.from(rows, (row) => posCorr2Column.value(row.index));
        }
      }
      const mask = pipelinePixels(view, image, pixelFlux.repeat);
      if (pixelFrames) {
        const indices = mask === null ? null : new Set(mask);
        pixelFrames.pipelineMask = indices
          ? Array.from({ length: pixelFlux.repeat }, (_, i) => indices.has(i))
          : null;
      }
      // Parsing never substitutes an uncorrected sum for the PLD layer.
      // applyDefaultPld runs after decoding, inside the FITS worker.
      series = [
        {
          name: "PLD Flux",
          unit: pixelFlux.unit,
          flux: new Float64Array(rows.length).fill(NaN),
          processing: {
            method: "pld",
            status: "unavailable",
            message: "PLD extraction has not run.",
          },
        },
      ];
    } else {
      series = fluxColumns.map((column) => {
        const errors = columns.get(`${column.name}_ERR`);
        return {
          name: column.name,
          unit: column.unit,
          flux: Float64Array.from(rows, (row) => column.value(row.index)),
          ...(errors?.repeat === 1
            ? { fluxError: Float64Array.from(rows, (row) => errors.value(row.index)) }
            : {}),
        };
      });
    }

    if (!isPixelFile) series = series.filter(({ flux }) => flux.some(Number.isFinite));
    if (!series.length) continue;

    const timeArray = Float64Array.from(rows, (row) => row.time);
    let cadenceno: Int32Array | null = null;
    let hasRealCadenceNo = false;
    if (cadenceNoColumn?.repeat === 1) {
      const rawCadences = Int32Array.from(rows, (row) =>
        Math.trunc(cadenceNoColumn.value(row.index)),
      );
      const allZero = rawCadences.length > 0 && rawCadences.every((v) => v === 0);
      hasRealCadenceNo = !allZero;
      cadenceno = allZero ? Int32Array.from({ length: rows.length }, (_, i) => i) : rawCadences;
    }

    let centroids: { col: Float64Array; row: Float64Array; source: string } | null = null;
    const centroidPairs: [string, string, string][] = [
      ["MOM_CENTR1", "MOM_CENTR2", "MOM_CENTR"],
      ["PSF_CENTR1", "PSF_CENTR2", "PSF_CENTR"],
      ["CENTROID_COL", "CENTROID_ROW", "CENTROID"],
    ];
    for (const [colName, rowName, source] of centroidPairs) {
      const c1 = columns.get(colName);
      const c2 = columns.get(rowName);
      if (c1?.repeat === 1 && c2?.repeat === 1) {
        const colVals = Float64Array.from(rows, (row) => c1.value(row.index));
        const rowVals = Float64Array.from(rows, (row) => c2.value(row.index));
        if (colVals.some(Number.isFinite) && rowVals.some(Number.isFinite)) {
          centroids = { col: colVals, row: rowVals, source };
          break;
        }
      }
    }

    const mission = detectMission(primary, header);
    const bjdSource = header.has("BJDREFI") || header.has("BJDREF") ? header : primary;
    const bjdRefVal = keyword(
      bjdSource,
      "BJDREF",
      keyword(bjdSource, "BJDREFI", 0) + keyword(bjdSource, "BJDREFF", 0),
    );
    const targetId =
      optionalInt(primary, "KEPLERID", header) ??
      optionalInt(primary, "TICID", header) ??
      optionalInt(primary, "EPICID", header) ??
      primary.get("OBJECT") ??
      header.get("OBJECT") ??
      null;

    return {
      target: primary.get("OBJECT") || header.get("OBJECT") || null,
      mission,
      time: timeArray,
      timeLabel: timeAxisLabel(timeColumn.name, timeColumn.unit, header, primary),
      timeUnit:
        timeColumn.unit ??
        header.get("TIMEUNIT") ??
        primary.get("TIMEUNIT") ??
        (/^(?:TMID_BJD|BJD|BTJD|BKJD|MJD|JD)$/.test(timeColumn.name) ||
        /KEPLER|TESS/i.test(primary.get("TELESCOP") ?? header.get("TELESCOP") ?? "") ||
        header.has("BJDREFI") ||
        primary.has("BJDREFI") ||
        header.has("BJDREF") ||
        primary.has("BJDREF")
          ? "d"
          : null),
      series,
      quality: qualityColumn
        ? {
            name: qualityColumn.name,
            flags: Float64Array.from(rows, (row) => qualityColumn.value(row.index)),
          }
        : null,
      cadenceno,
      centroids,
      metadata: {
        targetId,
        telescope: primary.get("TELESCOP") || header.get("TELESCOP") || null,
        obsMode: primary.get("OBSMODE") || header.get("OBSMODE") || null,
        quarter: optionalInt(primary, "QUARTER", header),
        campaign: optionalInt(primary, "CAMPAIGN", header),
        channel: optionalInt(primary, "CHANNEL", header),
        module: optionalInt(primary, "MODULE", header),
        output: optionalInt(primary, "OUTPUT", header),
        sector: optionalInt(primary, "SECTOR", header),
        camera: optionalInt(primary, "CAMERA", header),
        ccd: optionalInt(primary, "CCD", header),
        ra: optionalNumber(primary, "RA_OBJ", header),
        dec: optionalNumber(primary, "DEC_OBJ", header),
        bjdRef: Number.isFinite(bjdRefVal) && bjdRefVal !== 0 ? bjdRefVal : null,
        hasRealCadenceNo,
        fastCadence: detectFastCadence(timeArray),
      },
      aperture: null,
      pixelFrames,
    };
  }
  return null;
}

/** Replace the pixel-file source layer using the reference PLD defaults. */
export function applyDefaultPld(observation: FitsObservation): FitsObservation {
  if (!observation.series.some((series) => series.processing?.method === "pld")) return observation;
  const source = observation.series[0];
  try {
    const result = extractPldFlux(observation);
    return {
      ...observation,
      series: [
        {
          name: "PLD Flux",
          unit: source.unit,
          flux: result.flux,
          fluxError: result.fluxError,
          processing: {
            method: "pld",
            status: "ready",
            weighting: result.diagnostics.weighting,
            message: result.diagnostics.warnings.length
              ? result.diagnostics.warnings.join(" ")
              : undefined,
          },
        },
      ],
      aperture: {
        kind: "threshold",
        pixels: result.diagnostics.aperturePixels,
        pixelCount: result.diagnostics.aperturePixels.length,
      },
    };
  } catch (error) {
    return {
      ...observation,
      series: [
        {
          name: "PLD Flux",
          unit: source.unit,
          flux: new Float64Array(observation.time.length).fill(NaN),
          processing: {
            method: "pld",
            status: "unavailable",
            message: error instanceof Error ? error.message : "PLD extraction failed.",
          },
        },
      ],
    };
  }
}
