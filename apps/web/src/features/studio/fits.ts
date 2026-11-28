import { keyword, readImageValue, readNumericColumn, readTable } from "./fits-file";
import type { FitsFile, FitsHdu, FitsHeader } from "./fits-file";

export interface FluxSeries {
  name: string;
  unit: string | null;
  flux: Float64Array;
}

export interface FitsPixelFrames {
  width: number;
  height: number;
  unit: string | null;
  // FITS table row order, with the first spatial axis varying fastest.
  values: Float32Array | Float64Array;
  cadenceRows: Uint32Array;
  median: Float64Array;
  min: number;
  max: number;
}

export interface FitsObservation {
  target: string | null;
  time: Float64Array;
  timeLabel: string;
  series: FluxSeries[];
  quality: { name: string; flags: Float64Array } | null;
  aperture: { kind: "pipeline" | "full stamp"; pixelCount: number } | null;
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
    return [];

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
  header: FitsHeader,
  rowCount: number,
  cadenceRows: Uint32Array,
  { width, height }: { width: number; height: number },
): FitsPixelFrames {
  const pixelCount = width * height;
  const storage =
    column.type === "E" &&
    keyword(header, `TSCAL${column.index}`, 1) === 1 &&
    keyword(header, `TZERO${column.index}`, 0) === 0
      ? Float32Array
      : Float64Array;
  const values = new storage(rowCount * pixelCount);
  const median = new Float64Array(pixelCount);
  const samples = new Float64Array(rowCount);
  let min = Infinity;
  let max = -Infinity;
  for (let row = 0; row < rowCount; row++) {
    for (let pixel = 0; pixel < pixelCount; pixel++) {
      const value = column.value(row, pixel);
      values[row * pixelCount + pixel] = value;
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
    median[pixel] = count % 2 ? sorted[middle] : sorted[middle - 1] / 2 + sorted[middle] / 2;
  }
  return { width, height, unit: column.unit, values, cadenceRows, median, min, max };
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

    let aperture: FitsObservation["aperture"] = null;
    let pixelFrames: FitsPixelFrames | null = null;
    let series: FluxSeries[];
    if (isPixelFile) {
      const image = apertureImage(hdus);
      const shape = pixelShape(pixelFlux, image);
      if (shape) {
        const cadenceRows = Uint32Array.from(rows, ({ index }) => index);
        pixelFrames = readPixelFrames(pixelFlux, header, table.rowCount, cadenceRows, shape);
      }
      const values = pixelFrames?.values;
      const mask = pipelinePixels(view, image, pixelFlux.repeat);
      const pixels = mask.length ? mask : Array.from({ length: pixelFlux.repeat }, (_, i) => i);
      aperture = { kind: mask.length ? "pipeline" : "full stamp", pixelCount: pixels.length };
      const flux = Float64Array.from(rows, (row) => {
        let sum = 0;
        let finite = false;
        for (const pixel of pixels) {
          const value = values
            ? values[row.index * pixelFlux.repeat + pixel]
            : pixelFlux.value(row.index, pixel);
          if (!Number.isFinite(value)) continue;
          sum += value;
          finite = true;
        }
        return finite ? sum : NaN;
      });
      series = [{ name: "Summed FLUX", unit: pixelFlux.unit, flux }];
    } else {
      series = fluxColumns.map((column) => ({
        name: column.name,
        unit: column.unit,
        flux: Float64Array.from(rows, (row) => column.value(row.index)),
      }));
    }

    if (!pixelFrames) series = series.filter(({ flux }) => flux.some(Number.isFinite));
    if (!series.length) continue;
    return {
      target: primary.get("OBJECT") || header.get("OBJECT") || null,
      time: Float64Array.from(rows, (row) => row.time),
      timeLabel: timeAxisLabel(timeColumn.name, timeColumn.unit, header, primary),
      series,
      quality: qualityColumn
        ? {
            name: qualityColumn.name,
            flags: Float64Array.from(rows, (row) => qualityColumn.value(row.index)),
          }
        : null,
      aperture,
      pixelFrames,
    };
  }
  return null;
}
