import { keyword, readImageValue, readNumericColumn, readTable } from "./fits-file";
import type { FitsFile, FitsHdu, FitsHeader } from "./fits-file";

export interface FluxSeries {
  name: string;
  unit: string | null;
  flux: Float64Array;
}

export interface FitsObservation {
  target: string | null;
  time: Float64Array;
  timeLabel: string;
  series: FluxSeries[];
  quality: { name: string; flags: Float64Array } | null;
  aperture: { kind: "pipeline" | "full stamp"; pixelCount: number } | null;
}

function pipelinePixels(view: DataView, hdus: FitsHdu[], pixelCount: number) {
  const aperture = hdus.find(
    ({ kind, header }) => kind === "image" && header.get("EXTNAME")?.toUpperCase() === "APERTURE",
  );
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
    const isPixelFile =
      pixelFlux !== undefined && (pixelFlux.repeat > 1 || header.get("EXTNAME") === "TARGETTABLES");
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
    let series: FluxSeries[];
    if (isPixelFile) {
      const mask = pipelinePixels(view, hdus, pixelFlux.repeat);
      const pixels = mask.length ? mask : Array.from({ length: pixelFlux.repeat }, (_, i) => i);
      aperture = { kind: mask.length ? "pipeline" : "full stamp", pixelCount: pixels.length };
      const flux = Float64Array.from(rows, (row) => {
        let sum = 0;
        let finite = false;
        for (const pixel of pixels) {
          const value = pixelFlux.value(row.index, pixel);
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

    series = series.filter(({ flux }) => flux.some(Number.isFinite));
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
    };
  }
  return null;
}
