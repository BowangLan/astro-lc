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

type Header = Map<string, string>;
type Hdu = { header: Header; offset: number };
type NumericReader = (view: DataView, offset: number) => number;

const cardSize = 80;
const blockSize = 2880;
const decoder = new TextDecoder("ascii");
const byteWidths = {
  A: 1,
  L: 1,
  B: 1,
  I: 2,
  J: 4,
  K: 8,
  E: 4,
  D: 8,
  C: 8,
  M: 16,
  P: 8,
  Q: 16,
};
const numericReaders: Record<string, NumericReader> = {
  B: (view, offset) => view.getUint8(offset),
  I: (view, offset) => view.getInt16(offset),
  J: (view, offset) => view.getInt32(offset),
  K: (view, offset) => Number(view.getBigInt64(offset)),
  E: (view, offset) => view.getFloat32(offset),
  D: (view, offset) => view.getFloat64(offset),
};

function padded(size: number) {
  return Math.ceil(size / blockSize) * blockSize;
}

function keyword(header: Header, key: string, fallback: number) {
  const value = header.get(key);
  return value === undefined ? fallback : Number(value.replace(/D/i, "E"));
}

function integerKeyword(header: Header, key: string, fallback = 0) {
  const value = keyword(header, key, fallback);
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`Invalid FITS header keyword ${key}.`);
  }
  return value;
}

function readHdus(view: DataView) {
  const hdus: Hdu[] = [];
  let offset = 0;
  while (offset < view.byteLength) {
    const header: Header = new Map();
    let foundEnd = false;
    for (let cursor = offset; cursor + cardSize <= view.byteLength; cursor += cardSize) {
      const card = decoder.decode(new Uint8Array(view.buffer, cursor, cardSize));
      const key = card.slice(0, 8).trim();
      if (key === "END") {
        offset = padded(cursor + cardSize);
        foundEnd = true;
        break;
      }
      if (card[8] === "=") {
        const field = card.slice(10).trimStart();
        const quoted = /^'((?:[^']|'')*)'/.exec(field);
        header.set(
          key,
          quoted ? quoted[1].replaceAll("''", "'").trim() : field.split("/")[0].trim(),
        );
      }
    }
    if (!foundEnd || offset > view.byteLength) throw new Error("The FITS header is incomplete.");
    const axes = integerKeyword(header, "NAXIS");
    if (axes > 999) throw new Error("The FITS header has too many axes.");
    let elements = axes === 0 ? 0 : 1;
    for (let axis = 1; axis <= axes; axis++) {
      elements *= integerKeyword(header, `NAXIS${axis}`);
    }
    const bytes = Math.abs(keyword(header, "BITPIX", 8)) / 8;
    const size =
      bytes * integerKeyword(header, "GCOUNT", 1) * (elements + integerKeyword(header, "PCOUNT"));
    if (!Number.isSafeInteger(size) || offset + size > view.byteLength) {
      throw new Error("The FITS data is incomplete.");
    }
    hdus.push({ header, offset });
    offset += padded(size);
  }
  return hdus;
}

function tableColumns(view: DataView, header: Header, rowWidth: number) {
  const columns = new Map<string, ReturnType<typeof numericColumn>>();
  let offset = 0;
  const count = integerKeyword(header, "TFIELDS");
  if (count > 999) throw new Error("The FITS table has too many columns.");
  for (let index = 1; index <= count; index++) {
    const name = header.get(`TTYPE${index}`)?.toUpperCase();
    const format = /^(\d*)([A-Z])/.exec(header.get(`TFORM${index}`) ?? "");
    if (!format) throw new Error(`Invalid FITS table format in TFORM${index}.`);
    const repeat = Number(format[1] || 1);
    const type = format[2];
    const width =
      type === "X" ? Math.ceil(repeat / 8) : repeat * byteWidths[type as keyof typeof byteWidths];
    if (!Number.isSafeInteger(width) || offset + width > rowWidth) {
      throw new Error(`Invalid FITS table format in TFORM${index}.`);
    }
    const read = numericReaders[type];
    if (name && read && repeat > 0) {
      columns.set(
        name,
        numericColumn(view, header, index, name, offset, repeat, width / repeat, read),
      );
    }
    offset += width;
  }
  return columns;
}

function numericColumn(
  view: DataView,
  header: Header,
  index: number,
  name: string,
  offset: number,
  repeat: number,
  elementWidth: number,
  read: NumericReader,
) {
  const scale = keyword(header, `TSCAL${index}`, 1);
  const zero = keyword(header, `TZERO${index}`, 0);
  const missing = keyword(header, `TNULL${index}`, NaN);
  return {
    name,
    repeat,
    unit: header.get(`TUNIT${index}`) || null,
    value(row: number, element = 0) {
      const raw = read(view, row + offset + element * elementWidth);
      return raw === missing ? NaN : raw * scale + zero;
    },
  };
}

function pipelinePixels(view: DataView, hdus: Hdu[], pixelCount: number) {
  const aperture = hdus.find(({ header }) => header.get("EXTNAME")?.toUpperCase() === "APERTURE");
  if (!aperture) return [];
  const { header, offset } = aperture;
  if (
    integerKeyword(header, "NAXIS") !== 2 ||
    integerKeyword(header, "NAXIS1") * integerKeyword(header, "NAXIS2") !== pixelCount
  )
    return [];

  const bits = keyword(header, "BITPIX", 0);
  const reader = numericReaders[{ 8: "B", 16: "I", 32: "J" }[bits] ?? ""];
  if (!reader) return [];
  const pixels: number[] = [];
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    // Kepler and TESS set the bit with value 2 for the pipeline photometry aperture.
    if (reader(view, offset + pixel * (bits / 8)) & 2) pixels.push(pixel);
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

function timeAxisLabel(name: string, unit: string | null, header: Header, primary: Header) {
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

export async function analyzeFits(file: Blob): Promise<FitsObservation> {
  const signature = new Uint8Array(await file.slice(0, 2).arrayBuffer());
  const compressed = signature[0] === 0x1f && signature[1] === 0x8b;
  const bytes = compressed
    ? await new Response(file.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
    : await file.arrayBuffer();
  if (bytes.byteLength === 0) throw new Error("The FITS file is empty.");
  if (
    decoder.decode(new Uint8Array(bytes, 0, Math.min(cardSize, bytes.byteLength))).slice(0, 9) !==
    "SIMPLE  ="
  ) {
    throw new Error("This file is not a FITS observation.");
  }

  const view = new DataView(bytes);
  const hdus = readHdus(view);
  const primary = hdus[0].header;
  if (primary.get("SIMPLE") !== "T")
    throw new Error("The file does not conform to the FITS standard.");
  for (const { header, offset } of hdus) {
    if (header.get("XTENSION") !== "BINTABLE") continue;

    const rowWidth = integerKeyword(header, "NAXIS1");
    const rowCount = integerKeyword(header, "NAXIS2");
    if (!rowWidth || !rowCount) continue;
    const columns = tableColumns(view, header, rowWidth);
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

    const rows: { time: number; offset: number }[] = [];
    for (let row = 0; row < rowCount; row++) {
      const rowOffset = offset + row * rowWidth;
      const time = timeColumn.value(rowOffset);
      if (Number.isFinite(time)) rows.push({ time, offset: rowOffset });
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
          const value = pixelFlux.value(row.offset, pixel);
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
        flux: Float64Array.from(rows, (row) => column.value(row.offset)),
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
            flags: Float64Array.from(rows, (row) => qualityColumn.value(row.offset)),
          }
        : null,
      aperture,
    };
  }
  throw new Error("No supported FITS table with finite time and flux measurements was found.");
}
