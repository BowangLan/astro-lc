/** FITS 4.0 framing and data access. All offsets address the decompressed file. */
const cardSize = 80;
const blockSize = 2880;
const decoder = new TextDecoder("ascii");

export type FitsHeader = ReadonlyMap<string, string>;
type HduKind = "primary" | "image" | "binary-table" | "ascii-table" | "random-groups" | "unknown";

export interface FitsHdu {
  header: FitsHeader;
  cards: string[];
  kind: HduKind;
  axes: number[];
  bitpix: number;
  pcount: number;
  gcount: number;
  elements: number;
  headerOffset: number;
  dataOffset: number;
  dataLength: number;
  endOffset: number;
}

export interface FitsFile {
  view: DataView;
  gzip: boolean;
  hdus: FitsHdu[];
}

const widths = { A: 1, L: 1, X: 0, B: 1, I: 2, J: 4, K: 8, E: 4, D: 8, C: 8, M: 16, P: 8, Q: 16 };
type ColumnType = keyof typeof widths;
type Scalar = string | number | bigint | boolean | null | { real: number; imaginary: number };

const imageTypes = { 8: "B", 16: "I", 32: "J", 64: "K", [-32]: "E", [-64]: "D" } as const;

function ascii(view: DataView, offset: number, length: number) {
  return decoder.decode(new Uint8Array(view.buffer, view.byteOffset + offset, length));
}

function padded(size: number) {
  return Math.ceil(size / blockSize) * blockSize;
}

function fitsNumber(value: string) {
  return value.trim() === "" ? NaN : Number(value.replace(/[dD]/, "E"));
}

export function keyword(header: FitsHeader, key: string, fallback: number) {
  const value = header.get(key);
  return value === undefined ? fallback : fitsNumber(value);
}

function sizeKeyword(header: FitsHeader, key: string, fallback?: number) {
  const value = keyword(header, key, fallback ?? NaN);
  if (!Number.isSafeInteger(value) || value < 0) throw new Error(`Invalid FITS keyword ${key}.`);
  return value;
}

function readHeader(view: DataView, start: number) {
  const cards: string[] = [];
  const header = new Map<string, string>();
  let continuedKey: string | undefined;
  for (let cursor = start; cursor + cardSize <= view.byteLength; cursor += cardSize) {
    const card = ascii(view, cursor, cardSize);
    cards.push(card);
    const key = card.slice(0, 8).trim();
    if (key === "END" && card.slice(8).trim() === "") {
      return { header, cards, end: padded(cursor + cardSize) };
    }

    const equals = key === "HIERARCH" ? card.indexOf("=", 8) : card[8] === "=" ? 8 : -1;
    const continuation = key === "CONTINUE" && continuedKey !== undefined;
    if (equals === -1 && !continuation) {
      continuedKey = undefined;
      continue;
    }
    const field = card.slice(continuation ? 8 : equals + 1).trimStart();
    const quoted = /^'((?:[^']|'')*)'/.exec(field);
    const name = continuation ? continuedKey! : card.slice(0, equals).trim();
    const value = quoted ? quoted[1].replaceAll("''", "'").trimEnd() : field.split("/")[0].trim();
    const previous = continuation ? (header.get(name) ?? "").slice(0, -1) : "";
    header.set(name, previous + value);
    continuedKey = quoted && value.endsWith("&") ? name : undefined;
  }
  throw new Error("The FITS header is missing its END card.");
}

export async function openFits(file: Blob): Promise<FitsFile> {
  const signature = new Uint8Array(await file.slice(0, 2).arrayBuffer());
  const gzip = signature[0] === 0x1f && signature[1] === 0x8b;
  const bytes = gzip
    ? await new Response(file.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()
    : await file.arrayBuffer();
  if (bytes.byteLength === 0) throw new Error("The FITS file is empty.");
  const view = new DataView(bytes);
  if (view.byteLength < cardSize || ascii(view, 0, 9) !== "SIMPLE  =") {
    throw new Error("This file is not a FITS file.");
  }

  const hdus: FitsHdu[] = [];
  let headerOffset = 0;
  while (headerOffset < view.byteLength) {
    const { header, cards, end: dataOffset } = readHeader(view, headerOffset);
    if (dataOffset > view.byteLength) throw new Error("The FITS header is incomplete.");
    if (hdus.length === 0 && header.get("SIMPLE") !== "T") {
      throw new Error("The file does not conform to the FITS standard.");
    }
    const axisCount = sizeKeyword(header, "NAXIS");
    if (axisCount > 999) throw new Error("The FITS header has too many axes.");
    const axes = Array.from({ length: axisCount }, (_, axis) =>
      sizeKeyword(header, `NAXIS${axis + 1}`),
    );
    const bitpix = keyword(header, "BITPIX", NaN);
    if (!(bitpix in imageTypes)) throw new Error("Invalid FITS keyword BITPIX.");
    const pcount = sizeKeyword(header, "PCOUNT", 0);
    const gcount = sizeKeyword(header, "GCOUNT", 1);
    const extension = header.get("XTENSION");
    const randomGroups = hdus.length === 0 && header.get("GROUPS") === "T";
    if (randomGroups && (axisCount < 2 || axes[0] !== 0)) {
      throw new Error("A FITS random-groups primary HDU must have NAXIS1 = 0.");
    }
    const kind: HduKind = randomGroups
      ? "random-groups"
      : hdus.length === 0
        ? "primary"
        : extension === "IMAGE"
          ? "image"
          : extension === "BINTABLE"
            ? "binary-table"
            : extension === "TABLE"
              ? "ascii-table"
              : "unknown";
    const dimensions = randomGroups ? axes.slice(1) : axes;
    const elements =
      dimensions.length && !dimensions.includes(0)
        ? dimensions.reduce((product, axis) => product * axis, 1)
        : 0;
    const dataLength = (Math.abs(bitpix) / 8) * gcount * (elements + pcount);
    if (
      !Number.isSafeInteger(elements) ||
      !Number.isSafeInteger(dataLength) ||
      dataLength > view.byteLength - dataOffset
    ) {
      throw new Error(`FITS HDU ${hdus.length} has incomplete or invalid data.`);
    }
    const endOffset = Math.min(dataOffset + padded(dataLength), view.byteLength);
    hdus.push({
      header,
      cards,
      kind,
      axes,
      bitpix,
      pcount,
      gcount,
      elements,
      headerOffset,
      dataOffset,
      dataLength,
      endOffset,
    });
    headerOffset = endOffset;
  }
  return { view, gzip, hdus };
}

export interface FitsColumn {
  index: number;
  name: string;
  format: string;
  unit: string | null;
  dimensions: string | null;
  type: ColumnType;
  repeat: number;
  offset: number;
  width: number;
  variableType?: ColumnType;
}

export interface FitsTable {
  hdu: FitsHdu;
  columns: FitsColumn[];
  rowCount: number;
  rowWidth: number;
  heapStart: number;
}

function fieldWidth(type: ColumnType, repeat: number) {
  return type === "X" ? Math.ceil(repeat / 8) : repeat * widths[type];
}

export function readTable(hdu: FitsHdu): FitsTable {
  const { header } = hdu;
  const binary = hdu.kind === "binary-table";
  if (!binary && hdu.kind !== "ascii-table") throw new Error("This HDU is not a FITS table.");
  const rowWidth = sizeKeyword(header, "NAXIS1");
  const rowCount = sizeKeyword(header, "NAXIS2");
  const count = sizeKeyword(header, "TFIELDS");
  if (hdu.axes.length !== 2 || hdu.bitpix !== 8 || hdu.gcount !== 1 || count > 999) {
    throw new Error("Invalid FITS table dimensions.");
  }
  const rowBytes = rowWidth * rowCount;
  const heap = binary ? sizeKeyword(header, "THEAP", rowBytes) : rowBytes;
  if (heap < rowBytes || heap > hdu.dataLength) throw new Error("Invalid FITS table heap offset.");

  const columns: FitsColumn[] = [];
  let nextOffset = 0;
  for (let index = 1; index <= count; index++) {
    const format = header.get(`TFORM${index}`) ?? "";
    const name = header.get(`TTYPE${index}`) || `Column ${index}`;
    const unit = header.get(`TUNIT${index}`) || null;
    const dimensions = header.get(`TDIM${index}`) || null;
    const match = binary
      ? /^(\d*)([ALXBIJKEDCMPQ])(.*)$/i.exec(format)
      : /^()([AIFED])(\d+)(?:\.\d+)?$/i.exec(format);
    if (!match) throw new Error(`Invalid FITS column format TFORM${index}.`);
    const type = match[2].toUpperCase() as ColumnType;
    const repeat = binary ? Number(match[1] || 1) : 1;
    const width = binary ? fieldWidth(type, repeat) : Number(match[3]);
    const offset = binary ? nextOffset : sizeKeyword(header, `TBCOL${index}`) - 1;
    const variableType =
      binary && (type === "P" || type === "Q")
        ? (/^([ALXBIJKEDCM])(?:\(\d*\))?$/i.exec(match[3]?.trim() ?? "")?.[1].toUpperCase() as
            | ColumnType
            | undefined)
        : undefined;
    if (
      !Number.isSafeInteger(width) ||
      !Number.isSafeInteger(repeat) ||
      offset < 0 ||
      offset + width > rowWidth ||
      ((type === "P" || type === "Q") && (repeat > 1 || (match[3]?.trim() && !variableType)))
    ) {
      throw new Error(`Invalid FITS column width or descriptor in TFORM${index}.`);
    }
    columns.push({
      index,
      name,
      format,
      unit,
      dimensions,
      type,
      repeat,
      offset,
      width,
      variableType,
    });
    nextOffset = offset + width;
  }
  if (binary && nextOffset !== rowWidth) throw new Error("FITS columns do not match NAXIS1.");
  return { hdu, columns, rowCount, rowWidth, heapStart: hdu.dataOffset + heap };
}

function scalar(view: DataView, type: ColumnType, offset: number): Scalar {
  switch (type) {
    case "L": {
      const value = view.getUint8(offset);
      return value === 84 ? true : value === 70 ? false : null;
    }
    case "B":
      return view.getUint8(offset);
    case "I":
      return view.getInt16(offset);
    case "J":
      return view.getInt32(offset);
    case "K":
      return view.getBigInt64(offset);
    case "E":
      return view.getFloat32(offset);
    case "D":
      return view.getFloat64(offset);
    case "C":
      return { real: view.getFloat32(offset), imaginary: view.getFloat32(offset + 4) };
    case "M":
      return { real: view.getFloat64(offset), imaginary: view.getFloat64(offset + 8) };
    default:
      return null;
  }
}

function integerMatches(raw: Scalar, value: string | undefined) {
  if (value === undefined) return false;
  return typeof raw === "bigint" && /^[+-]?\d+$/.test(value)
    ? raw === BigInt(value)
    : raw === fitsNumber(value);
}

export function readNumericColumn(view: DataView, table: FitsTable, column: FitsColumn) {
  const binary = table.hdu.kind === "binary-table";
  if (column.repeat === 0 || !(binary ? /^[BIJKED]$/ : /^[IFED]$/).test(column.type)) return;
  const { header } = table.hdu;
  const scale = keyword(header, `TSCAL${column.index}`, 1);
  const zero = keyword(header, `TZERO${column.index}`, 0);
  const missing = header.get(`TNULL${column.index}`);
  return {
    ...column,
    value(row: number, element = 0) {
      const start = table.hdu.dataOffset + row * table.rowWidth + column.offset;
      if (!binary) {
        const text = ascii(view, start, column.width).trim();
        return text === missing?.trim() ? NaN : asciiNumber(text) * scale + zero;
      }
      const offset = start + element * widths[column.type];
      const raw = scalar(view, column.type, offset);
      return integerMatches(raw, missing) ? NaN : Number(raw) * scale + zero;
    },
  };
}

function asciiNumber(value: string) {
  // FORTRAN also allows a signed exponent without an E or D marker.
  return fitsNumber(value.replace(/^([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)$/, "$1E$2"));
}

export function formatFitsValue(value: Scalar): string {
  if (value === null) return "—";
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "object") return `(${value.real}, ${value.imaginary})`;
  if (Object.is(value, -0)) return "-0";
  return String(value);
}

export function readCell(
  view: DataView,
  table: FitsTable,
  column: FitsColumn,
  row: number,
  start = 0,
  limit = 16,
): { text: string; length: number } {
  if (!Number.isInteger(row) || row < 0 || row >= table.rowCount)
    throw new Error("FITS row is out of range.");
  let offset = table.hdu.dataOffset + row * table.rowWidth + column.offset;
  if (table.hdu.kind === "ascii-table") {
    if (column.type === "A") {
      const first = Math.min(start, column.width);
      return {
        text: formatFitsValue(ascii(view, offset + first, Math.min(limit, column.width - first))),
        length: column.width,
      };
    }
    return { text: formatFitsValue(ascii(view, offset, column.width)), length: 1 };
  }

  let length = column.repeat;
  let type = column.type;
  if ((type === "P" || type === "Q") && length) {
    const wide = type === "Q";
    const count = wide ? view.getBigInt64(offset) : view.getInt32(offset);
    const relativeOffset = wide ? view.getBigInt64(offset + 8) : view.getInt32(offset + 4);
    if (!column.variableType)
      return { text: `Count ${count}, heap byte ${relativeOffset}`, length: 1 };
    length = Number(count);
    const displacement = Number(relativeOffset);
    type = column.variableType;
    offset = table.heapStart + displacement;
    if (
      !Number.isSafeInteger(length) ||
      length < 0 ||
      (length > 0 &&
        (!Number.isSafeInteger(displacement) ||
          displacement < 0 ||
          offset + fieldWidth(type, length) > table.hdu.dataOffset + table.hdu.dataLength))
    ) {
      throw new Error(`Invalid heap descriptor in ${column.name}, row ${row + 1}.`);
    }
  }
  if (!length) return { text: "[]", length };
  const vector = length > 1 || column.variableType !== undefined;
  const first = vector ? Math.min(start, length) : 0;
  const count = vector ? Math.min(limit, length - first) : 1;
  if (type === "A") return { text: formatFitsValue(ascii(view, offset + first, count)), length };
  const values = Array.from({ length: count }, (_, index) => {
    const element = first + index;
    const value =
      type === "X"
        ? (view.getUint8(offset + Math.floor(element / 8)) >> (7 - (element % 8))) & 1
        : scalar(view, type, offset + element * widths[type]);
    return formatFitsValue(value);
  });
  return { text: vector ? `[${values.join(", ")}]` : values[0], length };
}

export function readImageValue(view: DataView, hdu: FitsHdu, index: number) {
  const type = imageTypes[hdu.bitpix as keyof typeof imageTypes];
  const count =
    hdu.kind === "random-groups" ? hdu.gcount * (hdu.elements + hdu.pcount) : hdu.elements;
  if (!Number.isInteger(index) || index < 0 || index >= count)
    throw new Error("FITS pixel is out of range.");
  const raw = scalar(view, type, hdu.dataOffset + index * widths[type]) as number | bigint;
  const groupOffset = hdu.kind === "random-groups" ? index % (hdu.elements + hdu.pcount) : index;
  const parameter =
    hdu.kind === "random-groups" && groupOffset < hdu.pcount ? groupOffset + 1 : null;
  const scaleKey = parameter === null ? "BSCALE" : `PSCAL${parameter}`;
  const zeroKey = parameter === null ? "BZERO" : `PZERO${parameter}`;
  const scale = keyword(hdu.header, scaleKey, 1);
  const zero = keyword(hdu.header, zeroKey, 0);
  const exactScale = hdu.header.get(scaleKey) ?? "1";
  const exactZero = hdu.header.get(zeroKey) ?? "0";
  const isInteger = /^[+-]?\d+$/;
  let scaled: number | bigint | null;
  if (parameter === null && hdu.bitpix > 0 && integerMatches(raw, hdu.header.get("BLANK")))
    scaled = null;
  else if (typeof raw === "bigint" && isInteger.test(exactScale) && isInteger.test(exactZero)) {
    scaled = raw * BigInt(exactScale) + BigInt(exactZero);
  } else scaled = Number(raw) * scale + zero;
  return { raw, scaled, parameter, groupOffset };
}

export function readFitsBytes(view: DataView, start: number, length: number) {
  return new Uint8Array(view.buffer, view.byteOffset + start, length).slice();
}
