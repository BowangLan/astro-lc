import { formatFitsValue, readCell, readFitsBytes, readImageValue, readTable } from "./fits-file";
import type { FitsFile } from "./fits-file";

export const headerPageSize = 80;
export const rowPageSize = 24;
export const columnPageSize = 8;
export const vectorPageSize = 16;
export const bytePageSize = 384;

export interface HduSummary {
  index: number;
  name: string;
  format: string;
  axes: number[];
  bitpix: number;
  headerOffset: number;
  dataOffset: number;
  dataLength: number;
}

export interface FitsManifest {
  hdus: HduSummary[];
  gzip: boolean;
  byteLength: number;
}

export interface PreviewRequest {
  hdu: number;
  view: "header" | "data" | "bytes";
  page: number;
  columnPage: number;
  vectorPage: number;
}

export type FitsPreview =
  | { kind: "header"; total: number; cards: string[] }
  | { kind: "bytes"; total: number; offset: number; bytes: Uint8Array }
  | {
      kind: "table";
      total: number;
      columnCount: number;
      columns: {
        index: number;
        name: string;
        format: string;
        unit: string | null;
        dimensions: string | null;
      }[];
      rows: { text: string; length: number }[][];
      tileCompressed: boolean;
    }
  | {
      kind: "image";
      total: number;
      randomGroups: boolean;
      values: { location: string; raw: string; scaled: string }[];
    }
  | { kind: "empty"; total: 0; message: string };

export type InspectorRequest =
  | { type: "open"; file: File }
  | { type: "preview"; key: string; request: PreviewRequest };

export type InspectorResponse =
  | { type: "manifest"; manifest: FitsManifest }
  | { type: "open-error"; message: string }
  | { type: "preview"; key: string; request: PreviewRequest; preview: FitsPreview }
  | { type: "preview-error"; key: string; message: string };

export function describeFits(fits: FitsFile): FitsManifest {
  return {
    gzip: fits.gzip,
    byteLength: fits.view.byteLength,
    hdus: fits.hdus.map((hdu, index) => ({
      index,
      name: index === 0 ? "Primary" : hdu.header.get("EXTNAME") || `Extension ${index}`,
      format:
        hdu.kind === "random-groups"
          ? "Random groups"
          : hdu.header.get("ZIMAGE") === "T"
            ? "Tile-compressed image"
            : (hdu.header.get("XTENSION") ?? "Primary HDU"),
      axes: hdu.axes,
      bitpix: hdu.bitpix,
      headerOffset: hdu.headerOffset,
      dataOffset: hdu.dataOffset,
      dataLength: hdu.dataLength,
    })),
  };
}

export function previewFits({ view, hdus }: FitsFile, request: PreviewRequest): FitsPreview {
  const hdu = hdus[request.hdu];
  if (!hdu) throw new Error("FITS HDU is out of range.");
  if (request.view === "header") {
    const start = request.page * headerPageSize;
    return {
      kind: "header",
      total: hdu.cards.length,
      cards: hdu.cards.slice(start, start + headerPageSize),
    };
  }
  if (request.view === "bytes") {
    const total = hdu.endOffset - hdu.headerOffset;
    const start = Math.min(request.page * bytePageSize, total);
    const offset = hdu.headerOffset + start;
    return {
      kind: "bytes",
      total,
      offset,
      bytes: readFitsBytes(view, offset, Math.min(bytePageSize, total - start)),
    };
  }

  const start = request.page * rowPageSize;
  if (hdu.kind === "binary-table" || hdu.kind === "ascii-table") {
    const table = readTable(hdu);
    const firstColumn = request.columnPage * columnPageSize;
    const columns = table.columns.slice(firstColumn, firstColumn + columnPageSize);
    if (!table.rowCount || !table.columns.length) {
      return { kind: "empty", total: 0, message: "This table has no data cells." };
    }
    const rows = Array.from(
      { length: Math.max(0, Math.min(rowPageSize, table.rowCount - start)) },
      (_, row) =>
        columns.map((column) =>
          readCell(
            view,
            table,
            column,
            start + row,
            request.vectorPage * vectorPageSize,
            vectorPageSize,
          ),
        ),
    );
    return {
      kind: "table",
      total: table.rowCount,
      columnCount: table.columns.length,
      columns,
      rows,
      tileCompressed: hdu.header.get("ZIMAGE") === "T" || hdu.header.get("ZTABLE") === "T",
    };
  }
  if (hdu.kind === "unknown") {
    return { kind: "empty", total: 0, message: "Use Bytes to inspect the data in this extension." };
  }
  const randomGroups = hdu.kind === "random-groups";
  const groupWidth = hdu.elements + hdu.pcount;
  const total = randomGroups ? hdu.gcount * groupWidth : hdu.elements;
  if (!total) return { kind: "empty", total: 0, message: "This HDU has no data array." };
  const axes = randomGroups ? hdu.axes.slice(1) : hdu.axes;
  const values = Array.from(
    { length: Math.max(0, Math.min(rowPageSize, total - start)) },
    (_, item) => {
      const index = start + item;
      const { raw, scaled, parameter, groupOffset } = readImageValue(view, hdu, index);
      const name =
        parameter === null
          ? coordinates(axes, randomGroups ? groupOffset - hdu.pcount : index)
          : hdu.header.get(`PTYPE${parameter}`) || `Parameter ${parameter}`;
      return {
        location: randomGroups ? `Group ${Math.floor(index / groupWidth) + 1} · ${name}` : name,
        raw: formatFitsValue(raw),
        scaled: formatFitsValue(scaled),
      };
    },
  );
  return { kind: "image", total, randomGroups, values };
}

function coordinates(axes: number[], index: number) {
  return axes
    .map((size) => {
      const coordinate = (index % size) + 1;
      index = Math.floor(index / size);
      return coordinate;
    })
    .join(", ");
}
