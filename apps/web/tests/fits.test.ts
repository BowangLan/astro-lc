import { expect, test } from "bun:test";
import {
  openFits,
  readCell,
  readImageValue,
  readNumericColumn,
  readTable,
} from "../src/features/studio/model/fits-file";
import { describeFits, previewFits } from "../src/features/studio/model/fits-inspection";
import { extractObservation } from "../src/features/studio/model/fits";
import { applyDefaultPld } from "../src/features/studio/computation/default-light-curve";
import { createStudioAstroEngine } from "../src/features/studio/workers/studio-astro-engine";
import { extractSapLightCurve } from "../src/lib/photometry/sap/sap-photometry";

const encoder = new TextEncoder();
const blockSize = 2880;
const emptyPrimary = ["SIMPLE  = T", "BITPIX  = 8", "NAXIS   = 0"];
const tablePrefix = ["XTENSION= 'BINTABLE'", "BITPIX  = 8", "NAXIS   = 2", "GCOUNT  = 1"];

function hdu(cards: string[], data = new ArrayBuffer(0), padding = 0) {
  const header = [...cards, "END"].map((card) => card.padEnd(80)).join("");
  const headerBytes = encoder.encode(
    header.padEnd(Math.ceil(header.length / blockSize) * blockSize),
  );
  const body = new Uint8Array(Math.ceil(data.byteLength / blockSize) * blockSize);
  body.fill(padding);
  body.set(new Uint8Array(data));
  return new Blob([headerBytes, body]);
}

test("preserves multi-block headers, handles gzip, and reads exact scaled 64-bit cube values", async () => {
  const image = new ArrayBuffer(16);
  const pixels = new DataView(image);
  pixels.setBigInt64(0, 9007199254740993n);
  pixels.setBigInt64(8, -4n);
  const source = hdu(
    [
      "SIMPLE  = T",
      "BITPIX  = 64",
      "NAXIS   = 3",
      "NAXIS1  = 1",
      "NAXIS2  = 1",
      "NAXIS3  = 2",
      "BZERO   = 9223372036854775808",
      "BLANK   = -4",
      "HIERARCH detector.mode = 'science / slow'",
      "OBJECT  = 'Target&'",
      "CONTINUE  ' name'",
      ...Array.from({ length: 40 }, () => "COMMENT repeated"),
    ],
    image,
  );
  const compressed = await new Response(
    source.stream().pipeThrough(new CompressionStream("gzip")),
  ).blob();
  const file = await openFits(compressed);
  const [primary] = file.hdus;
  expect(file.gzip).toBe(true);
  expect(primary.dataOffset).toBe(5760);
  expect(primary.header.get("HIERARCH detector.mode")).toBe("science / slow");
  expect(primary.header.get("OBJECT")).toBe("Target name");
  expect(primary.cards.filter((card) => card.startsWith("COMMENT"))).toHaveLength(40);
  expect(primary.cards.every((card) => card.length === 80)).toBe(true);
  expect(readImageValue(file.view, primary, 0).scaled).toBe(9232379236109516801n);
  expect(readImageValue(file.view, primary, 1).scaled).toBeNull();
  expect(extractObservation(file)).toBeNull();
  expect(
    previewFits(file, { hdu: 0, view: "data", page: 0, columnPage: 0, vectorPage: 0 }),
  ).toMatchObject({
    kind: "image",
    total: 2,
    values: [
      { location: "1, 1, 1", raw: "9007199254740993", scaled: "9232379236109516801" },
      { location: "1, 1, 2", raw: "-4", scaled: "—" },
    ],
  });
});

test("parses random groups and finds the next HDU after group parameters and pixels", async () => {
  const group = new ArrayBuffer(12);
  const view = new DataView(group);
  [2, 3, 4, 5, 6, 7].forEach((value, index) => view.setInt16(index * 2, value));
  const file = await openFits(
    new Blob([
      hdu(
        [
          "SIMPLE  = T",
          "BITPIX  = 16",
          "NAXIS   = 2",
          "NAXIS1  = 0",
          "NAXIS2  = 2",
          "GROUPS  = T",
          "GCOUNT  = 2",
          "PCOUNT  = 1",
          "PSCAL1  = 10",
        ],
        group,
      ),
      hdu(["XTENSION= 'IMAGE'", "BITPIX  = 8", "NAXIS   = 0", "GCOUNT  = 1", "PCOUNT  = 0"]),
    ]),
  );
  expect(file.hdus.map(({ kind, headerOffset }) => [kind, headerOffset])).toEqual([
    ["random-groups", 0],
    ["image", 5760],
  ]);
  expect(readImageValue(file.view, file.hdus[0], 3)).toMatchObject({
    raw: 5,
    scaled: 50,
    parameter: 1,
  });
  expect(readImageValue(file.view, file.hdus[0], 4)).toMatchObject({
    raw: 6,
    scaled: 6,
    parameter: null,
  });
});

test("reads binary table bit fields, complex and logical cells, plus both descriptor widths", async () => {
  const data = new ArrayBuffer(60);
  const bytes = new DataView(data);
  bytes.setUint8(0, 0b1010_0000);
  bytes.setUint8(1, 84);
  bytes.setFloat32(2, 1.5);
  bytes.setFloat32(6, -3);
  bytes.setInt32(10, 2);
  bytes.setInt32(14, 0);
  bytes.setBigInt64(18, 1n);
  bytes.setBigInt64(26, 4n);
  bytes.setInt16(48, 33);
  bytes.setInt16(50, -17);
  bytes.setBigInt64(52, 9007199254740993n);
  const file = await openFits(
    new Blob([
      hdu(emptyPrimary),
      hdu(
        [
          ...tablePrefix,
          "NAXIS1  = 34",
          "NAXIS2  = 1",
          "PCOUNT  = 26",
          "THEAP   = 48",
          "TFIELDS = 5",
          "TFORM1  = '4X'",
          "TFORM2  = 'L'",
          "TFORM3  = 'C'",
          "TFORM4  = 'PI(2)'",
          "TFORM5  = 'QK(1)'",
        ],
        data,
      ),
    ]),
  );
  const table = readTable(file.hdus[1]);
  expect(table.columns.map((column) => readCell(file.view, table, column, 0).text)).toEqual([
    "[1, 0, 1, 0]",
    "true",
    "(1.5, -3)",
    "[33, -17]",
    "[9007199254740993]",
  ]);
  expect(readCell(file.view, table, table.columns[3], 0, 1, 1).text).toBe("[-17]");
  bytes.setBigInt64(26, 30n);
  const invalid = await openFits(
    new Blob([
      hdu(emptyPrimary),
      hdu(
        [
          ...tablePrefix,
          "NAXIS1  = 34",
          "NAXIS2  = 1",
          "PCOUNT  = 26",
          "THEAP   = 48",
          "TFIELDS = 5",
          "TFORM1  = '4X'",
          "TFORM2  = 'L'",
          "TFORM3  = 'C'",
          "TFORM4  = 'PI(2)'",
          "TFORM5  = 'QK(1)'",
        ],
        data,
      ),
    ]),
  );
  const invalidTable = readTable(invalid.hdus[1]);
  expect(() => readCell(invalid.view, invalidTable, invalidTable.columns[4], 0)).toThrow(
    "heap descriptor",
  );
});

test("reads ASCII columns at TBCOL positions and extracts scaled photometry", async () => {
  const file = await openFits(
    new Blob([
      hdu(emptyPrimary),
      hdu(
        [
          "XTENSION= 'TABLE'",
          "BITPIX  = 8",
          "NAXIS   = 2",
          "NAXIS1  = 12",
          "NAXIS2  = 2",
          "PCOUNT  = 0",
          "GCOUNT  = 1",
          "TFIELDS = 2",
          "TTYPE1  = 'time'",
          "TFORM1  = 'I3'",
          "TBCOL1  = 1",
          "TTYPE2  = 'sap_flux'",
          "TFORM2  = 'D8.2'",
          "TBCOL2  = 5",
          "TSCAL2  = 2",
          "TZERO2  = 1",
        ],
        encoder.encode("  2  3.50D+0  1  2.50D+0").buffer,
        32,
      ),
    ]),
  );
  const table = readTable(file.hdus[1]);
  expect(readCell(file.view, table, table.columns[1], 0).text).toBe('" 3.50D+0"');
  expect(readNumericColumn(file.view, table, table.columns[1])?.value(0)).toBe(8);
  const observation = extractObservation(file);
  expect(Array.from(observation?.time ?? [])).toEqual([1, 2]);
  expect(observation?.series[0].name).toBe("SAP_FLUX");
  expect(Array.from(observation?.series[0].flux ?? [])).toEqual([6, 8]);
  expect(observation?.pixelFrames).toBeNull();
});

test("keeps full rectangular pixel frames aligned to sorted times and computes a per-pixel median", async () => {
  const rows = [
    [30, 3, 16, NaN, 8, 4, NaN],
    [10, 1, 4, 20, NaN, 12, NaN],
    [NaN, 100, 24, 10, 4, 12, NaN],
    [20, 2, 8, 30, 16, 8, NaN],
  ];
  const data = new ArrayBuffer(rows.length * 32);
  const bytes = new DataView(data);
  rows.forEach(([time, ...pixels], row) => {
    bytes.setFloat64(row * 32, time);
    pixels.forEach((flux, pixel) => bytes.setFloat32(row * 32 + 8 + pixel * 4, flux));
  });
  const file = await openFits(
    new Blob([
      hdu(emptyPrimary),
      hdu(
        [
          ...tablePrefix,
          "EXTNAME = 'PIXELS'",
          "NAXIS1  = 32",
          "NAXIS2  = 4",
          "PCOUNT  = 0",
          "TFIELDS = 2",
          "TTYPE1  = 'TIME'",
          "TFORM1  = 'D'",
          "TTYPE2  = 'FLUX'",
          "TFORM2  = '6E'",
          "TDIM2   = '(2, 3)'",
          "TUNIT2  = 'e-/s'",
          "TSCAL2  = 2",
          "TZERO2  = 1",
        ],
        data,
      ),
      hdu(
        [
          "XTENSION= 'IMAGE'",
          "EXTNAME = 'APERTURE'",
          "BITPIX  = 8",
          "NAXIS   = 2",
          "NAXIS1  = 2",
          "NAXIS2  = 3",
          "GCOUNT  = 1",
          "PCOUNT  = 0",
        ],
        Uint8Array.of(2, 0, 2, 0, 0, 0).buffer,
      ),
    ]),
  );
  const observation = extractObservation(file);
  expect(Array.from(observation?.time ?? [])).toEqual([10, 20, 30]);
  expect(observation?.series[0].name).toBe("PLD Flux");
  expect(Array.from(observation?.series[0].flux ?? [])).toEqual([NaN, NaN, NaN]);
  const frames = observation?.pixelFrames;
  expect(frames).toMatchObject({ width: 2, height: 3, unit: "e-/s", min: 3, max: 201 });
  expect(Array.from(frames?.cadenceRows ?? [])).toEqual([1, 3, 0]);
  expect(Array.from(frames?.median ?? [])).toEqual([6, 25, 41, 17, 21, NaN]);
  expect(Array.from(frames?.values.subarray(6, 12) ?? [])).toEqual([3, 9, 41, NaN, 25, NaN]);
  expect(frames?.pipelineMask).toEqual([true, false, true, false, false, false]);
  expect(frames?.errors).toBeNull();
  const processed = await applyDefaultPld(createStudioAstroEngine(), observation!);
  expect(processed.pixelFrames).toBe(frames);
  expect(processed.series[0].processing?.status).toBe("unavailable");
  expect(Array.from(processed.series[0].flux)).toEqual([NaN, NaN, NaN]);
});

test("rounds even pixel medians in the source FITS precision", async () => {
  const data = new ArrayBuffer(2 * 16);
  const bytes = new DataView(data);
  [
    [100, 100, 200],
    [101, 100.00000762939453, 200.00001525878906],
  ].forEach(([time, first, second], row) => {
    bytes.setFloat64(row * 16, time);
    bytes.setFloat32(row * 16 + 8, first);
    bytes.setFloat32(row * 16 + 12, second);
  });
  const observation = extractObservation(
    await openFits(
      new Blob([
        hdu(emptyPrimary),
        hdu(
          [
            ...tablePrefix,
            "NAXIS1  = 16",
            "NAXIS2  = 2",
            "PCOUNT  = 0",
            "TFIELDS = 2",
            "TTYPE1  = 'TIME'",
            "TFORM1  = 'D'",
            "TTYPE2  = 'FLUX'",
            "TFORM2  = '2E'",
            "TDIM2   = '(2, 1)'",
          ],
          data,
        ),
      ]),
    ),
  )!;
  // Native np.nanmedian over float32 FITS pixels retains float32 output,
  // including these ties halfway between adjacent representable pixel values.
  expect(Array.from(observation.pixelFrames!.median)).toEqual([100, 200]);
});

test("decodes pixel errors with independent scaling and preserves FITS-row alignment and an empty pipeline mask", async () => {
  const data = new ArrayBuffer(2 * 24);
  const bytes = new DataView(data);
  [
    [20, 3, 4, 1, 2],
    [10, 5, 6, 3, NaN],
  ].forEach(([time, ...values], row) => {
    bytes.setFloat64(row * 24, time);
    values.forEach((value, i) => bytes.setFloat32(row * 24 + 8 + i * 4, value));
  });
  const file = await openFits(
    new Blob([
      hdu([...emptyPrimary, "MISSION = 'K2'"]),
      hdu(
        [
          ...tablePrefix,
          "EXTNAME = 'PIXELS'",
          "NAXIS1  = 24",
          "NAXIS2  = 2",
          "PCOUNT  = 0",
          "TFIELDS = 3",
          "TTYPE1  = 'TIME'",
          "TFORM1  = 'D'",
          "TTYPE2  = 'FLUX'",
          "TFORM2  = '2E'",
          "TDIM2   = '(2, 1)'",
          "TUNIT2  = 'e-/s'",
          "TTYPE3  = 'FLUX_ERR'",
          "TFORM3  = '2E'",
          "TDIM3   = '(2, 1)'",
          "TSCAL3  = 2",
          "TZERO3  = 1",
        ],
        data,
      ),
      hdu(
        [
          "XTENSION= 'IMAGE'",
          "EXTNAME = 'APERTURE'",
          "BITPIX  = 8",
          "NAXIS   = 2",
          "NAXIS1  = 2",
          "NAXIS2  = 1",
          "GCOUNT  = 1",
          "PCOUNT  = 0",
        ],
        Uint8Array.of(0, 0).buffer,
      ),
    ]),
  );
  const observation = extractObservation(file)!;
  expect(observation.mission).toBe("K2");
  expect(Array.from(observation.time)).toEqual([10, 20]);
  expect(Array.from(observation.pixelFrames!.cadenceRows)).toEqual([1, 0]);
  expect(Array.from(observation.pixelFrames!.errors!)).toEqual([3, 5, 7, NaN]);
  expect(observation.pixelFrames!.errors).toBeInstanceOf(Float64Array);
  expect(observation.pixelFrames!.pipelineMask).toEqual([false, false]);
  expect(observation.aperture).toBeNull();
});

test("preserves each pixel column's source precision through SAP uncertainties", async () => {
  const errors = [
    [0.3, 0.7],
    [0.1, 0.2],
    [1.1, 2.3],
  ];
  const data = new ArrayBuffer(errors.length * 40);
  const bytes = new DataView(data);
  errors.forEach((rowErrors, row) => {
    const offset = row * 40;
    bytes.setFloat64(offset, 100 + row);
    bytes.setFloat32(offset + 8, 100);
    bytes.setFloat32(offset + 12, 200);
    rowErrors.forEach((error, pixel) => bytes.setFloat32(offset + 16 + pixel * 4, error));
    bytes.setFloat64(offset + 24, 0.123456789012345);
    bytes.setFloat64(offset + 32, 0.987654321098765);
  });
  const observation = extractObservation(
    await openFits(
      new Blob([
        hdu(emptyPrimary),
        hdu(
          [
            ...tablePrefix,
            "NAXIS1  = 40",
            "NAXIS2  = 3",
            "PCOUNT  = 0",
            "TFIELDS = 4",
            "TTYPE1  = 'TIME'",
            "TFORM1  = 'D'",
            "TTYPE2  = 'FLUX'",
            "TFORM2  = '2E'",
            "TDIM2   = '(2, 1)'",
            "TTYPE3  = 'FLUX_ERR'",
            "TFORM3  = '2E'",
            "TTYPE4  = 'FLUX_BKG'",
            "TFORM4  = '2D'",
          ],
          data,
        ),
      ]),
    ),
  )!;
  expect(observation.pixelFrames!.values).toBeInstanceOf(Float32Array);
  expect(observation.pixelFrames!.errors).toBeInstanceOf(Float32Array);
  expect(observation.pixelFrames!.background).toBeInstanceOf(Float64Array);
  expect(observation.pixelFrames!.background![0]).toBe(0.123456789012345);
  // Independent Lightkurve 2.6.0 TargetPixelFileFactory / to_lightcurve('all')
  // reference. Widening the FITS errors before extraction changes every result.
  expect(Array.from(extractSapLightCurve(observation, { aperture_mask: "all" }).fluxError)).toEqual(
    [0.761577308177948, 0.22360680997371674, 2.5495097637176514],
  );
});

test("pre-extracted light curves retain scaled error columns and bypass pixel correction", async () => {
  const data = new ArrayBuffer(2 * 16);
  const bytes = new DataView(data);
  [
    [20, 100, 2],
    [10, 80, 3],
  ].forEach(([time, flux, error], row) => {
    bytes.setFloat64(row * 16, time);
    bytes.setFloat32(row * 16 + 8, flux);
    bytes.setFloat32(row * 16 + 12, error);
  });
  const file = await openFits(
    new Blob([
      hdu(emptyPrimary),
      hdu(
        [
          ...tablePrefix,
          "NAXIS1  = 16",
          "NAXIS2  = 2",
          "PCOUNT  = 0",
          "TFIELDS = 3",
          "TTYPE1  = 'TIME'",
          "TFORM1  = 'D'",
          "TTYPE2  = 'SAP_FLUX'",
          "TFORM2  = 'E'",
          "TTYPE3  = 'SAP_FLUX_ERR'",
          "TFORM3  = 'E'",
          "TSCAL3  = 2",
        ],
        data,
      ),
    ]),
  );
  const observation = extractObservation(file)!;
  expect(Array.from(observation.series[0].flux)).toEqual([80, 100]);
  expect(Array.from(observation.series[0].fluxError!)).toEqual([6, 4]);
  expect(await applyDefaultPld(createStudioAstroEngine(), observation)).toBe(observation);
});

test("the FITS worker processing entry replaces the default pixel source with a PLD result", async () => {
  const count = 400;
  const data = new ArrayBuffer(count * 80);
  const bytes = new DataView(data);
  const background = [1, 2, 3, 4, 100, 5, 6, 7, 8];
  for (let row = 0; row < count; row++) {
    bytes.setFloat64(row * 80, row / 48);
    for (let pixel = 0; pixel < 9; pixel++) {
      bytes.setFloat32(
        row * 80 + 8 + pixel * 4,
        background[pixel] +
          0.01 * Math.sin(row / (5 + pixel)) +
          (pixel === 4 ? Math.sin(row / 30) : 0),
      );
      bytes.setFloat32(row * 80 + 44 + pixel * 4, 0.1);
    }
  }
  const file = await openFits(
    new Blob([
      hdu([...emptyPrimary, "TELESCOP= 'TESS'"]),
      hdu(
        [
          ...tablePrefix,
          "EXTNAME = 'PIXELS'",
          "NAXIS1  = 80",
          "NAXIS2  = 400",
          "PCOUNT  = 0",
          "TFIELDS = 3",
          "TTYPE1  = 'TIME'",
          "TFORM1  = 'D'",
          "TTYPE2  = 'FLUX'",
          "TFORM2  = '9E'",
          "TDIM2   = '(3, 3)'",
          "TUNIT2  = 'e-/s'",
          "TTYPE3  = 'FLUX_ERR'",
          "TFORM3  = '9E'",
          "TDIM3   = '(3, 3)'",
        ],
        data,
      ),
    ]),
  );
  const decoded = extractObservation(file)!;
  expect(decoded.mission).toBe("TESS");
  expect(decoded.series[0].flux.every(Number.isNaN)).toBe(true);
  const processed = await applyDefaultPld(createStudioAstroEngine(), decoded);
  expect(processed.series[0].processing).toMatchObject({
    method: "pld",
    status: "ready",
    weighting: "weighted",
  });
  expect(processed.series[0].flux.length).toBe(count);
  expect(processed.series[0].flux.every(Number.isFinite)).toBe(true);
  expect(processed.aperture).toEqual({ kind: "threshold", pixels: [4], pixelCount: 1 });
  expect(processed.pixelFrames).toBe(decoded.pixelFrames);
  expect(decoded.series[0].flux.every(Number.isNaN)).toBe(true);
});

test("indexes unknown extensions and supports exact bytes without interpreting their data", async () => {
  const file = await openFits(
    new Blob([
      hdu(emptyPrimary),
      hdu(
        [
          "XTENSION= 'PRIVATE'",
          "BITPIX  = 8",
          "NAXIS   = 1",
          "NAXIS1  = 1",
          "PCOUNT  = 0",
          "GCOUNT  = 1",
        ],
        Uint8Array.of(42).buffer,
      ),
    ]),
  );
  expect(describeFits(file).hdus[1]).toMatchObject({
    format: "PRIVATE",
    headerOffset: 2880,
    dataOffset: 5760,
  });
  const page = previewFits(file, { hdu: 1, view: "bytes", page: 7, columnPage: 0, vectorPage: 0 });
  expect(page.kind).toBe("bytes");
  if (page.kind === "bytes") expect(page.bytes[5760 - page.offset]).toBe(42);
  expect(
    previewFits(file, { hdu: 1, view: "data", page: 0, columnPage: 0, vectorPage: 0 }).kind,
  ).toBe("empty");
  await expect(openFits(new Blob([hdu(emptyPrimary).slice(0, 80)]))).rejects.toThrow("END card");
});
