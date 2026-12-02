import { expect, test } from "bun:test";
import { outlierMask } from "../src/lib/lightcurve/outliers/remove-outliers";
import { readLayerCadences } from "../src/features/studio/model/layer-cadences";

test("clips both tails iteratively without mutating flux", () => {
  const flux = Float64Array.from([...new Array(100).fill(1), 20, 100, -100]);
  const before = flux.slice();
  // The largest excursions initially inflate the spread enough to retain 20.
  // After their rejection a subsequent iteration must also reject 20.
  expect([...outlierMask(flux)].flatMap((value, i) => (value ? [i] : []))).toEqual([100, 101, 102]);
  expect(flux).toEqual(before);
});

test("handles empty, constant, invalid and short inputs", () => {
  expect([...outlierMask([])]).toEqual([]);
  expect([...outlierMask([NaN, Infinity, -Infinity])]).toEqual([1, 1, 1]);
  expect([...outlierMask([7, 7, 7, NaN])]).toEqual([0, 0, 0, 1]);
  expect([...outlierMask([1, 100])]).toEqual([0, 0]);
});

test("matches versioned Astropy sigma_clip reference masks", async () => {
  const fixtures = await Bun.file(
    new URL("./fixtures/outlier-reference.json", import.meta.url),
  ).json();
  for (const { flux, rejected } of fixtures.cases) {
    expect([...outlierMask(flux)].flatMap((value, i) => (value ? [i] : []))).toEqual(rejected);
  }
});

test("quality filtering precedes clipping and preserves original cadence indices", () => {
  const flux = Float64Array.from([...new Array(100).fill(1), 20, 1e8]);
  const time = Float64Array.from(flux, (_, i) => i * 0.02);
  const quality = new Float64Array(flux.length);
  quality[101] = 1;
  const clipped = readLayerCadences(time, (i) => flux[i], quality, true);
  expect(clipped.length).toBe(100);
  expect(clipped.at(-1)).toEqual({ index: 99, time: time[99], flux: 1 });
  // Independent layer setting: an unclipped layer still includes the unflagged spike.
  expect(readLayerCadences(time, (i) => flux[i], quality).at(-1)?.index).toBe(100);
  expect(quality[101]).toBe(1);
  expect(flux[100]).toBe(20);
});

test("preserves NumPy rounding at exact clipping thresholds", () => {
  const values = [
    0.9954908956712684, 1.037909520842437, 1.1654720961011884, 0.8258528636623651,
    1.1476237080289133, 1.064072653285611, 0.9929621879921134, 0.8758824142281773,
    0.9474487477151959, 0.9016337530130021, 0.8977980939755315, 0.9824250458599066,
    1.0770686983619044, 0.8555541281092396, 0.8090321051793589,
  ];
  expect([...outlierMask(values, 1.6946339775126757)]).toEqual(new Array(15).fill(0));
});
