import { expect, test } from "bun:test";
import { fluxChartApertureLabels } from "../src/features/studio/model/flux-chart-metadata";

const defaultAperture = { kind: "threshold" as const, pixelCount: 24 };
const extractedApertures = [
  { id: 1, pixelCount: 18 },
  { id: 2, pixelCount: 18 },
];

test("an isolated custom SAP curve identifies its own aperture instead of the default PLD mask", () => {
  expect(
    fluxChartApertureLabels(
      [{ id: "aperture:1", label: "SAP FFI · SAP" }],
      defaultAperture,
      extractedApertures,
    ),
  ).toEqual(["SAP FFI · SAP · 18 pixels"]);
});

test("a SAP/PLD comparison describes both plotted apertures without leaking its hidden analysis source", () => {
  expect(
    fluxChartApertureLabels(
      [
        { id: "aperture:1", label: "SAP FFI · SAP" },
        { id: "aperture:2", label: "FFI Corrected · PLD" },
      ],
      defaultAperture,
      extractedApertures,
    ),
  ).toEqual(["SAP FFI · SAP · 18 pixels", "FFI Corrected · PLD · 18 pixels"]);
});

test("a visible source retains its original aperture description in a mixed comparison", () => {
  expect(
    fluxChartApertureLabels(
      [
        { id: "source:PLD Flux", label: "PLD Flux" },
        { id: "aperture:1", label: "SAP FFI · SAP" },
      ],
      defaultAperture,
      extractedApertures,
    ),
  ).toEqual(["PLD Flux · Threshold Aperture · 24 pixels", "SAP FFI · SAP · 18 pixels"]);
});

test("source FITS columns and series-based correction do not inherit an unrelated custom mask", () => {
  expect(
    fluxChartApertureLabels(
      [
        { id: "source:PDCSAP_FLUX", label: "PDCSAP_FLUX" },
        { id: "aperture:3", label: "Series SFF" },
      ],
      null,
      [{ id: 3 }],
    ),
  ).toEqual([]);
});

test("pixel and preview metadata use their own pixel counts", () => {
  expect(
    fluxChartApertureLabels(
      [
        { id: "pixel:44", label: "Pixel (5, 5)" },
        { id: "preview", label: "Aperture Preview (SAP) · 18 Pixels" },
      ],
      defaultAperture,
      [],
    ),
  ).toEqual(["Pixel (5, 5) · 1 pixel", "Aperture Preview (SAP) · 18 Pixels"]);
  expect(fluxChartApertureLabels([], defaultAperture, extractedApertures)).toEqual([]);
});
