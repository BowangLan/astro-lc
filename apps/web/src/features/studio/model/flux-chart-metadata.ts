import type { FitsObservation } from "./fits";

interface PlottedCurve {
  id: string;
  label: string;
}

interface ExtractedAperture {
  id: number;
  pixelCount?: number;
}

/** The footer describes the plotted curves, independently of the analysis-source fallback. */
export function fluxChartApertureLabels(
  curves: readonly PlottedCurve[],
  sourceAperture: FitsObservation["aperture"],
  extractedApertures: readonly ExtractedAperture[],
): string[] {
  return curves.flatMap(({ id, label }) => {
    if (id.startsWith("source:") && sourceAperture) {
      const kind =
        sourceAperture.kind === "pipeline"
          ? "Pipeline Aperture"
          : sourceAperture.kind === "threshold"
            ? "Threshold Aperture"
            : "Full Pixel Stamp";
      return [`${label} · ${kind} · ${pixelCountLabel(sourceAperture.pixelCount)}`];
    }
    if (id.startsWith("pixel:")) return [`${label} · 1 pixel`];
    // The preview control already includes its current pixel count in its label.
    if (id === "preview") return [label];
    const count = extractedApertures.find(
      (aperture) => id === `aperture:${aperture.id}`,
    )?.pixelCount;
    return count === undefined ? [] : [`${label} · ${pixelCountLabel(count)}`];
  });
}

function pixelCountLabel(count: number): string {
  return `${count} ${count === 1 ? "pixel" : "pixels"}`;
}
