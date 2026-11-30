import { createHash } from "node:crypto";
import type { FitsObservation } from "../../apps/web/src/features/studio/model/fits";
import { defaultLayerConfig } from "../../apps/web/src/features/studio/model/light-curve-layer";
import type {
  ActiveLayerConfig,
  MaskPreset,
} from "../../apps/web/src/features/studio/model/light-curve-layer";

export const masks: MaskPreset[] = [
  "default",
  "pipeline",
  "threshold",
  "all",
  "background",
  "empty",
  "custom",
];

export function hash(value: unknown): string {
  return createHash("sha256").update(JSON.stringify(value)).digest("hex");
}

/** Full Cartesian enumeration of any finite, user-specified config domains. */
export function* cartesian(domains: Record<string, unknown[]>): Generator<Record<string, unknown>> {
  const entries = Object.entries(domains);
  function* visit(
    index: number,
    prefix: Record<string, unknown>,
  ): Generator<Record<string, unknown>> {
    if (index === entries.length) {
      yield { ...prefix };
      return;
    }
    const [key, values] = entries[index];
    for (const value of values) yield* visit(index + 1, { ...prefix, [key]: value });
  }
  yield* visit(0, {});
}

export interface MatrixCase {
  id: string;
  dataset: string;
  label: string;
  config: ActiveLayerConfig;
}

export function enumerateCases(
  dataset: string,
  observation: FitsObservation,
  suite: "smoke" | "workflows",
  customDomains?: Partial<Record<ActiveLayerConfig["method"], Record<string, unknown[]>>>,
): MatrixCase[] {
  const results: MatrixCase[] = [];
  const seen = new Set<string>();
  const frames = observation.pixelFrames;
  const center = frames
    ? Math.floor(frames.height / 2) * frames.width + Math.floor(frames.width / 2)
    : 0;
  const customPixels = frames
    ? [center, center + ((center % frames.width) + 1 < frames.width ? 1 : -1)]
    : [];
  const add = (label: string, config: ActiveLayerConfig) => {
    const fingerprint = hash(config);
    if (seen.has(fingerprint)) return;
    seen.add(fingerprint);
    results.push({
      id: `${dataset}-${config.method}-${fingerprint.slice(0, 16)}`,
      dataset,
      label,
      config,
    });
  };
  // Include unsupported source/method combinations: the runner reports them explicitly.
  for (const method of ["sap", "pld", "sff"] as const) {
    const base = defaultLayerConfig(method, observation);
    add("dialog-defaults", base);
    if (customDomains?.[method]) {
      for (const patch of cartesian(customDomains[method]!)) {
        if (results.length >= 100_000)
          throw new Error("Matrix exceeds 100,000 cases; split its domains.");
        add("custom-cartesian", { ...base, ...patch } as ActiveLayerConfig);
      }
      continue;
    }
    if (suite === "smoke" || (!frames && method !== "sff")) continue;

    if (base.method === "sap") {
      // Threshold/reference settings affect only threshold masks. Other masks
      // cross every aperture, flux reduction, and centroid estimator.
      for (const apertureMask of masks) {
        const thresholdProfiles =
          apertureMask === "threshold"
            ? [
                ...cartesian({
                  threshold: [1, 3, 5],
                  referencePixelMode: ["center", "all", "custom"],
                }),
              ]
            : [{}];
        for (const profile of thresholdProfiles) {
          for (const fluxMethod of ["sum", "mean", "median"] as const) {
            for (const centroidMethod of ["moments", "quadratic"] as const) {
              add("aperture-cartesian", {
                ...base,
                apertureMask,
                customPixels,
                fluxMethod,
                centroidMethod,
                ...profile,
              } as ActiveLayerConfig);
            }
          }
        }
      }
    } else if (base.method === "pld") {
      // Cross apertures with a compact correction grid; separately sweep every
      // remaining dialog property. This is not the full cross-product of sweeps.
      for (const patch of cartesian({
        apertureMask: masks,
        pldOrder: [null, 1, 2, 3],
        pcaComponents: [null, 3],
        restoreTrend: [false, true],
      })) {
        add("aperture-order-pca-trend-cartesian", {
          ...base,
          customPixels,
          randomSeed: 42,
          ...patch,
        } as ActiveLayerConfig);
      }
      const domains: Record<string, unknown[]> = {
        pldApertureMask: ["auto", ...masks],
        backgroundApertureMask: masks,
        splineNKnots: [8, 16],
        splineDegree: [1, 3],
        normalizeBackgroundPixels: [false, true],
        sparse: [true],
        cadenceMask: ["unflagged"],
        sigma: [3],
        niters: [1],
        propagateErrors: [true],
        randomSeed: [0],
      };
      for (const [property, values] of Object.entries(domains)) {
        for (const value of values)
          add(`sweep:${property}`, {
            ...base,
            randomSeed: 42,
            pldCustomPixels: customPixels,
            backgroundCustomPixels: customPixels,
            [property]: value,
          } as ActiveLayerConfig);
      }
    } else {
      const inputs: Partial<typeof base>[] = frames
        ? ([
            ...cartesian({
              apertureMask: masks,
              fluxMethod: ["sum", "mean", "median"],
              centroidMethod: ["moments", "quadratic"],
            }),
          ] as Partial<typeof base>[])
        : observation.series.map((series) => ({ inputSource: "series", seriesName: series.name }));
      for (const input of inputs) {
        for (const restoreTrend of [false, true]) {
          for (const sparse of [false, true])
            add("input-trend-sparse-cartesian", {
              ...base,
              ...input,
              customPixels,
              restoreTrend,
              sparse,
              randomSeed: 42,
            });
        }
      }
      const domains: Record<string, unknown[]> = {
        windows: [1, 4],
        bins: [3, 8],
        timescale: [0.5, 3],
        breakindex: [[], [Math.floor(observation.time.length / 2)]],
        degree: [1, 2],
        cadenceMask: ["unflagged"],
        sigma: [3],
        niters: [1],
        propagateErrors: [true],
        randomSeed: [0],
      };
      for (const [property, values] of Object.entries(domains)) {
        for (const value of values)
          add(`sweep:${property}`, {
            ...base,
            randomSeed: 42,
            [property]: value,
          } as ActiveLayerConfig);
      }
    }
  }
  return results;
}
