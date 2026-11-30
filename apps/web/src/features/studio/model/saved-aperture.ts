import { resolveSapApertureMask } from "@/lib/photometry/sap/sap-photometry";
import type { FitsPixelFrames } from "./fits";
import { canonicalPixels } from "./light-curve-layer";
import type { ActiveLayerConfig, MaskPreset } from "./light-curve-layer";

export type ApertureOrigin =
  | {
      kind: "threshold";
      threshold: number;
      referencePixelMode: "center" | "all";
      edited: boolean;
    }
  | {
      kind: "pipeline";
      edited: boolean;
    }
  | {
      kind: "manual";
    };

export interface SavedAperture {
  id: number;
  name: string;
  /** Canonical sorted unique pixel indices (0..width*height-1). */
  pixels: readonly number[];
  origin: ApertureOrigin;
}

export function resolveMaskPresetPixels(
  frames: FitsPixelFrames,
  preset: MaskPreset,
  options?: {
    customPixels?: readonly number[];
    threshold?: number;
    referencePixel?: "center" | readonly [number, number] | null;
  },
): number[] {
  const frameSize = frames.width * frames.height;
  if (preset === "custom") {
    return canonicalPixels(options?.customPixels).filter(
      (pixel) => Number.isInteger(pixel) && pixel >= 0 && pixel < frameSize,
    );
  }
  try {
    return resolveSapApertureMask(frames, preset, {
      medianImage: frames.median,
      threshold: options?.threshold,
      reference_pixel: options?.referencePixel,
    }).aperturePixels;
  } catch (error) {
    if (preset === "pipeline") return [];
    throw error;
  }
}

export function summarizeApertureOrigin(origin: ApertureOrigin): string {
  switch (origin.kind) {
    case "threshold":
      return `${origin.threshold}σ MAD (${origin.referencePixelMode === "center" ? "center" : "all"})${origin.edited ? " · edited" : ""}`;
    case "pipeline":
      return `Pipeline${origin.edited ? " · edited" : ""}`;
    case "manual":
      return "Manual";
  }
}

export function summarizeAperture(aperture: SavedAperture): string {
  return `${aperture.pixels.length} ${aperture.pixels.length === 1 ? "pixel" : "pixels"} · ${summarizeApertureOrigin(aperture.origin)}`;
}

export function snapshotApertureIntoConfig<T extends ActiveLayerConfig>(
  config: T,
  aperture: Pick<SavedAperture, "pixels">,
): T {
  if (config.method === "sff" && config.inputSource === "series") {
    return config;
  }
  return {
    ...config,
    apertureMask: "custom",
    customPixels: canonicalPixels(aperture.pixels),
  };
}
