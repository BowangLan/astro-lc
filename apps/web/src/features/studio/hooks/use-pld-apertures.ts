import { useEffect, useMemo, useSyncExternalStore } from "react";
import type { ApertureLayer } from "../model/aperture-layer";
import type { FitsObservation } from "../model/fits";
import { emptyPldCurves, PldApertureStore } from "../state/pld-aperture-store";
import { apertureKey } from "../workers/pld-worker-protocol";

const emptySnapshot = () => emptyPldCurves;

export function usePldApertures(
  observation: FitsObservation,
  apertures: readonly ApertureLayer[],
  preview: readonly number[] | null,
) {
  const store = useMemo(() => new PldApertureStore(observation), [observation]);
  // A name or layer visibility change does not invalidate a numerical extraction.
  const keys = JSON.stringify([
    ...(preview?.length ? [apertureKey(preview)] : []),
    ...apertures.map(({ pixels }) => apertureKey(pixels)),
  ]);
  useEffect(() => {
    const pixels = (JSON.parse(keys) as string[]).map((key) =>
      key ? key.split(",").map(Number) : [],
    );
    // Threshold dragging can update much faster than a PLD fit. Coalesce those previews.
    const timer = window.setTimeout(() => store.request(pixels), 120);
    return () => window.clearTimeout(timer);
  }, [store, keys]);
  useEffect(() => () => store.close(), [store]);
  return useSyncExternalStore(store.subscribe, store.getSnapshot, emptySnapshot);
}
