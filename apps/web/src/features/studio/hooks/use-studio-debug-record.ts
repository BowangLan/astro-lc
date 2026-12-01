import { useContext, useEffect } from "react";
import { StudioDebugContext } from "../state/studio-debug-context";
import type { DebugChartRecord, DebugFoldRecord } from "../state/studio-debug-store";

export function useStudioDebugChart(record: DebugChartRecord) {
  const store = useContext(StudioDebugContext);
  const {
    title,
    mode,
    width,
    height,
    sourceX,
    sourceY,
    yError,
    x,
    y,
    rows,
    points,
    filters,
    xDomain,
    yDomain,
  } = record;
  useEffect(
    () =>
      store?.recordChart({
        title,
        mode,
        width,
        height,
        sourceX,
        sourceY,
        yError,
        x,
        y,
        rows,
        points,
        filters,
        xDomain,
        yDomain,
      }),
    [
      store,
      title,
      mode,
      width,
      height,
      sourceX,
      sourceY,
      yError,
      x,
      y,
      rows,
      points,
      filters,
      xDomain,
      yDomain,
    ],
  );
}
export function useStudioDebugFold(record: DebugFoldRecord) {
  const store = useContext(StudioDebugContext);
  const { request, result, error, pending } = record;
  useEffect(
    () => store?.recordFold({ request, result, error, pending }),
    [store, request, result, error, pending],
  );
}

export function useStudioDebugDisplay(
  record: import("../state/studio-debug-store").DebugDisplayRecord,
) {
  const store = useContext(StudioDebugContext);
  const { normalizeFlux, curves } = record;
  useEffect(() => store?.recordDisplay({ normalizeFlux, curves }), [store, normalizeFlux, curves]);
}
export function useStudioDebugLightCurve(
  record: import("../state/studio-debug-store").DebugLightCurveRecord,
) {
  const store = useContext(StudioDebugContext);
  const { width, height, filters, zoom, xDomain, yDomain, series } = record;
  useEffect(
    () => store?.recordLightCurve({ width, height, filters, zoom, xDomain, yDomain, series }),
    [store, width, height, filters, zoom, xDomain, yDomain, series],
  );
}
