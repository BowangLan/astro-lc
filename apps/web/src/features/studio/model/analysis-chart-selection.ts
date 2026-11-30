/** Navigate sorted chart rows; the first forward step selects the first row. */
export function analysisPointIndexForKey(key: string, selected: number | null, count: number) {
  if (!count) return null;
  switch (key) {
    case "ArrowRight":
      return selected === null ? 0 : Math.min(count - 1, selected + 1);
    case "ArrowLeft":
      return selected === null ? count - 1 : Math.max(0, selected - 1);
    case "Home":
      return 0;
    case "End":
      return count - 1;
    default:
      return null;
  }
}

/** Pick the nearest original sample in screen space, including duplicate phase values. */
export function nearestAnalysisPoint(
  x: Float64Array,
  y: Float64Array,
  targetX: number,
  targetY: number,
  xScale: number,
  yScale: number,
): number {
  let best = 0,
    distance = Infinity;
  for (let i = 0; i < x.length; i++) {
    const candidate = ((x[i] - targetX) * xScale) ** 2 + ((y[i] - targetY) * yScale) ** 2;
    if (candidate < distance) {
      best = i;
      distance = candidate;
    }
  }
  return best;
}
