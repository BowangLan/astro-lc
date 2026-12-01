/** Display rows are derived from the filtered arrays; index always addresses those arrays. */
export interface AnalysisChartPoint {
  x: number;
  y: number | null;
  index: number;
}

/** Lines preserve extrema; scatter preserves the distribution with a uniform sample per column.
 * Drawing never changes the full-resolution selection or scientific data.
 */
export function analysisChartPoints(
  x: Float64Array,
  y: Float64Array,
  rows: readonly number[] | null,
  width: number,
  mode: "line" | "scatter" = "line",
): AnalysisChartPoint[] {
  const points: AnalysisChartPoint[] = [];
  const columns = Math.max(1, Math.floor(width));
  const sampled = x.length > Math.max(4000, columns * 2);
  const span = x[x.length - 1] - x[0];
  // A fixed local seed makes reservoir sampling reproducible across renders.
  let randomState = 0x12345678;
  function random() {
    randomState ^= randomState << 13;
    randomState ^= randomState >>> 17;
    randomState ^= randomState << 5;
    return (randomState >>> 0) / 4294967296;
  }
  let start = 0;
  while (start < x.length) {
    if (!Number.isFinite(x[start]) || !Number.isFinite(y[start])) {
      start++;
      continue;
    }
    let end = start + 1;
    while (
      end < x.length &&
      Number.isFinite(x[end]) &&
      Number.isFinite(y[end]) &&
      (!rows || rows[end] === rows[end - 1] + 1)
    )
      end++;

    if (points.length) points.push({ x: x[start], y: null, index: start });
    const indices = new Set([start, end - 1]);
    for (let index = start; index < end;) {
      if (!sampled) {
        indices.add(index++);
        continue;
      }
      const column = span > 0 ? Math.floor(((x[index] - x[0]) / span) * columns) : 0;
      const boundary = span > 0 ? x[0] + ((column + 1) / columns) * span : Infinity;
      let low = index;
      let high = index;
      const reservoir: number[] = [];
      let count = 0;
      do {
        if (y[index] < y[low]) low = index;
        if (y[index] > y[high]) high = index;
        if (mode === "scatter") {
          count++;
          if (reservoir.length < 8) reservoir.push(index);
          else {
            const slot = Math.floor(random() * count);
            if (slot < reservoir.length) reservoir[slot] = index;
          }
        }
        index++;
      } while (index < end && x[index] < boundary);
      if (mode === "scatter") {
        for (const sample of reservoir) indices.add(sample);
      } else {
        indices.add(low);
        indices.add(high);
      }
    }
    for (const index of [...indices].sort((a, b) => a - b)) {
      points.push({ x: x[index], y: y[index], index });
    }
    start = end;
  }
  return points;
}
