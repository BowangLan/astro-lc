export type PixelSelection = ReadonlyMap<number, string>;
export type PixelSelectionMode = "single" | "replace" | "add" | "toggle";

export const emptyPixelSelection: PixelSelection = new Map();

const colors = [
  "var(--color-sky-400)",
  "var(--color-pink-400)",
  "var(--color-amber-400)",
  "var(--color-emerald-400)",
  "var(--color-violet-400)",
  "var(--color-orange-400)",
  "var(--color-cyan-400)",
  "var(--color-lime-400)",
];

export function selectPixels(
  selection: PixelSelection,
  indices: readonly number[],
  mode: PixelSelectionMode,
): PixelSelection {
  if (mode === "single" && selection.size === 1 && selection.has(indices[0])) {
    return emptyPixelSelection;
  }
  const replace = mode === "single" || mode === "replace";
  const next = replace ? new Map<number, string>() : new Map(selection);
  if (replace) {
    for (const index of indices) {
      const color = selection.get(index);
      if (color) next.set(index, color);
    }
  }
  const used = new Set(next.values());
  for (const index of indices) {
    const existing = next.get(index);
    if (existing) {
      if (mode === "toggle") {
        next.delete(index);
        used.delete(existing);
      }
      continue;
    }
    const hue = (index * 137.50776405003785) % 360;
    const color = colors.find((color) => !used.has(color)) ?? `oklch(76% 0.16 ${hue})`;
    next.set(index, color);
    used.add(color);
  }
  return next;
}

export function pixelCoordinates(index: number, width: number) {
  return { column: index % width, row: Math.floor(index / width) };
}
