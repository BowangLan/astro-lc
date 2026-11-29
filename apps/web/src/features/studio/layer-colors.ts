const palette = [
  "var(--color-sky-400)",
  "var(--color-teal-400)",
  "var(--color-pink-400)",
  "var(--color-emerald-400)",
  "var(--color-yellow-400)",
  "var(--color-indigo-400)",
];
const aperturePalette = [
  "var(--color-amber-400)",
  "var(--color-rose-400)",
  "var(--color-lime-400)",
  "var(--color-violet-400)",
  "var(--color-orange-400)",
];
export function fluxColor(name: string, index: number) {
  if (name === "PDCSAP_FLUX") return "var(--color-blue-400)";
  if (name === "SAP_FLUX") return "var(--color-purple-400)";
  return palette[index % palette.length];
}
export function apertureColor(id: number) {
  return aperturePalette[(id - 1) % aperturePalette.length];
}
