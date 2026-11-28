export function formatPlotNumber(value: number, step = 0) {
  const abs = Math.abs(value);
  if (abs >= 1e5 && (!step || step >= abs / 1000)) return value.toExponential(2);
  if (abs > 0 && abs < 0.001) return value.toExponential(2);
  const decimals = abs >= 100 ? 1 : abs >= 10 ? 2 : 4;
  const precision = step > 0 ? Math.max(decimals, Math.ceil(-Math.log10(step)) + 1) : decimals;
  return value.toFixed(Math.min(12, precision));
}
