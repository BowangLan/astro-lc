/** Independent implementation of median-centered, population-standard-deviation
 * sigma clipping. Defaults match LightCurve.remove_outliers(): 5 sigma and five
 * iterations. A nonzero mask entry means rejected; input values are never changed.
 */
export function outlierMask(flux: ArrayLike<number>, sigma = 5): Uint8Array {
  if (!(sigma > 0) || !Number.isFinite(sigma))
    throw new Error("Outlier sigma must be finite and positive.");
  const rejected = Uint8Array.from({ length: flux.length }, (_, i) =>
    Number.isFinite(flux[i]) ? 0 : 1,
  );
  for (let iteration = 0; iteration < 5; iteration++) {
    const samples: number[] = [];
    for (let i = 0; i < flux.length; i++) if (!rejected[i]) samples.push(flux[i]);
    if (!samples.length) break;
    samples.sort((a, b) => a - b);
    const middle = Math.floor(samples.length / 2);
    const center =
      samples.length % 2 ? samples[middle] : samples[middle - 1] / 2 + samples[middle] / 2;
    // Center the mean calculation to avoid overflow for large baseline fluxes.
    let meanOffset = 0;
    for (const value of samples) meanOffset += (value - center) / samples.length;
    let variance = 0;
    for (const value of samples) variance += (value - center - meanOffset) ** 2 / samples.length;
    const limit = sigma * Math.sqrt(variance);
    let changed = false;
    for (let i = 0; i < flux.length; i++) {
      if (!rejected[i] && Math.abs(flux[i] - center) > limit) {
        rejected[i] = 1;
        changed = true;
      }
    }
    if (!changed) break;
  }
  return rejected;
}
