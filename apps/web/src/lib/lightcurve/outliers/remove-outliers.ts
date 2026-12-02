/** Lightkurve/Astropy sigma clipping (MIT/BSD-3-Clause; licenses retained in
 * crates/astro-lightcurve/LICENSE-LIGHTKURVE and LICENSE-ASTROPY).
 * https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/lightcurve.py
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/stats/sigma_clipping.py
 * NumPy pairwise reductions retain attribution in the imported SAP module.
 */
import { pairwiseSum } from "../../photometry/sap/sap-numerics";

/** Independent implementation of median-centered, population-standard-deviation
 * sigma clipping. Defaults match LightCurve.remove_outliers(): 5 sigma and five
 * iterations. A nonzero mask entry means rejected; input values are never changed.
 */
export function outlierMask(flux: ArrayLike<number>, sigma = 5): Uint8Array {
  if (!(sigma > 0) || !Number.isFinite(sigma))
    throw new Error("Outlier sigma must be finite and positive.");
  let samples = Array.from(flux).filter(Number.isFinite);
  let lower = NaN;
  let upper = NaN;
  for (let iteration = 0; iteration < 5 && samples.length; iteration++) {
    const ordered = samples.slice().sort((a, b) => a - b);
    const middle = Math.floor(ordered.length / 2);
    const center =
      ordered.length % 2 ? ordered[middle] : (ordered[middle - 1] + ordered[middle]) / 2;
    // Preserve cadence order for NumPy's contiguous float64 pairwise reduction.
    const mean = pairwiseSum(samples) / samples.length;
    const squared = samples.map((value) => {
      const delta = value - mean;
      return delta * delta;
    });
    const spread = Math.sqrt(pairwiseSum(squared) / samples.length);
    lower = center - spread * sigma;
    upper = center + spread * sigma;
    const previous = samples.length;
    samples = samples.filter((value) => value >= lower && value <= upper);
    if (!samples.length || samples.length === previous) break;
  }
  return Uint8Array.from(flux, (value) =>
    !Number.isFinite(value) || value < lower || value > upper ? 1 : 0,
  );
}
