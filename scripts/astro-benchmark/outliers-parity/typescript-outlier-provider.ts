import { outlierMask } from "../../../apps/web/src/lib/lightcurve/outliers/remove-outliers";

const cases = JSON.parse(await Bun.stdin.text()) as {
  flux: (number | string)[];
  sigma: number;
}[];
const masks = cases.map(({ flux, sigma }) =>
  Array.from(outlierMask(flux.map(Number), sigma), Boolean),
);
process.stdout.write(JSON.stringify(masks));
