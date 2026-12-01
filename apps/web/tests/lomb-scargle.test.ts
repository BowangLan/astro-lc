import { expect, test } from "bun:test";
import { inverseFourier } from "../src/lib/periodogram/lomb-scargle/lomb-scargle-fft";
import { lombScargleTrigSum } from "../src/lib/periodogram/lomb-scargle/lomb-scargle-nufft";
import { lombScargleAmplitude } from "../src/lib/periodogram/lomb-scargle/lomb-scargle";

for (const length of [1, 8, 27, 48, 81]) {
  test(`unnormalized inverse FFT agrees with the complex DFT at length ${length}`, () => {
    const real = Float64Array.from({ length }, (_, i) => Math.sin(i * 1.3));
    const imaginary = Float64Array.from({ length }, (_, i) => Math.cos(i * 0.7));
    const inputReal = real.slice(),
      inputImaginary = imaginary.slice();
    inverseFourier(real, imaginary);
    for (let k = 0; k < length; k++) {
      let re = 0,
        im = 0;
      for (let i = 0; i < length; i++) {
        const angle = (2 * Math.PI * i * k) / length;
        re += inputReal[i] * Math.cos(angle) - inputImaginary[i] * Math.sin(angle);
        im += inputReal[i] * Math.sin(angle) + inputImaginary[i] * Math.cos(angle);
      }
      expect(Math.abs(real[k] - re)).toBeLessThan(2e-12);
      expect(Math.abs(imaginary[k] - im)).toBeLessThan(2e-12);
    }
  });
}

for (const offset of [0, 1500]) {
  test(`low-rank trigonometric sums agree with direct sums with time offset ${offset}`, () => {
    const time = Float64Array.from(
      { length: 41 },
      (_, i) => offset + 0.07 * i + 0.01 * Math.sin(i),
    );
    const weights = Float64Array.from(time, (_, i) => Math.cos(i * 1.7) / time.length);
    const before = time.slice();
    const f0 = 0.13,
      df = 0.027,
      count = 53;
    const result = lombScargleTrigSum(time, weights, f0, df, count);
    for (let k = 0; k < count; k++) {
      let re = 0,
        im = 0;
      for (let i = 0; i < time.length; i++) {
        const angle = 2 * Math.PI * (f0 + k * df) * time[i];
        re += weights[i] * Math.cos(angle);
        im += weights[i] * Math.sin(angle);
      }
      expect(Math.abs(result.real[k] - re)).toBeLessThan(2e-12);
      expect(Math.abs(result.imaginary[k] - im)).toBeLessThan(2e-12);
    }
    expect(time).toEqual(before);
  });
}

test("on-grid samples exercise rank-one NUFFT without a zero-gamma division", () => {
  const time = Float64Array.from({ length: 8 }, (_, i) => i / 8);
  const result = lombScargleTrigSum(time, new Float64Array(8).fill(1 / 8), 0, 1, 8);
  expect(result.real[0]).toBe(1);
  expect(result.imaginary[0]).toBe(0);
  for (let i = 1; i < 8; i++)
    expect(Math.hypot(result.real[i], result.imaginary[i])).toBeLessThan(1e-15);
});

test("LS amplitude retains flux units, scales with signal amplitude, and preserves source columns", () => {
  const time = Float64Array.from({ length: 64 }, (_, i) => 1500 + i * 0.07 + 0.01 * Math.sin(i));
  const flux = Float64Array.from(
    time,
    (value) => 20 + 3 * Math.sin((2 * Math.PI * (value - 1500)) / 2),
  );
  const beforeTime = time.slice(),
    beforeFlux = flux.slice();
  const period = Float64Array.from({ length: 21 }, (_, i) => 1 / (1 - i * 0.025));
  const amplitude = lombScargleAmplitude(time, flux, period);
  const doubled = lombScargleAmplitude(
    time,
    Float64Array.from(flux, (value) => 2 * value),
    period,
  );
  for (let i = 0; i < period.length; i++) expect(doubled[i]).toBe(2 * amplitude[i]);
  // At the matching trial frequency the floating-mean model exactly fits the signal.
  // Lightkurve's amplitude is sqrt(2 * explained variance), not the fitted sine coefficient.
  const mean = flux.reduce((sum, value) => sum + value, 0) / flux.length;
  const variance = flux.reduce((sum, value) => sum + (value - mean) ** 2, 0) / flux.length;
  expect(Math.abs(amplitude[20] - Math.sqrt(2 * variance))).toBeLessThan(1e-11);
  expect(amplitude[20]).toBeGreaterThan(1);
  expect(time).toEqual(beforeTime);
  expect(flux).toEqual(beforeFlux);
});
