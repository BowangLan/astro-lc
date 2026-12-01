/*! Two-part day arithmetic adapted from Astropy 8.0.3 (BSD-3-Clause).
 * Copyright (c) 2011-2026, Astropy Developers. See LICENSE-ASTROPY.
 * day_frac, two_sum, two_product, split, quantity_day_frac:
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/time/utils.py
 * Time.__sub__, TimeFormat._check_val_type, TimeDeltaNumeric.set_jds / to_value:
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/time/core.py
 * https://github.com/astropy/astropy/blob/b31ef844b284a16ce40ad44468de233ccf8be052/astropy/time/formats.py
 */

type FoldDayParts = readonly [day: number, fraction: number];

export const foldSecondsPerDay = 86400;

function roundEven(value: number): number {
  const lower = Math.floor(value);
  const fraction = value - lower;
  return fraction === 0.5 ? lower + (lower % 2 === 0 ? 0 : 1) : Math.round(value);
}

function twoSum(a: number, b: number): [number, number] {
  const sum = a + b;
  const bVirtual = sum - a;
  const aVirtual = sum - bVirtual;
  return [sum, a - aVirtual + (b - bVirtual)];
}

function split(value: number): [number, number] {
  const c = 134217729 * value;
  const big = c - value;
  const high = c - big;
  return [high, value - high];
}

function twoProduct(a: number, b: number): [number, number] {
  const product = a * b;
  const [aHigh, aLow] = split(a);
  const [bHigh, bLow] = split(b);
  let error = product - aHigh * bHigh;
  error -= aLow * bHigh;
  error -= aHigh * bLow;
  return [product, aLow * bLow - error];
}

/** Astropy day_frac: retain the rounding error until after splitting at an integer day. */
export function splitFoldDays(a: number, b = 0, divisor?: number): FoldDayParts {
  let [sum, error] = twoSum(a, b);
  if (divisor !== undefined) {
    const quotient = sum / divisor;
    const [product, productError] = twoProduct(quotient, divisor);
    let [difference, differenceError] = twoSum(sum, -product);
    differenceError += error;
    differenceError -= productError;
    const correction = (difference + differenceError) / divisor;
    [sum, error] = twoSum(quotient, correction);
  }
  let day = roundEven(sum);
  const [fraction, check] = twoSum(sum - day, error);
  const excess =
    fraction * Math.sign(check) !== 0.5 ? roundEven(fraction) : roundEven(fraction + 2 * check);
  day += excess;
  return [day, sum - day + error];
}

/** Same-scale linear days. A common fixed JD reference cancels before subtraction. */
export function elapsedFoldSeconds(time: number, epoch: FoldDayParts): number {
  const [timeDay, timeFraction] = splitFoldDays(time);
  const [day, fraction] = splitFoldDays(timeDay - epoch[0], timeFraction - epoch[1]);
  // TimeDelta.sec multiplies the two JD parts separately before adding them.
  return day * foldSecondsPerDay + fraction * foldSecondsPerDay;
}

/** TimeDelta(seconds * u.s).jd, including its compensated division and final addition. */
export function foldSecondsToDays(seconds: number): number {
  const [day, fraction] = splitFoldDays(seconds, 0, foldSecondsPerDay);
  return day + fraction;
}
