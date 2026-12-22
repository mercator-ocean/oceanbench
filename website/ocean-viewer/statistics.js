// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Errors, their 95 % ranges and the test behind the "closer to observations" map.
// The errors of neighbouring weeks look alike, so the ranges compare blocks of 4 start dates.

const STARTS_PER_BLOCK = 4;
const MINIMUM_BLOCKS = 6;
/** A difference is certain when at most this share of such calls is due to chance: one test for an area, all squares together for a map. */
export const FALSE_CALL_SHARE = 0.05;
const CANCELLED_SHARE = 0.2;
export const MINIMUM_OBSERVATIONS = 10;

/** Sum of some cells of a [cell][column] table, one number per column. */
export function columnSums(table, columnCount, cells) {
  const sums = new Float64Array(columnCount);
  for (const cell of cells) {
    for (let column = 0; column < columnCount; column += 1) sums[column] += table[cell * columnCount + column];
  }
  return sums;
}

/** Sum of some cells for each start date of a period. `period` is the first and the last start date, both included. */
export const periodSums = (table, startCount, cells, [first, last]) => columnSums(table, startCount, cells).slice(first, last + 1);

/** The error of each model over the observations of one week in an area, where every model has a value. */
export function errorsInside({ longitude, latitude, errors }, isWanted) {
  const known = Object.entries(errors).filter(([, values]) => values);
  const squared = known.map(() => 0);
  let count = 0;
  for (let index = 0; index < longitude.length; index += 1) {
    if (known.some(([, values]) => Number.isNaN(values[index])) || !isWanted(longitude[index], latitude[index])) continue;
    count += 1;
    known.forEach(([, values], model) => { squared[model] += values[index] ** 2; });
  }
  return { count, errors: Object.fromEntries(known.map(([name], model) => [name, Math.sqrt(squared[model] / count)])) };
}

export const total = (values) => values.reduce((sum, value) => sum + value, 0);

export function blockSums(startSums) {
  const blocks = new Float64Array(Math.ceil(startSums.length / STARTS_PER_BLOCK));
  startSums.forEach((value, start) => { blocks[Math.floor(start / STARTS_PER_BLOCK)] += value; });
  return blocks;
}

/** Mean of `sums` for one unit of `weights`, with its standard error between blocks. */
export function blockMean(sums, weights) {
  const weight = total(weights);
  const mean = total(sums) / weight;
  const blocks = weights.filter((value) => value > 0).length;
  const spread = total(sums.map((sum, block) => (sum - mean * weights[block]) ** 2));
  return { mean, blocks, standardError: Math.sqrt((spread * blocks) / (blocks - 1)) / weight };
}

/** 95 % range of a block mean, or null with too few blocks. */
export function range({ mean, blocks, standardError }) {
  if (blocks < MINIMUM_BLOCKS) return null;
  const margin = studentLimit(blocks - 1) * standardError;
  return [mean - margin, mean + margin];
}

/**
 * Models from the smallest to the largest error. `squaredErrors` holds the sums per start date of each
 * model, `counts` the number of observations per start date. `isCertain` is the test of the difference to the first
 * model, null with too few blocks or observations. The test is the one of the map cells. A range of the ratio of both
 * errors would not do: a few bad weeks of the first model make it so wide that no difference is ever certain.
 */
export function rankModels(squaredErrors, counts) {
  const countBlocks = blockSums(counts);
  const root = (value) => Math.sqrt(Math.max(0, value));
  const models = Object.entries(squaredErrors).map(([name, squared]) => {
    const blocks = blockSums(squared);
    const mean = blockMean(blocks, countBlocks);
    return { name, blocks, error: root(mean.mean), range: range(mean)?.map(root) };
  });
  const ranked = models.sort((first, second) => first.error - second.error);
  return ranked.map((model) => {
    const limits = range(blockMean(model.blocks.map((value, block) => value - ranked[0].blocks[block]), countBlocks));
    return { ...model, isCertain: limits && total(counts) >= MINIMUM_OBSERVATIONS ? limits[0] > 0 : null };
  });
}

/**
 * Errors, ranking and winner over any period of whole weeks. `squaredErrors` holds the sums per start date of each model, `counts`
 * the observations per start date, and `period` the first and the last start date, both included.
 * `weeks` counts the start dates with observations. `winner` is null when both best models are too close to call, and when there
 * is too little for a test. `reason` then tells what is missing: "observations" or "weeks".
 */
export function scoresOf(squaredErrors, counts, [first, last] = [0, counts.length - 1]) {
  const inPeriod = (values) => values.slice(first, last + 1);
  const periodCounts = inPeriod(counts);
  const observations = total(periodCounts);
  const squared = Object.fromEntries(Object.entries(squaredErrors).map(([name, values]) => [name, inPeriod(values)]));
  const models = observations ? rankModels(squared, periodCounts) : [];
  const isTested = models.slice(1).every(({ isCertain }) => isCertain !== null);
  const tooFewWeeks = isTested ? "" : "weeks";
  return {
    observations, models, weeks: periodCounts.filter((count) => count > 0).length,
    reason: observations < MINIMUM_OBSERVATIONS ? "observations" : tooFewWeeks,
    winner: models[1]?.isCertain ? models[0].name : null,
  };
}

/**
 * The scores of some models in an area over a period, null without numbers. `exact` has the errors at the observations inside a
 * drawn area or of one week, `sums` the squared errors of the cells.
 */
export function areaScores({ area, catalog, period }, names, sums, exact) {
  if (exact) {
    const models = names.filter((name) => exact.count && Number.isFinite(exact.errors[name])).map((name) => ({ name, error: exact.errors[name] }));
    const reason = exact.count < MINIMUM_OBSERVATIONS ? "observations" : "weeks";
    return { observations: exact.count, weeks: 1, reason, winner: null, models: models.sort((first, second) => first.error - second.error) };
  }
  if (!sums || area.outlines) return null;
  const sumsOf = (table) => columnSums(table, catalog.start_dates.length, area.cells);
  return scoresOf(Object.fromEntries(names.map((name) => [name, sumsOf(sums.squared[name])])), sumsOf(sums.count), period);
}

/**
 * The part of each area in the squared-error difference of two models over all areas. `sums` is
 * `[{ name, count, first, second }]`, with the sums of squared errors. The shares add up to 1.
 * `cancels` tells that the areas pull in both directions, so that little is left of the difference.
 */
export function shareDifference(sums) {
  const known = sums.filter(({ count }) => count > 0).map((area) => ({ ...area, difference: area.first - area.second }));
  const difference = total(known.map((area) => area.difference));
  const areas = known.map((area) => ({ ...area, share: area.difference / difference }));
  return {
    areas: areas.sort((one, other) => other.share - one.share),
    cancels: Math.abs(difference) < CANCELLED_SHARE * total(known.map((area) => Math.abs(area.difference))),
  };
}

// How much smaller the smaller error is, negative when it is that of the first model. Both models count alike.
function closerBy(first, second) {
  const smaller = 1 - Math.sqrt(Math.min(first, second) / Math.max(first, second));
  return first < second ? -smaller : smaller;
}

/**
 * For each cell, how much smaller the smaller error is (-0.1 is 10 % for the first model, 0.1 is 10 % for the second) and
 * whether the difference is certain. `blocks` counts the blocks with observations, `isLongEnough` tells whether
 * they are enough for a test. Null where there are too few observations. `period` is the first and the last start date, both
 * included, the whole year by default.
 */
export function compareModels(squaredFirst, squaredSecond, count, startCount, period = [0, startCount - 1]) {
  const compared = Array.from({ length: count.length / startCount }, (_, cell) => {
    const [first, second, counts] = [squaredFirst, squaredSecond, count].map((table) => periodSums(table, startCount, [cell], period));
    if (total(counts) < MINIMUM_OBSERVATIONS) return null;
    const { mean, blocks, standardError } = blockMean(blockSums(first.map((value, start) => value - second[start])), blockSums(counts));
    const isLongEnough = blocks >= MINIMUM_BLOCKS;
    const tested = isLongEnough && standardError > 0;
    return {
      blocks, isLongEnough,
      difference: closerBy(total(first), total(second)),
      probability: tested ? studentProbability(mean / standardError, blocks - 1) : NaN,
    };
  });
  const certain = benjaminiHochberg(compared.map((cell) => (cell ? cell.probability : NaN)), FALSE_CALL_SHARE);
  return compared.map((cell, number) => cell && { ...cell, certain: certain[number] });
}

/** Which probabilities to keep so that the expected share of false ones among them stays at `share`. */
export function benjaminiHochberg(probabilities, share) {
  const sorted = Float64Array.from(probabilities.filter(Number.isFinite)).sort();
  let limit = -1;
  sorted.forEach((value, index) => { if (value <= (share * (index + 1)) / sorted.length) limit = value; });
  return probabilities.map((value) => value <= limit);
}

// Logarithm of the gamma function (Lanczos).
function logGamma(x) {
  const terms = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 1.208650973866179e-3, -5.395239384953e-6];
  const sum = terms.reduce((partial, term, index) => partial + term / (x + index + 1), 1.000000000190015);
  return -(x + 5.5) + (x + 0.5) * Math.log(x + 5.5) + Math.log((2.5066282746310005 * sum) / x);
}

/** Two-sided probability of Student's t, from the continued fraction of the incomplete beta function. */
export function studentProbability(t, degrees) {
  const x = degrees / (degrees + t * t);
  const swap = x > (degrees / 2 + 1) / (degrees / 2 + 2.5);
  const [a, b, z] = swap ? [0.5, degrees / 2, 1 - x] : [degrees / 2, 0.5, x];
  if (z <= 0) return swap ? 1 : 0;
  const guard = (value) => (Math.abs(value) < 1e-30 ? 1e-30 : value);
  let c = 1;
  let d = 1 / guard(1 - ((a + b) * z) / (a + 1));
  let fraction = d;
  for (let m = 1; m <= 200; m += 1) {
    const even = (m * (b - m) * z) / ((a + 2 * m - 1) * (a + 2 * m));
    d = 1 / guard(1 + even * d);
    c = guard(1 + even / c);
    fraction *= d * c;
    const odd = (-(a + m) * (a + b + m) * z) / ((a + 2 * m) * (a + 2 * m + 1));
    d = 1 / guard(1 + odd * d);
    c = guard(1 + odd / c);
    fraction *= d * c;
    if (Math.abs(d * c - 1) < 1e-12) break;
  }
  const front = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(z) + b * Math.log(1 - z));
  return swap ? 1 - (front * fraction) / a : (front * fraction) / a;
}

/** The t value passed with the probability of a false call. */
export function studentLimit(degrees) {
  let [low, high] = [0, 100];
  while (high - low > 1e-6) {
    const middle = (low + high) / 2;
    if (studentProbability(middle, degrees) > FALSE_CALL_SHARE) low = middle;
    else high = middle;
  }
  return high;
}
