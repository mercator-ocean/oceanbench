// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Errors, their 95 % ranges and the test behind the "closer to observations" map.
// The errors of neighbouring weeks look alike, so the ranges compare blocks of 4 start dates.

import { cellBox } from "./variables.js";

const STARTS_PER_BLOCK = 4;
const MINIMUM_BLOCKS = 6;
/** The weeks with observations that the test needs. */
export const NEEDED_WEEKS = STARTS_PER_BLOCK * MINIMUM_BLOCKS;
/** A difference is certain when at most this share of such calls is due to chance: one test for an area, all squares together for a map. */
export const FALSE_CALL_SHARE = 0.05;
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

/**
 * The sums of cells as from `loadSums`, but in the cells of `cutCells` only from the positions that `isWanted`. Each block has the
 * positions of one cell, from its south-west corner, and the typical errors there, in `steps`.
 */
export function sumsInside({ count, squared }, columnCount, cutCells, blocks, steps, isWanted) {
  const withoutCut = (table) => {
    const copy = Float64Array.from(table);
    cutCells.forEach((cell) => copy.fill(0, cell * columnCount, (cell + 1) * columnCount));
    return copy;
  };
  const inside = { count: withoutCut(count), squared: Object.fromEntries(Object.entries(squared).map(([name, table]) => [name, withoutCut(table)])) };
  for (const { cell, latitude, longitude, count: counts, errors, columnOf } of blocks) {
    const [west, south] = cellBox(cell);
    for (let index = 0; index < counts.length; index += 1) {
      if (!isWanted(west + longitude[index] * steps.position, south + latitude[index] * steps.position)) continue;
      const place = cell * columnCount + columnOf(index);
      inside.count[place] += counts[index];
      for (const name of Object.keys(errors)) inside.squared[name][place] += counts[index] * (errors[name][index] * steps.error) ** 2;
    }
  }
  return inside;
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
 * The scores of some models in an area over a period, null without numbers. `sums` has the squared errors of the cells, and `exact`
 * the errors over the observations of one week when there are no sums.
 */
export function areaScores({ area, catalog, period }, names, sums, exact) {
  if (exact) {
    const models = names.filter((name) => exact.count && Number.isFinite(exact.errors[name])).map((name) => ({ name, error: exact.errors[name] }));
    const reason = exact.count < MINIMUM_OBSERVATIONS ? "observations" : "weeks";
    return { observations: exact.count, weeks: 1, reason, winner: null, models: models.sort((first, second) => first.error - second.error) };
  }
  if (!sums) return null;
  const sumsOf = (table) => columnSums(table, catalog.start_dates.length, area.cells);
  return scoresOf(Object.fromEntries(names.map((name) => [name, sumsOf(sums.squared[name])])), sumsOf(sums.count), period);
}

// How much smaller the smaller error is, negative when it is that of the first model. Both models count alike.
function closerBy(first, second) {
  const smaller = 1 - Math.sqrt(Math.min(first, second) / Math.max(first, second));
  return first < second ? -smaller : smaller;
}

/**
 * For each cell, how much smaller the smaller error is (-0.1 is 10 % for the first model, 0.1 is 10 % for the second) and
 * whether the difference is certain. Null where there are too few observations. `period` is the first and the last start
 * date, both included, the whole year by default.
 */
export function compareModels(squaredFirst, squaredSecond, count, startCount, period = [0, startCount - 1]) {
  const compared = Array.from({ length: count.length / startCount }, (_, cell) => {
    const [first, second, counts] = [squaredFirst, squaredSecond, count].map((table) => periodSums(table, startCount, [cell], period));
    if (total(counts) < MINIMUM_OBSERVATIONS) return null;
    const { mean, blocks, standardError } = blockMean(blockSums(first.map((value, start) => value - second[start])), blockSums(counts));
    const isTested = blocks >= MINIMUM_BLOCKS && standardError > 0;
    return { difference: closerBy(total(first), total(second)), probability: isTested ? studentProbability(mean / standardError, blocks - 1) : NaN };
  });
  const certain = benjaminiHochberg(compared.map((cell) => (cell ? cell.probability : NaN)), FALSE_CALL_SHARE);
  return compared.map((cell, number) => cell && { ...cell, certain: certain[number] });
}

/**
 * For each cell the size of the error (RMSE), its direction (the mean of the signed errors) and the number of observations, all from
 * the single observations of a period. Null where nothing was measured.
 */
export function cellErrors(squared, errors, count, startCount, period) {
  return Array.from({ length: count.length / startCount }, (_, cell) => {
    const [squares, sum, observations] = [squared, errors, count].map((table) => total(periodSums(table, startCount, [cell], period)));
    return observations ? { observations, size: Math.sqrt(squares / observations), direction: sum / observations } : null;
  });
}

/** Which probabilities to keep so that the expected share of false ones among them stays at `share`. */
export function benjaminiHochberg(probabilities, share) {
  const sorted = Float64Array.from(probabilities.filter(Number.isFinite)).sort();
  let limit = -1;
  sorted.forEach((value, index) => { if (value <= (share * (index + 1)) / sorted.length) limit = value; });
  return probabilities.map((value) => value <= limit);
}

/** Two-sided probability of Student's t for a whole number of degrees of freedom, from its finite sum of cosines. */
export function studentProbability(t, degrees) {
  const angle = Math.atan(Math.abs(t) / Math.sqrt(degrees));
  const isOdd = degrees % 2 === 1;
  const terms = Array.from({ length: Math.floor(degrees / 2) }, (_, index) => 2 * index + (isOdd ? 1 : 0));
  const { sum } = terms.reduce(({ sum: partial, term }, power) => (
    { sum: partial + term, term: (term * Math.cos(angle) ** 2 * (power + 1)) / (power + 2) }), { sum: 0, term: isOdd ? Math.cos(angle) : 1 });
  const inside = Math.sin(angle) * sum;
  return 1 - (isOdd ? (2 / Math.PI) * (angle + inside) : inside);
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
