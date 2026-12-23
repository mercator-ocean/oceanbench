// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Errors, their 95 % ranges and the test behind the "closer to observations" map.
// The errors of neighbouring weeks look alike, so the ranges compare blocks of 4 start dates.

import { CELL_COUNT, cellBox } from "./variables.js";

const STARTS_PER_BLOCK = 4;
/** The weeks with observations that a range or a test needs. */
export const NEEDED_WEEKS = 24;
/** A difference is certain when at most this share of such calls is due to chance: one test for an area, all squares together for a map. */
export const FALSE_CALL_SHARE = 0.05;
export const MINIMUM_OBSERVATIONS = 10;
// The observations of a single instrument have nothing to be compared with, so they decide nothing.
const MINIMUM_INSTRUMENTS = 2;

/** Sum of some cells of a [cell][column] table, one number per column. */
export function columnSums(table, columnCount, cells) {
  const sums = new Float64Array(columnCount);
  for (const cell of cells) {
    for (let column = 0; column < columnCount; column += 1) sums[column] += table[cell * columnCount + column];
  }
  return sums;
}

const ofEachModel = (tables, change) => Object.fromEntries(Object.entries(tables).map(([name, table]) => [name, change(table, name)]));
const ofAllTables = ({ counts, squared }, change) => ({ counts: ofEachModel(counts, change), squared: ofEachModel(squared, change) });

/** The sums over some cells of the tables of `loadSums`, one number for each start date. */
export const sumsIn = (sums, startCount, cells) => ofAllTables(sums, (table) => columnSums(table, startCount, cells));

/** The tables of `loadSums` for a test of their models on the same observations: empty in a cell and start date where the counts differ. */
export function sharedSums(sums) {
  const [count, ...others] = Object.values(sums.counts);
  if (others.every((other) => other === count)) return sums;
  return ofAllTables(sums, (table) => table.map((value, place) => (others.every((other) => other[place] === count[place]) ? value : 0)));
}

/**
 * The sums of a [cell][start date] table over a period, as [cell][group] with `groupSize` start dates in each group, by default all.
 * `period` is the first and the last start date, both included.
 */
export function periodSums(table, startCount, [first, last], groupSize = last - first + 1) {
  const cellCount = table.length / startCount;
  const groupCount = Math.ceil((last - first + 1) / groupSize);
  const sums = new Float64Array(cellCount * groupCount);
  for (let cell = 0; cell < cellCount; cell += 1) {
    for (let group = 0; group < groupCount; group += 1) {
      const end = cell * startCount + Math.min(last, first + (group + 1) * groupSize - 1);
      let sum = 0;
      for (let index = cell * startCount + first + group * groupSize; index <= end; index += 1) sum += table[index];
      sums[cell * groupCount + group] = sum;
    }
  }
  return sums;
}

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
 * The instruments behind the observations of a period, from the columns of an `instruments.bin`: how many there are in each cell, and the
 * `numbers` of those in `cells`. One that is not known has the number 0 and does not count.
 */
export function instrumentsOf([cell, start, number], [first, last], cells) {
  const inCells = Array.from({ length: CELL_COUNT }, () => new Set());
  for (let row = 0; row < cell.length; row += 1) {
    if (number[row] > 0 && start[row] >= first && start[row] <= last) inCells[cell[row]].add(number[row]);
  }
  return { inSquares: inCells.map(({ size }) => size), numbers: [...new Set(cells.flatMap((one) => [...inCells[one]]))] };
}

/** The numbers of the instruments in the rows that `isWanted`, from the first to the last start date. */
export const instrumentsIn = ({ start, number }, [first, last], isWanted) => [...new Set(
  number.filter((value, row) => value > 0 && start[row] >= first && start[row] <= last && isWanted(row)),
)];

/**
 * The sums of cells as from `loadSums`, but in the cells of `cutCells` only from the positions that `isWanted`. Each block has the
 * positions of one cell, from its south-west corner, and the typical errors there, in `steps`.
 */
export function sumsInside(sums, startCount, cutCells, blocks, steps, isWanted) {
  const withoutCut = (table) => {
    const copy = Float64Array.from(table);
    cutCells.forEach((cell) => copy.fill(0, cell * startCount, (cell + 1) * startCount));
    return copy;
  };
  const inside = ofAllTables(sums, withoutCut);
  for (const { cell, start, latitude, longitude, count, errors } of blocks) {
    const [west, south] = cellBox(cell);
    for (let index = 0; index < count.length; index += 1) {
      if (!isWanted(west + longitude[index] * steps.position, south + latitude[index] * steps.position)) continue;
      const place = cell * startCount + start[index];
      for (const name of Object.keys(errors)) {
        inside.counts[name][place] += count[index];
        inside.squared[name][place] += count[index] * (errors[name][index] * steps.error) ** 2;
      }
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

const weeksIn = (count) => count.filter((value) => value > 0).length;

// 95 % range of the mean of the sums of start dates for one unit of `count`, or null with too few weeks.
function rangeOf(sums, count) {
  if (weeksIn(count) < NEEDED_WEEKS) return null;
  const { mean, blocks, standardError } = blockMean(blockSums(sums), blockSums(count));
  const margin = studentLimit(blocks - 1) * standardError;
  return [mean - margin, mean + margin];
}

/**
 * Models from the smallest to the largest error, from `shown`, the sums per start date of each model. `isCertain` is the test of the
 * difference to the first model on the observations of both, in `tested`, null with too few weeks or observations. The test is
 * the one of the map cells. A range of the ratio of both errors would not do: a few bad weeks of the first model make it so wide
 * that no difference is ever certain.
 */
export function rankModels(shown, tested = shown) {
  const root = (value) => Math.sqrt(Math.max(0, value));
  const models = Object.entries(shown.squared).map(([name, squared]) => (
    { name, error: root(total(squared) / total(shown.counts[name])), range: rangeOf(squared, shown.counts[name])?.map(root) }));
  const ranked = models.sort((first, second) => first.error - second.error);
  const { squared: { [ranked[0].name]: smallest }, counts: { [ranked[0].name]: count } } = tested;
  return ranked.map((model) => {
    const limits = rangeOf(tested.squared[model.name].map((value, week) => value - smallest[week]), count);
    return { ...model, isCertain: limits && total(count) >= MINIMUM_OBSERVATIONS ? limits[0] > 0 : null };
  });
}

/** Whether so many instruments are too few to decide. A number that is not known does not forbid it. */
export const isTooFew = (instruments) => instruments !== null && instruments < MINIMUM_INSTRUMENTS;

/**
 * Errors, ranking and winner over any period of whole weeks. `shown` and `tested` hold the sums per start date of each model, all of
 * them and those on the same observations, and `period` the first and the last start date, both included.
 * `weeks` counts the start dates with observations of the test. `winner` is null when both best models are too close to call, and when there
 * is too little for a test. `reason` then tells what is missing: "observations", "weeks" or "instruments", whose number is null when
 * it is not known.
 */
export function scoresOf(shown, [first, last] = [0, Infinity], tested = shown, instruments = null) {
  const inPeriod = (sums) => ofAllTables(sums, (table) => table.slice(first, last + 1));
  const [sums, compared] = [shown, tested].map(inPeriod);
  const observations = total(Object.values(sums.counts)[0]);
  const models = observations ? rankModels(sums, compared) : [];
  const isTested = models.slice(1).every(({ isCertain }) => isCertain !== null);
  const [reason = ""] = [
    observations < MINIMUM_OBSERVATIONS && "observations", !isTested && "weeks", isTooFew(instruments) && "instruments",
  ].filter(Boolean);
  return {
    observations, instruments, models, reason, weeks: weeksIn(Object.values(compared.counts)[0]),
    winner: !reason && models[1]?.isCertain ? models[0].name : null,
  };
}

/**
 * The scores of some models over a period, null without numbers. `sums` has those of the area from `sumsIn`, all of them and those on
 * the same observations, and `exact` has the errors over the observations of one week when there are no sums. `instruments` is their
 * number in the area.
 */
export function areaScores(period, names, sums, exact, instruments) {
  if (exact) {
    const models = names.filter((name) => exact.count && Number.isFinite(exact.errors[name])).map((name) => ({ name, error: exact.errors[name] }));
    const reason = exact.count < MINIMUM_OBSERVATIONS ? "observations" : "weeks";
    return { observations: exact.count, instruments, weeks: 1, reason, winner: null, models: models.sort((first, second) => first.error - second.error) };
  }
  return sums && scoresOf(sums.shown, period, sums.tested, instruments);
}

// How much smaller the smaller error is, negative when it is that of the first model. Both models count alike.
export function closerBy(first, second) {
  const smaller = 1 - Math.sqrt(Math.min(first, second) / Math.max(first, second));
  return first < second ? -smaller : smaller;
}

/**
 * For each cell, both errors on the observations of both models, how much smaller the smaller one is (-0.1 is 10 % for the first model, 0.1 is 10 % for the second),
 * the number of weeks with observations and whether the difference is certain. Null where there are too few observations. `period` is the first and the last start
 * date, both included, the whole year by default. A cell with too few `instruments`, their number in each cell, is never certain.
 */
export function compareModels(sums, startCount, period = [0, startCount - 1], instruments = null) {
  const { counts: { [Object.keys(sums.squared)[0]]: count }, squared } = sharedSums(sums);
  const cellCount = count.length / startCount;
  const weekly = periodSums(count, startCount, period, 1);
  const weekCount = weekly.length / cellCount;
  const tables = [count, ...Object.values(squared)].map((table) => periodSums(table, startCount, period, STARTS_PER_BLOCK));
  const blockCount = tables[0].length / cellCount;
  const compared = Array.from({ length: cellCount }, (_, cell) => {
    const [counts, first, second] = tables.map((table) => table.subarray(cell * blockCount, (cell + 1) * blockCount));
    const [observations, ...squares] = [counts, first, second].map(total);
    if (observations < MINIMUM_OBSERVATIONS) return null;
    const { mean, blocks, standardError } = blockMean(first.map((value, block) => value - second[block]), counts);
    const weeks = weeksIn(weekly.subarray(cell * weekCount, (cell + 1) * weekCount));
    const isTested = weeks >= NEEDED_WEEKS && standardError > 0 && !isTooFew(instruments && instruments[cell]);
    const probability = isTested ? studentProbability(mean / standardError, blocks - 1) : NaN;
    return { errors: squares.map((sum) => Math.sqrt(sum / observations)), difference: closerBy(...squares), weeks, probability };
  });
  const certain = benjaminiHochberg(compared.map((cell) => (cell ? cell.probability : NaN)), FALSE_CALL_SHARE);
  return compared.map((cell, number) => cell && { ...cell, certain: certain[number] });
}

const ERROR_STEPS = 2000;
const LARGEST_ERROR = 20;
/** The numbers of the observations from the largest error of any model to the smallest, in steps of a hundredth. */
export function largestFirst(errors) {
  const count = errors[0].length;
  const steps = new Uint16Array(count);
  errors.forEach((values) => {
    for (let index = 0; index < count; index += 1) {
      const step = Math.min(ERROR_STEPS, Math.round((ERROR_STEPS / LARGEST_ERROR) * Math.abs(values[index]))) || 0;
      if (step > steps[index]) steps[index] = step;
    }
  });
  // The place of the first observation of each step, then of the next one.
  const places = new Uint32Array(ERROR_STEPS + 2);
  steps.forEach((step) => { places[ERROR_STEPS - step + 1] += 1; });
  for (let step = 1; step < places.length; step += 1) places[step] += places[step - 1];
  const order = new Uint32Array(count);
  steps.forEach((step, index) => { order[places[ERROR_STEPS - step]++] = index; });
  return order;
}

/** The shares of the compared ones of `cells` where the first and where the second model is closer for certain. */
export function certainShares(compared, cells) {
  const measured = cells.filter((cell) => compared[cell]);
  return [-1, 1].map((side) => measured.filter((cell) => compared[cell].certain && Math.sign(compared[cell].difference) === side).length / measured.length);
}

/**
 * For each cell the size of the error (RMSE), with the signed `errors` also its direction (their mean), and the number of observations,
 * all from the single observations of a period. Null where nothing was measured.
 */
export function cellErrors(squared, errors, count, startCount, period) {
  const [squares, sums, counts] = [squared, errors, count].map((table) => table && periodSums(table, startCount, period));
  return Array.from(counts, (observations, cell) => (
    observations ? { observations, size: Math.sqrt(squares[cell] / observations), direction: sums && sums[cell] / observations } : null));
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
