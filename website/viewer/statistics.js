// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The errors of the models, and the weeks in which each of two models is closer to the observations.

import { CELL_COUNT, cellBox } from "./variables.js";

/** A square with fewer observations gets no colour for its error. */
export const MINIMUM_OBSERVATIONS = 10;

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

/** The tables of `loadSums` with the same observations for each model: empty in a cell and start date where the counts differ. */
export function sharedSums(sums) {
  const [count, ...others] = Object.values(sums.counts);
  if (others.every((other) => other === count)) return sums;
  return ofAllTables(sums, (table) => table.map((value, place) => (others.every((other) => other[place] === count[place]) ? value : 0)));
}

/** The sum of each cell of a [cell][start date] table over a period, its first and last start date included. */
export function periodSums(table, startCount, [first, last]) {
  return Float64Array.from({ length: table.length / startCount }, (_, cell) => {
    let sum = 0;
    for (let index = cell * startCount + first; index <= cell * startCount + last; index += 1) sum += table[index];
    return sum;
  });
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

const total = (values) => values.reduce((sum, value) => sum + value, 0);

// The number of weeks with measurements, and in how many each of two models has the smaller sum of squared errors. Equal sums count for neither.
function weeksOf(count, first, second) {
  const closer = [0, 0];
  count.forEach((observations, week) => { if (observations && first[week] !== second[week]) closer[Number(second[week] < first[week])] += 1; });
  return { closer, measured: count.filter(Boolean).length };
}

const byError = (first, second) => first.error - second.error;

/**
 * The scores of one or two models over any period of whole weeks, the smaller error first. `shown` and `shared` hold the sums per start
 * date of each model, all of them and those on the same observations, and `period` the first and the last start date, both included.
 * Each model has the number of `weeks` in which it is closer, out of the `measured` ones among all `weeks` of the period.
 */
export function scoresOf(shown, [first, last] = [0, Infinity], shared = shown, instruments = null) {
  const [all, common] = [shown, shared].map((sums) => ofAllTables(sums, (table) => table.slice(first, last + 1)));
  const names = Object.keys(all.squared);
  const [one, other = one] = names.map((name) => common.squared[name]);
  const { closer, measured } = weeksOf(common.counts[names[0]], one, other);
  const observations = total(all.counts[names[0]]);
  const errorOf = (name) => Math.sqrt(Math.max(0, total(all.squared[name])) / total(all.counts[name]));
  const models = observations ? names.map((name, side) => ({ name, error: errorOf(name), weeks: closer[side] })) : [];
  return { observations, instruments, weeks: one.length, measured, models: models.sort(byError) };
}

/**
 * The scores of some models over a period, null without numbers. `sums` has those of the area from `sumsIn`, all of them and those on
 * the same observations, and `exact` has the errors over the observations of one week when there are no sums. `instruments` is their
 * number in the area.
 */
export function areaScores(period, names, sums, exact, instruments) {
  if (exact) {
    const models = names.filter((name) => exact.count && Number.isFinite(exact.errors[name])).map((name) => ({ name, error: exact.errors[name] }));
    return { observations: exact.count, instruments, weeks: 1, models: models.sort(byError) };
  }
  return sums && scoresOf(sums.shown, period, sums.shared, instruments);
}

/**
 * For each cell, both errors on the observations of both models, the number of these, and in how many of the `measured` weeks each is `closer`.
 * Null without observations. The period goes from the first to the last start date, both included.
 */
export function compareModels(sums, startCount, [first, last] = [0, startCount - 1]) {
  const { counts, squared } = sharedSums(sums);
  const [one, other] = Object.keys(squared);
  return Array.from({ length: counts[one].length / startCount }, (_, cell) => {
    const [count, ...squares] = [counts[one], squared[one], squared[other]].map((table) => table.slice(cell * startCount + first, cell * startCount + last + 1));
    const observations = total(count);
    return observations ? { errors: squares.map((values) => Math.sqrt(total(values) / observations)), observations, ...weeksOf(count, ...squares) } : null;
  });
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

/**
 * For each cell the size of the error (RMSE), with the signed `errors` also its direction (their mean), and the number of observations,
 * all from the single observations of a period. Null where nothing was measured.
 */
export function cellErrors(squared, errors, count, startCount, period) {
  const [squares, sums, counts] = [squared, errors, count].map((table) => table && periodSums(table, startCount, period));
  return Array.from(counts, (observations, cell) => (
    observations ? { observations, size: Math.sqrt(squares[cell] / observations), direction: sums && sums[cell] / observations } : null));
}
