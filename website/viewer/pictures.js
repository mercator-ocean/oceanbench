// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// One function for each view. It returns `{ pictures, legend, label }`: `pictures` are those of maps.js, `legend` is that of legend.js, and `label(longitude, latitude, isObservation, isDetail)` is the content of the label at a
// position, which is exactly that of an observation or not. An observation also has a label with all its details.
// `context` is `{ state, variable, catalog, area, seen, models, label, theme, degreesPerPixel }`, `models` those with the chosen lead day
// and `seen` the boxes that the colours of the forecasts have to fit.

import { comparedModels, drawnField, fieldValue, loadInstruments, loadMatchups, loadMeasurements, loadSums, nextTurn, openField, valuesInside } from "./data.js";
import { placesOf, profileOf } from "./floats.js";
import { EMPTY_COLORS, SEA_COLORS, UNMEASURED_COLORS, cssColor, pixelColor, scaleOf } from "./scales.js";
import { cellErrors, largestFirst, sumsIn } from "./statistics.js";
import { canShow, needsMaps } from "./state.js";
import { curveOf, weekErrors } from "./time.js";
import { biasText, closerText, dayText, forecastAt, kindsOf, instrumentText, mapText, numberText, observationsText, periodText, sourcesText, timeText, weeksNote } from "./texts.js";
import { CELL_DEGREES, REFERENCE_MAPS, WORLD, cellBox, cellNumber, cellsInBox, hasMapOf, isScored, mapOf } from "./variables.js";

// Satellites measure along lines, so their points are small and close.
const [POINTS, TRACKS] = [{ width: 11, spacing: 4 }, { width: 6, spacing: 4, isTrack: true }];
const TRACKS_ON_COLORS = { ...TRACKS, spacing: 14 };
const RING = pixelColor("#1f2529");
// From this size on, a square of 5 degrees shows its measurements.
const LARGE_SQUARE_PIXELS = 150;
const SQUARE_CURVE_WIDTH = 270;
// The forecasts have colours for this share of the values on the screen, and for no fewer values than `SMALLEST_SAMPLE`.
const [LOWEST_SHARE, HIGHEST_SHARE, SMALLEST_SAMPLE] = [0.02, 0.98, 10];

const NOTHING_TEXT = "No observations to compare here";

// The observations in a square, with their instruments when the page has these.
const squareText = (context, observations, instruments) => `${observationsText(observations)}${sourcesText(instruments, context)}`;

const shortLabel = (label, name) => label(name).split(" (")[0];

// The content of a label: `[mark, name, value]` rows and a note below. A row without a mark keeps its place.
function rowsOf(rows, note = "") {
  const lines = rows.map(([mark, name, value]) => `<tr><th><i class="mark ${mark}"></i>${name}</th><td>${value}</td></tr>`);
  return `${lines.length ? `<table>${lines.join("")}</table>` : ""}${note ? `<small>${note}</small>` : ""}`;
}

// The `cells` of 5 degrees, null without observations, on the colour `sea`. The square of a cell has the share `shareOf(cell)` of its area.
// Where the `measurements` in them show, with `colorOfPoint`, there is only the sea.
const cellPicture = (name, sea, cells, shareOf, colorOfCell, measurements, colorOfPoint) => {
  const all = cells.flatMap((cell, number) => (cell ? [{ number, box: cellBox(number), color: cssColor(colorOfCell(cell)), share: shareOf(cell) }] : []));
  const squaresWithout = (hidden) => [{ squares: all.filter(({ number }) => !hidden?.has(number)) }];
  const squares = squaresWithout(null);
  return {
    name,
    empty: sea,
    images: (degrees) => {
      const near = measurements.shownAt(degrees);
      return near ? madeOnce(near, `squares/${name}`, () => squaresWithout(near.cells)) : squares;
    },
    // Without `degrees`, whether a card at the position is that of its square.
    hasCell: (longitude, latitude, degrees) => {
      const number = cellNumber(longitude, latitude);
      return Boolean(cells[number]) && !measurements.shownAt(degrees)?.cells.has(number) && !measurements.hasPoint(longitude, latitude);
    },
    ...measurements.pictureOf(colorOfPoint),
  };
};
const NO_MEASUREMENTS = { hasSquares: () => true, shownAt: () => null, hasPoint: () => false, pictureOf: () => ({}), label: () => null };

// The measurements inside the squares, once these are large. `pictureOf(colorOf)` is the part of them in a picture, with `colorOf(measurements, index)`,
// and `label` tells the errors of the one at a position, or null where the square has to tell its own. Satellites have far too many to load for a year, so there the look stops at the squares.
function measurementsIn(context, names) {
  const { state: { a, lead }, catalog: { start_dates: starts }, variable, label, degreesPerPixel } = context;
  if (variable.hasOwnZero) return NO_MEASUREMENTS;
  const isLarge = (degrees) => 5 / degrees >= LARGE_SQUARE_PIXELS;
  let shown = null;
  const loadIn = async (box, onLoad) => {
    const cells = cellsInBox(box);
    if (cells.every((cell) => shown?.cells.has(cell))) return;
    const measurements = await loadMeasurements(context, names, cells);
    shown = { ...measurements, cells: new Set(cells) };
    onLoad();
  };
  const shownAt = (degrees) => (shown && isLarge(degrees) ? shown : null);
  const textOf = (index) => {
    const rows = names.map((name) => [name === a ? "a" : "b", label(name), `error ${numberText(shown.errors[name][index], variable)}`]);
    return rowsOf(rows, `${observationsText(shown.count[index])}, ${dayText(starts[shown.start[index]], lead)}`);
  };
  const numberAt = (longitude, latitude) => (shown ? indexAt(shown, longitude, latitude) : -1);
  return {
    hasSquares: () => !isLarge(degreesPerPixel()),
    shownAt,
    hasPoint: (longitude, latitude) => numberAt(longitude, latitude) >= 0,
    pictureOf: (colorOf) => ({
      load: (degrees, box, onLoad, isCoarse) => (isLarge(degrees) && !isCoarse ? loadIn(box, onLoad) : null),
      points: (degrees) => (shownAt(degrees) ? { ...shown, ...POINTS, ring: RING, diamonds: 0, colorOf: (index) => colorOf(shown, index) } : null),
    }),
    label: (longitude, latitude, isObservation, isDetail, degrees) => {
      const index = isObservation ? numberAt(longitude, latitude) : -1;
      if (index >= 0) return `${isDetail ? CLOSE_BUTTON : ""}${textOf(index)}`;
      return isObservation !== isDetail || shownAt(degrees)?.cells.has(cellNumber(longitude, latitude)) ? "" : null;
    },
  };
}

const CLOSE_BUTTON = '<button type="button" class="close" aria-label="Close">×</button>';
// The detail of a square: its numbers, the curve of its weeks, and the way to the forecasts there.
export function squareDetail({ state, variable: { factor }, catalog: { start_dates: starts } }, sums, names, number, numbers) {
  const [west, south] = cellBox(number);
  const series = weekErrors(sumsIn(sums, starts.length, [number]), names).map((errors, index) => ({ mark: names[index] === state.a ? "a" : "b", errors }));
  const forecasts = canShow({ ...state, view: "forecasts" }) ? `<button type="button" value="${west + CELL_DEGREES / 2},${south + CELL_DEGREES / 2}">See the forecasts here</button>` : "";
  return `${CLOSE_BUTTON}${numbers}<div class="chart">${curveOf({ series, starts, factor, width: SQUARE_CURVE_WIDTH })}</div>${forecasts}`;
}

// What was made from an object is kept with it, so that a day seen before is there at once.
const made = new WeakMap();
function madeOnce(object, key, make) {
  if (!made.has(object)) made.set(object, new Map());
  const ofObject = made.get(object);
  if (!ofObject.has(key)) ofObject.set(key, make());
  return ofObject.get(key);
}

// What stands on the map in place of a model without a forecast for the chosen day.
const stoppedText = ({ models, catalog, label }, names) => catalog.models
  .filter(({ name }) => names.includes(name) && !models.includes(name))
  .map(({ name, last_lead_day: last }) => `${label(name)} stops at day ${last}.`).join(" ");

/**
 * The ends of the colours of the forecasts in the boxes `seen`. Those of the state stay. Without them they come from both models on the first day of the week, which every model has, so that the colours
 * stay the same on all days. `isBeyond` says whether the chosen day has values beyond each end.
 */
export async function fieldEnds({ state, variable, seen }) {
  const names = [state.a, state.b].filter((name) => hasMapOf(variable, state.layer, name));
  const fieldsOf = async (lead) => (await Promise.all(names.map((name) => openField(name, mapOf(variable, state.layer), state.start, lead)))).filter(Boolean);
  const [fields, chosen] = await Promise.all([1, state.lead].map(fieldsOf));
  if (!fields.length) return { ends: variable.field, isBeyond: [true, true] };
  const valuesOf = (field) => madeOnce(field, `values/${seen}`, async () => {
    const values = await valuesInside(field, seen);
    await nextTurn();
    return Float64Array.from(values).sort();
  });
  const [sorted, ...ofDay] = await Promise.all([
    state.colors ? [] : madeOnce(fields[0], `values/${state.b}/${seen}`, async () => Float64Array.from((await Promise.all(fields.map(valuesOf))).flatMap((values) => [...values])).sort()),
    ...chosen.map(valuesOf)]);
  const withTips = (ends) => ({ ends, isBeyond: [ofDay.some((values) => values[0] < ends[0]), ofDay.some((values) => values.at(-1) > ends[1])] });
  if (state.colors) return withTips(state.colors.split(",").map(Number));
  const [low, high] = [LOWEST_SHARE, HIGHEST_SHARE].map((share) => sorted[Math.round(share * (sorted.length - 1))]);
  // Values far apart, as those of the ocean and of a fresh sea, would leave no colours for the ocean.
  if (sorted.length < SMALLEST_SAMPLE || low === high || high - low > variable.field[1] - variable.field[0]) return withTips(variable.field);
  const limit = Math.max(Math.abs(low), Math.abs(high));
  const [from, to] = variable.fieldColors === "signed" ? [-limit, limit] : [low, high];
  const step = 10 ** Math.floor(Math.log10(to - from)) / 5;
  return withTips([Math.floor(from / step), Math.ceil(to / step)].map((steps) => Number((steps * step).toPrecision(4))));
}

// The coloured tiles of a field, for its last colours only.
const drawings = new WeakMap();
function drawnOnce(field, key, make) {
  if (drawings.get(field)?.key !== key) drawings.set(field, { key, drawn: make() });
  return drawings.get(field).drawn;
}

// The comparison of the chosen models in each square, from the sums of the chosen lead day.
const comparedSquares = ({ state: { a, b }, catalog, period }, { counts, squared }) =>
  madeOnce(squared[a], `closer/${b}/${period}`, () => comparedModels({ counts, squared }, catalog.start_dates.length, period));

const squareMarks = (measurements, mark) => (measurements.hasSquares() ? [mark] : []);
/** What the legend says next to the colours of squares whose sizes tell how many of the `weeks` were measured. Those of one week are all full. */
export const squareMark = (sea, weeks = 1) => (weeks > 1 ? ["sizes", "Size: weeks measured"] : ["patch", "No observations", sea]);

async function closerView(context) {
  const { state: { a, b }, variable, models, label, theme, period } = context;
  const names = [a, b].map((name) => shortLabel(label, name));
  const scale = scaleOf("closer", variable, theme);
  const sea = SEA_COLORS[theme];
  const measurements = measurementsIn(context, [a, b]);
  const legend = {
    title: names.map((name) => `<span><b>${name}</b> closer</span>`).join(""), scale, isBeyond: [false, false], middle: "about equal", marks: [],
  };
  if (![a, b].every((name) => models.includes(name))) return { legend, pictures: [{ name: "", message: stoppedText(context, [a, b]) }], label: () => "" };
  const [sums, instruments] = await Promise.all([loadSums(context, { squared: [a, b] }), loadInstruments(context)]);
  const cells = await comparedSquares(context, sums);
  await nextTurn();
  const weeks = period[1] - period[0] + 1;
  const colorOf = ({ closer: [one, other], measured }) => scale.colorOf((other - one) / measured);
  return {
    legend: { ...legend, get marks() { return squareMarks(measurements, squareMark(sea, weeks)); } },
    pictures: [cellPicture("", sea, cells, ({ measured }) => measured / weeks, colorOf,
      measurements, ({ errors }, index) => scale.colorOf(Math.sign(Math.abs(errors[a][index]) - Math.abs(errors[b][index]))))],
    label: (longitude, latitude, isObservation, isDetail, degrees) => {
      const ofPoint = measurements.label(longitude, latitude, isObservation, isDetail, degrees);
      if (ofPoint !== null) return ofPoint;
      const number = cellNumber(longitude, latitude);
      const cell = cells[number];
      if (!cell) return isDetail ? "" : rowsOf([], NOTHING_TEXT);
      const row = (mark, name, error) => [mark, label(name), numberText(error, variable)];
      const notes = [weeksNote(cell), `${squareText(context, cell.observations, instruments?.inSquares[number])}, ${periodText(context)}`].filter(Boolean);
      const numbers = `<div class="closer">${closerText({ ...cell, weeks }, names)}</div>${rowsOf([row("a", a, cell.errors[0]), row("b", b, cell.errors[1])], notes.join("<br>"))}`;
      return isDetail ? squareDetail(context, sums, [a, b], number, numbers) : numbers;
    },
  };
}

// The colours of the errors end at a round number near this share of the sizes, and tell when there are larger ones.
const errorEnd = (sizes) => {
  const sorted = Float64Array.from(sizes).sort();
  const wanted = sorted[Math.round(HIGHEST_SHARE * (sorted.length - 1))] || 1;
  const step = 10 ** Math.floor(Math.log10(wanted)) / 2;
  return Number((Math.ceil(wanted / step) * step).toPrecision(4));
};

const ERROR_KINDS = { size: ["Average error", "RMSE"], direction: ["Too high or too low", "Bias, the mean of the errors with their sign"] };
const errorMenu = (kind, { unit }) => `<details class="menu"><summary class="choice" title="${ERROR_KINDS[kind][1]}">${ERROR_KINDS[kind][0]} (${unit})</summary><nav aria-label="Error">${Object.entries(ERROR_KINDS)
  .map(([value, [name]]) => `<button type="button" value="${value}" aria-pressed="${value === kind}">${name}</button>`).join("")}</nav></details>`;

// The errors of each model over a period in cells: their typical size, or on which side they are.
async function cellErrorsView(context) {
  const { state, variable, catalog, models, label, theme, period } = context;
  const { layer, lead, a, b, error: kind } = state;
  const names = [a, b].filter((name) => models.includes(name));
  const startCount = catalog.start_dates.length;
  const sums = await loadSums(context, { squared: names, error: kind === "size" ? [] : names });
  // The map does not wait for them.
  let instruments = null;
  loadInstruments(context).then((found) => { instruments = found; });
  const cells = {};
  for (const name of names) {
    cells[name] = madeOnce(sums.squared[name], `errors/${kind}/${period}`, () => cellErrors(sums.squared[name], sums.error[name], sums.counts[name], startCount, period));
    await nextTurn();
  }
  const values = names.flatMap((name) => cells[name].filter(Boolean).map((cell) => cell[kind]));
  const end = errorEnd(values.map(Math.abs));
  const scale = scaleOf(kind, variable, theme, kind === "size" ? [0, end] : [-end, end]);
  // The files have the size of the errors of the measurements, not their direction.
  const measurements = kind === "size" ? measurementsIn(context, names) : NO_MEASUREMENTS;
  const sea = (kind === "size" ? UNMEASURED_COLORS : SEA_COLORS)[theme];
  return {
    pictures: [a, b].map((name) => (cells[name]
      ? cellPicture(shortLabel(label, name), sea, cells[name], () => 1, (cell) => scale.colorOf(cell[kind]),
        measurements, ({ errors }, index) => scale.colorOf(errors[name][index]))
      : { name: shortLabel(label, name), message: stoppedText(context, [name]) })),
    legend: {
      title: errorMenu(kind, variable), scale, factor: variable.factor,
      isBeyond: [values.some((value) => value < scale.minimum), values.some((value) => value > scale.maximum)],
      get marks() { return squareMarks(measurements, squareMark(sea)); },
    },
    label: (longitude, latitude, isObservation, isDetail, degrees) => {
      const ofPoint = measurements.label(longitude, latitude, isObservation, isDetail, degrees);
      if (ofPoint !== null) return ofPoint;
      const number = cellNumber(longitude, latitude);
      const measured = names.filter((name) => cells[name][number]);
      if (!measured.length) return isDetail ? "" : rowsOf([], NOTHING_TEXT);
      const row = (name) => {
        const { size, direction } = cells[name][number];
        const texts = [["size", `average error ${numberText(size, variable)}`], ["direction", `bias ${biasText(direction, variable)}`]];
        return [name === a ? "a" : "b", label(name), texts.filter(([one]) => one === kind || (isDetail && one === "size")).map(([, text]) => text).join(", ")];
      };
      const numbers = rowsOf(measured.map(row), `${squareText(context, cells[measured[0]][number].observations, instruments?.inSquares[number])}, ${periodText(context)}`);
      return isDetail ? squareDetail(context, sums, measured, number, numbers) : numbers;
    },
  };
}

// The number of the observation at a position, or -1.
const SAME_DEGREES = 1e-6;
const indexAt = ({ longitude: longitudes, latitude: latitudes }, longitude, latitude) => longitudes
  .findIndex((value, index) => Math.abs(value - longitude) < SAME_DEGREES && Math.abs(latitudes[index] - latitude) < SAME_DEGREES);

const detailOf = (context, places, index, numbers) => `${CLOSE_BUTTON}
  <b>${instrumentText(places.instrument[index], places.platform[index])}</b><small>${timeText(context.state.start, places.time[index])}</small>${numbers}`;
const orderOnce = ({ latitude, errors }) => madeOnce(latitude, `order/${Object.keys(errors)}`, () => largestFirst(Object.values(errors)));
const placesOnce = (matchups, depth) => matchups && madeOnce(matchups.latitude, `places/${Object.keys(matchups.errors)}/${depth}`, () => placesOf(matchups, depth));
const profileOnce = (context, places, index) => madeOnce(places, `profile/${index}/${context.state.a}`, () => profileOf(context, places, index));

const hasMap = ({ models, variable, state: { layer } }, name) => hasMapOf(variable, layer, name) && (models.includes(name) || Boolean(REFERENCE_MAPS[name]));

/** The coarsest maps of the whole world in the colours of the state, one for each side, for another day or week. `open` reads a field. Null when a map is not there. */
export async function coarseMaps(context, open = openField) {
  const { state: { a, b, start, lead, layer, colors }, variable, theme } = context;
  const { colorOf } = scaleOf("field", variable, theme, colors.split(",").map(Number));
  const isShown = [a, b].map((name) => hasMap(context, name));
  const fields = await Promise.all([a, b].map((name, side) => isShown[side] && open(name, mapOf(variable, layer), start, lead)));
  if (fields.includes(null)) return null;
  const maps = fields.map((field) => field && drawnField(field, colorOf, pixelColor(EMPTY_COLORS[theme])));
  await Promise.all(maps.map((map) => map && map.load(Infinity, WORLD, () => {}, true)));
  return maps;
}

// Maps of the forecasts with the observations when the reader asks for them, or the errors of one forecast at the observations.
async function mapsView(context) {
  const { state, variable, models, label, theme, degreesPerPixel } = context;
  const { start, lead, a, b, layer } = state;
  const isErrors = !needsMaps(state.view);
  const isShown = (name) => !isErrors && hasMap(context, name);
  const map = isErrors ? {} : mapOf(variable, layer);
  const [first, second, fitted] = await Promise.all([
    ...[a, b].map((name) => (isShown(name) ? openField(name, map, start, lead) : null)), isErrors ? null : fieldEnds(context)]);
  const fields = { [a]: first, [b]: second };
  // Sea level has no common zero: each model and the satellites have their own.
  const isSeaLevel = Boolean(variable.hasOwnZero);
  const scale = scaleOf(isErrors ? "direction" : "field", variable, theme, isErrors ? [-variable.gap, variable.gap] : fitted.ends);
  const compared = [a, b].filter((name) => models.includes(name));
  const wantsObservations = isErrors ? compared.length > 0 : state.observations === "on" && Boolean(compared.length);
  let matchups = null;
  const loadObservations = async () => {
    if (wantsObservations) matchups = placesOnce(await loadMatchups(compared, variable.name, layer, start, lead), map.depth);
  };
  // The map value minus the error is the observation, from the zero of the map.
  const observed = (name, index, degrees) => (isSeaLevel
    ? fieldValue(fields[name], degrees, matchups.longitude[index], matchups.latitude[index]) - matchups.errors[name][index] : matchups.observation[index]);
  const tracks = isErrors ? TRACKS : TRACKS_ON_COLORS;
  const style = isSeaLevel ? tracks : POINTS;
  const pointsOf = (colorOf) => (degrees) => (matchups ? {
    longitude: matchups.longitude, latitude: matchups.latitude, order: orderOnce(matchups), ...style, ring: RING, diamonds: matchups.floatCount, isOnColors: !isErrors,
    colorOf: (index) => colorOf(index, degrees),
  } : null);
  if (isErrors) await loadObservations();
  const errorsOf = (name) => matchups?.errors[name] || [];
  const pictureOf = (name, field, colorOf, message) => {
    const drawn = field && drawnOnce(field, `${theme}/${scale.minimum}/${scale.maximum}`, () => drawnField(field, scale.colorOf, pixelColor(EMPTY_COLORS[theme])));
    return {
      name, message, images: drawn?.images, empty: EMPTY_COLORS[theme], points: pointsOf(colorOf),
      load: (degrees, box, onTile, isCoarse, isFirst, signal) => Promise.all([drawn?.load(degrees, box, onTile, isCoarse, signal), isFirst || loadObservations().then(onTile)]),
    };
  };
  const errorColor = (name) => (index) => (matchups.errors[name] ? scale.colorOf(matchups.errors[name][index]) : 0);
  // The satellites are on both maps at the same time, once each map has its values there.
  const isReady = (index, degrees) => !isSeaLevel || [a, b].every((name) => !fields[name] || !Number.isNaN(fieldValue(fields[name], degrees, matchups.longitude[index], matchups.latitude[index])));
  const forecastColor = (name) => (index, degrees) => (matchups.errors[name] && (fields[name] || !isSeaLevel) && isReady(index, degrees) ? scale.colorOf(observed(name, index, degrees)) : 0);
  const missingText = (name) => (fields[name] ? "" : stoppedText(context, [name]) || (isErrors ? "" : `No map of ${label(name)} ${hasMapOf(variable, layer, name) ? "for this date" : "at this depth yet"}.`));
  return {
    pictures: [a, b].map((name) => pictureOf(shortLabel(label, name), fields[name], (isErrors ? errorColor : forecastColor)(name), missingText(name))),
    legend: {
      title: isErrors ? `<span>too low</span><span><b>Error</b> (${variable.unit})</span><span>too high</span>` : `<span><b>${mapText(context)}</b> (${variable.unit})</span>`, scale, factor: variable.factor,
      isBeyond: fitted?.isBeyond || [1, -1].map((sign) => compared.some((name) => errorsOf(name).some((error) => sign * error < -variable.gap))),
      marks: [...(wantsObservations ? kindsOf(context) : []), ...(isErrors ? [] : [["patch", "No forecast", EMPTY_COLORS[theme]]])],
    },
    label: (longitude, latitude, isObservation, isDetail) => {
      const degrees = degreesPerPixel();
      const index = matchups && isObservation ? indexAt(matchups, longitude, latitude) : -1;
      if (isDetail && index < 0) return "";
      if (isDetail && index < matchups.floatCount) return profileOnce(context, matchups, index);
      const place = [longitude, latitude];
      const onMap = [first, second].map((field) => (field ? fieldValue(field, degrees, ...place) : NaN));
      const errors = [a, b].map((name) => (index < 0 ? NaN : matchups.errors[name]?.[index] ?? NaN));
      // All numbers come from the observation when there is one. Sea level has no common zero with it, so only the errors show there.
      const isObserved = index >= 0 && !isSeaLevel;
      const forecast = isScored(variable) ? forecastAt : (observed, error) => observed + error;
      const values = [a, b].map((name, side) => (isObserved && matchups.errors[name] ? forecast(matchups.observation[index], errors[side], variable) : onMap[side] ?? NaN));
      const rows = (isErrors ? compared : [a, b]).map((name) => [name, name === a ? 0 : 1]).map(([name, side]) => [name === a ? "a" : "b", label(name), [
        isSeaLevel && index >= 0 ? "" : numberText(values[side], variable),
        Number.isNaN(errors[side]) || !isScored(variable) ? "" : biasText(errors[side], variable),
        isObserved && !matchups.errors[name] ? "on the map" : "",
      ].filter(Boolean).join(", ")]).filter(([, , text]) => text);
      if (index < 0 && values.every(Number.isNaN)) return "";
      const observation = isObserved ? [["dot", map.depth ? `Measured at ${Math.round(matchups.depth[index])}\u00a0m` : "Measured at sea", numberText(matchups.observation[index], variable)]] : [];
      const numbers = rowsOf([...observation, ...rows]);
      return isDetail ? detailOf(context, matchups, index, numbers) : numbers;
    },
  };
}

/** The view of the state. The errors of one forecast are at the observations, those of a period in cells. */
export function viewOf(context) {
  const { state: { view, from, to } } = context;
  if (view === "closer") return closerView(context);
  return view === "errors" && from !== to ? cellErrorsView(context) : mapsView(context);
}
