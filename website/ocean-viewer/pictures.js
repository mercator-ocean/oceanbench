// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// One function for each view. It returns `{ pictures, legend, label }`: `pictures` are those of maps.js, `legend` is that of legend.js, and `label(longitude, latitude, isObservation, isDetail)` is the content of the label at a
// position, which is exactly that of an observation or not. An observation also has a label with all its details.
// `context` is `{ state, variable, catalog, area, seen, models, label, theme, degreesPerPixel }`, `models` those with the chosen lead day
// and `seen` the boxes that the colours of the forecasts have to fit.

import { comparedModels, drawnField, fieldValue, loadInstruments, loadMatchups, loadMeasurements, loadSums, nextTurn, openField, valuesInside } from "./data.js";
import { placesOf, profileOf } from "./floats.js";
import { EMPTY_COLORS, SEA_COLORS, fewPattern, imageOf, modelTints, pixelColor, scaleOf } from "./scales.js";
import { MINIMUM_OBSERVATIONS, NEEDED_WEEKS, cellErrors, certainShares, closerBy, isTooFew, largestFirst, periodSums, sharedSums, sumsIn } from "./statistics.js";
import { canShow, needsMaps } from "./state.js";
import { curveOf, weekErrors } from "./time.js";
import { biasText, dayText, fewText, forecastAt, kindsOf, instrumentText, numberText, observationsText, periodText, sourcesText, timeText, variableText } from "./texts.js";
import { CELL_COLUMNS, CELL_ROWS, REFERENCE_MAPS, WORLD, cellBox, cellNumber, cellsInBox, hasYear, isInArea } from "./variables.js";

// Satellites measure along lines, so their points are small and close.
const [POINTS, TRACKS] = [{ width: 11, spacing: 4 }, { width: 6, spacing: 4, isTrack: true }];
const TRACKS_ON_COLORS = { ...TRACKS, spacing: 14 };
const RING = pixelColor("#1f2529");
// From this size on, a square of 5 degrees shows its measurements.
const LARGE_SQUARE_PIXELS = 150;
// The closest look at squares with their measurements, and at flat ones, of which several stay on the screen.
const [MEASURED_CLOSEST_ZOOM, FLAT_CLOSEST_ZOOM] = [7, 5.4];
const SQUARE_CURVE_WIDTH = 270;
// The forecasts have colours for this share of the values on the screen, and for no fewer values than `SMALLEST_SAMPLE`.
const [LOWEST_SHARE, HIGHEST_SHARE, SMALLEST_SAMPLE] = [0.02, 0.98, 10];

const NOTHING_TEXT = "Nothing measured here";
const fewHereText = (observations) => (observations ? `Only ${observationsText(observations)} here` : NOTHING_TEXT);

// The observations in a square, with their instruments when the page has these.
const squareText = (context, observations, instruments) => `${observationsText(observations)}${sourcesText(instruments, context)}`;

const shortLabel = (label, name) => label(name).split(" (")[0];

// The content of a label: `[mark, name, value]` rows and a note below. A row without a mark keeps its place.
function rowsOf(rows, note = "") {
  const lines = rows.map(([mark, name, value]) => `<tr><th><i class="mark ${mark}"></i>${name}</th><td>${value}</td></tr>`);
  return `${lines.length ? `<table>${lines.join("")}</table>` : ""}${note ? `<small>${note}</small>` : ""}`;
}

// The cells of 5 degrees. Those with few observations have no colour, only the dots below. Those without any have the colour of the sea.
const cellPicture = (name, theme, countOf, colorOfCell, measurements = { closestZoom: FLAT_CLOSEST_ZOOM }) => {
  const nothing = pixelColor(SEA_COLORS[theme]);
  const colorOf = (number) => {
    const observations = countOf(number);
    if (!observations) return nothing;
    return observations < MINIMUM_OBSERVATIONS ? 0 : colorOfCell(number);
  };
  const image = imageOf(CELL_ROWS, CELL_COLUMNS, colorOf);
  return { name, images: () => [{ image, box: WORLD }], empty: fewPattern, isCells: true, ...measurements };
};

// The measurements inside the squares, once these are large. `pictureOf(colorOf)` is the part of them in a picture, with `colorOf(measurements, index)`,
// and `label` tells the errors of the one at a position. Satellites have far too many to load for a year, so there the look stops at the squares.
function measurementsIn(context, names) {
  const { state: { a, lead }, catalog: { start_dates: starts }, variable, label } = context;
  if (variable.hasOwnZero) return { pictureOf: () => undefined };
  const isLarge = (degreesPerPixel) => 5 / degreesPerPixel >= LARGE_SQUARE_PIXELS;
  let shown = null;
  const loadIn = async (box, onLoad) => {
    const cells = cellsInBox(box);
    if (cells.every((cell) => shown?.cells.has(cell))) return;
    const measurements = await loadMeasurements(context, names, cells);
    shown = { ...measurements, cells: new Set(cells) };
    onLoad();
  };
  return {
    pictureOf: (colorOf) => ({
      closestZoom: MEASURED_CLOSEST_ZOOM,
      load: (degrees, box, onLoad, isCoarse) => (isLarge(degrees) && !isCoarse ? loadIn(box, onLoad) : null),
      points: (degrees) => (shown && isLarge(degrees) ? { ...shown, ...POINTS, ring: RING, diamonds: 0, colorOf: (index) => colorOf(shown, index) } : null),
    }),
    label: (longitude, latitude) => {
      const index = shown ? indexAt(shown, longitude, latitude) : -1;
      if (index < 0) return "";
      const rows = names.map((name) => [name === a ? "a" : "b", label(name), `error ${numberText(shown.errors[name][index], variable)}`]);
      return rowsOf(rows, `${observationsText(shown.count[index])}, ${dayText(starts[shown.start[index]], lead)}`);
    },
  };
}
const cellMarks = (theme) => [["patch few", "Few observations"], ["patch", "None", SEA_COLORS[theme]]];

const CLOSE_BUTTON = '<button type="button" class="close" aria-label="Close">×</button>';
// The detail of a square: its numbers, the curve of its weeks, and the way to the forecasts of the named area around it.
function squareDetail({ state, catalog: { areas, start_dates: starts } }, sums, names, number, numbers) {
  const [west, south] = cellBox(number);
  const [name, { label }] = Object.entries(areas).find(([, area]) => isInArea(area, west + 1, south + 1));
  const series = weekErrors(sumsIn(sums, starts.length, [number]), names).map((errors, index) => ({ mark: names[index] === state.a ? "a" : "b", errors }));
  const forecasts = canShow({ ...state, view: "forecasts" }) ? `<button type="button" value="${name}">Forecasts, ${label}</button>` : "";
  return `${CLOSE_BUTTON}<b>Square of 5 degrees</b>${numbers}<div class="chart">${curveOf({ series, starts, width: SQUARE_CURVE_WIDTH })}</div>${forecasts}`;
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
  const fieldsOf = async (lead) => (await Promise.all([state.a, state.b].map((name) => openField(name, variable.mapName, state.start, lead)))).filter(Boolean);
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
const comparedSquares = ({ state: { a, b }, catalog, period }, { counts, squared }, instruments) =>
  madeOnce(squared[a], `closer/${b}/${period}`, () => comparedModels({ counts, squared }, catalog.start_dates.length, period, instruments));

// A share in words. One that is not zero is never written as zero, nor the rest as all.
function shareText(share) {
  if (share > 0 && share < 0.01) return "under 1 %";
  return share < 1 && share > 0.99 ? "over 99 %" : `${Math.round(100 * share)} %`;
}

// The parts of the squares where each model is closer for certain and where neither is, as a bar in the colours of the map.
function certaintyBar({ label, state: { a, b } }, [first, second]) {
  if (Number.isNaN(first)) return "";
  const [left, right, rest] = [first, second, 1 - first - second].map(shareText);
  return `<div class="shares" title="Of the squares with enough measurements: ${label(a)} is closer in ${left}, ${label(b)} in ${right}, not certain in ${rest}">
    <i class="a" style="width:${100 * first}%"></i><i class="b" style="width:${100 * second}%"></i></div>
    <div class="title"><span>${left}</span><button type="button" class="word" popovertarget="help">certain squares</button><span>${right}</span></div>`;
}

// The lines around the squares where the same model is closer for certain.
function certainLines(cells) {
  const sideOf = (row, column) => {
    const cell = cells[row * CELL_COLUMNS + ((column + CELL_COLUMNS) % CELL_COLUMNS)];
    return row >= 0 && row < CELL_ROWS && cell?.certain ? Math.sign(cell.difference) : 0;
  };
  return cells.flatMap((cell, number) => {
    const [row, column] = [Math.floor(number / CELL_COLUMNS), number % CELL_COLUMNS];
    const side = sideOf(row, column);
    if (!side) return [];
    const [west, south, east, north] = cellBox(number);
    return [[row - 1, column, [west, south], [east, south]], [row + 1, column, [west, north], [east, north]],
      [row, column - 1, [west, south], [west, north]], [row, column + 1, [east, south], [east, north]]]
      .filter(([nextRow, nextColumn]) => sideOf(nextRow, nextColumn) !== side)
      .map(([, , ...line]) => line);
  });
}

async function closerView(context) {
  const { state, variable, catalog, models, label, theme, period, area } = context;
  const { layer, lead, a, b } = state;
  const [scale, tints] = [scaleOf("closer", variable, theme), modelTints(theme)];
  const common = {
    legend: {
      title: `<b>${shortLabel(label, a)}</b><span>error smaller by&nbsp;%</span><b>${shortLabel(label, b)}</b>`, scale, textOf: (share) => Math.abs(100 * share),
      marks: cellMarks(theme),
    },
  };
  if (![a, b].every((name) => models.includes(name))) return { ...common, pictures: [{ name: "", message: stoppedText(context, [a, b]) }], label: () => "" };
  const [sums, instruments] = await Promise.all([loadSums(context, { squared: [a, b] }), loadInstruments(context)]);
  const inSquares = instruments && instruments.inSquares;
  const cells = await comparedSquares(context, sums, inSquares);
  await nextTurn();
  const counts = periodSums(sharedSums(sums).counts[a], catalog.start_dates.length, period);
  const measurements = measurementsIn(context, [a, b]);
  // A period too short for the test shows the plain difference everywhere.
  const isTested = period[1] - period[0] + 1 >= NEEDED_WEEKS;
  return {
    legend: { ...common.legend, below: isTested ? certaintyBar(context, certainShares(cells, area.cells)) : "" },
    pictures: [{
      lines: certainLines(cells),
      ...cellPicture("", theme, (number) => counts[number], (number) => {
        const { difference, certain } = cells[number];
        return certain || !isTested ? scale.colorOf(difference) : tints[Number(difference > 0)];
      }, measurements.pictureOf(({ errors }, index) => scale.colorOf(closerBy(errors[a][index] ** 2, errors[b][index] ** 2)))),
    }],
    label: (longitude, latitude, isObservation, isDetail) => {
      if (isObservation && !isDetail) return measurements.label(longitude, latitude);
      const number = cellNumber(longitude, latitude);
      const cell = cells[number];
      if (!cell) return isDetail ? "" : rowsOf([], fewHereText(counts[number]));
      const row = (mark, name, error) => [mark, label(name), numberText(error, variable)];
      const from = inSquares && inSquares[number];
      const reason = (isTooFew(from) && "instruments") || (cell.weeks < NEEDED_WEEKS && "weeks");
      const unsure = fewText({ ...cell, reason }) || "Not certain";
      const verdict = cell.certain ? `${label(cell.difference < 0 ? a : b)} is closer` : unsure;
      const numbers = rowsOf([row("a", a, cell.errors[0]), row("b", b, cell.errors[1])], `${verdict}. ${squareText(context, counts[number], from)}, ${periodText(context)}.`);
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
const lowHigh = (name, { unit }) => `<span>too low</span><span><b>${name}</b> (${unit})</span><span>too high</span>`;
const errorChoice = (chosen) => `<div class="choices switch">${[["size", "Size"], ["direction", "Too high or low"]]
  .map(([value, text]) => `<label><input type="radio" name="error" value="${value}"${value === chosen ? " checked" : ""}><span>${text}</span></label>`).join("")}</div>`;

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
  const values = names.flatMap((name) => cells[name].filter((cell) => cell?.observations >= MINIMUM_OBSERVATIONS).map((cell) => cell[kind]));
  const end = errorEnd(values.map(Math.abs));
  const scale = scaleOf(kind, variable, theme, kind === "size" ? [0, end] : [-end, end]);
  // The files have the size of the errors of the measurements, not their direction.
  const measurements = kind === "size" ? measurementsIn(context, names) : null;
  return {
    pictures: [a, b].map((name) => (cells[name]
      ? cellPicture(shortLabel(label, name), theme, (number) => cells[name][number]?.observations, (number) => scale.colorOf(cells[name][number][kind]),
        measurements?.pictureOf(({ errors }, index) => scale.colorOf(errors[name][index])))
      : { name: shortLabel(label, name), message: stoppedText(context, [name]) })),
    legend: {
      title: kind === "size" ? `<span title="RMSE"><b>Average error</b> (${variable.unit})</span>` : lowHigh("Bias", variable), scale, choices: errorChoice(kind),
      isBeyond: [values.some((value) => value < scale.minimum), values.some((value) => value > scale.maximum)], marks: cellMarks(theme),
    },
    label: (longitude, latitude, isObservation, isDetail) => {
      if (isObservation && !isDetail) return measurements.label(longitude, latitude);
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
const placesOnce = (matchups) => matchups && madeOnce(matchups.latitude, `places/${Object.keys(matchups.errors)}`, () => placesOf(matchups));
const profileOnce = (context, places, index) => madeOnce(places, `profile/${index}/${context.state.a}`, () => profileOf(context, places, index));

// Maps of the forecasts with the observations when the reader asks for them, or the errors of one forecast at the observations.
async function mapsView(context) {
  const { state, variable, models, label, theme, degreesPerPixel } = context;
  const { start, lead, a, b, layer } = state;
  const isErrors = !needsMaps(state.view);
  const isShown = (name) => !isErrors && (models.includes(name) || REFERENCE_MAPS[name]);
  const [first, second, fitted] = await Promise.all([
    ...[a, b].map((name) => (isShown(name) ? openField(name, variable.mapName, start, lead) : null)), isErrors ? null : fieldEnds(context)]);
  const fields = { [a]: first, [b]: second };
  // Sea level has no common zero: each model and the satellites have their own.
  const isSeaLevel = Boolean(variable.hasOwnZero);
  const scale = scaleOf(isErrors ? "direction" : "field", variable, theme, isErrors ? [-variable.gap, variable.gap] : fitted.ends);
  const compared = [a, b].filter((name) => models.includes(name));
  const wantsObservations = isErrors ? compared.length > 0 : state.observations === "on" && Boolean(compared.length);
  let matchups = null;
  const loadObservations = async () => {
    if (wantsObservations) matchups = placesOnce(await loadMatchups(compared, variable.name, layer, start, lead));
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
      load: (degrees, box, onTile, isCoarse, isFirst) => Promise.all([drawn?.load(degrees, box, onTile, isCoarse), isFirst || loadObservations().then(onTile)]),
    };
  };
  const errorColor = (name) => (index) => (matchups.errors[name] ? scale.colorOf(matchups.errors[name][index]) : 0);
  // The satellites are on both maps at the same time, once each map has its values there.
  const isReady = (index, degrees) => !isSeaLevel || [a, b].every((name) => !fields[name] || !Number.isNaN(fieldValue(fields[name], degrees, matchups.longitude[index], matchups.latitude[index])));
  const forecastColor = (name) => (index, degrees) => (matchups.errors[name] && (fields[name] || !isSeaLevel) && isReady(index, degrees) ? scale.colorOf(observed(name, index, degrees)) : 0);
  const missingText = (name) => (fields[name] ? "" : stoppedText(context, [name]) || (isErrors ? "" : `No map of ${label(name)} for this date.`));
  return {
    pictures: [a, b].map((name) => pictureOf(shortLabel(label, name), fields[name], (isErrors ? errorColor : forecastColor)(name), missingText(name))),
    legend: {
      title: isErrors ? lowHigh("Error", variable) : `<span><b>${variableText(context)}</b> (${variable.unit})</span>`, scale,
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
      // All numbers come from the observation when there is one. Sea level has no common zero with it, so its numbers come from the map.
      const isObserved = index >= 0 && !isSeaLevel;
      const values = [a, b].map((name, side) => (isObserved && matchups.errors[name] ? forecastAt(matchups.observation[index], errors[side]) : onMap[side] ?? NaN));
      const rows = (isErrors ? compared : [a, b]).map((name) => [name, name === a ? 0 : 1]).map(([name, side]) => [name === a ? "a" : "b", label(name), [
        isErrors && isSeaLevel ? "" : numberText(values[side], variable),
        Number.isNaN(errors[side]) ? "" : biasText(errors[side], variable),
        isObserved && !matchups.errors[name] ? "on the map" : "",
      ].filter(Boolean).join(", ")]);
      if (index < 0 && values.every(Number.isNaN)) return "";
      const observation = isObserved ? [["dot", "Measured at sea", numberText(matchups.observation[index], variable)]] : [];
      const numbers = rowsOf([...observation, ...rows]);
      return isDetail ? detailOf(context, matchups, index, numbers) : numbers;
    },
  };
}

/** The view of the state. The errors of one forecast are at the observations, those of a period in cells. */
export function viewOf(context) {
  const { state: { view, from, to }, variable } = context;
  if (view === "closer") return closerView(context);
  return view === "errors" && from !== to && hasYear(variable) ? cellErrorsView(context) : mapsView(context);
}
