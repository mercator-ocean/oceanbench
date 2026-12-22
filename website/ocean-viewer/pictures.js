// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// One function for each view. It returns `{ pictures, scale, label }`: `pictures` are those of maps.js, `scale` is the legend, and `label(longitude, latitude, isPinned)` is the content of the label at a
// position. `nearest(longitude, latitude)` is the position of the observation there, if there is one.
// `context` is `{ state, variable, catalog, area, models, label, theme, degreesPerPixel }`, `models` those with the chosen lead day.

import { differenceField, drawnField, fieldValue, loadCoarsest, loadMatchups, loadSums, openField, valuesInside } from "./data.js";
import { placesOf, profileOf } from "./floats.js";
import { CLOSER_LIMIT, FEW_DOTS, LAND_COLORS, MODEL_COLORS, UNCERTAIN, imageOf, pixelColor, scaleOf } from "./scales.js";
import { MINIMUM_OBSERVATIONS, compareModels, periodSums, total } from "./statistics.js";
import { biasText, differenceOf, forecastAt, forecastText, instrumentText, numberText, observationsText, periodText, timeText } from "./texts.js";
import { REFERENCE_MAPS, cellNumber, isInArea } from "./variables.js";

const WORLD = [-180, -90, 180, 90];
const [CELL_ROWS, CELL_COLUMNS] = [36, 72];
const [SMALLEST_POINT, RINGED_POINT, LARGEST_POINT] = [6, 9, 14];
const FEW_OBSERVATIONS = 5000;
const REGION_DEGREES = 0.12;
const NEAR_PIXELS = 9;
const SQUARE_PIXELS = 4;
const SMALLEST_SQUARE = 0.25;
const RING = pixelColor("#1f2529");
const SMALLEST_DIFFERENCES = 10;
// A cell is drawn with this many pixels a side, so that dots have room in it, one for each square of `DOT_STEP` pixels.
const [CELL_PIXELS, DOT_STEP] = [10, 5];
// The forecasts of an area have colours for this share of its values, and for no fewer values than `SMALLEST_SAMPLE`.
const [LOWEST_SHARE, HIGHEST_SHARE, SMALLEST_SAMPLE] = [0.02, 0.98, 10];

const FEW = ["", "few observations"];
const FEW_TEXT = `Fewer than ${MINIMUM_OBSERVATIONS} observations here`;

const orMore = (words, { maximum }, { unit }) => words.map((text) => `${text}<br>${maximum} ${unit} or more`);
const lowHighEnds = (...scale) => orMore(["Too low", "Too high"], ...scale);
const shortLabel = (label, name) => label(name).split(" (")[0];

// The content of a label: `[mark, name, value]` rows and a note below. A row without a mark keeps its place.
function rowsOf(rows, note = "") {
  const lines = rows.map(([mark, name, value]) => `<tr><th><i class="mark ${mark}"></i>${name}</th><td>${value}</td></tr>`);
  return `${lines.length ? `<table>${lines.join("")}</table>` : ""}${note ? `<small>${note}</small>` : ""}`;
}

// Cells without a colour, those with few observations, have dots.
const cellPicture = (name, colorOfCell) => {
  const colors = Array.from({ length: CELL_ROWS * CELL_COLUMNS }, (_, cell) => colorOfCell(cell));
  const dot = pixelColor(FEW_DOTS);
  const columns = CELL_COLUMNS * CELL_PIXELS;
  const image = imageOf(CELL_ROWS * CELL_PIXELS, columns, (pixel) => {
    const [row, column] = [Math.floor(pixel / columns), pixel % columns];
    const color = colors[Math.floor(row / CELL_PIXELS) * CELL_COLUMNS + Math.floor(column / CELL_PIXELS)];
    return color || ([row, column].every((place) => place % DOT_STEP === 2) ? dot : 0);
  });
  return { name, images: () => [{ image, box: WORLD }] };
};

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

// The ends of the colours of the forecasts in an area. They come from both models on the first day of the week, which every
// model has, so that the colours stay the same on all days.
async function fieldEnds({ state, variable, area }) {
  if (state.area === "whole-ocean") return variable.field;
  const fieldsOf = async (lead) => (await Promise.all([state.a, state.b].map((name) => openField(name, variable.mapName, state.start, lead)))).filter(Boolean);
  const [fields, chosen] = await Promise.all([1, state.lead].map(fieldsOf));
  if (!fields.length) return variable.field;
  return madeOnce(fields[0], `ends/${state.b}/${state.area}`, async () => {
    // The chosen day is asked for too, to be there as soon as its colours are known.
    chosen.forEach((field) => loadCoarsest(field, area.boxes).catch(() => {}));
    const values = (await Promise.all(fields.map((field) => valuesInside(field, area.boxes, (...position) => isInArea(area, ...position))))).flat();
    const sorted = Float64Array.from(values).sort();
    const [low, high] = [LOWEST_SHARE, HIGHEST_SHARE].map((share) => sorted[Math.round(share * (sorted.length - 1))]);
    if (sorted.length < SMALLEST_SAMPLE || low === high) return variable.field;
    const limit = Math.max(Math.abs(low), Math.abs(high));
    const [from, to] = variable.fieldColors === "signed" ? [-limit, limit] : [low, high];
    const step = 10 ** Math.floor(Math.log10(to - from)) / 5;
    return [Math.floor(from / step), Math.ceil(to / step)].map((steps) => Number((steps * step).toPrecision(4)));
  });
}

// The coloured tiles of a field, for its last colours only.
const drawings = new WeakMap();
function drawnOnce(field, key, make) {
  if (drawings.get(field)?.key !== key) drawings.set(field, { key, drawn: make() });
  return drawings.get(field).drawn;
}

/** The comparison of the chosen models in each square, from the sums of the chosen lead day. */
export const comparedSquares = ({ state: { a, b }, catalog, period }, { count, squared }) =>
  madeOnce(squared[a], `closer/${b}/${period}`, () => compareModels(squared[a], squared[b], count, catalog.start_dates.length, period));

async function closerView(context) {
  const { state, variable, catalog, models, label, theme, period } = context;
  const { layer, lead, a, b } = state;
  const scale = scaleOf("closer", variable, theme);
  const common = {
    scale: {
      name: `Smaller error, strongest colour from ${CLOSER_LIMIT * 100} %`, gradient: scale.gradient,
      ends: [label(a), label(b)], patches: [[UNCERTAIN[theme], "not certain"], FEW],
    },
  };
  if (![a, b].every((name) => models.includes(name))) return { ...common, pictures: [{ name: "", message: stoppedText(context, [a, b]) }], label: () => "" };
  const startCount = catalog.start_dates.length;
  const { count, squared } = await loadSums(variable.name, layer, lead, { squared: [a, b] });
  const cells = comparedSquares(context, { count, squared });
  const uncertain = pixelColor(UNCERTAIN[theme]);
  return {
    ...common,
    pictures: [{
      ...cellPicture("", (number) => {
        const cell = cells[number];
        return cell ? (cell.certain ? scale.colorOf(cell.difference) : uncertain) : 0;
      }),
      message: cells.some((cell) => cell?.certain) ? "" : "No single square is certain.",
    }],
    label: (longitude, latitude) => {
      const number = cellNumber(longitude, latitude);
      const cell = cells[number];
      if (!cell) return rowsOf([], FEW_TEXT);
      const sum = (table) => total(periodSums(table, startCount, [number], period));
      const observations = sum(count);
      const row = (mark, name) => [mark, label(name), numberText(Math.sqrt(sum(squared[name]) / observations), variable)];
      const verdict = cell.certain ? `${label(cell.difference < 0 ? a : b)} is closer` : "Not certain";
      return rowsOf([row("a", a), row("b", b)], `${verdict}. ${observationsText(observations)}, ${periodText(context)}.`);
    },
  };
}

// Gives the sum of a square over the period on the chosen lead day. The file of the whole year holds all lead days, so Play is fast there.
async function sumsOfPeriod({ state: { layer, lead }, variable, catalog, period }, names) {
  const startCount = catalog.start_dates.length;
  const isWholeYear = period[0] === 0 && period[1] === startCount - 1;
  const tables = await loadSums(variable.name, layer, isWholeYear ? "year" : lead, { squared: names, error: names });
  const { lead_days: leadDays } = catalog.layers[variable.name][layer];
  const at = isWholeYear
    ? (table, cell) => table[cell * leadDays.length + leadDays.indexOf(lead)]
    : (table, cell) => total(periodSums(table, startCount, [cell], period));
  return { ...tables, at };
}

async function yearErrorsView(context) {
  const { state, variable, models, label, theme } = context;
  const { a, b } = state;
  const known = [a, b].filter((name) => models.includes(name));
  const { count, squared, error, at } = await sumsOfPeriod(context, known);
  const isEmpty = (cell) => at(count, cell) < MINIMUM_OBSERVATIONS;
  const errorOf = (name, cell) => Math.sqrt(at(squared[name], cell) / at(count, cell));
  const biasOf = (name, cell) => at(error[name], cell) / at(count, cell);
  const isSize = state.errors === "size";
  const scale = scaleOf(isSize ? "error" : "bias", variable, theme);
  const valueOf = isSize ? errorOf : biasOf;
  return {
    pictures: [a, b].map((name) => (known.includes(name)
      ? cellPicture(label(name), (cell) => (isEmpty(cell) ? 0 : scale.colorOf(valueOf(name, cell))))
      : { name: label(name), message: stoppedText(context, [name]) })),
    scale: {
      name: isSize ? "Error (RMSE)" : "Average of forecast minus observation", gradient: scale.gradient, patches: [FEW],
      ends: isSize ? ["0", `${scale.maximum} ${variable.unit} or more`] : lowHighEnds(scale, variable),
    },
    label: (longitude, latitude) => {
      const cell = cellNumber(longitude, latitude);
      if (isEmpty(cell)) return rowsOf([], FEW_TEXT);
      const row = (name) => [name === a ? "a" : "b", label(name), isSize ? numberText(errorOf(name, cell), variable) : biasText(biasOf(name, cell), variable)];
      return rowsOf(known.map(row), `${observationsText(at(count, cell))}, ${periodText(context)}.`);
    },
  };
}

// The number of the observation under the pointer, or -1.
function nearestTo({ longitude: longitudes, latitude: latitudes }, longitude, latitude, degreesPerPixel, count = longitudes.length) {
  let best = -1;
  let smallest = (NEAR_PIXELS * degreesPerPixel) ** 2;
  for (let index = 0; index < count; index += 1) {
    const distance = (longitudes[index] - longitude) ** 2 + (latitudes[index] - latitude) ** 2;
    if (distance <= smallest) {
      best = index;
      smallest = distance;
    }
  }
  return best;
}

const sourceText = (places, index) => instrumentText(places.instrument[index], places.platform[index]);
const placesOnce = (matchups) => matchups && madeOnce(matchups.latitude, `places/${Object.keys(matchups.errors)}`, () => placesOf(matchups));
const profileOnce = (context, places, index) => madeOnce(places, `profile/${index}/${context.state.a}`, () => profileOf(context, places, index));
const positionOf = (places, index) => (index < 0 ? null : [places.longitude[index], places.latitude[index]]);
const PROFILE_HINT = "Click for its profile.";

// Maps of the forecasts, or of their difference, with the observations when the reader asks for them.
async function mapsView(context) {
  const { state, variable, models, label, theme, degreesPerPixel } = context;
  const { start, lead, a, b, layer } = state;
  const isDifference = state.view === "difference";
  const isShown = (name) => models.includes(name) || REFERENCE_MAPS[name];
  const [first, second, ends] = await Promise.all([
    ...[a, b].map((name) => (isShown(name) ? openField(name, variable.mapName, start, lead) : null)), isDifference ? null : fieldEnds(context)]);
  const fields = { [a]: first, [b]: second };
  // Sea level has no common zero: each model and the satellites have their own.
  const isSeaLevel = variable.name.startsWith("sea_surface");
  const difference = isDifference && first && second
    ? await madeOnce(first, second, () => differenceField(first, second, SMALLEST_DIFFERENCES * variable.gap, isSeaLevel)) : null;
  const scale = scaleOf(isDifference ? "points" : "field", variable, theme, ends || undefined);
  const compared = [a, b].filter((name) => models.includes(name));
  const wantsObservations = state.observations === "on" && compared.length === (isDifference ? 2 : compared.length || 1);
  let matchups = null;
  const loadObservations = async () => {
    if (wantsObservations) matchups = placesOnce(await loadMatchups(compared, variable.name, layer, start, lead));
  };
  // The map value minus the error is the observation, from the zero of the map.
  const observed = (name, index, degrees) => (isSeaLevel
    ? fieldValue(fields[name], degrees, matchups.longitude[index], matchups.latitude[index]) - matchups.errors[name][index] : matchups.observation[index]);
  const [closerA, closerB] = MODEL_COLORS[theme].map(pixelColor);
  const closerColor = (index) => (Math.abs(matchups.errors[a][index]) < Math.abs(matchups.errors[b][index]) ? closerA : closerB);
  const pointsOf = (colorOf) => (degrees) => (matchups ? {
    longitude: matchups.longitude, latitude: matchups.latitude, width: 8, spacing: 24, ring: RING, diamonds: matchups.floatCount, colorOf: (index) => colorOf(index, degrees),
  } : null);
  const pictureOf = (name, field, colorOf, message) => {
    const drawn = field && drawnOnce(field, `${theme}/${scale.minimum}/${scale.maximum}`, () => drawnField(field, scale.colorOf, pixelColor(LAND_COLORS[theme])));
    return {
      name, message: field ? "" : message, coversLand: true, images: drawn?.images, points: pointsOf(colorOf),
      load: (degrees, box, onTile, isCoarse) => Promise.all([drawn?.load(degrees, box, onTile, isCoarse), isCoarse || loadObservations()]),
    };
  };
  const forecastColor = (name) => (index, degrees) => (matchups.errors[name] && (fields[name] || !isSeaLevel) ? scale.colorOf(observed(name, index, degrees)) : 0);
  const missingText = (name) => (fields[name] ? "" : stoppedText(context, [name]) || `No map of ${label(name)} for this date.`);
  const [shortA, shortB] = [a, b].map((name) => shortLabel(label, name));
  const closerPatches = wantsObservations ? [a, b].map((name, index) => [MODEL_COLORS[theme][index], `${label(name)} closer`]) : [];
  return {
    canShowObservations: compared.length === 2 || (!isDifference && compared.length === 1),
    pictures: isDifference ? [pictureOf("", difference, closerColor, [a, b].map(missingText).join(" ").trim())]
      : [a, b].map((name) => pictureOf(shortLabel(label, name), fields[name], forecastColor(name), missingText(name))),
    scale: {
      name: isDifference ? `${shortA} minus ${shortB}` : variable.label, gradient: scale.gradient,
      ends: isDifference ? orMore(variable.lessMore.map((word) => `${shortA} ${word}`), scale, variable)
        : [scale.minimum, scale.maximum].map((end) => `${end} ${variable.unit}`),
      patches: isDifference ? closerPatches : [],
    },
    nearest: (...position) => matchups && positionOf(matchups, nearestTo(matchups, ...position, degreesPerPixel())),
    label: (longitude, latitude, isPinned) => {
      const degrees = degreesPerPixel();
      const index = matchups ? nearestTo(matchups, longitude, latitude, degrees) : -1;
      const isFloat = index >= 0 && index < matchups.floatCount;
      if (isFloat && isPinned) return profileOnce(context, matchups, index);
      const place = index < 0 ? [longitude, latitude] : [matchups.longitude[index], matchups.latitude[index]];
      const onMap = difference ? difference.valuesAt(degrees, ...place) : [first, second].map((field) => (field ? fieldValue(field, degrees, ...place) : NaN));
      const errors = [a, b].map((name) => (index < 0 ? NaN : matchups.errors[name]?.[index] ?? NaN));
      // All numbers come from the observation when there is one. Sea level has no common zero with it, so its numbers come from the map.
      const isObserved = index >= 0 && !isSeaLevel;
      const values = [a, b].map((name, side) => (isObserved && matchups.errors[name] ? forecastAt(matchups.observation[index], errors[side], variable) : onMap[side] ?? NaN));
      const rows = [a, b].map((name, side) => [name === a ? "a" : "b", label(name), [
        numberText(values[side], variable),
        Number.isNaN(errors[side]) ? "" : biasText(errors[side], variable),
        isObserved && !matchups.errors[name] ? "on the map" : "",
      ].filter(Boolean).join(", ")]);
      if (index < 0 && values.every(Number.isNaN)) return "";
      const gapRow = isDifference ? [["", "Difference", numberText(differenceOf(values, difference?.removed, variable), variable)]] : [];
      const observation = index < 0 ? [] : [["dot", "Observed", isSeaLevel ? sourceText(matchups, index) : numberText(matchups.observation[index], variable)]];
      return rowsOf([...rows, ...gapRow, ...observation], [
        index >= 0 && !isSeaLevel ? sourceText(matchups, index) : "",
        isFloat ? PROFILE_HINT : "",
        difference?.removed ? `Without the average difference of ${numberText(Math.abs(difference.removed), variable)}` : "",
      ].filter(Boolean).join(". "));
    },
  };
}

// Sums of the errors in squares of the world, kept for each size in degrees.
function squareSums({ longitude, latitude, errors }, size) {
  const [rows, columns] = [180 / size, 360 / size];
  const place = (east, north) => Math.min(rows - 1, Math.floor((north + 90) / size)) * columns + Math.min(columns - 1, Math.floor((east + 180) / size));
  const models = Object.fromEntries(Object.entries(errors).filter(([, values]) => values).map(([name, values]) => {
    const [sums, counts] = [new Float32Array(rows * columns), new Uint16Array(rows * columns)];
    for (let index = 0; index < values.length; index += 1) {
      if (Number.isNaN(values[index])) continue;
      const square = place(longitude[index], latitude[index]);
      sums[square] += values[index];
      counts[square] += 1;
    }
    return [name, { sums, counts }];
  }));
  return { rows, columns, place, models };
}

// The size of the squares divides the world. It is 0 when the single observations have room.
function squareSize(degreesPerPixel, observationCount) {
  if (degreesPerPixel < (observationCount < FEW_OBSERVATIONS ? REGION_DEGREES : SMALLEST_SQUARE / (2 * SQUARE_PIXELS))) return 0;
  return [2.5, 2, 1, 0.5, SMALLEST_SQUARE].findLast((size) => size >= SQUARE_PIXELS * degreesPerPixel) || 2.5;
}

async function weekErrorsView(context) {
  const { state, variable, models, label, theme, degreesPerPixel } = context;
  const { start, lead, a, b, layer } = state;
  const known = [a, b].filter((name) => models.includes(name));
  const matchups = known.length ? await loadMatchups(known, variable.name, layer, start, lead) : null;
  const scale = scaleOf("points", variable, theme);
  const places = placesOnce(matchups);
  const placeCount = places?.latitude.length;
  // Floats are few and far apart. They stay single points on a map of the world, above the squares of the others.
  const sizeAt = (degrees) => (places.floatCount === placeCount ? 0 : squareSize(degrees, placeCount));
  const squares = (size) => madeOnce(matchups.latitude, `${known}/${size}`, () => squareSums(matchups, size));
  const pictureOf = (name) => {
    if (!matchups?.errors[name]) {
      return { name: label(name), coversLand: true, message: stoppedText(context, [name]) || "No observation for this week, day and depth." };
    }
    const imageAt = (size) => madeOnce(matchups.errors[name], `${theme}/${size}`, () => {
      const { rows, columns, models: { [name]: { sums, counts } } } = squares(size);
      return imageOf(rows, columns, (square) => (counts[square] ? scale.colorOf(sums[square] / counts[square]) : 0));
    });
    return {
      name: label(name), coversLand: true,
      images: (degrees) => (sizeAt(degrees) ? [{ image: imageAt(sizeAt(degrees)), box: WORLD }] : []),
      points: (degrees) => {
        const hasSquares = sizeAt(degrees) > 0;
        if (hasSquares && !places.floatCount) return null;
        const width = Math.max(placeCount < FEW_OBSERVATIONS ? RINGED_POINT : SMALLEST_POINT, Math.min(LARGEST_POINT, (0.6 * SMALLEST_SQUARE) / degrees));
        return {
          longitude: places.longitude, latitude: places.latitude, width, spacing: 0, ring: RING, diamonds: places.floatCount,
          colorOf: (index) => (hasSquares && index >= places.floatCount ? 0 : scale.colorOf(places.errors[name][index])),
        };
      },
    };
  };
  const markOf = (name) => (name === a ? "a" : "b");
  const oneLabel = (index) => {
    const depthCount = places.depthCount?.[index] || 1;
    const depth = depthCount > 1 ? `average of ${depthCount} depths` : places.depth[index] ? `${places.depth[index].toFixed(1)} m deep` : "";
    const time = Number.isFinite(places.time[index]) ? timeText(start, places.time[index]) : "";
    const rows = known.map((name) => {
      const error = places.errors[name]?.[index];
      return [markOf(name), label(name), Number.isFinite(error) ? forecastText(places.observation[index], error, variable) : "no value"];
    });
    return rowsOf([...rows, ["dot", "Observed", numberText(places.observation[index], variable)]],
      `${[sourceText(places, index), depth, time].filter(Boolean).join(", ")}${index < places.floatCount ? `. ${PROFILE_HINT}` : ""}`);
  };
  const averageLabel = (size, longitude, latitude) => {
    const { place, models: sums } = squares(size);
    const square = place(longitude, latitude);
    const count = Math.max(...Object.values(sums).map(({ counts }) => counts[square]));
    const rows = Object.entries(sums).map(([name, { sums: errors, counts }]) => [markOf(name), label(name), biasText(errors[square] / counts[square], variable)]);
    return count ? rowsOf(rows, count > 1 ? `Average of ${observationsText(count)}` : "One observation") : "";
  };
  const indexAt = (longitude, latitude) => {
    const degrees = degreesPerPixel();
    return places ? nearestTo(places, longitude, latitude, degrees, sizeAt(degrees) ? places.floatCount : placeCount) : -1;
  };
  return {
    pictures: [a, b].map(pictureOf),
    scale: { name: "Forecast minus observation", gradient: scale.gradient, ends: lowHighEnds(scale, variable) },
    nearest: (...position) => positionOf(places, indexAt(...position)),
    label: (longitude, latitude, isPinned) => {
      if (!matchups) return "";
      const index = indexAt(longitude, latitude);
      if (index >= 0) return isPinned && index < places.floatCount ? profileOnce(context, places, index) : oneLabel(index);
      const size = sizeAt(degreesPerPixel());
      return size ? averageLabel(size, longitude, latitude) : "";
    },
  };
}

/** The view of the state. */
export function viewOf(context) {
  const { view, time } = context.state;
  if (view === "closer") return closerView(context);
  if (view === "errors") return time === "year" ? yearErrorsView(context) : weekErrorsView(context);
  return mapsView(context);
}
