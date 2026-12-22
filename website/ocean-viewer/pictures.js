// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// One function for each view. It returns `{ pictures, scale, label }`: `pictures` are those of maps.js, `scale` is the legend, and `label(longitude, latitude, isPinned)` is the content of the label at a
// position. `nearest(longitude, latitude)` is the position of the observation there, if there is one.
// `context` is `{ state, variable, catalog, area, seen, models, label, theme, degreesPerPixel }`, `models` those with the chosen lead day
// and `seen` the boxes that the colours of the forecasts have to fit.

import { differenceField, drawnField, fieldValue, loadMatchups, loadSums, openField, valuesInside } from "./data.js";
import { placesOf, profileOf } from "./floats.js";
import { CLOSER_LIMIT, EMPTY_COLORS, FEW_DOTS, MODEL_COLORS, UNCERTAIN, imageOf, pixelColor, scaleOf } from "./scales.js";
import { MINIMUM_OBSERVATIONS, compareModels, periodSums, total } from "./statistics.js";
import { isAlone } from "./state.js";
import { biasText, differenceOf, forecastAt, instrumentText, numberText, observationsText, periodText } from "./texts.js";
import { REFERENCE_MAPS, WORLD, cellNumber } from "./variables.js";

const [CELL_ROWS, CELL_COLUMNS] = [36, 72];
// Satellites measure along lines, so their points are small and close.
const [POINTS, TRACKS] = [{ width: 11, spacing: 26 }, { width: 6, spacing: 10, isTrack: true }];
const NEAR_PIXELS = 11;
const RING = pixelColor("#1f2529");
const SMALLEST_DIFFERENCES = 10;
// A cell is drawn with this many pixels a side, so that dots have room in it, one for each square of `DOT_STEP` pixels.
const [CELL_PIXELS, DOT_STEP] = [10, 5];
// The forecasts have colours for this share of the values on the screen, and for no fewer values than `SMALLEST_SAMPLE`.
const [LOWEST_SHARE, HIGHEST_SHARE, SMALLEST_SAMPLE] = [0.02, 0.98, 10];

const FEW = ["", "few observations"];
const FEW_TEXT = `Fewer than ${MINIMUM_OBSERVATIONS} observations here`;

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

/**
 * The ends of the colours of the forecasts in the boxes `seen`. They come from both models on the first day of the week, which every
 * model has, so that the colours stay the same on all days.
 */
export async function fieldEnds({ state, variable, seen }) {
  const fieldsOf = async (lead) => (await Promise.all([state.a, state.b].map((name) => openField(name, variable.mapName, state.start, lead)))).filter(Boolean);
  const [fields, chosen] = await Promise.all([1, state.lead].map(fieldsOf));
  if (!fields.length) return variable.field;
  return madeOnce(fields[0], `ends/${state.b}/${seen}`, async () => {
    // The chosen day is asked for too, to be there as soon as its colours are known.
    chosen.forEach((field) => valuesInside(field, seen).catch(() => {}));
    const values = (await Promise.all(fields.map((field) => valuesInside(field, seen)))).flat();
    const sorted = Float64Array.from(values).sort();
    const [low, high] = [LOWEST_SHARE, HIGHEST_SHARE].map((share) => sorted[Math.round(share * (sorted.length - 1))]);
    // Values far apart, as those of the ocean and of a fresh sea, would leave no colours for the ocean.
    if (sorted.length < SMALLEST_SAMPLE || low === high || high - low > variable.field[1] - variable.field[0]) return variable.field;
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
      name: `Strongest colour: error ${CLOSER_LIMIT * 100} % smaller`, gradient: scale.gradient,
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
  const isSeaLevel = Boolean(variable.hasOwnZero);
  const difference = isDifference && first && second
    ? await madeOnce(first, second, () => differenceField(first, second, SMALLEST_DIFFERENCES * variable.gap, isSeaLevel)) : null;
  const scale = scaleOf(isDifference ? "difference" : "field", variable, theme, ends || undefined);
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
    longitude: matchups.longitude, latitude: matchups.latitude, ...(isSeaLevel ? TRACKS : POINTS), ring: RING, diamonds: matchups.floatCount, colorOf: (index) => colorOf(index, degrees),
  } : null);
  const pictureOf = (name, field, colorOf, message) => {
    const drawn = field && drawnOnce(field, `${theme}/${scale.minimum}/${scale.maximum}`, () => drawnField(field, scale.colorOf, pixelColor(EMPTY_COLORS[theme])));
    return {
      name, message: field ? "" : message, images: drawn?.images, emptyColor: EMPTY_COLORS[theme], points: pointsOf(colorOf),
      load: (degrees, box, onTile, isCoarse, isFirst) => Promise.all([drawn?.load(degrees, box, onTile, isCoarse), isFirst || loadObservations().then(onTile)]),
    };
  };
  const forecastColor = (name) => (index, degrees) => (matchups.errors[name] && (fields[name] || !isSeaLevel) ? scale.colorOf(observed(name, index, degrees)) : 0);
  const missingText = (name) => (fields[name] ? "" : stoppedText(context, [name]) || `No map of ${label(name)} for this date.`);
  const closerPatches = wantsObservations ? [a, b].map((name, index) => [MODEL_COLORS[theme][index], `${label(name)} closer`]) : [];
  return {
    pictures: isDifference ? [pictureOf("", difference, closerColor, [a, b].map(missingText).join(" ").trim())]
      : (isAlone(state) ? [a] : [a, b]).map((name) => pictureOf(shortLabel(label, name), fields[name], forecastColor(name), missingText(name))),
    scale: {
      gradient: scale.gradient,
      ends: isDifference ? variable.lessMore.map((word, index) => `${index ? "" : `${shortLabel(label, a)} `}${scale.maximum} ${variable.unit} ${word}`)
        : [scale.minimum, `${scale.maximum} ${variable.unit}`],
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
      const observation = index < 0 ? [] : [["dot", "Measured at sea", isSeaLevel ? sourceText(matchups, index) : numberText(matchups.observation[index], variable)]];
      return rowsOf([...observation, ...rows, ...gapRow], [
        index >= 0 && !isSeaLevel ? sourceText(matchups, index) : "",
        isFloat ? PROFILE_HINT : "",
        difference?.removed ? `Without the average difference of ${numberText(Math.abs(difference.removed), variable)}` : "",
      ].filter(Boolean).join(". "));
    },
  };
}

/** The view of the state. */
export const viewOf = (context) => (context.state.view === "closer" ? closerView(context) : mapsView(context));
