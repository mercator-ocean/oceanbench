// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// One function for each map. It returns `{ title, explanation, pictures, scale, fields, readout }`, where
// `readout(longitude, latitude)` is the text for a position. `context` is the one of panel.js, with `theme`,
// and `map`, the functions `degreesPerPixel`, `redraw` and `fail`.

import { fieldReader, loadMatchups, loadSums, openField } from "./data.js";
import { biasText, forecastText, instrumentText, observationsText, timeText } from "./panel.js";
import { CLOSER_LIMIT, UNCERTAIN, pixelColor, scaleOf } from "./scales.js";
import { MINIMUM_OBSERVATIONS, columnSums, compareModels, total } from "./statistics.js";
import { REFERENCE_MAPS, boxText, cellBox, cellNumber, latitudeText, longitudeText } from "./variables.js";

const TOO_FEW_CERTAIN = 0.02;
const NEAR_PIXELS = 12;

// The variable, with the depth when there are several layers, the forecast day and the area.
function subjectOf({ state, variable: { label, layers }, area }) {
  const depth = Object.keys(layers).length > 1 ? `, ${layers[state.layer].split(" (")[0]}` : "";
  return `${label}${depth}, day ${state.lead}${state.area === "whole-ocean" ? "" : `, ${area.label}`}`;
}
const placeText = (longitude, latitude) => `${latitudeText(latitude)}, ${longitudeText(longitude)}`;
const yearOf = ({ start_dates: starts }) => starts[0].slice(0, 4);
const cellColors = (colors) => () => (longitude, latitude) => colors[cellNumber(longitude, latitude)];

function legendOf({ gradient, minimum, maximum }, { unit, digits }, title) {
  const end = (value) => `${value > 0 && minimum < 0 ? "+" : ""}${Number(value.toFixed(digits))}`;
  return {
    title: `${title} (${unit})`, gradient,
    labels: [`${end(minimum)}${minimum ? " or less" : ""}`, minimum < 0 ? end((minimum + maximum) / 2) : "", `${end(maximum)} or more`],
  };
}

async function closerMap(context) {
  const { state, variable, catalog, area, label, theme } = context;
  const { layer, lead, a, b } = state;
  const startCount = catalog.start_dates.length;
  const { count, squared } = await loadSums(variable.name, layer, lead, { squared: [a, b] });
  const cells = compareModels(squared[a], squared[b], count, startCount);
  const scale = scaleOf("closer", variable, theme);
  const uncertain = pixelColor(UNCERTAIN[theme]);
  const colors = Uint32Array.from(cells, (cell) => (cell ? (cell.certain ? scale.colorOf(cell.difference) : uncertain) : 0));
  const inArea = area.cells.map((number) => cells[number]).filter(Boolean);
  const closer = (isFirst) => inArea.filter((cell) => cell.certain && cell.difference < 0 === isFirst).length;
  const [first, second] = [closer(true), closer(false)];
  const isTooShort = first + second < TOO_FEW_CERTAIN * inArea.length;
  return {
    title: `${subjectOf(context)}: which model is closer to observations in ${yearOf(catalog)}`,
    explanation: `Blue cells: ${label(a)} has the smaller error. Orange cells: ${label(b)} has the smaller error. Cells without colour: no certain difference.
      ${isTooShort ? `Here ${first + second} of ${inArea.length} cells are certain. In one cell alone, there are few instruments, or the difference changes too much
        between periods of 4 weeks. The ranking takes all cells of the area together, so it can still be certain.`
    : `Number of cells: ${label(a)} closer ${first}, ${label(b)} closer ${second}, not certain ${inArea.length - first - second}.`}`,
    pictures: [{ colorAt: cellColors(colors), caption: "" }],
    scale: {
      title: `Error of ${label(a)} compared with ${label(b)}`, gradient: scale.gradient,
      labels: [`${CLOSER_LIMIT * 100} % smaller`, "same", `${CLOSER_LIMIT * 100} % larger`],
      patches: [[UNCERTAIN[theme], "Without colour: no certain difference"], ["", `Hatched: fewer than ${MINIMUM_OBSERVATIONS} observations`]],
    },
    readout: (longitude, latitude) => {
      const number = cellNumber(longitude, latitude);
      const cell = cells[number];
      const place = `Cell ${boxText(cellBox(number))}.`;
      if (!cell) return `${place} Fewer than ${MINIMUM_OBSERVATIONS} observations.`;
      const sum = (table) => total(columnSums(table, startCount, [number]));
      const observations = sum(count);
      const error = (name) => `${label(name)} ${Math.sqrt(sum(squared[name]) / observations).toFixed(variable.digits)} ${variable.unit}`;
      const reason = cell.isLongEnough ? "the difference changes too much between periods of 4 weeks"
        : `only ${cell.blocks} periods of 4 weeks have observations`;
      const verdict = cell.certain ? `${label(cell.difference < 0 ? a : b)} is closer.` : `Not certain: ${reason}.`;
      return `${place} Error: ${error(a)}, ${error(b)}. ${verdict} ${observationsText(observations)}.`;
    },
  };
}

async function errorMaps(context) {
  const { state, variable, catalog, area, models, label, theme } = context;
  const { layer, lead, a, b, yearMap } = state;
  const shown = [a, b].filter((name) => models.includes(name));
  const leadDays = catalog.layers[variable.name][layer].lead_days;
  const { count, squared, error } = await loadSums(variable.name, layer, "year", { squared: shown, error: shown });
  const at = (table, cell) => table[cell * leadDays.length + leadDays.indexOf(lead)];
  const isEmpty = (cell) => at(count, cell) < MINIMUM_OBSERVATIONS;
  const errorOf = (name, cell) => Math.sqrt(at(squared[name], cell) / at(count, cell));
  const biasOf = (name, cell) => at(error[name], cell) / at(count, cell);
  const valueOf = yearMap === "error" ? errorOf : biasOf;
  const scale = scaleOf(yearMap, variable, theme);
  const ofArea = (table) => columnSums(table, leadDays.length, area.cells)[leadDays.indexOf(lead)];
  const averages = shown.map((name) => `${label(name)} ${ofArea(count) ? biasText(ofArea(error[name]) / ofArea(count), variable) : "no observation"}`);
  const colors = (name) => Uint32Array.from({ length: count.length / leadDays.length }, (_, cell) => (isEmpty(cell) ? 0 : scale.colorOf(valueOf(name, cell))));
  return {
    title: `${subjectOf(context)}: ${yearMap === "error" ? "error against observations" : "forecast too high or too low on average"} in ${yearOf(catalog)}`,
    explanation: yearMap === "error"
      ? "The stronger the colour, the larger the error. The colours mean the same on both maps."
      : `Red, the right end of the scale: the forecast is too high on average. Blue, the left end: too low.
        Average for ${area.label}: ${averages.join(", ")}. Errors that change sign cancel out in an average.`,
    pictures: shown.map((name) => ({ colorAt: cellColors(colors(name)), caption: label(name) })),
    scale: {
      ...legendOf(scale, variable, yearMap === "error" ? "Error" : "Average of forecast minus observation"),
      patches: [["", `Hatched: fewer than ${MINIMUM_OBSERVATIONS} observations`]],
    },
    readout: (longitude, latitude) => {
      const cell = cellNumber(longitude, latitude);
      const place = `Cell ${boxText(cellBox(cell))}.`;
      if (isEmpty(cell)) return `${place} Fewer than ${MINIMUM_OBSERVATIONS} observations.`;
      const texts = shown.map((name) => `${label(name)}: error ${errorOf(name, cell).toFixed(variable.digits)} ${variable.unit}, on average ${biasText(biasOf(name, cell), variable)}.`);
      return `${place} ${texts.join(" ")} ${observationsText(at(count, cell))}.`;
    },
  };
}

function validDate({ start, lead }) {
  const date = new Date(Date.parse(start) + (lead - 1) * 86400000);
  return date.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
}

// The number of the observation under the pointer, or -1.
function nearestTo({ longitude: longitudes, latitude: latitudes }, longitude, latitude, degreesPerPixel) {
  const distances = longitudes.map((value, index) => (value - longitude) ** 2 + (latitudes[index] - latitude) ** 2);
  const index = distances.reduce((best, value, position) => (value < distances[best] ? position : best), 0);
  return distances[index] <= (NEAR_PIXELS * degreesPerPixel) ** 2 ? index : -1;
}

async function forecastMaps({ state, variable, models, label, theme, map }) {
  const { start, lead, a, b, layer } = state;
  const shown = [a, b].filter((name) => models.includes(name) || REFERENCE_MAPS[name]);
  const forecasts = shown.filter((name) => models.includes(name));
  const fields = await Promise.all(shown.map((name) => openField(name, variable.mapName, start, lead)));
  const scale = scaleOf("field", variable, theme);
  const number = (value) => (Number.isNaN(value) ? "no value" : `${value.toFixed(variable.digits)} ${variable.unit}`);
  const readerOf = (field, degrees) => (field ? fieldReader(field, degrees, map.redraw, map.fail) : () => NaN);
  // The forecasts are drawn at once, the circles when their file is there.
  let matchups = null;
  loadMatchups(forecasts, variable.name, layer, start, lead).then((loaded) => { matchups = loaded; map.redraw(); }, map.fail);
  // Sea level observations have another zero than the maps. Map value minus error is the observation from the zero of the map.
  const isSeaLevel = variable.name.startsWith("sea_surface");
  const hasCircles = (name) => !isSeaLevel || forecasts.includes(name);
  const fieldColors = (field) => (degrees) => {
    const read = readerOf(field, degrees);
    return (longitude, latitude) => scale.colorOf(read(longitude, latitude));
  };
  const circleColors = (field, name) => (degrees) => {
    if (!isSeaLevel) return (index) => scale.colorOf(matchups.observation[index]);
    const read = readerOf(field, degrees);
    return (index) => scale.colorOf(read(matchups.longitude[index], matchups.latitude[index]) - matchups.errors[name][index]);
  };
  // The forecasts are those at the observation, not at the pointer, so that forecast, observation and error agree.
  const observationText = (index, degrees) => {
    const texts = forecasts.filter((name) => Number.isFinite(matchups.errors[name]?.[index])).map((name) => {
      const error = matchups.errors[name][index];
      if (!isSeaLevel) return `${label(name)} ${forecastText(matchups.observation[index], error, variable)}.`;
      const observed = readerOf(fields[shown.indexOf(name)], degrees)(matchups.longitude[index], matchups.latitude[index]) - error;
      return Number.isNaN(observed) ? `${label(name)} ${biasText(error, variable)}.` : `${label(name)} ${forecastText(observed, error, variable)} (observed ${number(observed)}).`;
    });
    return `Nearest observation: ${isSeaLevel ? "" : `${number(matchups.observation[index])}, `}${instrumentText(matchups.instrument[index], matchups.platform[index])}. Forecast there: ${texts.join(" ")}`;
  };
  return {
    title: `${variable.label} on ${validDate(state)}, day ${lead} of the forecast`,
    explanation: `The map is the model. The circles are observations of that day, in the same colours, so a circle that stands out is an error.
      Where there are many, only some are drawn. Zoom in to see more.
      ${isSeaLevel ? "Sea level has no common zero, so the circles are moved to the zero of each map." : ""}
      ${shown.every(hasCircles) ? "" : "The maps that are not forecasts have no circles for sea level."}`,
    pictures: shown.map((name, index) => ({
      caption: `${label(name)}${fields[index] ? "" : ", no map for this date"}`, coversLand: true, colorAt: fieldColors(fields[index]),
      points: () => matchups && hasCircles(name) && {
        longitude: matchups.longitude, latitude: matchups.latitude, colorAt: circleColors(fields[index], name), areCircles: true,
      },
    })),
    scale: legendOf(scale, variable, variable.label),
    fields: fields.filter(Boolean),
    readout: (longitude, latitude) => {
      const degrees = map.degreesPerPixel();
      const values = fields.map((field) => readerOf(field, degrees)(longitude, latitude));
      const near = matchups ? nearestTo(matchups, longitude, latitude, degrees) : -1;
      const texts = values.every(Number.isNaN) ? ["No map value here."] : shown.map((name, index) => `${label(name)}: ${number(values[index])}.`);
      return `${placeText(longitude, latitude)}. ${texts.join(" ")} ${near < 0 ? "" : observationText(near, degrees)}`;
    },
  };
}

async function pointMaps(context) {
  const { state, variable, models, label, theme, map } = context;
  const { start, lead, a, b, layer } = state;
  const shown = [a, b].filter((name) => models.includes(name));
  const matchups = await loadMatchups(shown, variable.name, layer, start, lead);
  const scale = scaleOf("points", variable, theme);
  return {
    title: `${subjectOf(context)}: forecast errors at the observations`,
    explanation: matchups
      ? `Each point is one observation of ${validDate(state)}. Red, the right end of the scale: the forecast is too high. Blue, the left end: too low.
        ${layer === variable.mapLayer ? "" : "The forecast maps exist for the surface only."}`
      : "There is no observation for this date, day and depth.",
    pictures: shown.map((name) => ({
      caption: label(name), coversLand: true,
      points: () => matchups && {
        longitude: matchups.longitude, latitude: matchups.latitude, colorAt: () => (index) => scale.colorOf(matchups.errors[name][index]),
      },
    })),
    scale: legendOf(scale, variable, "Forecast minus observation"),
    readout: (longitude, latitude) => {
      const index = matchups ? nearestTo(matchups, longitude, latitude, map.degreesPerPixel()) : -1;
      if (index < 0) return `${placeText(longitude, latitude)}. No observation near this point.`;
      const observed = matchups.observation[index];
      const texts = shown.map((name) => {
        const error = matchups.errors[name][index];
        return Number.isNaN(error) ? `${label(name)}: no value.`
          : `${label(name)}: ${forecastText(observed, error, variable)}.`;
      });
      const depth = matchups.depth[index] ? `, ${matchups.depth[index].toFixed(1)} m deep` : "";
      return `${placeText(matchups.longitude[index], matchups.latitude[index])}, ${timeText(start, matchups.time[index])}.
        Observed: ${observed.toFixed(variable.digits)} ${variable.unit}. ${texts.join(" ")}
        ${instrumentText(matchups.instrument[index], matchups.platform[index])}${depth}.`;
    },
  };
}

/** The map of the state. The closer map needs both models, so it stays empty when one has stopped. */
export function mapOf(context) {
  const { state, models, catalog } = context;
  if (state.view === "date") return state.dateMap === "points" ? pointMaps(context) : forecastMaps(context);
  if (state.yearMap !== "closer") return errorMaps(context);
  if (models.includes(state.a) && models.includes(state.b)) return closerMap(context);
  return Promise.resolve({
    title: `${subjectOf(context)}: which model is closer to observations in ${yearOf(catalog)}`,
    explanation: "Choose an earlier forecast day or another model.",
    pictures: [{ caption: "" }], readout: () => "",
  });
}
