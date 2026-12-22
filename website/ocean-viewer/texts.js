// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Numbers, dates and sentences as they are shown. `context` is the one of pictures.js.

import { canShow, needsMaps } from "./state.js";
import { columnSums, FALSE_CALL_SHARE, scoresOf } from "./statistics.js";
import { VARIABLES } from "./variables.js";

const DAY_MILLISECONDS = 86400000;
const SATELLITES = {
  alg: "SARAL AltiKa", c2n: "CryoSat-2", h2b: "Haiyang-2B", s3a: "Sentinel-3A", s3b: "Sentinel-3B", s6a: "Sentinel-6A", swon: "SWOT nadir",
};

const countText = (count) => Math.round(count).toLocaleString("en");
export const observationsText = (count) => `${countText(count)} observation${count === 1 ? "" : "s"}`;
/** Why the scores of a period name no winner. */
export function fewText({ reason, observations, weeks }) {
  if (reason === "observations") return `Only ${observationsText(observations)}: too few to compare models.`;
  return reason ? `Observations in only ${weeks} ${weeks > 1 ? "weeks" : "week"}: too few to name a winner.` : "";
}

/** The start dates of the numbers in words. */
export function periodText({ catalog: { start_dates: starts }, period: [first, last] }) {
  if (first === last) return `forecast from ${dateText(starts[first])}`;
  if (last - first === starts.length - 1) return `all ${starts[0].slice(0, 4)}`;
  return `forecasts from ${dateText(starts[first])} to ${dateText(starts[last])}`;
}
export const numberText = (value, { digits, unit }) => (Number.isFinite(value) ? `${value.toFixed(digits)}\u00a0${unit}` : "no value");

export function biasText(value, { unit, digits }) {
  const size = Math.abs(value).toFixed(digits);
  return `${size} ${unit}${Number(size) ? ` too ${value > 0 ? "high" : "low"}` : ""}`;
}

const rounded = (value, { digits }) => Number(value.toFixed(digits));

/** The forecast at an observation. The rounded numbers shown agree to the last digit. */
export const forecastAt = (observed, error, variable) => rounded(rounded(observed, variable) + rounded(error, variable), variable);

export const forecastText = (observed, error, variable) => `${numberText(forecastAt(observed, error, variable), variable)}, ${biasText(error, variable)}`;

/** The first value minus the second one and without `removed`, from the rounded numbers that are shown. */
export const differenceOf = ([first, second], removed = 0, variable = {}) => rounded(rounded(first, variable) - rounded(second, variable) - rounded(removed, variable), variable);

/** What made an observation. A few observations of the files have no source. */
export function instrumentText(instrument, platform) {
  if (!instrument) return "Source not known";
  if (instrument.startsWith("argo")) return `Argo float ${platform}`;
  if (instrument.startsWith("drifter")) return `Drifter ${platform}`;
  const [satellite] = instrument.replace("sla ", "").split("_");
  const pass = /_c(\d+)_t(\d+)$/.exec(platform);
  return `Satellite ${SATELLITES[satellite] || satellite.toUpperCase()}${pass ? `, track ${pass[2]}` : ""}`;
}

/** Date and hour of an observation, `seconds` after the start date. */
export function timeText(start, seconds) {
  return `${new Date(Date.parse(start) + seconds * 1000).toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

export function dateText(start, daysLater = 0, parts = { day: "numeric", month: "long", year: "numeric" }) {
  return new Date(Date.parse(start) + daysLater * DAY_MILLISECONDS).toLocaleDateString("en-GB", { ...parts, timeZone: "UTC" });
}

/** A day of a forecast, with its year when the forecast started in another one. */
export function dayText(start, lead, month = "long") {
  const day = dateText(start, lead - 1, { day: "numeric", month });
  const year = dateText(start, lead - 1, { year: "numeric" });
  return year === start.slice(0, 4) ? day : `${day} ${year}`;
}

export const yearOf = ({ start_dates: starts }) => starts[0].slice(0, 4);

export const depthText = (layer) => layer.replace("-", " to ").replace("m", "\u00a0m");

/** The variable with its depth, that of the forecast maps or that of the observations behind the errors. Sea level has none. */
export function variableText({ state, variable }) {
  if (!variable.mapDepth) return variable.label;
  return `${variable.label}, ${depthText(needsMaps(state.view) ? variable.mapDepth : state.layer)}`;
}

/** The title of the map, known before its files are there. The view, the models and the year stand elsewhere on the page. */
export function titleOf({ state, variable, catalog }) {
  const when = state.time === "year" ? `all ${yearOf(catalog)}` : dayText(state.start, state.lead, "short");
  return `${variableText({ state, variable })}, ${when}`;
}

/** What "certain" means everywhere on the page. */
export const CERTAIN_TEXT = `"Certain" means that at most about 1 in ${1 / FALSE_CALL_SHARE} of such calls is due to chance, tested on blocks of 4 weeks.`;

// Says that a certain difference in an area is not one in most of its squares.
function squaresText(squares) {
  const known = squares.filter(Boolean);
  const certain = known.filter((square) => square.certain).length;
  if (known.length < 2 || 2 * certain >= known.length) return "";
  return `${certain ? `Only ${countText(certain)}` : "None"} of its ${countText(known.length)} squares ${certain > 1 ? "are certain on their" : "is certain on its"} own.`;
}

/**
 * The errors of both models over the period in the chosen area as one sentence. `sums` are those of the chosen lead day, for each
 * start date, and `squares` the comparison of both models in each square.
 */
export function sentenceOf({ state, variable, catalog, area, models, label, period }, { count, squared }, squares) {
  const { a, b, lead } = state;
  const known = [a, b].filter((name) => models.includes(name));
  const place = `the ${["Whole ocean", "Drawn area"].includes(area.label) ? area.label.toLowerCase() : area.label.split(",")[0]}`;
  const where = `on day ${lead} in ${place}`;
  if (!known.length) return "";
  const sumsOf = (table) => columnSums(table, catalog.start_dates.length, area.cells);
  const scores = scoresOf(Object.fromEntries(known.map((name) => [name, sumsOf(squared[name])])), sumsOf(count), period);
  if (!scores.observations) return `No observation ${where}.`;
  const errors = known.map((name) => `${label(name)} ${numberText(scores.models.find((model) => model.name === name).error, variable)}`).join(", ");
  if (known.length < 2) return `Error ${where}: ${errors}.`;
  if (scores.reason) return `${fewText(scores)} Error ${where}: ${errors}.`;
  const verdict = scores.winner ? `${label(scores.winner)} is closer to observations` : `${known.map(label).join(" and ")} are too close to call`;
  const inSquares = scores.winner ? squaresText(area.cells.map((cell) => squares[cell])) : "";
  return [`${verdict} ${where}.`, inSquares, `Error: ${errors}.`].filter(Boolean).join(" ");
}

/** What an area cannot show yet: `text` says it, `choice` names the `changes` that show the nearest thing. Null when nothing lacks. */
export function areaOffer({ state, area }) {
  if (!area.outlines || state.time !== "year") return null;
  return { text: "A drawn area has numbers for one week, not yet for the whole year.", choice: "Show one week", changes: { time: "week", view: "errors" } };
}

// What else a view needs, and the words for it.
function viewRepair({ view, variable }, can, year) {
  if (view === "closer") return { changes: { time: "year" }, choice: `Show all ${year}` };
  const [week, surface] = [can.time ? {} : { time: "week" }, can.layer ? {} : { layer: VARIABLES[variable].mapLayer }];
  const choice = [can.time ? "" : "one week", can.layer ? "" : "the surface"].filter(Boolean).join(" at ");
  return { changes: { ...week, ...surface }, choice: `Show ${choice}` };
}

// The view that can show a period or a depth.
function periodRepair({ time, start }) {
  if (time === "year") return { changes: { view: "closer" }, choice: "Show who is closer" };
  return { changes: { view: "errors" }, choice: `Show the errors of ${dateText(start, 0, { day: "numeric", month: "short" })}` };
}

/**
 * Why a choice cannot be shown with the rest of the state, and the `changes` that show it, named by `choice`.
 * Null when it can be shown. The page never changes the view or the period without asking.
 */
export function refusalOf(state, changes, catalog) {
  const next = { ...state, ...changes };
  const can = canShow(next);
  if (can.time && can.layer) return null;
  const repair = "view" in changes ? viewRepair(next, can, yearOf(catalog)) : periodRepair(next);
  const only = [can.time ? "" : "show one week, not the whole year", can.layer ? "" : "are at the surface only"].filter(Boolean).join(", and ");
  return {
    text: next.view === "closer" ? "\"Who is closer\" needs the whole year, not one week." : `Forecast maps ${only}.`,
    choice: repair.choice,
    changes: { ...changes, ...repair.changes },
  };
}

/** What the view shows, behind the "?" of the card. */
export function helpOf({ state, variable, catalog, area }) {
  const isSeaLevel = variable.name.startsWith("sea_surface");
  const paragraphs = {
    forecasts: ["Drag the line to go from one forecast to the other.",
      "The colours follow the values of both models in the area on the first day of the week. They stay the same on all days.", "Observations use the colours of the map, so a circle that stands out is an error."],
    difference: [
      "This is the first forecast minus the second. It does not say which one is right.",
      isSeaLevel ? "Each model has its own zero for sea level, so the average difference is taken out." : "",
      "With the observations, each circle has the colour of the closer model.",
    ],
    errors: state.time === "year"
      ? ["Each square of 5 degrees shows the errors of the whole year.", "\"Size\" is the typical distance to the observations. \"Too high or low\" is the average error with its sign."]
      : ["Each colour is a forecast minus what was observed. A square is an average. Zoom in to see every observation."],
    closer: ["Each square of 5 degrees has the colour of the model with the smaller error over the year."],
  }[state.view];
  return `${paragraphs.filter(Boolean).map((text) => `<p>${text}</p>`).join("")}
    ${state.time === "year" ? `<p>${CERTAIN_TEXT}</p>` : ""}
    ${state.time === "week" ? "<p>One week says little about which model is best.</p>" : ""}
    ${["temperature", "salinity"].includes(state.variable) && state.time === "week" ? "<p>A diamond is an Argo float. Click it to see its profile.</p>" : ""}
    ${area.outlines ? "<p>The numbers of a drawn area use the observations inside its shape, for one week.</p>" : ""}
    <p>The error (RMSE) is the typical distance between forecast and observation. Smaller is better. Observations are satellites for sea level, drifters and Argo floats for the rest.
    All models are compared on the same observations.</p>
    <p>Observations: version ${catalog.source.version}. <a href="../evaluation-methods/">How the scores are made</a></p>`;
}
