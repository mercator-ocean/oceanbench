// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Numbers, dates and sentences as they are shown. `context` is the one of pictures.js.

import { needsMaps } from "./state.js";
import { FALSE_CALL_SHARE } from "./statistics.js";
import { REFERENCE_MAPS, VARIABLES } from "./variables.js";

const DAY_MILLISECONDS = 86400000;
const FEW_SQUARES = 3;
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

const SHORT = { day: "numeric", month: "short", year: "numeric" };

/** The start dates of the numbers in words. */
export function periodText({ catalog: { start_dates: starts }, period: [first, last] }) {
  if (first === last) return `forecast from ${dateText(starts[first], 0, SHORT)}`;
  if (last - first === starts.length - 1) return `all ${starts[0].slice(0, 4)}`;
  return `${dateText(starts[first], 0, { ...SHORT, year: undefined })} to ${dateText(starts[last], 0, SHORT)}`;
}
export const numberText = (value, { digits, unit }) => (Number.isFinite(value) ? `${value.toFixed(digits)}\u00a0${unit}` : "no value");

export function biasText(value, { unit, digits }) {
  const size = Math.abs(value).toFixed(digits);
  return `${size} ${unit}${Number(size) ? ` too ${value > 0 ? "high" : "low"}` : ""}`;
}

const rounded = (value, { digits }) => Number(value.toFixed(digits));

/** The forecast at an observation. The rounded numbers shown agree to the last digit. */
export const forecastAt = (observed, error, variable) => rounded(rounded(observed, variable) + rounded(error, variable), variable);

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

/** Date and hour of an observation, `seconds` after the start date. A few observations come without a time. */
export function timeText(start, seconds) {
  if (!Number.isFinite(seconds)) return "time not known";
  return `${new Date(Date.parse(start) + seconds * 1000).toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

export function dateText(start, daysLater = 0, parts = { day: "numeric", month: "long", year: "numeric" }) {
  return new Date(Date.parse(start) + daysLater * DAY_MILLISECONDS).toLocaleDateString("en-GB", { ...parts, timeZone: "UTC" });
}

/** A day of a forecast, with its year when the forecast started in another one. */
export function dayText(start, lead, month = "short") {
  const day = dateText(start, lead - 1, { day: "numeric", month });
  const year = dateText(start, lead - 1, { year: "numeric" });
  return year === start.slice(0, 4) ? day : `${day} ${year}`;
}

export const yearOf = ({ start_dates: starts }) => starts[0].slice(0, 4);

const depthText = (layer) => layer.replace("-", " to ").replace("m", "\u00a0m");

/** The variable with its depth, by the name of the map for the observations that are compared with it. Sea level has none. */
export function variableText({ state: { layer }, variable: { label, mapDepth, mapLayer } }) {
  const depth = layer === mapLayer ? mapDepth : layer;
  if (!mapDepth) return label;
  return depth === "surface" ? `Surface ${label.toLowerCase()}` : `${label}, ${depthText(depth)}`;
}

/** The name of an area without its explanation. */
export const shortLabel = ({ label }) => label.split(",")[0];

/** The title of the page for those who do not see the map. */
export function titleOf(context) {
  const { state, area } = context;
  const when = needsMaps(state.view) ? dayText(state.start, state.lead) : `day ${state.lead}, ${periodText(context)}`;
  return `${variableText(context)}, ${shortLabel(area)}, ${when}`;
}

/** The place of an area as a sentence needs it. */
export function placeText({ label }) {
  if (["Whole ocean", "Drawn area"].includes(label)) return `the ${label.toLowerCase()}`;
  return label === "South Africa" ? label : `the ${shortLabel({ label })}`;
}

/** What makes the forecasts of a model, from the method in the table of the models. */
export const methodText = (method = "") => ({ "ML-based": "AI", "Physics-based": "physics" })[method] || method.toLowerCase();

/** The line under the name of a model: what it is and how far off it is. */
export function modelText(name, { state: { lead }, variable, models, methods }, scores) {
  if (REFERENCE_MAPS[name]) return "not a forecast";
  const error = scores?.models.find((model) => model.name === name)?.error;
  const known = Number.isFinite(error) ? `off by ${numberText(error, variable)}` : scores && "nothing measured here";
  return [methodText(methods[name]), models.includes(name) ? known : `no forecast for day ${lead}`].filter(Boolean).join(", ");
}

/** Where the number under a model comes from: the area and how many observations. On a phone a circle stands for the word. */
export function basisOf(name, { area, models }, scores) {
  if (!scores?.observations || !models.includes(name)) return "";
  const [count, word] = observationsText(scores.observations).split(" ");
  return `${shortLabel(area)}, <b>${count}</b><span> ${word}</span>`;
}

/** What "certain" means everywhere on the page. */
export const CERTAIN_TEXT = `"Certain" means that at most about 1 in ${1 / FALSE_CALL_SHARE} of such differences is due to chance, tested on blocks of 4 weeks.`;

// Says that a certain difference in an area is not one in most of its squares.
function squaresText(squares) {
  const known = squares.filter(Boolean);
  const certain = known.filter((square) => square.certain).length;
  if (known.length < 2 || 2 * certain >= known.length) return "";
  return `${certain ? `Only ${countText(certain)}` : "None"} of its ${countText(known.length)} squares ${certain > 1 ? "are certain on their" : "is certain on its"} own.`;
}

/** Which of both models is closer in the chosen area and period. `scores` are those of both, `squares` compares them in each square. */
export function sentenceOf(context, scores, squares) {
  const { state: { a, b, lead }, area, models, label } = context;
  const known = [a, b].filter((name) => models.includes(name));
  const time = periodText(context);
  const where = `on day ${lead} in ${placeText(area)}, ${time}`;
  if (known.length < 2) return `${label(known[0] === a ? b : a)} has no forecast for day ${lead}.`;
  if (!scores) return "";
  if (!scores.observations) return `Nothing was measured ${where}.`;
  if (scores.reason) return fewText(scores);
  if (!scores.winner) return `${known.map(label).join(" and ")} are too close to call ${where}.`;
  return [`${label(scores.winner)} is closer to the measurements ${where}.`, squaresText(area.cells.map((cell) => squares[cell]))].filter(Boolean).join(" ");
}

/** What a small place shows on the map of the closer model, with the whole world as an offer. Null when it has enough squares. */
export function worldOffer({ state, area }, squares) {
  const certain = area.cells.filter((cell) => squares[cell]?.certain).length;
  if (needsMaps(state.view) || state.area === "whole-ocean" || certain >= FEW_SQUARES) return null;
  return { choice: "See the whole world", changes: { area: "whole-ocean", position: "" } };
}

/** Why the speed of a current has no numbers over many weeks. */
export const NO_YEAR_TEXT = "Current speed is not in the published scores. It has numbers for one week, not for a longer period.";

/** What the forecasts of a variable are compared with. */
export const measuredText = ({ measuredBy: [[mark]] }) => (mark === "track" ? "by satellite" : "at sea");

/** What an area cannot show yet: `text` says it, `choice` names the `changes` that show the nearest thing. Null when nothing lacks. */
export function areaOffer({ state, area, period: [first, last] }) {
  if (!area.outlines || first === last) return null;
  return { text: "A drawn area has numbers for one week, not yet for a longer period.", choice: "Show one week", changes: { from: state.start, to: state.start } };
}

/** What the view shows, as a help text. */
export function helpOf({ state, variable, catalog, area }) {
  const paragraphs = {
    forecasts: [{ side: "Both maps show the same place at the same time.", swipe: "Drag the line to go from one forecast to the other.", one: "" }[state.maps],
      "The colours follow the values of both models in the area on the first day of the forecast. They stay the same on all days.",
      "A circle is a measurement at sea, in the colours of the map. A circle that stands out is an error. Click it to see how far off each forecast is."],
    difference: [
      "This is the first forecast minus the second. It does not say which one is right.",
      variable.hasOwnZero ? "Each model has its own zero for sea level, so the average difference is taken out." : "",
      "A circle is a measurement at sea, in the colour of the closer model.",
    ],
    closer: ["Each square of 5 degrees has the colour of the model that is less far off over the period.", CERTAIN_TEXT],
  }[state.view];
  return `${paragraphs.filter(Boolean).map((text) => `<p>${text}</p>`).join("")}
    ${needsMaps(state.view) ? "<p>One week says little about which model is best.</p>" : ""}
    ${["temperature", "salinity"].includes(state.variable) && needsMaps(state.view) ? "<p>A diamond is an Argo float. Click it to see its profile.</p>" : ""}
    ${area.outlines ? "<p>The numbers of a drawn area use the observations inside its shape, for one week.</p>" : ""}
    <p>"Off by" is the typical distance between forecast and measurement (RMSE). Smaller is better. Measurements are from satellites for sea level, drifters and Argo floats for the rest.
    All models are compared at the same measurements.</p>
    <p>Observations: version ${catalog.source.version}. <a href="../evaluation-methods/">How the scores are made</a></p>`;
}
