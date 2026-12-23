// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Numbers, dates and sentences as they are shown. `context` is the one of pictures.js.

import { cellAddress } from "./score-links.js";
import { canShow, needsMaps } from "./state.js";
import { FALSE_CALL_SHARE, NEEDED_WEEKS } from "./statistics.js";
import { REFERENCE_MAPS, VARIABLES } from "./variables.js";

const DAY_MILLISECONDS = 86400000;
const SATELLITES = {
  alg: "SARAL AltiKa", c2n: "CryoSat-2", h2b: "Haiyang-2B", s3a: "Sentinel-3A", s3b: "Sentinel-3B", s6a: "Sentinel-6A", swon: "SWOT nadir",
};

const countText = (count) => Math.round(count).toLocaleString("en");
const countOf = (count, word) => `${countText(count)} ${word}${count === 1 ? "" : "s"}`;
export const observationsText = (count) => countOf(count, "observation");

/** Why the scores of a period name no winner. */
export function fewText({ reason, observations, weeks }) {
  if (reason === "observations") return `Only ${observationsText(observations)}: too few to compare models.`;
  return reason ? `${countOf(weeks, "week")}: too short to be sure, ${NEEDED_WEEKS} are needed.` : "";
}

const SHORT = { day: "numeric", month: "short", year: "numeric" };

/** The start dates of the numbers in words. */
export function periodText({ catalog: { start_dates: starts }, period: [first, last] }) {
  if (first === last) return `forecast from ${dateText(starts[first], 0, SHORT)}`;
  if (last - first === starts.length - 1) return `all ${starts[0].slice(0, 4)}`;
  const isOneYear = starts[first].slice(0, 4) === starts[last].slice(0, 4);
  return `${dateText(starts[first], 0, isOneYear ? { ...SHORT, year: undefined } : SHORT)} to ${dateText(starts[last], 0, SHORT)}`;
}
export const numberText = (value, { digits, unit }) => (Number.isFinite(value) ? `${value.toFixed(digits)}\u00a0${unit}` : "no value");

export function biasText(value, { unit, digits }) {
  const size = Math.abs(value).toFixed(digits);
  return `${size} ${unit}${Number(size) ? ` too ${value > 0 ? "high" : "low"}` : ""}`;
}

const rounded = (value, { digits }) => Number(value.toFixed(digits));

/** The forecast at an observation. The rounded numbers shown agree to the last digit. */
export const forecastAt = (observed, error, variable) => rounded(rounded(observed, variable) + rounded(error, variable), variable);

/** What made an observation. A few observations of the files have no source. */
export function instrumentText(instrument, platform) {
  if (!instrument) return UNKNOWN_SOURCE;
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

const dateFormats = new Map();
export function dateText(start, daysLater = 0, parts = { day: "numeric", month: "long", year: "numeric" }) {
  const key = JSON.stringify(parts);
  if (!dateFormats.has(key)) dateFormats.set(key, new Intl.DateTimeFormat("en-GB", { ...parts, timeZone: "UTC" }));
  return dateFormats.get(key).format(Date.parse(start) + daysLater * DAY_MILLISECONDS);
}

/** A day of a forecast. */
export const dayText = (start, lead, month = "short") => dateText(start, lead - 1, { day: "numeric", month, year: "numeric" });

export const yearOf = ({ start_dates: starts }) => starts[0].slice(0, 4);

const depthText = (layer) => layer.replace("-", " to ").replace("m", "\u00a0m");

/** The depth of a layer, as the maps name it. */
export const layerText = (layer, { mapDepth, mapLayer }) => (layer === mapLayer && mapDepth === "surface" ? "Surface" : depthText(layer));

/** The depths of a variable from the surface down, with the error of both models once `scoresOf` has them. */
export function depthsText({ state: { a, b, layer: chosen }, variable }, scoresOf) {
  const errorOf = (name, layer) => scoresOf[layer]?.models.find((model) => model.name === name)?.error;
  const layers = Object.keys(variable.layers);
  const largest = Math.max(...layers.flatMap((layer) => [errorOf(a, layer), errorOf(b, layer)]).filter(Number.isFinite));
  const partOf = (name, side, layer) => {
    const error = errorOf(name, layer);
    return Number.isFinite(error) ? `<i class="${side}" style="width:${((100 * error) / largest).toFixed(1)}%"></i><span>${error.toFixed(variable.digits)}</span>` : "<i></i><span></span>";
  };
  const rows = layers.map((layer, index) => `<button type="button" value="${layer}" aria-pressed="${layer === chosen}" title="${variable.layers[layer]}" style="--deep:${index}">
    <b>${layerText(layer, variable)}</b>${scoresOf[layer]?.models.length === 0 ? "<small>Too few observations</small>" : partOf(a, "a", layer) + partOf(b, "b", layer)}</button>`);
  return `${rows.join("")}<small>Average error (RMSE), ${variable.unit}</small>`;
}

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
export const methodText = (method = "") => ({ "ML-based": "AI model", "Physics-based": "Physical model" })[method] || method;

export const UNKNOWN_SOURCE = "Source not known";

/** What made the observations of one forecast, from the marks of the variable. */
export function sourcesText(count, { measuredBy }) {
  const [[, name]] = measuredBy;
  return count ? ` from ${countOf(count, measuredBy.length > 1 ? "instrument" : name.split(" ").at(-1).toLowerCase())}` : "";
}

const errorOf = (name, scores) => scores?.models.find((model) => model.name === name)?.error;

/** The line under the name of a model: how far off it is. */
export function modelText(name, { state: { lead }, variable, models }, scores) {
  if (REFERENCE_MAPS[name]) return "not a forecast";
  if (!models.includes(name)) return `no forecast for day ${lead}`;
  const error = errorOf(name, scores);
  if (!Number.isFinite(error)) return scores ? "nothing measured here" : "";
  return `<b>${numberText(error, variable)}</b> <span>average error</span>`;
}

/** What made the observations of a period. Drifters measure at the surface only. */
export function kindsText({ state: { layer }, variable: { mapLayer, measuredBy } }) {
  const kinds = layer === mapLayer ? measuredBy : measuredBy.slice(-1);
  return ` by ${kinds.map(([, name]) => `${name[0] === "A" ? name : name.toLowerCase()}s`).join(" and ")}`;
}

/** Whether the choice compares two models over a period, which one sentence sums up. */
export const hasAnswer = ({ hasPeriods, period: [first, last], models, state: { a, b } }) => hasPeriods && first !== last && [a, b].every((name) => models.includes(name));

/** What the numbers of a period say in one sentence, and on which `shares` of the surface each model is closer for certain. */
export function answerText(context, scores, shares) {
  const { state: { a, b, area }, label } = context;
  const { winner, observations } = scores;
  if (!observations) return "<b>Nothing was measured here</b>";
  const answer = winner ? `${label(winner)} is closer to real measurements` : `No certain difference between ${label(a)} and ${label(b)}`;
  const [first, second] = (shares || [0, 0]).map((share) => Math.round(100 * share));
  const surface = area === "whole-ocean" ? "ocean" : "area";
  const bar = fewText(scores) ? "" : `<div class="shares" title="Share of the measured ${surface} where each model is closer for certain, square by square: ${label(a)} ${first} %, ${label(b)} ${second} %">
    <i class="a" style="width:${first}%"></i><i class="b" style="width:${second}%"></i></div>
    <p>${shares ? `<b class="a">${first} %</b><span>not certain locally ${100 - first - second} %</span><b class="b">${second} %</b>` : ""}</p>`;
  return `<b>${fewText(scores) || answer}</b>${bar}<small>Past forecasts, ${periodText(context)}, ${countOf(observations, "measurement")}</small>`;
}

/** How many observations are behind the numbers. */
export function basisText(context, scores, sources = "") {
  if (!scores?.observations) return "";
  const { state: { view, from, to }, period: [first, last] } = context;
  const isOther = needsMaps(view) ? first !== last : first === last && from !== to;
  const when = isOther ? `, ${periodText(context)}` : "";
  return `<span${sources ? ' title="Each reading counts"' : ""}>${observationsText(scores.observations)}${sources}${when}</span>`;
}

/** The proof behind the errors of the two models: their ranges, whether the difference is certain, and what was measured. */
export function proofText(context, scores, sources = "") {
  if (!scores?.models.length) return "";
  const { state, variable, area, label } = context;
  const { models, winner } = scores;
  const numberOf = (value) => value.toFixed(variable.digits);
  const largest = Math.max(...models.map(({ error, range }) => range?.[1] ?? error));
  const part = (value) => `${((100 * value) / largest).toFixed(1)}%`;
  const barOf = ({ name, error, range }) => `<span class="bar ${name === state.a ? "a" : "b"} ${range ? "range" : ""}" style="--error:${part(error)};${range ? `--low:${part(range[0])};--range:${part(range[1] - range[0])}` : ""}"></span>`;
  const linked = ({ name, error }) => {
    const address = cellAddress(context, name, error);
    return address ? `<a href="${address.replaceAll("&", "&amp;")}" title="In the score table">${numberOf(error)}</a>` : numberOf(error);
  };
  const rows = [state.a, state.b].flatMap((name) => models.filter((model) => model.name === name))
    .map((model) => `<tr><th>${label(model.name)}</th><td>${barOf(model)}</td><td>${linked(model)}</td><td>${model.range ? model.range.map(numberOf).join(" to ") : ""}</td></tr>`);
  const verdict = fewText(scores) || (models.length > 1 && `<b>The difference is ${winner ? "" : "not "}certain.</b> ${CERTAIN_TEXT}`);
  return `<table><thead><tr><th colspan="3">Average error (RMSE), ${variable.unit}</th><th>${models.some(({ range }) => range) ? "95 % range" : ""}</th></tr></thead><tbody>${rows.join("")}</tbody></table>
    ${verdict ? `<p>${verdict}</p>` : ""}<small>${[observationsText(scores.observations) + (sources || kindsText(context)), variableText(context), shortLabel(area), `day ${state.lead}`, periodText(context)].join(", ")}</small>`;
}

/** What "certain" means everywhere on the page. */
export const CERTAIN_TEXT = `Certain means that at most about 1 in ${1 / FALSE_CALL_SHARE} of such differences is due to chance, tested on blocks of 4 weeks.`;

/** Why there are no numbers over a longer period. */
export const NO_YEAR_TEXT = "Current speed is not in the published scores. It has numbers for one forecast only.";

/** Why a view cannot show the choice, empty when it can. */
export function missingText({ view, variable, layer, a, b }) {
  const reference = ["errors", "closer"].includes(view) && [a, b].find((name) => REFERENCE_MAPS[name]);
  if (reference) return `${REFERENCE_MAPS[reference]} is not a forecast.`;
  if (canShow({ view, variable, layer })) return "";
  return needsMaps(view) ? "No forecast map at this depth." : NO_YEAR_TEXT;
}

/** What the choice cannot show, and `choice` with the `changes` that show more, if any. Null when nothing lacks. */
export function noteOf(context) {
  const { state: { view, from, to, start }, catalog } = context;
  const { start_dates: starts } = catalog;
  if (!context.hasPeriods) return from !== to || view === "closer" ? { text: NO_YEAR_TEXT } : null;
  if (needsMaps(view)) return from === to ? null : { text: `The maps show the forecast from ${dateText(start, 0, SHORT)}.` };
  if (view !== "closer" || from !== to) return null;
  return { text: fewText({ reason: "weeks", weeks: 1 }), choice: `All ${yearOf(catalog)}`, changes: { from: starts[0], to: starts.at(-1) } };
}

/** What a reader may not know about the marks and the depths. */
export const GLOSSES = {
  Drifter: "A buoy that drifts with the current and measures near the surface",
  "Argo float": "A robot that measures temperature and salinity on its way up from the deep",
  "15m": "The drifters have a sail at 15 m, so they follow the current of that depth",
};

/** How the numbers are made, as a help text. */
export function helpOf({ state: { view }, variable }) {
  const paragraphs = [
    "<b>Average error</b>: the typical distance between forecast and measurement (RMSE). Smaller is better. All models are compared at the same measurements, which have errors of their own.",
    view === "errors" ? `<b>Bias</b>: the mean of the errors with their sign. Too high and too low can cancel, so a square with little bias can still have large errors.${variable.hasOwnZero ? " All models get the same shift to the zero of the satellites. A model with another zero is too high or too low everywhere, and its errors contain that." : ""}` : "",
    `<b>Certain</b>: the test looks at the difference between both models at the same measurements, in blocks of 4 weeks. At most about 1 in ${1 / FALSE_CALL_SHARE} of such differences is due to chance. Two ranges that overlap can still have a certain winner, because the test is on the difference itself. It needs ${NEEDED_WEEKS} weeks with observations.`,
  ];
  return `${paragraphs.filter(Boolean).map((text) => `<p>${text}</p>`).join("")}
    <p><a href="../evaluation-methods/">How the scores are made</a></p>`;
}
