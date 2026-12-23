// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Numbers, dates and sentences as they are shown. `context` is the one of pictures.js.

import { cellAddress } from "./score-links.js";
import { canShow, needsMaps } from "./state.js";
import { FALSE_CALL_SHARE, NEEDED_WEEKS } from "./statistics.js";
import { REFERENCE_MAPS, VARIABLES, mapOf } from "./variables.js";

const DAY_MILLISECONDS = 86400000;
const SATELLITES = {
  alg: "SARAL AltiKa", c2n: "CryoSat-2", h2b: "Haiyang-2B", s3a: "Sentinel-3A", s3b: "Sentinel-3B", s6a: "Sentinel-6A", swon: "SWOT nadir",
};

const countText = (count) => Math.round(count).toLocaleString("en");
const countOf = (count, word) => `${countText(count)} ${word}${count === 1 ? "" : "s"}`;
export const observationsText = (count) => countOf(count, "observation");

/** A share in words. One that is not zero is never written as zero, nor the rest as all. */
export function shareText(share) {
  if (share > 0 && share < 0.01) return "under 1 %";
  return share < 1 && share > 0.99 ? "over 99 %" : `${Math.round(100 * share)} %`;
}

/** Why the scores of a period name no winner. */
export function fewText({ reason, observations, weeks }) {
  if (reason === "observations") return `Only ${observationsText(observations)}, too few to compare models`;
  if (reason === "instruments") return "Only one instrument, too few to compare models";
  return reason ? `Not tested (${countOf(weeks, "week")} with data, the test needs ${NEEDED_WEEKS})` : "";
}

const SHORT = { day: "numeric", month: "short", year: "numeric" };

/** The start dates of the numbers in words. */
export function periodText({ catalog: { start_dates: starts }, period: [first, last] }) {
  if (first === last) return `forecast from ${dateText(starts[first], 0, SHORT)}`;
  if (last - first === starts.length - 1) return starts[0].slice(0, 4);
  const isOneYear = starts[first].slice(0, 4) === starts[last].slice(0, 4);
  return `${dateText(starts[first], 0, isOneYear ? { ...SHORT, year: undefined } : SHORT)} to ${dateText(starts[last], 0, SHORT)}`;
}

// The decimals of the published score tables.
const DIGITS = 2;

export const numberText = (value, { unit }) => (Number.isFinite(value) ? `${value.toFixed(DIGITS)}\u00a0${unit}` : "no value");

export function biasText(value, { unit }) {
  const size = Math.abs(value).toFixed(DIGITS);
  return `${size} ${unit}${Number(size) ? ` too ${value > 0 ? "high" : "low"}` : ""}`;
}

const rounded = (value) => Number(value.toFixed(DIGITS));

/** The forecast at an observation. The rounded numbers shown agree to the last digit. */
export const forecastAt = (observed, error) => rounded(rounded(observed) + rounded(error));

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

/** The depth of a layer by its name on the Scores page. */
export const layerText = (layer) => (layer === "surface" ? "Surface" : layer.replace("m", "\u00a0m"));

/** The depths of a variable from the surface down, with the error of both models once `scoresOf` has them. */
export function depthsText({ state: { a, b, layer: chosen }, variable }, scoresOf) {
  const errorOf = (name, layer) => scoresOf[layer]?.models.find((model) => model.name === name)?.error;
  const layers = Object.keys(variable.layers);
  const largest = Math.max(...layers.flatMap((layer) => [errorOf(a, layer), errorOf(b, layer)]).filter(Number.isFinite));
  const partOf = (name, side, layer) => {
    const error = errorOf(name, layer);
    return Number.isFinite(error) ? `<i class="${side}" style="width:${((100 * error) / largest).toFixed(1)}%"></i><span>${error.toFixed(DIGITS)}</span>` : "<i></i><span></span>";
  };
  const rows = layers.map((layer, index) => `<button type="button" value="${layer}" aria-pressed="${layer === chosen}" title="${variable.layers[layer]}" style="--deep:${index}">
    <b>${layerText(layer)}</b>${scoresOf[layer]?.models.length === 0 ? "<small>Too few observations</small>" : partOf(a, "a", layer) + partOf(b, "b", layer)}</button>`);
  return `${rows.join("")}<small>Average error (RMSE), ${variable.unit}</small>`;
}

/** The variable with its depth. Sea level has none. */
export function variableText({ state: { layer }, variable: { label, mapDepth } }) {
  if (!mapDepth) return label;
  return layer === "surface" ? `Surface ${label.toLowerCase()}` : `${label}, ${layerText(layer)}`;
}

/** The variable with the depth of the forecast map, which is one level of the layer. */
export function mapText(context) {
  const { depth } = mapOf(context.variable, context.state.layer);
  return depth ? `${context.variable.label} at ${depth}\u00a0m` : variableText(context);
}

/** The name of an area without its explanation. */
export const shortLabel = ({ label }) => label.split(",")[0];

/** The title of the page for those who do not see the map. */
export function titleOf(context) {
  const { state, area } = context;
  const when = needsMaps(state.view) ? dayText(state.start, state.lead) : `day ${state.lead}, ${periodText(context)}`;
  return `${(needsMaps(state.view) ? mapText : variableText)(context)}, ${shortLabel(area)}, ${when}`;
}

/** The place of an area as a sentence needs it. */
export function placeText({ label }) {
  return `the ${["Whole ocean", "Map area", "Drawn area"].includes(label) ? label.toLowerCase() : shortLabel({ label })}`;
}

/** What makes the forecasts of a model, from the method in the table of the models. */
export const methodText = (method = "") => ({ "ML-based": "AI model", "Physics-based": "Physical model" })[method] || method;

/** The group of a model in the menus. The mean of many forecasts is smoother than one forecast, so it is named. */
export function kindText({ method, resolution, forecast_type: type = "" }) {
  const members = type.match(/^Ensemble mean \((\d+) members\)$/)?.[1];
  return `${methodText(method)}, ${resolution}${members ? `, mean of ${members} forecasts` : ""}`;
}

const UNKNOWN_SOURCE = "Source not known";
const DRIFTER_LAYERS = ["surface", "0-5m", "15m"];

/** The marks and names of the instruments of a layer. Drifters measure near the surface only. */
export const kindsOf = ({ state: { layer }, variable: { measuredBy } }) => measuredBy.filter(([, name]) => name !== "Drifter" || DRIFTER_LAYERS.includes(layer));

/** How many instruments made some observations, empty when that is not known. */
export function sourcesText(count, context) {
  if (!count) return "";
  const kinds = kindsOf(context);
  return ` from ${countOf(count, kinds.length > 1 ? "instrument" : kinds[0][1].split(" ").at(-1).toLowerCase())}`;
}

const errorOf = (name, scores) => scores?.models.find((model) => model.name === name)?.error;

/** The line under the name of a model: how far off it is. */
export function modelText(name, { state: { lead }, variable, models }, scores) {
  if (REFERENCE_MAPS[name]) return "not a forecast";
  if (!models.includes(name)) return `no forecast for day ${lead}`;
  const error = errorOf(name, scores);
  if (!Number.isFinite(error)) return scores ? "nothing measured here" : "";
  return `<b>${numberText(error, variable)}</b> error`;
}

/** What made some observations, when their instruments have no count. */
const kindsText = (context) => ` by ${kindsOf(context).map(([, name]) => `${name[0] === "A" ? name : name.toLowerCase()}s`).join(" and ")}`;

/** Whether the choice compares two models over a period, which one sentence sums up. */
export const hasAnswer = ({ hasPeriods, period: [first, last], models, state: { a, b } }) => hasPeriods && first !== last && [a, b].every((name) => models.includes(name));

/** The days between the start of a forecast and the day it is for. */
export const aheadText = (lead) => `${countOf(Number(lead), "day")} ahead`;

const uncapital = (text) => text.replace(/^./, (letter) => letter.toLowerCase());

/** What the numbers of a period say in one sentence, which is true without the rest of the page. */
export function answerText(context, scores) {
  const { state: { a, b, area: areaName, lead }, label, area, period: [first, last], catalog } = context;
  const { winner, observations, instruments } = scores;
  if (!observations) return "<b>Nothing was measured here</b>";
  const isWholeYear = last - first === catalog.start_dates.length - 1;
  const choice = [variableText(context), areaName !== "whole-ocean" && shortLabel(area), !isWholeYear && periodText(context), aheadText(lead)].filter(Boolean).join(", ");
  const answer = winner ? `${label(winner)} is closer to real measurements than ${label(winner === a ? b : a)}` : `no certain difference between ${label(a)} and ${label(b)}`;
  return `<b>${choice}: ${uncapital(fewText(scores)) || answer}</b><small>${["Past forecasts", isWholeYear && yearOf(catalog), countOf(observations, "measurement") + sourcesText(instruments, context)].filter(Boolean).join(", ")}</small>`;
}

/** How many observations are behind the numbers. */
export function basisText(context, scores) {
  if (!scores?.observations) return "";
  const sources = sourcesText(scores.instruments, context);
  const { state: { view, from, to }, period: [first, last] } = context;
  const isOther = needsMaps(view) ? first !== last : first === last && from !== to;
  const when = isOther ? `, ${periodText(context)}` : "";
  // The map is one depth, the numbers are those of the layer.
  const where = needsMaps(view) && mapOf(context.variable, context.state.layer).depth ? `, ${layerText(context.state.layer)}` : "";
  return `<span${sources ? ' title="Each reading counts"' : ""}>${observationsText(scores.observations)}${sources}${where}${when}</span>`;
}

// The ranges of two models can differ in the third decimal only.
const PROOF_DIGITS = 3;

/** The proof behind the errors of the two models: their ranges, whether the difference is certain, and what was measured. */
export function proofText(context, scores) {
  if (!scores?.models.length) return "";
  const { state, variable, area, label } = context;
  const { models, winner } = scores;
  const numberOf = (value) => value.toFixed(PROOF_DIGITS);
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
    ${verdict ? `<p>${verdict}</p>` : ""}<small>${[observationsText(scores.observations) + (sourcesText(scores.instruments, context) || kindsText(context)), variableText(context), shortLabel(area), `day ${state.lead}`, periodText(context)].join(", ")}</small>`;
}

/** What "certain" means everywhere on the page. */
const CERTAIN_TEXT = `Certain means that at most about 1 in ${1 / FALSE_CALL_SHARE} of such differences is due to chance, in a paired test of blocks of 4 weeks.`;

/** Why there are no numbers over a longer period. */
export const NO_YEAR_TEXT = "Current speed is not in the published scores. It has numbers for one forecast only.";

/** Why a view cannot show the choice, empty when it can. */
export function missingText({ view, variable, layer, a, b }) {
  const reference = ["errors", "closer"].includes(view) && [a, b].find((name) => REFERENCE_MAPS[name]);
  if (reference) return `${REFERENCE_MAPS[reference]} is not a forecast.`;
  if (canShow({ view, variable, layer, a, b })) return "";
  return needsMaps(view) ? "These models have no forecast map at this depth." : NO_YEAR_TEXT;
}

/** What the choice cannot show, and `choice` with the `changes` that show more, if any. Null when nothing lacks. */
export function noteOf(context) {
  const { state: { view, from, to }, catalog } = context;
  const { start_dates: starts } = catalog;
  if (!context.hasPeriods) return from !== to || view === "closer" ? { text: NO_YEAR_TEXT } : null;
  if (view !== "closer" || from !== to) return null;
  return { text: fewText({ reason: "weeks", weeks: 1 }), choice: `All ${yearOf(catalog)}`, changes: { from: starts[0], to: starts.at(-1) } };
}

/** What a reader may not know about the marks and the depths. */
export const GLOSSES = {
  "No forecast": "The model has no value here. Below the surface, most often because the sea is not this deep",
  Drifter: "A buoy that drifts with the current and measures near the surface",
  "Argo float": "A robot that measures temperature and salinity on its way up from the deep",
  "15m": "The drifters have a sail at 15 m, so they follow the current of that depth",
};

/** How the numbers are made, as a help text. */
export function helpOf({ state: { view, a, b }, variable, area, label }, [first, second] = []) {
  const shares = first >= 0 ? ` In ${placeText(area)}, ${shortLabel({ label: label(a) })} is closer for certain in ${shareText(first)} of the squares with enough measurements, ${shortLabel({ label: label(b) })} in ${shareText(second)}.` : "";
  const paragraphs = [
    "<b>Average error</b>: the typical distance between forecast and measurement (RMSE). Smaller is better. Two models are compared at the measurements they share, which have errors of their own.",
    view === "errors" ? `<b>Bias</b>: the mean of the errors with their sign. Too high and too low can cancel, so a square with little bias can still have large errors.${variable.hasOwnZero ? " All models get the same shift to the zero of the satellites. A model with another zero is too high or too low everywhere, and its errors contain that." : ""}` : "",
    `<b>Certain</b>: a paired test of the two errors at the same measurements, in blocks of 4 weeks, with all squares of a map judged together. At most about 1 in ${1 / FALSE_CALL_SHARE} of such differences is due to chance. The ranges of two models can overlap and the difference still be certain. The test needs ${NEEDED_WEEKS} weeks with measurements and more than one instrument.${shares}`,
  ];
  return `${paragraphs.filter(Boolean).map((text) => `<p>${text}</p>`).join("")}
    <p><a href="../evaluation-methods/">How the scores are made</a></p>`;
}
