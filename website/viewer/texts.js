// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Numbers, dates and sentences as they are shown. `context` is the one of pictures.js.

import { cellAddress } from "./score-links.js";
import { canShow, needsMaps } from "./state.js";
import { REFERENCE_MAPS, mapOf } from "./variables.js";

const DAY_MILLISECONDS = 86400000;
const SATELLITES = {
  alg: "SARAL AltiKa", c2n: "CryoSat-2", h2b: "Haiyang-2B", s3a: "Sentinel-3A", s3b: "Sentinel-3B", s6a: "Sentinel-6A", swon: "SWOT nadir",
};

const countText = (count) => Math.round(count).toLocaleString("en");
const countOf = (count, word) => `${countText(count)} ${word}${count === 1 ? "" : "s"}`;
export const observationsText = (count) => countOf(count, "observation");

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
    <b>${layerText(layer)}</b>${scoresOf[layer]?.models.length === 0 ? "<small>Nothing measured</small>" : partOf(a, "a", layer) + partOf(b, "b", layer)}</button>`);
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

/** The group of a model in the menus. */
export const kindText = ({ method, resolution }) => `${methodText(method)}, ${resolution}`;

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

/** The days between the start of a forecast and the day it is for. */
export const aheadText = (lead) => `${countOf(Number(lead), "day")} ahead`;

/** In how many of the `measured` weeks of a period one of two models is closer, from the number for each. A period of one week has no number. */
export function closerText({ closer: [one, other], weeks, measured }, names) {
  if (one === other) return weeks === 1 ? "Same error" : `Each closer in ${one} of ${countOf(measured, "week")}`;
  return `${names[Number(other > one)]} closer${weeks === 1 ? "" : ` in ${Math.max(one, other)} of ${countOf(measured, "week")}`}`;
}

/** What a reader has to know when the number of weeks and the `errors` name different models. */
export const weeksNote = ({ closer, errors }) => ((closer[0] - closer[1]) * (errors[0] - errors[1]) > 0 ? "A few weeks with large errors weigh more in the average" : "");

// The scores of both models of the state, in its order, as the functions above need them.
function bothOf({ state: { a, b } }, { models, weeks, measured }) {
  const both = [a, b].map((name) => models.find((model) => model.name === name)).filter(Boolean);
  return { both, closer: both.map((model) => model.weeks), errors: both.map(({ error }) => error), weeks, measured };
}

/** Which model has the smaller error over a period, and in how many of its weeks one is closer. Empty for one forecast or one model, whose numbers are over the maps. */
export function answerText(context, scores) {
  const { both, ...given } = bothOf(context, scores);
  if (scores.weeks === 1) return "";
  if (!scores.observations) return "<b>Nothing was measured here</b>";
  if (both.length < 2) return "";
  const names = both.map(({ name }) => context.label(name));
  const counted = closerText(given, names).replace(/^Each/, "each");
  const [one, other] = given.errors.map((error) => error.toFixed(DIGITS));
  if (one === other) return `<b>About the same error</b>, ${counted}`;
  const best = names[Number(given.errors[1] < given.errors[0])];
  return `<b>${best} has the smaller error</b>, ${counted.replace(`${best} `, "")}`;
}

// Two models can differ in the third decimal only.
const PROOF_DIGITS = 3;

/** What is behind the errors of the two models: in how many weeks each is closer, and what was measured. */
export function proofText(context, scores) {
  if (!scores?.models.length) return "";
  const { state, variable, area, label } = context;
  const { both, ...given } = bothOf(context, scores);
  const hasWeeks = scores.weeks > 1 && both.length > 1;
  const numberOf = (value) => value.toFixed(PROOF_DIGITS);
  const largest = Math.max(...given.errors);
  const barOf = ({ name, error }) => `<span class="bar ${name === state.a ? "a" : "b"}" style="--error:${((100 * error) / largest).toFixed(1)}%"></span>`;
  const linked = ({ name, error }) => {
    const address = cellAddress(context, name, error);
    return address ? `<a href="${address.replaceAll("&", "&amp;")}" title="In the score table">${numberOf(error)}</a>` : numberOf(error);
  };
  const rows = both.map((model) => `<tr><th>${label(model.name)}</th><td>${barOf(model)}</td><td>${linked(model)}</td><td>${hasWeeks ? `${model.weeks} of ${countOf(scores.measured, "week")}` : ""}</td></tr>`);
  const note = hasWeeks ? weeksNote(given) : "";
  return `<table><thead><tr><th colspan="3">Average error (RMSE), ${variable.unit}</th><th>${hasWeeks ? "Closer in" : ""}</th></tr></thead><tbody>${rows.join("")}</tbody></table>
    ${note && `<p>${note}</p>`}<small>${[observationsText(scores.observations) + (sourcesText(scores.instruments, context) || kindsText(context)), variableText(context), shortLabel(area), `day ${state.lead}`, periodText(context)].join(", ")}</small>`;
}

/** Why there are no numbers over a longer period. */
const NO_YEAR_TEXT = "Current speed is not in the published scores. It has numbers for one forecast only.";

/** Why a view cannot show the choice, empty when it can. */
export function missingText({ view, variable, layer, a, b }) {
  const reference = ["errors", "closer"].includes(view) && [a, b].find((name) => REFERENCE_MAPS[name]);
  if (reference) return `${REFERENCE_MAPS[reference]} is not a forecast.`;
  if (canShow({ view, variable, layer, a, b })) return "";
  return needsMaps(view) ? "These models have no forecast map at this depth." : NO_YEAR_TEXT;
}

/** What the choice cannot show, empty when nothing lacks. */
export const noteOf = ({ state: { view, from, to }, hasPeriods }) => (needsMaps(view) || hasPeriods || (from === to && view !== "closer") ? "" : NO_YEAR_TEXT);

/** What a reader may not know about the marks and the depths. */
export const GLOSSES = {
  "No forecast": "The model has no value here. Below the surface, most often because the sea is not this deep",
  Drifter: "A buoy that drifts with the current and measures near the surface",
  "Argo float": "A robot that measures temperature and salinity on its way up from the deep",
  "15m": "The drifters have a sail at 15 m, so they follow the current of that depth",
};

/** How the numbers are made, as a help text. */
export function helpOf({ state: { view }, variable }) {
  const paragraphs = [
    "<b>Average error</b>: the typical distance between forecast and measurement (RMSE). Smaller is better. Two models are compared at the measurements they share, which have errors of their own.",
    view === "errors" ? `<b>Bias</b>: the mean of the errors with their sign. Too high and too low can cancel, so a square with little bias can still have large errors.${variable.hasOwnZero ? " All models get the same shift to the zero of the satellites. A model with another zero is too high or too low everywhere, and its errors contain that." : ""}` : "",
    "<b>Closer</b>: each week with observations counts for the model with the smaller error there. The more weeks one model wins, the stronger its colour. A few weeks with large errors weigh more in the average error, so the two can name different models.",
  ];
  return `${paragraphs.filter(Boolean).map((text) => `<p>${text}</p>`).join("")}
    <p><a href="../evaluation-methods/">How the scores are made</a></p>`;
}
