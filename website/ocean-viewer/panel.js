// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The numbers beside the map. Every function fills one section, and keeps its numbers for the download.
// `context` is `{ state, variable, catalog, area, models, label }`, `models` those with the chosen lead day.

import { chartTable, legend, lineChart, table } from "./charts.js";
import { addressOf } from "./state.js";
import { blockMean, blockSums, columnSums, largestErrors, rankModels, range, shareDifference, total } from "./statistics.js";
import { areaOf, boxText, cellBox, latitudeText, longitudeText } from "./variables.js";

const LARGEST_COUNT = 10;
const DOWNLOAD_COLUMNS = ["section", "area", "variable", "layer", "lead_day", "start_date", "model", "quantity", "value", "low", "high", "observations", "unit"];
const SATELLITES = {
  alg: "SARAL AltiKa", c2n: "CryoSat-2", h2b: "Haiyang-2B", s3a: "Sentinel-3A", s3b: "Sentinel-3B", s6a: "Sentinel-6A", swon: "SWOT nadir",
};
const downloadRows = new Map();
const section = (name) => document.getElementById(name);
const root = (squared, count) => (count ? Math.sqrt(squared / count) : NaN);

const countText = (count) => Math.round(count).toLocaleString("en");
export const observationsText = (count) => `${countText(count)} observation${count === 1 ? "" : "s"}`;
const percent = (value) => `${(value * 100).toFixed(1)} %`;

export function biasText(value, { unit, digits }) {
  const rounded = Math.abs(value).toFixed(digits);
  return `${rounded} ${unit}${Number(rounded) ? ` too ${value > 0 ? "high" : "low"}` : ""}`;
}

// The sum of the rounded numbers, so that the forecast, observation and error shown agree to the last digit.
const forecastNumber = (observed, error, digits) => (Number(observed.toFixed(digits)) + Number(error.toFixed(digits))).toFixed(digits);

/** The forecast at an observation, with its error. */
export function forecastText(observed, error, { unit, digits }) {
  return `${forecastNumber(observed, error, digits)} ${unit}, ${biasText(error, { unit, digits })}`;
}

const markOf = (name, { a, b }) => ({ [a]: "a", [b]: "b" })[name] || "other";
const named = (name, { state, label }) => `<i class="mark ${markOf(name, state)}"></i>${label(name)}`;

function keep(name, { state, variable, area, label }, rows) {
  const common = { section: name, area: area.label, variable: variable.label, layer: state.layer, lead_day: state.lead, unit: variable.unit };
  downloadRows.set(name, rows.map((row) => ({ ...common, ...row, model: row.model && label(row.model) })));
}

export function clearSections(names) {
  names.forEach((name) => {
    section(name).innerHTML = "";
    if (section(`${name}-table`)) section(`${name}-table`).innerHTML = "";
    downloadRows.delete(name);
  });
}

// The chart takes the place of the empty div of its section. Its numbers go to the tables of "More".
function drawChart(name, title, chart) {
  section(name).querySelector("div").replaceWith(lineChart(chart));
  section(`${name}-table`).innerHTML = `<h3>${title}, as a table</h3><div class="scroll">${chartTable(chart)}</div>`;
}

export function showTitle({ state, variable, catalog, area }) {
  const dates = state.view === "year"
    ? `${catalog.start_dates.length} start dates, one a week in ${catalog.start_dates[0].slice(0, 4)}`
    : `the forecast started on ${state.start}`;
  section("panel-title").textContent = area.label;
  section("panel-explanation").textContent = `${variable.label}, ${variable.layers[state.layer]}. Forecast day ${state.lead}, ${dates}.
    The error is the typical distance between forecast and observation. Smaller is better.`;
}

function commonSetText({ state, variable, catalog, models, label }, observations) {
  if (state.view !== "year" || state.area !== "whole-ocean") return "";
  const { lead_days: leadDays, published } = catalog.layers[variable.name][state.layer];
  const scores = models.map((name) => ({ name, ...published[name][leadDays.indexOf(state.lead)] }));
  const missing = scores.filter(({ count }) => count !== observations.count);
  if (!missing.length) return "These are the published scores.";
  const changed = missing.filter(({ name, error }) => error.toFixed(variable.digits) !== observations.errors[name].toFixed(variable.digits));
  const left = observationsText(Math.max(...missing.map(({ count }) => count)) - observations.count);
  const effect = changed.map(({ name, error }) => `${label(name)} ${error.toFixed(variable.digits)} ${variable.unit}`).join(", ");
  return `Left out: ${left}, because a model has no value there. ${effect ? `The published scores on all observations are: ${effect}.` : "This changes no published score at the digits shown."}`;
}

// Sum of some cells for each start date shown: those of the year, or the chosen one.
function periodSums({ state, catalog }, table, cells) {
  const sums = columnSums(table, catalog.start_dates.length, cells);
  const chosen = catalog.start_dates.indexOf(state.start);
  return state.view === "year" ? sums : sums.slice(chosen, chosen + 1);
}

/** Ranking of all models, from the sums per cell and start date of one lead day. */
export function showRanking(context, { count, squared }) {
  const { state, variable, catalog, area, models, label } = context;
  const counts = periodSums(context, count, area.cells);
  const observations = total(counts);
  if (!observations) {
    section("ranking").innerHTML = "<h3>Ranking</h3><p>There is no observation in this area.</p>";
    downloadRows.delete("ranking");
    return;
  }
  const ranking = rankModels(Object.fromEntries(models.map((name) => [name, periodSums(context, squared[name], area.cells)])), counts);
  const number = (value) => value.toFixed(variable.digits);
  const isYear = state.view === "year";
  const isUncertain = ({ isCertain }, index) => index > 0 && isCertain === false;
  const gapText = (model, index) => (index ? `+${percent(model.gap)} ${isUncertain(model, index) ? "<em>not certain</em>" : ""}` : "");
  const rows = ranking.map((model, index) => [
    index + 1, named(model.name, context), number(model.error),
    ...(isYear ? [model.range ? `${number(model.range[0])} to ${number(model.range[1])}` : "too few dates"] : []),
    gapText(model, index),
  ]);
  const errors = Object.fromEntries(ranking.map(({ name, error }) => [name, error]));
  const stopped = catalog.models.filter(({ name }) => !models.includes(name)).map(({ name, last_lead_day: last }) => `${label(name)} stops at day ${last}.`);
  section("ranking").innerHTML = `<h3>Ranking on forecast day ${state.lead}${isYear ? "" : ", this start date only"}</h3>
    ${table(["", "Model", `Error (${variable.unit})`, ...(isYear ? ["95 % range"] : []), "Behind the first"], rows)}
    <p>${observationsText(observations)}, the same for every model. ${commonSetText(context, { count: observations, errors })} ${stopped.join(" ")}
    ${isYear ? "" : "One date says little about which model is best. There is no 95 % range for it."}
    ${ranking.some(isUncertain) ? `Not certain: the gap to ${label(ranking[0].name)} changes so much between periods of 4 weeks that it can be chance.` : ""}</p>`;
  keep("ranking", context, ranking.map(({ name, error, range: limits }) => ({
    model: name, quantity: "error", value: error, low: limits?.[0], high: limits?.[1], observations, start_date: isYear ? "" : state.start,
  })));
}

/** The part of each area in the difference between both models, always over the whole ocean. */
export function showDifference(context, { count, squared }) {
  const { state, catalog, label, variable } = context;
  const { a, b } = state;
  const sumsOf = (cells) => {
    const [observations, first, second] = [count, squared[a], squared[b]].map((sums) => total(periodSums(context, sums, cells)));
    return { count: observations, first, second };
  };
  const parts = Object.entries(catalog.areas).map(([name, { label: text }]) => ({ name, text, cells: areaOf(name, catalog).cells }));
  const taken = new Set(parts.flatMap(({ cells }) => cells));
  const allCells = areaOf("whole-ocean", catalog).cells;
  // Every observation is in one area today. This row keeps the sum at 100 % if a later one is not.
  const elsewhere = { name: "", text: "Elsewhere", cells: allCells.filter((cell) => !taken.has(cell)) };
  const whole = { ...sumsOf(allCells), name: "whole-ocean", text: "Whole ocean", share: 1 };
  if (!whole.count) {
    clearSections(["difference"]);
    return;
  }
  const { areas, cancels } = shareDifference([...parts, elsewhere].map((part) => ({ ...part, ...sumsOf(part.cells) })));
  const [better, worse] = whole.first < whole.second ? [a, b] : [b, a];
  const errorOf = (squares, observations) => root(squares, observations).toFixed(variable.digits);
  const linked = ({ name, text }) => (name ? `<a href="${addressOf({ ...state, area: name, position: "" })}" ${name === state.area ? 'aria-current="true"' : ""}>${text}</a>` : text);
  const rows = [...areas, whole].map((part) => [
    linked(part), errorOf(part.first, part.count), errorOf(part.second, part.count), countText(part.count), `${part.share > 0 ? "+" : ""}${percent(part.share)}`,
  ]);
  section("difference").innerHTML = `<h3>Where the difference comes from, whole ocean</h3>
    <p>${label(better)} has the smaller error over the whole ocean. Plus: ${label(better)} is closer in that area. Minus: ${label(worse)} is closer.
    The shares add up to 100 %, so the plus areas alone can be above. They are for squared errors, so large errors count most.</p>
    ${cancels ? "<p><b>Here the areas almost cancel out: each model is closer in some of them. The whole difference is small, so the shares of it are very large numbers.</b></p>" : ""}
    ${table(["Area", named(a, context), named(b, context), "Observations", "Share"], rows)}`;
  keep("difference", context, [...areas, whole].flatMap(({ text, count: observations, first, second, share }) => [
    { area: text, model: a, quantity: "error", value: root(first, observations), observations },
    { area: text, model: b, quantity: "error", value: root(second, observations), observations },
    { area: text, quantity: `share of the squared error difference, ${label(a)} and ${label(b)}`, value: 100 * share, observations, unit: "%" },
  ]));
}

// Error by start date, with the months below the chart and a link to each start date. `lines` is `[{ name, byStart }]`.
function startDatesChart({ state, variable, catalog, label }, lines, dateMap) {
  const { start_dates: starts } = catalog;
  const monthOf = (start) => new Date(start).toLocaleDateString("en-US", { month: "short", timeZone: "UTC" });
  // Every second month has a name, because twelve names touch each other on a phone.
  const isNamed = (start, before) => new Date(start).getUTCMonth() % 2 === 0 && (!before || monthOf(start) !== monthOf(before));
  return {
    series: lines.map(({ name, byStart }) => ({ label: label(name), kind: markOf(name, state), values: byStart })),
    horizontal: starts, axis: starts.map((start, index) => (isNamed(start, starts[index - 1]) ? monthOf(start) : "")),
    horizontalTitle: "Start date", unit: variable.unit, digits: variable.digits,
    links: starts.map((start) => addressOf({ ...state, view: "date", dateMap, start, position: "" })),
    chosen: state.view === "date" ? starts.indexOf(state.start) : -1,
  };
}

/** Error of both models in the area for each start date of the year. */
export function showStartDates(context, { count, squared }, compared) {
  const { state, catalog, area } = context;
  const { start_dates: starts } = catalog;
  const sums = (values) => columnSums(values, starts.length, area.cells);
  const counts = sums(count);
  const lines = compared.map((name) => ({ name, byStart: Array.from(sums(squared[name]), (value, index) => root(value, counts[index])) }));
  section("start-dates").innerHTML = "<h3>Error by start date</h3><p>Choose a date on the chart to see its maps. The dates are also in a table under More.</p><div></div>";
  drawChart("start-dates", "Error by start date", startDatesChart(context, lines, state.dateMap));
  keep("start dates", context, lines.flatMap(({ name, byStart }) => byStart.flatMap((value, index) => (
    Number.isFinite(value) ? [{ model: name, start_date: starts[index], quantity: "error", value, observations: counts[index] }] : []))));
}

/** Error by lead day, from the sums of the year. */
export function showLeadDays(context, year) {
  const { state, variable, catalog, area, label } = context;
  const { lead_days: leadDays } = catalog.layers[variable.name][state.layer];
  const sums = (values) => columnSums(values, leadDays.length, area.cells);
  const counts = sums(year.count);
  const forecasts = catalog.models.map(({ name }) => name);
  const series = forecasts.map((name) => ({
    name, label: label(name), kind: markOf(name, state),
    values: Array.from(sums(year.squared[name]), (value, index) => (value > 0 ? root(value, counts[index]) : NaN)),
  }));
  section("lead-days").innerHTML = "<h3>Error by forecast day, whole year</h3><div></div>";
  drawChart("lead-days", "Error by forecast day", { series, horizontal: leadDays, horizontalTitle: "Forecast day", unit: variable.unit, digits: variable.digits });
  keep("lead days", context, series.flatMap(({ name, values }) => values.flatMap((value, index) => (
    Number.isFinite(value) ? [{ model: name, lead_day: leadDays[index], quantity: "error", value, observations: counts[index] }] : []))));
}

/** Error of both models by depth layer. `years` holds the sums of the year of each layer. */
export function showDepthLayers(context, years) {
  const { state, variable, catalog, area, label } = context;
  const layers = Object.entries(years).map(([layer, year]) => {
    const leadDays = catalog.layers[variable.name][layer].lead_days;
    const sum = (values) => columnSums(values, leadDays.length, area.cells)[leadDays.indexOf(state.lead)];
    const observations = sum(year.count);
    const errors = Object.entries(year.squared).map(([name, values]) => ({ name, error: root(sum(values), observations) }));
    return { layer, observations, errors };
  });
  const largest = Math.max(...layers.flatMap(({ errors }) => errors.map(({ error }) => error || 0)));
  const bar = ({ name, error }) => (Number.isFinite(error)
    ? `<span class="bar"><i class="${markOf(name, state)}" style="width:${(60 * error) / largest}%"></i>${error.toFixed(variable.digits)}</span>`
    : "<span class=\"bar\">none</span>");
  section("depth-layers").innerHTML = `<h3>Error by depth on day ${state.lead}, whole year</h3>
    ${legend(Object.fromEntries(layers[0].errors.map(({ name }) => [markOf(name, state), label(name)])))}
    ${table(["Depth", `Error (${variable.unit})`, "Observations"],
    layers.map(({ layer, errors, observations }) => [
      `<a href="${addressOf({ ...state, layer })}">${variable.layers[layer]}</a>`, errors.map(bar).join(""), countText(observations)]))}`;
  keep("depth layers", context, layers.flatMap(({ layer, errors, observations }) => errors.map(({ name, error }) => (
    { model: name, layer, quantity: "error", value: error, observations }))));
}

/** One map cell: errors, average errors and the error of each start date. */
export function showCell(context, { count, squared, error: summed }) {
  clearSections(["cell"]);
  const { state, variable, catalog, label } = context;
  const { start_dates: starts } = catalog;
  const ofCell = (values) => columnSums(values, starts.length, [state.cell]);
  const counts = ofCell(count);
  const observations = total(counts);
  const place = boxText(cellBox(state.cell));
  const models = Object.keys(squared).map((name) => {
    const [errors, squares] = [ofCell(summed[name]), ofCell(squared[name])];
    const mean = blockMean(blockSums(squares), blockSums(counts));
    return {
      name, average: total(errors) / observations, error: root(total(squares), observations),
      limits: range(mean)?.map((value) => Math.sqrt(Math.max(0, value))),
      byStart: Array.from(squares, (value, index) => root(value, counts[index])),
    };
  });
  const number = (value) => value.toFixed(variable.digits);
  section("cell").innerHTML = `<h3>Map cell ${place}</h3><a class="close" href="${addressOf({ ...state, cell: "" })}">Close</a>
    ${observations ? `${table(["Model", `Error (${variable.unit})`, "95 % range", "On average"], models.map(({ name, error, limits, average }) => [
    named(name, context), number(error), limits ? limits.map(number).join(" to ") : "too few dates", biasText(average, variable)]))}
    <p>${observationsText(observations)} on day ${state.lead}, from ${counts.filter((value) => value > 0).length} start dates. Error by start date:</p>
    <div></div>` : "<p>There is no observation in this cell.</p>"}`;
  if (observations) drawChart("cell", `Error by start date, map cell ${place}`, startDatesChart(context, models, "points"));
  keep("cell", { ...context, area: { label: place } }, observations ? models.flatMap(({ name, error, limits, average, byStart }) => [
    { model: name, quantity: "error", value: error, low: limits?.[0], high: limits?.[1], observations },
    { model: name, quantity: "average error", value: average, observations },
    ...byStart.flatMap((value, index) => (Number.isFinite(value) ? [{ model: name, start_date: starts[index], quantity: "error", value, observations: counts[index] }] : [])),
  ]) : []);
}

export function instrumentText(instrument, platform) {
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

/** The observations of one date with the error of one model, like the largest errors of the yearly files. */
export function recordsOf(matchups, model, start) {
  const columns = ["latitude", "longitude", "depth", "time", "observation", "platform", "instrument"];
  return Array.from(matchups.errors[model], (error, index) => ({
    start, error, ...Object.fromEntries(columns.map((column) => [column, matchups[column][index]])),
  })).filter(({ error }) => Number.isFinite(error));
}

/** The largest errors of `records`, one for each float, drifter or satellite track of a start date. */
export function showLargestErrors(context, records, model, place, onRecord) {
  const { state, variable, label } = context;
  const isYear = state.view === "year";
  const largest = largestErrors(records, LARGEST_COUNT);
  const number = (value) => value.toFixed(variable.digits);
  const depthText = ({ depth }) => (depth ? `, ${depth.toFixed(1)} m deep` : "");
  section("largest-errors").innerHTML = `<h3>Largest errors of ${label(model)}, ${isYear ? "whole year" : "this start date"}, ${place}</h3>${largest.length ? `
    <p>One line for each float, drifter or satellite track${isYear ? " and start date" : ""}. Choose a place to see it on the map${isYear ? " of that date" : ""}.</p>
    ${table([`Error (${variable.unit})`, "Observed", "Forecast", "Instrument", "Place and time"], largest.map((record) => [
    `${record.error > 0 ? "+" : ""}${number(record.error)}`, number(record.observation), forecastNumber(record.observation, record.error, variable.digits),
    `${instrumentText(record.instrument, record.platform)}${depthText(record)}`,
    `<button type="button">${latitudeText(record.latitude)}, ${longitudeText(record.longitude)}</button><br>${timeText(record.start, record.time)}`,
  ]))}` : "<p>There is no observation in this area.</p>"}`;
  section("largest-errors").querySelectorAll("button").forEach((button, index) => button.addEventListener("click", () => onRecord(largest[index])));
  keep("largest errors", context, largest.map(({ latitude, longitude, start, error }) => ({
    model, start_date: start, quantity: "forecast minus observation", value: error, area: `${latitude.toFixed(4)} ${longitude.toFixed(4)}`, observations: 1,
  })));
}

function download() {
  const quoted = (value) => (/[",\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value);
  const textOf = (value) => quoted(String(typeof value === "number" && !Number.isInteger(value) ? Number(value.toPrecision(6)) : value ?? ""));
  const lines = [...downloadRows.values()].flat().map((row) => DOWNLOAD_COLUMNS.map((column) => textOf(row[column])).join(","));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([[DOWNLOAD_COLUMNS.join(","), ...lines, ""].join("\n")], { type: "text/csv" }));
  link.download = "oceanbench-viewer.csv";
  link.click();
  URL.revokeObjectURL(link.href);
}

export function showSources({ catalog }) {
  section("sources").innerHTML = `<h3>Where the numbers come from</h3>
    <p>Each forecast is read at the place and time of real observations: satellites for sea level, drifters and Argo floats for the rest.
    The error is the root mean square of forecast minus observation. The 95 % range compares periods of 4 weeks.
    Two models are compared on the same observations, so a difference can be certain although their ranges overlap.
    Observations: version ${catalog.source.version}. <a href="../evaluation-methods/">How the scores are made</a></p>
    <button type="button">Download CSV</button>`;
  section("sources").querySelector("button").addEventListener("click", download);
}
