// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The numbers beside the map, one tab at a time. Every part also keeps its numbers for the download.
// `context` is `{ state, variable, catalog, area, models, label }`, `models` those with the chosen lead day.
// A row with `data-detail` shows this text in the last line of its tab, a link with `data-area` shows its area on the map.

import { chartTable, legend, lineChart, table } from "./charts.js";
import { loadLargestErrors, loadMatchups, loadSums } from "./data.js";
import { addressOf } from "./state.js";
import { columnSums, largestErrors, rankModels, shareDifference, total } from "./statistics.js";
import { areaOf, isInside, latitudeText, longitudeText } from "./variables.js";

const LARGEST_COUNT = 5;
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

const markOf = (name, { a, b }) => ({ [a]: "a", [b]: "b" })[name] || "other";
const named = (name, { state, label }) => `<i class="mark ${markOf(name, state)}"></i>${label(name)}`;

function keep(name, { state, variable, area, label }, rows) {
  const common = { section: name, area: area.label, variable: variable.label, layer: state.layer, lead_day: state.lead, unit: variable.unit };
  downloadRows.set(name, rows.map((row) => ({ ...common, ...row, model: row.model && label(row.model) })));
}

const say = (name, text) => { section(name).innerHTML = `<p>${text}</p>`; };
const rowOf = (cells, detail, attributes = "") => `<tr tabindex="0" data-detail="${detail}" ${attributes}>${cells.map((cell) => `<td>${cell}</td>`).join("")}</tr>`;
const detailLine = (text) => `<p class="detail" data-usual="${text}">${text}</p>`;

// The published scores are on all observations. They are shown when they differ at the digits shown.
function publishedText({ state, variable, catalog, models, label }, ranking) {
  if (state.view !== "year" || state.area !== "whole-ocean") return "";
  const { lead_days: leadDays, published } = catalog.layers[variable.name][state.layer];
  const scoreOf = (name) => published[name][leadDays.indexOf(state.lead)].error.toFixed(variable.digits);
  const changed = ranking.filter(({ name, error }) => models.includes(name) && scoreOf(name) !== error.toFixed(variable.digits));
  return changed.length ? `Published score, with observations that another model lacks: ${changed.map(({ name }) => `${label(name)} ${scoreOf(name)}`).join(", ")}.` : "";
}

// Sum of some cells for each start date shown: those of the year, or the chosen one.
function periodSums({ state, catalog }, sums, cells) {
  const byStart = columnSums(sums, catalog.start_dates.length, cells);
  const chosen = catalog.start_dates.indexOf(state.start);
  return state.view === "year" ? byStart : byStart.slice(chosen, chosen + 1);
}

function showRanking(context, { count, squared }) {
  const { state, variable, catalog, area, models, label } = context;
  const counts = periodSums(context, count, area.cells);
  const observations = total(counts);
  if (!observations) {
    say("ranking", "There is no observation in this area.");
    return;
  }
  const ranking = rankModels(Object.fromEntries(models.map((name) => [name, periodSums(context, squared[name], area.cells)])), counts);
  const number = (value) => value.toFixed(variable.digits);
  const largest = Math.max(...ranking.map(({ error }) => error));
  const isUncertain = ({ isCertain }, index) => index > 0 && isCertain === false;
  const rows = ranking.map((model, index) => {
    const behind = index ? `${percent(model.gap)} more than ${label(ranking[0].name)}${isUncertain(model, index) ? ", not certain" : ""}.` : "Smallest error.";
    const limits = model.range ? ` 95 % range ${model.range.map(number).join(" to ")} ${variable.unit}.` : "";
    const bar = `<span class="bar ${markOf(model.name, state)} ${isUncertain(model, index) ? "uncertain" : ""}" style="width:${(100 * model.error) / largest}%"></span>`;
    return rowOf([named(model.name, context), bar, number(model.error)], `${behind}${limits}`);
  });
  const stopped = catalog.models.filter(({ name }) => !models.includes(name)).map(({ name, last_lead_day: last }) => `${label(name)} stops at day ${last}.`);
  const notes = [ranking.some(isUncertain) ? '<span class="bar other uncertain"></span> Gap to the first is not certain.' : "", ...stopped, publishedText(context, ranking)];
  section("ranking").innerHTML = `<table><thead><tr><th>Model</th><th></th><th>Error (${variable.unit})</th></tr></thead><tbody>${rows.join("")}</tbody></table>
    ${detailLine(`${observationsText(observations)}, ${state.view === "year" ? `${catalog.start_dates.length} start dates` : "one start date"}.`)}
    ${notes.filter(Boolean).map((note) => `<p class="note">${note}</p>`).join("")}`;
  keep("ranking", context, ranking.map(({ name, error, range: limits }) => ({
    model: name, quantity: "error", value: error, low: limits?.[0], high: limits?.[1], observations, start_date: state.view === "year" ? "" : state.start,
  })));
}

// The part of each area in the difference between both models, always over the whole ocean.
function showWhere(context, { count, squared }) {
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
    say("where", "There is no observation.");
    return;
  }
  const { areas, cancels } = shareDifference([...parts, elsewhere].map((part) => ({ ...part, ...sumsOf(part.cells) })));
  const errorOf = (squares, observations) => root(squares, observations).toFixed(variable.digits);
  const largest = Math.max(...areas.map(({ share }) => Math.abs(share)));
  const row = (part) => {
    const { name, text, first, second, share, count: observations } = part;
    const closer = first < second ? a : b;
    const isWhole = name === "whole-ocean";
    const bar = isWhole ? "" : `<span class="share"><i class="${markOf(closer, state)}" style="width:${(50 * Math.abs(share)) / largest}%"></i></span>`;
    const [shortName] = text.split(",");
    const linked = name ? `<a href="${addressOf({ ...state, area: name, position: "" })}" data-area="${name}" ${name === state.area ? 'aria-current="true"' : ""}>${shortName}</a>` : shortName;
    const part100 = isWhole ? "" : ` ${share > 0 ? "+" : ""}${percent(share)} of the whole difference.`;
    return `<tr data-detail="${text}: ${label(closer)} is closer.${part100} ${observationsText(observations)}.">${
      [linked, errorOf(first, observations), errorOf(second, observations), bar].map((cell) => `<td>${cell}</td>`).join("")}</tr>`;
  };
  section("where").innerHTML = `<table><thead><tr><th>Error (${variable.unit})</th><th>${named(a, context)}</th><th>${named(b, context)}</th><th>Share</th></tr></thead>
    <tbody>${[...areas, whole].map(row).join("")}</tbody></table>
    ${detailLine(`Bars: share in the difference, on the side of the closer model.${cancels ? " Here the areas almost cancel out." : ""}`)}`;
  keep("difference", context, [...areas, whole].flatMap(({ text, count: observations, first, second, share }) => [
    { area: text, model: a, quantity: "error", value: root(first, observations), observations },
    { area: text, model: b, quantity: "error", value: root(second, observations), observations },
    { area: text, quantity: `share of the squared error difference, ${label(a)} and ${label(b)}`, value: 100 * share, observations, unit: "%" },
  ]));
}

// Error of both models for each start date of the year, with a link to each date.
function startDatesChart(context, { count, squared }) {
  const { state, variable, catalog, area, label } = context;
  const { start_dates: starts } = catalog;
  const sums = (values) => columnSums(values, starts.length, area.cells);
  const counts = sums(count);
  const lines = Object.keys(squared).map((name) => ({ name, byStart: Array.from(sums(squared[name]), (value, index) => root(value, counts[index])) }));
  const monthOf = (start) => new Date(start).toLocaleDateString("en-US", { month: "short", timeZone: "UTC" });
  // Every second month has a name, because twelve names touch each other on a phone.
  const isNamed = (start, before) => new Date(start).getUTCMonth() % 2 === 0 && (!before || monthOf(start) !== monthOf(before));
  keep("start dates", context, lines.flatMap(({ name, byStart }) => byStart.flatMap((value, index) => (
    Number.isFinite(value) ? [{ model: name, start_date: starts[index], quantity: "error", value, observations: counts[index] }] : []))));
  return {
    series: lines.map(({ name, byStart }) => ({ label: label(name), kind: markOf(name, state), values: byStart })),
    horizontal: starts, axis: starts.map((start, index) => (isNamed(start, starts[index - 1]) ? monthOf(start) : "")),
    horizontalTitle: "Start date", unit: variable.unit, digits: variable.digits,
    links: starts.map((start) => addressOf({ ...state, view: "date", start, position: "" })),
    chosen: state.view === "date" ? starts.indexOf(state.start) : -1,
  };
}

// Error of every model for each lead day, over the year.
function leadDaysChart(context, { count, squared }) {
  const { state, variable, catalog, area, label } = context;
  const { lead_days: leadDays } = catalog.layers[variable.name][state.layer];
  const sums = (values) => columnSums(values, leadDays.length, area.cells);
  const counts = sums(count);
  const series = catalog.models.map(({ name }) => ({
    name, label: label(name), kind: markOf(name, state),
    values: Array.from(sums(squared[name]), (value, index) => (value > 0 ? root(value, counts[index]) : NaN)),
  }));
  keep("lead days", context, series.flatMap(({ name, values }) => values.flatMap((value, index) => (
    Number.isFinite(value) ? [{ model: name, lead_day: leadDays[index], quantity: "error", value, observations: counts[index] }] : []))));
  return {
    series, horizontal: leadDays, horizontalTitle: "Forecast day", unit: variable.unit, digits: variable.digits,
    links: leadDays.map((lead) => addressOf({ ...state, lead })), chosen: leadDays.indexOf(state.lead),
  };
}

// The charts, and the same numbers as tables behind More.
function showWhen(context, ofStarts, year) {
  const charts = [
    ...(Object.keys(ofStarts.squared).length ? [["Error by start date", startDatesChart(context, ofStarts)]] : []),
    ["Error by forecast day, whole year", leadDaysChart(context, year)],
  ];
  section("when").replaceChildren(...charts.flatMap(([title, chart]) => [Object.assign(document.createElement("h3"), { textContent: `${title} (${chart.unit})` }), lineChart(chart)]));
  section("chart-tables").innerHTML = charts.map(([title, chart]) => `<h3>${title}</h3><div class="scroll">${chartTable(chart)}</div>`).join("");
}

// Error of both models by depth layer. `years` holds the sums of the year of each layer.
function showDepthLayers(context, years) {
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
    ? `<span class="valued"><span class="bar ${markOf(name, state)}" style="width:${(60 * error) / largest}%"></span>${error.toFixed(variable.digits)}</span>`
    : '<span class="valued">none</span>');
  section("depth-layers").innerHTML = `<h3>Error by depth on day ${state.lead}, whole year</h3>
    ${legend(Object.fromEntries(layers[0].errors.map(({ name }) => [markOf(name, state), label(name)])))}
    ${table(["Depth", `Error (${variable.unit})`, "Observations"],
    layers.map(({ layer, errors, observations }) => [
      `<a href="${addressOf({ ...state, layer })}">${variable.layers[layer]}</a>`, errors.map(bar).join(""), countText(observations)]))}`;
  keep("depth layers", context, layers.flatMap(({ layer, errors, observations }) => errors.map(({ name, error }) => (
    { model: name, layer, quantity: "error", value: error, observations }))));
}

// The observations of one date with the error of one model, like the largest errors of the yearly files.
export function recordsOf(matchups, model, start) {
  const columns = ["latitude", "longitude", "depth", "time", "observation", "platform", "instrument"];
  return Array.from(matchups.errors[model] || [], (error, index) => ({
    start, error, ...Object.fromEntries(columns.map((column) => [column, matchups[column][index]])),
  })).filter(({ error }) => Number.isFinite(error));
}

// The yearly files hold the largest errors for each named area only.
async function recordsOfPlace({ state, variable, area, catalog }, model) {
  const { view, layer, lead, start } = state;
  if (view === "date") {
    const matchups = await loadMatchups([model], variable.name, layer, start, lead);
    const records = matchups ? recordsOf(matchups, model, start) : [];
    return [records.filter(({ longitude, latitude }) => area.boxes.some((box) => isInside(box, longitude, latitude))), area.label];
  }
  const records = (await loadLargestErrors(variable.name, layer, lead))[model];
  return catalog.areas[state.area] ? [records.filter((record) => record.area === state.area), area.label] : [records, "Whole ocean"];
}

// The largest errors, one for each float, drifter or satellite track of a start date.
function showWorst(context, records, model, place, onRecord) {
  const { variable } = context;
  const largest = largestErrors(records, LARGEST_COUNT);
  const number = (value) => `${value.toFixed(variable.digits)} ${variable.unit}`;
  if (!largest.length) {
    say("worst", "There is no observation in this area.");
    return;
  }
  const depthText = ({ depth }) => (depth ? `, ${depth.toFixed(1)} m deep` : "");
  section("worst").innerHTML = `<h3>${named(model, context)}, ${place.split(",")[0].replace(/^./, (first) => first.toLowerCase())}</h3><table><tbody>${largest.map((record) => (
    `<tr data-detail="Observed ${number(record.observation)}, forecast ${forecastNumber(record.observation, record.error, variable.digits)} ${variable.unit}${depthText(record)}, ${timeText(record.start, record.time)}.">
      <td>${record.error > 0 ? "+" : ""}${number(record.error)}</td>
      <td><button type="button">${latitudeText(record.latitude)}, ${longitudeText(record.longitude)}<small>${instrumentText(record.instrument, record.platform)}, start ${record.start}</small></button></td></tr>`)).join("")}
    </tbody></table>${detailLine("Choose one to see it on the map.")}`;
  section("worst").querySelectorAll("button").forEach((button, index) => button.addEventListener("click", () => onRecord(largest[index])));
  keep("largest errors", context, largest.map(({ latitude, longitude, start, error }) => ({
    model, start_date: start, quantity: "forecast minus observation", value: error, area: `${latitude.toFixed(4)} ${longitude.toFixed(4)}`, observations: 1,
  })));
}

/** The parts of the panel. Each one reads its files, and returns the function that shows them. */
export function panelOf(context, onRecord) {
  const { state, variable, catalog, models } = context;
  const { layer, lead, a, b } = state;
  const compared = [a, b].filter((name) => models.includes(name));
  const load = (part, names, ofLayer = layer) => loadSums(variable.name, ofLayer, part, { squared: names });
  downloadRows.clear();
  return {
    ranking: async () => { const sums = await load(lead, models); return () => showRanking(context, sums); },
    where: async () => {
      if (compared.length < 2) return () => say("where", "Choose two forecasts that reach this day.");
      const sums = await load(lead, compared);
      return () => showWhere(context, sums);
    },
    when: async () => {
      const [ofStarts, year] = await Promise.all([load(lead, compared), load("year", catalog.models.map(({ name }) => name))]);
      return () => showWhen(context, ofStarts, year);
    },
    worst: async () => {
      if (!compared.length) return () => say("worst", "Choose a forecast that reaches this day.");
      const [records, place] = await recordsOfPlace(context, compared[0]);
      return () => showWorst(context, records, compared[0], place, onRecord);
    },
    depths: async () => {
      const layers = Object.keys(variable.layers);
      if (layers.length < 2 || !compared.length) return () => { section("depth-layers").innerHTML = ""; };
      const years = await Promise.all(layers.map(async (name) => [name, await load("year", compared, name)]));
      return () => showDepthLayers(context, Object.fromEntries(years));
    },
  };
}

export function download() {
  const quoted = (value) => (/[",\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value);
  const textOf = (value) => quoted(String(typeof value === "number" && !Number.isInteger(value) ? Number(value.toPrecision(6)) : value ?? ""));
  const lines = [...downloadRows.values()].flat().map((row) => DOWNLOAD_COLUMNS.map((column) => textOf(row[column])).join(","));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([[DOWNLOAD_COLUMNS.join(","), ...lines, ""].join("\n")], { type: "text/csv" }));
  link.download = "oceanbench-viewer.csv";
  link.click();
  URL.revokeObjectURL(link.href);
}

/** What the numbers are, for the help of every map. */
export const numbersHelp = ({ source }) => `<p>The error is the typical distance between forecast and observation (root mean square). Smaller is better.
  Observations are satellites for sea level, drifters and Argo floats for the rest. All models are compared on the same observations.</p>
  <p>The 95 % range compares periods of 4 weeks. A gap can be certain although two ranges overlap. One date says little about which model is best.</p>
  <p>Observations: version ${source.version}. <a href="../evaluation-methods/">How the scores are made</a></p>`;
