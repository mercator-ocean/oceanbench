// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The drawer "All numbers": the ranking, the error of each forecast day and the areas. Every part keeps its numbers for
// the download. `context` is the one of pictures.js. A button with the name of a model chooses it as model B.

import { chartTable, lineChart } from "./charts.js";
import { loadSums } from "./data.js";
import { addressOf } from "./state.js";
import { MINIMUM_OBSERVATIONS, columnSums, rankModels, shareDifference, total } from "./statistics.js";
import { dateText, depthText, fewText, observationsText, yearOf } from "./texts.js";
import { areaOf } from "./variables.js";

const DOWNLOAD_COLUMNS = ["section", "area", "variable", "layer", "lead_day", "start_date", "model", "quantity", "value", "low", "high", "observations", "unit"];
const downloadRows = new Map();
const root = (squared, count) => (count ? Math.sqrt(squared / count) : NaN);
const markOf = (name, { a, b }) => ({ [a]: "a", [b]: "b" })[name] || "other";
const named = (name, { state, label }) => `<i class="mark ${markOf(name, state)}"></i>${label(name)}`;

function keep(name, { state, variable, area, label }, rows) {
  const common = { section: name, area: area.ring ? state.area : area.label, variable: variable.label, layer: state.layer, lead_day: state.lead, unit: variable.unit };
  downloadRows.set(name, rows.map((row) => ({ ...common, ...row, model: row.model && label(row.model) })));
}

const periodText = ({ state, catalog }) => (state.time === "year" ? `all ${yearOf(catalog)}` : `forecast from ${dateText(state.start)}`);

// The published scores are on all observations. They are shown when they differ at the digits shown.
function publishedText({ state, variable, catalog, models, label }, ranking) {
  if (state.time !== "year" || state.area !== "whole-ocean") return "";
  const { lead_days: leadDays, published } = catalog.layers[variable.name][state.layer];
  const scoreOf = (name) => published[name][leadDays.indexOf(state.lead)].error.toFixed(variable.digits);
  const changed = ranking.filter(({ name, error }) => models.includes(name) && scoreOf(name) !== error.toFixed(variable.digits));
  return changed.length ? `Published score, with observations that another model lacks: ${changed.map(({ name }) => `${label(name)} ${scoreOf(name)}`).join(", ")}.` : "";
}

// Sum of some cells for each start date shown: those of the year, or the chosen one.
function periodSums({ state, catalog }, sums, cells) {
  const byStart = columnSums(sums, catalog.start_dates.length, cells);
  const chosen = catalog.start_dates.indexOf(state.start);
  return state.time === "year" ? byStart : byStart.slice(chosen, chosen + 1);
}

// `exact` holds the numbers of a drawn shape in one week, which the sums of whole squares do not have.
function rankingOf(context, { count, squared }, exact) {
  if (exact) {
    const ranking = Object.entries(exact.errors).map(([name, error]) => ({ name, error }));
    return { observations: exact.count, ranking: ranking.sort((first, second) => first.error - second.error) };
  }
  const { area, models } = context;
  const counts = periodSums(context, count, area.cells);
  const sums = Object.fromEntries(models.map((name) => [name, periodSums(context, squared[name], area.cells)]));
  return { observations: total(counts), ranking: total(counts) ? rankModels(sums, counts) : [] };
}

function rankingPart(context, sums, exact) {
  const { state, variable, catalog, models, label } = context;
  const { observations, ranking } = rankingOf(context, sums, exact);
  if (!observations) return "<p>There is no observation in this area.</p>";
  const number = (value) => value.toFixed(variable.digits);
  const largest = Math.max(...ranking.map(({ error }) => error));
  // One week has too few blocks for the test, so there only the number of observations counts.
  const isFew = observations < MINIMUM_OBSERVATIONS || (state.time === "year" && ranking.some(({ isCertain }) => isCertain === null));
  const rows = ranking.map(({ name, error, range: limits, isCertain }, index) => {
    const isUncertain = index > 0 && isCertain === false;
    const bar = isFew ? "" : `<span class="bar ${markOf(name, state)} ${isUncertain ? "uncertain" : ""}" style="width:${(100 * error) / largest}%"></span>${isUncertain ? "<small>not certain</small>" : ""}`;
    const button = `<button type="button" value="${name}" aria-pressed="${[state.a, state.b].includes(name)}">${named(name, context)}</button>`;
    return `<tr><td>${button}</td><td>${bar}</td><td>${number(error)}${limits ? `<small>${limits.map(number).join(" to ")}</small>` : ""}</td></tr>`;
  });
  const stopped = catalog.models.filter(({ name }) => !models.includes(name)).map(({ name, last_lead_day: last }) => `${label(name)} stops at day ${last}.`);
  const notes = [
    isFew ? fewText(observations) : "", `Click a model to compare it with ${label(state.a)}.`,
    ranking.some(({ range: limits }) => limits) ? "Small numbers: 95 % range." : "",
    ranking.slice(1).some(({ isCertain }) => isCertain === false) ? "\"Not certain\": the gap to the first model could be due to chance." : "",
    ...stopped, publishedText(context, ranking),
  ];
  keep("ranking", context, ranking.map(({ name, error, range: limits }) => ({
    model: name, quantity: "error", value: error, low: limits?.[0], high: limits?.[1], observations, start_date: state.time === "year" ? "" : state.start,
  })));
  return `<table><thead><tr><th>Model</th><th colspan="2">Error (RMSE), ${variable.unit}, ${observationsText(observations)}</th></tr></thead><tbody>${rows.join("")}</tbody></table>
    ${notes.filter(Boolean).map((note) => `<p class="note">${note}</p>`).join("")}`;
}

// The part of each area in the difference between both models, always over the whole ocean.
function areasPart(context, { count, squared }) {
  const { state, catalog, label, variable, models } = context;
  const { a, b } = state;
  if (![a, b].every((name) => models.includes(name))) return "<p>Choose two forecasts that reach this day.</p>";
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
  if (!whole.count) return "<p>There is no observation.</p>";
  const { areas, cancels } = shareDifference([...parts, elsewhere].map((part) => ({ ...part, ...sumsOf(part.cells) })));
  const errorOf = (squares, observations) => root(squares, observations).toFixed(variable.digits);
  const largest = Math.max(...areas.map(({ share }) => Math.abs(share)));
  const row = ({ name, text, first, second, share, count: observations }) => {
    const closer = markOf(first < second ? a : b, state);
    const bar = name === "whole-ocean" ? "" : `<span class="share" role="img" aria-label="${(100 * share).toFixed(0)} %" title="${(100 * share).toFixed(0)} %"><i class="${closer}" style="width:${(50 * Math.abs(share)) / largest}%"></i></span>`;
    const [shortName] = text.split(",");
    const linked = name ? `<a href="${addressOf({ ...state, area: name, position: "" })}" ${name === state.area ? 'aria-current="true"' : ""}>${shortName}</a>` : shortName;
    return `<tr>${[linked, errorOf(first, observations), errorOf(second, observations), bar].map((cell) => `<td>${cell}</td>`).join("")}</tr>`;
  };
  keep("areas", context, [...areas, whole].flatMap(({ text, count: observations, first, second, share }) => [
    { area: text, model: a, quantity: "error", value: root(first, observations), observations },
    { area: text, model: b, quantity: "error", value: root(second, observations), observations },
    { area: text, quantity: `share of the squared error difference, ${label(a)} and ${label(b)}`, value: 100 * share, observations, unit: "%" },
  ]));
  return `<table><thead><tr><th></th><th>${named(a, context)}</th><th>${named(b, context)}</th><th>Part of the gap</th></tr></thead>
    <tbody>${[...areas, whole].map(row).join("")}</tbody></table>
    <p class="note">Error (RMSE), ${variable.unit}. The bars show how much each area adds to the gap between the two models, on the side of the closer one.${cancels ? " Here the areas almost cancel out." : ""}</p>`;
}

// Error of every model for each forecast day, over the year.
function leadDaysChart(context, { count, squared }) {
  const { state, variable, catalog, area, label } = context;
  const { lead_days: leadDays } = catalog.layers[variable.name][state.layer];
  const sums = (values) => columnSums(values, leadDays.length, area.cells);
  const counts = sums(count);
  const series = catalog.models.map(({ name }) => ({
    name, label: label(name), kind: markOf(name, state),
    values: Array.from(sums(squared[name]), (value, index) => (value > 0 ? root(value, counts[index]) : NaN)),
  }));
  keep("forecast days", context, series.flatMap(({ name, values }) => values.flatMap((value, index) => (
    Number.isFinite(value) ? [{ model: name, lead_day: leadDays[index], quantity: "error", value, observations: counts[index] }] : []))));
  return {
    series, horizontal: leadDays, horizontalTitle: "Forecast day", unit: variable.unit, digits: variable.digits,
    links: leadDays.map((lead) => addressOf({ ...state, lead })), chosen: leadDays.indexOf(state.lead),
  };
}

/** Reads the files of the drawer and returns the function that shows its numbers in `element`. */
export async function drawerOf(context, exact) {
  const { state, variable, catalog, models, area } = context;
  const load = (part, names) => loadSums(variable.name, state.layer, part, { squared: names });
  const [ofDay, ofYear] = await Promise.all([load(Number(state.lead), models), load("year", catalog.models.map(({ name }) => name))]);
  return (element) => {
    downloadRows.clear();
    const chart = leadDaysChart(context, ofYear);
    const depth = state.layer === variable.mapLayer ? "" : `, ${depthText(state.layer)}`;
    element.innerHTML = `<p>${variable.label}${depth}, day ${state.lead}, ${periodText(context)}</p>
      <section id="ranking"><h3>${area.ring ? "Drawn area" : area.label.split(",")[0]}, all models</h3>${rankingPart(context, ofDay, exact)}</section>
      <section id="lead-days"><h3>Error by forecast day, all ${yearOf(catalog)} (${variable.unit})</h3>
        ${area.ring ? '<p class="note">On the 5 degree squares whose middle is in the drawn area.</p>' : ""}
        <details><summary>As a table</summary><div>${chartTable(chart)}</div></details></section>
      <section id="where"><h3>Areas, ${periodText(context)}</h3>${areasPart(context, ofDay)}</section>
      <button type="button" value="download">Download these numbers</button>`;
    element.querySelector("details").before(lineChart(chart));
  };
}

/** Saves the numbers of the drawer as a text file with one number per line. */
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
