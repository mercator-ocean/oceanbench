// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The drawer "All numbers": the ranking, the error of each forecast day and the areas. Every part keeps its numbers for
// the download. `context` is the one of pictures.js. A button with the name of a model chooses it as model B.

import { chartTable, lineChart } from "./charts.js";
import { loadAreaSums, loadSums } from "./data.js";
import { addressOf } from "./state.js";
import { areaScores, columnSums } from "./statistics.js";
import { CERTAIN_TEXT, NO_YEAR_TEXT, fewText, measuredText, observationsText, periodText, shortLabel, variableText, yearOf } from "./texts.js";
import { areaOf, hasYear, layersOf } from "./variables.js";

const DOWNLOAD_COLUMNS = ["section", "area", "variable", "layer", "lead_day", "start_date", "model", "quantity", "value", "low", "high", "observations", "unit"];
const downloadRows = new Map();
const root = (squared, count) => (count ? Math.sqrt(squared / count) : NaN);
const markOf = (name, { a, b }) => ({ [a]: "a", [b]: "b" })[name] || "other";
const named = (name, { state, label }) => `<i class="mark ${markOf(name, state)}"></i>${label(name)}`;

function keep(name, { state, variable, area, label }, rows) {
  const common = { section: name, area: area.isDrawn ? state.area : area.label, variable: variable.label, layer: state.layer, lead_day: state.lead, unit: variable.unit };
  downloadRows.set(name, rows.map((row) => ({ ...common, ...row, model: row.model && label(row.model) })));
}

// The published scores are on all observations. They are shown when they differ at the digits shown.
function publishedText({ state, variable, catalog, models, label, period: [first, last] }, ranking) {
  if (last - first < catalog.start_dates.length - 1 || state.area !== "whole-ocean") return "";
  const { lead_days: leadDays, published } = layersOf(catalog, variable)[state.layer];
  const scoreOf = (name) => published[name][leadDays.indexOf(state.lead)].error.toFixed(variable.digits);
  const changed = ranking.filter(({ name, error }) => models.includes(name) && scoreOf(name) !== error.toFixed(variable.digits));
  return changed.length ? `Published score, with observations that another model lacks: ${changed.map(({ name }) => `${label(name)} ${scoreOf(name)}`).join(", ")}.` : "";
}

/** All models at a place, with the 95 % range of their errors when the period is long enough for one. */
export function rankingPart(context, sums, exact) {
  const { state, variable, catalog, models, label, period: weeks } = context;
  const scores = areaScores(context, models, sums, exact);
  const { observations, reason, models: known } = scores || {};
  if (!observations) return "<p>Nothing was measured here.</p>";
  // Without a test the order would look like a ranking, so the models keep the order of the catalogue.
  const ranking = reason ? models.map((model) => known.find(({ name }) => name === model)).filter(Boolean) : known;
  const number = (value) => value.toFixed(variable.digits);
  const largest = Math.max(...ranking.map(({ error, range: limits }) => limits?.[1] ?? error));
  const part = (value) => `${(100 * value) / largest}%`;
  const isTied = ranking.slice(1).some(({ isCertain }) => isCertain === false);
  const barOf = ({ name, error, range: limits }) => {
    const [low, high] = limits || [];
    const range = limits ? `--low:${part(low)};--range:${part(high - low)}` : "";
    return reason === "observations" ? "" : `<span class="bar ${markOf(name, state)} ${limits ? "range" : ""}" style="--error:${part(error)};${range}"></span>`;
  };
  const rows = ranking.map((model, index) => {
    const { name, error, range: limits, isCertain } = model;
    const button = `<button type="button" value="${name}" title="Compare with ${label(state.a)}" aria-pressed="${[state.a, state.b].includes(name)}">${named(name, context)}</button>`;
    return `<tr ${isTied && (index === 0 || isCertain === false) ? 'class="tied"' : ""}><td>${button}</td><td>${barOf(model)}</td><td title="${limits ? `95 % range ${limits.map(number).join(" to ")} ${variable.unit}` : ""}">${number(error)}${limits ? `<small>${limits.map(number).join(" to ")}</small>` : ""}</td></tr>`;
  });
  const stopped = catalog.models.filter(({ name }) => !models.includes(name)).map(({ name, last_lead_day: last }) => `${label(name)} stops at day ${last}.`);
  const notes = [
    fewText(scores),
    ranking.some(({ range: limits }) => limits) ? '<i class="bar range"></i>95 % range' : "",
    isTied ? `<button type="button" class="word" popovertarget="help" title="${CERTAIN_TEXT}"><i class="tied"></i>Too close to the first to call</button>` : "",
    ...stopped, publishedText(context, ranking),
  ];
  keep("ranking", context, ranking.map(({ name, error, range: limits }) => ({
    model: name, quantity: "error", value: error, low: limits?.[0], high: limits?.[1], observations, start_date: [...new Set(weeks)].map((week) => catalog.start_dates[week]).join(" to "),
  })));
  return `<table><caption>${observationsText(observations)}</caption><tbody>${rows.join("")}</tbody></table>
    ${notes.filter(Boolean).map((note) => `<p class="note">${note}</p>`).join("")}`;
}

/** The errors of both models in every area. The smaller one is marked where the difference is certain. */
export function areasTable(context, sums) {
  const { state, catalog, variable, models, period } = context;
  const pair = [state.a, state.b];
  if (!pair.every((name) => models.includes(name))) return "<p>Choose two forecasts that reach this day.</p>";
  const areas = ["whole-ocean", ...Object.keys(catalog.areas)].map((name) => {
    const area = areaOf(name, catalog);
    const { observations, winner, models: scores } = areaScores({ area, catalog, period }, pair, sums);
    return { name, text: shortLabel(area), observations, winner, errors: pair.map((model) => scores.find((score) => score.name === model)?.error) };
  });
  keep("areas", context, areas.flatMap(({ text, observations, errors }) => (
    errors.map((error, index) => ({ area: text, model: pair[index], quantity: "error", value: error, observations })))));
  const errorText = (error, index, winner) => {
    const text = Number.isFinite(error) ? error.toFixed(variable.digits) : "";
    return winner === pair[index] ? `<b class="${markOf(winner, state)}">${text}</b>` : text;
  };
  const rows = areas.map(({ name, text, observations, winner, errors }) => {
    const link = `<a href="${addressOf({ ...state, area: name, position: "" })}" ${name === state.area ? 'aria-current="true"' : ""}>${text}</a>`;
    return `<tr>${[link, ...errors.map((error, index) => errorText(error, index, winner)), observations.toLocaleString("en")].map((cell) => `<td>${cell}</td>`).join("")}</tr>`;
  });
  return `<table><thead><tr><th></th>${pair.map((name) => `<th>${named(name, context)}</th>`).join("")}<th>Observations</th></tr></thead><tbody>${rows.join("")}</tbody></table>
    <p class="note">${areas.some(({ winner }) => winner) ? '<b>Marked</b>: the difference is <button type="button" class="word" popovertarget="help">certain</button>.' : "No difference is certain here."}</p>`;
}

// Error of every model for each forecast day, over the year.
function leadDaysChart(context, { count, squared }) {
  const { state, variable, catalog, area, label } = context;
  const { lead_days: leadDays } = layersOf(catalog, variable)[state.layer];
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

/**
 * Reads the files of the drawer and returns the function that shows its numbers in `element`. `exact` holds the errors of all
 * models over one week when there are no sums.
 */
export async function drawerOf(context, exact) {
  const { state, variable, catalog, models, area } = context;
  const [ofDay, inArea, ofYear] = hasYear(variable) ? await Promise.all([
    loadSums(variable.name, state.layer, Number(state.lead), { squared: models }), loadAreaSums(context, Number(state.lead), models),
    loadAreaSums(context, "year", catalog.models.map(({ name }) => name)),
  ]) : [];
  return (element) => {
    downloadRows.clear();
    const chart = ofYear && leadDaysChart(context, ofYear);
    element.innerHTML = `<h3>Average error, in ${variable.unit}</h3>
      <p class="note">Against measurements ${measuredText(variable)} (RMSE). Smaller is better.</p>
      <p>${variableText(context)}, day ${state.lead}, ${periodText(context)}</p>
      <section id="ranking"><h4>${shortLabel(area)}</h4>${rankingPart(context, inArea, exact)}</section>
      <section id="where"><h4>By area</h4>${ofDay ? areasTable(context, ofDay) : `<p>${NO_YEAR_TEXT}</p>`}</section>
      <section id="lead-days"><h4>By forecast day, all ${yearOf(catalog)}</h4>
        ${chart ? `<details><summary>As a table</summary><div>${chartTable(chart)}</div></details>` : `<p>${NO_YEAR_TEXT}</p>`}</section>
      <button type="button" value="download">Download these numbers</button>`;
    if (chart) element.querySelector("details").before(lineChart(chart));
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
