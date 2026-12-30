// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Argo floats measure a whole water column at one place. On the map a dive is one point, a click opens its profile.
// A dive is one platform at one time.

import { ticks } from "./charts.js";
import { loadMatchups } from "./data.js";
import { instrumentText, numberText, timeText } from "./texts.js";
import { VARIABLES } from "./variables.js";

const DEEPEST = 600;
// How far from the depth of a map a measurement on it can be.
const NEAR_METERS = 10;
const [WIDTH, HEIGHT] = [270, 270];
const BOX = { left: 40, right: 8, top: 22, bottom: 8 };
const PROFILE_VARIABLES = ["temperature", "salinity"];

const isFloat = (instrument) => Boolean(instrument?.startsWith("argo"));

function average(values, rows) {
  const known = rows.map((row) => values[row]).filter(Number.isFinite);
  return known.length ? known.reduce((sum, value) => sum + value, 0) / known.length : NaN;
}

// The row nearest to a depth, if one is close to it.
function nearestRow(depths, rows, wanted) {
  const distance = (row) => Math.abs(depths[row] - wanted);
  const nearest = rows.reduce((best, row) => (distance(row) < distance(best) ? row : best));
  return distance(nearest) <= NEAR_METERS ? [nearest] : [];
}

/**
 * The match-ups of a layer with one place for each dive, its average. The first `floatCount` places are floats.
 * With `mapDepth` the places have the measurement nearest to this depth instead, and those without one close to it are left out.
 */
export function placesOf(matchups, mapDepth) {
  const [dives, others] = [new Map(), []];
  matchups.instrument.forEach((instrument, row) => {
    if (!isFloat(instrument)) { others.push([row]); return; }
    const dive = `${matchups.platform[row]}/${matchups.time[row]}`;
    if (dives.has(dive)) dives.get(dive).push(row);
    else dives.set(dive, [row]);
  });
  if (!dives.size && !mapDepth) return { ...matchups, floatCount: 0 };
  const shown = (groups) => (mapDepth ? groups.map((rows) => nearestRow(matchups.depth, rows, mapDepth)).filter(({ length }) => length) : groups);
  const floats = shown([...dives.values()]);
  const places = [...floats, ...shown(others)];
  const first = Object.fromEntries(["longitude", "latitude", "depth", "time", "platform", "instrument"].map((name) => [name, places.map(([row]) => matchups[name][row])]));
  const errors = Object.fromEntries(Object.entries(matchups.errors).map(([name, values]) => [name, values && places.map((rows) => average(values, rows))]));
  return { ...first, errors, observation: places.map((rows) => average(matchups.observation, rows)), depthCount: places.map(({ length }) => length), floatCount: floats.length };
}

/**
 * The observation of a row of the match-ups, then the forecast of each model. Below the last level of a model the scores reuse its last value:
 * that is no forecast of the depth, so it is missing here.
 */
export function valuesAt({ observation, depth, errors }, row, models, lastLevels) {
  const forecasts = models.map((model, side) => (depth[row] > lastLevels[side] ? NaN : observation[row] + (errors[model]?.[row] ?? NaN)));
  return [observation[row], ...forecasts];
}

// The observed depths of one dive in all layers, `[{ depth, values }]`: the observation, then the forecast of each model.
// Some floats sample the water near the surface twice in a dive. Both are scored and shown.
async function depthsOf({ name, layers }, models, lastLevels, { start, lead }, { platform, time }) {
  const parts = await Promise.all(Object.keys(layers).map((layer) => loadMatchups(models, name, layer, start, lead)));
  return parts.filter(Boolean).flatMap((part) => {
    const rows = [...part.platform.keys()].filter((row) => part.platform[row] === platform && part.time[row] === time);
    return rows.map((row) => ({ depth: part.depth[row], values: valuesAt(part, row, models, lastLevels) }));
  }).sort((one, other) => one.depth - other.depth);
}

// The axis ends just below the last depth of the dive.
const endOf = (depths) => 1.03 * depths.at(-1).depth;
const depthPosition = (depth, depths) => BOX.top + (depth / endOf(depths)) * (HEIGHT - BOX.top - BOX.bottom);

function drawing(depths, marks) {
  const known = depths.flatMap(({ values }) => values).filter(Number.isFinite);
  const levels = ticks(Math.min(...known), Math.max(...known) + 1e-3);
  const [lowest, highest] = [levels[0], levels.at(-1)];
  const digits = Math.max(0, -Math.floor(Math.log10(levels[1] - levels[0]) + 1e-9));
  const x = (value) => BOX.left + ((value - lowest) / (highest - lowest)) * (WIDTH - BOX.left - BOX.right);
  const path = (side) => depths.filter(({ values }) => Number.isFinite(values[side]))
    .map(({ depth, values }, index) => `${index ? "L" : "M"}${x(values[side]).toFixed(1)},${depthPosition(depth, depths).toFixed(1)}`).join("");
  return `<svg viewBox="0 0 ${WIDTH} ${HEIGHT}" aria-hidden="true">
    ${levels.map((level) => `<line class="grid" x1="${x(level)}" x2="${x(level)}" y1="${BOX.top}" y2="${HEIGHT - BOX.bottom}"/><text x="${x(level)}" y="14" text-anchor="middle">${level.toFixed(digits)}</text>`).join("")}
    ${ticks(0, endOf(depths)).slice(0, -1).map((depth) => [depth, depthPosition(depth, depths)]).map(([depth, y]) => `<line class="grid" x1="${BOX.left}" x2="${WIDTH - BOX.right}" y1="${y}" y2="${y}"/><text x="${BOX.left - 6}" y="${y + 4}" text-anchor="end">${depth || "0 m"}</text>`).join("")}
    ${marks.map((mark, side) => `<path class="${mark}" d="${path(side)}"/>`).join("")}<line class="cursor" x1="${BOX.left}" x2="${WIDTH - BOX.right}"/></svg>`;
}

/** The profile of the dive at `index` of the places. The element fills itself when the files are there. */
export function profileOf({ state, models, label, catalog }, places, index) {
  const dive = { platform: places.platform[index], time: places.time[index] };
  const known = [state.a, state.b].filter((name) => models.includes(name));
  const lastLevels = known.map((name) => catalog.models.find((model) => model.name === name)?.last_level ?? Infinity);
  const marks = ["dot", ...known.map((name) => (name === state.a ? "a" : "b"))];
  const element = Object.assign(document.createElement("div"), { className: "profile" });
  element.innerHTML = `<button type="button" class="close" aria-label="Close">×</button>
    <b>${instrumentText(places.instrument[index], dive.platform)}</b><small>${timeText(state.start, dive.time)}</small>
    <fieldset class="switch"><legend>Variable</legend>${PROFILE_VARIABLES.map((name) => `<label ${name === state.variable ? "" : "hidden"}><input type="radio" name="profile" value="${name}"><span>${VARIABLES[name].label}</span></label>`).join("")}</fieldset>
    <div class="plot"></div><small class="depth"></small>
    <table>${["Observed", ...known.map(label)].map((name, side) => `<tr><th><i class="mark ${marks[side]}"></i>${name}</th><td></td></tr>`).join("")}</table>
    <small class="note"></small>`;
  const [plot, depthRead] = [".plot", ".depth"].map((selector) => element.querySelector(selector));
  const values = [...element.querySelectorAll("td")];
  const depthsFor = {};
  let shown = "";
  const nearest = (depth) => depthsFor[shown].reduce((best, one) => (Math.abs(one.depth - depth) < Math.abs(best.depth - depth) ? one : best));

  const stopText = (last) => known.filter((_, side) => last > lastLevels[side])
    .map((name) => ` ${label(name)} stops at ${Math.round(lastLevels[known.indexOf(name)])} m. Deeper, the scores reuse its last value.`).join("");
  const read = (one) => {
    depthRead.textContent = `At ${one.depth.toFixed(1)} m`;
    values.forEach((cell, side) => { cell.textContent = numberText(one.values[side], VARIABLES[shown]); });
    const cursor = plot.querySelector(".cursor");
    ["y1", "y2"].forEach((side) => cursor.setAttribute(side, depthPosition(one.depth, depthsFor[shown])));
  };
  const show = (name) => {
    shown = name;
    element.querySelector(`[value=${name}]`).checked = true;
    plot.innerHTML = drawing(depthsFor[name], marks);
    element.querySelector(".note").textContent = `Last scored depth: ${depthsFor[name].at(-1).depth.toFixed(0)} m. Nothing is scored below ${DEEPEST} m.${stopText(depthsFor[name].at(-1).depth)}`;
    read(nearest(places.depth[index]));
  };
  const load = (name) => depthsOf(VARIABLES[name], known, lastLevels, state, dive).then((depths) => {
    depthsFor[name] = depths;
    if (depths.length) element.querySelector(`[value=${name}]`).parentElement.hidden = false;
    if (name === state.variable) show(name);
  }).catch((error) => {
    console.warn(error);
    if (name === state.variable) plot.innerHTML = "<p>The profile could not be loaded. <button type=\"button\">Try again</button></p>";
  });
  const loadAll = () => { plot.innerHTML = ""; PROFILE_VARIABLES.forEach(load); };

  element.addEventListener("change", ({ target }) => show(target.value));
  plot.addEventListener("click", ({ target }) => { if (target.matches("button")) loadAll(); });
  plot.addEventListener("pointerleave", ({ pointerType }) => { if (shown && pointerType === "mouse") read(nearest(places.depth[index])); });
  ["pointerdown", "pointermove"].forEach((kind) => plot.addEventListener(kind, ({ clientY }) => {
    if (!shown) return;
    const { top, height } = plot.getBoundingClientRect();
    read(nearest((((clientY - top) / height) * HEIGHT - BOX.top) / (HEIGHT - BOX.top - BOX.bottom) * endOf(depthsFor[shown])));
  }));
  loadAll();
  return element;
}
