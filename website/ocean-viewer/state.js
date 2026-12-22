// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The whole state of the page is in its address, so that a view can be shared.

import { LARGEST_CORNERS, REFERENCE_MAPS, VARIABLES, areasOf, cellBox, hasYear, layersOf } from "./variables.js";

/** What a visitor sees first: an ordinary week of 2024 for both models. */
const OPENING = {
  view: "forecasts", variable: "temperature", layer: "surface", lead: "10", a: "glonet", b: "glo12",
  area: "agulhas", start: "2024-11-13", from: "", to: "", maps: "side", observations: "on", position: "",
};
const CHOICES = { view: ["forecasts", "difference", "closer"], maps: ["side", "swipe", "one"], observations: ["on", "off"] };

/** Whether a view shows the maps of the models, at one start date and one depth. The other view compares over a period. */
export const needsMaps = (view) => view !== "closer";

/** Whether each model has its own map. The other ways are one map with a swipe, and one model alone. */
export const isPair = ({ view, maps }) => view === "forecasts" && maps === "side";
export const isAlone = ({ view, maps }) => view === "forecasts" && maps === "one";

/** Whether a view can show the variable and the depth of a state. */
export const canShow = ({ view, variable, layer }) => ({
  layer: !needsMaps(view) || layer === VARIABLES[variable].mapLayer, variable: needsMaps(view) || hasYear(VARIABLES[variable]),
});

// The view of an address of an earlier form of the page. The errors are now at the points of the forecasts.
function translated({ view, yearMap = "closer", dateMap = "side", cell, ...others }) {
  const area = cell && Number(cell) < 2592 ? { area: cellBox(Number(cell)).join(",") } : {};
  const points = { ...others, ...area, view: "forecasts", observations: "on" };
  if (view === "errors" || (view === "date" && dateMap === "points") || (view === "year" && yearMap !== "closer")) return points;
  return { ...others, ...area, ...(view ? { view: { date: "forecasts", year: "closer" }[view] || view } : {}) };
}

// A box may cross the date line: its west side is then larger than its east side.
function validBox([west, south, east, north]) {
  if (west === east || south === north) return "whole-ocean";
  const isAcross = west > east;
  return [isAcross && west === 180 ? -180 : west, Math.min(south, north), isAcross && east === -180 ? 180 : east, Math.max(south, north)].join(",");
}

function validArea(text, catalog) {
  if (Object.hasOwn(areasOf(catalog), text)) return text;
  const numbers = text.split(",").map((part) => (part.trim() ? Number(part) : NaN));
  const { length } = numbers;
  if (!numbers.every(Number.isFinite) || length < 4 || length % 2 || length > 2 * LARGEST_CORNERS) return "whole-ocean";
  const inside = numbers.map((value, index) => Math.max(index % 2 ? -90 : -180, Math.min(index % 2 ? 90 : 180, value)));
  return length === 4 ? validBox(inside) : inside.join(",");
}

// The number of `values` nearest to `wanted`, or the fallback when there is no number to compare.
function nearest(wanted, values, fallback) {
  if (!Number.isFinite(wanted)) return fallback;
  return values.reduce((best, value, index) => (Math.abs(value - wanted) < Math.abs(values[best] - wanted) ? index : best), 0);
}

// The variable and the depth that an address asks for, also when its view cannot show them.
function askedIn(address, catalog) {
  const { layer, variable = OPENING.variable } = translated(address);
  if (!Object.hasOwn(VARIABLES, variable)) return {};
  return { variable, ...(Object.keys(layersOf(catalog, VARIABLES[variable])).includes(layer) ? { layer } : {}) };
}

// The start dates of a period in their order, empty for the whole year.
function validPeriod({ from, to }, starts) {
  const [first, last] = [from, to].map((date) => starts.indexOf(date)).sort((one, other) => one - other);
  return first < 0 || last - first === starts.length - 1 ? { from: "", to: "" } : { from: starts[first], to: starts[last] };
}

/** The nearest state that can be shown: every value exists in the catalog. The view stays, its variable and its depth follow. */
export function validState(wanted, catalog) {
  const state = { ...OPENING, ...translated(wanted) };
  const allowed = (value, values, fallback) => (values.includes(value) ? value : fallback);
  const chosen = (key) => allowed(state[key], CHOICES[key], OPENING[key]);
  const view = chosen("view");
  const asked = allowed(state.variable, Object.keys(VARIABLES), OPENING.variable);
  const variable = canShow({ view, variable: asked }).variable ? asked : "eastward-current";
  const { mapLayer } = VARIABLES[variable];
  const layers = layersOf(catalog, VARIABLES[variable]);
  const layer = needsMaps(view) ? mapLayer : allowed(state.layer, Object.keys(layers), mapLayer);
  const forecasts = catalog.models.map((model) => model.name);
  const models = needsMaps(view) ? [...forecasts, ...Object.keys(REFERENCE_MAPS)] : forecasts;
  const newest = forecasts.includes("glonet3") ? "glonet3" : OPENING.a;
  const a = allowed(state.a, models, newest);
  const b = allowed(state.b, models, OPENING.b);
  const position = state.position.split(",").map(Number);
  const { lead_days: leadDays } = layers[layer];
  const lead = state.lead === "" ? NaN : Number(state.lead);
  const starts = catalog.start_dates.map(Date.parse);
  return {
    view, variable, layer, a, ...validPeriod(state, catalog.start_dates),
    lead: leadDays[nearest(lead, leadDays, leadDays.indexOf(Number(OPENING.lead)))],
    b: b === a ? [OPENING.b, OPENING.a].find((other) => other !== a) : b,
    area: validArea(state.area, catalog),
    start: catalog.start_dates[nearest(Date.parse(state.start), starts, starts.length - 1)],
    maps: chosen("maps"),
    observations: chosen("observations"),
    position: position.length === 3 && position.every(Number.isFinite) ? state.position : "",
  };
}

/**
 * The changes of a choice with the view that can show it. When the view itself is chosen, the variable and the depth follow it:
 * `kept` remembers those that it cannot show, for the next view that can.
 */
export function followed(state, changes, kept) {
  if (!("view" in changes)) {
    const isPeriod = "from" in changes || "to" in changes;
    const can = canShow({ ...state, ...changes });
    const view = !can.layer || (isPeriod && needsMaps(state.view)) ? "closer" : state.view;
    return { changes: { ...changes, view: can.variable ? view : "forecasts" }, kept: "variable" in changes ? null : kept };
  }
  const chosen = kept || { variable: state.variable, layer: state.layer };
  const can = canShow({ ...state, ...chosen, ...changes });
  return { changes: { ...chosen, ...changes }, kept: can.layer && can.variable ? null : chosen };
}

/** The state of an address. Its variable and its depth come first, then its view. */
export function stateOf(address, catalog) {
  const state = validState(address, catalog);
  return validState({ ...state, ...followed(state, askedIn(address, catalog), null).changes }, catalog);
}

/** The first and the last start date of the numbers, as places in the list of start dates. */
export function periodOf({ view, start, from, to }, { start_dates: starts }) {
  if (needsMaps(view)) return [starts.indexOf(start), starts.indexOf(start)];
  return from ? [starts.indexOf(from), starts.indexOf(to)] : [0, starts.length - 1];
}

export function readAddress() {
  return Object.fromEntries(new URLSearchParams(window.location.hash.slice(1)));
}

export function addressOf(state) {
  const kept = Object.entries(state).filter(([, value]) => value !== "");
  return `#${kept.map(([key, value]) => `${key}=${encodeURIComponent(value).replaceAll("%2C", ",")}`).join("&")}`;
}

/** Puts the state in the address, as a new step for the Back button unless only the map moved. */
export function writeAddress(state, isNewStep) {
  const address = addressOf(state);
  if (address === window.location.hash) return;
  window.history[isNewStep ? "pushState" : "replaceState"](null, "", address);
}
