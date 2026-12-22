// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The whole state of the page is in its address, so that a view can be shared.

import { LARGEST_CORNERS, REFERENCE_MAPS, VARIABLES, areasOf, cellBox } from "./variables.js";

/** What a visitor sees first, on the last week of the year: no week is picked for a model. */
const OPENING = {
  view: "forecasts", time: "week", variable: "temperature", layer: "surface", lead: "5", a: "glonet", b: "glo12",
  area: "gulf-stream", start: "", errors: "size", observations: "", position: "",
};
// The times that have a meaning for a view. A link gets the first one when its own has none.
const TIMES = { forecasts: ["week"], difference: ["week"], errors: ["week", "year"], closer: ["year"] };
const CHOICES = { view: Object.keys(TIMES), errors: ["size", "sign"], observations: ["", "on"] };

/** Whether a view shows the maps of the models. The other views only need observations. */
export const needsMaps = (view) => view === "forecasts" || view === "difference";

/** Whether a view can show the time and the depth of a state. There are forecast maps at one depth only. */
export const canShow = ({ view, time, variable, layer }) => ({
  time: TIMES[view].includes(time), layer: !needsMaps(view) || layer === VARIABLES[variable].mapLayer,
});

// The view of an address of the first form of the page.
function translated({ view, yearMap = "closer", dateMap = "side", cell, ...others }) {
  const area = cell && Number(cell) < 2592 ? { area: cellBox(Number(cell)).join(",") } : {};
  if (view === "date") return { ...others, ...area, view: dateMap === "points" ? "errors" : "forecasts", time: "week" };
  if (view === "year") return { ...others, ...area, view: yearMap === "closer" ? "closer" : "errors", time: "year", errors: yearMap === "bias" ? "sign" : "size" };
  return { ...others, ...area, ...(view ? { view } : {}) };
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

/** The time and the depth that an address asks for, also when its view cannot show them. */
export function askedIn(address, catalog) {
  const { time, layer, variable = OPENING.variable } = translated(address);
  const layers = Object.hasOwn(VARIABLES, variable) ? Object.keys(catalog.layers[VARIABLES[variable].name]) : [];
  return { ...(["week", "year"].includes(time) ? { time } : {}), ...(layers.includes(layer) ? { layer } : {}) };
}

/** The nearest state that can be shown: every value exists in the catalog. The view stays, its time and its depth follow. */
export function validState(wanted, catalog) {
  const state = { ...OPENING, ...translated(wanted) };
  const allowed = (value, values, fallback) => (values.includes(value) ? value : fallback);
  const chosen = (key) => allowed(state[key], CHOICES[key], OPENING[key]);
  const variable = allowed(state.variable, Object.keys(VARIABLES), OPENING.variable);
  const { name, mapLayer } = VARIABLES[variable];
  const view = chosen("view");
  const layer = needsMaps(view) ? mapLayer : allowed(state.layer, Object.keys(catalog.layers[name]), mapLayer);
  const forecasts = catalog.models.map((model) => model.name);
  const models = needsMaps(view) ? [...forecasts, ...Object.keys(REFERENCE_MAPS)] : forecasts;
  const newest = forecasts.includes("glonet3") ? "glonet3" : OPENING.a;
  const a = allowed(state.a, models, newest);
  const b = allowed(state.b, models, OPENING.b);
  const position = state.position.split(",").map(Number);
  const { lead_days: leadDays } = catalog.layers[name][layer];
  const lead = state.lead === "" ? NaN : Number(state.lead);
  const starts = catalog.start_dates.map(Date.parse);
  return {
    view, variable, layer, a,
    time: allowed(state.time, TIMES[view], TIMES[view][0]),
    lead: leadDays[nearest(lead, leadDays, leadDays.indexOf(Number(OPENING.lead)))],
    b: b === a ? [OPENING.b, OPENING.a].find((other) => other !== a) : b,
    area: validArea(state.area, catalog),
    start: catalog.start_dates[nearest(Date.parse(state.start), starts, starts.length - 1)],
    errors: chosen("errors"), observations: chosen("observations"),
    position: position.length === 3 && position.every(Number.isFinite) ? state.position : "",
  };
}

/** The first and the last start date of the numbers, as places in the list of start dates. */
export function periodOf({ time, start }, { start_dates: starts }) {
  return time === "year" ? [0, starts.length - 1] : [starts.indexOf(start), starts.indexOf(start)];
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
