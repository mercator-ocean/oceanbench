// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The whole state of the page is in its address, so that a view can be shared.

import { LARGEST_CORNERS, REFERENCE_MAPS, VARIABLES, areaOf, areasOf, hasMapOf, hasYear, layersOf } from "./variables.js";

/** What a visitor sees first: the errors of both models over the world and the year. */
const OPENING = {
  view: "errors", variable: "temperature", layer: "surface", lead: "10", a: "glonet", b: "glo12",
  area: "whole-ocean", start: "2024-11-13", from: "", to: "", error: "size", maps: "side", observations: "on", position: "", colors: "", card: "",
};
const CHOICES = {
  view: ["forecasts", "errors", "closer"], error: ["size", "direction"], maps: ["side", "swipe"], observations: ["on", "off"],
};

/** Whether a view shows the maps of the forecasts, which exist for one start date and at one depth. */
export const needsMaps = (view) => view === "forecasts";

/** Whether each model has its own map. The other way is one map with a swipe. */
export const isPair = ({ view, maps }) => view !== "closer" && maps === "side";

/** Whether a view can show the variable and the depth of a state. One of the two models is enough for the forecasts. */
export const canShow = ({ view, variable, layer, a, b }) => (needsMaps(view)
  ? [a, b].some((model) => hasMapOf(VARIABLES[variable], layer, model)) : view !== "closer" || hasYear(VARIABLES[variable]));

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

// The first and the last start date of a period in their order. An address without one asks for one forecast in Forecasts and for the year elsewhere.
function validPeriod({ from, to }, starts) {
  const [first, last] = [from, to].map((date) => starts.indexOf(date)).sort((one, other) => one - other);
  return first >= 0 ? { from: starts[first], to: starts[last] } : { from: starts[0], to: starts.at(-1) };
}

const isRange = (text) => {
  const ends = text.split(",").map(Number);
  return ends.length === 2 && ends.every(Number.isFinite) && ends[0] < ends[1];
};

// The place of the open card, "longitude,latitude,map". The map is 0 for the first one and 1 for the second one.
const isCard = (text) => {
  const [longitude, latitude, map, ...more] = text.split(",").map(Number);
  return Math.abs(longitude) <= 180 && Math.abs(latitude) <= 90 && [0, 1].includes(map) && !more.length;
};

/** The nearest state that can be shown: every value exists in the catalog. The question stays, and a view that cannot show it gives way to one that can. */
export function validState(wanted, catalog) {
  const state = { ...OPENING, ...wanted };
  const allowed = (value, values, fallback) => (values.includes(value) ? value : fallback);
  const chosen = (key) => allowed(state[key], CHOICES[key], OPENING[key]);
  const variable = allowed(state.variable, Object.keys(VARIABLES), OPENING.variable);
  const { mapLayer } = VARIABLES[variable];
  const layers = layersOf(catalog, VARIABLES[variable]);
  const layer = allowed(state.layer, Object.keys(layers), mapLayer);
  const asked = chosen("view");
  const forecasts = catalog.models.map((model) => model.name);
  const newest = forecasts.includes("glonet3") ? "glonet3" : OPENING.a;
  const pairOf = (models) => [allowed(state.a, models, newest), allowed(state.b, models, OPENING.b)];
  const withReferences = pairOf([...forecasts, ...Object.keys(REFERENCE_MAPS)]);
  const view = canShow({ view: asked, variable, layer, a: withReferences[0], b: withReferences[1] }) ? asked : { forecasts: "errors", closer: "forecasts" }[asked];
  const [a, b] = needsMaps(view) ? withReferences : pairOf(forecasts);
  const position = state.position.split(",").map(Number);
  const { lead_days: leadDays } = layers[layer];
  const lead = state.lead === "" ? NaN : Number(state.lead);
  const starts = catalog.start_dates.map(Date.parse);
  const nearestStart = catalog.start_dates[nearest(Date.parse(state.start), starts, starts.length - 1)];
  const { from, to } = validPeriod(state, catalog.start_dates);
  const start = from === to ? from : nearestStart;
  return {
    view, variable, layer, a, start, from, to, error: chosen("error"),
    lead: leadDays[nearest(lead, leadDays, leadDays.indexOf(Number(OPENING.lead)))],
    b: b === a ? [OPENING.b, OPENING.a].find((other) => other !== a) : b,
    area: validArea(state.area, catalog),
    maps: chosen("maps"),
    observations: chosen("observations"),
    position: position.length === 3 && position.every(Number.isFinite) ? state.position : "",
    colors: needsMaps(view) && isRange(state.colors) ? state.colors : "",
    card: isCard(state.card) ? state.card : "",
  };
}

/** Whether a longer period has numbers. The speed of a current has them for one forecast only. */
export const hasPeriods = ({ variable }) => hasYear(VARIABLES[variable]);

/** Whether the page shows one forecast, whatever period is chosen for the other views. */
export const isOneForecast = (state) => needsMaps(state.view) || !hasPeriods(state);

/** The first and the last start date of the numbers, as places in the list of start dates. */
export function periodOf(state, catalog) {
  const [first, last] = isOneForecast(state) ? [state.start, state.start] : [state.from, state.to];
  return [first, last].map((date) => catalog.start_dates.indexOf(date));
}

/** The changes for a chosen time. A view of one forecast leaves a longer period as it is, for the views that show it. */
export function timeChanges(state, [first, last], { start_dates: starts }) {
  const { start } = state;
  const [from, to] = [starts[first], starts[last]];
  if (isOneForecast(state) && state.from !== state.to) return { start: from };
  return { from, to, start: start >= from && start <= to ? start : from };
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
