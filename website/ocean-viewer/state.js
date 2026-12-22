// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The whole state of the page is in its address, so that a view can be shared.

import { REFERENCE_MAPS, VARIABLES, areasOf, snappedBox } from "./variables.js";

const CHOICES = { view: ["year", "date"], yearMap: ["closer", "error", "bias"], dateMap: ["side", "points"] };
const DEFAULTS = {
  view: "year", yearMap: "closer", dateMap: "side", variable: "sea-level", layer: "surface", lead: "5",
  a: "glonet", b: "glo12", area: "whole-ocean", start: "", cell: "", position: "",
};

function validArea(text, catalog) {
  if (areasOf(catalog)[text]) return text;
  const box = text.split(",").map(Number);
  // A box may cross the date line: its west side is then larger than its east side.
  return box.length === 4 && box.every(Number.isFinite) ? snappedBox(box).join(",") : DEFAULTS.area;
}

/** The nearest state that can be shown: every value exists in the catalog. */
export function validState(wanted, catalog) {
  const state = { ...DEFAULTS, ...wanted };
  const allowed = (value, values, fallback) => (values.includes(value) ? value : fallback);
  const variable = allowed(state.variable, Object.keys(VARIABLES), DEFAULTS.variable);
  const { name, mapLayer } = VARIABLES[variable];
  const layer = allowed(state.layer, Object.keys(catalog.layers[name]), mapLayer);
  const forecasts = catalog.models.map((model) => model.name);
  const models = state.view === "date" ? [...forecasts, ...Object.keys(REFERENCE_MAPS)] : forecasts;
  const newest = forecasts.includes("glonet3") ? "glonet3" : DEFAULTS.a;
  const a = allowed(state.a, models, newest);
  const b = allowed(state.b, models, DEFAULTS.b);
  const other = a === DEFAULTS.b ? DEFAULTS.a : DEFAULTS.b;
  const position = state.position.split(",").map(Number);
  const cell = Number(state.cell);
  return {
    view: allowed(state.view, CHOICES.view, DEFAULTS.view),
    yearMap: allowed(state.yearMap, CHOICES.yearMap, DEFAULTS.yearMap),
    // Below the surface there are observations but no maps.
    dateMap: layer === mapLayer ? allowed(state.dateMap, CHOICES.dateMap, DEFAULTS.dateMap) : "points",
    variable,
    layer,
    lead: allowed(Number(state.lead), catalog.layers[name][layer].lead_days, Number(DEFAULTS.lead)),
    a,
    b: b === a ? other : b,
    area: validArea(state.area, catalog),
    start: allowed(state.start, catalog.start_dates, catalog.start_dates[0]),
    cell: state.cell !== "" && Number.isInteger(cell) && cell >= 0 && cell < 2592 ? cell : "",
    position: position.length === 3 && position.every(Number.isFinite) ? state.position : "",
  };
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
