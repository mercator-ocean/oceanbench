// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Links the controls, the address, the maps and the panel. Every change goes through `update`.

import { loadCatalog, loadLargestErrors, loadMatchups, loadSums } from "./data.js";
import { createMaps } from "./maps.js";
import {
  clearSections, recordsOf, showCell, showDepthLayers, showDifference, showLargestErrors, showLeadDays, showRanking, showSources,
  showStartDates, showTitle,
} from "./panel.js";
import { mapOf } from "./pictures.js";
import { readAddress, validState, writeAddress } from "./state.js";
import { REFERENCE_MAPS, VARIABLES, areaOf, areasOf, cellNumber, isInside } from "./variables.js";

const CELL_DEGREES = 5;
const KEY_PIXELS = 10;
const PLACE_ZOOM = 5.5;
const HINT = window.matchMedia("(pointer: coarse)").matches
  ? "Touch the map to read its values."
  : "Point at the map to read its values. With the keyboard: arrows to move, Enter to choose, + and - to zoom.";
const LAND = { light: { land: "#d9dbd6", coast: "#9a9f9c" }, dark: { land: "#3a414a", coast: "#7b8794" } };
const INK = { light: { ink: "#1f2529", halo: "#ffffff" }, dark: { ink: "#ffffff", halo: "#1c2128" } };

const root = document.getElementById("ocean-viewer");
const element = (name) => document.getElementById(name);
const control = (name) => root.querySelector(`[name="${name}"]`);

let catalog;
let maps;
let state;
let shownMap = { readout: () => "" };
let turn = 0;
let message = "Loading the numbers";
let marked = null;

const theme = () => (document.body.classList.contains("quarto-dark") ? "dark" : "light");
const label = (name) => REFERENCE_MAPS[name] || catalog.models.find((model) => model.name === name).label;

function showStatus() {
  const text = message || (shownMap.fields?.some((field) => field.pending) ? "Loading the map" : "");
  if (element("status").textContent !== text) element("status").textContent = text;
}

function showReadout() {
  element("readout").textContent = (marked && shownMap.readout(...marked)) || HINT;
}

function fail(error) {
  console.error(error);
  message = "A file could not be loaded. Check the connection, then reload the page.";
  showStatus();
}

const optionsOf = (entries) => entries.map(([value, text]) => `<option value="${value}">${text}</option>`).join("");

function fillControls({ variable, area }) {
  const forecasts = optionsOf(catalog.models.map((model) => [model.name, model.label]));
  const models = state.view === "date"
    ? `<optgroup label="Forecasts">${forecasts}</optgroup><optgroup label="Not forecasts, maps only">${optionsOf(Object.entries(REFERENCE_MAPS))}</optgroup>`
    : forecasts;
  const areas = Object.entries(areasOf(catalog)).map(([name, { label: text }]) => [name, text]);
  const isNamed = areas.some(([name]) => name === state.area);
  const choices = {
    variable: optionsOf(Object.entries(VARIABLES).map(([name, { label: text }]) => [name, text])),
    layer: optionsOf(Object.entries(variable.layers)),
    lead: optionsOf(catalog.layers[variable.name][state.layer].lead_days.map((day) => [day, day])),
    start: optionsOf(catalog.start_dates.map((start) => [start, start])),
    a: models,
    b: models,
    area: optionsOf(isNamed ? areas : [...areas, [state.area, area.label]]),
  };
  Object.entries(choices).forEach(([name, options]) => {
    control(name).innerHTML = options;
    control(name).value = state[name];
  });
  root.querySelectorAll("input[type=radio]").forEach((radio) => {
    radio.checked = radio.value === state[radio.name];
    radio.disabled = radio.name === "dateMap" && radio.value !== "points" && state.layer !== variable.mapLayer;
  });
  ["west", "south", "east", "north"].forEach((side, index) => { control(side).value = isNamed ? "" : state.area.split(",")[index]; });
  root.dataset.view = state.view;
}

function showScale({ title, gradient, labels, patches = [] }) {
  element("scale").innerHTML = `<div class="ramp"><b>${title}</b><i style="background:${gradient}"></i><span>${labels.map((text) => `<span>${text}</span>`).join("")}</span></div>
    ${patches.map(([color, text]) => `<span class="patch"><i ${color && `style="background:${color}"`}></i>${text}</span>`).join("")}`;
}

function showArea({ boxes }) {
  const sides = [Math.min, Math.min, Math.max, Math.max];
  maps.zoomTo(sides.map((furthest, side) => furthest(...boxes.map((box) => box[side]))));
}

async function showMap(context, isCurrent) {
  const next = await mapOf(context);
  if (!isCurrent()) return;
  shownMap = next;
  element("map-title").textContent = next.title;
  element("map-explanation").textContent = next.explanation;
  if (next.scale) showScale(next.scale);
  else element("scale").innerHTML = "";
  maps.show(next.pictures, LAND[context.theme]);
  maps.mark({
    cells: state.area === "whole-ocean" ? [] : context.area.cells,
    cell: state.view === "year" ? state.cell : "",
    ...INK[context.theme],
  });
  showReadout();
}

// Shows an observation of the largest errors on the map of its date.
async function showPlace({ start, longitude, latitude }) {
  maps.markPoint([longitude, latitude]);
  element("map-side").scrollIntoView({ block: "nearest" });
  await choose({ view: "date", start, position: [longitude, latitude, PLACE_ZOOM].join(",") });
}

// The largest errors of the first model, with the name of the place they come from. The yearly files have them for each named area only.
async function recordsOfPlace({ variable, area }, model) {
  const { view, layer, lead, start } = state;
  if (view === "date") {
    const matchups = await loadMatchups([model], variable.name, layer, start, lead);
    const records = matchups ? recordsOf(matchups, model, start) : [];
    return [records.filter(({ longitude, latitude }) => area.boxes.some((box) => isInside(box, longitude, latitude))), area.label];
  }
  const records = (await loadLargestErrors(variable.name, layer, lead))[model];
  return catalog.areas[state.area] ? [records.filter((record) => record.area === state.area), area.label] : [records, "whole ocean"];
}

// Each section is filled as soon as its own files are there.
function showPanel(context, isCurrent) {
  const { variable, models } = context;
  const { layer, lead, a, b } = state;
  const compared = [a, b].filter((name) => models.includes(name));
  const layers = Object.keys(variable.layers);
  const load = (part, tables, ofLayer = layer) => loadSums(variable.name, ofLayer, part, tables);
  const show = async (files, fill) => { const loaded = await files; if (isCurrent()) fill(loaded); };
  const hasCell = state.view === "year" && state.cell !== "" && compared.length > 0;
  const hasDepths = layers.length > 1 && compared.length > 0;
  // The table of areas says nothing about a drawn box, and one date is too little for it.
  const hasDifference = state.view === "year" && compared.length === 2 && areasOf(catalog)[state.area] !== undefined;
  clearSections([
    ...(hasCell ? [] : ["cell"]), ...(hasDifference ? [] : ["difference"]), ...(hasDepths ? [] : ["depth-layers"]),
    ...(compared.length ? [] : ["start-dates", "largest-errors"]),
  ]);
  showTitle(context);
  showSources(context);
  return Promise.all([
    show(load(lead, { squared: models }), (sums) => {
      showRanking(context, sums);
      if (hasDifference) showDifference(context, sums);
      if (compared.length) showStartDates(context, sums, compared);
    }),
    show(load("year", { squared: catalog.models.map(({ name }) => name) }), (sums) => showLeadDays(context, sums)),
    hasCell && show(load(lead, { squared: compared, error: compared }), (sums) => showCell(context, sums)),
    hasDepths && show(
      Promise.all(layers.map(async (name) => [name, await load("year", { squared: compared }, name)])),
      (years) => showDepthLayers(context, Object.fromEntries(years)),
    ),
    compared.length && show(recordsOfPlace(context, compared[0]), ([records, place]) => showLargestErrors(context, records, compared[0], place, showPlace)),
  ]);
}

function stoppedText(models) {
  return [state.a, state.b].filter((name) => !models.includes(name) && !REFERENCE_MAPS[name])
    .map((name) => `${label(name)} has no forecast for day ${state.lead}. It stops at day ${catalog.models.find((model) => model.name === name).last_lead_day}.`)
    .join(" ");
}

async function update(wanted, isNewStep) {
  const before = state;
  state = validState(wanted, catalog);
  turn += 1;
  const ownTurn = turn;
  const isCurrent = () => ownTurn === turn;
  const variable = VARIABLES[state.variable];
  const context = {
    state, variable, catalog, label, theme: theme(), area: areaOf(state.area, catalog),
    models: catalog.models.filter(({ last_lead_day: last }) => state.lead <= last).map(({ name }) => name),
    map: { degreesPerPixel: maps.degreesPerPixel, redraw: maps.redraw, fail },
  };
  writeAddress(state, isNewStep);
  fillControls(context);
  message = "Loading the numbers";
  showStatus();
  element("panel").classList.add("loading");
  try {
    await showMap(context, isCurrent);
    if (!isCurrent()) return;
    if (state.position && state.position !== before?.position) maps.goTo(state.position);
    else if (!state.position && (state.area !== before?.area || before?.position)) showArea(context.area);
    await showPanel(context, isCurrent);
    if (!isCurrent()) return;
    message = stoppedText(context.models);
    showStatus();
    element("panel").classList.remove("loading");
  } catch (error) {
    if (isCurrent()) fail(error);
  }
}

const choose = (changes) => update({ ...state, ...changes }, true);

function setDrawing(isDrawing) {
  maps.drawBox(isDrawing);
  element("draw-box").setAttribute("aria-pressed", isDrawing);
  element("draw-box").textContent = isDrawing ? "Drag on the map" : "Draw a box";
  if (isDrawing) element("panes").scrollIntoView({ block: "nearest" });
}

function chooseBox(box) {
  setDrawing(false);
  choose({ area: box.join(","), position: "" });
}

function onControl({ target: { name, value } }) {
  if (["west", "south", "east", "north"].includes(name)) {
    const sides = ["west", "south", "east", "north"].map((side) => control(side).value);
    if (sides.every((side) => side !== "") && Number(sides[1]) < Number(sides[3])) chooseBox(sides);
  } else if (name === "area") choose({ area: value, position: "" });
  else if (name === "a" && value === state.b) choose({ a: value, b: state.a });
  else if (name === "b" && value === state.a) choose({ a: state.b, b: value });
  else if (name) choose({ [name]: value });
}

async function start() {
  catalog = await loadCatalog();
  maps = createMaps([...root.querySelectorAll(".map")], {
    onPoint: (longitude, latitude) => { marked = [longitude, latitude]; showReadout(); },
    onPick: (longitude, latitude) => { if (state.view === "year") choose({ cell: cellNumber(longitude, latitude) }); },
    onMove: (position) => {
      if (!state || position === state.position) return;
      state = { ...state, position };
      writeAddress(state, false);
    },
    onBox: chooseBox,
    onDraw: showStatus,
    keyStep: (degreesPerPixel) => (state.view === "year" ? CELL_DEGREES : KEY_PIXELS * degreesPerPixel),
  });
  root.addEventListener("change", onControl);
  element("controls").addEventListener("submit", (event) => event.preventDefault());
  element("draw-box").addEventListener("click", (event) => setDrawing(event.target.getAttribute("aria-pressed") !== "true"));
  window.addEventListener("hashchange", () => update(readAddress(), false));
  let shownTheme = theme();
  new MutationObserver(() => {
    if (theme() === shownTheme) return;
    shownTheme = theme();
    update(state, false);
  }).observe(document.body, { attributes: true, attributeFilter: ["class"] });
  await update(readAddress(), false);
}

start().catch(fail);
