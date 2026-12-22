// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Connects the controls, the address, the map, the time and the numbers.
// Every choice goes through `change`: menus, title and address follow at once, the map and the numbers when their files are there.

import { loadCatalog, loadSums } from "./data.js";
import { createMap } from "./maps.js";
import { viewOf } from "./pictures.js";
import { LAND_COLORS, imageOf, pixelColor } from "./scales.js";
import { needsMaps, readAddress, validState, writeAddress } from "./state.js";
import { createTime, weekErrors } from "./time.js";
import { depthText, helpOf, sentenceOf, titleOf } from "./texts.js";
import { REFERENCE_MAPS, VARIABLES, areaAt, areaOf, areasOf } from "./variables.js";

const COLORS = {
  light: { land: LAND_COLORS.light, coast: "#5d6567", ink: "#1f2529", halo: "#ffffff", veil: "#f6f6f3" },
  dark: { land: LAND_COLORS.dark, coast: "#aab4bd", ink: "#ffffff", halo: "#1c2128", veil: "#1c2128" },
};
const VEIL_OPACITY = 0xb0;
const DRAG_MILLISECONDS = 80;
const REST_MILLISECONDS = 200;
const KEY_PIXELS = 10;
const CELL_DEGREES = 5;
const WORLD = [-180, -90, 180, 90];

const root = document.getElementById("ocean-viewer");
const byId = (id) => document.getElementById(id);
const stage = byId("stage");
const status = byId("status");
const areaMenu = byId("area");
const controls = byId("controls");
const isNarrow = window.matchMedia("(max-width: 760px)");

let catalog;
let state;
let map;
let time;
let shownView = null;
let turn = 0;

const theme = () => (document.body.classList.contains("quarto-dark") ? "dark" : "light");
const labelOf = (name) => REFERENCE_MAPS[name] || catalog.models.find((model) => model.name === name).label;
const modelsAt = (lead) => catalog.models.filter(({ last_lead_day: last = 10 }) => lead <= last).map(({ name }) => name);

const contextOf = (ofState) => ({
  state: ofState, catalog, variable: VARIABLES[ofState.variable], label: labelOf, theme: theme(),
  area: areaOf(ofState.area, catalog), models: modelsAt(Number(ofState.lead)), degreesPerPixel: map.degreesPerPixel,
});

// One line over the map: what happens, or what went wrong with a way to try again.
const notes = { map: "", numbers: "", view: "" };
const retries = {};
function setNote(part, text, again = null) {
  notes[part] = text;
  retries[part] = again;
  status.querySelector("span").textContent = [...new Set(Object.values(notes))].filter(Boolean).join(" ");
  status.querySelector("button").hidden = !Object.values(retries).some(Boolean);
}

function fail(part, error, again) {
  console.warn(error);
  setNote(part, `The ${part} could not be loaded.`, again);
}

// The old picture is dimmed while the new one is on its way, so that it is never taken for it.
async function showMap() {
  turn += 1;
  const mine = turn;
  const context = contextOf(state);
  stage.classList.add("waiting");
  try {
    const view = await viewOf(context);
    await map.load(view.pictures);
    if (mine !== turn) return;
    shownView = view;
    map.show(view.pictures, COLORS[context.theme]);
    showLegend(view);
    setNote("map", "");
    setNote("view", view.message);
    stage.classList.remove("waiting");
    loadAhead(mine);
  } catch (error) {
    if (mine !== turn) return;
    shownView = null;
    map.show([], COLORS[context.theme]);
    stage.classList.remove("waiting");
    fail("map", error, showMap);
  }
}

// The days next to the chosen one, so that the day slider answers at once.
async function loadAhead(mine) {
  const lead = Number(state.lead);
  for (const near of [lead + 1, lead - 1, lead + 2].filter((day) => day >= 1 && day <= 10)) {
    if (mine !== turn) return;
    try {
      await map.load((await viewOf(contextOf({ ...state, lead: near }))).pictures, true);
    } catch { return; }
  }
}

function showLegend({ scale, canShowObservations = true }) {
  root.querySelector("[name=observations]").disabled = !canShowObservations;
  const patches = (scale.patches || []).map(([color, text]) => `<span><i class="patch" style="${color ? `background: ${color}` : ""}"></i>${text}</span>`);
  byId("scale").innerHTML = `<b>${scale.name}</b><i class="ramp" style="background: ${scale.gradient}"></i>
    <span class="ends">${scale.ends.map((end) => `<span>${end}</span>`).join("")}</span>${patches.length ? `<span class="patches">${patches.join("")}</span>` : ""}`;
}

let numbersTurn = 0;
async function showNumbers() {
  numbersTurn += 1;
  const mine = numbersTurn;
  const context = contextOf(state);
  const names = [state.a, state.b].filter((name) => context.models.includes(name));
  try {
    const sums = names.length ? await loadSums(context.variable.name, state.layer, Number(state.lead), { squared: names }) : null;
    if (mine !== numbersTurn) return;
    const errors = sums ? weekErrors(sums, names, catalog.start_dates.length, context.area.cells) : [];
    time.showErrors(names.map((name, index) => ({ mark: name === state.a ? "a" : "b", label: labelOf(name), errors: errors[index] })));
    byId("sentence").textContent = sums ? sentenceOf(context, sums) : "";
    setNote("numbers", "");
  } catch (error) {
    if (mine !== numbersTurn) return;
    byId("sentence").textContent = "";
    time.showErrors([]);
    fail("numbers", error, showNumbers);
  }
}

// The map has room for the first words only.
const shortArea = (name) => { const area = areaOf(name, catalog); return { name, ...area, label: area.label.split(",")[0] }; };

function showArea() {
  const { cells, label, corner } = shortArea(state.area);
  const inside = new Set(state.area === "whole-ocean" ? [] : cells);
  const veil = ((pixelColor(COLORS[theme()].veil) & 0xffffff) | (VEIL_OPACITY << 24)) >>> 0;
  map.showArea({ cells: [...inside], label: inside.size ? label : "", corner, mask: inside.size ? imageOf(36, 72, (cell) => (inside.has(cell) ? 0 : veil)) : null });
}

function moveMap() {
  if (state.position) { map.goTo(state.position); return; }
  const { boxes } = areaOf(state.area, catalog);
  const edge = (index, choose) => choose(...boxes.map((box) => box[index]));
  const box = [edge(0, Math.min), edge(1, Math.min), edge(2, Math.max), edge(3, Math.max)];
  map.zoomTo(box[2] - box[0] === 360 ? WORLD : box);
}

const optionsOf = (choices) => choices.map(([value, text]) => `<option value="${value}">${text}</option>`).join("");

function whatOptions() {
  return Object.entries(VARIABLES).map(([name, { label, layers }]) => {
    const depths = Object.keys(layers);
    if (depths.length === 1) return optionsOf([[`${name}/${depths[0]}`, label]]);
    return `<optgroup label="${label}">${optionsOf(depths.map((depth) => [`${name}/${depth}`, `${label}, ${depthText(depth)}`]))}</optgroup>`;
  }).join("");
}

// Everything that is known without a file.
function showControls() {
  const forecasts = catalog.models.map(({ name }) => [name, labelOf(name)]);
  const models = optionsOf(needsMaps(state.view) ? [...forecasts, ...Object.entries(REFERENCE_MAPS)] : forecasts);
  ["a", "b"].forEach((name) => {
    const select = controls.elements[name];
    if (select.innerHTML !== models) select.innerHTML = models;
    select.value = state[name];
  });
  controls.elements.what.value = `${state.variable}/${state.layer}`;
  controls.elements.view.value = state.view;
  root.querySelector(`[name=errors][value=${state.errors}]`).checked = true;
  root.querySelector("[name=observations]").checked = state.observations === "on";
  byId("errors-choice").hidden = !(state.view === "errors" && state.time === "year");
  byId("observations").hidden = !needsMaps(state.view);
  areaMenu.querySelector("summary").textContent = areaOf(state.area, catalog).label;
  areaMenu.querySelectorAll("nav button").forEach((button) => button.setAttribute("aria-pressed", button.value === state.area));
  const context = contextOf(state);
  byId("map-title").textContent = titleOf(context);
  byId("help").innerHTML = helpOf(context);
  time.show(context);
}

let mapTimer = 0;
let restTimer = 0;

/**
 * Applies a choice. While a slider is dragged, the address and the numbers wait until it rests.
 * Returns a promise that ends when the map is there.
 */
function change(changes, isDragged = false, isPlayed = false) {
  if (!isPlayed) time.stop();
  const old = state;
  state = validState({ ...state, ...changes }, catalog);
  showControls();
  if (state.area !== old.area) showArea();
  if ("area" in changes && !state.position) moveMap();
  clearTimeout(restTimer);
  const finish = () => { writeAddress(state, true); showNumbers(); };
  if (isDragged) restTimer = setTimeout(finish, REST_MILLISECONDS);
  else finish();
  const { area, position, ...drawn } = state;
  if (Object.keys(drawn).every((key) => drawn[key] === old[key])) return Promise.resolve();
  clearTimeout(mapTimer);
  if (!isDragged || "lead" in changes) return showMap();
  stage.classList.add("waiting");
  mapTimer = setTimeout(showMap, DRAG_MILLISECONDS);
  return Promise.resolve();
}

const chooseView = (view) => {
  const { mapLayer } = VARIABLES[state.variable];
  return change({ view, ...(needsMaps(view) ? { layer: mapLayer } : {}) });
};

function chooseTime(changes, ...how) {
  if (changes.time === "year" && needsMaps(state.view)) return change({ ...changes, view: "closer" }, ...how);
  if (changes.time === "week" && state.view === "closer") return change({ ...changes, view: "errors" }, ...how);
  return change(changes, ...how);
}

// Choosing the model of the other side swaps the two.
function chooseModel(side, name) {
  const other = side === "a" ? "b" : "a";
  return change({ [side]: name, ...(state[other] === name ? { [other]: state[side] } : {}) });
}

const chooseArea = (area) => { areaMenu.open = false; change({ area, position: "" }); };

function pointArea(name) {
  map.pointArea(name);
  areaMenu.querySelectorAll("nav button").forEach((button) => button.classList.toggle("pointed", button.value === name));
}

function connectAreas() {
  const names = Object.keys(areasOf(catalog));
  const nav = areaMenu.querySelector("nav");
  nav.innerHTML = names.map((name) => `<button type="button" value="${name}">${areasOf(catalog)[name].label}</button>`).join("");
  nav.addEventListener("click", ({ target }) => { if (target.value) chooseArea(target.value); });
  ["pointerover", "focusin"].forEach((type) => nav.addEventListener(type, ({ target }) => { if (target.value) pointArea(target.value); }));
  areaMenu.addEventListener("toggle", () => {
    map.offerAreas(areaMenu.open ? names.slice(1).map(shortArea) : []);
    if (areaMenu.open) map.zoomTo(WORLD);
    else moveMap();
  });
}

function connect() {
  const { a, b, what } = controls.elements;
  what.innerHTML = whatOptions();
  a.addEventListener("change", () => chooseModel("a", a.value));
  b.addEventListener("change", () => chooseModel("b", b.value));
  what.addEventListener("change", () => {
    const [variable, layer] = what.value.split("/");
    change({ variable, layer });
  });
  byId("views").addEventListener("change", ({ target }) => chooseView(target.value));
  byId("errors-choice").addEventListener("change", ({ target }) => change({ errors: target.value }));
  root.querySelector("[name=observations]").addEventListener("change", ({ target }) => change({ observations: target.checked ? "on" : "" }));
  byId("zoom").addEventListener("click", ({ target }) => { if (target.value) map.zoomBy(Number(target.value)); });
  byId("world").addEventListener("click", () => chooseArea("whole-ocean"));
  status.querySelector("button").addEventListener("click", () => {
    const again = Object.values(retries).filter(Boolean);
    ["map", "numbers"].forEach((part) => setNote(part, ""));
    again.forEach((load) => load());
  });
  byId("copy").addEventListener("click", async ({ target }) => {
    await navigator.clipboard.writeText(window.location.href);
    target.textContent = "Copied";
    setTimeout(() => { target.textContent = "Copy link"; }, 1500);
  });
  controls.addEventListener("submit", (event) => event.preventDefault());
  document.addEventListener("keydown", ({ key }) => {
    if (key !== "Escape") return;
    if (areaMenu.open) { areaMenu.open = false; areaMenu.querySelector("summary").focus(); } else map.closeLabel();
  });
  document.addEventListener("pointerdown", ({ target }) => { if (areaMenu.open && !areaMenu.contains(target) && !stage.contains(target)) areaMenu.open = false; });
  window.addEventListener("hashchange", () => { state = validState(readAddress(), catalog); showAll(); });
  new MutationObserver(() => { showArea(); showMap(); }).observe(document.body, { attributeFilter: ["class"] });
  connectAreas();
}

function showAll() {
  time.stop();
  showControls();
  showArea();
  moveMap();
  showNumbers();
  return showMap();
}

const cardMargins = () => (isNarrow.matches ? [56, 8, 90, 8] : [24, 24, 24, byId("card").offsetWidth + 40]);

async function begin() {
  setNote("map", "");
  try {
    catalog = await loadCatalog();
  } catch (error) {
    fail("map", error, begin);
    return;
  }
  state = validState(readAddress(), catalog);
  map = createMap({ element: stage.querySelector(".map"), handle: byId("swipe"), names: byId("names"), labels: [...stage.querySelectorAll(".tip")].reverse() }, {
    onLabel: (...asked) => shownView?.label(...asked) || "",
    onPin: (longitude, latitude) => shownView?.nearest?.(longitude, latitude) || [longitude, latitude],
    onArea: (longitude, latitude, isChosen) => {
      const name = areaAt(longitude, latitude, catalog);
      if (!isChosen) pointArea(name);
      else if (name) chooseArea(name);
    },
    onMove: (position) => { if (!areaMenu.open) { state = { ...state, position }; writeAddress(state, false); } },
    onWait: (isWaiting) => stage.classList.toggle("loading", isWaiting),
    onError: (error) => fail("map", error, showMap),
    keyStep: (degreesPerPixel) => (state.time === "year" ? CELL_DEGREES : KEY_PIXELS * degreesPerPixel),
    margins: cardMargins,
  });
  time = createTime({ weeks: byId("weeks"), days: byId("days") }, catalog.start_dates, chooseTime);
  connect();
  await showAll();
  map.loadCoast().catch(console.warn);
}

byId("card").open = !isNarrow.matches;
begin();
