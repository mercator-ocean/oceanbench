// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Connects the controls, the address, the map, the time and the numbers.
// Every choice goes through `change`: menus, title and address follow at once, the map and the numbers when their files are there.

import { loadCatalog, loadMatchups, loadSums } from "./data.js";
import { download, drawerOf } from "./drawer.js";
import { createMap } from "./maps.js";
import { comparedSquares, viewOf } from "./pictures.js";
import { LAND_COLORS } from "./scales.js";
import { needsMaps, periodOf, readAddress, validState, writeAddress } from "./state.js";
import { errorsInside } from "./statistics.js";
import { createTime, weekErrors } from "./time.js";
import { areaOffer, depthText, helpOf, sentenceOf, titleOf } from "./texts.js";
import { REFERENCE_MAPS, VARIABLES, areaAt, areaOf, areasOf, isInArea } from "./variables.js";

const COLORS = {
  light: { land: LAND_COLORS.light, coast: "#5d6567", ink: "#1f2529", halo: "#ffffff", veil: "#f6f6f3b0" },
  dark: { land: LAND_COLORS.dark, coast: "#aab4bd", ink: "#ffffff", halo: "#1c2128", veil: "#1c2128b0" },
};
const DRAG_MILLISECONDS = 80;
const REST_MILLISECONDS = 200;
const SHARP_MILLISECONDS = 150;
const KEY_PIXELS = 10;
const CELL_DEGREES = 5;
const WORLD = [-180, -90, 180, 90];

const root = document.getElementById("ocean-viewer");
const byId = (id) => document.getElementById(id);
const stage = byId("stage");
const status = byId("status");
const areaMenu = byId("area");
const controls = byId("controls");
const drawer = byId("drawer");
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
  state: ofState, catalog, period: periodOf(ofState, catalog), variable: VARIABLES[ofState.variable], label: labelOf, theme: theme(),
  area: areaOf(ofState.area, catalog), models: modelsAt(Number(ofState.lead)), degreesPerPixel: map.degreesPerPixel,
});

// One line over the map: what happens, or what went wrong with a way to try again.
const notes = { map: "", numbers: "", view: "" };
const retries = {};
let offered = null;
function showNotes() {
  const button = status.querySelector("button");
  const canRetry = Object.values(retries).some(Boolean);
  status.querySelector("span").textContent = [...new Set([...Object.values(notes), offered?.text])].filter(Boolean).join(" ");
  button.hidden = !canRetry && !offered;
  button.textContent = canRetry || !offered ? "Try again" : offered.choice;
}

function setNote(part, text, again = null) {
  notes[part] = text;
  retries[part] = again;
  showNotes();
}

// What the page cannot show, with a button for the nearest thing that it can.
function setOffer(offer) {
  offered = offer;
  showNotes();
}

function fail(part, error, again) {
  console.warn(error);
  setNote(part, `The ${part} could not be loaded.`, again);
}

// The old picture is dimmed while the new one is on its way, so that it is never taken for it. On a slow line the new one is coarse at first.
// Everything else waits for it: `onScreen` ends when it is there, or when it failed.
let onScreen = Promise.resolve();
async function showMap() {
  turn += 1;
  const mine = turn;
  const context = contextOf(state);
  let end;
  onScreen = new Promise((resolve) => { end = resolve; });
  stage.classList.add("waiting");
  try {
    const view = await viewOf(context);
    await map.load(view.pictures, "coarse");
    if (mine !== turn) return;
    const sharp = map.load(view.pictures);
    await Promise.race([sharp, new Promise((resolve) => { setTimeout(resolve, SHARP_MILLISECONDS); })]);
    if (mine !== turn) return;
    shownView = view;
    map.show(view.pictures, COLORS[context.theme]);
    showLegend(view);
    setNote("map", "");
    stage.classList.remove("waiting");
    end();
    await sharp;
    loadAhead(mine);
  } catch (error) {
    if (mine !== turn) return;
    shownView = null;
    map.show([], COLORS[context.theme]);
    stage.classList.remove("waiting");
    fail("map", error, showMap);
  } finally {
    end();
  }
}

// The days next to the chosen one, so that the day slider answers at once.
async function loadAhead(mine) {
  const lead = Number(state.lead);
  for (const near of [lead + 1, lead - 1, lead + 2].filter((day) => day >= 1 && day <= 10)) {
    if (mine !== turn) return;
    try {
      await map.load((await viewOf(contextOf({ ...state, lead: near }))).pictures, "ahead");
    } catch { return; }
  }
}

function showLegend({ scale, canShowObservations = true }) {
  root.querySelector("[name=observations]").disabled = !canShowObservations;
  const patches = (scale.patches || []).map(([color, text]) => `<span><i class="patch ${color ? "" : "few"}" style="${color ? `background: ${color}` : ""}"></i>${text}</span>`);
  byId("scale").innerHTML = `<b>${scale.name}</b><i class="ramp" style="background: ${scale.gradient}"></i>
    <span class="ends">${scale.ends.map((end) => `<span>${end}</span>`).join("")}</span>${patches.length ? `<span class="patches">${patches.join("")}</span>` : ""}`;
}

// The numbers of the chosen week inside a drawn area, from the observations.
async function shapeErrors({ variable, area, models }) {
  if (!area.outlines || state.time !== "week") return null;
  const matchups = await loadMatchups(models, variable.name, state.layer, state.start, state.lead);
  return matchups && errorsInside(matchups, (...position) => isInArea(area, ...position));
}

let numbersTurn = 0;
async function showNumbers() {
  numbersTurn += 1;
  const mine = numbersTurn;
  const context = contextOf(state);
  const names = [state.a, state.b].filter((name) => context.models.includes(name));
  drawer.classList.add("waiting");
  await onScreen;
  if (mine !== numbersTurn) return;
  try {
    const sums = names.length && !context.area.outlines ? await loadSums(context.variable.name, state.layer, Number(state.lead), { squared: names }) : null;
    const exact = await shapeErrors(context);
    if (mine !== numbersTurn) return;
    const errors = sums ? weekErrors(sums, names, catalog.start_dates.length, context.area.cells) : names.map(() => []);
    time.showErrors(names.map((name, index) => ({ name, mark: name === state.a ? "a" : "b", label: labelOf(name), errors: errors[index] })), exact);
    byId("sentence").textContent = sums && state.time === "year" ? sentenceOf(context, sums, names.length > 1 ? comparedSquares(context, sums) : []) : "";
    if (!drawer.hidden) {
      const show = await drawerOf(context, exact);
      if (mine !== numbersTurn) return;
      fillDrawer(show);
    }
    drawer.classList.remove("waiting");
    setNote("numbers", "");
  } catch (error) {
    if (mine !== numbersTurn) return;
    byId("sentence").textContent = "";
    time.showErrors([]);
    fillDrawer((body) => { body.textContent = "The numbers could not be loaded."; });
    fail("numbers", error, showNumbers);
  }
}

// The keyboard stays on the model it was on.
function fillDrawer(show) {
  const { value } = drawer.contains(document.activeElement) ? document.activeElement : {};
  show(drawer.querySelector(".body"));
  drawer.classList.remove("waiting");
  if (value) drawer.querySelector(`button[value="${value}"]`)?.focus();
}

function openDrawer(isOpen) {
  drawer.hidden = !isOpen;
  byId("all-numbers").setAttribute("aria-expanded", isOpen);
  if (isOpen) { drawer.querySelector("[value=close]").focus(); showNumbers(); } else byId("all-numbers").focus();
}

// The first words name an area, its outline shows the rest.
const shortArea = (name) => { const area = areaOf(name, catalog); return { name, ...area, label: area.label.split(",")[0] }; };

function showArea() {
  const { cells, outlines, isDrawn, label, corner } = shortArea(state.area);
  if (state.area === "whole-ocean") { map.showArea({ cells: [], label: "" }); return; }
  map.showArea({ cells, outlines, label: isDrawn ? "" : label, corner, veil: needsMaps(state.view) ? "" : COLORS[theme()].veil });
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
  areaMenu.querySelector("summary").textContent = shortArea(state.area).label;
  areaMenu.querySelectorAll("nav button").forEach((button) => button.setAttribute("aria-pressed", button.value === state.area));
  const context = contextOf(state);
  byId("map-title").textContent = titleOf(context);
  byId("sentence").hidden = state.time !== "year";
  byId("help").innerHTML = helpOf(context);
  setOffer(areaOffer(context));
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
  if (["area", "view", "time"].some((key) => state[key] !== old[key])) showArea();
  if ("area" in changes && !state.position) moveMap();
  setNote("view", "layer" in changes && needsMaps(old.view) && !needsMaps(state.view) ? "No forecast map at this depth, showing the errors." : "");
  clearTimeout(restTimer);
  const finish = () => { writeAddress(state, true); showNumbers(); };
  const { area, position, ...drawn } = state;
  // The colours of the forecasts follow the area.
  const isNewMap = (area !== old.area && state.view === "forecasts") || Object.keys(drawn).some((key) => drawn[key] !== old[key]);
  let shown = Promise.resolve();
  if (isNewMap) {
    clearTimeout(mapTimer);
    stage.classList.add("waiting");
    if (isDragged && !("lead" in changes)) mapTimer = setTimeout(showMap, DRAG_MILLISECONDS);
    else shown = showMap();
  }
  if (isDragged) restTimer = setTimeout(finish, REST_MILLISECONDS);
  else finish();
  return shown;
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

// While an area is drawn, a click on the map sets a corner.
function drawArea(isDrawing) {
  if (byId("drawing").hidden === !isDrawing) return;
  areaMenu.open = false;
  byId("drawing").hidden = !isDrawing;
  map.drawShape(isDrawing);
}

function showCorners(corners, isFull) {
  const [close, undo] = byId("drawing").querySelectorAll("button");
  close.disabled = corners.length < 3;
  undo.disabled = !corners.length;
  const next = close.disabled ? "Click on the map, corner after corner." : "Click the next corner. Done, Enter or a double click closes the area.";
  byId("drawing").querySelector("p").textContent = isFull ? "This is the last corner an area can have." : next;
}

function pointArea(name) {
  map.pointArea(name);
  areaMenu.querySelectorAll("nav button").forEach((button) => button.classList.toggle("pointed", button.value === name));
}

function connectAreas() {
  const names = Object.keys(areasOf(catalog));
  const nav = areaMenu.querySelector("nav");
  nav.innerHTML = names.map((name) => `<button type="button" value="${name}" title="${areasOf(catalog)[name].label}">${shortArea(name).label}</button>`).join("") + "<button type=\"button\">Draw an area</button>";
  nav.addEventListener("click", ({ target }) => { if (target.value) chooseArea(target.value); else if (target.matches("button")) drawArea(true); });
  byId("drawing").addEventListener("click", ({ target: { value } }) => {
    if (value === "close") map.closeShape();
    if (value === "undo") map.undoCorner();
    if (value === "cancel") drawArea(false);
  });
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
    if (!again.length && offered) { change(offered.changes); return; }
    ["map", "numbers"].forEach((part) => setNote(part, ""));
    again.forEach((load) => load());
  });
  byId("copy").addEventListener("click", async ({ target }) => {
    await navigator.clipboard.writeText(window.location.href);
    target.textContent = "Copied";
    setTimeout(() => { target.textContent = "Copy link"; }, 1500);
  });
  byId("all-numbers").addEventListener("click", () => openDrawer(drawer.hidden));
  drawer.addEventListener("click", ({ target }) => {
    const value = target.closest("button")?.value;
    if (value === "close") openDrawer(false);
    else if (value === "download") download();
    else if (value) chooseModel("b", value);
  });
  controls.addEventListener("submit", (event) => event.preventDefault());
  document.addEventListener("keydown", ({ key }) => {
    if (key !== "Escape") return;
    if (areaMenu.open) { areaMenu.open = false; areaMenu.querySelector("summary").focus(); } else if (!byId("drawing").hidden) drawArea(false); else if (drawer.contains(document.activeElement)) openDrawer(false); else map.closeLabel();
  });
  document.addEventListener("pointerdown", ({ target }) => { if (areaMenu.open && !areaMenu.contains(target) && !stage.contains(target)) areaMenu.open = false; });
  // On a phone the drawer covers the page, so a touch beside it closes it.
  document.addEventListener("click", ({ target }) => { if (isNarrow.matches && !drawer.hidden && target.closest("#controls, #stage, #time, header") && !drawer.contains(target)) openDrawer(false); }, true);
  window.addEventListener("hashchange", () => { state = validState(readAddress(), catalog); showAll(); });
  new MutationObserver(() => { showArea(); showMap(); }).observe(document.body, { attributeFilter: ["class"] });
  connectAreas();
}

function showAll() {
  time.stop();
  setNote("view", "");
  drawArea(false);
  showControls();
  showArea();
  moveMap();
  const shown = showMap();
  showNumbers();
  return shown;
}

const cardMargins = () => (isNarrow.matches ? [84, 8, 90, 8] : [16, 16, 16, 16]);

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
    onCorners: showCorners,
    onShape: (corners) => { drawArea(false); chooseArea(corners.flat().join(",")); },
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
