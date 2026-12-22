// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Connects the controls, the address, the map, the time and the numbers.
// Every choice goes through `change`. The page keeps what it shows until all files of the choice are there, then it changes at once.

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
const LATE_MILLISECONDS = 1000;
const KEY_PIXELS = 10;
const CELL_DEGREES = 5;
const WORLD = [-180, -90, 180, 90];
const LATE_TEXT = "Loading. The page still shows the choice before this one.";
const NO_NUMBERS = { series: [], exact: null, sentence: "", fill: (body) => { body.textContent = "The numbers could not be loaded."; } };

const root = document.getElementById("ocean-viewer");
const byId = (id) => document.getElementById(id);
const stage = byId("stage");
const status = byId("status");
const areaMenu = byId("area");
const controls = byId("controls");
const drawer = byId("drawer");
const isNarrow = window.matchMedia("(max-width: 760px)");

let catalog;
// What the page shows and what it loads. Both are the same when nothing is on its way.
let state;
let wanted;
// Where the camera goes with the wanted state: a position, a box, or null when it stays.
let target = null;
let map;
let time;
let shownView = null;
let turn = 0;
let shownTurn = 0;

const theme = () => (document.body.classList.contains("quarto-dark") ? "dark" : "light");
const labelOf = (name) => REFERENCE_MAPS[name] || catalog.models.find((model) => model.name === name).label;
const modelsAt = (lead) => catalog.models.filter(({ last_lead_day: last = 10 }) => lead <= last).map(({ name }) => name);

const contextOf = (ofState) => ({
  state: ofState, catalog, period: periodOf(ofState, catalog), variable: VARIABLES[ofState.variable], label: labelOf, theme: theme(),
  area: areaOf(ofState.area, catalog), models: modelsAt(Number(ofState.lead)), degreesPerPixel: map.degreesPerPixel,
});

// One line over the map: what happens, or what went wrong with a way to try again.
const notes = { late: "", map: "", numbers: "", view: "" };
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
  setNote(part, `The ${part} could not be loaded.${part === "map" && shownView ? " The page stays as it was." : ""}`, again);
}

let lateTimer = 0;
function setWaiting(isWaiting) {
  if (isWaiting === stage.classList.contains("waiting")) return;
  stage.classList.toggle("waiting", isWaiting);
  clearTimeout(lateTimer);
  setNote("late", "");
  if (isWaiting && shownView) lateTimer = setTimeout(() => setNote("late", LATE_TEXT), LATE_MILLISECONDS);
}

// The pictures of a state for the part of the world where they will be shown. On a slow line they are coarse at first.
async function picturesOf(context, place, isWanted) {
  const view = await viewOf(context);
  if (!isWanted()) return { view };
  await map.load(view.pictures, "coarse", place);
  if (!isWanted()) return { view };
  const sharp = map.load(view.pictures, "", place);
  sharp.catch(() => {});
  await Promise.race([sharp, new Promise((resolve) => { setTimeout(resolve, SHARP_MILLISECONDS); })]);
  return { view, sharp };
}

let restTimer = 0;
function saveAddress(isDragged, isNewStep) {
  clearTimeout(restTimer);
  if (isDragged) restTimer = setTimeout(() => writeAddress(state, true), REST_MILLISECONDS);
  else writeAddress(state, isNewStep);
}

/**
 * Loads the wanted state, then shows all of it at once. Until then, and when it fails, the page stays as it is.
 * Only the first map of the page does not wait for its numbers. The promise ends when the state is on the screen.
 */
async function load(isDragged = false, isNewStep = true) {
  turn += 1;
  const mine = turn;
  const isWanted = () => mine === turn;
  const [context, aim, isFirst] = [contextOf(wanted), target, !shownView];
  setWaiting(true);
  setNote("map", "");
  if (isFirst) showState(context, aim);
  const pictures = picturesOf(context, aim && !isFirst ? map.placeOf(aim) : undefined, isWanted);
  const numbers = (isFirst ? pictures.catch(() => {}) : Promise.resolve()).then(() => numbersOf(context)).catch((error) => ({ ...NO_NUMBERS, error }));
  try {
    const { view, sharp } = await pictures;
    const ready = isFirst ? null : await numbers;
    if (!isWanted()) return;
    if (!isFirst) showState(context, aim);
    shownTurn = mine;
    shownView = view;
    map.show(view.pictures, COLORS[context.theme]);
    showLegend(view);
    if (ready) showNumbers(context, ready);
    setWaiting(false);
    saveAddress(isDragged, isNewStep);
    sharp.then(() => loadAhead(isWanted)).catch((error) => { if (isWanted()) fail("map", error, load); });
  } catch (error) {
    if (!isWanted()) return;
    setWaiting(false);
    giveUp(error, context, aim);
  }
  if (!isFirst) return;
  drawer.classList.add("waiting");
  const ready = await numbers;
  if (isWanted()) showNumbers(context, ready);
}

function giveUp(error, context, aim) {
  time.stop();
  if (shownView) {
    [wanted, target] = [state, null];
    showState(contextOf(state), null);
    if (aim) map.moveTo(cameraOf(state));
  } else map.show([], COLORS[context.theme]);
  fail("map", error, () => { [wanted, target] = [context.state, aim]; return load(); });
}

// The days next to the chosen one, so that the day slider answers at once.
async function loadAhead(isWanted) {
  const lead = Number(state.lead);
  for (const near of [lead + 1, lead - 1, lead + 2].filter((day) => day >= 1 && day <= 10)) {
    if (!isWanted()) return;
    try {
      const context = contextOf({ ...state, lead: near });
      await map.load((await viewOf(context)).pictures, "ahead");
      if (isWanted()) await numbersOf(context);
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
async function shapeErrors({ state: { time: period, layer, start, lead }, variable, area, models }) {
  if (!area.outlines || period !== "week") return null;
  const matchups = await loadMatchups(models, variable.name, layer, start, lead);
  return matchups && errorsInside(matchups, (...position) => isInArea(area, ...position));
}

async function numbersOf(context) {
  const { state: { a, b, layer, lead, time: period }, variable, models, area } = context;
  const names = [a, b].filter((name) => models.includes(name));
  const sums = names.length && !area.outlines ? await loadSums(variable.name, layer, Number(lead), { squared: names }) : null;
  const exact = await shapeErrors(context);
  const errors = sums ? weekErrors(sums, names, catalog.start_dates.length, area.cells) : names.map(() => []);
  return {
    series: names.map((name, index) => ({ name, mark: name === a ? "a" : "b", label: labelOf(name), errors: errors[index] })), exact,
    sentence: sums && period === "year" ? sentenceOf(context, sums, names.length > 1 ? comparedSquares(context, sums) : []) : "",
    fill: drawer.hidden ? null : await drawerOf(context, exact),
  };
}

function showNumbers(context, { series, exact, sentence, fill, error }) {
  time.showErrors(series, exact);
  byId("sentence").textContent = sentence;
  drawer.classList.remove("waiting");
  if (!drawer.hidden && fill) fillDrawer(fill);
  else if (!drawer.hidden) showDrawer();
  if (error) fail("numbers", error, load);
  else setNote("numbers", "");
}

// Fills a drawer that was closed when the state was loaded.
async function showDrawer() {
  const [context, mine] = [contextOf(state), shownTurn];
  const isShown = () => mine === shownTurn && !drawer.hidden;
  drawer.classList.add("waiting");
  try {
    const show = await drawerOf(context, await shapeErrors(context));
    if (isShown()) fillDrawer(show);
  } catch (error) {
    if (!isShown()) return;
    fillDrawer(NO_NUMBERS.fill);
    fail("numbers", error, showDrawer);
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
  if (!isOpen) { byId("all-numbers").focus(); return; }
  drawer.querySelector(".body").textContent = "Loading.";
  drawer.querySelector("[value=close]").focus();
  if (shownView) showDrawer();
}

// The first words name an area, its outline shows the rest.
const shortArea = (name) => { const area = areaOf(name, catalog); return { name, ...area, label: area.label.split(",")[0] }; };

function showArea() {
  const { cells, outlines, isDrawn, label, corner } = shortArea(state.area);
  if (state.area === "whole-ocean") { map.showArea({ cells: [], label: "" }); return; }
  map.showArea({ cells, outlines, label: isDrawn ? "" : label, corner, veil: needsMaps(state.view) ? "" : COLORS[theme()].veil });
}

function cameraOf({ position, area }) {
  if (position) return position;
  const { boxes } = areaOf(area, catalog);
  const edge = (index, choose) => choose(...boxes.map((box) => box[index]));
  const box = [edge(0, Math.min), edge(1, Math.min), edge(2, Math.max), edge(3, Math.max)];
  return box[2] - box[0] === 360 ? WORLD : box;
}

const optionsOf = (choices) => choices.map(([value, text]) => `<option value="${value}">${text}</option>`).join("");

function whatOptions() {
  return Object.entries(VARIABLES).map(([name, { label, layers }]) => {
    const depths = Object.keys(layers);
    if (depths.length === 1) return optionsOf([[`${name}/${depths[0]}`, label]]);
    return `<optgroup label="${label}">${optionsOf(depths.map((depth) => [`${name}/${depth}`, `${label}, ${depthText(depth)}`]))}</optgroup>`;
  }).join("");
}

// The menus answer at once. The rest of the page follows when the choice is loaded.
function showChoice({ view, a, b, variable, layer, area }) {
  const forecasts = catalog.models.map(({ name }) => [name, labelOf(name)]);
  const models = optionsOf(needsMaps(view) ? [...forecasts, ...Object.entries(REFERENCE_MAPS)] : forecasts);
  Object.entries({ a, b }).forEach(([side, name]) => {
    const select = controls.elements[side];
    if (select.innerHTML !== models) select.innerHTML = models;
    select.value = name;
  });
  controls.elements.what.value = `${variable}/${layer}`;
  controls.elements.view.value = view;
  areaMenu.querySelector("summary").textContent = shortArea(area).label;
  areaMenu.querySelectorAll("nav button").forEach((button) => button.setAttribute("aria-pressed", button.value === area));
}

// All that is known without a file. The camera stays where the reader left it when it has no aim.
function showState(context, aim) {
  state = { ...context.state, position: aim ? context.state.position : state.position };
  [wanted, target] = [state, null];
  showChoice(state);
  root.querySelector(`[name=errors][value=${state.errors}]`).checked = true;
  root.querySelector("[name=observations]").checked = state.observations === "on";
  byId("errors-choice").hidden = !(state.view === "errors" && state.time === "year");
  byId("observations").hidden = !needsMaps(state.view);
  byId("map-title").textContent = titleOf(context);
  byId("sentence").hidden = state.time !== "year";
  byId("help").innerHTML = helpOf(context);
  setOffer(areaOffer(context));
  time.show(context);
  showArea();
  if (aim) map.moveTo(aim);
}

let dragTimer = 0;

/**
 * Applies a choice. While the weeks are dragged, their files wait until the slider rests.
 * Returns a promise that ends when the choice is on the screen.
 */
function change(changes, isDragged = false, isPlayed = false) {
  if (!isPlayed) time.stop();
  const old = wanted;
  wanted = validState({ ...wanted, ...changes }, catalog);
  if ("area" in changes) target = cameraOf(wanted);
  showChoice(wanted);
  setNote("view", "layer" in changes && needsMaps(old.view) && !needsMaps(wanted.view) ? "No forecast map at this depth, showing the errors." : "");
  clearTimeout(dragTimer);
  if (!isDragged || "lead" in changes) return load(isDragged);
  turn += 1;
  setWaiting(true);
  dragTimer = setTimeout(load, DRAG_MILLISECONDS, true);
  return Promise.resolve();
}

const chooseView = (view) => {
  const { mapLayer } = VARIABLES[wanted.variable];
  return change({ view, ...(needsMaps(view) ? { layer: mapLayer } : {}) });
};

function chooseTime(changes, ...how) {
  if (changes.time === "year" && needsMaps(wanted.view)) return change({ ...changes, view: "closer" }, ...how);
  if (changes.time === "week" && wanted.view === "closer") return change({ ...changes, view: "errors" }, ...how);
  return change(changes, ...how);
}

// Choosing the model of the other side swaps the two.
function chooseModel(side, name) {
  const other = side === "a" ? "b" : "a";
  return change({ [side]: name, ...(wanted[other] === name ? { [other]: wanted[side] } : {}) });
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
    if (areaMenu.open) map.moveTo(WORLD);
    else if (!target) map.moveTo(cameraOf(state));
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
  window.addEventListener("hashchange", followAddress);
  new MutationObserver(() => load(false, false)).observe(document.body, { attributeFilter: ["class"] });
  connectAreas();
}

function followAddress() {
  time.stop();
  setNote("view", "");
  drawArea(false);
  wanted = validState(readAddress(), catalog);
  target = cameraOf(wanted);
  return load(false, false);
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
    onMove: (position) => { 
      if (areaMenu.open) return;
      state = { ...state, position };
      if (!target) wanted = { ...wanted, position };
      writeAddress(state, false);
     },
    onWait: (isWaiting) => stage.classList.toggle("loading", isWaiting),
    onError: (error) => fail("map", error, load),
    keyStep: (degreesPerPixel) => (state.time === "year" ? CELL_DEGREES : KEY_PIXELS * degreesPerPixel),
    margins: cardMargins,
  });
  time = createTime({ weeks: byId("weeks"), days: byId("days") }, catalog.start_dates, chooseTime);
  connect();
  await followAddress();
  map.loadCoast().catch(console.warn);
}

byId("card").open = !isNarrow.matches;
begin();
