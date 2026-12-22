// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Connects the controls, the address, the map, the time and the numbers.
// Every choice goes through `change`. The page keeps what it shows until all files of the choice are there, then it changes at once.

import { loadCatalog, loadMatchups, loadSums } from "./data.js";
import { download, drawerOf } from "./drawer.js";
import { createMap } from "./maps.js";
import { comparedSquares, fieldEnds, viewOf } from "./pictures.js";
import { LAND_COLORS } from "./scales.js";
import { askedIn, isAlone, isPair, needsMaps, periodOf, readAddress, validState, writeAddress } from "./state.js";
import { areaScores, errorsInside } from "./statistics.js";
import { createTime, weekErrors } from "./time.js";
import { areaOffer, basisOf, helpOf, modelText, refusalOf, sentenceOf, shortLabel, titleOf, variableText, worldOffer } from "./texts.js";
import { REFERENCE_MAPS, VARIABLES, areaOf, areasOf, boxAround, hasYear, isInArea, partInside } from "./variables.js";

const COLORS = {
  light: { land: LAND_COLORS.light, coast: "#5d6567", ink: "#1f2529", halo: "#ffffff", veil: "#f6f6f3b0" },
  dark: { land: LAND_COLORS.dark, coast: "#aab4bd", ink: "#ffffff", halo: "#1c2128", veil: "#1c2128b0" },
};
const REST_MILLISECONDS = 200;
const SHARP_MILLISECONDS = 150;
// The colours of the forecasts change when one of their ends is off by more than this share of their range.
const COLOR_SLACK = 0.15;
const LATE_MILLISECONDS = 1000;
const KEY_PIXELS = 10;
const CELL_DEGREES = 5;
const LATE_TEXT = "Loading. The page still shows the choice before this one.";
const NO_NUMBERS = { series: [], exact: null, scores: null, sentence: "", offer: null, fill: (body) => { body.textContent = "The numbers could not be loaded."; } };

const root = document.getElementById("ocean-viewer");
const byId = (id) => document.getElementById(id);
const stage = byId("stage");
const status = byId("status");
const areaMenu = byId("area");
const more = byId("more");
const drawer = byId("drawer");
// Whether the page has the layout of a phone, with the limit of style.css in letters.
const isNarrow = () => root.clientWidth <= 46 * parseFloat(getComputedStyle(document.documentElement).fontSize);

let catalog;
let methods;
// What the page shows and what it loads. Both are the same when nothing is on its way.
let state;
let wanted;
// Where the camera goes with the wanted state: a position, a box, or null when it stays.
let target = null;
let map;
let time;
let shownView = null;
// The part of the world that was on the screen when the colours of the forecasts were chosen.
let seen = null;
let turn = 0;
let shownTurn = 0;

const theme = () => (document.body.classList.contains("quarto-dark") ? "dark" : "light");
const labelOf = (name) => REFERENCE_MAPS[name] || catalog.models.find((model) => model.name === name).label;
const modelsAt = (lead) => catalog.models.filter(({ last_lead_day: last = 10 }) => lead <= last).map(({ name }) => name);

const contextOf = (ofState) => ({
  state: ofState, catalog, period: periodOf(ofState, catalog), variable: VARIABLES[ofState.variable], label: labelOf, theme: theme(),
  area: areaOf(ofState.area, catalog), seen, models: modelsAt(Number(ofState.lead)), methods, degreesPerPixel: map.degreesPerPixel,
});

// One line over the map: what happens, or what went wrong with a way to try again.
const notes = { late: "", map: "", numbers: "" };
const retries = {};
let offered = null;
// The last choice that the view could not show.
let refusal = null;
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
async function picturesOf(context, place, isWanted, isFirst) {
  const view = await viewOf(context);
  if (!isWanted()) return { view };
  await map.load(view.pictures, isFirst ? "first" : "coarse", place);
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
 * Only the first map of the page does not wait for its points and numbers. The promise ends when the state is on the screen.
 * The colours fit the boxes `fitted`, or the place where the camera goes.
 */
async function load(isDragged = false, isNewStep = true, fitted = seen) {
  turn += 1;
  const mine = turn;
  const isWanted = () => mine === turn;
  const [aim, isFirst] = [target, !shownView];
  const area = areaOf(wanted.area, catalog);
  const frame = boxAround(area.boxes);
  const place = map.placeOf(aim, isPair(wanted), frame);
  const context = { ...contextOf(wanted), seen: aim ? partInside(place.boxes, area) : fitted };
  setWaiting(true);
  setNote("map", "");
  if (isFirst) {
    map.show([], COLORS[context.theme], isPair(wanted), frame);
    showState(context, aim);
  }
  const pictures = picturesOf(context, place, isWanted, isFirst);
  const numbers = (isFirst ? pictures.catch(() => {}) : Promise.resolve()).then(() => numbersOf(context)).catch((error) => ({ ...NO_NUMBERS, error }));
  try {
    const { view, sharp } = await pictures;
    const ready = isFirst ? null : await numbers;
    if (!isWanted()) return;
    if (!isFirst) showState(context, aim);
    shownTurn = mine;
    shownView = view;
    seen = context.seen;
    showArea();
    map.show(view.pictures, COLORS[context.theme], isPair(context.state), frame);
    showScale(view);
    if (ready) showNumbers(context, ready);
    setWaiting(false);
    saveAddress(isDragged, isNewStep);
    fitColorsSoon();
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

// The colours follow the place on the screen when the map is at rest, but not while the days play, and only when they do not fit any more.
async function fitColors() {
  const isFree = () => state.view === "forecasts" && turn === shownTurn && !time.isPlaying() && map.isAtRest();
  if (!isFree()) return;
  const context = contextOf(state);
  const boxes = partInside(map.placeOf(null, isPair(state)).boxes, context.area);
  const [[low, high], ends] = await Promise.all([seen, boxes].map((one) => fieldEnds({ ...context, seen: one })));
  if (isFree() && [low, high].some((end, index) => Math.abs(ends[index] - end) > COLOR_SLACK * (high - low))) load(false, false, boxes);
}

let fitTimer = 0;
function fitColorsSoon() {
  clearTimeout(fitTimer);
  fitTimer = setTimeout(() => fitColors().catch(console.warn), REST_MILLISECONDS);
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

// The colours of the map in one line, and what its marks are.
function showScale({ scale: { name = "", gradient, ends: [low, high], patches = [] } }) {
  const isMeasured = needsMaps(state.view) && state.observations === "on";
  const marks = [...patches.map(([color, text]) => [`patch ${color ? "" : "few"}`, color, text]), ...(isMeasured ? [["ring", "", "measured at sea"]] : [])];
  byId("scale").innerHTML = `${name ? `<b>${name}</b>` : ""}<span>${low}<i class="ramp" style="background: ${gradient}"></i>${high}</span>
    ${marks.map(([kind, color, text]) => `<span><i class="${kind}" style="${color ? `background: ${color}` : ""}"></i>${text}</span>`).join("")}`;
}

// The numbers that the sums of cells do not have, from the observations of one week: those of a drawn area and of the speed of a current.
async function exactErrors({ period: [first, last], state: { layer, lead }, variable, area, models }) {
  if (first !== last || (hasYear(variable) && !area.outlines)) return null;
  const matchups = await loadMatchups(models, variable.name, layer, catalog.start_dates[first], lead);
  return matchups && errorsInside(matchups, (...position) => isInArea(area, ...position));
}

async function numbersOf(context) {
  const { state: { a, b, view, layer, lead }, variable, models, area } = context;
  const names = [a, b].filter((name) => models.includes(name));
  const sums = names.length && hasYear(variable) && !area.outlines ? await loadSums(variable.name, layer, Number(lead), { squared: names }) : null;
  const exact = await exactErrors(context);
  const errors = sums ? weekErrors(sums, names, catalog.start_dates.length, area.cells) : names.map(() => []);
  const scores = areaScores(context, names, sums, exact);
  const squares = sums && names.length > 1 && !needsMaps(view) ? comparedSquares(context, sums) : [];
  return {
    series: names.map((name, index) => ({ name, mark: name === a ? "a" : "b", label: labelOf(name), errors: errors[index] })), exact, scores,
    sentence: needsMaps(view) ? "" : sentenceOf(context, scores, squares),
    offer: squares.length && scores.reason !== "weeks" ? worldOffer(context, squares) : null,
    fill: drawer.hidden ? null : await drawerOf(context, exact),
  };
}

let sentenceOffer = null;
function showNumbers(context, { series, exact, scores, sentence, offer, fill, error }) {
  time.showErrors(series, exact);
  showModels(context, scores);
  const [text, button] = byId("sentence").children;
  [text.textContent, button.textContent, sentenceOffer] = [sentence, offer?.choice || "", offer];
  byId("sentence").hidden = !sentence;
  button.hidden = !offer;
  drawer.classList.remove("waiting");
  if (!drawer.hidden && fill) fillDrawer(fill);
  else if (!drawer.hidden) showDrawer();
  if (error) fail("numbers", error, load);
  else setNote("numbers", "");
}

// Name, kind and error of both models at the line, with the area and the observations of the error.
function showModels(context, scores) {
  ["a", "b"].forEach((side) => {
    const [name, text, basis] = root.querySelector(`.model.${side}`).children;
    name.textContent = labelOf(context.state[side]);
    text.textContent = modelText(context.state[side], context, scores);
    basis.innerHTML = basisOf(context.state[side], context, scores);
  });
}

// Fills a drawer that was closed when the state was loaded.
async function showDrawer() {
  const [context, mine] = [contextOf(state), shownTurn];
  const isShown = () => mine === shownTurn && !drawer.hidden;
  drawer.classList.add("waiting");
  try {
    const show = await drawerOf(context, await exactErrors(context));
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

// The first words name an area, the map shows the rest.

// The rest is dimmed, but not when the colours fit it.
function showArea() {
  const area = areaOf(state.area, catalog);
  const isFitted = seen.every((part) => area.boxes.some((box) => part.every((edge, side) => (side < 2 ? edge >= box[side] : edge <= box[side]))));
  map.showArea({ ...area, veil: isFitted || state.view === "closer" ? COLORS[theme()].veil : null });
}

function cameraOf(ofState) {
  if (ofState.position) return ofState.position;
  return boxAround(areaOf(ofState.area, catalog).boxes);
}

const optionsOf = (choices) => choices.map(([value, text]) => `<option value="${value}">${text}</option>`).join("");

// Each depth of the observations is a choice. That of the forecast maps has the name of the map in the views with maps.
const whatOptions = (view) => optionsOf(Object.entries(VARIABLES).flatMap(([name, variable]) => Object.keys(variable.layers).map((layer) => [
  `${name}/${layer}`, variableText({ state: { view: layer === variable.mapLayer ? view : "closer", layer }, variable }),
])));

function setOptions(select, options, value) {
  if (select.innerHTML !== options) select.innerHTML = options;
  select.value = value;
}

// The menus answer at once. The rest of the page follows when the choice is loaded.
function showChoice({ view, a, b, variable, layer, area }) {
  const forecasts = catalog.models.map(({ name }) => [name, labelOf(name)]);
  const models = optionsOf(needsMaps(view) ? [...forecasts, ...Object.entries(REFERENCE_MAPS)] : forecasts);
  const { elements } = stage;
  setOptions(elements.a, models, a);
  setOptions(elements.b, models, b);
  setOptions(elements.what, whatOptions(view), `${variable}/${layer}`);
  elements.view.value = view;
  const what = variableText({ state: { view, layer }, variable: VARIABLES[variable] });
  const shortWhat = what.replace(/^Surface (.)/, (_, letter) => letter.toUpperCase());
  byId("place").querySelector("b").innerHTML = `<span>${what}</span><span>${shortWhat}</span>`;
  areaMenu.querySelector("summary").textContent = shortLabel(areaOf(area, catalog));
  areaMenu.querySelectorAll("nav button").forEach((button) => button.setAttribute("aria-pressed", button.value === area));
}

// All that is known without a file. The camera stays where the reader left it when it has no aim.
function showState(context, aim) {
  state = { ...context.state, position: aim ? context.state.position : state.position };
  [wanted, target] = [state, null];
  showChoice(state);
  stage.dataset.view = state.view;
  stage.elements.maps.value = state.maps;
  root.querySelector(".model.b").hidden = isAlone(state);
  stage.elements.observations.checked = state.observations === "on";
  stage.elements.observations.disabled = !needsMaps(state.view);
  byId("map-title").textContent = titleOf(context);
  if (!shownView) showModels(context, null);
  byId("help").innerHTML = helpOf(context);
  setOffer(refusal || areaOffer(context));
  time.show(context);
  if (aim) map.moveTo(aim);
}

/**
 * Applies a choice. When the view cannot show it, the page stays as it is, says why and offers what can be shown.
 * Returns a promise that ends when the choice is on the screen.
 */
function change(changes, isDragged = false, isPlayed = false) {
  if (!isPlayed) time.stop();
  refusal = refusalOf(wanted, changes, catalog);
  setOffer(refusal || areaOffer(contextOf(state)));
  if (refusal) { showChoice(wanted); return Promise.resolve(); }
  wanted = validState({ ...wanted, ...changes }, catalog);
  // Another view can have maps of another size, so the area is fitted again unless the reader has moved them.
  if ("area" in changes || ("view" in changes && !wanted.position)) target = cameraOf(wanted);
  showChoice(wanted);
  return load(isDragged);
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

function connectAreas() {
  const areas = Object.entries(areasOf(catalog));
  const nav = areaMenu.querySelector("nav");
  nav.innerHTML = areas.map(([name, area]) => `<button type="button" value="${name}" title="${area.label}">${shortLabel(area)}</button>`).join("") + "<button type=\"button\">Draw an area</button>";
  nav.addEventListener("click", ({ target }) => { if (target.value) chooseArea(target.value); else if (target.matches("button")) drawArea(true); });
  byId("drawing").addEventListener("click", ({ target: { value } }) => {
    if (value === "close") map.closeShape();
    if (value === "undo") map.undoCorner();
    if (value === "cancel") drawArea(false);
  });
}

function connect() {
  const { a, b, what, observations } = stage.elements;
  a.addEventListener("change", () => chooseModel("a", a.value));
  b.addEventListener("change", () => chooseModel("b", b.value));
  what.addEventListener("change", () => {
    const [variable, layer] = what.value.split("/");
    change({ variable, layer });
  });
  byId("views").addEventListener("change", ({ target }) => change({ view: target.value }));
  more.addEventListener("change", ({ target: { name, value } }) => { if (name === "maps") change({ view: "forecasts", maps: value }); });
  observations.addEventListener("change", () => change({ observations: observations.checked ? "on" : "off" }));
  byId("sentence").querySelector("button").addEventListener("click", () => change(sentenceOffer.changes));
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
  byId("all-numbers").addEventListener("click", () => { more.open = false; openDrawer(drawer.hidden); });
  more.querySelector("[popovertarget]").addEventListener("click", () => { more.open = false; });
  drawer.addEventListener("click", ({ target }) => {
    const value = target.closest("button")?.value;
    if (value === "close") openDrawer(false);
    else if (value === "download") download();
    else if (value) chooseModel("b", value);
  });
  stage.addEventListener("submit", (event) => event.preventDefault());
  document.addEventListener("keydown", ({ key }) => {
    if (key !== "Escape") return;
    const menu = [areaMenu, more].find(({ open }) => open);
    if (time.close()) return;
    if (menu) { menu.open = false; menu.querySelector("summary").focus(); } else if (!byId("drawing").hidden) drawArea(false); else if (drawer.contains(document.activeElement)) openDrawer(false); else map.closeLabel();
  });
  document.addEventListener("pointerdown", ({ target }) => {
    if (!more.contains(target)) more.open = false;
    if (!areaMenu.contains(target)) areaMenu.open = false;
  });
  // On a phone the drawer covers the page, so a touch beside it closes it.
  document.addEventListener("click", ({ target }) => { if (!drawer.hidden && isNarrow() && target.closest("#stage, header") && !drawer.contains(target)) openDrawer(false); }, true);
  window.addEventListener("hashchange", followAddress);
  new MutationObserver(() => load(false, false)).observe(document.body, { attributeFilter: ["class"] });
  connectAreas();
}

function followAddress() {
  time.stop();
  drawArea(false);
  wanted = validState(readAddress(), catalog);
  refusal = refusalOf(wanted, askedIn(readAddress(), catalog), catalog);
  target = cameraOf(wanted);
  return load(false, false);
}

// What the boxes over the map cover.
const margins = ([, height]) => {
  const isHalf = height < 0.6 * byId("maps").clientHeight;
  if (isNarrow()) return isHalf ? [16, 8, 36, 8] : [120, 8, 62, 8];
  return isHalf ? [52, 16, 72, 16] : [80, 16, 88, 16];
};

async function begin() {
  setNote("map", "");
  try {
    catalog = await loadCatalog();
  } catch (error) {
    fail("map", error, begin);
    return;
  }
  methods = JSON.parse(byId("model-methods").textContent);
  state = validState(readAddress(), catalog);
  map = createMap({
    element: byId("maps"), handle: byId("swipe"), labels: [...stage.querySelectorAll(".tip")].reverse(),
    boxes: [...stage.querySelectorAll(".model")], neighbours: [byId("place"), byId("views"), more],
  }, {
    onLabel: (...asked) => shownView?.label(...asked) || "",
    onPin: (longitude, latitude) => shownView?.nearest?.(longitude, latitude) || [longitude, latitude],
    onCorners: showCorners,
    onShape: (corners) => { drawArea(false); chooseArea(corners.flat().join(",")); },
    onMove: (position) => {
      state = { ...state, position };
      if (!target) wanted = { ...wanted, position };
      writeAddress(state, false);
      fitColorsSoon();
    },
    onWait: (isWaiting) => stage.classList.toggle("loading", isWaiting),
    onError: (error) => fail("map", error, load),
    keyStep: (degreesPerPixel) => (needsMaps(state.view) ? KEY_PIXELS * degreesPerPixel : CELL_DEGREES),
    margins,
  });
  time = createTime({ bar: byId("time"), panel: byId("weeks") }, catalog.start_dates, change);
  connect();
  await followAddress();
}

begin();
