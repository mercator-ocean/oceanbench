// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Connects the controls, the address, the map, the time and the numbers.
// Every choice goes through `change`. The page keeps what it shows until all files of the choice are there, then it changes at once.

import { loadAreaSums, loadCatalog, loadInstruments, loadMatchups } from "./data.js";
import { createMap } from "./maps.js";
import { fieldEnds, viewOf } from "./pictures.js";
import { legendOf } from "./legend.js";
import { once } from "./read.js";
import { LAND_COLORS } from "./scales.js";
import { canShow, hasPeriods, isPair, needsMaps, periodOf, readAddress, validState, writeAddress } from "./state.js";
import { withPublishedErrors } from "./score-links.js";
import { areaScores, errorsInside, sharedSums, sumsIn } from "./statistics.js";
import { LEAD_DAYS, createTime, weekErrors } from "./time.js";
import { GLOSSES, answerText, basisText, depthsText, hasAnswer, helpOf, layerText, methodText, missingText, modelText, noteOf, proofText, shortLabel, sourcesText, titleOf, variableText } from "./texts.js";
import { REFERENCE_MAPS, VARIABLES, areaOf, areasOf, boxAround, isInArea, partInside } from "./variables.js";

const COLORS = {
  light: { land: LAND_COLORS.light, coast: "#5d6567", ink: "#1f2529", halo: "#ffffff", veil: "#f6f6f3b0" },
  dark: { land: LAND_COLORS.dark, coast: "#aab4bd", ink: "#ffffff", halo: "#1c2128", veil: "#1c2128b0" },
};
const REST_MILLISECONDS = 200;
const SHARP_MILLISECONDS = 150;
// The colours of the forecasts change when one of their ends is off by more than this share of their range.
const COLOR_SLACK = 0.15;
// How long new colours are marked in the legend.
const NEW_COLORS_MILLISECONDS = 1500;
const LATE_MILLISECONDS = 1000;
const HIDDEN_MILLISECONDS = 100;
const KEY_PIXELS = 10;
const CELL_DEGREES = 5;
const NEAR_DAYS = 3;
const LATE_TEXT = "Loading. Still showing the choice before.";
const NO_NUMBERS = { series: [], exact: null, scores: null };

const root = document.getElementById("ocean-viewer");
const byId = (id) => document.getElementById(id);
const stage = byId("stage");
const status = byId("status");
const areaButton = byId("area");
const more = byId("more");
const depth = byId("depth");
const modelBoxes = [...stage.querySelectorAll(".model")];
// Whether the page has the layout of a phone, with the limit of style.css in letters.
const isNarrow = () => root.clientWidth <= 46 * parseFloat(getComputedStyle(document.documentElement).fontSize);

let catalog;
// The label, method and grid of each model of the Scores page.
let publicModels;
// What the page shows and what it loads. Both are the same when nothing is on its way.
let state;
let wanted;
// The depth that the reader chose last. A variable without it does not make the page forget it.
let chosenLayer;
// Where the camera goes with the wanted state: a position, a box, or null when it stays.
let target = null;
let map;
let time;
let shownView = null;
// The part of the world that was on the screen when the colours of the forecasts were chosen, and whether the reader has moved the map since.
let seen = null;
let hasMoved = false;
let turn = 0;
let shownTurn = 0;

const theme = () => (document.body.classList.contains("quarto-dark") ? "dark" : "light");
const labelOf = (name) => REFERENCE_MAPS[name] || catalog.models.find((model) => model.name === name).label;
const modelsAt = (lead) => catalog.models.filter(({ last_lead_day: last = 10 }) => lead <= last).map(({ name }) => name);

const contextOf = (ofState) => ({
  state: ofState, catalog, period: periodOf(ofState, catalog), variable: VARIABLES[ofState.variable], label: labelOf, theme: theme(),
  area: areaOf(ofState.area, catalog), seen, models: modelsAt(Number(ofState.lead)), degreesPerPixel: map.degreesPerPixel, hasPeriods: hasPeriods(ofState),
});

// One line over the map: what happens, or what went wrong with a way to try again.
const notes = { late: "", map: "", numbers: "", view: "" };
const retries = {};
let offered = null;
function showNotes() {
  const button = status.querySelector("button");
  const canRetry = Object.values(retries).some(Boolean);
  status.querySelector("span").textContent = [...new Set([...Object.values(notes), offered?.text])].filter(Boolean).join(" ");
  button.hidden = !canRetry && !offered?.choice;
  button.textContent = canRetry || !offered?.choice ? "Try again" : offered.choice;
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

// A page in the background draws nothing, so it does not wait for its picture.
const nextPicture = () => new Promise((resolve) => {
  requestAnimationFrame(() => setTimeout(resolve));
  setTimeout(resolve, HIDDEN_MILLISECONDS);
});

/**
 * Loads the wanted state, then shows all of it at once. Until then, and when it fails, the page stays as it is.
 * Only the first map of the page does not wait for its points and numbers. The promise ends when the state is on the screen.
 * The colours of the wanted state stay. Without them they fit the place where the camera goes.
 */
async function load(isDragged = false, isNewStep = true) {
  turn += 1;
  const mine = turn;
  const isWanted = () => mine === turn;
  const [aim, isFirst] = [target, !shownView];
  const area = areaOf(wanted.area, catalog);
  const frame = boxAround(area.boxes);
  const place = map.placeOf(aim, isPair(wanted), frame);
  const context = { ...contextOf(wanted), seen: aim || !wanted.colors ? partInside(place.boxes, area) : seen };
  setWaiting(true);
  setNote("map", "");
  if (isFirst) {
    map.show([], COLORS[context.theme], isPair(wanted), frame);
    showState(context, aim);
  } else await nextPicture();
  if (!isWanted()) return;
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
    if (needsMaps(state.view)) keepColors(view.legend.scale);
    showArea();
    map.show(view.pictures, COLORS[context.theme], isPair(context.state), frame);
    if (aim) map.openCard(state.card);
    keepFocus(byId("scale"), () => { byId("scale").innerHTML = `${legendOf(view.legend)}${hasAnswer(context) ? "" : '<small class="basis"></small>'}`; });
    if (ready) showNumbers(context, ready);
    setWaiting(false);
    saveAddress(isDragged, isNewStep);
    if (hasMoved) fitColorsSoon();
    sharp.then(() => loadAhead(isWanted)).catch((error) => { if (isWanted()) fail("map", error, load); });
  } catch (error) {
    if (!isWanted()) return;
    setWaiting(false);
    giveUp(error, context, aim);
  }
  if (!isFirst) return;
  const ready = await numbers;
  if (!isWanted()) return;
  showNumbers(context, ready);
  if (state.card) map.openCard(state.card);
}

// The address holds the ends of the colours, so that it gives the same picture on another screen.
function keepColors({ minimum, maximum }) {
  const colors = [minimum, maximum].join(",");
  state = { ...state, colors };
  wanted = { ...wanted, colors };
}

// The colours follow the place on the screen when the map is at rest, but not while the days play, and only when they do not fit any more.
async function fitColors() {
  const isFree = () => state.view === "forecasts" && turn === shownTurn && !time.isPlaying() && map.isAtRest();
  if (!isFree()) return;
  const context = contextOf(state);
  const boxes = partInside(map.placeOf(null, isPair(state)).boxes, context.area);
  const [kept, fitting] = await Promise.all([state.colors, ""].map((colors) => fieldEnds({ ...context, seen: boxes, state: { ...state, colors } })));
  if (!isFree()) return;
  hasMoved = false;
  const [low, high] = kept.ends;
  const isOff = [low, high].some((end, index) => Math.abs(fitting.ends[index] - end) > COLOR_SLACK * (high - low));
  const isSame = String(kept.isBeyond) === String(shownView.legend.isBeyond) && isInside(boxes, context.area) === isInside(seen, context.area);
  if (!isOff && isSame) return;
  seen = boxes;
  if (isOff) wanted = { ...wanted, colors: "" };
  await load(false, false);
  if (isOff) byId("scale").querySelector(".ramp")?.animate([{ outline: "3px solid #f0a000" }, { outline: "3px solid transparent" }], NEW_COLORS_MILLISECONDS);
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
    if (aim) moveTo(cameraOf(state));
  } else map.show([], COLORS[context.theme]);
  fail("map", error, () => { [wanted, target] = [context.state, aim]; return load(); });
}

// The neighbours of the choice, so that the next one answers at once: the nearest days in full, then the other view, the other days and the other models at a glance.
function neighbours({ lead, view, error, a, b }) {
  const days = Array.from({ length: LEAD_DAYS }, (_, index) => index + 1).filter((day) => day !== Number(lead))
    .sort((one, two) => Math.abs(one - lead) - Math.abs(two - lead) || two - one);
  const models = catalog.models.map(({ name }) => name).filter((name) => ![a, b].includes(name));
  return [
    ...days.slice(0, NEAR_DAYS).map((day) => [{ lead: day }, "ahead"]),
    ...(view === "errors" ? [[{ error: error === "size" ? "direction" : "size" }, "glance"]] : []),
    [{ view: view === "forecasts" ? "errors" : "forecasts", colors: "" }, "glance"],
    ...days.slice(NEAR_DAYS).map((day) => [{ lead: day }, "glance"]),
    ...models.map((name) => [{ b: name, colors: "" }, "glance"]),
  ];
}

async function loadAhead(isWanted) {
  const ofDays = { [state.lead]: await numbersOf(contextOf(state)) };
  for (const [changes, purpose] of neighbours(state)) {
    if (!isWanted()) return;
    try {
      const context = contextOf({ ...state, ...changes });
      await map.load((await viewOf(context)).pictures, purpose);
      if (!isWanted()) return;
      const numbers = await numbersOf(context);
      if (changes.lead) {
        ofDays[changes.lead] = numbers;
        if (isWanted() && Object.keys(ofDays).length === LEAD_DAYS) showDays(ofDays);
      }
    } catch { return; }
  }
}

// The errors of both models on each forecast day, above the slider.
function showDays(ofDays) {
  const errorOf = ({ scores }, name) => scores?.models.find((model) => model.name === name)?.error;
  time.showDays(contextOf(state), ["a", "b"].map((mark) => ({ mark, errors: Object.values(ofDays).map((numbers) => errorOf(numbers, state[mark])) })));
}

// The speed of a current has no sums. Its numbers come from the observations of one week.
async function exactErrors({ hasPeriods: isSummed, period: [first], state: { layer, lead }, variable, area, models }) {
  if (isSummed) return null;
  const matchups = await loadMatchups(models, variable.name, layer, catalog.start_dates[first], lead);
  return matchups && errorsInside(matchups, (...position) => isInArea(area, ...position));
}

// The numbers of a choice seen or loaded ahead are there at once, in every view.
const numbersOf = (context) => once(
  `numbers/${["variable", "layer", "lead", "a", "b", "area"].map((key) => context.state[key]).join("/")}/${context.period}`, () => readNumbers(context),
);

async function readSums(context, names) {
  const sums = await loadAreaSums(context, names);
  const [shown, tested] = [sums, sharedSums(sums)].map((tables) => sumsIn(tables, catalog.start_dates.length, context.area.cells));
  return { shown, tested };
}

async function readNumbers(context) {
  const { state: { a, b }, models } = context;
  const names = [a, b].filter((name) => models.includes(name));
  const [sums, exact, instruments] = await Promise.all([names.length && context.hasPeriods ? readSums(context, names) : null, exactErrors(context), loadInstruments(context)]);
  const errors = sums ? weekErrors(sums.shown, names) : names.map(() => []);
  return {
    series: names.map((name, index) => ({ name, mark: name === a ? "a" : "b", label: labelOf(name), errors: errors[index] })), exact,
    scores: withPublishedErrors(context, areaScores(context.period, names, sums, exact, instruments && instruments.inArea)),
  };
}

function showNumbers(context, { series, exact, scores, error }) {
  time.showErrors(series, exact, sourcesText(scores?.instruments, context));
  showModels(context, scores);
  if (scores && hasAnswer(context)) byId("answer").innerHTML = answerText(context, scores);
  if (error) fail("numbers", error, load);
  else setNote("numbers", "");
}

// Name and error of both models over their maps with the proof behind them, and the observations once, in the legend.
function showModels(context, scores) {
  modelBoxes.forEach((box, side) => {
    const model = [context.state.a, context.state.b][side];
    const text = modelText(model, context, scores);
    box.querySelector("b").textContent = labelOf(model);
    box.querySelector("small").textContent = methodText(publicModels[model]?.method);
    box.querySelector("button").innerHTML = text;
    box.querySelector(".proof").innerHTML = text && proofText(context, scores);
  });
  const basis = byId("scale").querySelector(".basis");
  if (basis) basis.innerHTML = basisText(context, scores);
}

const loadDepths = async (context) => Object.fromEntries(await Promise.all(Object.keys(context.variable.layers).map(async (layer) =>
  [layer, (await numbersOf(contextOf({ ...context.state, layer })).catch(() => NO_NUMBERS)).scores])));

// Both errors at each depth. The depths are there at once, their bars when all are loaded.
async function showDepths() {
  const context = contextOf(wanted);
  const list = depth.querySelector("nav");
  const show = (scoresOf) => keepFocus(list, () => { list.innerHTML = depthsText(context, scoresOf); });
  show({});
  const scoresOf = await loadDepths(context);
  if (depth.open) show(scoresOf);
}

// The keyboard stays on the button it was on.
function keepFocus(element, fill) {
  const { value } = element.contains(document.activeElement) ? document.activeElement : {};
  fill();
  if (value) element.querySelector(`[value="${value}"]`)?.focus();
}

// Opens the proof under one model and closes the other. The proof of an open one closes, and all of them without a box.
function openProof(chosen) {
  modelBoxes.forEach((box) => {
    const isOpen = box === chosen && !box.classList.contains("open");
    box.classList.toggle("open", isOpen);
    box.querySelector("button").setAttribute("aria-expanded", isOpen);
  });
}

const isInside = (parts, { boxes }) =>
  parts.every((part) => boxes.some((box) => part.every((edge, side) => (side < 2 ? edge >= box[side] : edge <= box[side]))));

// The rest is dimmed, but not when the colours fit it.
function showArea() {
  const area = areaOf(state.area, catalog);
  map.showArea({ ...area, veil: isInside(seen, area) || !needsMaps(state.view) ? COLORS[theme()].veil : null });
}

function cameraOf(ofState) {
  if (ofState.position) return ofState.position;
  return boxAround(areaOf(ofState.area, catalog).boxes);
}

const groupOf = (title, options, isOff = false) => (options ? `<optgroup label="${title}" ${isOff ? "disabled" : ""}>${options}</optgroup>` : "");
const optionsOf = (choices) => choices.map(([value, text]) => `<option value="${value}">${text}</option>`).join("");

const WHAT_OPTIONS = optionsOf(Object.entries(VARIABLES).map(([name, { label }]) => [name, label]));

function setOptions(select, options, value) {
  if (select.innerHTML !== options) select.innerHTML = options;
  select.value = value;
}

// The models by kind and grid, and those that only the Scores page has.
function modelOptions(view) {
  const models = Object.entries(publicModels).map(([name, { label, method, resolution }]) => ({ name, label, kind: `${methodText(method)}, ${resolution}` }));
  const isShown = ({ name }) => catalog.models.some((model) => model.name === name);
  const groups = Map.groupBy(models.filter(isShown), ({ kind }) => kind);
  const choicesOf = (group) => optionsOf(group.map(({ name, label }) => [name, label]));
  return [...[...groups].map(([kind, group]) => groupOf(kind, choicesOf(group))),
    needsMaps(view) ? groupOf("Not a forecast", optionsOf(Object.entries(REFERENCE_MAPS))) : "",
    groupOf("No maps yet, see the Scores page", choicesOf(models.filter((model) => !isShown(model))), true)].join("");
}

// The menus and the time answer at once. The rest of the page follows when the choice is loaded.
function showChoice({ view, a, b, variable, layer, area }) {
  const models = modelOptions(view);
  const { elements } = stage;
  setOptions(elements.a, models, a);
  setOptions(elements.b, models, b);
  setOptions(elements.what, WHAT_OPTIONS, variable);
  elements.view.value = view;
  elements.what.title = GLOSSES[layer] || "";
  byId("views").querySelectorAll("input").forEach((input) => {
    const reason = input.value === view ? "" : missingText({ view: input.value, variable, layer, a, b });
    input.disabled = Boolean(reason);
    input.parentElement.title = reason;
  });
  const { label, layers } = VARIABLES[variable];
  const hasDepths = Object.keys(layers).length > 1;
  byId("place").querySelector("b").textContent = hasDepths ? label : variableText({ state: { layer }, variable: VARIABLES[variable] });
  depth.hidden = !hasDepths;
  const summary = depth.querySelector("summary");
  summary.textContent = layerText(layer);
  summary.setAttribute("aria-label", `Depth, ${summary.textContent}`);
  areaButton.textContent = shortLabel(areaOf(area, catalog));
}

// All that is known without a file. The camera stays where the reader left it when it has no aim.
function showState(context, aim) {
  state = { ...context.state, position: aim ? context.state.position : state.position, card: wanted.card };
  [wanted, target] = [state, null];
  showChoice(state);
  stage.dataset.view = state.view;
  const summary = more.querySelector("summary");
  [summary.textContent, summary.ariaLabel] = state.view === "closer" ? ["?", "Help"] : ["⋯", "More"];
  byId("answer").hidden = !hasAnswer(context);
  stage.elements.maps.value = state.maps;
  stage.elements.observations.checked = state.observations === "on";
  byId("map-title").textContent = titleOf(context);
  if (!shownView) showModels(context, null);
  byId("help").innerHTML = helpOf(context);
  setOffer(noteOf(context));
  showUseView();
  time.show(context);
  if (aim) moveTo(aim);
}

// A view that cannot show the choice gives way to another one, and a line says why.
const noteSwap = (asked) => setNote("view", !asked || asked === wanted.view ? "" : missingText({ ...wanted, view: asked }));

// The part of the world on the screen, as an area.
function viewArea() {
  const { boxes } = map.placeOf(null, isPair(state));
  const width = boxes.reduce((sum, [west, , east]) => sum + east - west, 0);
  if (width >= 360) return "whole-ocean";
  const [[west, south, , north], east] = [boxes[0], boxes.at(-1)[2]];
  return [west, Math.max(-90, south), east, Math.min(90, north)].map((value) => Number(value.toFixed(2))).join(",");
}

// The camera has a rounded place in the address, so an area taken from the view can differ from it by a hair.
function isView(area) {
  const [seen, asked] = [viewArea(), area].map((text) => text.split(",").map(Number));
  return viewArea() === area || (asked.length === 4 && seen.length === 4 && seen.every((value, corner) => Math.abs(value - asked[corner]) < 0.02 * (seen[3] - seen[1])));
}

const showUseView = () => { byId("use-view").hidden = !state.position || isChoosing() || isView(state.area); };

/** Applies a choice, in the view that can show it. Returns a promise that ends when the choice is on the screen. */
function change(changes, isDragged = false, isPlayed = false) {
  if (!isPlayed) time.stop();
  if (!("area" in changes)) closeAreas();
  const before = wanted;
  chosenLayer = changes.layer || chosenLayer;
  const layer = changes.variable && canShow({ ...before, variable: changes.variable, layer: chosenLayer }) ? { layer: chosenLayer } : {};
  const isSamePicture = Object.keys(changes).every((key) => ["lead", "observations", "maps"].includes(key));
  wanted = validState({ ...wanted, colors: isSamePicture ? wanted.colors : "", ...layer, ...changes }, catalog);
  noteSwap("view" in changes ? changes.view : before.view);
  // Another view can have maps of another size, so the area is fitted again unless the reader has moved them.
  if ("area" in changes || (wanted.view !== before.view && !wanted.position)) target = cameraOf(wanted);
  showChoice(wanted);
  // While the days play, the day in words waits for its map.
  if (!isPlayed) time.show(contextOf(wanted), true);
  return load(isDragged);
}

// Choosing the model of the other side swaps the two.
function chooseModel(side, name) {
  const other = side === "a" ? "b" : "a";
  return change({ [side]: name, ...(wanted[other] === name ? { [other]: wanted[side] } : {}) });
}

const chooseArea = (area) => change({ area, position: "" });

// The areas stand on the maps, which show the world until one is chosen or drawn.
const isChoosing = () => areaButton.getAttribute("aria-expanded") === "true";
function showBoxes(isOpen, isDrawing = false) {
  areaButton.setAttribute("aria-expanded", isOpen);
  byId("choosing").hidden = !isOpen || isDrawing;
  byId("drawing").hidden = !isOpen || !isDrawing;
}

function openAreas() {
  time.stop();
  time.close();
  showBoxes(true);
  map.chooseArea(state.area);
}

function closeAreas() {
  if (!isChoosing()) return;
  showBoxes(false);
  map.goBack();
}

function moveTo(aim) {
  showBoxes(false);
  map.moveTo(aim);
}

function showCorners(corners, isFull) {
  const [close, undo] = byId("drawing").querySelectorAll("button");
  close.disabled = corners.length < 3;
  undo.disabled = !corners.length;
  byId("drawing").querySelector("p").textContent = isFull ? "This is the last corner an area can have." : "Click the corners";
}

function connectAreas() {
  areaButton.addEventListener("click", () => { if (isChoosing()) closeAreas(); else openAreas(); });
  byId("choosing").addEventListener("click", ({ target: { value } }) => {
    if (value === "draw") { showBoxes(true, true); map.drawShape(); } else if (value) chooseArea(value);
  });
  byId("drawing").addEventListener("click", ({ target: { value } }) => {
    if (value === "close") map.closeShape();
    if (value === "undo") map.undoCorner();
    if (value === "cancel") closeAreas();
  });
}

function closeMenu(menu) {
  menu.open = false;
  menu.querySelector("summary").focus();
}

function connect() {
  const { a, b, what, observations } = stage.elements;
  a.addEventListener("change", () => chooseModel("a", a.value));
  b.addEventListener("change", () => chooseModel("b", b.value));
  what.addEventListener("change", () => change({ variable: what.value }));
  depth.addEventListener("pointerenter", () => loadDepths(contextOf(wanted)));
  depth.addEventListener("toggle", () => { if (depth.open) { time.stop(); showDepths(); } });
  depth.querySelector("nav").addEventListener("click", ({ target }) => {
    const { value } = target.closest("button") || {};
    if (!value) return;
    closeMenu(depth);
    change({ layer: value });
  });
  byId("views").addEventListener("change", ({ target }) => change({ view: target.value }));
  more.addEventListener("change", ({ target: { name, value } }) => { if (name === "maps") change({ maps: value }); });
  observations.addEventListener("change", () => change({ observations: observations.checked ? "on" : "off" }));
  byId("scale").addEventListener("change", ({ target: { name, value } }) => { if (name === "error") change({ error: value }); });
  modelBoxes.forEach((box) => box.querySelector("button").addEventListener("click", () => openProof(box)));
  byId("views").addEventListener("click", ({ target }) => { const reason = target.closest("label")?.title; if (reason) setNote("view", reason); });
  byId("use-view").addEventListener("click", () => change({ area: viewArea(), position: state.position }));
  status.querySelector("button").addEventListener("click", () => {
    const again = Object.values(retries).filter(Boolean);
    if (!again.length && offered?.choice) { change(offered.changes); return; }
    ["map", "numbers"].forEach((part) => setNote(part, ""));
    again.forEach((load) => load());
  });
  more.querySelector("[popovertarget]").addEventListener("click", () => { more.open = false; });
  more.querySelector("summary").addEventListener("click", (event) => {
    if (state.view !== "closer") return;
    event.preventDefault();
    byId("help").togglePopover();
  });
  stage.addEventListener("submit", (event) => event.preventDefault());
  document.addEventListener("keydown", ({ key }) => {
    if (key !== "Escape") return;
    if (time.close()) return;
    const open = [more, depth].find((menu) => menu.open);
    if (open) closeMenu(open); else if (isChoosing()) { closeAreas(); areaButton.focus(); } else if (stage.querySelector(".model.open")) openProof(null); else map.openCard("");
  });
  document.addEventListener("pointerdown", ({ target }) => {
    [more, depth].forEach((menu) => { if (!menu.contains(target)) menu.open = false; });
    if (!target.closest(".model")) openProof(null);
  });
  window.addEventListener("hashchange", followAddress);
  new MutationObserver(() => load(false, false)).observe(document.body, { attributeFilter: ["class"] });
  connectAreas();
}

function followAddress() {
  time.stop();
  const asked = readAddress();
  wanted = validState(asked, catalog);
  chosenLayer = wanted.layer;
  noteSwap(asked.view);
  target = cameraOf(wanted);
  return load(false, false);
}

// What the boxes over the map cover. The world is as wide as the map, so it stands above the boxes at the bottom as far as its height allows.
const margins = ([width, height], isWorld) => {
  const isHalf = height < 0.6 * byId("maps").clientHeight;
  if (isNarrow()) return isHalf ? [28, 8, 0, 8] : [64, 8, 8, 8];
  if (isHalf) return [52, 16, 72, 16];
  return [80, 16, isWorld ? Math.max(88, Math.min(200, height - 80 - width / 2)) : 88, 16];
};

async function begin() {
  setNote("map", "");
  try {
    catalog = await loadCatalog();
  } catch (error) {
    fail("map", error, begin);
    return;
  }
  publicModels = JSON.parse(byId("public-models").textContent);
  state = validState(readAddress(), catalog);
  map = createMap({
    element: byId("maps"), handle: byId("swipe"), labels: [...stage.querySelectorAll(".tip")].reverse(),
    boxes: modelBoxes, neighbours: ["place", "views", "more", "answer", "scale", "time"].map(byId),
    areas: Object.keys(areasOf(catalog)).filter((name) => name !== "whole-ocean").map((name) => ({ name, ...areaOf(name, catalog) }))
      .map((area) => ({ ...area, label: shortLabel(area) })),
  }, {
    onLabel: (...asked) => shownView?.label(...asked) || "",
    onArea: chooseArea,
    onForecasts: (area) => change({ view: "forecasts", area, position: "" }),
    onCorners: showCorners,
    onShape: (corners) => { byId("drawing").hidden = true; change({ area: corners.flat().join(","), position: map.position() }); },
    onMove: (position) => {
      hasMoved ||= position !== null && position !== state.position;
      if (hasMoved) fitColorsSoon();
      if (position !== null) {
        state = { ...state, position };
        if (!target) wanted = { ...wanted, position };
        writeAddress(state, false);
      }
      showUseView();
    },
    onCard: (card) => {
      if (card === state.card) return;
      [state, wanted] = [state, wanted].map((one) => ({ ...one, card }));
      writeAddress(state, false);
    },
    onWait: (isWaiting) => stage.classList.toggle("loading", isWaiting),
    onError: (error) => fail("map", error, load),
    keyStep: (degreesPerPixel) => (needsMaps(state.view) || (state.view === "errors" && state.from === state.to) ? KEY_PIXELS * degreesPerPixel : CELL_DEGREES),
    margins,
  });
  time = createTime({ bar: byId("time"), panel: byId("weeks") }, catalog.start_dates, change);
  connect();
  await followAddress();
}

begin();
