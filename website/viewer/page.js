// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Connects the controls, the address, the map, the time and the numbers.
// Every choice goes through `change`. The page keeps what it shows until all files of the choice are there, then it changes at once.

import { isSlowLine, loadAreaSums, loadCatalog, loadInstruments, loadMatchups, readField } from "./data.js";
import { createMap } from "./maps.js";
import { coarseMaps, fieldEnds, viewOf } from "./pictures.js";
import { legendOf } from "./legend.js";
import { createMemory, once } from "./read.js";
import { nextPicture } from "./rest.js";
import { LAND_COLORS } from "./scales.js";
import { canShow, hasPeriods, isPair, needsMaps, periodOf, readAddress, validState, writeAddress } from "./state.js";
import { withPublishedErrors } from "./score-links.js";
import { areaScores, errorsInside, sharedSums, sumsIn } from "./statistics.js";
import { LEAD_DAYS, createTime, weekErrors } from "./time.js";
import { GLOSSES, answerText, depthsText, helpOf, kindText, layerText, methodText, missingText, modelText, noteOf, proofText, shortLabel, titleOf, variableText } from "./texts.js";
import { CELL_DEGREES, REFERENCE_MAPS, VARIABLES, areaOf, areasOf, boxAround, isInArea, partInside } from "./variables.js";

const COLORS = {
  light: { land: LAND_COLORS.light, coast: "#4d5456", ink: "#1f2529", halo: "#ffffff", veil: "#f6f6f3b0" },
  dark: { land: LAND_COLORS.dark, coast: "#aab4bd", ink: "#ffffff", halo: "#1c2128", veil: "#1c2128b0" },
};
const REST_MILLISECONDS = 200;
const SHARP_MILLISECONDS = 150;
// The colours of the forecasts change when one of their ends is off by more than this share of their range.
const COLOR_SLACK = 0.15;
// How long new colours are marked in the legend.
const NEW_COLORS_MILLISECONDS = 1500;
const LATE_MILLISECONDS = 1000;
const KEY_PIXELS = 10;
const LATE_TEXT = "Loading. Still showing the choice before.";
const NO_NUMBERS = { series: [], scores: null };

const root = document.getElementById("ocean-viewer");
const byId = (id) => document.getElementById(id);
const stage = byId("stage");
const status = byId("status");
const areaButton = byId("area");
const more = byId("more");
const depth = byId("depth");
const modelBoxes = [...stage.querySelectorAll(".model")];
// Whether the page has the layout of a phone, with the limit of style.css in letters.
const isNarrow = () => {
  const letter = parseFloat(getComputedStyle(document.documentElement).fontSize);
  return root.clientWidth <= 46 * letter && root.clientHeight >= 22 * letter;
};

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
// How near the forecasts of a square are.
const FORECASTS_ZOOM = 5;
let map;
let time;
let shownView = null;
// The part of the world that was on the screen when the colours of the forecasts were chosen, and whether the reader has moved the map since.
let seen = null;
let hasMoved = false;
let turn = 0;
let shownTurn = 0;
// The choices with their map and numbers in memory, `{ view, numbers, place }`, `place` the part of the world with all its files.
const prepared = createMemory(12, 40);
// The coarse maps of the other days and of the weeks around the one on the screen, to show another one at once.
const coarse = createMemory(36, 62);
const COARSE_AT_ONCE = 4;
// The place where the reader has chosen a day, and whether they have come to the weeks: only then more than coarse maps is worth loading.
let placeOfDays = "";
let usesWeeks = false;

const theme = () => (document.body.classList.contains("quarto-dark") ? "dark" : "light");
const labelOf = (name) => REFERENCE_MAPS[name] || catalog.models.find((model) => model.name === name).label;
const modelsAt = (lead) => catalog.models.filter(({ last_lead_day: last = 10 }) => lead <= last).map(({ name }) => name);

const contextOf = (ofState) => ({
  state: ofState, catalog, period: periodOf(ofState, catalog), variable: VARIABLES[ofState.variable], label: labelOf, theme: theme(),
  area: areaOf(ofState.area, catalog), seen, models: modelsAt(Number(ofState.lead)), degreesPerPixel: map.degreesPerPixel, hasPeriods: hasPeriods(ofState),
});

// The colours of the forecasts fit the place where the camera goes, unless the state holds them.
const contextAt = (ofState, place, aim = null) => {
  const context = contextOf(ofState);
  return { ...context, seen: aim || !ofState.colors ? partInside(place.boxes, context.area) : seen };
};
const keyOf = ({ state: { card, maps, position, ...choice }, theme: inTheme, seen: boxes }) => JSON.stringify([choice, inTheme, needsMaps(choice.view) && boxes]);
const coarseKeyOf = ({ state: ofState, theme: inTheme }) => ["variable", "layer", "lead", "a", "b", "colors", "start"].map((key) => ofState[key]).concat(inTheme).join("/");
const placeNow = () => map.placeOf(null, isPair(wanted));

// One line over the map: what happens, or what went wrong with a way to try again.
const notes = { late: "", map: "", numbers: "", view: "", choice: "" };
const retries = {};
function showNotes() {
  status.querySelector("span").textContent = [...new Set(Object.values(notes))].filter(Boolean).join(" ");
  status.querySelector("button").hidden = !Object.values(retries).some(Boolean);
}

function setNote(part, text, again = null) {
  notes[part] = text;
  retries[part] = again;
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

// The pictures of a state for the part of the world where they will be shown. On a slow line and under a moving hand they are coarse at first.
async function picturesOf(context, place, isWanted, { isFirst, isDragged }) {
  const view = await viewOf(context);
  if (!isWanted()) return { view };
  await map.load(view.pictures, isFirst ? "first" : "coarse", place);
  if (!isWanted() || isDragged) return { view };
  const sharp = map.load(view.pictures, "", place);
  sharp.catch(() => {});
  await Promise.race([sharp, new Promise((resolve) => { setTimeout(resolve, SHARP_MILLISECONDS); })]);
  return { view, sharp };
}

const afterPicture = async () => { await nextPicture(); await new Promise((resolve) => { setTimeout(resolve); }); };

let restTimer = 0;
// What a hand moves loads one choice at a time.
let loading = Promise.resolve();

// Another day or week from its coarse maps in memory. It has no points, and no value can be read from it. The fine maps come when the hand stops.
// Numbers that are not there in the next picture come with the fine maps.
async function coarseView(context) {
  const maps = needsMaps(context.state.view) && coarse.get(coarseKeyOf(context));
  if (!maps) return null;
  const numbers = await Promise.race([numbersOf(context), afterPicture().then(() => null)]);
  const pictures = shownView.pictures.map((picture, side) => ({ ...picture, images: maps[side]?.images, points: () => null, load: null }));
  return { view: { ...shownView, pictures, label: () => "" }, numbers };
}

/**
 * Loads the wanted state, then shows all of it at once. Until then, and when it fails, the page stays as it is.
 * Only the first map of the page does not wait for its points and numbers. The promise ends when the state is on the screen.
 * A choice in memory is there in the next picture. Under a moving hand only what differs from day to day changes, and the rest when it stops.
 */
async function load(isDragged = false, isNewStep = true) {
  clearTimeout(restTimer);
  turn += 1;
  const mine = turn;
  const isWanted = () => mine === turn;
  const [aim, isFirst] = [target, !shownView];
  const frame = boxAround(areaOf(wanted.area, catalog).boxes);
  const place = map.placeOf(aim, isPair(wanted), frame);
  const context = contextAt(wanted, place, aim);
  const inMemory = aim ? null : prepared.get(keyOf(context));
  const known = inMemory?.place === JSON.stringify(place) ? inMemory : !aim && !isFirst && (isDragged || wanted.lead !== state.lead || wanted.start !== state.start) && await coarseView(context).catch(() => null);
  if (!isWanted()) return;
  if (known && known !== inMemory && !isDragged) {
    await nextPicture();
    if (isWanted()) showMoving(context, known, frame);
  } else if (known) {
    await nextPicture();
    if (!isWanted()) return;
    if (isDragged) {
      showMoving(context, known, frame);
      restTimer = setTimeout(load, REST_MILLISECONDS);
    } else {
      showChosen(context, known, null, frame);
      writeAddress(state, isNewStep);
      loadAhead(isWanted);
    }
    return;
  }
  setWaiting(true);
  setNote("map", "");
  if (isFirst) {
    map.show([], COLORS[context.theme], isPair(wanted), frame);
    showState(context, aim);
  } else {
    showChoice(wanted);
    // While the days play, the day in words waits for its map.
    if (!time.isPlaying()) time.show(contextOf(wanted));
    await afterPicture();
    if (isDragged) await loading;
  }
  if (!isWanted()) return;
  const pictures = picturesOf(context, place, isWanted, { isFirst, isDragged });
  const numbers = (isFirst ? pictures.catch(() => {}) : Promise.resolve()).then(() => numbersOf(context)).catch((error) => ({ ...NO_NUMBERS, error }));
  loading = Promise.allSettled([pictures, numbers]);
  try {
    const { view, sharp } = await pictures;
    const ready = isFirst ? null : await numbers;
    if (!isWanted()) return;
    showChosen(context, { view, numbers: ready }, aim, frame);
    if (isDragged) restTimer = setTimeout(load, REST_MILLISECONDS);
    else {
      writeAddress(state, isNewStep);
      sharp.then(() => loadAhead(isWanted)).catch((error) => { if (isWanted()) fail("map", error, load); });
    }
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

// All of a choice at once. The first map of the page comes before its numbers.
function showChosen(context, { view, numbers }, aim, frame) {
  if (shownView) showState(context, aim);
  [shownTurn, shownView, seen] = [turn, view, context.seen];
  stage.classList.remove("moving");
  if (needsMaps(state.view)) keepColors(view.legend.scale);
  showArea();
  map.show(view.pictures, COLORS[context.theme], isPair(context.state), frame);
  if (aim) map.openCard(state.card);
  byId("help").innerHTML = helpOf(context);
  showLegend();
  if (numbers) showNumbers(context, numbers);
  setWaiting(false);
  if (hasMoved) fitColorsSoon();
}

// The map, the errors, the curve and the title of another day under a moving hand.
function showMoving(context, { view, numbers }, frame) {
  state = { ...context.state, position: state.position, card: state.card };
  [wanted, shownTurn, shownView] = [state, turn, view];
  stage.classList.add("moving");
  map.show(view.pictures, COLORS[context.theme], isPair(state), frame, true);
  byId("map-title").textContent = titleOf(context);
  time.show(context);
  setWaiting(!numbers);
  if (!numbers) return;
  time.showErrors(numbers.series);
  showErrors(context, numbers.scores);
  showAnswer(context, numbers.scores);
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

const daysAround = (lead) => Array.from({ length: LEAD_DAYS }, (_, index) => index + 1).sort((one, two) => Math.abs(one - lead) - Math.abs(two - lead) || two - one);
// The days of the views of a period come with the numbers above the slider.
const hasDaysInYear = (ofState) => !needsMaps(ofState.view) && hasPeriods(ofState) && ofState.from !== ofState.to;
const sceneOf = (ofState) => keyOf(contextAt({ ...ofState, lead: 1 }, placeNow()));

async function prepare(context, place) {
  const known = prepared.get(keyOf(context));
  const view = known?.view || await viewOf(context);
  if (!await map.load(view.pictures, "ahead")) return false;
  prepared.keep(keyOf(context), { view, numbers: await numbersOf(context), place });
  return true;
}

let preparing = "";
// Loads every forecast day of what is on the screen, the nearest first, until the reader chooses something else than a day.
async function prepareDays() {
  const scene = sceneOf(state);
  if (preparing === scene) return;
  preparing = scene;
  const nextMissing = () => {
    const place = placeNow();
    const isMissing = (context) => prepared.get(keyOf(context))?.place !== JSON.stringify(place);
    const context = daysAround(wanted.lead).map((lead) => contextAt({ ...state, lead }, place)).find(isMissing);
    return context && [context, JSON.stringify(place)];
  };
  try {
    for (let next = nextMissing(); next && sceneOf(wanted) === scene; next = nextMissing()) if (!await prepare(...next)) return;
  } finally { if (preparing === scene) preparing = ""; }
}

// The coarse maps of other days or weeks, a few at a time.
async function prepareCoarse(states, isWanted, open) {
  const missing = states.map(contextOf).filter((context) => coarse.get(coarseKeyOf(context)) === undefined);
  const prepareNext = async () => {
    while (missing.length && isWanted()) {
      const context = missing.shift();
      coarse.keep(coarseKeyOf(context), await coarseMaps(context, open));
    }
  };
  await Promise.all(Array.from({ length: COARSE_AT_ONCE }, prepareNext));
}

function nearestWeeks() {
  const distance = (start) => Math.abs(catalog.start_dates.indexOf(start) - catalog.start_dates.indexOf(state.start));
  return [...catalog.start_dates].sort((one, two) => distance(one) - distance(two)).slice(0, coarse.size - LEAD_DAYS);
}

const rest = () => new Promise((resolve) => { setTimeout(resolve, REST_MILLISECONDS); });
let aheadTurn = 0;
// What is around the screen, then the other days, coarse until the reader uses them. On a slow line only their coarse maps.
async function loadAhead(isChoice) {
  aheadTurn += 1;
  const mine = aheadTurn;
  const isWanted = () => mine === aheadTurn && isChoice();
  try {
    const isSlow = await isSlowLine();
    // A look at the map stops this, then it begins again.
    while (isWanted() && !(isSlow ? await map.load(shownView.pictures, "ahead") : await map.loadAround())) await rest();
    if (!isWanted()) return;
    if (needsMaps(state.view)) await prepareCoarse(daysAround(state.lead).map((lead) => ({ ...state, lead })), isWanted);
    if (isWanted()) await showDays();
    if (isSlow || !isWanted()) return;
    if (hasDaysInYear(state) || placeOfDays === JSON.stringify(placeNow())) await prepareDays();
    if (usesWeeks && needsMaps(state.view)) await prepareCoarse(nearestWeeks().map((start) => ({ ...state, start })), isWanted, readField);
  } catch (error) { console.warn(error); }
}

let moveTimer = 0;
// The days in memory get the files of the place where the map has come to rest.
function prepareSoon() {
  clearTimeout(moveTimer);
  moveTimer = setTimeout(() => { if (turn === shownTurn && map.isAtRest()) loadAhead(((mine) => () => mine === turn)(turn)); }, REST_MILLISECONDS);
}

// The errors of both models on each forecast day, above the slider.
async function showDays() {
  const context = contextOf(state);
  const numbers = await Promise.all(daysAround(0).map((lead) => numbersOf(contextOf({ ...context.state, lead }))));
  if (turn !== shownTurn) return;
  time.showDays(context, ["a", "b"].map((mark) => ({ mark, errors: numbers.map(({ scores }) => scores?.models.find(({ name }) => name === context.state[mark])?.error) })));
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
  const [shown, shared] = [sums, sharedSums(sums)].map((tables) => sumsIn(tables, catalog.start_dates.length, context.area.cells));
  return { shown, shared };
}

async function readNumbers(context) {
  const { state: { a, b }, models } = context;
  const names = [a, b].filter((name) => models.includes(name));
  const [sums, exact, instruments] = await Promise.all([names.length && context.hasPeriods ? readSums(context, names) : null, exactErrors(context), loadInstruments(context)]);
  const errors = sums ? weekErrors(sums.shown, names) : names.map(() => []);
  return {
    series: names.map((name, index) => ({ name, mark: name === a ? "a" : "b", label: labelOf(name), errors: errors[index] })),
    scores: withPublishedErrors(context, areaScores(context.period, names, sums, exact, instruments && instruments.inArea)),
  };
}

function showNumbers(context, { series, scores, error }) {
  time.showErrors(series);
  showModels(context, scores);
  showAnswer(context, scores);
  if (error) fail("numbers", error, load);
  else setNote("numbers", "");
}

function showAnswer(context, scores) {
  if (scores) byId("answer").innerHTML = answerText(context, scores);
}

function showErrors(context, scores) {
  modelBoxes.forEach((box, side) => { box.querySelector("button").innerHTML = modelText([context.state.a, context.state.b][side], context, scores); });
}

// Name and error of both models over their maps with the proof behind them.
function showModels(context, scores) {
  showErrors(context, scores);
  modelBoxes.forEach((box, side) => {
    const model = [context.state.a, context.state.b][side];
    box.querySelector("b").textContent = labelOf(model);
    box.querySelector("small").textContent = methodText(publicModels[model]?.method);
    box.querySelector(".proof").innerHTML = box.querySelector("button").innerHTML && proofText(context, scores);
  });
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

let shownLegend = "";
// Its marks can change with the zoom.
function showLegend() {
  const legend = legendOf(shownView.legend);
  if (legend === shownLegend) return;
  shownLegend = legend;
  const box = byId("scale");
  const isOpen = Boolean(box.querySelector("[open]"));
  keepFocus(box, () => { box.innerHTML = legend; });
  if (isOpen) box.querySelector(".menu")?.setAttribute("open", "");
}

// The keyboard stays on the button it was on.
function keepFocus(element, fill) {
  const focused = element.contains(document.activeElement) && document.activeElement;
  fill();
  if (focused) element.querySelector(focused.value ? `[value="${focused.value}"]` : "summary")?.focus();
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

const groupOf = (title, options) => (options ? `<optgroup label="${title}">${options}</optgroup>` : "");
const optionsOf = (choices) => choices.map(([value, text]) => `<option value="${value}">${text}</option>`).join("");

const WHAT_OPTIONS = optionsOf(Object.entries(VARIABLES).map(([name, { label }]) => [name, label]));

function setOptions(select, options, value) {
  if (select.innerHTML !== options) select.innerHTML = options;
  select.value = value;
}

// The models by kind and grid. One without files for the viewer is only on the Scores page.
function modelOptions(view) {
  const models = Object.entries(publicModels).filter(([name]) => catalog.models.some((model) => model.name === name));
  const groups = Map.groupBy(models.map(([name, model]) => ({ name, label: model.label, kind: kindText(model) })), ({ kind }) => kind);
  const choicesOf = (group) => optionsOf(group.map(({ name, label }) => [name, label]));
  return [...[...groups].map(([kind, group]) => groupOf(kind, choicesOf(group))),
    needsMaps(view) ? groupOf("Not a forecast", optionsOf(Object.entries(REFERENCE_MAPS))) : ""].join("");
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
  stage.elements.maps.value = state.maps;
  stage.elements.observations.checked = state.observations === "on";
  byId("map-title").textContent = titleOf(context);
  if (!shownView) showModels(context, null);
  setNote("choice", noteOf(context));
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
  const isSamePicture = Object.keys(changes).every((key) => ["lead", "start", "observations", "maps"].includes(key));
  // Another week keeps the colours as long as they fit.
  if ("start" in changes) hasMoved = usesWeeks = true;
  if ("lead" in changes) placeOfDays = JSON.stringify(placeNow());
  wanted = validState({ ...wanted, colors: isSamePicture ? wanted.colors : "", ...layer, ...changes }, catalog);
  noteSwap("view" in changes ? changes.view : before.view);
  // Another view can have maps of another size, so the area is fitted again unless the reader has moved them.
  if ("area" in changes || (wanted.view !== before.view && !wanted.position)) target = cameraOf(wanted);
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

function connectMenu(box, choose) {
  box.addEventListener("click", ({ target }) => {
    const { value } = target.closest("nav button") || {};
    if (!value) return;
    closeMenu(target.closest(".menu"));
    choose(value);
  });
}

function connect() {
  const { a, b, what, observations } = stage.elements;
  a.addEventListener("change", () => chooseModel("a", a.value));
  b.addEventListener("change", () => chooseModel("b", b.value));
  what.addEventListener("change", () => change({ variable: what.value }));
  depth.addEventListener("pointerenter", () => loadDepths(contextOf(wanted)));
  depth.addEventListener("toggle", () => { if (depth.open) { time.stop(); showDepths(); } });
  connectMenu(depth, (layer) => change({ layer }));
  connectMenu(byId("scale"), (error) => change({ error }));
  byId("views").addEventListener("change", ({ target }) => change({ view: target.value }));
  more.addEventListener("change", ({ target: { name, value } }) => { if (name === "maps") change({ maps: value }); });
  observations.addEventListener("change", () => change({ observations: observations.checked ? "on" : "off" }));
  modelBoxes.forEach((box) => box.querySelector("button").addEventListener("click", () => openProof(box)));
  byId("views").addEventListener("click", ({ target }) => { const reason = target.closest("label")?.title; if (reason) setNote("view", reason); });
  byId("use-view").addEventListener("click", () => change({ area: viewArea(), position: state.position }));
  status.querySelector("button").addEventListener("click", () => {
    const again = Object.values(retries).filter(Boolean);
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
    const open = stage.querySelector(".menu[open]");
    if (open) closeMenu(open); else if (isChoosing()) { closeAreas(); areaButton.focus(); } else if (stage.querySelector(".model.open")) openProof(null); else map.openCard("");
  });
  document.addEventListener("pointerdown", ({ target }) => {
    stage.querySelectorAll(".menu").forEach((menu) => { if (!menu.contains(target)) menu.open = false; });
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
    boxes: modelBoxes, neighbours: ["place", "views", "more", "time"].map(byId), texts: ["answer", "scale"].map(byId),
    areas: Object.keys(areasOf(catalog)).filter((name) => name !== "whole-ocean").map((name) => ({ name, ...areaOf(name, catalog) }))
      .map((area) => ({ ...area, label: shortLabel(area) })),
  }, {
    onLabel: (...asked) => shownView?.label(...asked) || "",
    onArea: chooseArea,
    onForecasts: (center) => change({ view: "forecasts", area: state.area, position: `${center},${FORECASTS_ZOOM}` }),
    onCorners: showCorners,
    onShape: (corners) => { byId("drawing").hidden = true; change({ area: corners.flat().join(","), position: map.position() }); },
    onMove: (position) => {
      if (shownView) showLegend();
      hasMoved ||= position !== null && position !== state.position;
      if (hasMoved) fitColorsSoon();
      if (position !== null) {
        state = { ...state, position };
        if (!target) wanted = { ...wanted, position };
        writeAddress(state, false);
        prepareSoon();
      }
      showUseView();
    },
    isNarrow,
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
  time = createTime({ bar: byId("time"), menu: byId("weeks") }, catalog.start_dates, change);
  connect();
  await followAddress();
}

begin();
