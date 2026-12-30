// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The bar below the map with the forecast day and the curve of the year, where one forecast or a period is chosen.

import { linePath, tickText, ticks } from "./charts.js";
import { needsMaps, timeChanges } from "./state.js";
import { aheadText, dateText, dayText, digitsText, periodText, placeText } from "./texts.js";

const PLAY_MILLISECONDS = 900;
export const LEAD_DAYS = 10;
const HEIGHT = 62;
const BOX = { left: 36, right: 10, top: 5, bottom: 15 };
const LINE_HEIGHT = 13;
const HANDLE = 5;
// Between the numbers and the first handle.
const GAP = 4;
const KNOB = 6;
const DAYS_BOX = { height: 20, side: 8, top: 2 };
// A pointer this near to a marker or to an end of the period takes it. A press that moves less than a drag is a click.
const REACH = { mouse: 7, touch: 18 };
const DRAG_PIXELS = 4;
const PLAY_SHAPE = "M3 1 14 8 3 15z";
const PAUSE_SHAPE = "M3 1h4v14H3zM9 1h4v14H9z";
const ARROWS = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 };

// What the errors of the weeks and those of the days belong to.
const choiceOf = ({ state }) => ["variable", "layer", "a", "b", "area"].map((key) => state[key]).join("/");
const weeksKeyOf = (context) => [choiceOf(context), context.state.lead].join("/");
const daysKeyOf = (context) => [choiceOf(context), ...context.period].join("/");
const wait = (milliseconds) => new Promise((resolve) => { setTimeout(resolve, milliseconds); });
const capital = (text) => text[0].toUpperCase() + text.slice(1);
const ordered = (weeks) => [Math.min(...weeks), Math.max(...weeks)];
const within = (value, lowest, highest) => Math.max(lowest, Math.min(highest, value));
const monthText = (start) => dateText(start, 0, { month: "short" });

/** The error of each model for each week, from the sums of `sumsIn`. */
export const weekErrors = ({ counts, squared }, names) => names.map((name) => squared[name].map((sum, index) => (counts[name][index] ? Math.sqrt(sum / counts[name][index]) : NaN)));

/** The year and its quarters, as names with the places of their first and last start dates. */
export function periodChoices(starts) {
  const quarters = Map.groupBy([...starts.keys()], (week) => Math.floor((Number(starts[week].slice(5, 7)) - 1) / 3));
  return [[`All ${starts[0].slice(0, 4)}`, [0, starts.length - 1]],
    ...[...quarters.values()].map((weeks) => [`${monthText(starts[weeks[0]])}-${monthText(starts[weeks.at(-1)])}`, [weeks[0], weeks.at(-1)]])];
}

// The smallest and the largest known error, never the same.
function rangeOf(series) {
  const known = series.flatMap(({ errors }) => [...errors]).filter(Number.isFinite);
  return known.length ? [Math.min(...known), Math.max(...known) + 1e-9] : null;
}

const linesOf = (series, x, y) => series.map(({ mark, errors }) => `<path class="${mark}" d="${linePath([...errors], x, y)}"/>`).join("");

/** The error of both models on each forecast day, each day above its stop on the slider. */
export function dayCurveOf(series, width) {
  const range = rangeOf(series);
  if (!range) return "";
  const { height, side, top } = DAYS_BOX;
  const x = (index) => side + (index * (width - 2 * side)) / (LEAD_DAYS - 1);
  const y = (error) => height - top - ((error - range[0]) / (range[1] - range[0])) * (height - 2 * top);
  return `<svg height="${height}" aria-hidden="true">${linesOf(series, x, y)}</svg>`;
}

const stepOf = (starts, width) => (width - BOX.left - BOX.right) / starts.length;

/** The band between two handles for the chosen weeks, or the marker of a single one. */
function chosenMarks([first, last], x, step, bottom) {
  const [from, to] = [x(first) - step / 2, x(last) + step / 2];
  if (first === last) return `${uprightLine("marker", x(first), bottom)}<circle class="marker" cx="${x(first)}" cy="${KNOB + 1}" r="${KNOB}"/>`;
  return [from - HANDLE, to].map((left) => `<rect class="handle" x="${left}" width="${HANDLE}" y="0" height="${bottom + 2}" rx="2"/>`).join("");
}

const uprightLine = (name, place, bottom) => `<line class="${name}" x1="${place}" x2="${place}" y1="0" y2="${bottom + 2}"/>`;

/** The errors of the year with their scale, whose numbers are times `factor`, the week under the pointer and, where weeks can be chosen, the chosen ones. */
export function curveOf({ series, starts, factor, chosen = null, pointed = null, width }) {
  const range = rangeOf(series);
  const [lowest, highest] = range || [0, 1];
  const levels = ticks(lowest, highest).filter((level) => level >= lowest && level <= highest);
  const [right, bottom, step] = [width - BOX.right, HEIGHT - BOX.bottom, stepOf(starts, width)];
  const x = (week) => BOX.left + (week + 0.5) * step;
  const y = (error) => bottom - ((error - lowest) / (highest - lowest)) * (bottom - BOX.top);
  const isQuarter = (start, week) => ["01", "04", "07", "10"].includes(start.slice(5, 7)) && start.slice(0, 7) !== starts[week - 1]?.slice(0, 7);
  const months = starts.map((start, week) => (isQuarter(start, week) ? `<text x="${x(week) - step / 2}" y="${HEIGHT - 3}">${monthText(start)}</text>` : ""));
  const ends = [levels[0], levels.at(-1)].filter((level, index) => index || y(level) - y(levels.at(-1)) >= LINE_HEIGHT);
  const lines = range && levels.length ? ends.map((level) => `<line class="grid" x1="${BOX.left}" x2="${right}" y1="${y(level)}" y2="${y(level)}"/>
    <text x="${BOX.left - HANDLE - GAP}" y="${Math.max(9, y(level) + 4)}" text-anchor="end">${tickText(level, levels, factor)}</text>`) : [];
  const isBand = chosen && chosen[0] !== chosen[1];
  return `<svg height="${HEIGHT}" aria-hidden="true">${lines.join("")}${months.join("")}
    ${isBand ? `<rect class="weeks" x="${x(chosen[0]) - step / 2}" width="${(chosen[1] - chosen[0] + 1) * step}" y="0" height="${bottom + 2}"/>` : ""}
    ${linesOf(series, x, y)}
    ${pointed === null ? "" : uprightLine("cursor", x(pointed), bottom)}
    ${chosen ? chosenMarks(chosen, x, step, bottom) : ""}</svg>`;
}

/**
 * What a press at `place` does, in weeks from the start of the year: the shape of the pointer, and the chosen weeks once the
 * pointer is over another week. `isOne` when the view shows one forecast and no period.
 */
export function gestureOf({ chosen: [first, last], count, isOne, place, reach }) {
  const pressed = Math.floor(place);
  const length = last - first + 1;
  const isNear = Math.abs(place - first - 0.5) <= reach + 0.5;
  if (isOne || (length === 1 && isNear)) return { cursor: isNear ? "grab" : "pointer", weeksAt: (week) => [week, week] };
  const inside = Math.min(reach, length / 3);
  if (length > 1 && place >= first - reach && place <= first + inside) return { cursor: "ew-resize", weeksAt: (week) => ordered([week, last]) };
  if (length > 1 && place >= last + 1 - inside && place <= last + 1 + reach) return { cursor: "ew-resize", weeksAt: (week) => ordered([first, week]) };
  if (length > 1 && length < count && pressed >= first && pressed <= last) {
    return { cursor: "grab", weeksAt: (week) => [0, length - 1].map((more) => within(first + week - pressed, 0, count - length) + more) };
  }
  return { cursor: "crosshair", weeksAt: (week) => ordered([pressed, week]) };
}

/**
 * The bar with the forecast day and the curve of the year, and the menu of the periods. `onChoose(changes, isDragged, isPlayed)`
 * gets the changes of the state, and returns a promise that ends when the choice is on the screen.
 */
export function createTime({ bar, menu }, starts, onChoose) {
  const [slider, play, day, valid, stops, date, whole, chart, label, dayChart] = ["input", "#play", "#day b", "#day small", ".stops", "#date", "#whole", ".year .chart", ".year .label", ".days .chart"]
    .map((selector) => bar.querySelector(selector));
  const choices = periodChoices(starts);
  let shown = null;
  let width = chart.clientWidth;
  // The errors of each week and of each forecast day, and the choices they belong to.
  let [series, seriesKey] = [[], ""];
  let [ofDays, daysKey] = [[], ""];
  let playing = 0;
  // The press under way, the weeks it has chosen until the page shows them, and the week under the pointer.
  let press = null;
  let moving = null;
  let pointed = null;

  const chosen = () => moving || shown.period;
  const showLabel = () => {
    // A finger that drags has the date above the curve, and the label would cover the slider.
    label.hidden = pointed === null || Boolean(press?.isDrag && press.isTouch);
    if (label.hidden) return;
    const errors = seriesKey === weeksKeyOf(shown) ? series.filter(({ errors: ofWeeks }) => Number.isFinite(ofWeeks[pointed])) : [];
    const values = errors.map(({ mark, errors: ofWeeks }) => `<span><i class="mark ${mark}"></i>${digitsText(ofWeeks[pointed], shown.variable)}</span>`);
    label.innerHTML = [`<b>${dayText(starts[pointed], 1)}</b>`, ...values, values.length ? shown.variable.unit : ""].join(" ");
    label.style.setProperty("--place", (BOX.left + (pointed + 0.5) * stepOf(starts, width)) / width);
  };
  let isAsked = false;
  // What changes at the same moment is drawn once.
  const draw = () => {
    if (isAsked || !shown) return;
    isAsked = true;
    queueMicrotask(() => {
      isAsked = false;
      chart.innerHTML = curveOf({ series, starts, factor: shown.variable.factor, chosen: chosen(), pointed, width });
      dayChart.innerHTML = dayCurveOf(ofDays, dayChart.clientWidth);
      chart.classList.toggle("old", seriesKey !== weeksKeyOf(shown));
      dayChart.classList.toggle("old", daysKey !== daysKeyOf(shown));
      showLabel();
    });
  };
  const choose = (weeks, isDragged = false) => onChoose(timeChanges(shown.state, weeks, shown.catalog), isDragged);

  const placeOf = ({ clientX }) => (clientX - chart.getBoundingClientRect().left - BOX.left) / stepOf(starts, width);
  const weekAt = (event) => within(Math.floor(placeOf(event)), 0, starts.length - 1);
  const gestureAt = (event) => gestureOf({
    chosen: chosen(), count: starts.length, isOne: needsMaps(shown.state.view), place: within(placeOf(event), 0, starts.length - 0.01),
    reach: (REACH[event.pointerType] || REACH.touch) / stepOf(starts, width),
  });
  const point = (week) => { pointed = week; draw(); };
  chart.addEventListener("pointerdown", (event) => {
    chart.setPointerCapture(event.pointerId);
    press = { ...gestureAt(event), from: event.clientX, isDrag: false, isTouch: event.pointerType === "touch" };
    point(weekAt(event));
  });
  chart.addEventListener("pointermove", (event) => {
    const week = weekAt(event);
    chart.style.cursor = press ? press.cursor.replace(/^grab$/, "grabbing") : gestureAt(event).cursor;
    if (press && Math.abs(event.clientX - press.from) > DRAG_PIXELS) press.isDrag = true;
    if (press?.isDrag && String(press.weeksAt(week)) !== String(chosen())) {
      moving = press.weeksAt(week);
      // A period that begins with one week is not yet a choice of one forecast.
      if (moving[0] !== moving[1] || shown.period[0] === shown.period[1]) choose(moving, true);
    }
    point(week);
  });
  chart.addEventListener("pointerup", (event) => {
    if (!press) return;
    const week = weekAt(event);
    moving = press.isDrag ? press.weeksAt(week) : [week, week];
    press = null;
    choose(moving);
    chart.style.cursor = gestureAt(event).cursor;
    point(event.pointerType === "mouse" ? week : null);
  });
  chart.addEventListener("pointercancel", () => { [press, moving] = [null, null]; point(null); });
  chart.addEventListener("pointerleave", () => { if (!press) point(null); });
  // The arrows move the chosen weeks. With Shift they make the period longer or shorter.
  chart.addEventListener("keydown", (event) => {
    const step = ARROWS[event.key];
    if (!step) return;
    event.preventDefault();
    const [first, last] = shown.period;
    const [length, isYear] = [last - first, last - first === starts.length - 1];
    const next = within(first + step, 0, starts.length - 1 - length);
    if (event.shiftKey && !needsMaps(shown.state.view)) choose([first, within(last + step, first, starts.length - 1)]);
    else choose(isYear ? [step > 0 ? first : last, step > 0 ? first : last] : [next, next + length]);
  });
  new ResizeObserver(() => { width = chart.clientWidth; draw(); }).observe(chart);

  const showMenu = (isOpen) => {
    menu.hidden = !isOpen;
    date.setAttribute("aria-expanded", isOpen);
    if (!isOpen) return;
    const [first, last] = shown.period;
    const week = starts.indexOf(shown.state.start);
    const offered = [["One forecast", first === last ? [first, first] : [week, week]], ...choices];
    // A period drawn on the curve is a choice of its own.
    if (offered.every(([, weeks]) => String(weeks) !== String(shown.period))) offered.unshift([periodText(shown), shown.period]);
    menu.innerHTML = offered.map(([text, weeks]) => `<button type="button" value="${weeks}" aria-pressed="${String(weeks) === String([first, last])}">${text}</button>`).join("");
  };
  const close = () => {
    if (menu.hidden) return false;
    if (menu.contains(document.activeElement)) date.focus();
    showMenu(false);
    return true;
  };
  date.addEventListener("click", () => showMenu(menu.hidden));
  menu.addEventListener("click", ({ target: { value } }) => {
    if (!value) return;
    close();
    choose(value.split(",").map(Number));
  });
  document.addEventListener("pointerdown", ({ target }) => { if (!menu.contains(target) && !date.contains(target)) close(); });
  whole.addEventListener("click", () => choose([0, starts.length - 1]));

  const showPlay = (isPlaying) => {
    play.setAttribute("aria-label", isPlaying ? "Pause" : "Play");
    play.title = isPlaying ? "Pause" : "Play";
    play.querySelector("path").setAttribute("d", isPlaying ? PAUSE_SHAPE : PLAY_SHAPE);
  };
  const start = async () => {
    playing = Date.now();
    showPlay(true);
    const mine = playing;
    while (playing === mine) {
      const lead = String((Number(shown.state.lead) % LEAD_DAYS) + 1);
      await Promise.all([onChoose({ lead }, true, true), wait(PLAY_MILLISECONDS)]);
    }
  };
  play.addEventListener("click", () => (playing ? onChoose({}) : start()));
  stops.innerHTML = Array.from({ length: LEAD_DAYS }, (_, index) => `<i>${index + 1}</i>`).join("");
  slider.addEventListener("input", () => onChoose({ lead: slider.value }, true));
  slider.addEventListener("change", () => onChoose({ lead: slider.value }));

  return {
    stop: () => { playing = 0; showPlay(false); },
    isPlaying: () => playing > 0,
    /** Closes the menu of the periods. Returns whether it was open. */
    close,
    /** Shows the chosen weeks and the day at once. The curves keep the errors they have until the new ones come. */
    show: (context) => {
      shown = context;
      if (!press) moving = null;
      const { state, period: [first, last], variable, area } = context;
      const [isOne, isYear] = [needsMaps(state.view), last - first === starts.length - 1];
      const period = capital(periodText(context));
      day.textContent = `Day ${state.lead}`;
      valid.textContent = first === last ? dayText(state.start, state.lead) : "";
      day.parentElement.title = aheadText(state.lead);
      slider.value = state.lead;
      slider.setAttribute("aria-valuetext", [day.textContent, valid.textContent].filter(Boolean).join(", "));
      [...stops.children].forEach((stop, index) => stop.classList.toggle("on", index + 1 === Number(state.lead)));
      date.textContent = period;
      date.disabled = isOne;
      whole.style.visibility = isOne || isYear ? "hidden" : "";
      if (isOne) close();
      const values = { label: `Start date. Average error (RMSE, ${variable.unit}) of each week, ${placeText(area)}, day ${state.lead}`, valuemin: 0, valuemax: starts.length - 1, valuenow: first, valuetext: period };
      Object.entries(values).forEach(([key, value]) => chart.setAttribute(`aria-${key}`, value));
      draw();
    },
    /** The errors of the weeks of the shown choice, `[{ name, mark, label, errors }]`. The speed of a current has none. */
    showErrors: (next) => { [series, seriesKey] = [next, weeksKeyOf(shown)]; draw(); },
    /** The errors of each forecast day of one choice, for the curve above the slider. */
    showDays: (context, next) => { if (daysKey === daysKeyOf(context)) return; [ofDays, daysKey] = [next, daysKeyOf(context)]; draw(); },
  };
}
