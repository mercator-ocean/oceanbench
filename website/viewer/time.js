// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The bar below the map with the forecast day and the curve of the year, where one forecast or a period is chosen.

import { linePath, tickDigits, ticks } from "./charts.js";
import { needsMaps, timeChanges } from "./state.js";
import { NO_YEAR_TEXT, aheadText, dateText, dayText, numberText, observationsText, periodText, placeText, yearOf } from "./texts.js";

const PLAY_MILLISECONDS = 900;
const CLOSE_MILLISECONDS = 500;
export const LEAD_DAYS = 10;
const HEIGHT = 46;
const BOX = { left: 32, right: 10, top: 4, bottom: 14 };
const HANDLE = 5;
const KNOB = 5;
// The text beside the marker of the maps goes to its left where the curve ends.
const MARKER_TEXT_WIDTH = 84;
const DAYS_BOX = { height: 24, side: 8, top: 2 };
// A pointer this near to an end of the period or to the marker of the maps takes it. A press that moves less than a drag is a click.
const REACH = { mouse: 7, touch: 16 };
const DRAG_PIXELS = 4;
const PLAY_SHAPE = "M3 1 14 8 3 15z";
const PAUSE_SHAPE = "M3 1h4v14H3zM9 1h4v14H9z";
const ARROWS = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 };

// What the errors belong to, without the forecast day.
const choiceOf = ({ state, period }) => [...["variable", "layer", "a", "b", "area"].map((key) => state[key]), ...period].join("/");
const wait = (milliseconds) => new Promise((resolve) => { setTimeout(resolve, milliseconds); });
const capital = (text) => text[0].toUpperCase() + text.slice(1);
const ordered = (weeks) => [Math.min(...weeks), Math.max(...weeks)];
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

/** The errors of the year with their scale, the chosen weeks between two handles, if any, the week under the pointer, and a marker with its text on the week of the maps. */
export function curveOf({ series, starts, chosen, pointed = null, marked = null, markedText = "", width }) {
  const range = rangeOf(series);
  const [lowest, highest] = range || [0, 1];
  const levels = ticks(lowest, highest).filter((level) => level >= lowest && level <= highest);
  const [right, bottom, step] = [width - BOX.right, HEIGHT - BOX.bottom, stepOf(starts, width)];
  const x = (week) => BOX.left + (week + 0.5) * step;
  const y = (error) => bottom - ((error - lowest) / (highest - lowest)) * (bottom - BOX.top);
  const isQuarter = (start, week) => ["01", "04", "07", "10"].includes(start.slice(5, 7)) && start.slice(0, 7) !== starts[week - 1]?.slice(0, 7);
  const months = starts.map((start, week) => (isQuarter(start, week) ? `<text x="${x(week) - step / 2}" y="${HEIGHT - 2}">${monthText(start)}</text>` : ""));
  const lines = range ? [...new Set([levels[0], levels.at(-1)])].map((level) => `<line class="grid" x1="${BOX.left}" x2="${right}" y1="${y(level)}" y2="${y(level)}"/>
    <text x="${BOX.left - 5}" y="${Math.max(9, y(level) + 4)}" text-anchor="end">${level.toFixed(tickDigits(levels))}</text>`) : [];
  const [from, to] = chosen ? [x(chosen[0]) - step / 2, x(chosen[1]) + step / 2] : [];
  const isAtEnd = x(marked) > right - MARKER_TEXT_WIDTH;
  return `<svg height="${HEIGHT}" aria-hidden="true">${lines.join("")}${months.join("")}
    ${chosen ? `<rect class="weeks" x="${from}" width="${to - from}" y="0" height="${bottom + 2}"/>` : ""}
    ${linesOf(series, x, y)}
    ${pointed === null ? "" : `<line class="cursor" x1="${x(pointed)}" x2="${x(pointed)}" y1="0" y2="${bottom}"/>`}
    ${(chosen ? [from - HANDLE, to] : []).map((left) => `<rect class="handle" x="${left}" width="${HANDLE}" y="0" height="${bottom + 2}" rx="2"/>`).join("")}
    ${marked === null ? "" : `<g class="marker"><line x1="${x(marked)}" x2="${x(marked)}" y1="0" y2="${bottom + 2}"/><circle cx="${x(marked)}" cy="${KNOB + 1}" r="${KNOB}"/>
      <text x="${x(marked) + (isAtEnd ? -2 : 2) * KNOB}" y="${2 * KNOB}" text-anchor="${isAtEnd ? "end" : "start"}">${markedText}</text></g>`}</svg>`;
}

/**
 * The bar with the curve of the year, and the panel of its values and choices. `onChoose(changes, isDragged, isPlayed)` gets
 * the changes of the state, and returns a promise that ends when the choice is on the screen.
 */
export function createTime({ bar, panel }, starts, onChoose) {
  const [slider, play, date, day, chart, dayChart] = ["input", "#play", "#date", "#day", ".year .chart", ".days .chart"].map((selector) => bar.querySelector(selector));
  const [title, hint, periods] = ["small", "p", ".periods"].map((selector) => panel.querySelector(selector));
  const choices = periodChoices(starts);
  let shown = null;
  let width = chart.clientWidth;
  // Whether the errors of the chosen weeks are still on their way.
  let isEarly = false;
  let series = [];
  let exact = null;
  let sources = "";
  // The errors of each forecast day, and the choice they belong to.
  let [ofDays, daysOf] = [[], ""];
  let playing = 0;
  // The week where the press began or the other end of the period, and the place of the pointer then.
  let anchor = null;
  let pressed = null;
  let pointed = null;
  // Whether the pointer moves the marker of the maps.
  let isMoving = false;
  // Whether the panel stays open without the pointer.
  let isKept = false;
  let closeTimer = 0;

  const isDragging = () => anchor !== null && pressed === null && !isMoving;
  // The week of the maps inside a longer period, null when they show no single forecast of one.
  const mapWeek = () => (needsMaps(shown.state.view) && shown.period[0] !== shown.period[1] ? starts.indexOf(shown.state.start) : null);
  const mapDay = () => dateText(shown.state.start, shown.state.lead - 1, { day: "numeric", month: "short" });
  const insidePeriod = (week) => Math.max(shown.period[0], Math.min(shown.period[1], week));
  const showHint = ([first, last]) => {
    const week = isDragging() ? first : pointed ?? first;
    const isPeriod = (isDragging() || pointed === null) && first !== last;
    const isExact = Boolean(exact) && week === shown.period[0];
    const errors = series.map(({ name, mark, label, errors: ofWeeks }) => [mark, label, isExact ? exact.errors[name] : ofWeeks[week]]);
    const when = capital(periodText({ catalog: shown.catalog, period: isPeriod ? [first, last] : [week, week] }));
    const texts = isPeriod || isEarly ? [] : errors.filter(([, , error]) => Number.isFinite(error)).map(([mark, label, error]) => `<span><i class="mark ${mark}"></i>${label} ${numberText(error, shown.variable)}</span>`);
    hint.innerHTML = [`<b>${when}</b>`, !isPeriod && week === mapWeek() ? "on the maps" : "", ...texts, isExact && !isPeriod && !isEarly ? `${observationsText(exact.count)}${sources}` : "", shown.hasPeriods ? "" : NO_YEAR_TEXT].join(" ");
  };
  let isAsked = false;
  // What changes at the same moment is drawn once.
  const draw = () => {
    if (isAsked) return;
    isAsked = true;
    queueMicrotask(() => { isAsked = false; drawNow(); });
  };
  const drawNow = () => {
    if (!shown) return;
    const chosen = isDragging() ? ordered([anchor, pointed]) : shown.period;
    chart.innerHTML = curveOf({ series, starts, chosen, pointed: isMoving ? null : pointed, marked: mapWeek(), markedText: `Map: ${mapDay()}`, width });
    dayChart.innerHTML = dayCurveOf(ofDays, dayChart.clientWidth);
    if (!panel.hidden) showHint(chosen);
  };
  const weekAt = ({ clientX }) => {
    const { left, width } = chart.getBoundingClientRect();
    return Math.max(0, Math.min(starts.length - 1, Math.floor((clientX - left - BOX.left) / stepOf(starts, width))));
  };
  // What the pointer takes: "marker", or the other end of the period when it is at one of its ends.
  const takenAt = ({ clientX, pointerType }) => {
    const [first, last] = shown.period;
    const { left, width } = chart.getBoundingClientRect();
    const ends = first === last ? [] : [[first, last], [last + 1, first]];
    const [away, taken] = [...(mapWeek() === null ? [] : [[mapWeek() + 0.5, "marker"]]), ...ends]
      .map(([week, name]) => [Math.abs(clientX - left - BOX.left - week * stepOf(starts, width)), name])
      .reduce((nearest, next) => (next[0] < nearest[0] ? next : nearest), [Infinity, null]);
    return away > (REACH[pointerType] || REACH.touch) ? null : taken;
  };
  const choose = (weeks) => onChoose(timeChanges(shown.state, weeks, shown.catalog));

  const show = (isOpen, isStaying = isKept) => {
    clearTimeout(closeTimer);
    isKept = isOpen && isStaying;
    if (panel.hidden !== isOpen) return;
    panel.hidden = !isOpen;
    date.setAttribute("aria-expanded", isOpen);
    draw();
  };

  const showPlay = (isPlaying) => {
    play.setAttribute("aria-label", isPlaying ? "Pause" : "Play");
    play.title = isPlaying ? "Pause" : "Play";
    play.querySelector("path").setAttribute("d", isPlaying ? PAUSE_SHAPE : PLAY_SHAPE);
  };
  const stop = () => { playing = 0; showPlay(false); };
  const start = async () => {
    playing = Date.now();
    showPlay(true);
    const mine = playing;
    while (playing === mine) {
      const lead = String((Number(shown.state.lead) % LEAD_DAYS) + 1);
      await Promise.all([onChoose({ lead }, true, true), wait(PLAY_MILLISECONDS)]);
    }
  };

  const chooseMoving = (weeks) => {
    if (String(weeks) !== String(shown.period)) onChoose(timeChanges(shown.state, weeks, shown.catalog), true);
  };

  const point = (week) => { pointed = week; draw(); };
  chart.addEventListener("pointerdown", (event) => {
    chart.setPointerCapture(event.pointerId);
    [anchor, pressed] = [weekAt(event), event.clientX];
    show(true, event.pointerType !== "mouse" || isKept);
    point(anchor);
  });
  chart.addEventListener("pointermove", (event) => {
    if (pressed !== null && Math.abs(event.clientX - pressed) > DRAG_PIXELS && shown.hasPeriods) {
      const taken = takenAt({ clientX: pressed, pointerType: event.pointerType });
      isMoving = taken === "marker";
      [anchor, pressed] = [isMoving ? anchor : taken ?? anchor, null];
    }
    point(isMoving ? insidePeriod(weekAt(event)) : weekAt(event));
    if (isMoving && pointed !== mapWeek()) onChoose({ start: starts[pointed] }, true);
    // The errors of any period are in memory, the maps of a week are not.
    if (isDragging() && !needsMaps(shown.state.view)) chooseMoving(ordered([anchor, pointed]));
  });
  chart.addEventListener("pointerup", ({ pointerType }) => {
    if (anchor === null) return;
    const isPeriod = isDragging();
    const isDragged = pressed === null;
    const weeks = isPeriod ? ordered([anchor, pointed]) : [pointed, pointed];
    const isForMaps = isMoving || (!isPeriod && mapWeek() !== null && pointed === insidePeriod(pointed));
    [anchor, pressed, isMoving] = [null, null, false];
    if (isForMaps) onChoose({ start: starts[pointed] });
    else choose(weeks);
    // On a phone the panel is over the map, and a finger has no way to leave it.
    if (isDragged && pointerType !== "mouse") show(false);
  });
  chart.addEventListener("pointercancel", () => { [anchor, pressed, isMoving] = [null, null, false]; point(null); });
  chart.addEventListener("pointerenter", (event) => {
    if (event.pointerType !== "mouse") return;
    show(true);
    point(weekAt(event));
  });
  chart.addEventListener("pointerleave", () => { if (anchor === null) point(null); });
  // The panel stays while the pointer goes from the curve to it.
  [chart, panel].forEach((part) => {
    part.addEventListener("pointerenter", () => clearTimeout(closeTimer));
    part.addEventListener("pointerleave", () => { if (!isKept && anchor === null) closeTimer = setTimeout(() => show(false), CLOSE_MILLISECONDS); });
  });
  // The arrows move the week, or the marker inside a longer period. With Shift they make the period longer or shorter.
  chart.addEventListener("keydown", (event) => {
    const step = ARROWS[event.key];
    if (!step) return;
    event.preventDefault();
    show(true, true);
    const [first, last] = shown.period;
    const next = (week) => Math.max(0, Math.min(starts.length - 1, week + step));
    if (mapWeek() !== null && !event.shiftKey) {
      pointed = insidePeriod(next(mapWeek()));
      onChoose({ start: starts[pointed] });
    } else choose(event.shiftKey && shown.hasPeriods ? [first, Math.max(first, next(last))] : [next(first), next(first)]);
  });
  new ResizeObserver(() => { width = chart.clientWidth; draw(); }).observe(chart);
  date.addEventListener("click", () => show(panel.hidden || !isKept, true));
  document.addEventListener("pointerdown", (event) => { if (!event.composedPath().some(({ id }) => ["weeks", "time", "status"].includes(id))) show(false); });
  periods.addEventListener("click", ({ target: { value } }) => {
    if (value === "one") choose([starts.indexOf(shown.state.start), starts.indexOf(shown.state.start)]);
    else if (value) choose(choices[value][1]);
  });
  slider.addEventListener("input", () => onChoose({ lead: slider.value }, true));
  slider.addEventListener("change", () => onChoose({ lead: slider.value }));
  play.addEventListener("click", () => (playing ? onChoose({}) : start()));

  const showPeriods = ({ period: [first, last], hasPeriods }) => {
    const buttonOf = (value, text, isChosen, isOff) => `<button type="button" value="${value}" aria-pressed="${isChosen}" ${isOff ? "disabled" : ""}>${text}</button>`;
    const focused = periods.contains(document.activeElement) ? document.activeElement.value : null;
    periods.innerHTML = [buttonOf("one", "One forecast", first === last, false),
      ...choices.map(([text, [from, to]], index) => buttonOf(index, text, first === from && last === to, !hasPeriods))].join("");
    if (focused) periods.querySelector(`[value="${focused}"]`).focus();
  };

  return {
    stop,
    isPlaying: () => playing > 0,
    /** Closes the panel of the year. Returns whether it was open. */
    close: () => {
      if (panel.hidden) return false;
      if (panel.contains(document.activeElement)) date.focus();
      show(false);
      return true;
    },
    /** Shows the chosen weeks and the day at once. The curve keeps the errors it has, `isWaiting` when they are those of the choice before. */
    show: (context, isWaiting = false) => {
      // Another forecast on the maps leaves the errors as they are.
      isEarly = isWaiting && (isEarly || Object.keys(context.state).some((key) => key !== "start" && context.state[key] !== shown?.state[key]));
      shown = context;
      if (!isWaiting && daysOf !== choiceOf(context)) ofDays = [];
      const { state: { lead, start: shownStart }, period: [first, last], variable, area, catalog } = context;
      const period = capital(periodText(context));
      const when = first === last ? dayText(shownStart, lead) : "";
      const isMarked = mapWeek() !== null;
      date.title = `Past forecasts, ${yearOf(catalog)}`;
      date.querySelector(".start").textContent = isMarked ? `Numbers: ${periodText(context)}` : period;
      date.querySelector(".valid").textContent = `Day ${lead}, ${when || periodText(context)}`;
      day.textContent = `Day ${lead}${when && `, ${when}`}`;
      slider.value = lead;
      slider.title = aheadText(lead);
      day.title = slider.title;
      slider.setAttribute("aria-valuetext", day.textContent);
      title.innerHTML = `<b>Average error of each week</b> (RMSE, ${variable.unit})`;
      title.title = `${date.title}, ${placeText(area)}, day ${lead}`;
      showPeriods(context);
      Object.entries({ min: 0, max: starts.length - 1, now: mapWeek() ?? first, text: isMarked ? `${period}, maps of ${mapDay()}` : period }).forEach(([key, value]) => chart.setAttribute(`aria-value${key}`, value));
      draw();
    },
    /**
     * The errors of the weeks, `[{ name, mark, label, errors }]`. The speed of a current has none, but
     * `ofChosen`, `{ count, errors: { name: error } }`, holds those of the chosen week.
     */
    showErrors: (next, ofChosen = null, madeBy = "") => { [series, exact, sources] = [next, ofChosen, madeBy]; draw(); },
    /** The errors of each forecast day of one choice, for the curve above the slider. */
    showDays: (context, next) => { if (ofDays.length && daysOf === choiceOf(context)) return; [ofDays, daysOf] = [next, choiceOf(context)]; draw(); },
  };
}
