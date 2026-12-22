// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The bar below the map with the start date and the forecast day, and the curve of the year behind the start date.

import { linePath, tickDigits, ticks } from "./charts.js";
import { needsMaps } from "./state.js";
import { columnSums } from "./statistics.js";
import { NO_YEAR_TEXT, dateText, dayText, numberText, observationsText, periodText, placeText, yearOf } from "./texts.js";
import { hasYear } from "./variables.js";

const PLAY_MILLISECONDS = 900;
const LEAD_DAYS = 10;
const HEIGHT = 150;
const BOX = { left: 40, right: 12, top: 10, bottom: 22 };
const PLAY_SHAPE = "M3 1 14 8 3 15z";
const PAUSE_SHAPE = "M3 1h4v14H3zM9 1h4v14H9z";
const ARROWS = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 };

const wait = (milliseconds) => new Promise((resolve) => { setTimeout(resolve, milliseconds); });
const capital = (text) => text[0].toUpperCase() + text.slice(1);
const ordered = (weeks) => [Math.min(...weeks), Math.max(...weeks)];

/** The error of each model for each week in the cells of the area. */
export function weekErrors({ count, squared }, names, startCount, cells) {
  const counts = columnSums(count, startCount, cells);
  return names.map((name) => columnSums(squared[name], startCount, cells).map((sum, index) => (counts[index] ? Math.sqrt(sum / counts[index]) : NaN)));
}

/** The errors of the year with their scale, the chosen weeks and the week under the pointer. */
function curveOf({ series, starts, chosen: [first, last], pointed, width }) {
  const known = series.flatMap(({ errors }) => [...errors]).filter(Number.isFinite);
  const levels = known.length ? ticks(Math.min(...known), Math.max(...known) + 1e-9) : [0, 1];
  const [lowest, highest] = [levels[0], levels.at(-1)];
  const [right, bottom] = [width - BOX.right, HEIGHT - BOX.bottom];
  const step = (right - BOX.left) / (starts.length - 1);
  const x = (week) => BOX.left + week * step;
  const y = (error) => bottom - ((error - lowest) / (highest - lowest)) * (bottom - BOX.top);
  const monthsPerName = step < 8 ? 2 : 1;
  const isMonth = (start, week) => week && start.slice(0, 7) !== starts[week - 1].slice(0, 7) && Number(start.slice(5, 7)) % monthsPerName === 0;
  const months = starts.map((start, week) => (isMonth(start, week) ? `<text x="${x(week)}" y="${HEIGHT - 6}">${dateText(start, 0, { month: "short" })}</text>` : ""));
  const lines = known.length ? levels.map((level) => `<line class="grid" x1="${BOX.left}" x2="${right}" y1="${y(level)}" y2="${y(level)}"/>
    <text x="${BOX.left - 6}" y="${y(level) + 4}" text-anchor="end">${level.toFixed(tickDigits(levels))}</text>`) : [];
  return `<svg height="${HEIGHT}" aria-hidden="true">${lines.join("")}${months.join("")}
    <rect class="weeks" x="${x(first) - step / 2}" width="${(last - first + 1) * step}" y="${BOX.top}" height="${bottom - BOX.top}"/>
    ${series.map(({ mark, errors }) => `<path class="${mark}" d="${linePath([...errors], x, y)}"/>`).join("")}
    ${pointed === null ? "" : `<line class="cursor" x1="${x(pointed)}" x2="${x(pointed)}" y1="${BOX.top}" y2="${bottom}"/>`}</svg>`;
}

/**
 * The bar and the panel of the year. `onChoose(changes, isDragged, isPlayed)` gets `{ lead }`, `{ start }` or
 * `{ from, to }`, and returns a promise that ends when the choice is on the screen.
 */
export function createTime({ bar, panel }, starts, onChoose) {
  const [slider, play, date, day] = ["input", "#play", "#date", "#day"].map((selector) => bar.querySelector(selector));
  const [title, allYear, chart, hint] = ["h2", "#all-year", ".chart", "p"].map((selector) => panel.querySelector(selector));
  let shown = null;
  let series = [];
  let exact = null;
  let playing = 0;
  let anchor = null;
  let pointed = null;

  const showHint = ([first, last]) => {
    const week = pointed ?? first;
    const isExact = Boolean(exact) && week === shown.period[0];
    const errors = series.map(({ name, mark, label, errors: ofWeeks }) => [mark, label, isExact ? exact.errors[name] : ofWeeks[week]]);
    if ((pointed === null && first !== last) || !errors.some(([, , error]) => Number.isFinite(error))) {
      hint.textContent = shown.area.outlines ? "A drawn area has numbers for one week at a time. Click a week." : "Click a week, or drag for a period.";
      if (!hasYear(shown.variable)) hint.textContent = NO_YEAR_TEXT;
      return;
    }
    const texts = errors.map(([mark, label, error]) => `<span><i class="mark ${mark}"></i>${label} ${numberText(error, shown.variable)}</span>`);
    hint.innerHTML = `<b>${dateText(starts[week], 0, { day: "numeric", month: "short" })}</b> ${texts.join(" ")}${isExact ? ` (${observationsText(exact.count)})` : ""}`;
  };
  const draw = () => {
    if (!shown || panel.hidden) return;
    const chosen = anchor === null ? shown.period : ordered([anchor, pointed]);
    chart.innerHTML = curveOf({ series, starts, chosen, pointed, width: chart.clientWidth });
    showHint(chosen);
  };
  const weekAt = ({ clientX }) => {
    const { left, width } = chart.getBoundingClientRect();
    const position = (clientX - left - BOX.left) / (width - BOX.left - BOX.right);
    return Math.max(0, Math.min(starts.length - 1, Math.round(position * (starts.length - 1))));
  };
  const choose = (first, last) => {
    if (first !== last) return onChoose({ from: starts[first], to: starts[last] });
    return onChoose({ start: starts[first], ...(needsMaps(shown.state.view) ? {} : { from: starts[first], to: starts[first] }) });
  };
  const show = (isOpen) => {
    panel.hidden = !isOpen;
    date.setAttribute("aria-expanded", isOpen);
    draw();
  };
  const open = (isOpen) => { show(isOpen); (isOpen ? chart : date).focus(); };

  const showPlay = (isPlaying) => {
    play.setAttribute("aria-label", isPlaying ? "Pause" : "Play");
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

  const point = (week) => { pointed = week; draw(); };
  chart.addEventListener("pointerdown", (event) => { chart.setPointerCapture(event.pointerId); anchor = weekAt(event); point(anchor); });
  chart.addEventListener("pointermove", (event) => point(weekAt(event)));
  chart.addEventListener("pointerup", () => {
    if (anchor === null) return;
    const weeks = ordered([anchor, pointed]);
    anchor = null;
    choose(...weeks);
  });
  chart.addEventListener("pointercancel", () => { anchor = null; point(null); });
  chart.addEventListener("pointerleave", () => { if (anchor === null) point(null); });
  // The arrows move the week. With Shift they make the period longer or shorter.
  chart.addEventListener("keydown", (event) => {
    const step = ARROWS[event.key];
    if (!step) return;
    event.preventDefault();
    const [first, last] = shown.period;
    const next = (week) => Math.max(0, Math.min(starts.length - 1, week + step));
    if (event.shiftKey) choose(first, Math.max(first, next(last)));
    else choose(next(first), next(first));
  });
  new ResizeObserver(draw).observe(chart);
  date.addEventListener("click", () => open(panel.hidden));
  panel.querySelector("[value=close]").addEventListener("click", () => open(false));
  document.addEventListener("pointerdown", (event) => { if (!event.composedPath().some(({ id }) => ["weeks", "time", "status"].includes(id))) show(false); });
  allYear.addEventListener("click", () => onChoose({ from: "", to: "" }));
  slider.addEventListener("input", () => onChoose({ lead: slider.value }, true));
  slider.addEventListener("change", () => onChoose({ lead: slider.value }));
  play.addEventListener("click", () => (playing ? onChoose({}) : start()));

  return {
    stop,
    isPlaying: () => playing > 0,
    /** Closes the panel of the year. Returns whether it was open. */
    close: () => { const isOpen = !panel.hidden; if (isOpen) open(false); return isOpen; },
    /** Shows the chosen weeks and the day at once. The curve keeps the errors it has. */
    show: (context) => {
      shown = context;
      const { state: { lead }, catalog, period: [first, last], variable, area } = context;
      const [isWeek, period] = [first === last, capital(periodText(context))];
      date.querySelector(".start").textContent = period;
      date.querySelector(".valid").textContent = `Day ${lead}, ${isWeek ? dateText(starts[first], lead - 1, { day: "numeric", month: "short", year: "numeric" }) : periodText(context)}`;
      day.textContent = `Day ${lead}${isWeek ? `, ${dayText(starts[first], lead)}` : ""}`;
      slider.value = lead;
      slider.setAttribute("aria-valuetext", day.textContent);
      title.textContent = `How far off in ${placeText(area)} on day ${lead}, in ${variable.unit}`;
      allYear.textContent = `All ${yearOf(catalog)}`;
      allYear.setAttribute("aria-pressed", last - first === starts.length - 1);
      Object.entries({ min: 0, max: starts.length - 1, now: first, text: period }).forEach(([key, value]) => chart.setAttribute(`aria-value${key}`, value));
      draw();
    },
    /**
     * The errors of the weeks, `[{ name, mark, label, errors }]`. A drawn area has none, but `ofChosen`,
     * `{ count, errors: { name: error } }`, holds those of the chosen week inside its shape.
     */
    showErrors: (next, ofChosen = null) => { [series, exact] = [next, ofChosen]; draw(); },
  };
}
