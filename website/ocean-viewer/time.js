// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The weeks and the forecast days below the map. Both are sliders of the browser, so that a click, a drag and the arrow
// keys all work. The weeks have a small chart of the errors of both models behind the slider.

import { columnSums } from "./statistics.js";
import { dateText, dayText, numberText, observationsText, yearOf } from "./texts.js";

const PLAY_MILLISECONDS = 900;
const WEEK_WIDTH = 10;
const CHART_HEIGHT = 40;

const wait = (milliseconds) => new Promise((resolve) => { setTimeout(resolve, milliseconds); });

const tick = (label, index, last) => `<span style="left: calc(var(--thumb) / 2 + (100% - var(--thumb)) * ${index / last})">${label}</span>`;

function monthTicks(starts) {
  const month = (start) => start.slice(0, 7);
  return starts.map((start, index) => (index && month(start) !== month(starts[index - 1])
    ? tick(dateText(start, 0, { month: "short" }), index, starts.length - 1) : "")).join("");
}

/** The error of each model for each week in the cells of the area. */
export function weekErrors({ count, squared }, names, startCount, cells) {
  const counts = columnSums(count, startCount, cells);
  return names.map((name) => columnSums(squared[name], startCount, cells).map((sum, index) => (counts[index] ? Math.sqrt(sum / counts[index]) : NaN)));
}

function chartOf(series, chosen) {
  const known = series.flatMap(({ errors }) => [...errors]).filter(Number.isFinite);
  const [lowest, highest] = [Math.min(...known), Math.max(...known)];
  const height = (error) => CHART_HEIGHT - 4 - ((error - lowest) / (highest - lowest || 1)) * (CHART_HEIGHT - 8);
  const path = (errors) => errors.reduce((drawn, error, index) => (Number.isFinite(error)
    ? `${drawn}${Number.isFinite(errors[index - 1]) ? "L" : "M"}${index * WEEK_WIDTH},${height(error).toFixed(1)}` : drawn), "");
  const line = chosen < 0 ? "" : `<line x1="${chosen * WEEK_WIDTH}" x2="${chosen * WEEK_WIDTH}" y2="${CHART_HEIGHT}"/>`;
  return `${line}${series.map(({ mark, errors }) => `<path class="${mark}" d="${path([...errors])}"/>`).join("")}`;
}

/**
 * The controls below the map. `onChoose(changes, isDragged)` gets `{ start }`, `{ lead }` or `{ time: "year" }`,
 * and returns a promise that ends when the map is there.
 */
export function createTime({ weeks, days }, starts, onChoose) {
  const [weekSlider, daySlider] = [weeks, days].map((element) => element.querySelector("input"));
  const [svg, hint, allYear, play] = [weeks.querySelector("svg"), weeks.querySelector("p span"), weeks.querySelector("#all-year"), days.querySelector("#play")];
  let shown = null;
  let series = [];
  let exact = null;
  let playing = 0;

  svg.setAttribute("viewBox", `0 0 ${(starts.length - 1) * WEEK_WIDTH} ${CHART_HEIGHT}`);
  weekSlider.max = starts.length - 1;
  weeks.querySelector(".ticks").innerHTML = monthTicks(starts);
  days.querySelector(".ticks").innerHTML = Array.from({ length: 10 }, (_, index) => tick(index + 1, index, 9)).join("");

  const isYear = () => shown.state.time === "year";
  const chosenWeek = () => starts.indexOf(shown.state.start);
  const showHint = (index) => {
    // The errors of a drawn area are known for the chosen week only.
    const day = dateText(starts[Math.max(0, index)], 0, { day: "numeric", month: "short" });
    const isKnown = series.some(({ errors }) => errors.length) || (exact && index === chosenWeek());
    const week = index < 0 || index === chosenWeek() ? "Error" : `${day}, error`;
    const errors = series.map(({ name, mark, label, errors: ofWeeks }) => {
      const text = numberText((index === chosenWeek() && exact ? exact.errors : ofWeeks)[index === chosenWeek() && exact ? name : index], shown.variable);
      // A phone has room for the unit once.
      return `<i class="mark ${mark}"></i>${label} ${mark === "a" && series.length > 1 ? text.replace(/\u00a0.+/, "<em>$&</em>") : text}`;
    });
    const count = index === chosenWeek() && exact ? `<em> (${observationsText(exact.count)})</em>` : "";
    const unknown = index < 0 || index === chosenWeek() ? "" : day;
    hint.innerHTML = index < 0 || !errors.length || !isKnown ? unknown : `${week}<em> on day ${shown.state.lead}</em>: ${errors.join(", ")}${count}`;
  };
  const showChart = () => { svg.innerHTML = chartOf(series, isYear() ? -1 : chosenWeek()); showHint(isYear() ? -1 : chosenWeek()); };
  // The thumb follows the finger. The words above it change with the map.
  const chooseWeek = (index, isDragged) => {
    weekSlider.value = index;
    if (isDragged) showHint(Number(weekSlider.value));
    return onChoose({ time: "week", start: starts[weekSlider.value] }, isDragged);
  };

  const stop = () => { playing = 0; play.textContent = "Play"; };
  const start = async () => {
    playing = Date.now();
    play.textContent = "Pause";
    const mine = playing;
    while (playing === mine) {
      const lead = String((Number(shown.state.lead) % 10) + 1);
      await Promise.all([onChoose({ lead }, true, true), wait(PLAY_MILLISECONDS)]);
    }
  };

  weekSlider.addEventListener("input", () => chooseWeek(Number(weekSlider.value), true));
  weekSlider.addEventListener("change", () => chooseWeek(Number(weekSlider.value)));
  // A click on the week that is already under the thumb changes nothing for the browser.
  weekSlider.addEventListener("click", () => { if (isYear()) chooseWeek(Number(weekSlider.value)); });
  weekSlider.addEventListener("pointermove", ({ offsetX, buttons }) => {
    if (buttons) return;
    const thumb = parseFloat(getComputedStyle(weeks).getPropertyValue("--thumb"));
    const position = (offsetX - thumb / 2) / (weekSlider.clientWidth - thumb);
    showHint(Math.max(0, Math.min(starts.length - 1, Math.round(position * (starts.length - 1)))));
    weeks.classList.add("pointed");
  });
  weekSlider.addEventListener("pointerleave", () => { weeks.classList.remove("pointed"); showHint(isYear() ? -1 : chosenWeek()); });
  weeks.querySelectorAll("button[value]").forEach((button) => {
    if (button !== allYear) button.addEventListener("click", () => chooseWeek(Number(weekSlider.value) + (isYear() ? 0 : Number(button.value))));
  });
  allYear.addEventListener("click", () => onChoose({ time: "year" }));
  daySlider.addEventListener("input", () => onChoose({ lead: daySlider.value }, true));
  daySlider.addEventListener("change", () => onChoose({ lead: daySlider.value }));
  play.addEventListener("click", () => (playing ? stop() : start()));

  return {
    stop,
    /** Shows the chosen week and day at once. The chart keeps the errors it has. */
    show: (context) => {
      shown = context;
      const { state, catalog } = context;
      allYear.textContent = `All ${yearOf(catalog)}`;
      allYear.setAttribute("aria-pressed", isYear());
      weeks.classList.toggle("year", isYear());
      weekSlider.value = chosenWeek();
      weekSlider.setAttribute("aria-valuetext", `Forecast from ${dateText(state.start)}`);
      weeks.querySelector("p b").textContent = isYear() ? `All ${yearOf(catalog)}` : `Forecast from ${dateText(state.start, 0, { day: "numeric", month: "short", year: "numeric" })}`;
      daySlider.value = state.lead;
      const day = isYear() ? `Day ${state.lead}` : `Day ${state.lead}, ${dayText(state.start, state.lead)}`;
      daySlider.setAttribute("aria-valuetext", day);
      days.querySelector("p b").textContent = day;
      showChart();
    },
    /**
     * The errors of the weeks, `[{ name, mark, label, errors }]`. A drawn area has none, but `ofChosen`,
     * `{ count, errors: { name: error } }`, holds those of the chosen week inside its shape.
     */
    showErrors: (next, ofChosen = null) => { [series, exact] = [next, ofChosen]; showChart(); },
  };
}
