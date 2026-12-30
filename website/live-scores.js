/*
 * SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
 *
 * SPDX-License-Identifier: EUPL-1.2
 */

(function (root) {
  const LEAD_DAYS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  const DEFAULT_LEAD_DAY = 5;
  const SHOWN_DAYS = 90;
  const SMOOTHED_DAYS = 7;
  const VALUES_WIDTH = 48;
  const NAMES_WIDTH = 96;
  const LABEL_HEIGHT = 17;
  const SLIDER_THUMB_WIDTH = 16;
  const DRAGGED_DISTANCE = 4;
  // The names and units of the scores page.
  const VARIABLE_NAMES = {
    "sea level anomaly": "sea level",
    "zonal current": "eastward current",
    "meridional current": "northward current",
  };
  const PAGE_UNITS = { m: "cm", "m/s": "cm/s" };

  // --- Dates, as numbers of days ---

  const dayNumber = (isoDate) => Date.parse(isoDate) / 86400000;

  const dayText = (day, options = { day: "numeric", month: "long" }) =>
    new Date(day * 86400000).toLocaleDateString("en-GB", { ...options, timeZone: "UTC" });

  const fullDayText = (day) => dayText(day, { day: "numeric", month: "long", year: "numeric" });

  const predictedDay = (start, leadDay) => dayNumber(start.forecast_date) + leadDay;

  // --- Scores ---

  function inPageUnits(data) {
    data.series.forEach((series, index) => {
      const pageUnit = PAGE_UNITS[series.unit];
      if (!pageUnit) return;
      series.unit = pageUnit;
      data.starts.flatMap(({ values }) => Object.values(values)).forEach((values) => {
        values[index] = values[index].map((value) => value && value * 100);
      });
    });
    return data;
  }

  const scoreOf = (start, model, series, leadDay) => start.values[model.name]?.[series]?.[leadDay - 1] ?? null;

  const scoredModels = (data, starts, series, leadDay) =>
    data.models.filter((model) => starts.some((start) => scoreOf(start, model, series, leadDay) !== null));

  // The models that have at least half of the forecasts, so that a new one does not limit the averages to its own few.
  const comparedModels = (data, starts, series, leadDay) =>
    data.models.filter(
      (model) => d3.mean(starts, (start) => Number(scoreOf(start, model, series, leadDay) !== null)) >= 0.5
    );

  const hasScores = (start, models, series, leadDay) =>
    models.every((model) => scoreOf(start, model, series, leadDay) !== null);

  const isFinal = (start) => start.status === "final";

  // Splits the points where a forecast is missing.
  const runsOf = (points) =>
    points.reduce((runs, point) => {
      const isNext = point.x - runs.at(-1)?.at(-1).x === 1;
      return isNext ? [...runs.slice(0, -1), [...runs.at(-1), point]] : [...runs, [point]];
    }, []);

  // The average of the seven days that end on this one. A model may miss one of them: the average then uses the days
  // that all such models have.
  function weekAverage(data, starts, model, series, leadDay, lastDay) {
    const week = starts.filter((start) => {
      const age = lastDay - predictedDay(start, leadDay);
      return age >= 0 && age < SMOOTHED_DAYS;
    });
    const isCompared = (candidate) =>
      week.filter((start) => hasScores(start, [candidate], series, leadDay)).length >= SMOOTHED_DAYS - 1;
    if (week.length < SMOOTHED_DAYS || !isCompared(model)) return null;
    const models = data.models.filter(isCompared);
    const shared = week.filter((start) => hasScores(start, models, series, leadDay));
    return d3.mean(shared, (start) => scoreOf(start, model, series, leadDay));
  }

  function linesByPredictedDay(data, series, leadDay) {
    const firstShownDay = dayNumber(data.today) - SHOWN_DAYS;
    const starts = data.starts.filter((start) => predictedDay(start, leadDay) >= firstShownDay);
    const pointsOf = (valueOf) =>
      starts
        .map((start) => ({
          x: predictedDay(start, leadDay),
          value: valueOf(start),
          isProvisional: !isFinal(start),
          start,
        }))
        .filter(({ value }) => value !== null);
    const lines = scoredModels(data, starts, series, leadDay).map((model) => {
      const averages = pointsOf((start) =>
        weekAverage(data, starts, model, series, leadDay, predictedDay(start, leadDay))
      );
      return {
        model,
        points: pointsOf((start) => scoreOf(start, model, series, leadDay)),
        averagedRuns: runsOf(averages).filter((run) => run.length > 1),
      };
    });
    // Lines are only averages when every model has one, so that all are read in the same way.
    const isSmoothed = lines.every(({ averagedRuns }) => averagedRuns.length);
    return lines.map(({ model, points, averagedRuns }) => ({
      model,
      points,
      curves: isSmoothed
        ? [
            { isSmoothed, points: [], marks: points },
            ...averagedRuns.map((run) => ({ isSmoothed, points: run, marks: [] })),
          ]
        : runsOf(points).map((run) => ({ isSmoothed, points: run, marks: run })),
    }));
  }

  // Averages of the final forecasts that every compared model has on all its days: each day uses the same forecasts.
  // Provisional forecasts are only averaged as long as there is no final one.
  function averagesByLeadDay(data, series) {
    const firstShownDay = dayNumber(data.today) - SHOWN_DAYS;
    const shown = data.starts.filter((start) => dayNumber(start.forecast_date) >= firstShownDay);
    const starts = shown.some(isFinal) ? shown.filter(isFinal) : shown;
    const models = LEAD_DAYS.map((leadDay) => comparedModels(data, starts, series, leadDay));
    const averaged = starts.filter((start) =>
      LEAD_DAYS.every((leadDay, index) => hasScores(start, models[index], series, leadDay))
    );
    const lines = data.models.map((model) => ({
      model,
      points: LEAD_DAYS.filter((_, index) => averaged.length && models[index].includes(model)).map((leadDay) => ({
        x: leadDay,
        value: d3.mean(averaged, (start) => scoreOf(start, model, series, leadDay)),
      })),
    }));
    return { starts: averaged, lines: lines.filter(({ points }) => points.length) };
  }

  // Every model from the smallest error to the largest, then those without an average on this day.
  function rankedModels(data, { lines }, leadDay) {
    const averageOf = (model) =>
      lines.find((line) => line.model === model)?.points.find((point) => point.x === leadDay)?.value ?? null;
    const averages = data.models.map((model) => ({ model, value: averageOf(model) }));
    return d3.sort(averages, ({ value }) => value ?? Infinity);
  }

  // --- Words ---

  const capitalized = (text) => text.charAt(0).toUpperCase() + text.slice(1);

  const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

  const depthText = (depth) => capitalized(depth.replace("-", " to ").replace(/(\d)m$/, "$1 m"));

  const variableText = (variable) => capitalized(VARIABLE_NAMES[variable] ?? variable);

  const daysAheadText = (leadDay) => `${plural(leadDay, "day")} ahead`;

  const ageText = (age) => (age > 0 ? `${plural(age, "day")} ago` : "today");

  // The decimals of the score table.
  const UNIT_DIGITS = { "°C": 2, PSU: 3, cm: 1, "cm/s": 1 };

  const numberText = (value, unit) => value.toFixed(UNIT_DIGITS[unit] ?? 2);

  const scoreText = (value, unit) => `${numberText(value, unit)} ${unit}`;

  const colorOf = (model) => `data-challenger="${model.name}"`;

  function seriesText({ variable, depth }) {
    if (variable === "sea level anomaly") return variableText(variable);
    return depth === "surface" ? `Surface ${variable}` : `${variableText(variable)} at ${depthText(depth)}`;
  }

  function averagedText({ starts }) {
    if (!starts.length) return "No forecast that all models have yet.";
    const [first, last] = [starts[0], starts.at(-1)].map((start) => dayText(dayNumber(start.forecast_date)));
    const period = first === last ? first : `${first} to ${last}`;
    return `Average of ${plural(starts.length, `${starts[0].status} forecast`)}, started ${period}.`;
  }

  function absenceText(data, model, series, leadDay) {
    const finalStarts = data.starts.filter(isFinal);
    const isScored = (day) => finalStarts.some((start) => scoreOf(start, model, series, day) !== null);
    const lastLeadDay = d3.max(LEAD_DAYS.filter(isScored));
    return lastLeadDay < leadDay ? `Forecasts ${lastLeadDay} days only` : "Too few scores yet";
  }

  function lastScoredText(data, today) {
    const day = dayNumber(data.starts.at(-1).forecast_date);
    return `Last forecast scored: ${dayText(day)}, ${ageText(today - day)}`;
  }

  function lastReceivedText(data) {
    const received = d3.groups(data.models, (model) => model.last_forecast_date).map(([lastDate, models]) => {
      const labels = models.map((model) => model.label).join(", ").replace(/, ([^,]*)$/, " and $1");
      return `${labels} ${lastDate ? `on ${dayText(dayNumber(lastDate))}` : "never"}`;
    });
    return `Last forecast received: ${received.join(", ")}.`;
  }

  // --- Averages ---

  function rowMarkup(data, series, leadDay, highest) {
    const { unit } = data.series[series];
    return ({ model, value }) => {
      const isAbsent = value === null;
      const bar = `<span class="live-bar" style="width: ${(100 * value) / highest}%"></span>`;
      const result = isAbsent
        ? `<span class="live-absent">${absenceText(data, model, series, leadDay)}</span>`
        : `<span class="live-track" ${colorOf(model)}>${bar}</span><span>${scoreText(value, unit)}</span>`;
      return (
        `<button type="button" class="live-row" data-model="${model.name}">` +
        `<span><span ${colorOf(model)}>●</span> ${model.label}</span>${result}</button>`
      );
    };
  }

  // The bars keep one scale for all the days ahead, so that they grow when the slider moves.
  function averagesMarkup(data, averages, series, leadDay) {
    const [, highest = 1] = valueExtent(averages.lines);
    return rankedModels(data, averages, leadDay).map(rowMarkup(data, series, leadDay, highest)).join("");
  }

  // --- Charts ---

  const linearScale = ([domainStart, domainEnd], [rangeStart, rangeEnd]) => (value) =>
    rangeStart + ((value - domainStart) / (domainEnd - domainStart)) * (rangeEnd - rangeStart);

  const valueExtent = (lines) => d3.extent(lines.flatMap(({ points }) => points.map(({ value }) => value)));

  function chartLayout({ domain, height, values: [lowest = 0, highest = 1] }, width) {
    const area = { left: VALUES_WIDTH, right: width - NAMES_WIDTH, top: 24, bottom: height - 28 };
    const margin = (highest - lowest || highest) * 0.05;
    const values = d3.nice(Math.max(0, lowest - margin), highest + margin, 5);
    const x = linearScale(domain, [area.left, area.right]);
    return { area, x, y: linearScale(values, [area.bottom, area.top]), valueTicks: d3.ticks(...values, 5) };
  }

  function curveMarkup({ isSmoothed, points, marks }, { x, y }) {
    const position = (point) => `${x(point.x)},${y(point.value)}`;
    const isProvisionalUntil = (index) => Boolean(points[index - 1].isProvisional || points[index].isProvisional);
    // Each path starts again only where its part of the curve starts, so that the dashes stay regular
    const pathOf = (isDashed) =>
      d3
        .range(1, points.length)
        .filter((index) => isProvisionalUntil(index) === isDashed)
        .map((index, count, kept) => {
          const isContinued = count > 0 && kept[count - 1] === index - 1;
          return `${isContinued ? "" : `M${position(points[index - 1])}`}L${position(points[index])}`;
        })
        .join("");
    const circles = marks.map(
      (point) =>
        `<circle cx="${x(point.x)}" cy="${y(point.value)}" r="${isSmoothed ? 2 : 3.5}"` +
        `${point.isProvisional ? ' class="live-provisional"' : ""}/>`
    );
    const target = points.length ? `M${position(points[0])}L${points.map(position).join("L")}` : "";
    return (
      `<path class="live-target" d="${target}"/>` +
      `<path d="${pathOf(false)}"/><path stroke-dasharray="4 5" d="${pathOf(true)}"/>` +
      `<g opacity="${isSmoothed ? 0.35 : 1}">${circles.join("")}</g>`
    );
  }

  const lineMarkup = ({ model, curves }, layout) =>
    `<g class="live-line" data-model="${model.name}" ${colorOf(model)}>` +
    `${curves.map((curve) => curveMarkup(curve, layout)).join("")}</g>`;

  // The names at the end of the lines, moved until none overlaps another or goes under the chart.
  // A smoothed line that ends before the last date has no name there: its value is not comparable.
  function nameMarkup(lines, { area, x, y }) {
    const ends = lines.map(({ model, curves }) => ({
      model,
      isSmoothed: curves[0].isSmoothed,
      ...curves.flatMap(({ points }) => points).at(-1),
    }));
    const last = d3.max(ends, (end) => end.x);
    const names = ends
      .filter((end) => end.x === last || !end.isSmoothed)
      .map(({ model, value }) => ({ model, wantedY: y(value) }));
    let previousY = 0;
    return d3.sort(names, ({ wantedY }) => wantedY).map(({ model, wantedY }, index) => {
      const lowestY = area.bottom - (names.length - 1 - index) * LABEL_HEIGHT;
      previousY = Math.max(Math.min(wantedY, lowestY), previousY + LABEL_HEIGHT);
      return (
        `<text class="live-name" data-model="${model.name}" x="${x(last) + 12}" y="${previousY + 4}">` +
        `<tspan ${colorOf(model)}>●</tspan> ${model.label}</text>`
      );
    });
  }

  // The recent days of a choice that has final scores only, after the names of the lines.
  function waitingMarkup({ lines }, { area, x }) {
    if (lines.some(({ points }) => points.at(-1).isProvisional)) return "";
    const left = lines.length ? d3.max(lines, ({ points }) => x(points.at(-1).x)) + NAMES_WIDTH : area.left;
    const width = Math.max(area.right - left, 100);
    const middle = `x="${left + width / 2}" text-anchor="middle"`;
    return (
      `<rect class="live-waiting" x="${left}" y="${area.top}" width="${width}" height="${area.bottom - area.top}"/>` +
      `<text ${middle} y="150">Available after<tspan ${middle} dy="1.3em">about 7 weeks</tspan></text>`
    );
  }

  const verticalLine = (position, { area, x }) =>
    `<line x1="${x(position)}" x2="${x(position)}" y1="${area.top}" y2="${area.bottom}"/>`;

  function chartMarkup(chart, width) {
    const layout = chartLayout(chart, width);
    const { area, x, y, valueTicks } = layout;
    const decimals = d3.max(valueTicks, (tick) => `${tick}`.split(".")[1]?.length ?? 0);
    const rows = (chart.lines.length ? valueTicks : []).map(
      (tick) =>
        `<line x1="${area.left}" x2="${area.right}" y1="${y(tick)}" y2="${y(tick)}"/>` +
        `<text x="${area.left - 12}" y="${y(tick) + 4}" text-anchor="end">${tick.toFixed(decimals)}</text>`
    );
    const columns = chart.ticks.map(
      (tick) => `<text x="${x(tick.x)}" y="${area.bottom + 22}" text-anchor="middle">${tick.text}</text>`
    );
    return (
      `<svg width="${width}" height="${chart.height}" role="img" aria-label="${chart.title}">` +
      `<g class="live-axes"><text x="${area.left - 12}" y="10" text-anchor="end">${chart.unit}</text>` +
      `${chart.waitsForScores ? waitingMarkup(chart, layout) : ""}${rows.join("")}${columns.join("")}</g>` +
      `<g class="live-cursor">${chart.selected ? verticalLine(chart.selected, layout) : ""}</g>` +
      `<g>${chart.lines.map((line) => lineMarkup(line, layout)).join("")}</g>` +
      `${nameMarkup(chart.lines, layout).join("")}</svg>`
    );
  }

  function leadDayChart(data, { lines }, series, leadDay) {
    return {
      title: "Average error by days ahead",
      unit: data.series[series].unit,
      height: 250,
      lines: lines.map(({ model, points }) => ({
        model,
        points,
        curves: [{ points, marks: points.filter((point) => point.x === leadDay) }],
      })),
      values: valueExtent(lines),
      domain: d3.extent(LEAD_DAYS),
      ticks: LEAD_DAYS.map((day) => ({ x: day, text: day === leadDay ? `<tspan>${day}</tspan>` : day })),
      selected: leadDay,
    };
  }

  function predictedDayChart(data, series, leadDay, width) {
    const today = dayNumber(data.today);
    const labelledDays = width < 520 ? [1] : [1, 15];
    const lines = linesByPredictedDay(data, series, leadDay);
    return {
      title: "Error on each date",
      unit: data.series[series].unit,
      height: 320,
      lines,
      values: valueExtent(lines),
      domain: [today - SHOWN_DAYS, today],
      ticks: d3
        .range(today - SHOWN_DAYS + 3, today)
        .filter((day) => labelledDays.includes(new Date(day * 86400000).getUTCDate()))
        .map((day) => ({ x: day, text: dayText(day, { day: "numeric", month: "short" }) })),
      waitsForScores: true,
    };
  }

  function subtitleText({ lines }, leadDay) {
    const curves = lines.flatMap((line) => line.curves);
    return [
      `${daysAheadText(leadDay)}, placed on the date that was predicted.`,
      curves.some((curve) => curve.isSmoothed) ? "Lines: average of 7 days. Faint points: single days." : "",
      curves.some(({ marks }) => marks.some((point) => point.isProvisional))
        ? "Dashed lines and open points: provisional."
        : "",
    ].join(" ");
  }

  function tooltipMarkup(data, chart, series, leadDay, day) {
    const start = data.starts.find((candidate) => predictedDay(candidate, leadDay) === day);
    const scores = data.models.map((model) => ({ model, value: scoreOf(start, model, series, leadDay) }));
    const rows = d3
      .sort(scores, ({ value }) => value ?? Infinity)
      .map(
        ({ model, value }) =>
          `<div data-model="${model.name}">` +
          `<span><span ${colorOf(model)}>●</span> ${model.label}</span>` +
          `<span>${value === null ? "no score" : scoreText(value, chart.unit)}</span></div>`
      );
    return (
      `<strong>${fullDayText(day)}</strong>${rows.join("")}` +
      `Forecast of ${dayText(dayNumber(start.forecast_date))}, ${start.status}<br>` +
      `${start.observations[series][leadDay - 1].toLocaleString("en-GB")} observations`
    );
  }

  // --- Table of one forecast ---

  function seriesRows(data, start, series) {
    const { variable, depth, unit } = data.series[series];
    const cells = (model) =>
      LEAD_DAYS.map((leadDay) => scoreOf(start, model, series, leadDay)).map(
        (value) => `<td>${value === null ? "" : numberText(value, unit)}</td>`
      );
    const rows = data.models.map(
      (model) => `<tr><th scope="row">${model.label}</th>${cells(model).join("")}</tr>`
    );
    return (
      `<tr class="depths"><th scope="rowgroup" colspan="${LEAD_DAYS.length + 1}">` +
      `<span>${variableText(variable)}, ${depthText(depth).toLowerCase()} (${unit})</span></th></tr>${rows.join("")}`
    );
  }

  function forecastTable(data, start) {
    const scoredSeries = d3
      .range(data.series.length)
      .filter((series) => LEAD_DAYS.some((leadDay) => scoredModels(data, [start], series, leadDay).length));
    const rows = scoredSeries.map((series) => seriesRows(data, start, series));
    return (
      '<table class="detail-table"><thead><tr class="lead-days"><th scope="col">Days ahead</th>' +
      `${LEAD_DAYS.map((day) => `<th scope="col">${day}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`
    );
  }

  // --- Page ---

  const choiceMarkup = (name) =>
    `<div class="live-choice" role="radiogroup" aria-label="${capitalized(name)}" data-choice="${name}"></div>`;

  const PAGE_MARKUP = `
    <p class="live-last-scored"><span class="live-dot" aria-hidden="true"></span><span></span></p>
    <div class="live-choices">${choiceMarkup("variable")}${choiceMarkup("depth")}</div>
    <div class="live-card live-averages">
      <section>
        <h2>Average error, <span class="live-chosen-day"></span></h2>
        <p class="live-note live-averaged"></p>
        <div class="live-rows"></div>
        <p class="live-note">Select a model to bring it forward.</p>
      </section>
      <section>
        <h2>Error by days ahead</h2>
        <p class="live-note">Drag to choose the days ahead.</p>
        <div class="live-chart live-lead-days">
          <div class="live-plot"></div>
          <input type="range" name="days" min="1" max="${LEAD_DAYS.length}" aria-label="Days ahead">
        </div>
      </section>
    </div>
    <section class="live-card">
      <h2>Error on each date</h2>
      <p class="live-note live-subtitle"></p>
      <div class="live-chart live-dates" tabindex="0" role="group" aria-label="Error on each date, read with the arrow keys">
        <div class="live-plot"></div>
        <div class="live-tooltip" aria-live="polite" hidden></div>
      </div>
    </section>
    <input type="hidden" name="model">
    <details><summary>All values of one forecast</summary>
      <label>Forecast of <select name="forecast"></select></label>
      <div class="live-values"></div>
    </details>`;

  const chipMarkup = (name, value, text, isChosen) =>
    `<label><input type="radio" class="visually-hidden" name="${name}" value="${value}"` +
    `${isChosen ? " checked" : ""}>${text}</label>`;

  // A choice that does not exist falls back to the first one.
  const existingOr = (values, wanted) => (values.includes(wanted) ? wanted : values[0]);

  function startDayDragging(plot, days) {
    let pressedX = 0;
    function chooseDay(event) {
      const { left, width } = days.getBoundingClientRect();
      const position = (event.clientX - left - SLIDER_THUMB_WIDTH / 2) / (width - SLIDER_THUMB_WIDTH);
      const previousDay = days.value;
      days.value = Math.round(1 + position * (LEAD_DAYS.length - 1));
      if (days.value !== previousDay) days.dispatchEvent(new Event("input", { bubbles: true }));
    }
    plot.addEventListener("pointerdown", (event) => {
      if (event.target.closest(".live-name")) return;
      pressedX = event.clientX;
      plot.setPointerCapture(event.pointerId);
    });
    // A finger that scrolls the page does not go through here, so it leaves the day as it is
    plot.addEventListener("pointermove", (event) => {
      if (!plot.hasPointerCapture(event.pointerId)) return;
      if (Math.abs(event.clientX - pressedX) > DRAGGED_DISTANCE) chooseDay(event);
    });
    plot.addEventListener("pointerup", (event) => {
      if (!plot.hasPointerCapture(event.pointerId)) return;
      chooseDay(event);
      days.dispatchEvent(new Event("change", { bubbles: true }));
    });
  }

  function startPage(form, data) {
    if (!data.starts.length) {
      form.innerHTML = "<p>No forecast scored yet.</p>";
      return;
    }
    form.innerHTML = PAGE_MARKUP;
    const part = (selector) => form.querySelector(selector);
    const { days, model, forecast } = form.elements;
    const dates = part(".live-dates");
    const tooltip = part(".live-tooltip");
    const starts = new Map(data.starts.map((start) => [start.forecast_date, start]));
    let shown = {};
    let pointedDay = null;
    let pointedModel = "";

    function showChips(name, values, textOf, wanted) {
      const chosen = existingOr(values, wanted);
      const choice = part(`[data-choice=${name}]`);
      choice.innerHTML = values.map((value) => chipMarkup(name, value, textOf(value), value === chosen)).join("");
      const { offsetLeft, offsetWidth } = choice.querySelector(":checked").parentElement;
      choice.scrollLeft = offsetLeft + offsetWidth / 2 - choice.clientWidth / 2;
    }

    function showDepths(wanted) {
      const ofVariable = data.series.filter((series) => series.variable === form.elements.variable.value);
      showChips("depth", ofVariable.map((series) => series.depth), depthText, wanted);
    }

    // Brings one model forward and turns the others grey.
    function follow() {
      const followed = pointedModel || model.value;
      form.querySelectorAll("[data-model]").forEach((element) => {
        const isFollowed = element.dataset.model === followed;
        element.classList.toggle("live-behind", Boolean(followed) && !isFollowed);
        if (element.matches(".live-row")) element.setAttribute("aria-pressed", element.dataset.model === model.value);
        if (isFollowed && element.matches(".live-line") && element.nextSibling) element.parentElement.append(element);
      });
    }

    function pointAtModel(name) {
      if (name === pointedModel) return;
      pointedModel = name;
      follow();
    }

    function pointAtDay(day) {
      if (day === pointedDay) return;
      pointedDay = day;
      const { chart, series, leadDay } = shown;
      const width = dates.clientWidth;
      const layout = chartLayout(chart, width);
      dates.querySelector(".live-cursor").innerHTML = day === null ? "" : verticalLine(day, layout);
      tooltip.hidden = day === null;
      if (day === null) return;
      tooltip.innerHTML = tooltipMarkup(data, chart, series, leadDay, day);
      follow();
      const left = layout.x(day) + (layout.x(day) > width / 2 ? -tooltip.offsetWidth - 14 : 14);
      tooltip.style.left = `${Math.max(0, Math.min(left, width - tooltip.offsetWidth))}px`;
    }

    function draw() {
      const leadDay = Number(days.value);
      const { variable, depth } = form.elements;
      const isChosen = (series) => series.variable === variable.value && series.depth === depth.value;
      const series = data.series.findIndex(isChosen);
      const averages = averagesByLeadDay(data, series);
      const chart = predictedDayChart(data, series, leadDay, dates.clientWidth);
      pointAtDay(null);
      shown = { chart, series, leadDay };
      part(".live-chosen-day").textContent = daysAheadText(leadDay);
      part(".live-averaged").textContent = `${seriesText(data.series[series])}. ${averagedText(averages)}`;
      part(".live-rows").innerHTML = averagesMarkup(data, averages, series, leadDay);
      part(".live-lead-days .live-plot").innerHTML = chartMarkup(
        leadDayChart(data, averages, series, leadDay),
        part(".live-lead-days").clientWidth
      );
      part(".live-subtitle").textContent = subtitleText(chart, leadDay);
      part(".live-dates .live-plot").innerHTML = chartMarkup(chart, dates.clientWidth);
      part(".live-values").innerHTML = forecastTable(data, starts.get(forecast.value));
      follow();
    }

    const saveAddress = () => root.history.replaceState(null, "", `?${new URLSearchParams(new FormData(form))}`);

    const shownDays = () =>
      d3.sort(new Set(shown.chart.lines.flatMap(({ points }) => points.map((point) => point.x))));

    function pointAtNearestDay(event) {
      const { x } = chartLayout(shown.chart, dates.clientWidth);
      const pointedX = event.clientX - dates.getBoundingClientRect().left;
      pointAtDay(d3.least(shownDays(), (day) => Math.abs(x(day) - pointedX)) ?? null);
    }

    const modelOf = (event) => event.target.closest("[data-model]")?.dataset.model ?? "";

    const address = new URLSearchParams(root.location.search);
    const forecastDates = [...starts.keys()].reverse();
    const variables = [...new Set(data.series.map((series) => series.variable))];
    showChips("variable", variables, variableText, address.get("variable"));
    showDepths(address.get("depth"));
    days.value = address.get("days") ?? DEFAULT_LEAD_DAY;
    model.value = existingOr(["", ...data.models.map((model) => model.name)], address.get("model"));
    forecast.innerHTML = forecastDates
      .map((date) => `<option value="${date}">${fullDayText(dayNumber(date))}, ${starts.get(date).status}</option>`)
      .join("");
    forecast.value = existingOr(forecastDates, address.get("forecast"));
    part(".live-last-scored span:last-child").textContent = lastScoredText(
      data,
      Math.max(dayNumber(data.today), Math.floor(Date.now() / 86400000))
    );
    part(".live-lead-days").style.setProperty("--slider-left", `${VALUES_WIDTH - SLIDER_THUMB_WIDTH / 2}px`);
    part(".live-lead-days").style.setProperty("--slider-right", `${NAMES_WIDTH - SLIDER_THUMB_WIDTH / 2}px`);

    form.addEventListener("input", (event) => {
      if (event.target.name === "variable") showDepths(form.elements.depth.value);
      draw();
    });
    form.addEventListener("change", saveAddress);
    form.addEventListener("pointerover", (event) => pointAtModel(event.pointerType === "touch" ? "" : modelOf(event)));
    form.addEventListener("pointerleave", () => pointAtModel(""));
    form.addEventListener("focusin", (event) => pointAtModel(event.target.matches(":focus-visible") ? modelOf(event) : ""));
    form.addEventListener("focusout", () => pointAtModel(""));
    form.addEventListener("click", (event) => {
      if (!modelOf(event)) return;
      model.value = model.value === modelOf(event) ? "" : modelOf(event);
      follow();
      saveAddress();
    });
    form.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      model.value = "";
      pointAtDay(null);
      follow();
      saveAddress();
    });
    dates.addEventListener("pointermove", pointAtNearestDay);
    dates.addEventListener("pointerdown", pointAtNearestDay);
    dates.addEventListener("pointerleave", (event) => event.pointerType !== "touch" && pointAtDay(null));
    dates.addEventListener("blur", () => pointAtDay(null));
    dates.addEventListener("keydown", (event) => {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (!step) return;
      event.preventDefault();
      const ordered = shownDays();
      const index = pointedDay === null ? ordered.length - 1 : ordered.indexOf(pointedDay) + step;
      pointAtDay(ordered[Math.max(0, Math.min(index, ordered.length - 1))] ?? null);
    });
    startDayDragging(part(".live-lead-days .live-plot"), days);
    root.addEventListener("resize", draw);
    draw();
  }

  const api = {
    absenceText,
    averagedText,
    averagesByLeadDay,
    chartMarkup,
    lastReceivedText,
    lastScoredText,
    leadDayChart,
    linesByPredictedDay,
    predictedDayChart,
    rankedModels,
    subtitleText,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else {
    const data = inPageUnits(JSON.parse(document.getElementById("live-scores-data").textContent));
    document.getElementById("live-last-received").textContent = lastReceivedText(data);
    startPage(document.getElementById("live-scores"), data);
  }
})(typeof window !== "undefined" ? window : globalThis);
