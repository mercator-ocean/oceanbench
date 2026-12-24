/*
 * SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
 *
 * SPDX-License-Identifier: EUPL-1.2
 */

(function (root) {
  const LEAD_DAYS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  const DEFAULT_LEAD_DAY = 5;
  const SHOWN_DAYS = 90;
  const SUMMARY_DAYS = 30;
  const MINIMUM_SUMMARY_FORECASTS = 10;
  const SMOOTHED_DAYS = 7;
  const CHART_HEIGHT = 340;
  const CURVES_HEIGHT = 56;
  const SLIDER_THUMB_WIDTH = 16;
  const LABEL_HEIGHT = 17;
  const LABEL_WIDTH = 80;

  // --- Dates, as numbers of days ---

  const dayNumber = (isoDate) => Date.parse(isoDate) / 86400000;

  const dayText = (day, options = { day: "numeric", month: "long" }) =>
    new Date(day * 86400000).toLocaleDateString("en-GB", { ...options, timeZone: "UTC" });

  const fullDayText = (day) => dayText(day, { day: "numeric", month: "long", year: "numeric" });

  const predictedDay = (start, leadDay) => dayNumber(start.forecast_date) + leadDay;

  // --- Scores ---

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

  const average = (starts, model, series, leadDay) =>
    d3.mean(starts, (start) => scoreOf(start, model, series, leadDay));

  // The average of the last days, over the forecasts that every compared model has. Null under ten of them.
  function recentAverages(data, series, leadDay) {
    const scored = data.starts.filter((start) => scoredModels(data, [start], series, leadDay).length);
    const lastDay = d3.max(scored, (start) => predictedDay(start, leadDay));
    const recent = scored.filter((start) => predictedDay(start, leadDay) > lastDay - SUMMARY_DAYS);
    const models = comparedModels(data, recent, series, leadDay);
    const common = recent.filter((start) => hasScores(start, models, series, leadDay));
    if (common.length < MINIMUM_SUMMARY_FORECASTS) return { scoredCount: scored.length, averages: null };
    const averages = models.map((model) => ({ model, value: average(common, model, series, leadDay) }));
    return { averages, averagedCount: common.length, lastDay };
  }

  // Splits the points where a forecast is missing.
  const runsOf = (points) =>
    points.reduce((runs, point) => {
      const isNext = point.x - runs.at(-1)?.at(-1).x === 1;
      return isNext ? [...runs.slice(0, -1), [...runs.at(-1), point]] : [...runs, [point]];
    }, []);

  // A long run of days is drawn as its average over the last seven days, any other run as it is.
  function curveOf(run) {
    const isSmoothed = run.length > SMOOTHED_DAYS;
    const smoothed = run.slice(SMOOTHED_DAYS - 1).map((point, index) => ({
      ...point,
      value: d3.mean(run.slice(index, index + SMOOTHED_DAYS), ({ value }) => value),
    }));
    return { isSmoothed, points: isSmoothed ? smoothed : run, marks: run };
  }

  function linesByPredictedDay(data, series, leadDay) {
    const firstShownDay = dayNumber(data.today) - SHOWN_DAYS;
    const starts = data.starts.filter((start) => predictedDay(start, leadDay) >= firstShownDay);
    return scoredModels(data, starts, series, leadDay).map((model) => {
      const points = starts
        .filter((start) => scoreOf(start, model, series, leadDay) !== null)
        .map((start) => ({
          x: predictedDay(start, leadDay),
          value: scoreOf(start, model, series, leadDay),
          isProvisional: start.status === "provisional",
          start,
        }));
      return { model, points, curves: runsOf(points).map(curveOf) };
    });
  }

  // Averages of the final forecasts that every compared model has on all its days: each day uses the same forecasts.
  function linesByLeadDay(data, series) {
    const firstShownDay = dayNumber(data.today) - SHOWN_DAYS;
    const starts = data.starts.filter(
      (start) => start.status === "final" && dayNumber(start.forecast_date) >= firstShownDay
    );
    const models = LEAD_DAYS.map((leadDay) => comparedModels(data, starts, series, leadDay));
    const common = starts.filter((start) =>
      LEAD_DAYS.every((leadDay, index) => hasScores(start, models[index], series, leadDay))
    );
    const lines = data.models.map((model) => {
      const points = LEAD_DAYS.filter((_, index) => models[index].includes(model)).map((leadDay) => ({
        x: leadDay,
        value: average(common, model, series, leadDay),
      }));
      return { model, points };
    });
    return { forecastCount: common.length, lines: common.length ? lines.filter(({ points }) => points.length) : [] };
  }

  // --- Words ---

  const capitalized = (text) => text.charAt(0).toUpperCase() + text.slice(1);

  const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

  const depthText = (depth) => capitalized(depth.replace(/(\d)m$/, "$1 m"));

  const daysAheadText = (leadDay) => `${plural(leadDay, "day")} ahead`;

  const scoreText = (value, unit) => `${value.toFixed(unit === "°C" ? 2 : 3)} ${unit}`;

  const colorOf = (model) => `style="color: var(--live-${model.name})"`;

  function seriesText({ variable, depth }) {
    if (variable === "sea level anomaly") return variable;
    return depth === "surface" ? `surface ${variable}` : `${variable} at ${depthText(depth)}`;
  }

  function summaryText(data, series, leadDay) {
    const { scoredCount, averages, averagedCount, lastDay } = recentAverages(data, series, leadDay);
    if (!averages) return `${plural(scoredCount, "forecast")} scored so far.`;
    const isRecent = dayNumber(data.today) - lastDay <= 7;
    const period = isRecent ? `Last ${SUMMARY_DAYS} days` : `${SUMMARY_DAYS} days up to ${dayText(lastDay)}`;
    const best = d3.least(averages, (entry) => entry.value);
    const score = scoreText(best.value, data.series[series].unit);
    return (
      `${period}, ${seriesText(data.series[series])}, ${daysAheadText(leadDay)}: smallest average error ` +
      `<strong>${best.model.label}, ${score}</strong> (${averagedCount} forecasts).`
    );
  }

  function freshnessText(data) {
    const received = d3.groups(data.models, (model) => model.last_forecast_date).map(([lastDate, models]) => {
      const labels = models.map((model) => model.label).join(", ");
      if (!lastDate) return `${labels} none`;
      const age = dayNumber(data.today) - dayNumber(lastDate);
      return `${labels} on ${dayText(dayNumber(lastDate))} (${age ? `${plural(age, "day")} ago` : "today"})`;
    });
    return `Last forecast received: ${received.join("; ")}.`;
  }

  // --- Charts ---

  const linearScale = ([domainStart, domainEnd], [rangeStart, rangeEnd]) => (value) =>
    rangeStart + ((value - domainStart) / (domainEnd - domainStart)) * (rangeEnd - rangeStart);

  const valueExtent = (lines) => d3.extent(lines.flatMap(({ points }) => points.map(({ value }) => value)));

  function chartLayout({ lines, domain }, width) {
    const area = { left: 48, right: width - LABEL_WIDTH, top: 12, bottom: CHART_HEIGHT - 28 };
    const [lowest = 0, highest = 1] = valueExtent(lines);
    const margin = (highest - lowest || highest) * 0.08;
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
    const radius = isSmoothed ? 2 : 3.5;
    const circles = marks.map((point) => `<circle cx="${x(point.x)}" cy="${y(point.value)}" r="${radius}"/>`);
    return (
      `<g opacity="${isSmoothed ? 0.35 : 1}">${circles.join("")}</g>` +
      `<path d="${pathOf(false)}"/><path stroke-dasharray="4 5" d="${pathOf(true)}"/>`
    );
  }

  const lineMarkup = ({ model, curves }, layout) =>
    `<g class="live-line" ${colorOf(model)}>${curves.map((curve) => curveMarkup(curve, layout)).join("")}</g>`;

  // The names at the end of the lines, moved until none overlaps another or goes under the chart.
  function nameMarkup(lines, { area, x, y }) {
    const lastX = d3.max(lines, ({ points }) => x(points.at(-1).x));
    const names = lines.map(({ model, curves }) => ({ model, wantedY: y(curves.at(-1).points.at(-1).value) }));
    let previousY = 0;
    return d3.sort(names, ({ wantedY }) => wantedY).map(({ model, wantedY }, index) => {
      const lowestY = area.bottom - (names.length - 1 - index) * LABEL_HEIGHT;
      previousY = Math.max(Math.min(wantedY, lowestY), previousY + LABEL_HEIGHT);
      return `<text x="${lastX + 10}" y="${previousY + 4}"><tspan ${colorOf(model)}>●</tspan> ${model.label}</text>`;
    });
  }

  // The recent days of a choice that has final scores only, after the names of the lines.
  function waitingMarkup({ lines }, { area, x }) {
    if (lines.some(({ points }) => points.at(-1).isProvisional)) return "";
    const left = lines.length ? d3.max(lines, ({ points }) => x(points.at(-1).x)) + LABEL_WIDTH : area.left;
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
        `<text x="${area.left - 8}" y="${y(tick) + 4}" text-anchor="end">${tick.toFixed(decimals)}</text>`
    );
    const columns = chart.ticks.map(
      (tick) => `<text x="${x(tick.x)}" y="${area.bottom + 20}" text-anchor="middle">${tick.text}</text>`
    );
    return (
      `<svg width="${width}" height="${CHART_HEIGHT}" role="img" aria-label="${chart.title}">` +
      `<g class="text-muted">${waitingMarkup(chart, layout)}${rows.join("")}${columns.join("")}</g>` +
      `${chart.lines.map((line) => lineMarkup(line, layout)).join("")}${nameMarkup(chart.lines, layout).join("")}` +
      '<g class="text-muted"></g></svg>' +
      '<div class="live-tooltip position-absolute top-0 p-2 border rounded shadow-sm bg-body small ' +
      'text-nowrap pe-none" hidden></div>'
    );
  }

  function tooltipMarkup(chart, pointed) {
    const rows = pointed.map(
      ({ model, points: [point] }) =>
        '<div class="d-flex justify-content-between gap-3">' +
        `<span><span ${colorOf(model)}>●</span> ${model.label}</span>` +
        `<span>${scoreText(point.value, chart.unit)}</span></div>`
    );
    const { heading, details } = chart.describe(pointed[0].points[0]);
    return `<strong>${heading}</strong>${rows.join("")}${details}`;
  }

  function drawChart(container, chart) {
    const width = container.clientWidth;
    container.innerHTML = chartMarkup(chart, width);
    const layout = chartLayout(chart, width);
    const [svg, tooltip] = container.children;
    const cursor = svg.lastElementChild;
    const days = chart.lines.flatMap(({ points }) => points.map((point) => point.x));
    const nearestDay = (event) =>
      d3.least(days, (day) => Math.abs(layout.x(day) - (event.clientX - svg.getBoundingClientRect().left)));

    function pointAt(event) {
      const day = nearestDay(event);
      const pointed = chart.lines
        .map(({ model, points }) => ({ model, points: points.filter((point) => point.x === day) }))
        .filter(({ points }) => points.length);
      const marked = pointed.map(({ model, points }) => ({ model, curves: [{ points, marks: points }] }));
      cursor.innerHTML = verticalLine(day, layout) + marked.map((line) => lineMarkup(line, layout)).join("");
      tooltip.innerHTML = tooltipMarkup(chart, pointed);
      tooltip.hidden = false;
      const offset = layout.x(day) > width / 2 ? -tooltip.offsetWidth - 14 : 14;
      tooltip.style.left = `${layout.x(day) + offset}px`;
    }

    function leave() {
      cursor.innerHTML = "";
      tooltip.hidden = true;
    }

    if (!days.length) return;
    svg.addEventListener("pointermove", pointAt);
    svg.addEventListener("pointerdown", pointAt);
    svg.addEventListener("pointerleave", leave);
  }

  function predictedDayChart(data, series, leadDay, width) {
    const today = dayNumber(data.today);
    const labelledDays = width < 520 ? [1] : [1, 15];
    return {
      title: "Error per day",
      unit: data.series[series].unit,
      lines: linesByPredictedDay(data, series, leadDay),
      domain: [today - SHOWN_DAYS, today],
      ticks: d3
        .range(today - SHOWN_DAYS + 3, today)
        .filter((day) => labelledDays.includes(new Date(day * 86400000).getUTCDate()))
        .map((day) => ({ x: day, text: dayText(day, { day: "numeric", month: "short" }) })),
      describe: ({ x, start }) => ({
        heading: fullDayText(x),
        details:
          `${start.observations[series][leadDay - 1].toLocaleString("en-GB")} observations<br>` +
          `Forecast of ${dayText(dayNumber(start.forecast_date))}, ${start.status}`,
      }),
    };
  }

  function subtitleText({ lines, unit }, leadDay) {
    const isSmoothed = lines.some(({ curves }) => curves.some((curve) => curve.isSmoothed));
    const isDashed = lines.some(({ curves }) => curves.some(({ points }) => points[1] && points.at(-1).isProvisional));
    return [
      `${capitalized(daysAheadText(leadDay))}, in ${unit}.`,
      isSmoothed ? "Faint points: single days, with their 7-day average as a line." : "",
      isDashed ? "Dashed: provisional." : "",
    ].join(" ");
  }

  // The small curves above the slider, with each day over its stop.
  function curvesMarkup(lines, leadDay, width) {
    const x = linearScale([1, LEAD_DAYS.length], [SLIDER_THUMB_WIDTH / 2, width - SLIDER_THUMB_WIDTH / 2]);
    const y = linearScale(valueExtent(lines), [CURVES_HEIGHT - 5, 5]);
    const curves = lines.map(({ model, points }) => ({
      model,
      curves: [{ points, marks: points.filter((point) => point.x === leadDay) }],
    }));
    const markup = curves.map((line) => lineMarkup(line, { x, y })).join("");
    return `<svg width="${width}" height="${CURVES_HEIGHT}" aria-hidden="true">${markup}</svg>`;
  }

  // --- Table of one forecast ---

  function seriesRows(data, start, series) {
    const { variable, depth, unit } = data.series[series];
    const textsOf = (model) => LEAD_DAYS.map((leadDay) => scoreOf(start, model, series, leadDay)?.toFixed(3) ?? "");
    const lowest = LEAD_DAYS.map((_, index) => d3.min(data.models, (model) => textsOf(model)[index] || undefined));
    const cell = (text, index) =>
      `<td class="score-value-cell">${text && text === lowest[index] ? `<strong>${text}</strong>` : text}</td>`;
    const rows = data.models.map(
      (model) => `<tr><th class="model-col">${model.label}</th>${textsOf(model).map(cell).join("")}</tr>`
    );
    return (
      `<tr class="depth-separator"><th class="depth-separator-cell" colspan="${LEAD_DAYS.length + 1}">` +
      `${capitalized(variable)} (${unit}), ${depthText(depth).toLowerCase()}</th></tr>${rows.join("")}`
    );
  }

  function forecastTable(data, start) {
    const scoredSeries = d3
      .range(data.series.length)
      .filter((series) => LEAD_DAYS.some((leadDay) => scoredModels(data, [start], series, leadDay).length));
    const rows = scoredSeries.map((series) => seriesRows(data, start, series));
    return (
      '<div class="score-table-wrapper at-right-end"><table class="score-table"><thead><tr>' +
      `<th class="model-col lead-day-label">Days ahead</th>${LEAD_DAYS.map((day) => `<th>${day}</th>`).join("")}` +
      `</tr></thead><tbody>${rows.join("")}</tbody></table></div>`
    );
  }

  // --- Page ---

  const selectMarkup = (name, label) => `
    <label class="d-flex align-items-center gap-2"><span class="version-selector-label text-nowrap">${label}</span>
    <select class="version-select" name="${name}"></select></label>`;

  const PAGE_MARKUP = `
    <div class="d-flex flex-wrap gap-3">${selectMarkup("variable", "Variable")}${selectMarkup("depth", "Depth")}</div>
    <p class="live-summary fs-5 my-4"></p>
    <h2 class="m-0 p-0 border-0 fs-5">Error per day</h2>
    <p class="live-subtitle text-muted small mb-2"></p>
    <div class="live-chart position-relative"></div>
    <div class="live-slider">
      <label for="live-days">Days ahead: <strong></strong><br><span class="text-muted small"></span></label>
      <div>
        <div class="live-curves"></div>
        <input type="range" id="live-days" name="days" min="1" max="${LEAD_DAYS.length}">
        <div class="live-stops" aria-hidden="true">${LEAD_DAYS.map((day) => `<span>${day}</span>`).join("")}</div>
      </div>
    </div>
    <p class="live-freshness text-muted small my-3"></p>
    <details><summary>All values</summary><div class="my-3">${selectMarkup("forecast", "Forecast of")}</div>
    <div class="live-values"></div></details>`;

  // A choice that does not exist falls back to the first one.
  function setOptions(select, values, textOf, wanted) {
    select.innerHTML = values.map((value) => `<option value="${value}">${textOf(value)}</option>`).join("");
    select.value = values.includes(wanted) ? wanted : values[0];
  }

  function startPage(form, data) {
    if (!data.starts.length) {
      form.innerHTML = `<p>No forecast scored yet.</p><p>${freshnessText(data)}</p>`;
      return;
    }
    form.innerHTML = PAGE_MARKUP;
    const part = (selector) => form.querySelector(selector);
    const { variable, depth, days, forecast } = form.elements;
    const starts = new Map(data.starts.map((start) => [start.forecast_date, start]));
    const forecastText = (date) => `${fullDayText(dayNumber(date))}, ${starts.get(date).status}`;

    function showDepths(wanted) {
      const ofVariable = data.series.filter((series) => series.variable === variable.value);
      setOptions(depth, ofVariable.map((series) => series.depth), depthText, wanted);
    }

    function draw() {
      const leadDay = Number(days.value);
      const isChosen = (series) => series.variable === variable.value && series.depth === depth.value;
      const series = data.series.findIndex(isChosen);
      const chart = predictedDayChart(data, series, leadDay, part(".live-chart").clientWidth);
      const { forecastCount, lines } = linesByLeadDay(data, series);
      part(".live-summary").innerHTML = summaryText(data, series, leadDay);
      part(".live-subtitle").textContent = subtitleText(chart, leadDay);
      drawChart(part(".live-chart"), chart);
      part(".live-slider strong").textContent = leadDay;
      part(".live-slider label span").textContent = forecastCount
        ? `Average of ${plural(forecastCount, "final forecast")}`
        : "No final forecast yet";
      part(".live-curves").innerHTML = curvesMarkup(lines, leadDay, part(".live-curves").clientWidth);
      part(".live-values").innerHTML = forecastTable(data, starts.get(forecast.value));
    }

    const address = new URLSearchParams(root.location.search);
    const variables = [...new Set(data.series.map((series) => series.variable))];
    setOptions(variable, variables, capitalized, address.get("variable"));
    showDepths(address.get("depth"));
    days.value = address.get("days") ?? DEFAULT_LEAD_DAY;
    setOptions(forecast, [...starts.keys()].reverse(), forecastText, address.get("forecast"));
    part(".live-freshness").textContent = freshnessText(data);
    form.addEventListener("input", (event) => {
      if (event.target === variable) showDepths(depth.value);
      draw();
    });
    form.addEventListener("change", () => {
      root.history.replaceState(null, "", `?${new URLSearchParams(new FormData(form))}`);
    });
    root.addEventListener("resize", draw);
    draw();
  }

  const api = {
    linesByLeadDay,
    linesByPredictedDay,
    chartMarkup,
    predictedDayChart,
    subtitleText,
    summaryText,
    freshnessText,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else {
    const data = JSON.parse(document.getElementById("live-scores-data").textContent);
    startPage(document.getElementById("live-scores"), data);
  }
})(typeof window !== "undefined" ? window : globalThis);
