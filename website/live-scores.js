/*
 * SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
 *
 * SPDX-License-Identifier: EUPL-1.2
 */

(function (root) {
  const LEAD_DAYS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  const DEFAULT_LEAD_DAY = 3;
  const SHOWN_DAYS = 90;
  const AVERAGED_DAYS = 30;
  const MINIMUM_AVERAGED_FORECASTS = 10;
  // One forecast per week was scored before this date, one per day since
  const FIRST_DAILY_FORECAST = "2026-12-14";
  const NARROW_WIDTH = 520;
  const LABEL_HEIGHT = 17;

  // --- Dates, as numbers of days ---

  const dayNumber = (isoDate) => Date.parse(isoDate) / 86400000;

  const dayText = (day, options = { day: "numeric", month: "long" }) =>
    new Date(day * 86400000).toLocaleDateString("en-GB", { ...options, timeZone: "UTC" });

  const predictedDay = (start, leadDay) => dayNumber(start.forecast_date) + leadDay;

  // --- Scores ---

  const scoreOf = (start, model, series, leadDay) => start.values[model.name]?.[series]?.[leadDay - 1] ?? null;

  const isScored = (start, models, series, leadDay) =>
    models.some((model) => scoreOf(start, model, series, leadDay) !== null);

  const scoredModels = (data, starts, series, leadDay) =>
    data.models.filter((model) => starts.some((start) => scoreOf(start, model, series, leadDay) !== null));

  const average = (starts, model, series, leadDay) =>
    d3.mean(starts, (start) => scoreOf(start, model, series, leadDay));

  // The average of the last days, over the forecasts that every model has. Null under ten of them.
  function recentAverages(data, series, leadDay) {
    const scored = data.starts.filter((start) => isScored(start, data.models, series, leadDay));
    const lastDay = d3.max(scored, (start) => predictedDay(start, leadDay));
    const recent = scored.filter((start) => predictedDay(start, leadDay) > lastDay - AVERAGED_DAYS);
    const models = scoredModels(data, recent, series, leadDay);
    const common = recent.filter((start) => models.every((model) => scoreOf(start, model, series, leadDay) !== null));
    if (common.length < MINIMUM_AVERAGED_FORECASTS) return { scoredCount: scored.length, averages: null };
    const averages = models.map((model) => ({ model, value: average(common, model, series, leadDay) }));
    return { scoredCount: scored.length, averages, averagedCount: common.length, lastDay };
  }

  function linesByPredictedDay(data, series, leadDay) {
    const firstShownDay = dayNumber(data.today) - SHOWN_DAYS;
    const starts = data.starts.filter((start) => predictedDay(start, leadDay) >= firstShownDay);
    return scoredModels(data, starts, series, leadDay).map((model) => ({
      model,
      points: starts
        .filter((start) => scoreOf(start, model, series, leadDay) !== null)
        .map((start) => ({
          x: predictedDay(start, leadDay),
          value: scoreOf(start, model, series, leadDay),
          isProvisional: start.status === "provisional",
          largestGap: start.forecast_date < FIRST_DAILY_FORECAST ? 7 : 1,
          start,
        })),
    }));
  }

  // Averages of the final forecasts that every model has on all its days, so that each day uses the same forecasts.
  function linesByLeadDay(data, series) {
    const firstShownDay = dayNumber(data.today) - SHOWN_DAYS;
    const starts = data.starts.filter(
      (start) => start.status === "final" && dayNumber(start.forecast_date) >= firstShownDay
    );
    const lines = LEAD_DAYS.flatMap((leadDay) =>
      scoredModels(data, starts, series, leadDay).map((model) => ({ model, leadDay }))
    );
    const common = starts.filter((start) =>
      lines.every(({ model, leadDay }) => scoreOf(start, model, series, leadDay) !== null)
    );
    return {
      forecastCount: common.length,
      lines: (common.length ? data.models : [])
        .map((model) => ({
          model,
          points: lines
            .filter((line) => line.model === model)
            .map(({ leadDay }) => ({
              x: leadDay,
              value: average(common, model, series, leadDay),
              isProvisional: false,
              largestGap: 1,
            })),
        }))
        .filter((line) => line.points.length),
    };
  }

  const hasProvisionalScores = (data, series, leadDay) =>
    data.starts.some((start) => start.status === "provisional" && isScored(start, data.models, series, leadDay));

  // --- Words ---

  const capitalized = (text) => text.charAt(0).toUpperCase() + text.slice(1);

  const depthText = (depth) => capitalized(depth.replace(/(\d)m$/, "$1 m"));

  const daysAheadText = (leadDay) => `${leadDay} day${leadDay > 1 ? "s" : ""} ahead`;

  const scoreText = (value, unit) => `${value.toFixed(unit === "°C" ? 2 : 3)} ${unit}`;

  function seriesText({ variable, depth }) {
    if (variable === "sea level anomaly") return variable;
    return depth === "surface" ? `surface ${variable}` : `${variable} at ${depthText(depth)}`;
  }

  function summaryText(data, series, leadDay) {
    const { scoredCount, averages, averagedCount, lastDay } = recentAverages(data, series, leadDay);
    if (!averages) return `${scoredCount} forecast${scoredCount === 1 ? "" : "s"} scored so far.`;
    const isRecent = dayNumber(data.today) - lastDay <= 7;
    const period = isRecent ? `Last ${AVERAGED_DAYS} days` : `${AVERAGED_DAYS} days up to ${dayText(lastDay)}`;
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
      const ageText = age === 0 ? "today" : `${age} day${age === 1 ? "" : "s"} ago`;
      return `${labels} on ${dayText(dayNumber(lastDate))} (${ageText})`;
    });
    return `Last forecast received: ${received.join("; ")}.`;
  }

  // --- Charts ---

  const linearScale = ([domainStart, domainEnd], [rangeStart, rangeEnd]) => (value) =>
    rangeStart + ((value - domainStart) / (domainEnd - domainStart)) * (rangeEnd - rangeStart);

  const isLinked = (point, next) => Boolean(point && next) && next.x - point.x <= point.largestGap;

  // Moves labels until none overlaps another or goes under the lowest position.
  const spreadLabels = (labels, lowestY) =>
    [...labels]
      .sort((first, second) => first.y - second.y)
      .reduce((placed, label, index) => {
        const highestPosition = (placed.at(-1)?.y ?? 0) + LABEL_HEIGHT;
        const lowestPosition = lowestY - (labels.length - 1 - index) * LABEL_HEIGHT;
        return [...placed, { ...label, y: Math.max(Math.min(label.y, lowestPosition), highestPosition) }];
      }, []);

  function linePaths(points, x, y) {
    const links = points.slice(1).map((next, index) => [points[index], next]);
    const pathOf = (isDashed) =>
      links
        .filter(
          ([point, next]) => isLinked(point, next) && (point.isProvisional || next.isProvisional) === isDashed
        )
        .map(([point, next]) => `M${x(point.x)},${y(point.value)}L${x(next.x)},${y(next.value)}`)
        .join("");
    return `<path d="${pathOf(false)}"/><path class="live-provisional" d="${pathOf(true)}"/>`;
  }

  const pointMarker = (point, x, y) =>
    `<circle class="${point.isProvisional ? "live-provisional" : ""}" cx="${x(point.x)}" cy="${y(point.value)}" r="4"/>`;

  function lineMarkup({ model, points }, x, y) {
    const isAlone = (point, index) => !isLinked(points[index - 1], point) && !isLinked(point, points[index + 1]);
    const marked = points.length <= 20 ? points : points.filter(isAlone);
    return (
      `<g class="live-line" style="--line: var(--live-${model.name})">${linePaths(points, x, y)}` +
      `${marked.map((point) => pointMarker(point, x, y)).join("")}</g>`
    );
  }

  function valueAxis(lines) {
    const values = lines.flatMap((line) => line.points.map((point) => point.value));
    const [lowest, highest] = values.length ? d3.extent(values) : [0, 1];
    const margin = (highest - lowest || highest) * 0.08;
    const domain = d3.nice(Math.max(0, lowest - margin), highest + margin, 5);
    const ticks = values.length ? d3.ticks(...domain, 5) : [];
    const decimals = d3.max(ticks, (tick) => `${tick}`.split(".")[1]?.length ?? 0);
    return { domain, ticks: ticks.map((tick) => ({ tick, text: tick.toFixed(decimals) })) };
  }

  function chartLayout(chart, width) {
    const isNarrow = width < NARROW_WIDTH && !chart.isSmall;
    const area = { left: 42, right: width - (isNarrow ? 12 : 82), top: 12, bottom: chart.height - 28 };
    const axis = valueAxis(chart.lines);
    return {
      area,
      isNarrow,
      axis,
      x: linearScale(chart.domain, [area.left, area.right]),
      y: linearScale(axis.domain, [area.bottom, area.top]),
    };
  }

  function endLabels(lines, { area, x, y }) {
    const lastX = d3.max(lines, (line) => x(line.points.at(-1).x));
    const labels = lines.map(({ model, points }) => ({ model, y: y(points.at(-1).value) }));
    return spreadLabels(labels, area.bottom)
      .map(
        ({ model, y: labelY }) =>
          `<g style="--line: var(--live-${model.name})"><rect class="live-swatch" x="${lastX + 11}" ` +
          `y="${labelY - 1.5}" width="11" height="3"/><text x="${lastX + 26}" y="${labelY + 4}">${model.label}</text></g>`
      )
      .join("");
  }

  function waitingMarkup({ lines, waitsAfter }, { area, x, isNarrow }) {
    if (waitsAfter === null) return "";
    const left = Math.max(area.left, waitsAfter === undefined ? area.left : x(waitsAfter));
    const textLeft = lines.length && !isNarrow ? left + 80 : left;
    const [textX, textY] = [(textLeft + area.right) / 2, (area.top + area.bottom) / 2];
    return (
      `<rect class="live-waiting" x="${left}" y="${area.top}" width="${area.right - left}" ` +
      `height="${area.bottom - area.top}"/><text class="live-waiting-text" text-anchor="middle" y="${textY}">` +
      `<tspan x="${textX}">Available after</tspan><tspan x="${textX}" dy="1.3em">about 7 weeks</tspan></text>`
    );
  }

  function chartMarkup(chart, width) {
    const layout = chartLayout(chart, width);
    const { area, axis, x, y, isNarrow } = layout;
    const rows = axis.ticks.map(
      ({ tick, text }) =>
        `<line x1="${area.left}" x2="${area.right}" y1="${y(tick)}" y2="${y(tick)}"/>` +
        `<text x="${area.left - 8}" y="${y(tick) + 4}" text-anchor="end">${text}</text>`
    );
    const columns = chart
      .ticks(isNarrow)
      .map((tick) => `<text x="${x(tick.x)}" y="${area.bottom + 20}" text-anchor="middle">${tick.text}</text>`);
    const selected = chart.selected
      ? `<line class="live-selected" x1="${x(chart.selected)}" x2="${x(chart.selected)}" y1="${area.top}" y2="${area.bottom}"/>`
      : "";
    return (
      `<svg width="${width}" height="${chart.height}" role="img" aria-label="${chart.title}">` +
      `${waitingMarkup(chart, layout)}<g class="live-grid">${rows.join("")}${columns.join("")}</g>${selected}` +
      `${chart.lines.map((line) => lineMarkup(line, x, y)).join("")}` +
      `${chart.lines.length && !isNarrow ? endLabels(chart.lines, layout) : ""}<g class="live-cursor"></g></svg>` +
      '<div class="live-tooltip" hidden></div>'
    );
  }

  function tooltipMarkup(chart, pointed) {
    const rows = pointed.map(
      ({ model, point }) =>
        `<div class="live-tooltip-row" style="--line: var(--live-${model.name})"><span><span class="live-swatch"></span>` +
        `${model.label}</span><span>${scoreText(point.value, chart.unit)}</span></div>`
    );
    const { heading, details } = chart.describe(pointed[0].point);
    return `<strong>${heading}</strong>${rows.join("")}${details}`;
  }

  function drawChart(container, chart) {
    const width = container.clientWidth;
    container.innerHTML = chartMarkup(chart, width);
    const { area, x, y } = chartLayout(chart, width);
    const [svg, tooltip] = container.children;
    const cursor = svg.querySelector(".live-cursor");
    const days = [...new Set(chart.lines.flatMap((line) => line.points.map((point) => point.x)))];
    const nearestDay = (event) =>
      d3.least(days, (day) => Math.abs(x(day) - (event.clientX - svg.getBoundingClientRect().left)));

    function pointAt(day) {
      const pointed = chart.lines.flatMap(({ model, points }) =>
        points.filter((point) => point.x === day).map((point) => ({ model, point }))
      );
      cursor.innerHTML =
        `<line x1="${x(day)}" x2="${x(day)}" y1="${area.top}" y2="${area.bottom}"/>` +
        pointed.map(({ model, point }) => lineMarkup({ model, points: [point] }, x, y)).join("");
      tooltip.innerHTML = tooltipMarkup(chart, pointed);
      tooltip.hidden = false;
      const isRightHalf = x(day) > width / 2;
      tooltip.style.left = `${isRightHalf ? x(day) - tooltip.offsetWidth - 14 : x(day) + 14}px`;
    }

    function leave() {
      cursor.innerHTML = "";
      tooltip.hidden = true;
    }

    if (!days.length) return;
    svg.addEventListener("pointermove", (event) => pointAt(nearestDay(event)));
    svg.addEventListener("pointerdown", (event) => pointAt(nearestDay(event)));
    svg.addEventListener("pointerleave", leave);
    if (chart.select) svg.addEventListener("click", (event) => chart.select(nearestDay(event)));
  }

  function monthTicks(firstDay, lastDay, daysOfMonth) {
    return d3
      .range(firstDay, lastDay + 1)
      .filter((day) => daysOfMonth.includes(new Date(day * 86400000).getUTCDate()))
      .map((day) => ({ x: day, text: dayText(day, { day: "numeric", month: "short" }) }));
  }

  function predictedDayChart(data, series, leadDay) {
    const lines = linesByPredictedDay(data, series, leadDay);
    const today = dayNumber(data.today);
    return {
      title: "Error per day",
      height: 340,
      unit: data.series[series].unit,
      lines,
      domain: [today - SHOWN_DAYS, today],
      ticks: (isNarrow) => monthTicks(today - SHOWN_DAYS + 3, today - 1, isNarrow ? [1] : [1, 15]),
      waitsAfter: hasProvisionalScores(data, series, leadDay)
        ? null
        : d3.max(lines, (line) => line.points.at(-1).x),
      describe: ({ x, start }) => ({
        heading: dayText(x, { day: "numeric", month: "long", year: "numeric" }),
        details:
          `${start.observations[series][leadDay - 1].toLocaleString("en-GB")} observations<br>` +
          `Forecast of ${dayText(dayNumber(start.forecast_date))}, ${start.status}`,
      }),
    };
  }

  function leadDayChart(data, series, leadDay, select) {
    const { lines, forecastCount } = linesByLeadDay(data, series);
    return {
      title: "Error by days ahead",
      isSmall: true,
      height: 340,
      unit: data.series[series].unit,
      lines,
      forecastCount,
      domain: [0.6, 10.2],
      ticks: () => LEAD_DAYS.map((day) => ({ x: day, text: day })),
      waitsAfter: lines.length ? null : undefined,
      selected: leadDay,
      select,
      describe: ({ x }) => ({ heading: capitalized(daysAheadText(x)), details: "Click to see each day" }),
    };
  }

  // --- Table of one forecast ---

  function seriesRows(data, start, series) {
    const { variable, depth, unit } = data.series[series];
    const lowest = LEAD_DAYS.map((leadDay) =>
      d3.min(data.models, (model) => scoreOf(start, model, series, leadDay)?.toFixed(3))
    );
    const cell = (text, index) =>
      `<td class="score-value-cell">${text && text === lowest[index] ? `<strong>${text}</strong>` : text}</td>`;
    const rows = data.models.map((model) => {
      const texts = LEAD_DAYS.map((leadDay) => scoreOf(start, model, series, leadDay)?.toFixed(3) ?? "");
      return `<tr><th class="model-col">${model.label}</th>${texts.map(cell).join("")}</tr>`;
    });
    return (
      `<tr class="depth-separator"><th class="depth-separator-cell" colspan="${LEAD_DAYS.length + 1}">` +
      `${capitalized(variable)} (${unit}), ${depthText(depth).toLowerCase()}</th></tr>${rows.join("")}`
    );
  }

  function forecastTable(data, start) {
    const scoredSeries = data.series
      .map((_, series) => series)
      .filter((series) => LEAD_DAYS.some((leadDay) => isScored(start, data.models, series, leadDay)));
    return (
      '<div class="score-table-wrapper at-right-end"><table class="score-table"><thead><tr>' +
      `<th class="model-col lead-day-label">Days ahead</th>${LEAD_DAYS.map((day) => `<th>${day}</th>`).join("")}` +
      `</tr></thead><tbody>${scoredSeries.map((series) => seriesRows(data, start, series)).join("")}</tbody></table></div>`
    );
  }

  // --- Page ---

  function selectMarkup(name, label, options, selected) {
    const items = options.map(
      ({ value, text }) => `<option value="${value}"${value === selected ? " selected" : ""}>${text}</option>`
    );
    return (
      `<label class="live-control"><span class="selector-label">${label}</span><select class="version-select" ` +
      `id="live-${name}" name="${name}"${options.length > 1 ? "" : " disabled"}>${items.join("")}</select></label>`
    );
  }

  function controlsMarkup(data, state) {
    const variables = [...new Set(data.series.map((series) => series.variable))];
    const depths = data.series.filter((series) => series.variable === state.variable).map((series) => series.depth);
    const chips = LEAD_DAYS.map(
      (day) =>
        `<button type="button" class="selector-chip${day === state.leadDay ? " active" : ""}" ` +
        `id="live-day-${day}" data-lead-day="${day}" aria-pressed="${day === state.leadDay}">${day}</button>`
    );
    const optionsOf = (values, textOf) => values.map((value) => ({ value, text: textOf(value) }));
    return (
      selectMarkup("variable", "Variable", optionsOf(variables, capitalized), state.variable) +
      selectMarkup("depth", "Depth", optionsOf(depths, depthText), state.depth) +
      '<div class="live-control"><span class="selector-label">Days ahead</span>' +
      `<div class="selector-chips" role="group" aria-label="Days ahead">${chips.join("")}</div></div>`
    );
  }

  const legendMarkup = (data) =>
    data.models
      .map(({ name, label }) => `<span class="live-legend-model" style="--line: var(--live-${name})"><span class="live-swatch"></span>${label}</span>`)
      .join("") +
    '<span><span class="live-key"></span>Final</span><span><span class="live-key live-provisional"></span>Provisional</span>';

  const PAGE_MARKUP = `
    <div class="live-controls"></div>
    <p class="live-summary"></p>
    <div class="live-charts">
      <section><h2>Error per day</h2><p class="live-subtitle"></p><div class="live-chart"></div></section>
      <section><h2>Error by days ahead</h2><p class="live-subtitle"></p><div class="live-chart"></div></section>
    </div>
    <p class="live-freshness"></p>
    <details><summary>All values</summary><div class="live-values"></div></details>`;

  // Unknown or missing choices fall back to the first variable, its first depth and three days ahead.
  function validState(data, { variable, depth, leadDay, forecastDate }) {
    const ofVariable = data.series.filter((series) => series.variable === variable);
    const depths = ofVariable.length ? ofVariable : data.series.filter((_, index) => index === 0);
    const series = depths.find((candidate) => candidate.depth === depth) ?? depths[0];
    const start = data.starts.find((candidate) => candidate.forecast_date === forecastDate) ?? data.starts.at(-1);
    return {
      variable: series.variable,
      depth: series.depth,
      leadDay: LEAD_DAYS.includes(leadDay) ? leadDay : DEFAULT_LEAD_DAY,
      forecastDate: start.forecast_date,
    };
  }

  function stateOfAddress(data, search) {
    const parameters = new URLSearchParams(search);
    return validState(data, {
      variable: parameters.get("variable"),
      depth: parameters.get("depth"),
      leadDay: Number(parameters.get("days")),
    });
  }

  function addressOfState({ variable, depth, leadDay }) {
    return `?${new URLSearchParams({ variable, depth, days: leadDay })}`;
  }

  function startPage(container, data) {
    if (!data.starts.length) {
      container.innerHTML = `<p>No forecast scored yet.</p><p class="live-freshness">${freshnessText(data)}</p>`;
      return;
    }
    let state = stateOfAddress(data, root.location.search);
    container.innerHTML = PAGE_MARKUP;
    const part = (selector) => container.querySelector(selector);
    const [mainChart, sideChart] = container.querySelectorAll(".live-chart");
    const [mainSubtitle, sideSubtitle] = container.querySelectorAll(".live-subtitle");

    function draw() {
      const { variable, depth, leadDay } = state;
      const series = data.series.findIndex((entry) => entry.variable === variable && entry.depth === depth);
      const byLeadDay = leadDayChart(data, series, leadDay, (day) => change({ leadDay: day }));
      mainSubtitle.innerHTML = `<span>${capitalized(daysAheadText(leadDay))}, in ${data.series[series].unit}</span>${legendMarkup(data)}`;
      sideSubtitle.textContent = byLeadDay.forecastCount
        ? `Average of ${byLeadDay.forecastCount} final forecast${byLeadDay.forecastCount > 1 ? "s" : ""}, in ${byLeadDay.unit}`
        : "Final forecasts only";
      drawChart(mainChart, predictedDayChart(data, series, leadDay));
      drawChart(sideChart, byLeadDay);
      part(".live-summary").innerHTML = summaryText(data, series, leadDay);
    }

    function render() {
      const focusedId = document.activeElement?.id;
      const starts = [...data.starts].reverse().map(({ forecast_date: value, status }) => ({
        value,
        text: `${dayText(dayNumber(value), { day: "numeric", month: "long", year: "numeric" })}, ${status}`,
      }));
      const start = data.starts.find((candidate) => candidate.forecast_date === state.forecastDate);
      part(".live-controls").innerHTML = controlsMarkup(data, state);
      part(".live-values").innerHTML =
        selectMarkup("forecastDate", "Forecast of", starts, state.forecastDate) + forecastTable(data, start);
      draw();
      if (focusedId) document.getElementById(focusedId)?.focus();
    }

    function change(changes) {
      state = validState(data, { ...state, ...changes });
      root.history.replaceState(null, "", addressOfState(state));
      render();
    }

    part(".live-freshness").textContent = freshnessText(data);
    container.addEventListener("change", (event) => change({ [event.target.name]: event.target.value }));
    container.addEventListener("click", (event) => {
      const chip = event.target.closest("[data-lead-day]");
      if (chip) change({ leadDay: Number(chip.dataset.leadDay) });
    });
    root.addEventListener("resize", draw);
    render();
  }

  const api = { linesByLeadDay, linesByPredictedDay, chartMarkup, predictedDayChart, summaryText, freshnessText };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else {
    const data = JSON.parse(document.getElementById("live-scores-data").textContent);
    startPage(document.getElementById("live-scores"), data);
  }
})(typeof window !== "undefined" ? window : globalThis);
