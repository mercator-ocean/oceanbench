// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

const [WIDTH, HEIGHT] = [420, 210];
const BOX = { left: 48, right: 104, top: 12, bottom: 38 };
const NAME_HEIGHT = 13;

/** The line through the values, with gaps where one is missing. `x` and `y` give the pixels of an index and a value. */
export const linePath = (values, x, y) => values.reduce((drawn, value, index) => (Number.isFinite(value)
  ? `${drawn}${Number.isFinite(values[index - 1]) ? "L" : "M"}${x(index).toFixed(1)},${y(value).toFixed(1)}h0` : drawn), "");

/** The digits that the levels of an axis need. */
export const tickDigits = ([first, second]) => Math.max(0, -Math.floor(Math.log10(second - first) + 1e-9));

/** Round numbers that cover the values, at most `count` steps apart. */
export function ticks(minimum, maximum, count = 4) {
  const rough = (maximum - minimum) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 4, 5, 10].find((factor) => factor * power >= rough) * power;
  const first = Math.floor(minimum / step);
  return Array.from({ length: Math.ceil(maximum / step) - first + 1 }, (_, index) => (first + index) * step);
}

// Heights of the names at the ends of the lines: near the wanted heights, without overlap.
function nameHeights(wanted) {
  const order = [...wanted.keys()].sort((first, second) => wanted[first] - wanted[second]);
  const placed = order.reduce((heights, index) => [...heights, Math.max(wanted[index], (heights.at(-1) ?? -Infinity) + NAME_HEIGHT)], []);
  const excess = Math.max(0, placed.at(-1) - (HEIGHT - BOX.bottom));
  return wanted.map((_, index) => placed[order.indexOf(index)] - excess);
}

const valueText = (value, digits) => (Number.isFinite(value) ? value.toFixed(digits) : "none");

/** The numbers of a line chart as a table. */
export function chartTable({ series, horizontal, horizontalTitle, unit, digits, links }) {
  const row = (cells, tag) => `<tr>${cells.map((cell) => `<${tag}>${cell}</${tag}>`).join("")}</tr>`;
  const rowOf = (label, index) => row([`<a href="${links[index]}">${label}</a>`, ...series.map(({ values }) => valueText(values[index], digits))], "td");
  return `<table><thead>${row([horizontalTitle, ...series.map(({ label }) => `${label} (${unit})`)], "th")}</thead><tbody>${horizontal.map(rowOf).join("")}</tbody></table>`;
}

/**
 * Line chart with the name of each line and a tip that lists every series.
 * `series` is `[{ label, kind, values }]`, `horizontal` the names of the positions, `links` their addresses and
 * `chosen` the position of the reader's choice.
 */
export function lineChart({ series, horizontal, horizontalTitle, unit, digits, links, chosen }) {
  const known = series.flatMap(({ values }) => values).filter(Number.isFinite);
  const element = Object.assign(document.createElement("div"), { className: "chart", textContent: "There is nothing to draw here." });
  if (!known.length) return element;
  const levels = ticks(Math.min(...known), Math.max(...known) + 1e-9);
  const [lowest, highest] = [levels[0], levels[levels.length - 1]];
  const step = (WIDTH - BOX.left - BOX.right) / Math.max(1, horizontal.length - 1);
  const x = (index) => BOX.left + index * step;
  const y = (value) => HEIGHT - BOX.bottom - ((value - lowest) / (highest - lowest)) * (HEIGHT - BOX.top - BOX.bottom);
  // A value without neighbours has no line, so it gets a dot.
  const dots = ({ kind, values }) => values.map((value, index) => (
    Number.isFinite(value) && !Number.isFinite(values[index - 1]) && !Number.isFinite(values[index + 1])
      ? `<circle class="${kind}" cx="${x(index)}" cy="${y(value)}" r="2.5"/>` : "")).join("");
  const lastOf = (values) => values.findLastIndex(Number.isFinite);
  const drawn = series.filter(({ values }) => lastOf(values) >= 0);
  const heights = nameHeights(drawn.map(({ values }) => y(values[lastOf(values)])));
  const names = drawn.map(({ label, kind, values }, index) => {
    const [last, left] = [lastOf(values), WIDTH - BOX.right + 10];
    return `<line class="leader" x1="${x(last)}" y1="${y(values[last])}" x2="${left - 2}" y2="${heights[index]}"/>
      <text class="${kind}" x="${left}" y="${heights[index] + 4}">${label}</text>`;
  }).join("");
  const drawnLast = [...series].sort((first, second) => (first.kind === "other" ? 0 : 1) - (second.kind === "other" ? 0 : 1));

  element.innerHTML = `
    <svg viewBox="0 0 ${WIDTH} ${HEIGHT}" class="clickable" aria-hidden="true">
      ${levels.map((level) => `<line class="grid" x1="${BOX.left}" x2="${WIDTH - BOX.right}" y1="${y(level)}" y2="${y(level)}"/>
        <text x="${BOX.left - 6}" y="${y(level) + 4}" text-anchor="end">${level.toFixed(tickDigits(levels))}</text>`).join("")}
      ${horizontal.map((label, index) => `<text x="${x(index)}" y="${HEIGHT - BOX.bottom + 16}" text-anchor="middle">${label}</text>`).join("")}
      <text x="${(WIDTH - BOX.right + BOX.left) / 2}" y="${HEIGHT - 4}" text-anchor="middle">${horizontalTitle}</text>
      ${chosen < 0 ? "" : `<line class="chosen" x1="${x(chosen)}" x2="${x(chosen)}" y1="${BOX.top}" y2="${HEIGHT - BOX.bottom}"/>`}${names}
      ${drawnLast.map(({ kind, values }) => `<path class="${kind}" d="${linePath(values, x, y)}"/>`).join("")}${drawnLast.map(dots).join("")}
      <line class="cursor" y1="${BOX.top}" y2="${HEIGHT - BOX.bottom}" hidden/>
    </svg>
    <div class="tip" hidden></div>`;

  const [svg, tip, cursor] = ["svg", ".tip", ".cursor"].map((selector) => element.querySelector(selector));
  const nearest = (event) => {
    const frame = svg.getBoundingClientRect();
    const position = ((event.clientX - frame.left) / frame.width) * WIDTH;
    return Math.max(0, Math.min(horizontal.length - 1, Math.round((position - BOX.left) / step)));
  };
  svg.addEventListener("pointermove", (event) => {
    const index = nearest(event);
    const values = series.filter((item) => Number.isFinite(item.values[index])).sort((first, second) => first.values[index] - second.values[index]);
    tip.innerHTML = `<b>${horizontalTitle} ${horizontal[index]}</b>${values.map((item) => `<span><i class="mark ${item.kind}"></i>${item.label}<b>${valueText(item.values[index], digits)} ${unit}</b></span>`).join("")}<em>Click to choose this day.</em>`;
    tip.hidden = false;
    tip.style.left = `${Math.min(55, Math.max(0, (x(index) / WIDTH) * 100 - 20))}%`;
    cursor.removeAttribute("hidden");
    ["x1", "x2"].forEach((name) => cursor.setAttribute(name, x(index)));
  });
  svg.addEventListener("pointerleave", () => { tip.hidden = true; cursor.setAttribute("hidden", ""); });
  svg.addEventListener("click", (event) => { window.location.hash = links[nearest(event)]; });
  return element;
}
