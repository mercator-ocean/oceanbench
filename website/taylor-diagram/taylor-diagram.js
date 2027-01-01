// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

const { depths_by_variable: depthsByVariable, challengers } = JSON.parse(
  document.getElementById("taylor-diagram-data").textContent
);
const diagram = document.getElementById("taylor-diagram");
const tooltip = document.getElementById("taylor-tooltip");
const legend = document.getElementById("taylor-legend");
const variableSelect = document.getElementById("taylor-variable");
const leadDayInput = document.getElementById("lead-day");
const zoomInButton = document.getElementById("zoom-in");
const zoomOutButton = document.getElementById("zoom-out");

// The names of the variables on the page of the scores, with the id of their card there.
const SCORE_CARDS = {
  temperature: ["Temperature", "temperature"],
  salinity: ["Salinity", "salinity"],
  "sea level anomaly": ["Sea level anomaly", "sea-level"],
  "zonal current": ["Eastward current", "eastward-current"],
  "meridional current": ["Northward current", "northward-current"],
};

const largestRatio = Math.max(
  1.2,
  ...challengers.flatMap(({ positions }) => Object.values(positions).flatMap(({ standard_deviation_ratio: ratio, members = [] }) =>
    [ratio, ...members.map(([, memberRatio]) => memberRatio)].map((value) => value + 0.05)))
);
const LARGEST_ZOOM = 16;
const MARGIN = 46;
const UNCERTAINTY_SCALE = Math.sqrt(-2 * Math.log(0.05));

let size = 0;
let zoom = 1;
let left = 0;
let bottom = 0;
let highlighted = null;
let shownPoints = [];
let gridLabelPixels = [];
const pointers = new Map();

const range = (start, end, step) => Array.from({ length: Math.round((end - start) / step) + 1 }, (_, i) => start + i * step);
const degrees = (angle) => (angle * Math.PI) / 180;
const around = (x, radius, angle) => [x + radius * Math.cos(angle), radius * Math.sin(angle)];

// The position of a pixel is (left, bottom) in the lower left corner, in standard deviation ratios.
const pixelsPerRatio = () => ((size - 2 * MARGIN) / largestRatio) * zoom;
const toPixel = ([x, y]) => [(x - left) * pixelsPerRatio(), size - (y - bottom) * pixelsPerRatio()];
const linePath = (points) => `M${points.map((point) => toPixel(point).map((value) => value.toFixed(1)).join()).join("L")}`;

function keepInside() {
  const wholeWidth = (size * zoom) / pixelsPerRatio();
  const corner = -wholeWidth * (MARGIN / size);
  const furthest = corner + wholeWidth - size / pixelsPerRatio();
  left = Math.min(Math.max(left, corner), furthest);
  bottom = Math.min(Math.max(bottom, corner), furthest);
}

function zoomAround([pixelX, pixelY], factor) {
  const x = left + pixelX / pixelsPerRatio();
  const y = bottom + (size - pixelY) / pixelsPerRatio();
  zoom = Math.min(Math.max(zoom * factor, 1), LARGEST_ZOOM);
  left = x - pixelX / pixelsPerRatio();
  bottom = y - (size - pixelY) / pixelsPerRatio();
  render();
}

// A line of the grid keeps its label when its end is out of sight or taken by another label.
function gridLabel(text, className, points) {
  const visible = points.map(toPixel).find(([x, y]) => x > 14 && x < size - 14 && y > 12 && y < size - 12
    && gridLabelPixels.every(([otherX, otherY]) => Math.abs(x - otherX) > 28 || Math.abs(y - otherY) > 14));
  if (!visible) return "";
  gridLabelPixels.push(visible);
  return `<text class="${className}" x="${visible[0]}" y="${visible[1]}">${text}</text>`;
}

function grid() {
  gridLabelPixels = [];
  const ratioStep = zoom < 2 ? 0.2 : zoom < 5 ? 0.1 : 0.05;
  const pixel = 1 / pixelsPerRatio();
  const quarter = range(0, 90, 1).map(degrees);
  const ratios = range(ratioStep, largestRatio, ratioStep).filter((ratio) => ratio <= largestRatio);
  const correlations = zoom < 2 ? [0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99] : [...range(0.1, 0.9, 0.1), 0.95, 0.99];
  const inside = ([x, y]) => x >= 0 && Math.hypot(x, y) <= largestRatio;

  const parts = [`<path class="edge" d="${linePath([[0, 0], ...quarter.map((angle) => around(0, largestRatio, angle))])}Z"/>`];
  // The standard deviation ratio equals the correlation on this half circle.
  parts.push(`<path class="matched-amplitude" d="${linePath(range(0, 180, 1).map((angle) => around(0.5, 0.5, degrees(angle))))}"/>`);
  for (const ratio of ratios) {
    const arc = quarter.map((angle) => around(0, ratio, angle));
    parts.push(`<path class="ratio" d="${linePath(arc)}"/>`);
    parts.push(gridLabel(+ratio.toFixed(2), "", [[ratio, -15 * pixel], ...arc]));
  }
  for (const correlation of correlations) {
    const angle = Math.acos(correlation);
    parts.push(`<path class="correlation" d="${linePath([[0, 0], around(0, largestRatio, angle)])}"/>`);
    const inwards = range(0, 60, 1).map((step) => around(0, (largestRatio + 15 * pixel) * (1 - step / 60), angle));
    parts.push(gridLabel(+correlation.toFixed(2), "", inwards));
  }
  for (const rmsd of range(ratioStep, 1 - ratioStep, ratioStep)) {
    const ring = range(0, 178, 1).map((angle) => around(1, rmsd, degrees(angle))).filter(inside);
    parts.push(`<path class="rmsd" d="${linePath(ring)}"/>`);
    parts.push(gridLabel(+rmsd.toFixed(2), "rmsd", ring.slice(0, -4).reverse()));
  }
  if (zoom === 1) {
    const [titleX, titleY] = toPixel(around(0, largestRatio + 36 * pixel, degrees(45)));
    parts.push(`<text class="title" x="${size / 2}" y="${size - 8}">Amplitude (standard deviation ratio)</text>`);
    parts.push(`<text class="title" transform="translate(${titleX} ${titleY}) rotate(45)">Correlation</text>`);
  }
  const [crossX, crossY] = toPixel([1, 0]);
  parts.push(`<path class="cross" d="M${crossX - 8} ${crossY}h16M${crossX} ${crossY - 8}v16"/>`);
  return parts.join("");
}

function ellipse([x, y], [xx, xy, yy]) {
  const width = Math.sqrt(xx);
  const slope = width ? xy / width : 0;
  const height = Math.sqrt(Math.max(yy - slope ** 2, 0));
  return linePath(range(0, 354, 6).map(degrees).map((angle) => [
    x + UNCERTAINTY_SCALE * width * Math.cos(angle),
    y + UNCERTAINTY_SCALE * (slope * Math.cos(angle) + height * Math.sin(angle)),
  ]));
}

function marker(category, x, y) {
  if (category === "baseline") return `<path class="marker" d="M${x} ${y - 7.5}l7 12.5h-14Z"/>`;
  if (category === "members") return `<circle class="ring-edge" cx="${x}" cy="${y}" r="6"/><circle class="ring" cx="${x}" cy="${y}" r="6"/>`;
  return `<circle class="marker" cx="${x}" cy="${y}" r="6.5"/>`;
}

const textMeasure = document.createElement("canvas").getContext("2d");
function nameWidth(label) {
  textMeasure.font = `600 13px ${getComputedStyle(diagram).fontFamily}`;
  return Math.ceil(textMeasure.measureText(label).width) + 1;
}

// A name is written where it is whole and hides no other text and no marker.
// Of the markers that overlap, only the one on top has a name. The last point is on top and takes its place first.
function names(points) {
  const taken = [...points.map(({ pixel }) => pixel), ...gridLabelPixels].map(([x, y]) => [x - 8, y - 8, x + 8, y + 8]);
  return points.toReversed().map(({ challenger, label, pixel: [x, y] }, index, onTop) => {
    if (onTop.slice(0, index).some(({ pixel }) => Math.hypot(pixel[0] - x, pixel[1] - y) < 10)) return "";
    const width = nameWidth(label);
    const free = [[x + 12, y], [x - 12 - width, y], [x - width / 2, y - 18], [x - width / 2, y + 18]].find(([start, middle]) =>
      start >= 0 && start + width <= size && middle >= 8 && middle <= size - 8
      && taken.every(([x1, y1, x2, y2]) => start > x2 || start + width < x1 || middle - 8 > y2 || middle + 8 < y1)
    );
    if (!free) return "";
    taken.push([free[0], free[1] - 8, free[0] + width, free[1] + 8]);
    return `<text class="name" data-challenger="${challenger}" x="${free[0]}" y="${free[1]}">${label}</text>`;
  }).join("");
}

// The members share the observations of their mean, so their average is straight above it.
function averageMember(members) {
  const mean = (values) => values.reduce((sum, value) => sum + value, 0) / members.length;
  const standard_deviation_ratio = Math.sqrt(mean(members.map(([, ratio]) => ratio ** 2)));
  return { standard_deviation_ratio, correlation: mean(members.map(([correlation, ratio]) => correlation * ratio)) / standard_deviation_ratio, members };
}

function currentPoints() {
  const shown = challengers.flatMap(({ name, label, category, positions }) => {
    const taylor = positions[`${variableSelect.value}|${leadDayInput.value}`];
    if (!taylor) return [];
    const { members = [], ...mean } = taylor;
    const ensemble = members.length
      ? [{ name: `${name} members`, challenger: name, label: `${label} members`, title: `${label}, average of ${members.length} members`, category: "members", taylor: averageMember(members) }]
      : [];
    return [{ name, challenger: name, label, title: label, category, taylor: mean, hasMembers: members.length > 0 }, ...ensemble];
  }).filter(({ taylor }) => taylor.correlation >= 0).map((point) => {
    const position = around(0, point.taylor.standard_deviation_ratio, Math.acos(point.taylor.correlation));
    return { ...point, position, pixel: toPixel(position) };
  });
  // The last one is on top.
  return shown.sort((one, other) => (one.category === "members") - (other.category === "members"));
}

function render() {
  if (!size) return;
  keepInside();
  shownPoints = currentPoints();
  const ellipses = shownPoints.map(({ name, position, taylor }) =>
    taylor.uncertainty ? `<path class="uncertainty" data-challenger="${name}" d="${ellipse(position, taylor.uncertainty)}Z"/>` : ""
  );
  const markers = shownPoints.map(({ challenger, category, pixel }) => `<g data-challenger="${challenger}">${marker(category, ...pixel)}</g>`);
  diagram.innerHTML = `<g class="grid">${grid()}</g>${ellipses.join("")}${markers.join("")}${names(shownPoints)}`;
  diagram.classList.toggle("zoomed", zoom > 1);
  zoomOutButton.disabled = zoom === 1;
  zoomInButton.disabled = zoom === LARGEST_ZOOM;
  document.getElementById("lead-day-value").textContent = leadDayInput.value;
  legend.querySelectorAll("button").forEach((button) => {
    button.disabled = !shownPoints.some(({ name }) => name === button.dataset.challenger);
  });
  document.querySelectorAll(".for-ensembles").forEach((element) => {
    element.hidden = !shownPoints.some(({ category }) => category === "members");
  });
  highlight(highlighted);
}

function highlight(name) {
  const point = shownPoints.find((shown) => shown.name === name);
  highlighted = point ? name : null;
  document.querySelectorAll(".taylor-card [data-challenger]").forEach((element) => {
    element.classList.toggle("faded", Boolean(point) && element.dataset.challenger !== point.challenger);
  });
  tooltip.hidden = !point;
  if (!point) return;
  const { correlation, standard_deviation_ratio: ratio } = point.taylor;
  const centredRmsd = Math.sqrt(1 + ratio ** 2 - 2 * ratio * correlation);
  const extent = (values) => `${Math.min(...values).toFixed(3)} to ${Math.max(...values).toFixed(3)}`;
  const [rmsd, note] = point.taylor.members
    ? ["", `Range: correlation ${extent(point.taylor.members.map(([value]) => value))}, amplitude ${extent(point.taylor.members.map(([, value]) => value))}`]
    : [`<dt>RMSD without bias</dt><dd>${centredRmsd.toFixed(2)}</dd>`, "Amplitude and RMSD: observed amplitude = 1"];
  tooltip.innerHTML = `<strong>${point.title}</strong><dl><dt>Correlation</dt><dd>${correlation.toFixed(2)}</dd>
    <dt>Amplitude</dt><dd>${ratio.toFixed(2)}</dd>${rmsd}</dl>
    <p>${note}</p>`;
  const [x, y] = point.pixel;
  // The numbers never cover the zoom buttons.
  const zoomButtons = zoomInButton.parentElement;
  // The members are above their mean, so its numbers are below it.
  const fitsAbove = !point.hasMembers && y > tooltip.offsetHeight + 34 && tooltip.offsetWidth < zoomButtons.offsetLeft - 8;
  const top = fitsAbove ? y - tooltip.offsetHeight - 34 : y + 34;
  const right = top < zoomButtons.offsetTop + zoomButtons.offsetHeight + 8 ? zoomButtons.offsetLeft - 8 : size;
  tooltip.style.left = `${Math.max(Math.min(x - tooltip.offsetWidth / 2, right - tooltip.offsetWidth), 0)}px`;
  tooltip.style.top = `${top}px`;
}

function eventPixel(event) {
  const box = diagram.getBoundingClientRect();
  return [event.clientX - box.left, event.clientY - box.top];
}

function nearestPoint([x, y], furthest) {
  const distance = ({ pixel }) => Math.hypot(pixel[0] - x, pixel[1] - y);
  return shownPoints.filter((point) => distance(point) < furthest).sort((one, other) => distance(one) - distance(other))[0];
}

const highlightNearest = (event) => highlight(nearestPoint(eventPixel(event), 22)?.name);

// The model closest to the middle stays in its place, so that a button never leads to an empty diagram.
function zoomWithButton(factor) {
  const middle = [size / 2, size / 2];
  zoomAround(nearestPoint(middle, size / 2)?.pixel || middle, factor);
}

function centreAndSpread() {
  const [first, second = first] = [...pointers.values()];
  return [[(first[0] + second[0]) / 2, (first[1] + second[1]) / 2], Math.hypot(first[0] - second[0], first[1] - second[1]) || 1];
}

diagram.addEventListener("pointerdown", (event) => {
  diagram.setPointerCapture(event.pointerId);
  pointers.set(event.pointerId, eventPixel(event));
  highlightNearest(event);
});
diagram.addEventListener("pointermove", (event) => {
  if (!pointers.has(event.pointerId)) {
    highlightNearest(event);
    return;
  }
  const [centreBefore, spreadBefore] = centreAndSpread();
  pointers.set(event.pointerId, eventPixel(event));
  const [centre, spread] = centreAndSpread();
  left -= (centre[0] - centreBefore[0]) / pixelsPerRatio();
  bottom += (centre[1] - centreBefore[1]) / pixelsPerRatio();
  zoomAround(centre, spread / spreadBefore);
});
for (const type of ["pointerup", "pointercancel"]) diagram.addEventListener(type, (event) => pointers.delete(event.pointerId));
diagram.addEventListener("pointerleave", (event) => {
  if (event.pointerType === "mouse") highlight(null);
});
// One finger moves the page while the whole diagram is shown, two fingers always zoom.
diagram.addEventListener("touchmove", (event) => {
  if (event.touches.length > 1 && event.cancelable) event.preventDefault();
}, { passive: false });
diagram.addEventListener("wheel", (event) => {
  if (zoom === 1 && event.deltaY > 0) return;
  event.preventDefault();
  zoomAround(eventPixel(event), Math.exp(-event.deltaY / 400));
}, { passive: false });
zoomInButton.addEventListener("click", () => zoomWithButton(1.5));
zoomOutButton.addEventListener("click", () => zoomWithButton(1 / 1.5));

const depthText = (depth) => depth.toLowerCase().replace("-", " to ").replace(/(\d)m$/, "$1 m");
variableSelect.innerHTML = Object.entries(depthsByVariable).map(([variable, depths]) => {
  const [title] = SCORE_CARDS[variable];
  return `<optgroup label="${title}">${depths.map((depth) => `<option value="${variable}|${depth}">${title}, ${depthText(depth)}</option>`).join("")}</optgroup>`;
}).join("");
const swatch = (content) => `<svg viewBox="-10 -10 20 20" aria-hidden="true">${content}</svg>`;
const membersText = (positions) => {
  const count = Math.max(0, ...Object.values(positions).map(({ members = [] }) => members.length));
  return count ? `, ${count} members` : "";
};
legend.innerHTML = challengers.map(({ name, label, category, positions }) =>
  `<button type="button" data-challenger="${name}">${swatch(marker(category, 0, 0))}${label}${membersText(positions)}</button>`
).join("") + `${challengers.length ? "" : "<p>No numbers for this version yet.</p>"}<hr><span>${swatch('<path class="cross" d="M-8 0h16M0 -8v16"/>')}Observations</span>
  <span>${swatch('<ellipse class="uncertainty" rx="9" ry="6"/>')}95 % uncertainty</span>
  <span>${swatch('<path class="rmsd" d="M-9 2A12 12 0 0 1 9 2"/>')}RMSD without bias</span>
  <span>${swatch('<path class="matched-amplitude" d="M-8 4A8 8 0 0 1 8 4"/>')}Amplitude matches correlation</span>
  <span class="for-ensembles" hidden>${swatch(marker("members", 0, 0))}Average member</span>`;
legend.querySelectorAll("button").forEach((button) => {
  for (const type of ["pointerenter", "focus", "click"]) button.addEventListener(type, () => highlight(button.dataset.challenger));
  for (const type of ["pointerleave", "blur"]) button.addEventListener(type, () => highlight(null));
});
const cardId = () => SCORE_CARDS[variableSelect.value.split("|")[0]][1];
const askedOption = [...variableSelect.options].find(({ value }) => `#${SCORE_CARDS[value.split("|")[0]][1]}` === location.hash);
if (askedOption) askedOption.selected = true;
const linkToScores = () => { document.getElementById("taylor-scores").href = `../index.html#${cardId()}`; };
linkToScores();
variableSelect.addEventListener("change", () => {
  history.replaceState(null, "", `#${cardId()}`);
  linkToScores();
  render();
});
leadDayInput.addEventListener("input", render);
new ResizeObserver(() => {
  size = diagram.clientWidth;
  render();
}).observe(diagram);
// The names are measured again with the font of the page.
document.fonts.ready.then(render);
