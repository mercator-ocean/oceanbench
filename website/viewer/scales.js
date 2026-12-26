// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Colour scales of the maps, and the size of their points. The ends are fixed for each variable, so two maps can always be compared.
// Only the forecasts of an area have ends of their own.

const COLOR_COUNT = 256;
// Degrees per pixel: above the first the points shrink, down to `far` of their width at the second.
const POINTS_AT = { middle: 0.06, world: 0.3, far: 0.36 };
// Smaller points than this part of their usual width have no ring.
const RING_FROM = 0.7;

// Stops go from the smallest to the largest value.
const STOPS = {
  light: {
    lowHigh: ["#134b8a", "#5b95cc", "#d9d9da", "#e0776a", "#97181f"],
    // From the first to the second model, at each step with the same lightness for both, so none looks better by its colour.
    closer: ["#226ac3", "#76acf4", "#e6e6e4", "#e69261", "#a94e03"],
    // From almost nothing to the strongest, with even steps of lightness.
    size: ["#faf7ff", "#d7c2fa", "#b48fea", "#9160ce", "#6c35a7", "#460e77", "#21003f"],
    height: ["#22285c", "#3b5fa0", "#5f9fc4", "#a9d3d6", "#f2f3dc"],
    warmth: ["#10264f", "#4b3b8f", "#9c4a80", "#e0694f", "#f7ab3d", "#f5f08a"],
    salt: ["#2a1a6b", "#1f5a8e", "#36907f", "#83bd6b", "#f3ee9a"],
  },
  dark: {
    lowHigh: ["#9ccbff", "#4b86c4", "#45484c", "#c65f55", "#ffb1a6"],
    closer: ["#7cb4fe", "#406aa2", "#343a40", "#965630", "#f5965e"],
    size: ["#21003f", "#460d76", "#6b34a6", "#8f5ecd", "#b38ce9", "#d5bff9", "#f6f4fb"],
  },
};
export const LAND_COLORS = { light: "#b7bab7", dark: "#434a52" };
/** The cells of a map without a forecast, most of them at the coast. */
export const EMPTY_COLORS = { light: "#737b81", dark: "#7d8690" };
/** The sea without anything on it, the --map of style.css. */
export const SEA_COLORS = { light: "#f7f9fb", dark: "#12171d" };
/** The sea without measurements beside the sizes of the errors, where a size of 0 looks like the sea above. */
export const UNMEASURED_COLORS = { light: "#dce1e5", dark: "#2a3037" };
const FEW_DOTS = "#7b838a";
// The distance of the dots in pixels of the page. The legend has the same ones in style.css.
const DOT_STEP = 7;

function channels(hex) {
  return [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16));
}

/** The size of the points at a zoom, as a part of their usual one, small and without a ring when the world is on the screen. */
export function pointsAt(degrees) {
  const { middle, world, far } = POINTS_AT;
  const away = Math.min(1, Math.max(0, (degrees - middle) / (world - middle)));
  const size = 1 - (1 - far) * away;
  return { size, hasRing: size > RING_FROM };
}

/** Colour as the 32-bit number of a canvas pixel. */
export function pixelColor(hex) {
  const [red, green, blue] = channels(hex);
  return ((255 << 24) | (blue << 16) | (green << 8) | red) >>> 0;
}

/** What stands under the cells with few observations, on the colour `sea`: dots that keep their size at every zoom and move with the map. */
export const fewPattern = (sea) => (context, ratio, left, top) => {
  const side = Math.round(DOT_STEP * ratio);
  const canvas = Object.assign(document.createElement("canvas"), { width: side, height: side });
  const dot = canvas.getContext("2d");
  dot.fillStyle = sea;
  dot.fillRect(0, 0, side, side);
  dot.fillStyle = FEW_DOTS;
  dot.arc(side / 2, side / 2, 1.1 * ratio, 0, 2 * Math.PI);
  dot.fill();
  const pattern = context.createPattern(canvas, "repeat");
  pattern.setTransform(new DOMMatrix([1, 0, 0, 1, left, top]));
  return pattern;
};

/** Canvas with one pixel for each cell, in the colour of `colorOfCell(number, row, column)`. The first row of cells is the southern one, as in the files. */
export function imageOf(...given) {
  const parts = imageParts(...given);
  for (;;) {
    const { done, value } = parts.next();
    if (done) return value;
  }
}

/** The same canvas, made row by row. */
export function* imageParts(rows, columns, colorOfCell) {
  const canvas = Object.assign(document.createElement("canvas"), { width: columns, height: rows });
  const context = canvas.getContext("2d");
  const image = context.createImageData(columns, rows);
  const pixels = new Uint32Array(image.data.buffer);
  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) pixels[(rows - 1 - row) * columns + column] = colorOfCell(row * columns + column, row, column);
    yield;
  }
  context.putImageData(image, 0, 0);
  return canvas;
}

function mixed(stops, position) {
  const place = position * (stops.length - 1);
  const first = Math.min(Math.floor(place), stops.length - 2);
  const [low, high] = [channels(stops[first]), channels(stops[first + 1])];
  const values = low.map((value, index) => Math.round(value + (high[index] - value) * (place - first)));
  return `#${values.map((value) => value.toString(16).padStart(2, "0")).join("")}`;
}

function scale(minimum, maximum, stops) {
  const table = Uint32Array.from({ length: COLOR_COUNT }, (_, index) => pixelColor(mixed(stops, (index + 0.5) / COLOR_COUNT)));
  return {
    minimum,
    maximum,
    endColors: [stops[0], stops.at(-1)],
    // Transparent when there is no value.
    colorOf: (value) => {
      if (Number.isNaN(value)) return 0;
      const position = Math.floor(((value - minimum) / (maximum - minimum)) * COLOR_COUNT);
      return table[Math.max(0, Math.min(COLOR_COUNT - 1, position))];
    },
    gradient: `linear-gradient(to right, ${stops.join(", ")})`,
  };
}

/** Scale of one kind of map: size or direction of the errors, closer model, or field, from `ends[0]` to `ends[1]`. Only the models are blue and orange. */
export function scaleOf(kind, variable, theme, ends = variable.field) {
  const stops = { ...STOPS.light, ...STOPS[theme] };
  const scales = {
    size: () => scale(...ends, stops.size),
    direction: () => scale(...ends, stops.lowHigh),
    closer: () => scale(-1, 1, stops.closer),
    field: () => scale(...ends, variable.fieldColors === "signed" ? stops.lowHigh : stops[variable.fieldColors]),
  };
  return scales[kind]();
}
