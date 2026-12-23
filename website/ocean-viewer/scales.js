// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Colour scales of the maps, and the size of their points. The ends are fixed for each variable, so two maps can always be compared.
// Only the forecasts of an area have ends of their own.

const COLOR_COUNT = 256;
// Degrees per pixel: below the first all the points come back, above the second they shrink, down to `far` of their width at the third.
const POINTS_AT = { close: 0.025, middle: 0.06, world: 0.3, far: 0.45, spread: 1.7 };
const CLOSER_LIMIT = 0.3;

// Stops go from the smallest to the largest value. The first model of the closer map has the first colours.
const STOPS = {
  light: {
    // Both sides have the same lightness, so no model looks better by its colour.
    closerFirst: ["#1c639b", "#8dc3e7"],
    closerSecond: ["#eeaa73", "#9d3d01"],
    lowHigh: ["#134b8a", "#5b95cc", "#efefef", "#e0776a", "#97181f"],
    size: ["#ece2f6", "#a98bd0", "#4a1d86"],
    height: ["#22285c", "#3b5fa0", "#5f9fc4", "#a9d3d6", "#f2f3dc"],
    warmth: ["#10264f", "#4b3b8f", "#9c4a80", "#e0694f", "#f7ab3d", "#f5f08a"],
    salt: ["#2a1a6b", "#1f5a8e", "#36907f", "#83bd6b", "#f3ee9a"],
  },
  dark: {
    closerFirst: ["#98d5ff", "#4191d0"],
    closerSecond: ["#cd6e26", "#febd7c"],
    lowHigh: ["#9ccbff", "#4b86c4", "#383838", "#c65f55", "#ffb1a6"],
    size: ["#3b3052", "#8460b4", "#ecdcff"],
  },
};
export const LAND_COLORS = { light: "#d9dbd6", dark: "#3a414a" };
/** The cells of a map without a forecast, most of them at the coast. */
export const EMPTY_COLORS = { light: "#a3aaaf", dark: "#6f7882" };
/** The sea without anything on it, the --map of style.css. */
export const SEA_COLORS = { light: "#dbe4ea", dark: "#232a32" };
const TINT_PAPERS = { light: "#ffffff", dark: "#232a32" };
const TINT_SHARE = 0.28;
const FEW_DOTS = "#8b9298";
// The distance of the dots in pixels of the page. The legend has the same ones in style.css.
const DOT_STEP = 7;
/** Colours of the first and of the second model, those of the marks in style.css. */
const MODEL_COLORS = { light: ["#257de0", "#f47230"], dark: ["#338ced", "#e76624"] };

function channels(hex) {
  return [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16));
}

/** The width and the distance of the points at a zoom, as parts of their usual ones: small and few when the world is on the screen. */
export function pointsAt(degrees) {
  const { close, middle, world, far, spread } = POINTS_AT;
  const away = Math.min(1, Math.max(0, (degrees - middle) / (world - middle)));
  return { width: 1 - (1 - far) * away, spacing: Math.min(1, degrees / close) * (1 + (spread - 1) * away) };
}

/** The light tints of the colours of the two models, as pixels: the sign of a difference that is not certain. The same as in style.css. */
export const modelTints = (theme) => MODEL_COLORS[theme].map((color) => mixedColor(pixelColor(color), pixelColor(TINT_PAPERS[theme]), TINT_SHARE));

const mixedColor = (color, paper, share) => [0, 8, 16].reduce((mixed, shift) =>
  (mixed | (Math.round(share * ((color >>> shift) & 255) + (1 - share) * ((paper >>> shift) & 255)) << shift)) >>> 0, (255 << 24) >>> 0);

/** Colour as the 32-bit number of a canvas pixel. */
export function pixelColor(hex) {
  const [red, green, blue] = channels(hex);
  return ((255 << 24) | (blue << 16) | (green << 8) | red) >>> 0;
}

/** What stands under the cells with few observations: dots that keep their size at every zoom and move with the map. */
export function fewPattern(context, ratio, left, top) {
  const side = Math.round(DOT_STEP * ratio);
  const canvas = Object.assign(document.createElement("canvas"), { width: side, height: side });
  const dot = canvas.getContext("2d");
  dot.fillStyle = FEW_DOTS;
  dot.arc(side / 2, side / 2, 1.1 * ratio, 0, 2 * Math.PI);
  dot.fill();
  const pattern = context.createPattern(canvas, "repeat");
  pattern.setTransform(new DOMMatrix([1, 0, 0, 1, left, top]));
  return pattern;
}

/** Canvas with one pixel for each cell, in the colour of `colorOfCell(number, row, column)`. The first row of cells is the southern one, as in the files. */
export function imageOf(rows, columns, colorOfCell) {
  const canvas = Object.assign(document.createElement("canvas"), { width: columns, height: rows });
  const context = canvas.getContext("2d");
  const image = context.createImageData(columns, rows);
  const pixels = new Uint32Array(image.data.buffer);
  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) pixels[(rows - 1 - row) * columns + column] = colorOfCell(row * columns + column, row, column);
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

function scale(minimum, maximum, parts) {
  const colorAt = (position) => mixed(parts[Math.min(parts.length - 1, Math.floor(position * parts.length))], (position * parts.length) % 1);
  const table = Uint32Array.from({ length: COLOR_COUNT }, (_, index) => pixelColor(colorAt((index + 0.5) / COLOR_COUNT)));
  return {
    minimum,
    maximum,
    endColors: [parts[0][0], parts.at(-1).at(-1)],
    // Transparent when there is no value.
    colorOf: (value) => {
      if (Number.isNaN(value)) return 0;
      const position = Math.floor(((value - minimum) / (maximum - minimum)) * COLOR_COUNT);
      return table[Math.max(0, Math.min(COLOR_COUNT - 1, position))];
    },
    gradient: `linear-gradient(to right, ${parts.map((stops) => stops.join(", ")).join(", ")})`,
  };
}

/**
 * Scale of one kind of map: closer, size or direction of the errors, or field. All but the first go from `ends[0]` to `ends[1]`.
 * Only the models are blue and orange.
 */
export function scaleOf(kind, variable, theme, ends = variable.field) {
  const stops = { ...STOPS.light, ...STOPS[theme] };
  const scales = {
    closer: () => ({
      ...scale(-CLOSER_LIMIT, CLOSER_LIMIT, [stops.closerFirst, stops.closerSecond]),
      gradient: `linear-gradient(to right, ${stops.closerFirst.join(", ")} 50%, ${stops.closerSecond[0]} 50%, ${stops.closerSecond[1]})`,
    }),
    size: () => scale(...ends, [stops.size]),
    direction: () => scale(...ends, [stops.lowHigh]),
    field: () => scale(...ends, [variable.fieldColors === "signed" ? stops.lowHigh : stops[variable.fieldColors]]),
  };
  return scales[kind]();
}
