// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Colour scales of the maps. The ends are fixed for each variable, so two maps can always be compared.

const COLOR_COUNT = 256;
export const CLOSER_LIMIT = 0.3;

// Stops go from the smallest to the largest value. The first model of the closer map has the first colours.
const STOPS = {
  light: {
    closerFirst: ["#005288", "#86bbdf"],
    closerSecond: ["#f6b27a", "#b84800"],
    amount: ["#e2f1f0", "#8fc9c6", "#3f9896", "#0c6467", "#063b40"],
    lowHigh: ["#134b8a", "#5b95cc", "#efefef", "#e0776a", "#97181f"],
    height: ["#22285c", "#3b5fa0", "#5f9fc4", "#a9d3d6", "#f2f3dc"],
    warmth: ["#10264f", "#4b3b8f", "#9c4a80", "#e0694f", "#f7ab3d", "#f5f08a"],
    salt: ["#2a1a6b", "#1f5a8e", "#36907f", "#83bd6b", "#f3ee9a"],
  },
  dark: {
    closerFirst: ["#96d4ff", "#3f8fce"],
    closerSecond: ["#cf7029", "#ffbe7d"],
    amount: ["#1f4346", "#2b6d70", "#409d9d", "#74cdc9", "#cdf7f2"],
    lowHigh: ["#9ccbff", "#4b86c4", "#383838", "#c65f55", "#ffb1a6"],
  },
};
export const UNCERTAIN = { light: "#fbf7ee", dark: "#555c67" };

function channels(hex) {
  return [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16));
}

/** Colour as the 32-bit number of a canvas pixel. */
export function pixelColor(hex) {
  const [red, green, blue] = channels(hex);
  return ((255 << 24) | (blue << 16) | (green << 8) | red) >>> 0;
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
    // Transparent when there is no value.
    colorOf: (value) => {
      if (Number.isNaN(value)) return 0;
      const position = Math.floor(((value - minimum) / (maximum - minimum)) * COLOR_COUNT);
      return table[Math.max(0, Math.min(COLOR_COUNT - 1, position))];
    },
    gradient: `linear-gradient(to right, ${parts.map((stops) => stops.join(", ")).join(", ")})`,
  };
}

/** Scale of one kind of map: closer, error, bias, points or field. */
export function scaleOf(kind, variable, theme) {
  const stops = { ...STOPS.light, ...STOPS[theme] };
  const signed = (limit, colors) => scale(-limit, limit, [colors]);
  const scales = {
    closer: () => ({
      ...scale(-CLOSER_LIMIT, CLOSER_LIMIT, [stops.closerFirst, stops.closerSecond]),
      gradient: `linear-gradient(to right, ${stops.closerFirst.join(", ")} 50%, ${stops.closerSecond[0]} 50%, ${stops.closerSecond[1]})`,
    }),
    error: () => scale(0, variable.error, [stops.amount]),
    bias: () => signed(variable.bias, stops.lowHigh),
    points: () => signed(variable.gap, stops.lowHigh),
    field: () => scale(...variable.field, [variable.fieldColors === "signed" ? stops.lowHigh : stops[variable.fieldColors]]),
  };
  return scales[kind]();
}
