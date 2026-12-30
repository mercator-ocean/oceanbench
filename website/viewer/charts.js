// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

/** The line through the values, with gaps where one is missing. `x` and `y` give the pixels of an index and a value. */
export const linePath = (values, x, y) => values.reduce((drawn, value, index) => (Number.isFinite(value)
  ? `${drawn}${Number.isFinite(values[index - 1]) ? "L" : "M"}${x(index).toFixed(1)},${y(value).toFixed(1)}h0` : drawn), "");

/** The text of one of the levels of an axis, with the digits they need. A `factor` brings them to the unit shown. */
export function tickText(level, [first, second], factor = 1) {
  const digits = Math.max(0, -Math.floor(Math.log10((second - first) * factor) + 1e-9));
  return (level * factor).toFixed(digits);
}

/** Round numbers that cover the values, at most `count` steps apart. */
export function ticks(minimum, maximum, count = 4) {
  const rough = (maximum - minimum) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 4, 5, 10].find((factor) => factor * power >= rough) * power;
  const first = Math.floor(minimum / step);
  return Array.from({ length: Math.ceil(maximum / step) - first + 1 }, (_, index) => (first + index) * step);
}
