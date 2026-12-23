// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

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
