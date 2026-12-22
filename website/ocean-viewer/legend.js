// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

import { tickDigits, ticks } from "./charts.js";

// About five values stand under the colours.
const MOST_STEPS = 6;

/**
 * The legend of a map: the colours of a `scale` of scales.js with round values below, written by `textOf`, and the marks of the map,
 * `[kind, text, color]`. `isBeyond` says for each end whether there are values beyond it, which gives it a tip.
 */
export function legendOf({ title, scale: { minimum, maximum, gradient, endColors }, isBeyond = [true, true], textOf, marks }) {
  const levels = ticks(minimum, maximum, MOST_STEPS);
  const text = textOf || ((level) => level.toFixed(tickDigits(levels)));
  const tip = (end) => `<i style="background: ${isBeyond[end] ? endColors[end] : "none"}"></i>`;
  const values = levels.filter((level) => level >= minimum && level <= maximum)
    .map((level) => `<span style="left: ${(100 * (level - minimum)) / (maximum - minimum)}%">${text(level)}</span>`);
  return `<div class="colors">
      <div class="title">${title}</div>
      <div class="ramp">${tip(0)}<i style="background: ${gradient}"></i>${tip(1)}</div>
      <div class="values">${values.join("")}</div>
    </div>
    <div class="marks">${marks.map(([kind, name, color]) => `<span><i class="${kind}"${color ? ` style="background: ${color}"` : ""}></i>${name}</span>`).join("")}</div>`;
}
