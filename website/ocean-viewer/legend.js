// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

import { tickDigits, ticks } from "./charts.js";
import { GLOSSES } from "./texts.js";

// About five values stand under the colours.
const MOST_STEPS = 6;
// On a narrow page, every second one of longer values is left out.
const MOST_LETTERS = 16;

/**
 * The legend of a map: the colours of a `scale` of scales.js with round values below, written by `textOf`, and the marks of the map,
 * `[kind, text, color]`. `below` stands under the values. `isBeyond` says for each end whether there are values beyond it, which gives it a tip.
 */
export function legendOf({ title, scale: { minimum, maximum, gradient, endColors }, isBeyond = [true, true], textOf, marks, choices = "", below = "" }) {
  const levels = ticks(minimum, maximum, MOST_STEPS);
  const text = textOf || ((level) => level.toFixed(tickDigits(levels)));
  const tip = (end) => `<i style="background: ${isBeyond[end] ? endColors[end] : "none"}"></i>`;
  const shown = levels.filter((level) => level >= minimum && level <= maximum);
  const isLong = shown.map(text).join("").length > MOST_LETTERS;
  const values = shown.map((level) => `<span style="left: ${(100 * (level - minimum)) / (maximum - minimum)}%">${text(level)}</span>`);
  return `${choices}<div class="colors">
      <div class="title">${title}</div>
      <div class="ramp">${tip(0)}<i style="background: ${gradient}"></i>${tip(1)}</div>
      <div class="values${isLong ? " long" : ""}">${values.join("")}</div>${below}
    </div>
    <div class="marks">${marks.map(([kind, name, color]) => `<span${GLOSSES[name] ? ` title="${GLOSSES[name]}"` : ""}><i class="${kind}"${color ? ` style="background-color: ${color}"` : ""}></i>${name}</span>`).join("")}</div>`;
}
