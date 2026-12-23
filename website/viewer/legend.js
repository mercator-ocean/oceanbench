// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

import { tickDigits, ticks } from "./charts.js";
import { GLOSSES } from "./texts.js";

// About five values stand under the colours.
const MOST_STEPS = 6;
// On a narrow page, every second one of longer values is left out.
const MOST_LETTERS = 16;

// The colours of a `scale` of scales.js with round values below. `isBeyond` says for each end whether there are values beyond it, which gives it a tip.
function rampOf({ title, scale: { minimum, maximum, gradient, endColors }, isBeyond = [true, true] }) {
  const levels = ticks(minimum, maximum, MOST_STEPS);
  const text = (level) => level.toFixed(tickDigits(levels));
  const tip = (end) => `<i style="background: ${isBeyond[end] ? endColors[end] : "none"}"></i>`;
  const shown = levels.filter((level) => level >= minimum && level <= maximum);
  const isLong = shown.map(text).join("").length > MOST_LETTERS;
  const values = shown.map((level) => `<span style="left: ${(100 * (level - minimum)) / (maximum - minimum)}%">${text(level)}</span>`);
  return `<div class="colors">
      <div class="title">${title}</div>
      <div class="ramp">${tip(0)}<i style="background: ${gradient}"></i>${tip(1)}</div>
      <div class="values${isLong ? " long" : ""}">${values.join("")}</div>
    </div>`;
}

// The two colours of each model, `[name, certain, not certain]`.
const pairsOf = (pairs) => `<table class="pairs"><thead><tr><th>certain</th><th>not certain</th><td></td></tr></thead><tbody>${pairs.map(([name, certain, unsure]) =>
  `<tr><td><i class="certain" style="background: ${certain}"></i></td><td><i style="background: ${unsure}"></i></td><th>${name} closer</th></tr>`).join("")}</tbody></table>`;

/** The legend of a map: its colours, as a `scale` with values or as `pairs` for the two models, and its marks, `[kind, text, color]`. */
export function legendOf({ pairs, marks, choices = "", ...colors }) {
  return `${choices}${pairs ? pairsOf(pairs) : rampOf(colors)}
    <div class="marks">${marks.map(([kind, name, color]) => `<span${GLOSSES[name] ? ` title="${GLOSSES[name]}"` : ""}><i class="${kind}"${color ? ` style="background-color: ${color}"` : ""}></i>${name}</span>`).join("")}</div>`;
}
