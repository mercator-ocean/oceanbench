// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Links between the score table and the viewer, in both directions.

import { loadCatalog } from "./data.js";
import { addressOf, validState } from "./state.js";
import { VARIABLES } from "./variables.js";

const SCORE_TABLE = "../index.html";
const SECTION = "comparison-to-observations";
// This model is only in the viewer.
const NOT_IN_THE_TABLE = "nextgen_n2";

// The scores and the match-ups add up numbers of another precision. The same limit as in score_check.py.
const ROUNDING = 0.00005;

/** Address of the view that shows this score. Empty when the viewer does not have it, or has another value. */
export function scoreAddress(catalog, { region, model, baseline, standardName, depth, leadDay, value }) {
  if (region !== catalog.region) return "";
  const layer = depth.toLowerCase();
  const scores = catalog.layers[standardName]?.[layer];
  const published = scores?.published[model]?.[scores.lead_days.indexOf(Number(leadDay))];
  if (!published || Math.abs(published.error - value) > ROUNDING) return "";
  const variable = Object.keys(VARIABLES).find((name) => VARIABLES[name].name === standardName);
  return `viewer/${addressOf(validState({ view: "errors", area: "whole-ocean", variable, layer, lead: leadDay, a: model, b: baseline }, catalog))}`;
}

// An error of the page further from the published one is another number.
const SAME_ERROR = 0.002;

// The score of the whole ocean over the whole year in the catalog. Null for another choice, or when `error` is another number.
function publishedScore({ state, variable, catalog, period: [first, last] }, model, error) {
  const scores = catalog.layers[variable.name]?.[state.layer];
  const published = scores?.published[model]?.[scores.lead_days.indexOf(Number(state.lead))];
  const isWholeYear = first === 0 && last === catalog.start_dates.length - 1;
  return published && isWholeYear && state.area === "whole-ocean" && Math.abs(published.error - error) <= SAME_ERROR ? published : null;
}

/** The scores with the errors of the catalog where it has them. The sums in the files are rounded, the errors of the catalog are not. */
export const withPublishedErrors = (context, scores) => scores && {
  ...scores, models: scores.models.map((model) => ({ ...model, error: publishedScore(context, model.name, model.error)?.error ?? model.error })),
};

/** Address of the cell of the score table that holds this error of `model`. Empty when no cell holds it. */
export function cellAddress(context, model, error) {
  if (model === NOT_IN_THE_TABLE || !publishedScore(context, model, error)) return "";
  const { state, variable } = context;
  const other = model === state.a ? state.b : state.a;
  const baseline = model.endsWith("_persistence") || other === NOT_IN_THE_TABLE ? model : other;
  const asked = new URLSearchParams({ lead_days: "all", baseline, cell: [model, state.layer, variable.name, state.lead].join() });
  return `${SCORE_TABLE}?${asked}#${SECTION}`;
}

export async function loadScoreAddresses() {
  const catalog = await loadCatalog();
  return (score) => scoreAddress(catalog, score);
}
