// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Links between the score table and the viewer, in both directions.

import { loadCatalog } from "./data.js";
import { addressOf, validState } from "./state.js";
import { VARIABLES } from "./variables.js";

const SCORE_TABLE = "../index.html";
const SECTION = "comparison-to-observations";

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

const DAYS_ALWAYS_IN_THE_TABLE = [1, 3, 5, 7, 10];

// The options of the score table as the visitor left them, without those that would hide the cell. Null when the visitor comes from elsewhere.
function optionsLeft(cameFrom, model, { layer, lead }) {
  const { pathname, searchParams: options } = cameFrom ? new URL(cameFrom) : {};
  if (!/^\/(index\.html)?$/.test(pathname)) return null;
  const shows = (name, value) => (options.get(name) ?? value).toLowerCase().split(",").includes(value);
  const hidden = ["version", "region", "track"].concat(shows("models", model) ? [] : "models", shows("depths", layer) ? [] : "depths");
  hidden.forEach((name) => options.delete(name));
  if (!DAYS_ALWAYS_IN_THE_TABLE.includes(Number(lead))) options.set("lead_days", "all");
  return options;
}

/** Address of the cell of the score table that holds this error of `model`. Empty when no cell holds it. */
export function cellAddress(context, model, error, cameFrom = globalThis.document?.referrer) {
  if (!publishedScore(context, model, error)) return "";
  const { state, variable } = context;
  const other = model === state.a ? state.b : state.a;
  const baseline = model.endsWith("_persistence") ? model : other;
  const asked = optionsLeft(cameFrom, model, state) ?? new URLSearchParams({ lead_days: "all", baseline });
  asked.set("cell", [model, state.layer, variable.name, state.lead].join());
  return `${SCORE_TABLE}?${asked}#${SECTION}`;
}

export async function loadScoreAddresses() {
  const catalog = await loadCatalog();
  return (score) => scoreAddress(catalog, score);
}
