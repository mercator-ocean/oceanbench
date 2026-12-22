// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Links from the score table to the viewer.

import { loadCatalog } from "./data.js";
import { addressOf, validState } from "./state.js";
import { VARIABLES } from "./variables.js";

const ROUNDING = 0.00001;

/** Address of the view that shows this score. Empty when the viewer does not have it, or has another value. */
export function scoreAddress(catalog, { region, model, standardName, depth, leadDay, value }) {
  if (region !== catalog.region) return "";
  const layer = depth.toLowerCase();
  const scores = catalog.layers[standardName]?.[layer];
  const published = scores?.published[model]?.[scores.lead_days.indexOf(Number(leadDay))];
  if (!published || Math.abs(published.error - value) > ROUNDING) return "";
  const variable = Object.keys(VARIABLES).find((name) => VARIABLES[name].name === standardName);
  return `ocean-viewer/${addressOf(validState({ view: "closer", area: "whole-ocean", variable, layer, lead: leadDay, a: model }, catalog))}`;
}

export async function loadScoreAddresses() {
  const catalog = await loadCatalog();
  return (score) => scoreAddress(catalog, score);
}
