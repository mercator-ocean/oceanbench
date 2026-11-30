// SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

function buildBinEdges(maximumPercent) {
  const positive = [];
  let value = maximumPercent;
  for (let i = 0; i < 5; i++) {
    positive.push(value);
    value = value / 2;
  }
  positive.reverse();
  const negative = positive.map((v) => -v).reverse();
  return [-Infinity, ...negative, 0, ...positive, Infinity];
}

const SCALE_SNAPS = [5, 10, 20, 40, 80, 100, 200, 500, 1000];
let maxScale = 80;
let colorScaleEdges = buildBinEdges(maxScale);
const LEAD_DAYS_URL_PARAMETER = "lead_days";
const ALL_LEAD_DAYS_VALUE = "all";
let showAllLeadDays = false;
const DISPLAY_LEAD_DAYS = [
  { preferred: "1", fallback: "2" },
  { preferred: "3" },
  { preferred: "5" },
  { preferred: "7" },
  { preferred: "10", fallback: "9" },
];

const PALETTE = {
  blue: { end: [33, 102, 172], mid: [146, 197, 222] },
  red:  { mid: [244, 165, 130], end: [178, 24, 43] },
  light: [255, 255, 255],
  /*
   * The dark scale steps in lightness as well as hue: the neutral end is the
   * page colour the table sits on, so a zero-difference or missing cell reads
   * as page, as white does in light mode, and each step away from it is
   * lighter and more saturated, a blue better side and a red worse one at
   * matched lightness. The extremes are the page blended 62% towards #388bfd
   * and #f85149 and the middle steps 36%, which keeps one light text colour
   * above 4.5:1 on every tile.
   */
  darkScale: [[45, 99, 172], [38, 71, 117], [28, 33, 40], [107, 50, 52], [164, 63, 60]],
};

const DARK_CELL_TEXT = "#e6edf3";

function isDarkMode() {
  return document.body.classList.contains("quarto-dark");
}

function getPaletteColors() {
  if (isDarkMode()) return PALETTE.darkScale;
  return [PALETTE.blue.end, PALETTE.blue.mid, PALETTE.light, PALETTE.red.mid, PALETTE.red.end];
}

let selectedDepths = new Set();
let showAllMode = true;
let showPercentDiff = false;
// The RMSD tables show the smoothing-controlled RMSD in place of the RMSD as issued.
let showControlled = false;
// The RMSD tables show the activity of the smoothing-controlled RMSD, a diagnostic that is not ranked.
let showActivity = false;
const ACTIVITY_LABEL = "Activity (forecast variability \u00f7 observed; 1 = right, below 1 = too smooth)";
// Activity colour steps on |log2| of the activity, the same on both sides of 1: blue below, red above.
const ACTIVITY_LOG2_STEPS = [0.15, 0.5, 1];

let parsedData = null;
let challengerLabels = {};
let challengerNotes = {};
let challengerCategories = {};
let regionLabels = {};
let regionMetadata = {};
let activeTrack = "high_resolution";
let activeSection = "observations";
let activeRegion = null;
let activeVersion = null;
let isScrollRefreshScheduled = false;

let selectedBaseline = null;
let defaultVersionValue = null;
let defaultRegionValue = null;
let defaultBaselineValue = null;

const SECTION_ORDER = ["observations", "reanalysis", "analysis"];

// Sections scored on the Class IV observations, laid out by observation depth groups without the depth toggle.
const OBSERVATION_SECTIONS = new Set(["observations"]);

const SECTION_LABELS = {};

const SECTION_ID_MAP = {
  observations: "comparison-to-observations",
  reanalysis: "comparison-to-reanalysis",
  analysis: "comparison-to-analysis",
};

const TRACK_LABELS = {
  high_resolution: "High resolution",
  one_degree: "1 degree",
};

const TRACK_NOTES = {
  high_resolution: "Models evaluated at their native high resolution.",
  one_degree:
    "Non-one-degree base models whose forecasts are interpolated to the one degree resolution.",
};

function interpolateColor(startColor, endColor, ratio) {
  return [
    Math.round(startColor[0] + (endColor[0] - startColor[0]) * ratio),
    Math.round(startColor[1] + (endColor[1] - startColor[1]) * ratio),
    Math.round(startColor[2] + (endColor[2] - startColor[2]) * ratio),
  ];
}

function textColorForBackground(rgb) {
  /*
   * Every colour on the dark scale is dark enough for one text colour, which
   * is the point of that scale: no cell flips to dark text and fights the
   * light text around it.
   */
  if (isDarkMode()) return DARK_CELL_TEXT;
  const luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
  return luminance > 140 ? "black" : "white";
}

function getBinIndex(percentDiff) {
  const binCount = colorScaleEdges.length - 1;
  for (let i = 0; i < binCount; i++) {
    if (percentDiff <= colorScaleEdges[i + 1]) return i;
  }
  return binCount - 1;
}

function getBinColor(binIndex) {
  const palette = getPaletteColors();
  const binCount = colorScaleEdges.length - 1;
  const normalized = (binIndex + 0.5) / binCount;
  const segmentCount = palette.length - 1;
  const segment = Math.min(Math.floor(normalized * segmentCount), segmentCount - 1);
  const localRatio = normalized * segmentCount - segment;
  return interpolateColor(palette[segment], palette[segment + 1], localRatio);
}

function getActivityColor(activity) {
  const palette = getPaletteColors();
  const logRatio = Math.log2(Math.max(activity, 1e-6));
  const level = ACTIVITY_LOG2_STEPS.filter((step) => Math.abs(logRatio) >= step).length;
  const side = logRatio < 0 ? [palette[2], palette[1], palette[0]] : [palette[2], palette[3], palette[4]];
  const position = (level * 2) / ACTIVITY_LOG2_STEPS.length;
  const segment = Math.min(Math.floor(position), 1);
  return interpolateColor(side[segment], side[segment + 1], position - segment);
}

function getActivityStyle(activity) {
  const color = getActivityColor(activity);
  return `background-color:rgb(${color[0]}, ${color[1]}, ${color[2]}); color: ${textColorForBackground(color)}`;
}

function getCellStyle(referenceValue, comparedValue) {
  const percentDiff = referenceValue === 0 ? 0 : ((comparedValue - referenceValue) / Math.abs(referenceValue)) * 100;
  const binIndex = getBinIndex(percentDiff);
  const color = getBinColor(binIndex);
  return `background-color:rgb(${color[0]}, ${color[1]}, ${color[2]}); color: ${textColorForBackground(color)}`;
}

function formatPercentDiff(referenceValue, comparedValue) {
  if (referenceValue === 0) return comparedValue === 0 ? "0%" : "N/A";
  const percent = ((comparedValue - referenceValue) / Math.abs(referenceValue)) * 100;
  const sign = percent > 0 ? "+" : "";
  return `${sign}${Math.round(percent)}%`;
}

function formatPercentDiffForCell(referenceValue, comparedValue) {
  if (referenceValue === 0) return comparedValue === 0 ? "0%" : "N/A";
  const percent = ((comparedValue - referenceValue) / Math.abs(referenceValue)) * 100;
  if (percent > 999) return ">999%";
  if (percent < -999) return "&lt;-999%";
  return `${Math.round(percent)}%`;
}

function getValue(scoreData, depth, variable, leadDay) {
  try {
    return scoreData.depths[depth].variables[variable].data[leadDay] ?? null;
  } catch {
    return null;
  }
}

function getLeadDays(scoreData, depth) {
  const firstVariable = Object.keys(scoreData.depths[depth].variables)[0];
  const allDays = Object.keys(scoreData.depths[depth].variables[firstVariable].data);
  if (showAllLeadDays) return [...allDays].sort((first, second) => Number(first) - Number(second));
  const resolvedDays = [];
  for (const entry of DISPLAY_LEAD_DAYS) {
    if (allDays.includes(entry.preferred)) {
      resolvedDays.push(entry.preferred);
    } else if (entry.fallback && allDays.includes(entry.fallback)) {
      resolvedDays.push(entry.fallback);
    }
  }
  return resolvedDays;
}

function getUnit(scoreData, depth, variable) {
  try {
    return scoreData.depths[depth].variables[variable].unit || "";
  } catch {
    return "";
  }
}

function getStandardName(scoreData, depth, variable) {
  try {
    return scoreData.depths[depth].variables[variable].standard_name || "";
  } catch {
    return "";
  }
}

function displayName(name) {
  return challengerLabels[name] || name;
}

function challengerNote(name) {
  return challengerNotes[name] || null;
}

function escapeAttribute(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function isYourScores(name) {
  return yourScoresEntries.some((entry) => entry.key === name);
}

const YOUR_SCORES_TEXT_MARKER = "\u25CF";
const YOUR_SCORES_MARKER_HTML = '<span class="your-scores-marker"></span>';

function noteMarkerText(name) {
  return isYourScores(name) ? YOUR_SCORES_TEXT_MARKER : "*";
}

function noteMarkerGlyphHtml(name) {
  return isYourScores(name) ? YOUR_SCORES_MARKER_HTML : "*";
}

function noteMarkerHtml(name, note) {
  return isYourScores(name)
    ? `<span class="your-scores-marker" title="${escapeAttribute(note)}"></span>`
    : `<span class="challenger-note-marker" title="${escapeAttribute(note)}">*</span>`;
}

function displayNameHtml(name) {
  const note = challengerNote(name);
  if (!note) return displayName(name);
  return (
    `${displayName(name)}` + noteMarkerHtml(name, note)
  );
}

function displayNameText(name) {
  return challengerNote(name) ? `${displayName(name)} ${noteMarkerText(name)}` : displayName(name);
}

function buildChallengerNotesHtml(challengerNames) {
  const seen = new Set();
  let items = "";
  for (const name of challengerNames) {
    const note = challengerNote(name);
    if (!note || seen.has(note)) continue;
    seen.add(note);
    items += `<span class="challenger-note-entry">${noteMarkerGlyphHtml(name)} ${note}</span>`;
  }
  if (!items) return "";
  return `<p class="challengers-table-note">${items}</p>`;
}

function isReferenceBaseline(name) {
  // Baselines (climatology, persistence) and references (GLORYS reanalysis) are not forecasts.
  return challengerCategories[name] === "baseline" || challengerCategories[name] === "reference";
}

// Reference baselines sit after the models in the Baseline select, and their
// rows are only shown when they are the selected baseline.
function partitionReferencesLast(names) {
  const models = names.filter((name) => !isReferenceBaseline(name));
  const references = names.filter((name) => isReferenceBaseline(name));
  return [...models, ...references];
}

function visibleRowNames(trackChallengerNames, baseline) {
  return trackChallengerNames.filter(
    (name) => name === baseline || !isReferenceBaseline(name),
  );
}

function trackKeyForChallenger(name) {
  return name.endsWith("_1_degree") ? "one_degree" : "high_resolution";
}

function getTrackChallengerNames(challengerNames, trackKey) {
  return challengerNames.filter((name) => trackKeyForChallenger(name) === trackKey);
}

function getAvailableTracks(challengerNames) {
  const tracks = [];
  if (getTrackChallengerNames(challengerNames, "high_resolution").length > 0) {
    tracks.push("high_resolution");
  }
  if (getTrackChallengerNames(challengerNames, "one_degree").length > 0) {
    tracks.push("one_degree");
  }
  return tracks;
}

function titleCase(text) {
  return text.replace(/(^|\s)\w/g, (character) => character.toUpperCase());
}

function sensorIconHtml(sensor) {
  return sensor ? `<span class="source-icon ${sensor}" role="img" aria-label="${SENSOR_LABELS[sensor]}" title="${SENSOR_LABELS[sensor]}"></span>` : "";
}

let standardNameDefinitions = null;

function standardNameDefinition(standardName) {
  standardNameDefinitions ??= JSON.parse(
    document.getElementById("cf-standard-name-definitions")?.textContent || "{}",
  );
  return standardNameDefinitions[standardName] || "";
}

function standardNameHtml(standardName) {
  const definition = standardNameDefinition(standardName);
  const titleAttribute = definition ? ` title="${escapeAttribute(definition)}"` : "";
  return `<span class="standard-name"${titleAttribute}>${standardName}</span>`;
}

function formatVariableHeader(variable, unit, standardName, metricKey, sensor, isActivity = false) {
  const displayName = `${titleCase(variable)}${sensorIconHtml(sensor)}`;
  const metricLabel = isActivity ? "Activity" : metricKey.startsWith("rmsd") || metricKey.startsWith("smoothing_controlled_rmsd")
    ? `RMSD (${unit})`
    : `(${unit})`;
  let header = `${displayName}<br><span class="metric-label">${metricLabel}</span>`;
  if (standardName && standardName !== "unknown") {
    header += `<br>${standardNameHtml(standardName)}`;
  }
  return header;
}

// --- Links to the map viewer (viewer.html) ---

// The viewer's own dataset catalog decides which rows link there, so a model gets a link
// exactly when the viewer can open it. Older viewer data named some datasets differently:
const VIEWER_DATASET_NAMES = {
  glo12_persistence: "persistence",
  glo12_persistence_1_degree: "persistence_1_degree",
};

// Observation columns the viewer can show as a map with their Class IV match-ups, by table
// depth and variable. The viewer draws the surface field, against the obs shallower than
// 1 m for temperature and the 0-5 m obs for salinity, so the 0-5m temperature column and
// the deeper Argo bins have no matching view.
const VIEWER_OBSERVATION_VARIABLES = {
  Surface: { temperature: "sea_water_potential_temperature", "sea level anomaly": "sea_surface_height_above_geoid" },
  "0-5m": { salinity: "sea_water_salinity" },
  "15m": { "zonal current": "eastward_sea_water_velocity_15m", "meridional current": "northward_sea_water_velocity_15m" },
};

const VIEWER_ICON =
  '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M1.5 3.5l4-1.5 5 1.5 4-1.5v10.5l-4 1.5-5-1.5-4 1.5z' +
  'M5.5 2v10.5M10.5 3.5V14" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/></svg>';

// { datasets: Map(slug -> catalog entry), insights, manifests: Map(slug -> manifest) },
// null until the catalog has loaded; without it the table simply carries no viewer links.
let viewerCatalog = null;
let resolveViewerUrl = null;

// The viewer holds one year of data, scored as the newest table version, so only that
// version (the default one) links there.
function viewerDatasetFor(name) {
  if (isYourScores(name) || activeVersion !== resolveDefaultVersion(parsedData)) return null;
  return [name, VIEWER_DATASET_NAMES[name]].find((slug) => slug && viewerCatalog?.datasets.has(slug)) || null;
}

function viewerHref(parameters) {
  return `viewer.html#${new URLSearchParams(parameters).toString()}`;
}

function viewerModelLinkHtml(name, regionId) {
  const slug = viewerDatasetFor(name);
  if (!slug) return "";
  const href = viewerHref({ layout: "1", region: regionId, p0: `${slug},sea_water_potential_temperature,field` });
  const label = `Open ${escapeAttribute(displayName(name))} in the viewer`;
  return `<a class="viewer-model-link" href="${href}" title="${label}" aria-label="${label}">${VIEWER_ICON}</a>`;
}

const VIEWER_GRIDDED_VARIABLES = {
  Surface: {
    temperature: "sea_water_potential_temperature",
    salinity: "sea_water_salinity",
    "sea surface height": "sea_surface_height_above_geoid",
    "zonal current": "eastward_sea_water_velocity",
    "meridional current": "northward_sea_water_velocity",
  },
};

const ONE_DEGREE_SUFFIX = "_1_degree";

// The viewer dataset of each gridded reference, for the 1/4 and the 1 degree tracks (the
// first one the catalog holds; older viewer data named the 1 degree GLORYS glorys_one_degree).
const VIEWER_GRIDDED_REFERENCES = {
  rmsd_variables_glorys: { skillReference: "glorys", dataset: "glorys", oneDegreeDatasets: ["glorys_1_degree", "glorys_one_degree"] },
  rmsd_variables_glo12: { skillReference: "glo12", dataset: "glo12", oneDegreeDatasets: ["glo12_1_degree"] },
};

// The viewer view closest to what a score cell measures: that model, variable, lead day and
// region, with the second panel on what it is scored against. An observation score maps the
// mean |obs - model| of the Class IV match-ups pooled over every start ("All dates"), next to
// the table baseline; the Class IV points show once a single date is picked. A score against
// GLORYS or GLO12 shows both fields as a difference, with that reference selected for the
// error curve by lead day. Null when the viewer has no such view: other depths, the mixed
// layer depth, the geostrophic currents and the Lagrangian deviation.
function viewerCellView(metricKey, depth, variable, slug, baselineSlug) {
  if (metricKey === parsedData.sections.observations?.depth_metric) {
    const variableKey = VIEWER_OBSERVATION_VARIABLES[depth]?.[variable];
    return variableKey
      ? { variableKey, parameters: { scope: "year", ov: "class4" }, requiresMatchups: true, comparisonSlug: baselineSlug }
      : null;
  }
  const reference = VIEWER_GRIDDED_REFERENCES[metricKey];
  const variableKey = VIEWER_GRIDDED_VARIABLES[depth]?.[variable];
  if (!reference || !variableKey) return null;
  const comparisonSlug = slug.endsWith(ONE_DEGREE_SUFFIX)
    ? reference.oneDegreeDatasets.find((candidate) => viewerCatalog.datasets.has(candidate)) || reference.oneDegreeDatasets[0]
    : reference.dataset;
  return { variableKey, parameters: { dm: "diff", sref: reference.skillReference }, requiresMatchups: false, comparisonSlug };
}

function viewerCellHref(name, regionId, metricKey, depth, variable, day, baseline) {
  const slug = viewerDatasetFor(name);
  const manifest = slug && viewerCatalog.manifests.get(slug);
  const view = slug && viewerCellView(metricKey, depth, variable, slug, viewerDatasetFor(baseline));
  if (!view || !manifest || !(view.variableKey in manifest.variables)) return null;
  if (!manifest.lead_days.includes(Number(day))) return null;
  const insights = viewerCatalog.insights?.datasets?.[slug]?.[regionId];
  if (!insights || (view.requiresMatchups && !insights.class4_matchups)) return null;
  const comparisonSlug = viewerCatalog.datasets.has(view.comparisonSlug) && view.comparisonSlug !== slug ? view.comparisonSlug : null;
  const panels = [slug, comparisonSlug].filter(Boolean);
  return viewerHref({
    layout: String(panels.length),
    l: day,
    ...view.parameters,
    region: regionId,
    ...Object.fromEntries(panels.map((panelSlug, index) => [`p${index}`, `${panelSlug},${view.variableKey},field`])),
  });
}

function fetchViewerJson(path) {
  return fetch(resolveViewerUrl(path)).then((response) => {
    if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
    return response.json();
  });
}

// The data root comes from the viewer's own config, so both pages read one catalog. Its
// optional viewer-config.json side-car is not read here: it sits beside viewer/index.html,
// and the config module would look for it beside this page instead.
function loadViewerCatalog() {
  import("./viewer/config.js")
    .then((config) => {
      resolveViewerUrl = config.resolveViewerDataUrl;
      return Promise.all([fetchViewerJson("./data/datasets.json"), fetchViewerJson("./data/insights.json")]);
    })
    .then(([catalog, insights]) => {
      viewerCatalog = {
        datasets: new Map(catalog.datasets.map((entry) => [entry.slug, entry])),
        insights,
        manifests: new Map(),
      };
      renderTablesOnly();
    })
    .catch((error) => console.error("Viewer links unavailable", error));
}

// A cell link needs the dataset's manifest (its variables and lead days), read once per
// dataset for the rows on screen. The tables are redrawn when they arrive.
function requestViewerManifests(names) {
  if (!viewerCatalog) return;
  const missing = [...new Set(names.map(viewerDatasetFor))].filter((slug) => slug && !viewerCatalog.manifests.has(slug));
  if (missing.length === 0) return;
  for (const slug of missing) viewerCatalog.manifests.set(slug, null);
  Promise.all(
    missing.map((slug) =>
      fetchViewerJson(viewerCatalog.datasets.get(slug).manifest)
        .then((manifest) => viewerCatalog.manifests.set(slug, manifest))
        .catch((error) => console.error(`Viewer manifest of ${slug} unavailable`, error)),
    ),
  ).then(renderTablesOnly);
}

function cellTooltip(variable, unit, day, value, referenceValue, isBaseline, baselineName, fit = null) {
  const unitSuffix = unit ? ` ${unit}` : "";
  let tooltip = `${titleCase(variable)}, lead day ${day}\nValue: ${value.toFixed(2)}${unitSuffix}`;
  if (!isBaseline && referenceValue !== null) {
    tooltip += `\nvs ${displayName(baselineName)}: ${formatPercentDiff(referenceValue, value)}`;
  }
  if (fit) tooltip += `\n${formatFit(fit)}`;
  return tooltip;
}

function formatFit({ width, slope, activity = null }) {
  const parts = [];
  if (width !== null) parts.push(`fitted width ${Math.round(width)} km`);
  if (slope !== null) parts.push(`slope ${slope.toFixed(2)}`);
  if (activity !== null) parts.push(`activity ${activity.toFixed(2)}`);
  return parts.join(", ");
}

// The fitted smoothing width and anomaly slope of a cell of the smoothing-controlled RMSD, or null.
function getFit(score, depth, variable, day) {
  if (!score?.fits) return null;
  const width = score.fits.width ? getValue(score.fits.width, depth, variable, day) : null;
  const slope = score.fits.slope ? getValue(score.fits.slope, depth, variable, day) : null;
  const activity = score.fits.activity ? getValue(score.fits.activity, depth, variable, day) : null;
  return width === null && slope === null && activity === null ? null : { width, slope, activity };
}

// The smoothing-controlled RMSD laid out like the RMSD as issued, empty where a challenger has no controlled rows.
// With ``isActivity``, the cells hold the activity instead (null in files written before it was stored).
function controlledScore(plainScore, controlled, width, slope, activity = undefined, isActivity = false) {
  const layout = plainScore || controlled;
  if (!layout) return undefined;
  const depths = {};
  for (const [depth, depthScore] of Object.entries(layout.depths)) {
    const variables = {};
    for (const [variable, variableScore] of Object.entries(depthScore.variables)) {
      const data = {};
      for (const day of Object.keys(variableScore.data)) {
        const source = isActivity ? activity : controlled;
        data[day] = source ? getValue(source, depth, variable, day) : null;
      }
      variables[variable] = { ...variableScore, data };
    }
    depths[depth] = { variables };
  }
  return { name: layout.name, depths, fits: { width, slope, activity }, activity: isActivity };
}

// A section takes the switch only when one of the shown challengers has smoothing-controlled RMSD rows for it.
function hasControlledRows(challengers, challengerNames, sectionConfig) {
  const metricKey = sectionConfig.controlled_metrics?.value;
  if (!metricKey) return false;
  return challengerNames.some((name) => Object.keys(challengers[name]?.[metricKey]?.depths || {}).length > 0);
}

function isSectionControlled(challengers, challengerNames, sectionConfig) {
  return (showControlled || showActivity) && hasControlledRows(challengers, challengerNames, sectionConfig);
}

// The challengers with the depth metric of a section switched to its smoothing-controlled RMSD when the switch is on.
function sectionChallengers(challengers, challengerNames, sectionConfig) {
  const controlledMetrics = sectionConfig.controlled_metrics;
  if (!isSectionControlled(challengers, challengerNames, sectionConfig)) return challengers;
  const depthMetric = sectionConfig.depth_metric;
  return Object.fromEntries(
    Object.entries(challengers).map(([name, metrics]) => [
      name,
      {
        ...metrics,
        [depthMetric]: controlledScore(
          metrics[depthMetric],
          metrics[controlledMetrics.value],
          metrics[controlledMetrics.width],
          metrics[controlledMetrics.slope],
          controlledMetrics.activity ? metrics[controlledMetrics.activity] : undefined,
          showActivity,
        ),
      },
    ]),
  );
}

function buildDataRows(
  orderedNames,
  challengers,
  regionId,
  metricKey,
  depth,
  variables,
  leadDays,
  baseline,
  depthVariables,
) {
  const baselineScore = challengers[baseline][metricKey];
  let rows = "";
  for (const name of orderedNames) {
    const score = challengers[name][metricKey];
    if (!score || !score.depths[depth]) continue;
    const isBaseline = name === baseline;
    const rowClass = isBaseline ? ' class="baseline-row"' : "";
    rows += `<tr${rowClass}><th class="model-col">${displayNameHtml(name)}${viewerModelLinkHtml(name, regionId)}</th>`;
    for (const variable of variables) {
      if (depthVariables && !depthVariables.has(variable)) {
        for (const day of leadDays) {
          rows += `<td class="no-var-cell"></td>`;
        }
        continue;
      }
      const unit = getUnit(baselineScore, depth, variable);
      const referenceValues = {};
      for (const day of leadDays) {
        referenceValues[day] = getValue(baselineScore, depth, variable, day);
      }
      for (const day of leadDays) {
        const value = getValue(score, depth, variable, day);
        if (score.activity) {
          rows += activityCell(variable, day, value, getFit(score, depth, variable, day));
          continue;
        }
        const referenceValue = referenceValues[day];
        let style = "";
        if (!isBaseline && value !== null && referenceValue !== null) {
          style = getCellStyle(referenceValue, value);
        }
        let display = "";
        if (value !== null) {
          if (showPercentDiff && !isBaseline && referenceValue !== null) {
            display = formatPercentDiffForCell(referenceValue, value);
          } else {
            display = value.toFixed(2);
          }
        }
        const title = value !== null
          ? cellTooltip(
            variable, unit, day, value, referenceValue, isBaseline, baseline, getFit(score, depth, variable, day),
          )
          : "";
        const emptyClass = value === null ? " no-value-cell" : "";
        const href = value !== null ? viewerCellHref(name, regionId, metricKey, depth, variable, day, baseline) : null;
        if (href) {
          const label = `Open ${escapeAttribute(displayName(name))} ${variable}, lead ${day}, in the viewer`;
          display = `<a class="viewer-cell-link" href="${href}" aria-label="${label}">${display}</a>`;
        }
        rows += `<td class="score-value-cell${emptyClass}" style="${style}" title="${title}">${display}</td>`;
      }
    }
    rows += "</tr>";
  }
  return rows;
}

function activityCell(variable, day, value, fit) {
  if (value === null) {
    return `<td class="score-value-cell no-value-cell" title="${titleCase(variable)}, lead day ${day}\nNo activity in this scores file">\u2013</td>`;
  }
  const fitText = fit && fit.width !== null ? `\nfitted width ${Math.round(fit.width)} km` : "";
  const title = `${titleCase(variable)}, lead day ${day}\nActivity: ${value.toFixed(2)}${fitText}`;
  return `<td class="score-value-cell" style="${getActivityStyle(value)}" title="${title}">${value.toFixed(2)}</td>`;
}

function buildCombinedDataRows(
  orderedNames,
  challengers,
  regionId,
  metricSpecs,
  baseline,
) {
  let rows = "";
  for (const name of orderedNames) {
    const isBaseline = name === baseline;
    const rowClass = isBaseline ? ' class="baseline-row"' : "";
    rows += `<tr${rowClass}><th class="model-col">${displayNameHtml(name)}${viewerModelLinkHtml(name, regionId)}</th>`;
    for (const { metricKey, variables, leadDays } of metricSpecs) {
      const score = challengers[name][metricKey];
      const baselineScore = challengers[baseline][metricKey];
      for (const variable of variables) {
        const unit = baselineScore ? getUnit(baselineScore, "flat", variable) : "";
        for (const day of leadDays) {
          const value = score ? getValue(score, "flat", variable, day) : null;
          const referenceValue = baselineScore
            ? getValue(baselineScore, "flat", variable, day)
            : null;
          let style = "";
          if (!isBaseline && value !== null && referenceValue !== null) {
            style = getCellStyle(referenceValue, value);
          }
          let display = "";
          if (value !== null) {
            if (showPercentDiff && !isBaseline && referenceValue !== null) {
              display = formatPercentDiffForCell(referenceValue, value);
            } else {
              display = value.toFixed(2);
            }
          }
          const title = value !== null
            ? cellTooltip(variable, unit, day, value, referenceValue, isBaseline, baseline)
            : "";
          const emptyClass = value === null ? " no-value-cell" : "";
          rows += `<td class="score-value-cell${emptyClass}" style="${style}" title="${title}">${display}</td>`;
        }
      }
    }
    rows += "</tr>";
  }
  return rows;
}

function readSectionFromHash() {
  const hash = window.location.hash.slice(1);
  if (SECTION_ID_MAP[hash]) return hash;
  for (const [sectionKey, sectionId] of Object.entries(SECTION_ID_MAP)) {
    if (sectionId === hash) return sectionKey;
  }
  return null;
}

function getSectionElement(sectionKey) {
  const sectionId = SECTION_ID_MAP[sectionKey];
  if (!sectionId) return null;
  return document.getElementById(sectionId);
}

function updateSectionHash(sectionKey, replaceHistory) {
  const sectionId = SECTION_ID_MAP[sectionKey];
  if (!sectionId) return;
  const hash = `#${sectionId}`;
  if (window.location.hash === hash) return;
  if (replaceHistory) {
    window.history.replaceState(null, "", hash);
  } else {
    window.history.pushState(null, "", hash);
  }
}

function setActiveSection(sectionKey, options = {}) {
  if (!SECTION_ID_MAP[sectionKey]) return;
  const { updateHash = false, replaceHistory = true } = options;
  activeSection = sectionKey;
  const depthToggle = document.getElementById("depth-toggle");
  if (depthToggle) {
    if (OBSERVATION_SECTIONS.has(activeSection)) {
      depthToggle.setAttribute("hidden", "");
      depthToggle.setAttribute("aria-hidden", "true");
    } else {
      depthToggle.removeAttribute("hidden");
      depthToggle.removeAttribute("aria-hidden");
    }
  }
  document.querySelectorAll(".score-track-link").forEach((link) => {
    const isActive = link.dataset.section === activeSection;
    link.classList.toggle("active", isActive);
    if (isActive) {
      link.setAttribute("aria-current", "page");
    } else {
      link.removeAttribute("aria-current");
    }
  });
  if (updateHash) {
    updateSectionHash(sectionKey, replaceHistory);
  }
}

function getStickyBottomOffset() {
  const scoreHeader = document.getElementById("score-header");
  if (!scoreHeader) return 0;
  return Math.max(scoreHeader.getBoundingClientRect().bottom, 0);
}

function scrollToSection(sectionKey) {
  const target = getSectionElement(sectionKey);
  if (!target) return false;
  const desiredTop = getStickyBottomOffset() + 4;
  const delta = target.getBoundingClientRect().top - desiredTop;
  if (Math.abs(delta) < 2) return false;
  const top = Math.max(0, window.scrollY + delta);
  window.scrollTo({ top, behavior: "auto" });
  return true;
}

function orderedSectionKeys(sections) {
  const availableSections = sections ? new Set(Object.keys(sections)) : null;
  return SECTION_ORDER.filter(
    (sectionKey) => SECTION_ID_MAP[sectionKey] && (!availableSections || availableSections.has(sectionKey)),
  );
}

function navigateToSection(
  sectionKey,
  { replaceHistory = false, updateHash = true } = {},
) {
  if (!SECTION_ID_MAP[sectionKey]) return;
  scrollToSection(sectionKey);
  setActiveSection(sectionKey, { updateHash, replaceHistory });
  updateFloatingHead();
}

function sectionInView() {
  const marker = getStickyBottomOffset() + 12;
  let firstSection = null;
  let lastPassed = null;
  for (const sectionKey of orderedSectionKeys()) {
    const section = getSectionElement(sectionKey);
    if (!section) continue;
    if (!firstSection) firstSection = sectionKey;
    const top = section.getBoundingClientRect().top;
    if (top <= marker) {
      lastPassed = sectionKey;
    }
  }
  return lastPassed || firstSection;
}

function refreshScrollSpy() {
  const currentSection = sectionInView();
  if (currentSection) {
    setActiveSection(currentSection, { updateHash: false });
  }
  updateFloatingHead();
}

function scheduleScrollSpyRefresh() {
  if (isScrollRefreshScheduled) return;
  isScrollRefreshScheduled = true;
  window.requestAnimationFrame(() => {
    isScrollRefreshScheduled = false;
    refreshScrollSpy();
  });
}

const SENSOR_LABELS = {
  "argo-profiler": "Argo profiler",
  "drifter-buoy": "Surface drifter",
  satellite: "Satellite altimetry",
  "model-grid-globe": "Model",
};

const OBSERVATION_SENSORS = ["argo-profiler", "drifter-buoy", "satellite"];
const MODEL_SENSORS = ["model-grid-globe"];

function sensorIconsHtml(sensors) {
  return `<span class="source-icons" aria-hidden="true">${sensors.map((sensor) => `<span class="source-icon ${sensor}"></span>`).join("")}</span>`;
}

const SECTION_ICONS_HTML = {
  observations: sensorIconsHtml(OBSERVATION_SENSORS),
  reanalysis: sensorIconsHtml(MODEL_SENSORS),
  analysis: sensorIconsHtml(MODEL_SENSORS),
};

function buildTabsInnerHtml(sections) {
  let markup = "";
  for (const sectionKey of orderedSectionKeys(sections)) {
    const isActive = sectionKey === activeSection;
    markup += `<a class="score-tab score-track-link${isActive ? " active" : ""}" data-section="${sectionKey}" href="#${SECTION_ID_MAP[sectionKey]}"${isActive ? ' aria-current="page"' : ""}>${SECTION_LABELS[sectionKey] || titleCase(sectionKey)}${SECTION_ICONS_HTML[sectionKey] || ""}</a>`;
  }
  return markup;
}

function attachTabListeners() {
  document.querySelectorAll(".score-track-link").forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      const sectionKey = link.dataset.section;
      if (sectionKey === activeSection) return;
      navigateToSection(sectionKey, { replaceHistory: false, updateHash: true });
    });
  });
}

function buildControlsInnerHtml(challengerNames, baseline, depths, hasControlled = false) {
  let markup = "";

  markup += '<label>Baseline: <select id="baseline-select">';
  for (const name of partitionReferencesLast(challengerNames)) {
    const selected = name === baseline ? " selected" : "";
    markup += `<option value="${name}"${selected}>${displayNameText(name)}</option>`;
  }
  markup += "</select></label>";

  markup += '<span id="depth-toggle" class="depth-toggle">';
  markup += `<button class="depth-toggle-btn${showAllMode ? " active" : ""}" data-depth="all">All</button>`;
  markup += '<span class="depth-pills">';
  for (const depth of depths) {
    const active = !showAllMode && selectedDepths.has(depth) ? " active" : "";
    markup += `<button class="depth-toggle-btn${active}" data-depth="${depth}">${depth}</button>`;
  }
  markup += "</span></span>";

  markup += '<span class="display-toggle">';
  markup += `<button class="display-toggle-btn${!showPercentDiff ? " active" : ""}" data-display="values">Values</button>`;
  markup += `<button class="display-toggle-btn${showPercentDiff ? " active" : ""}" data-display="percent-diff">% diff</button>`;
  markup += '</span>';

  if (hasControlled) {
    markup += '<span class="display-toggle rmsd-toggle">';
    markup += `<button class="display-toggle-btn${!showControlled && !showActivity ? " active" : ""}" data-rmsd="as-issued">RMSD</button>`;
    markup += `<button class="display-toggle-btn${showControlled ? " active" : ""}" data-rmsd="controlled" title="RMSD after the best spatial smoothing and rescaling of each challenger. Differences under 2% are not meaningful. Gridded scores depend on the reference family.">Smoothing-controlled RMSD</button>`;
    markup += `<button class="display-toggle-btn${showActivity ? " active" : ""}" data-rmsd="activity" title="${ACTIVITY_LABEL}. A diagnostic, not a ranking.">Activity</button>`;
    markup += '</span>';
  }

  markup += '<div id="color-legend" class="color-legend"></div>';

  markup += `<label>\u00b1 <input id="scale-input" type="number" min="1" step="1" value="${maxScale}"> %</label>`;

  return markup;
}

function buildSelectorChips(labelOf, values, activeValue, dataAttribute, ariaLabel, isDisabled = () => false) {
  const chips = values
    .map((value) => {
      const active = value === activeValue ? " active" : "";
      const disabled = isDisabled(value);
      const disabledClass = disabled ? " disabled" : "";
      const disabledAttributes = disabled ? ' disabled aria-disabled="true"' : "";
      return `<button type="button" class="selector-chip${active}${disabledClass}" ${dataAttribute}="${value}" aria-pressed="${value === activeValue}"${disabledAttributes}>${labelOf(value)}</button>`;
    })
    .join("");
  return `<div class="selector-chips" role="group" aria-label="${ariaLabel}">${chips}</div>`;
}

function buildSelectorRow(labelText, chipsHtml, description, descriptionClass = "") {
  let markup = '<div class="selector-row">';
  markup += `<span class="selector-label">${labelText}</span>`;
  markup += chipsHtml;
  if (description) {
    markup += `<p class="selector-description${descriptionClass ? ` ${descriptionClass}` : ""}">${description}</p>`;
  }
  markup += "</div>";
  return markup;
}

const DATA_EXPLORER_URL = "https://datalab.dive.edito.eu/data-explorer";
const EXPORT_FORMATS = ["csv", "parquet", "zarr"];
const EXPLORABLE_EXPORT_FORMATS = ["csv", "parquet"];
const FLAT_DEPTH_KEY = "flat";

const EXPORT_FORMAT_DESCRIPTIONS = {
  csv: "One row per challenger, metric, depth, variable and lead day.",
  parquet: "Same table as the CSV, smaller and faster to read.",
  zarr: "Multi-dimensional dataset: <code>value</code> over the challenger, comparison, metric, depth, variable and lead_day dimensions, with the <code>unit</code> and <code>standard_name</code> of each variable.",
};

function scoresExportUrl(exportFormat) {
  const relativePath = `${parsedData.scores_api_directory}/${encodeURIComponent(activeVersion)}/${encodeURIComponent(activeRegion)}/${activeTrack}.${exportFormat}`;
  return new URL(relativePath, document.baseURI).href;
}

function dataExplorerUrl(exportFormat) {
  return `${DATA_EXPLORER_URL}?source=${encodeURIComponent(scoresExportUrl(exportFormat))}`;
}

function buildExportChips() {
  const chips = EXPORT_FORMATS.map(
    (exportFormat) => `<button type="button" class="selector-chip" data-export-format="${exportFormat}" aria-haspopup="dialog">${exportFormat === "csv" ? "CSV" : titleCase(exportFormat)}</button>`,
  ).join("");
  return `<div class="selector-chips" role="group" aria-label="Export the displayed scores">${chips}</div>`;
}

function buildLeadDaysChips() {
  const chip = (label, isAll) =>
    `<button type="button" class="selector-chip${showAllLeadDays === isAll ? " active" : ""}" data-all-lead-days="${isAll}">${label}</button>`;
  return `<div class="selector-chips" role="group" aria-label="Lead days displayed">${chip("Key days", false)}${chip("All days", true)}</div>`;
}

function exampleScoreSelection() {
  const challengers = getCurrentRegionData(parsedData)?.challengers || {};
  const challengerName = Object.keys(challengers).find(
    (name) => trackKeyForChallenger(name) === activeTrack && !isReferenceBaseline(name),
  );
  const candidates = SECTION_ORDER.map((comparison) => {
    const metricKey = parsedData.sections?.[comparison]?.depth_metric;
    const depths = challengers[challengerName]?.[metricKey]?.depths || {};
    const [depth, depthScore] = Object.entries(depths)[0] || [];
    const variable = Object.keys(depthScore?.variables || {})[0];
    return variable === undefined
      ? null
      : {
          challenger: challengerName,
          comparison,
          metric: parsedData.metric_titles[metricKey],
          depth: depth === FLAT_DEPTH_KEY ? "" : depth,
          variable,
        };
  });
  return candidates.find((candidate) => candidate !== null) || null;
}

function pythonKeywordArguments(selection) {
  return Object.entries(selection)
    .map(([dimension, label]) => `    ${dimension}=${JSON.stringify(label)},`)
    .join("\n");
}

function exportSnippets(exportFormat) {
  const url = scoresExportUrl(exportFormat);
  const fileName = `${activeRegion}_${activeTrack}.${exportFormat}`;
  const selection = exampleScoreSelection();
  const zarrSelection = selection
    ? `scores["value"].sel(\n${pythonKeywordArguments(selection)}\n)`
    : 'scores["value"]';
  return {
    csv: [
      { title: "Python", code: `import pandas\n\nscores = pandas.read_csv(\n    "${url}",\n)` },
      { title: "Shell", code: `curl -o ${fileName} "${url}"` },
    ],
    parquet: [
      { title: "Python", code: `import pandas\n\nscores = pandas.read_parquet(\n    "${url}",\n)` },
      { title: "Shell", code: `curl -o ${fileName} "${url}"` },
    ],
    zarr: [{ title: "Python", code: `import xarray\n\nscores = xarray.open_zarr(\n    "${url}",\n    consolidated=True,\n)\n${zarrSelection}` }],
  }[exportFormat];
}

function escapeHtml(text) {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function buildSnippetHtml(snippet) {
  return `<div class="export-snippet"><div class="export-snippet-header"><span>${snippet.title}</span><button type="button" class="export-copy-button" data-copy-text="${escapeHtml(snippet.code)}">Copy</button></div><pre><code>${escapeHtml(snippet.code)}</code></pre></div>`;
}

function buildExportPrimaryActionHtml(exportFormat) {
  const url = scoresExportUrl(exportFormat);
  return exportFormat === "zarr"
    ? `<button type="button" class="export-action export-action--primary export-copy-button" data-copy-text="${url}">Copy the Zarr store URL</button>`
    : `<a class="export-action export-action--primary" href="${url}" download>Download ${exportFormat === "csv" ? "CSV" : "Parquet"}</a>`;
}

function buildExportDataExplorerLinkHtml(exportFormat) {
  return EXPLORABLE_EXPORT_FORMATS.includes(exportFormat)
    ? `<a class="export-action" href="${dataExplorerUrl(exportFormat)}" target="_blank" rel="noopener">Open in EDITO Data Explorer</a>`
    : "";
}

function buildExportDialogInnerHtml(exportFormat) {
  const heading = `${exportFormat === "csv" ? "CSV" : titleCase(exportFormat)} export`;
  const context = `${activeVersion} · ${regionLabels[activeRegion] || activeRegion} · ${TRACK_LABELS[activeTrack]}`;
  return `
    <form method="dialog" class="export-dialog-close"><button type="submit" aria-label="Close">&times;</button></form>
    <h3>${heading}</h3>
    <p class="export-dialog-context">${context}</p>
    <p>${EXPORT_FORMAT_DESCRIPTIONS[exportFormat]}</p>
    <div class="export-actions">${buildExportPrimaryActionHtml(exportFormat)}${buildExportDataExplorerLinkHtml(exportFormat)}</div>
    ${exportSnippets(exportFormat).map(buildSnippetHtml).join("")}
    <p class="export-dialog-footer">Also available through the <a href="documentation/scores-api/">Scores API</a>.</p>`;
}

function exportDialogElement() {
  const existing = document.getElementById("export-dialog");
  if (existing) return existing;
  const dialog = document.createElement("dialog");
  dialog.id = "export-dialog";
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });
  document.body.appendChild(dialog);
  return dialog;
}

function copyText(button) {
  const label = button.textContent;
  navigator.clipboard.writeText(button.dataset.copyText).then(() => {
    button.textContent = "Copied";
    setTimeout(() => {
      button.textContent = label;
    }, 1500);
  });
}

function openExportDialog(exportFormat) {
  const dialog = exportDialogElement();
  dialog.innerHTML = buildExportDialogInnerHtml(exportFormat);
  dialog.querySelectorAll(".export-copy-button").forEach((button) => {
    button.addEventListener("click", () => copyText(button));
  });
  dialog.showModal();
}

const YOUR_SCORES_URL_PARAMETER = "scores";
const COMPARE_WITH_URL_PARAMETER = "compare_with";
const AUTOMATIC_COMPARISON = "";
const YOUR_SCORES_MAXIMUM_BYTES = 20 * 1024 * 1024;
const YOUR_SCORES_MAXIMUM_COUNT = 5;
const YOUR_SCORES_REMINDER = "The comparison is only meaningful when your scores use the same forecasts as the published scores.";
const YOUR_SCORES_NOTE = "Computed locally and loaded in this page. It is not part of the published scores.";
const YOUR_SCORES_CATEGORY = "model";

let yourScoresEntries = [];
let requestedYourScoresUrls = [];
let compareWithVersion = AUTOMATIC_COMPARISON;

function yourScoresApi() {
  return window.OceanBenchYourScores;
}

function publishedTables(regionData) {
  return Object.values(regionData.challengers)
    .flatMap((scores) => Object.entries(scores))
    .reduce((tables, [metricKey, score]) => {
      const depths = tables[metricKey] || {};
      const merged = Object.fromEntries(
        Object.entries(score.depths).map(([depth, depthScore]) => [
          depth,
          new Set([...(depths[depth] || []), ...Object.keys(depthScore.variables)]),
        ]),
      );
      return { ...tables, [metricKey]: { ...depths, ...merged } };
    }, {});
}

function keepPublishedTables(scores, tables) {
  const keptVariables = (metricKey, depth, variables) =>
    Object.fromEntries(
      Object.entries(variables).filter(([variable]) => tables[metricKey]?.[depth]?.has(variable)),
    );
  return Object.fromEntries(
    Object.entries(scores)
      .map(([metricKey, score]) => [
        metricKey,
        {
          ...score,
          depths: Object.fromEntries(
            Object.entries(score.depths)
              .map(([depth, depthScore]) => [depth, { variables: keptVariables(metricKey, depth, depthScore.variables) }])
              .filter(([, depthScore]) => Object.keys(depthScore.variables).length > 0),
          ),
        },
      ])
      .filter(([, score]) => Object.keys(score.depths).length > 0),
  );
}

function removeYourScores(entry) {
  const versionData = parsedData.versions[entry.version];
  const regionData = versionData.regions[entry.region];
  delete regionData.challengers[entry.key];
  regionData.challenger_names = regionData.challenger_names.filter((name) => name !== entry.key);
  delete versionData.challenger_labels[entry.key];
  delete versionData.challenger_notes[entry.key];
  delete versionData.challenger_categories[entry.key];
  yourScoresEntries = yourScoresEntries.filter((other) => other !== entry);
}

function describeVersionComparison(fileVersion, comparedVersion) {
  if (fileVersion === comparedVersion) return "";
  return compareWithVersion === AUTOMATIC_COMPARISON
    ? ` Compared with the scores published for ${comparedVersion}, which are unchanged in ${fileVersion}.`
    : ` Compared with the scores of ${comparedVersion} although the file comes from OceanBench ${fileVersion}: the metrics may differ.`;
}

function describeYourScores(document, comparedVersion) {
  return (
    `${document.challenger}: ${document.lead_days_count} lead days.` +
    describeVersionComparison(document.oceanbench_version, comparedVersion)
  );
}

function injectYourScores(document, scores, versionData) {
  const key = yourScoresApi().yourScoresKey(document.challenger);
  const regionData = versionData.regions[document.region.id];
  regionData.challengers[key] = scores;
  regionData.challenger_names = [...regionData.challenger_names, key];
  versionData.challenger_labels = { ...versionData.challenger_labels, [key]: escapeAttribute(document.challenger) };
  versionData.challenger_notes = { ...versionData.challenger_notes, [key]: YOUR_SCORES_NOTE };
  versionData.challenger_categories = { ...versionData.challenger_categories, [key]: YOUR_SCORES_CATEGORY };
  return key;
}

function failure(text) {
  return { ok: false, text };
}

async function showYourScores(document, sourceUrl) {
  const errors = yourScoresApi().scoresFileErrors(document);
  if (errors.length > 0) return failure(`Not a valid scores file: ${errors.join("; ")}.`);
  const data = ensureParsedData();
  const versions = getVersions(data);
  const comparedVersion = yourScoresApi().comparedVersion(
    document.oceanbench_version,
    versions,
    data.compatible_versions || {},
    compareWithVersion,
  );
  if (!comparedVersion) {
    return failure(
      `No scores are published for OceanBench ${document.oceanbench_version} (published: ${versions.join(", ")}), ` +
        "and none are known to be unchanged in it. Choose a version in Compare with to compare anyway.",
    );
  }
  const key = yourScoresApi().yourScoresKey(document.challenger);
  const replacedEntry = yourScoresEntries.find((entry) => entry.key === key);
  if (!replacedEntry && yourScoresEntries.length >= YOUR_SCORES_MAXIMUM_COUNT) {
    return failure(`You can add up to ${YOUR_SCORES_MAXIMUM_COUNT} scores files. Remove one first.`);
  }
  const previousVersion = activeVersion;
  activeVersion = comparedVersion;
  await ensureActiveVersionLoaded();
  const versionData = getActiveVersionData(data);
  const regionData = versionData.regions[document.region.id];
  if (!regionData) {
    activeVersion = previousVersion;
    return failure(
      `Region "${document.region.id}" has no published scores in version ${comparedVersion} ` +
        `(published: ${Object.keys(versionData.regions).join(", ")}).`,
    );
  }
  if (replacedEntry) removeYourScores(replacedEntry);
  const tables = publishedTables(regionData);
  const scores = keepPublishedTables(yourScoresApi().scoresFileToModelScores(document, ""), tables);
  injectYourScores(document, scores, versionData);
  const entry = {
    key,
    version: comparedVersion,
    region: document.region.id,
    url: sourceUrl,
    message: describeYourScores(document, comparedVersion),
  };
  yourScoresEntries = [...yourScoresEntries, entry];
  activeRegion = document.region.id;
  activeTrack = trackKeyForChallenger(key);
  applyActiveVersion();
  renderAllTables();
  return { ok: true, text: `${entry.message} ${YOUR_SCORES_REMINDER}` };
}

function parseYourScoresText(text) {
  try {
    return { document: JSON.parse(text) };
  } catch {
    return { failureResult: failure("The file is not valid JSON.") };
  }
}

async function loadYourScoresText(text, sourceUrl) {
  const { document, failureResult } = parseYourScoresText(text);
  if (failureResult) return failureResult;
  try {
    return await showYourScores(document, sourceUrl);
  } catch (error) {
    console.error(error);
    return failure("The published scores of this version could not be loaded.");
  }
}

async function loadYourScoresFile(file) {
  if (file.size > YOUR_SCORES_MAXIMUM_BYTES) return failure("The file is larger than 20 MB.");
  return loadYourScoresText(await file.text(), null);
}

async function loadYourScoresFiles(files) {
  const results = [];
  for (const file of files) results.push(await loadYourScoresFile(file));
  return { ok: results.every((result) => result.ok), text: results.map((result) => result.text).join(" ") };
}

async function loadYourScoresUrl(url) {
  try {
    const response = await fetch(url);
    if (!response.ok) return failure(`Could not download the file: HTTP ${response.status}.`);
    return loadYourScoresText(await response.text(), url);
  } catch {
    return failure("Could not download the file. A file on S3 must be public and allow cross-origin reads (CORS).");
  }
}

function compareWithOptionsHtml() {
  const options = [
    { value: AUTOMATIC_COMPARISON, label: "Automatic, the published scores of the version of the file" },
    ...getVersions(ensureParsedData()).map((version) => ({ value: version, label: version })),
  ];
  return options
    .map(
      ({ value, label }) =>
        `<option value="${escapeAttribute(value)}"${value === compareWithVersion ? " selected" : ""}>${escapeAttribute(label)}</option>`,
    )
    .join("");
}

function yourScoresDialogElement() {
  const existing = document.getElementById("your-scores-dialog");
  if (existing) return existing;
  const dialog = document.createElement("dialog");
  dialog.id = "your-scores-dialog";
  dialog.innerHTML = `
    <form method="dialog" class="export-dialog-close"><button type="submit" aria-label="Close">&times;</button></form>
    <h3>Add your scores</h3>
    <p>Show up to ${YOUR_SCORES_MAXIMUM_COUNT} scores files written by <code>oceanbench evaluate</code> next to the published scores of the same OceanBench version and region.
    The files are read in your browser and are not uploaded.</p>
    <label class="your-scores-field">Compare with
      <select id="your-scores-compare-with">${compareWithOptionsHtml()}</select></label>
    <label class="your-scores-field">Scores files
      <input type="file" id="your-scores-file" accept=".json,application/json" multiple></label>
    <form id="your-scores-url-form" class="your-scores-field">
      <label for="your-scores-url">or a public URL</label>
      <input type="url" id="your-scores-url" placeholder="https://.../challenger.global.scores.json" required>
      <button type="submit" class="export-action export-action--primary">Load</button>
    </form>
    <p id="your-scores-status" role="status" aria-live="polite"></p>`;
  const status = dialog.querySelector("#your-scores-status");
  const report = (result) => {
    status.textContent = result.text;
    status.dataset.level = result.ok ? "success" : "error";
    if (result.ok) dialog.close();
  };
  dialog.querySelector("#your-scores-compare-with").addEventListener("change", (event) => {
    compareWithVersion = event.target.value;
  });
  dialog.querySelector("#your-scores-file").addEventListener("change", (event) => {
    const files = [...event.target.files];
    if (files.length > 0) loadYourScoresFiles(files).then(report);
  });
  dialog.querySelector("#your-scores-url-form").addEventListener("submit", (event) => {
    event.preventDefault();
    loadYourScoresUrl(dialog.querySelector("#your-scores-url").value.trim()).then(report);
  });
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });
  document.body.appendChild(dialog);
  return dialog;
}

function buildYourScoresChips() {
  const full = yourScoresEntries.length >= YOUR_SCORES_MAXIMUM_COUNT;
  const open =
    `<button type="button" class="selector-chip" data-your-scores="open" aria-haspopup="dialog"` +
    (full ? ` disabled title="Up to ${YOUR_SCORES_MAXIMUM_COUNT} scores files. Remove one to add another."` : "") +
    ">Add a scores file</button>";
  const removals = yourScoresEntries
    .map(
      (entry) =>
        `<button type="button" class="selector-chip active" data-your-scores="remove" data-your-scores-key="${escapeAttribute(entry.key)}" title="Remove ${escapeAttribute(displayName(entry.key))}">${displayName(entry.key)} &times;</button>`,
    )
    .join("");
  return `<div class="selector-chips" role="group" aria-label="Your scores">${open}${removals}</div>`;
}

function yourScoresDescription() {
  return yourScoresEntries.length === 0
    ? ""
    : `${yourScoresEntries.map((entry) => entry.message).join(" ")} ${YOUR_SCORES_REMINDER}`;
}

async function loadYourScoresFromLocation() {
  for (const url of requestedYourScoresUrls.slice(0, YOUR_SCORES_MAXIMUM_COUNT)) {
    const result = await loadYourScoresUrl(url);
    if (!result.ok) console.error(result.text);
  }
}

function buildRegionSelectorInnerHtml(regionIds, versionTracks, regionTracks) {
  if (regionIds.length === 0) return "";

  const regionChips = buildSelectorChips(
    (regionId) => regionLabels[regionId] || titleCase(regionId),
    regionIds,
    activeRegion,
    "data-region",
    "Evaluation region",
  );
  let controls = buildSelectorRow("Region", regionChips, regionMetadata[activeRegion]?.description);

  if (versionTracks.length > 1) {
    const trackChips = buildSelectorChips(
      (trackKey) => TRACK_LABELS[trackKey],
      versionTracks,
      activeTrack,
      "data-track",
      "Model resolution track",
      (trackKey) => !regionTracks.includes(trackKey),
    );
    controls += buildSelectorRow("Track", trackChips, TRACK_NOTES[activeTrack], "selector-description--track");
  }
  controls += buildSelectorRow("Lead days", buildLeadDaysChips(), "");
  controls += buildSelectorRow("Export", buildExportChips(), "");
  controls += buildSelectorRow("Your scores", buildYourScoresChips(), escapeAttribute(yourScoresDescription()));

  let markup = '<div id="region-globe" class="region-globe" aria-live="polite"></div>';
  markup += `<div class="region-selector-controls">${controls}</div>`;
  return markup;
}

function getVersionTracks(versionData) {
  const challengerNames = Object.values(versionData?.regions || {})
    .flatMap((region) => region.challenger_names || []);
  return getAvailableTracks(challengerNames);
}

function buildVersionSelectorInnerHtml(versions) {
  let markup = '<span class="version-selector-label">Evaluation version</span>';
  markup += '<select id="version-select" class="version-select" aria-label="Evaluation report version">';
  for (const version of versions) {
    const selected = version === activeVersion ? " selected" : "";
    markup += `<option value="${version}"${selected}>${version}</option>`;
  }
  markup += "</select>";
  markup += '<a class="version-changelog-link" href="https://github.com/mercator-ocean/oceanbench/blob/main/CHANGELOG.md" target="_blank" rel="noopener">Changelog</a>';
  return markup;
}

function renderVersionSelector(versions) {
  const wrapper = document.getElementById("all-scores");
  const existing = document.getElementById("version-selector");
  if (!wrapper || !versions || versions.length <= 1) {
    if (existing) existing.remove();
    return;
  }

  const versionSelector = existing || document.createElement("div");
  versionSelector.id = "version-selector";
  versionSelector.className = "version-selector";
  versionSelector.innerHTML = buildVersionSelectorInnerHtml(versions);

  if (!existing) {
    const anchor = document.getElementById("region-selector") || wrapper;
    anchor.parentNode.insertBefore(versionSelector, anchor);
  }
}

function renderRegionGlobe(regionIds) {
  if (!window.OceanBenchRegionGlobe) return;
  window.OceanBenchRegionGlobe.render({
    activeRegion,
    activeTrack,
    regionIds,
    regionLabels,
    regionMetadata,
  });
}

function renderRegionSelector(regionIds, versionTracks, regionTracks) {
  const existing = document.getElementById("region-selector");
  if (regionIds.length === 0) {
    if (existing) existing.remove();
    return;
  }

  const wrapper = document.getElementById("all-scores");
  if (!wrapper) return;

  const regionSelector = existing || document.createElement("div");
  regionSelector.id = "region-selector";
  regionSelector.innerHTML = buildRegionSelectorInnerHtml(regionIds, versionTracks, regionTracks);

  if (!existing) {
    wrapper.parentNode.insertBefore(regionSelector, wrapper);
  }

  renderRegionGlobe(regionIds);
}

function ensureHeaderElement() {
  const existing = document.getElementById("score-header");
  if (existing) return document.getElementById("score-controls");

  const wrapper = document.getElementById("all-scores");
  if (wrapper) {
    const stale = wrapper.querySelector(".controls:not(#score-controls)");
    if (stale) stale.remove();
  }

  const header = document.createElement("div");
  header.id = "score-header";

  const tabNavigation = document.createElement("nav");
  tabNavigation.id = "score-tabs";
  tabNavigation.setAttribute("aria-label", "Score sections");

  const controlsElement = document.createElement("div");
  controlsElement.id = "score-controls";
  controlsElement.className = "controls";

  header.appendChild(tabNavigation);
  header.appendChild(controlsElement);

  if (wrapper) {
    wrapper.insertBefore(header, wrapper.firstElementChild);
  }

  return controlsElement;
}

function getAvailableDepths(challengers, baseline, sections) {
  for (const sectionConfig of Object.values(sections)) {
    const depthScore = challengers[baseline]?.[sectionConfig.depth_metric];
    if (depthScore) {
      return Object.keys(depthScore.depths);
    }
  }
  return [];
}

function groupDepthsByVariables(baselineScore, depths) {
  const groups = [];
  for (const depth of depths) {
    const variables = Object.keys(baselineScore.depths[depth]?.variables || {});
    const signature = variables.join(",");
    const last = groups[groups.length - 1];
    if (last && last.signature === signature) {
      last.depths.push(depth);
    } else {
      groups.push({ signature, depths: [depth], variables });
    }
  }
  return groups;
}

function renderDepthMetric(
  challengers,
  challengerNames,
  regionId,
  metricKey,
  baseline,
  unifyVariables,
  depthGroupsConfig = null,
) {
  const baselineScore = challengers[baseline][metricKey];
  if (!baselineScore) return "";

  const depths = Object.keys(baselineScore.depths);
  const filteredDepths = showAllMode ? depths : depths.filter((depth) => selectedDepths.has(depth));
  const visibleDepths = filteredDepths.length > 0 ? filteredDepths : depths;
  const orderedNames = [
    baseline,
    ...challengerNames.filter(
      (name) => name !== baseline && challengers[name][metricKey],
    ),
  ];

  if (unifyVariables) {
    const seen = new Set();
    const allVariables = [];
    for (const depth of visibleDepths) {
      for (const variable of Object.keys(baselineScore.depths[depth]?.variables || {})) {
        if (!seen.has(variable)) {
          seen.add(variable);
          allVariables.push(variable);
        }
      }
    }
    const depthSets = visibleDepths.map(
      (d) => new Set(Object.keys(baselineScore.depths[d]?.variables || {})),
    );
    const commonVars = allVariables.filter((v) => depthSets.every((s) => s.has(v)));
    const partialVars = allVariables.filter((v) => !depthSets.every((s) => s.has(v)));
    const unionVariables = [...commonVars, ...partialVars];
    return renderDepthGroup(
      baselineScore, orderedNames, challengers, regionId, metricKey, visibleDepths, unionVariables, baseline,
    );
  }

  if (depthGroupsConfig) {
    const visibleDepthSet = new Set(visibleDepths);
    return depthGroupsConfig.map((group) => {
      const groupDepths = group.depths.filter((depth) => visibleDepthSet.has(depth));
      if (groupDepths.length === 0) return "";
      const groupVariables = group.variables.filter((variable) => groupDepths.some(
        (depth) => baselineScore.depths[depth]?.variables?.[variable],
      ));
      return renderDepthGroup(
        baselineScore,
        orderedNames,
        challengers,
        regionId,
        metricKey,
        groupDepths,
        groupVariables,
        baseline,
        group.show_depth_label || false,
        group.variable_sensors || {},
      );
    }).join("");
  }

  const depthGroups = groupDepthsByVariables(baselineScore, visibleDepths);
  return depthGroups.map((group) => renderDepthGroup(
    baselineScore, orderedNames, challengers, regionId, metricKey, group.depths, group.variables, baseline,
  )).join("");
}

function renderDepthGroup(
  baselineScore, orderedNames, challengers, regionId, metricKey, depths, variables, baseline, showDepthLabelForSingleDepth = false, variableSensors = {},
) {
  if (variables.length === 0 || depths.length === 0) return "";

  const referenceDepth = depths[0];
  const leadDays = getLeadDays(baselineScore, referenceDepth);
  const totalColumns = 1 + variables.length * leadDays.length;

  let thead = "<thead>";
  thead += `<tr><th class="model-col">Models</th>`;
  for (const variable of variables) {
    const sourceDepth = depths.find(
      (d) => baselineScore.depths[d]?.variables?.[variable],
    ) || referenceDepth;
    const unit = getUnit(baselineScore, sourceDepth, variable);
    const standardName = getStandardName(baselineScore, sourceDepth, variable);
    thead += `<th class="var-header" colspan="${leadDays.length}">${formatVariableHeader(variable, unit, standardName, metricKey, variableSensors[variable], baselineScore.activity)}</th>`;
  }
  thead += `</tr><tr><th class="model-col lead-day-label">Lead days</th>`;
  for (const variable of variables) {
    for (const day of leadDays) {
      thead += `<th class="lead-day">${day}</th>`;
    }
  }
  thead += "</tr></thead>";

  let tbody = "<tbody>";
  for (const depth of depths) {
    if (depths.length > 1 || showDepthLabelForSingleDepth) {
      tbody += `<tr class="depth-separator"><th class="depth-separator-cell">${depth}</th><td colspan="${totalColumns - 1}" style="border: none;"></td></tr>`;
    }
    const depthVariables = new Set(Object.keys(baselineScore.depths[depth]?.variables || {}));
    tbody += buildDataRows(
      orderedNames,
      challengers,
      regionId,
      metricKey,
      depth,
      variables,
      leadDays,
      baseline,
      depthVariables,
    );
  }
  tbody += "</tbody>";

  const isDepthTable = depths.length > 1;
  const tableClass = isDepthTable ? "score-table depth-table" : "score-table";
  const wrapperClass = isDepthTable
    ? "score-table-wrapper depth-table-wrapper"
    : "score-table-wrapper";
  return `<div class="${wrapperClass}"><table class="${tableClass}">${thead}${tbody}</table></div>`;
}

function renderCombinedFlatMetrics(
  challengers,
  challengerNames,
  regionId,
  metricKeys,
  baseline,
) {
  const metricSpecs = [];
  for (const metricKey of metricKeys) {
    const baselineScore = challengers[baseline][metricKey];
    if (!baselineScore || !baselineScore.depths.flat) continue;
    const variables = Object.keys(baselineScore.depths.flat.variables);
    const leadDays = getLeadDays(baselineScore, "flat");
    metricSpecs.push({ metricKey, variables, leadDays });
  }
  if (metricSpecs.length === 0) return "";

  const orderedNames = [
    baseline,
    ...challengerNames.filter((name) => {
      return (
        name !== baseline &&
        metricSpecs.some((spec) => challengers[name][spec.metricKey])
      );
    }),
  ];

  let thead = "<thead>";
  thead += `<tr><th class="model-col">Models</th>`;
  for (const { metricKey, variables, leadDays } of metricSpecs) {
    const baselineScore = challengers[baseline][metricKey];
    for (const variable of variables) {
      const unit = getUnit(baselineScore, "flat", variable);
      const standardName = getStandardName(baselineScore, "flat", variable);
      thead += `<th class="var-header" colspan="${leadDays.length}">${formatVariableHeader(variable, unit, standardName, metricKey)}</th>`;
    }
  }
  thead += "</tr>";

  thead += `<tr><th class="model-col lead-day-label">Lead days</th>`;
  for (const { variables, leadDays } of metricSpecs) {
    for (const variable of variables) {
      for (const day of leadDays) {
        thead += `<th class="lead-day">${day}</th>`;
      }
    }
  }
  thead += "</tr></thead>";

  const tbody =
    "<tbody>" +
    buildCombinedDataRows(orderedNames, challengers, regionId, metricSpecs, baseline) +
    "</tbody>";

  return `<div class="score-table-wrapper"><table class="score-table">${thead}${tbody}</table></div>`;
}

function renderMetricSection(
  containerId,
  depthMetric,
  flatMetrics,
  challengers,
  challengerNames,
  regionId,
  baseline,
  metricTitles,
  unifyVariables,
  depthGroups,
  controlled = false,
) {
  const container = document.getElementById(containerId);
  if (!container) return;

  let markup = "";

  markup += '<div class="depth-section">';
  const controlledTitle = showActivity ? ACTIVITY_LABEL : "Smoothing-controlled RMSD";
  markup += `<h3>${controlled ? controlledTitle : metricTitles[depthMetric]}</h3>`;
  markup += renderDepthMetric(
    challengers,
    challengerNames,
    regionId,
    depthMetric,
    baseline,
    unifyVariables,
    depthGroups,
  );
  markup += "</div>";

  const flatMarkup = renderCombinedFlatMetrics(
    challengers,
    challengerNames,
    regionId,
    flatMetrics,
    baseline,
  );
  if (flatMarkup) {
    markup += `<h3>Physically consistent diagnostic variables</h3>`;
    markup += flatMarkup;
  }

  container.innerHTML = markup;
}

function renderChallengerNotes(challengerNames) {
  const container = document.getElementById("challenger-notes");
  if (!container) return;
  container.innerHTML = buildChallengerNotesHtml(challengerNames);
}

function formatRgb(color) {
  return `rgb(${color[0]}, ${color[1]}, ${color[2]})`;
}

function formatTickLabel(value) {
  if (value === 0) return "0%";
  const formatted = Number.isInteger(value) ? `${value}` : value.toFixed(1).replace(/\.0$/, "");
  return value > 0 ? `+${formatted}%` : `${formatted}%`;
}

function updateColorLegend() {
  const legend = document.getElementById("color-legend");
  if (!legend) return;

  if (showActivity) {
    legend.innerHTML = activityLegendHtml();
    return;
  }

  const binCount = colorScaleEdges.length - 1;

  let binsHtml = "";
  for (let i = binCount - 1; i >= 0; i--) {
    binsHtml += `<span class="legend-bin" style="background:${formatRgb(getBinColor(i))}"></span>`;
  }

  let ticksHtml = "";
  for (let i = 0; i < colorScaleEdges.length; i++) {
    if (!isFinite(colorScaleEdges[i])) continue;
    const percent = ((binCount - i) / binCount) * 100;
    const label = formatTickLabel(colorScaleEdges[i]);
    ticksHtml += `<span class="legend-tick-label" style="left:${percent}%">${label}</span>`;
  }

  legend.innerHTML =
    `<span class="legend-label">Worse</span>` +
    `<span class="legend-bar-wrapper">` +
      `<span class="legend-bar">${binsHtml}</span>` +
      `<span class="legend-ticks">${ticksHtml}</span>` +
    `</span>` +
    `<span class="legend-label">Better</span>`;
}

function activityLegendHtml() {
  const samples = [0.4, 0.6, 0.8, 1, 1.25, 1.6, 2.5];
  const binsHtml = samples
    .map((activity) => `<span class="legend-bin" style="background:${formatRgb(getActivityColor(activity))}"></span>`)
    .join("");
  return (
    `<span class="legend-label">${ACTIVITY_LABEL}: 0.5</span>` +
    `<span class="legend-bar-wrapper"><span class="legend-bar">${binsHtml}</span></span>` +
    `<span class="legend-label">2</span>`
  );
}

function setupCellHighlight() {
  document.querySelectorAll(".score-table").forEach((table) => {
    table.addEventListener("mouseover", (event) => {
      const cell = event.target.closest("td");
      if (!cell || cell.classList.contains("no-var-cell") || cell.closest("tr").classList.contains("depth-separator")) return;
      cell.classList.add("highlight-cell");
      const modelCell = cell.parentElement.querySelector("th.model-col");
      if (modelCell) modelCell.classList.add("highlight-label");
      const columnIndex = cell.cellIndex;
      const lastHeadRow = table.querySelector("thead tr:last-child");
      if (lastHeadRow && lastHeadRow.cells[columnIndex]) {
        lastHeadRow.cells[columnIndex].classList.add("highlight-label");
      }
    });
    table.addEventListener("mouseout", (event) => {
      const cell = event.target.closest("td");
      if (!cell) return;
      table.querySelectorAll(".highlight-cell, .highlight-label").forEach((highlighted) => {
        highlighted.classList.remove("highlight-cell", "highlight-label");
      });
    });
  });
}

function updateStickyOffsets() {
  const header = document.getElementById("score-header");
  if (header) {
    const headerHeight = header.getBoundingClientRect().height;
    document.documentElement.style.setProperty("--controls-height", headerHeight + "px");
  }
}

// --- Floating header clone (narrow screens) ---

// Above this width the table head is read straight from the page.
const FLOATING_HEAD_MAX_WIDTH = 900;

// The table the current clone was built from, so it is only rebuilt when the
// columns it copies can have changed.
let floatingHeadSource = null;

function getFloatingHeadHost() {
  let host = document.getElementById("floating-thead");
  if (!host) {
    host = document.createElement("div");
    host.id = "floating-thead";
    host.setAttribute("aria-hidden", "true");
    document.body.appendChild(host);
  }
  return host;
}

function hideFloatingHead() {
  const host = document.getElementById("floating-thead");
  if (host) host.classList.remove("is-visible");
  floatingHeadSource = null;
}

// Force a rebuild, for when the column widths themselves have moved.
function resetFloatingHead() {
  hideFloatingHead();
  const host = document.getElementById("floating-thead");
  if (host) host.innerHTML = "";
}

function syncFloatingHeadScroll(wrapper) {
  if (!floatingHeadSource || !wrapper.contains(floatingHeadSource)) return;
  const host = document.getElementById("floating-thead");
  if (!host) return;
  host.scrollLeft = wrapper.scrollLeft;
}

// The table whose head has passed fully under the page header while the rest
// of its rows are still on screen. Waiting for the whole head keeps the copy
// from showing while a row of the real head is still visible beneath it.
function findTableUnderHeader(headerBottom) {
  let found = null;
  for (const wrapper of document.querySelectorAll(".score-table-wrapper")) {
    const table = wrapper.querySelector(".score-table");
    if (!table || !table.tHead || table.offsetParent === null) continue;
    const headRect = table.tHead.getBoundingClientRect();
    const tableRect = table.getBoundingClientRect();
    if (headRect.bottom <= headerBottom + 1 && tableRect.bottom > headerBottom + headRect.height) {
      found = { wrapper, table };
    }
  }
  return found;
}

// A deep copy of the head carrying the measured width of every live header
// cell, so the copy lines up with the columns underneath it.
function buildFloatingHead(host, table) {
  host.innerHTML = "";
  const clone = document.createElement("table");
  clone.className = table.className;
  clone.appendChild(table.tHead.cloneNode(true));
  host.appendChild(clone);

  const liveCells = table.tHead.querySelectorAll("th");
  const cloneCells = clone.querySelectorAll("th");
  liveCells.forEach((cell, index) => {
    const target = cloneCells[index];
    if (!target) return;
    const width = cell.getBoundingClientRect().width;
    target.style.width = `${width}px`;
    target.style.minWidth = `${width}px`;
    target.style.maxWidth = `${width}px`;
  });
  clone.style.width = `${table.getBoundingClientRect().width}px`;
  floatingHeadSource = table;
}

function updateFloatingHead() {
  if (window.innerWidth > FLOATING_HEAD_MAX_WIDTH) {
    hideFloatingHead();
    return;
  }
  const headerBottom = getStickyBottomOffset();
  const target = findTableUnderHeader(headerBottom);
  if (!target) {
    hideFloatingHead();
    return;
  }
  const host = getFloatingHeadHost();
  if (floatingHeadSource !== target.table) buildFloatingHead(host, target.table);

  const wrapperRect = target.wrapper.getBoundingClientRect();
  host.style.left = `${wrapperRect.left}px`;
  host.style.width = `${target.wrapper.clientWidth}px`;
  host.classList.add("is-visible");
  host.scrollLeft = target.wrapper.scrollLeft;
}

// Mark a scroll box that is already scrolled to its right edge so the fade
// hinting at more columns can be hidden there.
function setupScrollFade() {
  document.querySelectorAll(".score-table-wrapper").forEach((wrapper) => {
    const update = () => {
      const atEnd = wrapper.scrollLeft + wrapper.clientWidth >= wrapper.scrollWidth - 1;
      wrapper.classList.toggle("at-right-end", atEnd);
      syncFloatingHeadScroll(wrapper);
    };
    wrapper.addEventListener("scroll", update, { passive: true });
    update();
  });
}

function attachSelectorListeners() {
  document.querySelectorAll("#region-selector [data-all-lead-days]").forEach((button) => {
    button.addEventListener("click", () => {
      showAllLeadDays = button.dataset.allLeadDays === "true";
      applyActiveVersion();
      renderAllTables();
    });
  });
  document.querySelectorAll("#region-selector [data-export-format]").forEach((button) => {
    button.addEventListener("click", () => openExportDialog(button.dataset.exportFormat));
  });
  document.querySelectorAll("#region-selector [data-your-scores]").forEach((button) => {
    button.addEventListener("click", () => {
      if (button.dataset.yourScores === "open") {
        yourScoresDialogElement().showModal();
        return;
      }
      removeYourScores(yourScoresEntries.find((entry) => entry.key === button.dataset.yourScoresKey));
      applyActiveVersion();
      renderAllTables();
    });
  });
  document.querySelectorAll("#region-selector .selector-chip[data-region], #region-selector .selector-chip[data-track]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const { region, track } = chip.dataset;
      if (region && region !== activeRegion) {
        activeRegion = region;
        renderAllTables();
      } else if (track && track !== activeTrack) {
        activeTrack = track;
        selectedDepths = new Set();
        showAllMode = true;
        renderAllTables();
      }
    });
  });
}

function attachControlListeners() {
  const versionSelect = document.getElementById("version-select");
  if (versionSelect) {
    versionSelect.addEventListener("change", () => {
      const selectedVersion = versionSelect.value;
      if (!selectedVersion || selectedVersion === activeVersion) return;
      const previousVersion = activeVersion;
      activeVersion = selectedVersion;
      ensureActiveVersionLoaded()
        .catch((error) => {
          console.error(error);
          activeVersion = previousVersion;
        })
        .then(() => {
          applyActiveVersion();
          renderAllTables();
        });
    });
  }

  const baselineSelect = document.getElementById("baseline-select");
  if (baselineSelect) {
    baselineSelect.addEventListener("change", renderAllTables);
  }

  document.querySelectorAll(".display-toggle-btn[data-display]").forEach((button) => {
    button.addEventListener("click", () => {
      showPercentDiff = button.dataset.display === "percent-diff";
      renderAllTables();
    });
  });

  document.querySelectorAll(".display-toggle-btn[data-rmsd]").forEach((button) => {
    button.addEventListener("click", () => {
      showControlled = button.dataset.rmsd === "controlled";
      showActivity = button.dataset.rmsd === "activity";
      renderAllTables();
    });
  });

  const scaleInput = document.getElementById("scale-input");
  if (scaleInput) {
    function applyScale(value) {
      if (value > 0 && isFinite(value)) {
        maxScale = value;
        scaleInput.value = maxScale;
        colorScaleEdges = buildBinEdges(maxScale);
        renderTablesOnly();
      }
    }

    function snapScale(direction) {
      const current = maxScale;
      if (direction > 0) {
        const next = SCALE_SNAPS.find((v) => v > current);
        return next || current;
      }
      for (let i = SCALE_SNAPS.length - 1; i >= 0; i--) {
        if (SCALE_SNAPS[i] < current) return SCALE_SNAPS[i];
      }
      return current;
    }

    scaleInput.addEventListener("change", () => applyScale(Number(scaleInput.value)));

    scaleInput.addEventListener("input", () => {
      const enteredValue = Number(scaleInput.value);
      const direction = enteredValue > maxScale ? 1 : -1;
      applyScale(snapScale(direction));
    });

    scaleInput.addEventListener("wheel", (event) => {
      event.preventDefault();
      applyScale(snapScale(event.deltaY < 0 ? 1 : -1));
    }, { passive: false });

    scaleInput.addEventListener("keydown", (event) => {
      if (event.key === "ArrowUp" || event.key === "ArrowDown") {
        event.preventDefault();
        applyScale(snapScale(event.key === "ArrowUp" ? 1 : -1));
      }
    });
  }

  const allButton = document.querySelector('.depth-toggle-btn[data-depth="all"]');
  if (allButton) {
    allButton.addEventListener("click", () => {
      if (showAllMode) {
        showAllMode = false;
        selectedDepths = new Set();
      } else {
        showAllMode = true;
      }
      renderAllTables();
    });
  }

  let dragAction = null;

  function applyDragToButton(button) {
    const depth = button.dataset.depth;
    if (!depth || depth === "all") return;
    if (dragAction === "select") {
      if (showAllMode) {
        showAllMode = false;
        selectedDepths = new Set([depth]);
      } else {
        selectedDepths.add(depth);
      }
      button.classList.add("active");
    } else {
      if (!showAllMode) {
        selectedDepths.delete(depth);
        button.classList.remove("active");
      }
    }
    if (allButton) allButton.classList.toggle("active", showAllMode);
  }

  document.querySelectorAll(".depth-pills").forEach((container) => {
    container.addEventListener("mousedown", (event) => {
      const button = event.target.closest(".depth-toggle-btn");
      if (!button) return;
      event.preventDefault();
      const depth = button.dataset.depth;
      const isActive = !showAllMode && selectedDepths.has(depth);
      dragAction = isActive ? "deselect" : "select";
      applyDragToButton(button);
      document.addEventListener("mouseup", () => {
        dragAction = null;
        renderAllTables();
      }, { once: true });
    });
    container.addEventListener("mouseover", (event) => {
      if (!dragAction) return;
      const button = event.target.closest(".depth-toggle-btn");
      if (!button) return;
      applyDragToButton(button);
    });
  });
}

function ensureParsedData() {
  if (!parsedData) {
    const dataElement = document.getElementById("scores-data");
    if (!dataElement) return null;
    parsedData = JSON.parse(dataElement.textContent);
    const versions = getVersions(parsedData);
    if (!activeVersion || !versions.includes(activeVersion)) {
      activeVersion = resolveDefaultVersion(parsedData);
    }
    applyActiveVersion();
  }
  return parsedData;
}

function getVersions(data) {
  return data.version_order || Object.keys(data.versions || {});
}

function resolveDefaultVersion(data) {
  const versions = getVersions(data);
  return versions.includes(data.default_version) ? data.default_version : versions[0] || null;
}

function getActiveVersionData(data) {
  if (!data || !data.versions) return null;
  return data.versions[activeVersion] || null;
}

function loadVersionData(data, version) {
  return fetch(`${data.scores_directory}/${encodeURIComponent(version)}.json`)
    .then((response) => {
      if (!response.ok) throw new Error(`Scores of version ${version} unavailable: HTTP ${response.status}`);
      return response.json();
    })
    .then((versionData) => {
      data.versions[version] = versionData;
    });
}

function ensureActiveVersionLoaded() {
  const data = ensureParsedData();
  if (!data || !activeVersion || data.versions[activeVersion]) return Promise.resolve();
  return loadVersionData(data, activeVersion);
}

function applyActiveVersion() {
  const versionData = getActiveVersionData(parsedData);
  if (!versionData) return;
  challengerLabels = versionData.challenger_labels || {};
  challengerNotes = versionData.challenger_notes || {};
  challengerCategories = versionData.challenger_categories || {};
  regionLabels = versionData.region_labels || {};
  regionMetadata = versionData.region_metadata || {};
  const regionIds = versionData.region_order || Object.keys(versionData.regions || {});
  if (!activeRegion || !regionIds.includes(activeRegion)) {
    activeRegion = regionIds[0] || null;
  }
}

function getRegionIds(data) {
  const versionData = getActiveVersionData(data) || {};
  return versionData.region_order || Object.keys(versionData.regions || {});
}

function getCurrentRegionData(data) {
  const versionData = getActiveVersionData(data);
  if (!versionData || !activeRegion) return null;
  return versionData.regions?.[activeRegion] || null;
}

function resolveBaselineSelection(challengerNames, selectedBaseline, trackKey) {
  const trackChallengerNames = getTrackChallengerNames(challengerNames, trackKey);
  if (trackChallengerNames.length === 0) {
    return null;
  }
  if (selectedBaseline && trackChallengerNames.includes(selectedBaseline)) {
    return selectedBaseline;
  }
  const preferredBaseline = trackKey === "one_degree" ? "glo12_1_degree" : "glo12";
  if (trackChallengerNames.includes(preferredBaseline)) {
    return preferredBaseline;
  }
  return trackChallengerNames[0];
}

function resolveTrackSelection(challengerNames) {
  const availableTracks = getAvailableTracks(challengerNames);
  if (!availableTracks.includes(activeTrack)) {
    activeTrack = availableTracks[0] || "high_resolution";
  }
  return availableTracks;
}

function resolveTrackChallengerNames(challengerNames) {
  const availableTracks = resolveTrackSelection(challengerNames);
  return {
    availableTracks,
    trackChallengerNames: getTrackChallengerNames(challengerNames, activeTrack),
  };
}

function resolveBaselineSelectionForTrack(challengerNames, selectedBaseline) {
  if (selectedBaseline && challengerNames.includes(selectedBaseline)) {
    return selectedBaseline;
  }
  return resolveBaselineSelection(challengerNames, selectedBaseline, activeTrack);
}

function renderTablesOnly() {
  const data = ensureParsedData();
  if (!data) return;
  const regionData = getCurrentRegionData(data);
  if (!regionData) return;
  const { challengers, challenger_names: challengerNames } = regionData;
  if (!challengerNames || challengerNames.length === 0) return;
  const { metric_titles: metricTitles, sections } = data;
  const { trackChallengerNames } = resolveTrackChallengerNames(challengerNames);
  if (trackChallengerNames.length === 0) return;

  const existingSelect = document.getElementById("baseline-select");
  const baseline = resolveBaselineSelectionForTrack(trackChallengerNames, existingSelect?.value ?? selectedBaseline);
  if (!baseline) return;
  const visibleChallengerNames = visibleRowNames(trackChallengerNames, baseline);
  requestViewerManifests(visibleChallengerNames);

  for (const [sectionKey, sectionConfig] of Object.entries(sections)) {
    renderMetricSection(
      `${sectionKey}-scores`,
      sectionConfig.depth_metric,
      sectionConfig.flat_metrics,
      sectionChallengers(challengers, visibleChallengerNames, sectionConfig),
      visibleChallengerNames,
      activeRegion,
      baseline,
      metricTitles,
      !OBSERVATION_SECTIONS.has(sectionKey),
      sectionConfig.depth_groups || null,
      isSectionControlled(challengers, visibleChallengerNames, sectionConfig),
    );
  }

  renderChallengerNotes(visibleChallengerNames);
  updateColorLegend();
  setupCellHighlight();
  updateStickyOffsets();
  setupScrollFade();
  resetFloatingHead();
  updateFloatingHead();

  selectedBaseline = baseline;
  writeUrlState();
}

function renderAllTables() {
  const data = ensureParsedData();
  if (!data) return;
  const regionData = getCurrentRegionData(data);
  if (!regionData) return;
  const { challengers, challenger_names: challengerNames } = regionData;
  const { metric_titles: metricTitles, sections } = data;
  const regionIds = getRegionIds(data);
  if (!challengerNames || challengerNames.length === 0) return;
  const { availableTracks, trackChallengerNames } = resolveTrackChallengerNames(challengerNames);
  if (trackChallengerNames.length === 0) return;

  const existingSelect = document.getElementById("baseline-select");
  const baseline = resolveBaselineSelectionForTrack(trackChallengerNames, existingSelect?.value ?? selectedBaseline);
  if (!baseline) return;
  const visibleChallengerNames = visibleRowNames(trackChallengerNames, baseline);
  requestViewerManifests(visibleChallengerNames);
  const availableDepths = getAvailableDepths(challengers, baseline, sections);

  for (const [sectionKey, sectionConfig] of Object.entries(sections)) {
    renderMetricSection(
      `${sectionKey}-scores`,
      sectionConfig.depth_metric,
      sectionConfig.flat_metrics,
      sectionChallengers(challengers, visibleChallengerNames, sectionConfig),
      visibleChallengerNames,
      activeRegion,
      baseline,
      metricTitles,
      !OBSERVATION_SECTIONS.has(sectionKey),
      sectionConfig.depth_groups || null,
      isSectionControlled(challengers, visibleChallengerNames, sectionConfig),
    );
  }

  renderChallengerNotes(visibleChallengerNames);

  const versionTracks = getVersionTracks(getActiveVersionData(data));

  const controlsElement = ensureHeaderElement();
  const hasControlled = Object.values(sections).some((sectionConfig) =>
    hasControlledRows(challengers, visibleChallengerNames, sectionConfig),
  );
  controlsElement.innerHTML = buildControlsInnerHtml(trackChallengerNames, baseline, availableDepths, hasControlled);
  renderRegionSelector(regionIds, versionTracks, availableTracks);
  renderVersionSelector(getVersions(data));

  const tabNavigation = document.getElementById("score-tabs");
  if (tabNavigation) {
    tabNavigation.innerHTML = buildTabsInnerHtml(sections);
  }

  updateColorLegend();
  updateStickyOffsets();
  attachSelectorListeners();
  attachControlListeners();
  attachTabListeners();
  setActiveSection(activeSection);
  refreshScrollSpy();
  setupCellHighlight();
  setupScrollFade();
  resetFloatingHead();
  updateFloatingHead();

  defaultVersionValue = resolveDefaultVersion(data);
  defaultRegionValue = regionIds[0] || null;
  defaultBaselineValue = resolveBaselineSelectionForTrack(visibleChallengerNames, null);
  selectedBaseline = baseline;
  writeUrlState();
}

function applyUrlStateFromLocation() {
  const parameters = new URLSearchParams(window.location.search);
  requestedYourScoresUrls = parameters.getAll(YOUR_SCORES_URL_PARAMETER);
  compareWithVersion = parameters.get(COMPARE_WITH_URL_PARAMETER) || AUTOMATIC_COMPARISON;

  const versionParameter = parameters.get("version");
  if (versionParameter) activeVersion = versionParameter;

  const regionParameter = parameters.get("region");
  if (regionParameter) activeRegion = regionParameter;

  const trackParameter = parameters.get("track");
  if (trackParameter) activeTrack = trackParameter;

  const baselineParameter = parameters.get("baseline");
  if (baselineParameter) selectedBaseline = baselineParameter;

  const displayParameter = parameters.get("display");
  if (displayParameter) showPercentDiff = displayParameter === "percent";

  showControlled = parameters.get("rmsd") === "controlled";
  showActivity = parameters.get("rmsd") === "activity";

  const depthsParameter = parameters.get("depths");
  if (depthsParameter) {
    if (depthsParameter === "all") {
      showAllMode = true;
      selectedDepths = new Set();
    } else {
      showAllMode = false;
      selectedDepths = new Set(depthsParameter.split(",").filter((depth) => depth !== ""));
    }
  }

  showAllLeadDays = parameters.get(LEAD_DAYS_URL_PARAMETER) === ALL_LEAD_DAYS_VALUE;

  const scaleParameter = parameters.get("scale");
  if (scaleParameter) {
    const parsedScale = Number(scaleParameter);
    if (isFinite(parsedScale) && parsedScale > 0) {
      maxScale = parsedScale;
      colorScaleEdges = buildBinEdges(maxScale);
    }
  }
}

function writeUrlState() {
  if (!parsedData) return;
  const parameters = new URLSearchParams();

  if (activeVersion && activeVersion !== defaultVersionValue) {
    parameters.set("version", activeVersion);
  }
  if (activeRegion && activeRegion !== defaultRegionValue) {
    parameters.set("region", activeRegion);
  }
  if (activeTrack && activeTrack !== "high_resolution") {
    parameters.set("track", activeTrack);
  }
  if (selectedBaseline && selectedBaseline !== defaultBaselineValue) {
    parameters.set("baseline", selectedBaseline);
  }
  if (showPercentDiff) {
    parameters.set("display", "percent");
  }
  if (showControlled) {
    parameters.set("rmsd", "controlled");
  }
  if (showActivity) {
    parameters.set("rmsd", "activity");
  }
  if (!showAllMode && selectedDepths.size > 0) {
    const orderedDepths = [...selectedDepths].sort((first, second) => Number(first) - Number(second));
    parameters.set("depths", orderedDepths.join(","));
  }
  if (showAllLeadDays) {
    parameters.set(LEAD_DAYS_URL_PARAMETER, ALL_LEAD_DAYS_VALUE);
  }
  if (maxScale !== 80) {
    parameters.set("scale", `${maxScale}`);
  }
  const yourScoresUrls = yourScoresEntries.map((entry) => entry.url).filter((url) => url);
  yourScoresUrls.forEach((url) => parameters.append(YOUR_SCORES_URL_PARAMETER, url));
  if (yourScoresUrls.length > 0 && compareWithVersion !== AUTOMATIC_COMPARISON) {
    parameters.set(COMPARE_WITH_URL_PARAMETER, compareWithVersion);
  }

  const queryString = parameters.toString();
  const newRelativeUrl =
    window.location.pathname + (queryString ? `?${queryString}` : "") + window.location.hash;
  window.history.replaceState(null, "", newRelativeUrl);
}

function ensureTipElement() {
  let tip = document.getElementById("score-tip");
  if (!tip) {
    tip = document.createElement("div");
    tip.id = "score-tip";
    document.body.appendChild(tip);
  }
  return tip;
}

function closeTapTooltip() {
  const open = document.querySelector("[data-tip-open]");
  if (open) open.removeAttribute("data-tip-open");
  const tip = document.getElementById("score-tip");
  if (tip) tip.classList.remove("is-open");
}

function openTapTooltip(element) {
  const text = element.getAttribute("title");
  if (!text) return;
  const tip = ensureTipElement();
  tip.textContent = text;
  // A tap shows the score; the viewer link of a cell moves into the tooltip.
  const viewerLink = element.querySelector("a.viewer-cell-link");
  if (viewerLink) {
    const link = document.createElement("a");
    link.className = "score-tip-link";
    link.href = viewerLink.getAttribute("href");
    link.textContent = "Open in viewer";
    tip.appendChild(link);
  }
  tip.classList.add("is-open");
  element.setAttribute("data-tip-open", "");

  const rect = element.getBoundingClientRect();
  const width = tip.getBoundingClientRect().width;
  const left = Math.max(
    4,
    Math.min(
      rect.left + window.scrollX + rect.width / 2 - width / 2,
      window.scrollX + document.documentElement.clientWidth - width - 4,
    ),
  );
  tip.style.left = `${left}px`;
  tip.style.top = `${rect.bottom + window.scrollY + 4}px`;
}

let tapTooltipClicksAttached = false;
let lastPointerType = "";

function attachTapTooltips() {
  document.addEventListener("pointerdown", (event) => (lastPointerType = event.pointerType), { capture: true });
  // Desktop clicks must not open the tooltip, so wait for a real touch unless the
  // device reports that it has no hover at all.
  if (!window.matchMedia("(hover: none)").matches) {
    document.addEventListener(
      "pointerdown",
      (event) => {
        if (event.pointerType === "touch" || event.pointerType === "pen") {
          attachTapTooltipClicks();
        }
      },
      { capture: true },
    );
    return;
  }
  attachTapTooltipClicks();
}

function attachTapTooltipClicks() {
  if (tapTooltipClicksAttached) return;
  tapTooltipClicksAttached = true;
  document.addEventListener("click", (event) => {
    const target = event.target.closest(
      ".score-table td.score-value-cell, .challenger-note-marker, .your-scores-marker, .score-table .standard-name[title]",
    );
    if (!target) {
      closeTapTooltip();
      return;
    }
    // On a device with both touch and a mouse, only a touch or pen tap trades a cell's
    // viewer link for the tooltip; a mouse click or the keyboard (detail 0) follows it.
    const viewerLink = event.target.closest("a.viewer-cell-link");
    if (viewerLink && (event.detail === 0 || !["touch", "pen"].includes(lastPointerType))) return;
    if (target.classList.contains("challenger-note-marker") || target.classList.contains("your-scores-marker") || viewerLink) {
      event.preventDefault();
    }
    const wasOpen = target.hasAttribute("data-tip-open");
    closeTapTooltip();
    if (!wasOpen) openTapTooltip(target);
  });
}

function init() {
  if (!document.getElementById("scores-data")) return;
  const initialSection = readSectionFromHash();
  if (initialSection) {
    activeSection = initialSection;
  }
  applyUrlStateFromLocation();
  ensureActiveVersionLoaded()
    .catch((error) => {
      console.error(error);
      activeVersion = resolveDefaultVersion(parsedData);
    })
    .then(() => {
      applyActiveVersion();
      renderAllTables();
      loadYourScoresFromLocation();
      if (initialSection) {
        navigateToSection(initialSection, { replaceHistory: true, updateHash: true });
      }
    });

  window.addEventListener("hashchange", () => {
    const newSection = readSectionFromHash();
    if (newSection) {
      navigateToSection(newSection, { updateHash: false });
    }
  });

  window.addEventListener("scroll", scheduleScrollSpyRefresh, { passive: true });
  attachTapTooltips();
  loadViewerCatalog();

  let wasDark = document.body.classList.contains("quarto-dark");
  new MutationObserver(() => {
    const isDark = document.body.classList.contains("quarto-dark");
    if (isDark !== wasDark) {
      wasDark = isDark;
      renderAllTables();
    }
  }).observe(document.body, {
    attributes: true,
    attributeFilter: ["class"],
  });

  const header = document.getElementById("quarto-header")
    || document.querySelector(".headroom");
  if (header) {
    const navbar = header.querySelector(".navbar") || header;
    const syncHeaderState = () => {
      const hidden = header.classList.contains("headroom--unpinned");
      document.body.classList.toggle("nav-hidden", hidden);
      updateStickyOffsets();
      refreshScrollSpy();
    };
    document.documentElement.style.setProperty("--navbar-full-height", `${navbar.offsetHeight}px`);
    syncHeaderState();

    new MutationObserver(() => {
      syncHeaderState();
    }).observe(header, { attributes: true, attributeFilter: ["class"] });

    window.addEventListener("resize", () => {
      document.documentElement.style.setProperty("--navbar-full-height", `${navbar.offsetHeight}px`);
      resetFloatingHead();
      syncHeaderState();
    });
  } else {
    window.addEventListener("resize", () => {
      updateStickyOffsets();
      resetFloatingHead();
      refreshScrollSpy();
    });
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
