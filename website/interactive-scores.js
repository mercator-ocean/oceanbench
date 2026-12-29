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
const DEFAULT_SCALE = 80;
let maxScale = DEFAULT_SCALE;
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
  /*
   * The dark scale steps in lightness as well as hue: each step away from the
   * middle is lighter and more saturated, a blue better side and a red worse
   * one. One light text colour stays readable (above 4.5:1) on every cell.
   */
  darkBlue: { end: [52, 110, 188], mid: [38, 76, 126] },
  darkRed: { mid: [108, 50, 60], end: [178, 64, 64] },
};

const DARK_CELL_TEXT = "#e6edf3";

function isDarkMode() {
  return document.body.classList.contains("quarto-dark");
}

// The middle of the scale is the colour of the card, a hexadecimal token of styles.css.
function cardColor() {
  const color = getComputedStyle(document.body).getPropertyValue("--ob-surface").trim();
  return [1, 3, 5].map((start) => parseInt(color.slice(start, start + 2), 16));
}

function getPaletteColors() {
  const [blue, red] = isDarkMode() ? [PALETTE.darkBlue, PALETTE.darkRed] : [PALETTE.blue, PALETTE.red];
  return [blue.end, blue.mid, cardColor(), red.mid, red.end];
}

let selectedDepths = new Set();
let showPercentDiff = false;
let parsedData = null;
let challengerLabels = {};
let challengerNotes = {};
let challengerSources = {};
let challengerCategories = {};
let regionLabels = {};
let regionMetadata = {};
let activeTrack = "high_resolution";
let activeRegion = null;
let activeVersion = null;

let selectedBaseline = null;
let defaultVersionValue = null;
let defaultRegionValue = null;
let defaultBaselineValue = null;


const TRACK_LABELS = {
  high_resolution: "High resolution",
  one_degree: "1 degree",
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

function getLeadDays(scoreData, depth, variable) {
  const allDays = Object.keys(scoreData.depths[depth].variables[variable].data);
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

function sourceTagHtml(name) {
  const source = challengerSources[name];
  return source ? ` <span class="challenger-source-tag">${escapeAttribute(source)}</span>` : "";
}

function nameMarksHtml(name) {
  const note = challengerNote(name);
  return (note ? noteMarkerHtml(name, note) : "") + sourceTagHtml(name);
}

function displayNameHtml(name) {
  return displayName(name) + nameMarksHtml(name);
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
  return challengerCategories[name] === "baseline";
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

let standardNameDefinitions = null;

function standardNameDefinition(standardName) {
  standardNameDefinitions ??= JSON.parse(
    document.getElementById("cf-standard-name-definitions")?.textContent || "{}",
  );
  return standardNameDefinitions[standardName] || "";
}

// Two digits more than the cell, to tell apart scores that look equal.
function cellTooltip({ variable, unit, factor, digits }, day, value, referenceValue, isBaseline, baselineName) {
  const shownValue = (value * factor).toFixed(digits + 2);
  let tooltip = `${titleCase(variable)}, lead day ${day}\nValue: ${shownValue} ${unit}`;
  if (!isBaseline && referenceValue !== null) {
    tooltip += `\nvs ${displayName(baselineName)}: ${formatPercentDiff(referenceValue, value)}`;
  }
  return tooltip;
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

function exampleScoreSelection() {
  const challengers = getCurrentRegionData(parsedData)?.challengers || {};
  const challengerName = Object.keys(challengers).find(
    (name) => trackKeyForChallenger(name) === activeTrack && !isReferenceBaseline(name),
  );
  const candidates = Object.keys(COMPARISON_LABELS).map((comparison) => {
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

function exportFormatLabel(exportFormat) {
  return exportFormat === "csv" ? "CSV" : titleCase(exportFormat);
}

function buildExportPrimaryActionHtml(exportFormat) {
  const url = scoresExportUrl(exportFormat);
  return exportFormat === "zarr"
    ? `<button type="button" class="export-action export-action--primary export-copy-button" data-copy-text="${url}">Copy the Zarr store URL</button>`
    : `<a class="export-action export-action--primary" href="${url}" download>Download ${exportFormatLabel(exportFormat)}</a>`;
}

function buildExportDataExplorerLinkHtml(exportFormat) {
  return EXPLORABLE_EXPORT_FORMATS.includes(exportFormat)
    ? `<a class="export-action" href="${dataExplorerUrl(exportFormat)}" target="_blank" rel="noopener">Open in EDITO Data Explorer</a>`
    : "";
}

function buildExportDialogInnerHtml(exportFormat) {
  const formatButtons = EXPORT_FORMATS.map(
    (format) =>
      `<button type="button" data-export-format="${format}" aria-pressed="${format === exportFormat}">${exportFormatLabel(format)}</button>`,
  );
  const context = `${activeVersion} · ${regionLabels[activeRegion] || activeRegion} · ${TRACK_LABELS[activeTrack]}`;
  return `
    <form method="dialog" class="export-dialog-close"><button type="submit" aria-label="Close">&times;</button></form>
    <h3>Download the scores</h3>
    <p class="export-dialog-context">${context}</p>
    <div class="option-buttons">${formatButtons.join("")}</div>
    <p>${EXPORT_FORMAT_DESCRIPTIONS[exportFormat]} Sea level is in m and currents in m/s.</p>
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
    const { exportFormat } = event.target.dataset;
    if (!exportFormat) return;
    openExportDialog(exportFormat);
    dialog.querySelector(`[data-export-format="${exportFormat}"]`).focus();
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
  if (!dialog.open) dialog.showModal();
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

function yourScoresDescription() {
  return yourScoresEntries.length === 0
    ? ""
    : `${yourScoresEntries.map((entry) => entry.message).join(" ")} ${YOUR_SCORES_REMINDER}`;
}

async function loadYourScoresFromLocation() {
  for (const url of requestedYourScoresUrls.slice(0, YOUR_SCORES_MAXIMUM_COUNT)) {
    const result = await loadYourScoresUrl(url);
    if (!result.ok) document.getElementById("your-scores-message").textContent = `${url}: ${result.text}`;
  }
}

function getVersionTracks(versionData) {
  const challengerNames = Object.values(versionData?.regions || {})
    .flatMap((region) => region.challenger_names || []);
  return getAvailableTracks(challengerNames);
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
  challengerSources = versionData.challenger_sources || {};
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
  // The first model of the scores is the default baseline.
  return trackChallengerNames.find((name) => !isReferenceBaseline(name)) || trackChallengerNames[0];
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

// The variables in the order of the page, one line each. The variables of one group
// share one entry of the bar. A variable that is not listed here gets a topic of its
// own at the end, so that no score can disappear.
const TOPICS = [
  { id: "temperature", title: "Temperature", variables: ["temperature"], icon: "M14.5 14.6V5a2.5 2.5 0 0 0-5 0v9.6a4.4 4.4 0 1 0 5 0zM12 9v9" },
  { id: "salinity", title: "Salinity", variables: ["salinity"], icon: "M12 3s6.5 6.4 6.5 11a6.5 6.5 0 0 1-13 0C5.5 9.4 12 3 12 3zM9.5 14h.01M12 17h.01M14 13h.01" },
  { id: "sea-level", title: "Sea level", variables: ["sea surface height", "sea level anomaly"], icon: "M2 18c2.5 0 2.5-2 5-2s2.5 2 5 2 2.5-2 5-2 2.5 2 5 2M12 12V3M9 6l3-3 3 3M9.5 9.5 12 12l2.5-2.5" },
  { id: "eastward-current", group: "Currents", title: "Eastward current", variables: ["zonal current"], icon: "M3 12h17M14 6l6 6-6 6M3 6.500h6M3 17.500h6" },
  { id: "northward-current", group: "Currents", title: "Northward current", variables: ["meridional current"], icon: "M12 21V4M6 10l6-6 6 6M6.5 21v-6M17.5 21v-6" },
  { id: "eastward-geostrophic-current", group: "Geostrophic currents", title: "Eastward geostrophic current", source: "Computed from the sea surface height", variables: ["zonal geostrophic current"], icon: "M12 12a2 2 0 1 1 2 2c-3 0-5-1.5-5-4.500S11.5 5 14 5c4 0 7 3 7 7M12 12a7 7 0 0 1-9 6M14 20h7M18.5 17.5 21 20l-2.5 2.5" },
  { id: "northward-geostrophic-current", group: "Geostrophic currents", title: "Northward geostrophic current", source: "Computed from the sea surface height", variables: ["meridional geostrophic current"], icon: "M10 13a2 2 0 1 1 2 2c-3 0-5-1.5-5-4.500S9.5 6 12 6c3 0 5 2 5 5M10 13a7 7 0 0 1-7 7M20.5 21v-8M18 15.500l2.5-2.5 2.5 2.5" },
  { id: "mixed-layer-depth", title: "Mixed layer depth", source: "Computed from temperature and salinity", variables: ["mixed layer depth"], icon: "M2 6c2.5 0 2.5-2 5-2s2.5 2 5 2 2.5-2 5-2 2.5 2 5 2M12 9v8M9.5 14.5 12 17l2.5-2.5M3 21h18" },
  { id: "drift", title: "Trajectories", method: { title: "Deviation of Lagrangian trajectories", id: "deviation-of-lagrangian-trajectories-compared-to-glorys-reanalysis" }, variables: ["lagrangian trajectory deviation"], icon: "M3 19a2 2 0 1 0 4 0a2 2 0 1 0 -4 0M7.5 18.500C14 17.5 9 9.5 15 8M15 6.5a3 3 0 1 0 6 0a3 3 0 1 0 -6 0" },
];
const OTHER_ICON = "M2 8c2.5 0 2.5-2 5-2s2.5 2 5 2 2.5-2 5-2 2.5 2 5 2M2 13c2.5 0 2.5-2 5-2s2.5 2 5 2 2.5-2 5-2 2.5 2 5 2M2 18c2.5 0 2.5-2 5-2s2.5 2 5 2 2.5-2 5-2 2.5 2 5 2";

// Their errors are a few centimetres. The exports and the API keep metres.
const VARIABLES_IN_CENTIMETRES = [
  "sea surface height",
  "sea level anomaly",
  "zonal current",
  "meridional current",
  "zonal geostrophic current",
  "meridional geostrophic current",
];

// What the forecasts are compared with, in the order of the page.
const COMPARISON_LABELS = {
  observations: "observations",
  reanalysis: "GLORYS reanalysis",
};

const SENSORS = {
  "argo-profiler": { label: "Argo floats", icon: "M12 1.500v6M1.5 6c1.5 0 1.5-1.2 3-1.200S6 6 7.5 6s1.5-1.2 3-1.200M13.5 6c1.5 0 1.5-1.2 3-1.200s1.5 1.2 3 1.2 1.5-1.2 3-1.2M10 7.5h4v10h-4zM12 18v4M9.5 19.5 12 22l2.5-2.5" },
  "drifter-buoy": { label: "drifters", icon: "M9 5a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M1.5 6c1.5 0 1.5-1.2 3-1.200S6 6 7.5 6M16.5 6c1.5 0 1.5-1.2 3-1.200S21 6 22.5 6M12 8v5M9.5 13h5v9h-5zM9.5 16h5M9.5 19h5" },
  satellite: { label: "satellite altimetry", icon: "m13.5 6.5-3.1-3.100a1.2 1.2 0 0 0-1.8 0L6.4 5.600a1.2 1.2 0 0 0 0 1.800l3.1 3.100M16.5 7.5 19 5M17.5 10.500l3.1 3.100a1.2 1.2 0 0 1 0 1.800l-2.3 2.200a1.2 1.2 0 0 1-1.7 0l-3.1-3.100M9 21a6 6 0 0 0-6-6M9.4 10.600a1.2 1.2 0 0 0 0 1.800l2.2 2.200a1.2 1.2 0 0 0 1.8 0l4.2-4.200a1.2 1.2 0 0 0 0-1.800l-2.2-2.200a1.2 1.2 0 0 0-1.8 0z" },
};
const MODEL_ICON = "M2.5 12a9.5 9.5 0 1 0 19 0a9.5 9.5 0 1 0 -19 0M7.7 12a4.3 9.5 0 1 0 8.6 0a4.3 9.5 0 1 0 -8.6 0M2.5 12h19M4 7h16M4 17h16";

const BASELINE_IN_BAR_MINIMUM_WIDTH = 1230;

// Sizes in pixels of the tables on a laptop.
const SMALLEST_MODEL_COLUMN_WIDTH = 104;
const LARGEST_MODEL_COLUMN_WIDTH = 190;
const DEPTH_GAP = 12;
const TABLE_GAP = 40;
const SMALLEST_CELL_WIDTH = 39;
// A table does not stretch over empty space, so that a score has about the same size in all tables.
const LARGEST_CELL_WIDTH = 56;
const CARD_GAP = 24;
const SMALLEST_HALF_CARD_WIDTH = 480;
const CHARACTER_WIDTH = 9;
const SMALLEST_PHONE_COLUMN_WIDTH = 36;

function depthLabel(depth) {
  return depth === FLAT_DEPTH_KEY ? "" : depth.replace("-", " to ").replace(/(\d)m$/, "$1 m");
}

function compareDepths(first, second) {
  return (parseFloat(first) || 0) - (parseFloat(second) || 0) || (first === "Surface" ? -1 : 1);
}

function displayedDepths(score) {
  const depths = Object.keys(score.depths).sort(compareDepths);
  const chosenDepths = depths.filter((depth) => selectedDepths.has(depth));
  return chosenDepths.length > 0 ? chosenDepths : depths;
}

function findSensor(sectionConfig, depth, variable) {
  const group = (sectionConfig.depth_groups || []).find(
    ({ depths, variables }) => depths.includes(depth) && variables.includes(variable),
  );
  return SENSORS[group?.variable_sensors?.[variable]] || null;
}

// One series is one variable at one depth, compared with one reference. It is listed
// as soon as one of the models has a score for it.
function listSeries(models, sections) {
  return Object.keys(COMPARISON_LABELS).flatMap((comparison) => {
    const sectionConfig = sections[comparison];
    return [sectionConfig.depth_metric, ...sectionConfig.flat_metrics].flatMap((metricKey) => {
      const scores = models.map((model) => model[metricKey]).filter(Boolean);
      const depths = [...new Set(scores.flatMap(displayedDepths))].sort(compareDepths);
      return depths.flatMap((depth) => {
        const variables = new Set(scores.flatMap((score) => Object.keys(score.depths[depth]?.variables || {})));
        return [...variables].map((variable) => {
          const score = scores.find((candidate) => candidate.depths[depth]?.variables[variable]);
          return {
            comparison,
            metricKey,
            depth,
            variable,
            ...shownUnit(variable, getUnit(score, depth, variable)),
            standardName: getStandardName(score, depth, variable),
            sensor: findSensor(sectionConfig, depth, variable),
            days: getLeadDays(score, depth, variable),
          };
        });
      });
    });
  });
}

function shownUnit(variable, unit) {
  return VARIABLES_IN_CENTIMETRES.includes(variable) && unit.startsWith("m")
    ? { unit: `c${unit}`, factor: 100, digits: 1 }
    : { unit, factor: 1, digits: unit === "km" ? 1 : 2 };
}

function groupByTopic(seriesList) {
  const listedVariables = TOPICS.flatMap((topic) => topic.variables);
  const otherVariables = [...new Set(seriesList.map(({ variable }) => variable))].filter(
    (variable) => !listedVariables.includes(variable),
  );
  const otherTopics = otherVariables.map((variable) => ({
    id: variable.replace(/\W+/g, "-"),
    title: titleCase(variable),
    variables: [variable],
  }));
  return [...TOPICS, ...otherTopics]
    .map((topic) => ({
      ...topic,
      series: seriesList.filter(({ variable }) => topic.variables.includes(variable)),
    }))
    .filter((topic) => topic.series.length > 0);
}

function resolveDisplayedScores() {
  const data = ensureParsedData();
  const regionData = data && getCurrentRegionData(data);
  if (!regionData) return null;
  const { challengers, challenger_names: challengerNames } = regionData;
  const { availableTracks, trackChallengerNames } = resolveTrackChallengerNames(challengerNames || []);
  const baseline = resolveBaselineSelection(trackChallengerNames, selectedBaseline, activeTrack);
  if (!baseline) return null;
  const names = [baseline, ...visibleRowNames(trackChallengerNames, baseline).filter((name) => name !== baseline)];
  return {
    challengers,
    baseline,
    defaultBaseline: resolveBaselineSelection(trackChallengerNames, null, activeTrack),
    availableTracks,
    trackChallengerNames,
    names,
    topics: groupByTopic(listSeries(names.map((name) => challengers[name]), data.sections)),
  };
}

function seriesValue(displayed, series, name, day) {
  return getValue(displayed.challengers[name][series.metricKey], series.depth, series.variable, day);
}

function isSmallest(displayed, series, name, day) {
  const values = displayed.names
    .map((other) => seriesValue(displayed, series, other, day))
    .filter((value) => value !== null);
  return seriesValue(displayed, series, name, day) === Math.min(...values);
}

function scoreText(displayed, series, name, day) {
  const value = seriesValue(displayed, series, name, day);
  if (value === null) return "-";
  const reference = seriesValue(displayed, series, displayed.baseline, day);
  return showPercentDiff && name !== displayed.baseline && reference !== null
    ? formatPercentDiffForCell(reference, value)
    : (value * series.factor).toFixed(series.digits);
}

function scoreCellHtml(displayed, series, name, day, className) {
  const value = seriesValue(displayed, series, name, day);
  if (value === null) {
    return `<td class="score-value-cell no-forecast ${className}" title="No forecast at day ${day}">-</td>`;
  }
  const isBaseline = name === displayed.baseline;
  const reference = seriesValue(displayed, series, displayed.baseline, day);
  const isCompared = !isBaseline && reference !== null;
  const style = isCompared ? ` style="${getCellStyle(reference, value)}"` : "";
  const text = scoreText(displayed, series, name, day);
  const tooltip = cellTooltip(series, day, value, reference, isBaseline, displayed.baseline);
  return `<td class="score-value-cell ${className}"${style} title="${escapeAttribute(tooltip)}">${isSmallest(displayed, series, name, day) ? `<b>${text}</b>` : text}</td>`;
}

function splitEvenly(items, maximumSize) {
  const size = Math.ceil(items.length / Math.ceil(items.length / maximumSize));
  const parts = [];
  for (let start = 0; start < items.length; start += size) parts.push(items.slice(start, start + size));
  return parts;
}

function isPhonePage() {
  return window.matchMedia("(max-width: 759px)").matches;
}

function pageWidth() {
  return document.getElementById("score-sections").clientWidth;
}

function iconHtml(path) {
  return `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"/></svg>`;
}

// One entry for each comparison of a variable, with one series for each depth.
function topicComparisons(topic) {
  return Object.keys(COMPARISON_LABELS).map((comparison) => ({
    id: `${topic.id}-${comparison}`,
    comparison,
    seriesList: topic.series.filter((series) => series.comparison === comparison),
  })).filter(({ seriesList }) => seriesList.length > 0);
}

// Few models stand in columns on a phone. More of them stand in rows, as on a laptop.
function hasModelsInColumns(displayed) {
  return isPhonePage() && cardWidth() / (displayed.names.length + 1) >= SMALLEST_PHONE_COLUMN_WIDTH;
}

function modelColumnWidth(displayed) {
  const longestName = Math.max(...displayed.names.map((name) => displayNameText(name).length));
  const largestWidth = Math.min(LARGEST_MODEL_COLUMN_WIDTH, cardWidth() / 3);
  return Math.min(largestWidth, Math.max(SMALLEST_MODEL_COLUMN_WIDTH, longestName * CHARACTER_WIDTH));
}

// The least room that a number needs.
function smallestCellWidth(displayed, topic) {
  const textLengths = topic.series.flatMap((series) =>
    displayed.names.flatMap((name) => series.days.map((day) => scoreText(displayed, series, name, day).length)),
  );
  return Math.max(SMALLEST_CELL_WIDTH, Math.max(...textLengths) * CHARACTER_WIDTH);
}

function tableWidth(seriesList, modelWidth, cellWidth) {
  return seriesList.reduce((sum, { days }) => sum + DEPTH_GAP + days.length * cellWidth, modelWidth);
}

// Cuts the tables in lines so that every number has room. A table with too many
// depths goes on in the next line, and small tables share a line.
function tableLines(displayed, topic, roomWidth) {
  const cellWidth = smallestCellWidth(displayed, topic);
  const modelWidth = modelColumnWidth(displayed);
  const lines = [];
  let freeWidth = 0;
  topicComparisons(topic).forEach(({ seriesList, ...comparison }) => {
    const widestDepth = Math.max(...seriesList.map((series) => tableWidth([series], 0, cellWidth)));
    const mostDepths = Math.floor((roomWidth - modelWidth) / widestDepth);
    splitEvenly(seriesList, Math.max(1, mostDepths)).forEach((depths, index) => {
      const width = tableWidth(depths, modelWidth, cellWidth);
      const largestWidth = tableWidth(depths, modelWidth, Math.max(cellWidth, LARGEST_CELL_WIDTH));
      const table = { ...comparison, seriesList: depths, isFirst: index === 0, modelWidth, width, largestWidth };
      if (width > freeWidth) {
        lines.push([]);
        freeWidth = roomWidth;
      }
      lines[lines.length - 1].push(table);
      freeWidth -= width + TABLE_GAP;
    });
  });
  return lines;
}

function cardPadding() {
  const card = document.querySelector(".score-card");
  const { paddingLeft, paddingRight } = card ? getComputedStyle(card) : {};
  return (parseFloat(paddingLeft) || 0) + (parseFloat(paddingRight) || 0);
}

// The room for the tables in a card, without its padding.
function cardWidth() {
  return pageWidth() - cardPadding();
}

function halfCardWidth() {
  return (pageWidth() - CARD_GAP) / 2 - cardPadding();
}

// A variable with one small table does not need the whole page.
function fitsHalfCard(displayed, topic) {
  const lines = tableLines(displayed, topic, halfCardWidth());
  return halfCardWidth() >= SMALLEST_HALF_CARD_WIDTH && lines.length === 1 && lines[0].length === 1;
}

// Two small cards share a row. The variables of one group stay together.
function cardRows(displayed) {
  const groups = [];
  displayed.topics.forEach((topic) => {
    const lastGroup = groups[groups.length - 1];
    if (topic.group && lastGroup?.[0].group === topic.group) lastGroup.push(topic);
    else groups.push([topic]);
  });
  const rows = [];
  groups.forEach((topics) => {
    const lastRow = rows[rows.length - 1];
    const areSmall = topics.every((topic) => fitsHalfCard(displayed, topic));
    if (!areSmall) rows.push(...topics.map((topic) => [topic]));
    else if (topics.length === 1 && lastRow?.length === 1 && fitsHalfCard(displayed, lastRow[0])) lastRow.push(topics[0]);
    else rows.push(...splitEvenly(topics, 2));
  });
  return rows;
}

function comparisonTitleHtml(topic, { comparison, seriesList, isFirst }) {
  const sensors = [...new Set(seriesList.map(({ sensor }) => sensor).filter(Boolean))];
  const title = sensors.length > 0 ? sensors.map((sensor) => sensor.label).join(" and ") : `the ${COMPARISON_LABELS[comparison]}`;
  const icons = sensors.length > 0 ? sensors.map((sensor) => sensor.icon) : [MODEL_ICON];
  const variable = topic.variables.length > 1 ? ` <small>${seriesList[0].variable}</small>` : "";
  return `<h3>${icons.map(iconHtml).join("")}<span>Compared with <b>${title}</b>${isFirst ? "" : ", deeper levels"}${variable}</span></h3>`;
}

function depthTitleHtml(topic, series) {
  const sensors = new Set(topic.series.map(({ sensor }) => sensor).filter(Boolean));
  const sensor = series.sensor && sensors.size > 1 ? ` <small>${series.sensor.label}</small>` : "";
  return `${depthLabel(series.depth)}${sensor}`;
}

// The name of a system goes to its line on the Challengers page.
function modelNameHtml(displayed, name) {
  const nameHtml = isYourScores(name)
    ? displayNameHtml(name)
    : `<a href="challengers/index.html#${escapeAttribute(name)}">${displayName(name)}</a>${nameMarksHtml(name)}`;
  return `${nameHtml}${name === displayed.baseline ? " <small>baseline</small>" : ""}`;
}

function rowClass(displayed, name) {
  return name === displayed.baseline ? "baseline" : "";
}

// Models in rows and lead days in columns. The depths share the names of the models.
function wideTableHtml(displayed, topic, names, { seriesList, modelWidth, width, largestWidth }) {
  const eachDay = (cellHtml) =>
    seriesList
      .map((series) => `<td class="gap"></td>${series.days.map((day) => cellHtml(series, day)).join("")}`)
      .join("");
  const depths = seriesList
    .map((series) => `<td class="gap"></td><th scope="colgroup" colspan="${series.days.length}">${depthTitleHtml(topic, series)}</th>`)
    .join("");
  const rows = names.map(
    (name) =>
      `<tr class="${rowClass(displayed, name)}"><th scope="row">${modelNameHtml(displayed, name)}</th>${eachDay((series, day) => scoreCellHtml(displayed, series, name, day, ""))}</tr>`,
  );
  return `<table class="detail-table" style="min-width:${width}px; max-width:${largestWidth}px">
    <colgroup><col style="width:${modelWidth}px">${seriesList.map(({ days }) => `<col style="width:${DEPTH_GAP}px"><col span="${days.length}">`).join("")}</colgroup>
    <thead>${seriesList.some((series) => depthTitleHtml(topic, series)) ? `<tr class="depths"><td></td>${depths}</tr>` : ""}
    <tr class="lead-days"><th scope="col">Days ahead</th>${eachDay((series, day) => `<th scope="col">${day}</th>`)}</tr></thead>
    <tbody>${rows.join("")}</tbody></table>`;
}

// Models in columns and lead days in rows, for a phone.
function phoneTableHtml(displayed, topic, names, { seriesList }) {
  const headings = names.map(
    (name) => `<th scope="col" class="${rowClass(displayed, name)}">${displayNameHtml(name)}</th>`,
  );
  const depths = seriesList.map((series) => {
    const title = depthTitleHtml(topic, series);
    const rows = series.days.map(
      (day) =>
        `<tr><th scope="row">${day}</th>${names.map((name) => scoreCellHtml(displayed, series, name, day, rowClass(displayed, name))).join("")}</tr>`,
    );
    return `<tbody>${title ? `<tr class="depths"><th scope="rowgroup" colspan="${names.length + 1}">${title}</th></tr>` : ""}${rows.join("")}</tbody>`;
  });
  return `<table class="detail-table phone-table">
    <thead><tr><th scope="col">Days ahead</th>${headings.join("")}</tr></thead>${depths.join("")}</table>`;
}

function comparisonHtml(displayed, topic, table, isTitled) {
  const { id, seriesList, isFirst, modelWidth } = table;
  const names = displayed.names.filter((name) =>
    seriesList.some((series) => series.days.some((day) => seriesValue(displayed, series, name, day) !== null)),
  );
  const tableHtml = modelWidth ? wideTableHtml : phoneTableHtml;
  const dayCount = seriesList.reduce((count, { days }) => count + days.length, 0);
  const fixedWidth = modelWidth + seriesList.length * DEPTH_GAP;
  const size = modelWidth
    ? ` style="flex: ${dayCount} 1 ${fixedWidth}px"`
    : "";
  return `<div class="comparison"${isFirst ? ` id="${id}"` : ""}${size}>${isTitled ? comparisonTitleHtml(topic, table) : ""}${tableHtml(displayed, topic, names, table)}</div>`;
}

function topicTablesHtml(displayed, topic, roomWidth) {
  const lines = hasModelsInColumns(displayed)
    ? topicComparisons(topic).map((comparison) => [{ ...comparison, isFirst: true }])
    : tableLines(displayed, topic, roomWidth);
  return lines
    .map((tables, index) => {
      // The name is not repeated when a table only goes on below itself.
      const isContinued = !tables[0].isFirst && lines[index - 1].length === 1;
      return `<div class="comparison-line${isContinued ? " continued" : ""}">${tables.map((table) => comparisonHtml(displayed, topic, table, !isContinued)).join("")}</div>`;
    })
    .join("");
}

function legendHtml(displayed) {
  const bins = colorScaleEdges.slice(0, -1).map((lowerEdge, index) => {
    const upperEdge = colorScaleEdges[index + 1];
    const range = !isFinite(lowerEdge)
      ? `more than ${-upperEdge}% smaller`
      : !isFinite(upperEdge)
        ? `more than ${lowerEdge}% larger`
        : `${Math.min(Math.abs(lowerEdge), Math.abs(upperEdge))} to ${Math.max(Math.abs(lowerEdge), Math.abs(upperEdge))}% ${upperEdge <= 0 ? "smaller" : "larger"}`;
    return `<i style="background:rgb(${getBinColor(index).join()})" title="${range}"></i>`;
  });
  return `<p class="score-legend"><span>Smaller error than ${displayName(displayed.baseline)}</span><span class="legend-bins">${bins.join("")}</span><span>Larger error</span><span class="legend-bold"><b>Bold</b> smallest error</span></p>`;
}

function topicDescriptionHtml({ method, series, source, variables }) {
  const [{ metricKey, unit, standardName }] = series;
  if (metricKey.startsWith("lagrangian")) {
    const reference = metricKey.split("_").pop().toUpperCase();
    return `<p>Distance in ${unit} between particles carried by the forecast currents and by the ${reference} currents. <a href="evaluation-methods/index.html#${method.id}">${method.title}</a></p>`;
  }
  if (!metricKey.startsWith("rmsd")) return `<p>${titleCase(variables[0])}, in ${unit}</p>`;
  const tooltip = [
    "Root mean square deviation, the typical size of the error.",
    standardName && standardName !== "unknown" ? `CF name: ${standardName}. ${standardNameDefinition(standardName)}` : "",
  ].filter(Boolean).join("\n");
  return `<p>${source ? `${source}. ` : ""}<span class="standard-name" title="${escapeAttribute(tooltip)}">Error in ${unit} (RMSD)</span></p>`;
}

function topicHtml(displayed, topic, roomWidth) {
  return `<section id="${topic.id}" class="score-card">
    <header>${iconHtml(topic.icon || OTHER_ICON)}<div><h2>${topic.title}</h2>${topicDescriptionHtml(topic)}</div>${legendHtml(displayed)}</header>
    ${topicTablesHtml(displayed, topic, roomWidth)}</section>`;
}

function renderDetails(displayed) {
  const sections = document.getElementById("score-sections");
  if (!sections.querySelector(".score-card")) sections.innerHTML = '<section class="score-card"></section>';
  sections.innerHTML = cardRows(displayed)
    .map((topics) =>
      topics.length === 1
        ? topicHtml(displayed, topics[0], cardWidth())
        : `<div class="card-row">${topics.map((topic) => topicHtml(displayed, topic, halfCardWidth())).join("")}</div>`,
    )
    .join("");
  const groups = new Map();
  displayed.topics.forEach(({ id, title, group = title }) => groups.has(group) || groups.set(group, id));
  document.getElementById("variable-list").innerHTML = [...groups]
    .map(([group, id]) => `<a href="#${id}">${group}</a>`)
    .join("");
  markCurrentVariable();
}

// The numbers of the first screen come from the scores that are shown.
function renderFacts(displayed) {
  const systems = displayed.trackChallengerNames.filter((name) => !isReferenceBaseline(name) && !isYourScores(name));
  const days = displayed.topics.flatMap(({ series }) => series.flatMap((oneSeries) => oneSeries.days.map(Number)));
  const facts = [
    [systems.length, "forecasting systems"],
    [Math.max(...days), "days ahead"],
    [displayed.topics.length, "variables compared"],
  ];
  document.getElementById("score-facts").innerHTML = facts
    .map(([value, text]) => `<li><b>${value}</b> <span>${text}</span></li>`)
    .join("");
}

function markCurrentVariable() {
  const list = document.getElementById("variable-list");
  const links = [...list.querySelectorAll("a")];
  const navbarHeight = parseFloat(document.documentElement.style.getPropertyValue("--navbar-full-height")) || 0;
  const readingLine = navbarHeight + list.offsetHeight + 40;
  const cardTop = (link) => document.querySelector(link.getAttribute("href")).getBoundingClientRect().top;
  const passedLinks = links.filter((link) => cardTop(link) <= readingLine);
  // Two cards can share a row. The one that was asked for is marked, or else the first one.
  const rowLinks = passedLinks.filter((link) => cardTop(link) === cardTop(passedLinks[passedLinks.length - 1]));
  const current = rowLinks.find((link) => link.hash === window.location.hash) || rowLinks[0] || links[0];
  if (!current || current.hasAttribute("aria-current")) return;
  links.forEach((link) => link.removeAttribute("aria-current"));
  current.setAttribute("aria-current", "true");
  list.scrollLeft = current.offsetLeft - list.offsetLeft - (list.clientWidth - current.offsetWidth) / 2;
}

function choicesHtml(choices, currentValue) {
  return choices
    .map(
      ({ value, text, isDisabled }) =>
        `<option value="${escapeAttribute(value)}"${String(value) === String(currentValue) ? " selected" : ""}${isDisabled ? " disabled" : ""}>${text}</option>`,
    )
    .join("");
}

function optionSelectHtml(key, label, choices, currentValue) {
  return `<label for="option-${key}">${label}</label><select id="option-${key}" data-option="${key}">${choicesHtml(choices, currentValue)}</select>`;
}

function baselineSelectHtml(displayed, label) {
  const choices = partitionReferencesLast(displayed.trackChallengerNames).map((name) => ({ value: name, text: displayNameText(name) }));
  return optionSelectHtml("baseline", label, choices, displayed.baseline);
}

// A small screen has no room for the baseline in the bar, it goes to the options.
function hasBaselineInBar() {
  return pageWidth() >= BASELINE_IN_BAR_MINIMUM_WIDTH;
}

function renderBarBaseline(displayed) {
  document.getElementById("bar-baseline").innerHTML = hasBaselineInBar() ? baselineSelectHtml(displayed, "Colors vs") : "";
}

function renderRegions() {
  const regions = getRegionIds(parsedData).map((region) => ({ value: region, text: regionLabels[region] || titleCase(region) }));
  document.getElementById("option-region").innerHTML = choicesHtml(regions, activeRegion);
}

function renderOptions(displayed) {
  const versionTracks = getVersionTracks(getActiveVersionData(parsedData));
  const baselineName = displayName(displayed.baseline);
  const scales = [...new Set([...SCALE_SNAPS, maxScale])].sort((first, second) => first - second);
  const isFull = yourScoresEntries.length >= YOUR_SCORES_MAXIMUM_COUNT;
  document.getElementById("score-options").innerHTML = [
    optionSelectHtml(
      "track",
      'Resolution <a href="documentation/one-degree-track/index.html">1 degree track</a>',
      versionTracks.map((track) => ({
        value: track,
        text: TRACK_LABELS[track],
        isDisabled: !displayed.availableTracks.includes(track),
      })),
      activeTrack,
    ),
    hasBaselineInBar() ? "" : baselineSelectHtml(displayed, "Colors compared with"),
    optionSelectHtml(
      "scale",
      "Strongest color at",
      scales.map((scale) => ({ value: scale, text: `${scale}%` })),
      maxScale,
    ),
    optionSelectHtml(
      "display",
      "Cells show",
      [{ value: "value", text: "Error" }, { value: "percent", text: `Difference to ${baselineName} in %` }],
      showPercentDiff ? "percent" : "value",
    ),
    optionSelectHtml(
      LEAD_DAYS_URL_PARAMETER,
      "Lead days in tables",
      [{ value: "key", text: "1, 3, 5, 7, 10" }, { value: ALL_LEAD_DAYS_VALUE, text: "All" }],
      showAllLeadDays ? ALL_LEAD_DAYS_VALUE : "key",
    ),
    optionSelectHtml(
      "version",
      'Version <a href="https://github.com/mercator-ocean/oceanbench/blob/main/CHANGELOG.md" target="_blank" rel="noopener">changelog</a>',
      getVersions(parsedData).map((version) => ({ value: version, text: version })),
      activeVersion,
    ),
    `<span>Your scores</span><span class="option-buttons"><button type="button" id="add-scores" aria-haspopup="dialog"${isFull ? ` disabled title="Up to ${YOUR_SCORES_MAXIMUM_COUNT} scores files. Remove one to add another."` : ""}>Add a file</button></span>`,
  ].join("");
}

// Each option that is not at its default value, with the value that resets it.
function changedOptions(displayed) {
  const options = [
    { key: "version", isChanged: activeVersion !== defaultVersionValue, text: `Version ${activeVersion}`, resetValue: defaultVersionValue },
    { key: "track", isChanged: activeTrack !== "high_resolution", text: TRACK_LABELS[activeTrack], resetValue: "high_resolution" },
    { key: "baseline", isChanged: displayed.baseline !== displayed.defaultBaseline, text: `Colors compared with ${displayName(displayed.baseline)}`, resetValue: displayed.defaultBaseline },
    { key: "scale", isChanged: maxScale !== DEFAULT_SCALE, text: `Strongest color at ${maxScale}%`, resetValue: DEFAULT_SCALE },
    { key: "display", isChanged: showPercentDiff, text: "Difference in %", resetValue: "value" },
    { key: LEAD_DAYS_URL_PARAMETER, isChanged: showAllLeadDays, text: "All lead days", resetValue: "key" },
    { key: "depths", isChanged: selectedDepths.size > 0, text: escapeAttribute(`Depth ${[...selectedDepths].map(depthLabel).join(", ")}`), resetValue: "" },
  ];
  return [
    ...options.filter(({ isChanged }) => isChanged),
    ...yourScoresEntries.map(({ key }) => ({ key: "your-scores", text: displayName(key), resetValue: key })),
  ];
}

function renderChangedOptions(displayed) {
  document.getElementById("changed-options").innerHTML = changedOptions(displayed)
    .map(
      ({ key, text, resetValue }) =>
        `<button type="button" data-reset-option="${key}" value="${escapeAttribute(resetValue)}" aria-label="Remove ${text}">${text} <span aria-hidden="true">&times;</span></button>`,
    )
    .join("");
}

async function changeVersion(version) {
  const previousVersion = activeVersion;
  activeVersion = version;
  await ensureActiveVersionLoaded().catch((error) => {
    console.error(error);
    activeVersion = previousVersion;
  });
  applyActiveVersion();
}

const OPTION_CHANGES = {
  version: changeVersion,
  region: (value) => { activeRegion = value; },
  track: (value) => { activeTrack = value; selectedDepths = new Set(); },
  baseline: (value) => { selectedBaseline = value; },
  scale: (value) => { setMaxScale(Number(value)); },
  display: (value) => { showPercentDiff = value === "percent"; },
  [LEAD_DAYS_URL_PARAMETER]: (value) => { showAllLeadDays = value === ALL_LEAD_DAYS_VALUE; },
  depths: () => { selectedDepths = new Set(); },
  "your-scores": (key) => { removeYourScores(yourScoresEntries.find((entry) => entry.key === key)); },
};

async function changeOption(key, value) {
  await OPTION_CHANGES[key](value);
  const focusedId = document.activeElement?.id;
  renderAllTables();
  if (focusedId) document.getElementById(focusedId)?.focus();
}

function setMaxScale(scale) {
  maxScale = scale;
  colorScaleEdges = buildBinEdges(maxScale);
}

function renderAllTables() {
  const displayed = resolveDisplayedScores();
  if (!displayed) return;
  defaultVersionValue = resolveDefaultVersion(parsedData);
  defaultRegionValue = getRegionIds(parsedData)[0] || null;
  defaultBaselineValue = displayed.defaultBaseline;
  selectedBaseline = displayed.baseline;
  renderRegions();
  renderBarBaseline(displayed);
  renderOptions(displayed);
  renderChangedOptions(displayed);
  renderFacts(displayed);
  renderDetails(displayed);
  document.getElementById("one-degree-note").hidden = activeTrack !== "one_degree";
  document.getElementById("challenger-notes").innerHTML = buildChallengerNotesHtml(displayed.names);
  document.getElementById("your-scores-message").textContent = yourScoresDescription();
  writeUrlState();
}

function comparisonFromHash() {
  const name = window.location.hash.replace(/^#(comparison-to-)?/, "");
  return Object.hasOwn(COMPARISON_LABELS, name) ? name : null;
}

function goToHash() {
  const comparison = comparisonFromHash();
  const id = window.location.hash.slice(1);
  // A link to a comparison that is not shown goes to its variable.
  const target = comparison
    ? document.querySelector(`#score-sections [id$="-${comparison}"]`)
    : document.getElementById(id) || document.getElementById(id.replace(/-\w+$/, ""));
  if (target?.closest("#all-scores")) target.scrollIntoView();
}

function attachScoreListeners() {
  const page = document.getElementById("all-scores");
  const optionsMenu = document.getElementById("options-menu");
  const closeOptions = () => {
    optionsMenu.open = false;
    optionsMenu.querySelector("summary").focus();
  };

  page.addEventListener("change", (event) => {
    if (event.target.dataset.option) changeOption(event.target.dataset.option, event.target.value);
  });

  page.addEventListener("click", (event) => {
    const element = event.target.closest("#download-scores, [data-reset-option], #add-scores");
    if (!element) return;
    if (element.closest("#score-options")) closeOptions();
    if (element.id === "download-scores") openExportDialog(EXPORT_FORMATS[0]);
    if (element.dataset.resetOption) changeOption(element.dataset.resetOption, element.value);
    if (element.id === "add-scores") yourScoresDialogElement().showModal();
  });

  document.addEventListener("click", (event) => {
    if (event.target.isConnected && !event.target.closest("#options-menu, dialog")) optionsMenu.open = false;
  });
  optionsMenu.addEventListener("toggle", () => {
    if (optionsMenu.open) document.getElementById("score-options").scrollIntoView({ block: "nearest" });
  });

  optionsMenu.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeOptions();
  });

  let isMarkScheduled = false;
  window.addEventListener("scroll", () => {
    if (isMarkScheduled) return;
    isMarkScheduled = true;
    requestAnimationFrame(() => {
      isMarkScheduled = false;
      markCurrentVariable();
    });
  }, { passive: true });

  let renderedWidth = pageWidth();
  window.addEventListener("resize", () => {
    if (pageWidth() === renderedWidth) return;
    renderedWidth = pageWidth();
    renderAllTables();
  });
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

  const depthsParameter = parameters.get("depths");
  if (depthsParameter && depthsParameter !== "all") {
    selectedDepths = new Set(depthsParameter.split(",").filter((depth) => depth !== ""));
  }

  showAllLeadDays = parameters.get(LEAD_DAYS_URL_PARAMETER) === ALL_LEAD_DAYS_VALUE;

  const scaleParameter = parameters.get("scale");
  if (scaleParameter) {
    const parsedScale = Number(scaleParameter);
    if (isFinite(parsedScale) && parsedScale > 0) setMaxScale(parsedScale);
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
  if (selectedDepths.size > 0) {
    const orderedDepths = [...selectedDepths].sort((first, second) => Number(first) - Number(second));
    parameters.set("depths", orderedDepths.join(","));
  }
  if (showAllLeadDays) {
    parameters.set(LEAD_DAYS_URL_PARAMETER, ALL_LEAD_DAYS_VALUE);
  }
  if (maxScale !== DEFAULT_SCALE) {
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

function attachTapTooltips() {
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
      ".detail-table .score-value-cell, .legend-bins i, .challenger-note-marker, .your-scores-marker, #all-scores .standard-name",
    );
    if (!target) {
      closeTapTooltip();
      return;
    }
    if (target.classList.contains("challenger-note-marker") || target.classList.contains("your-scores-marker")) {
      event.preventDefault();
    }
    const wasOpen = target.hasAttribute("data-tip-open");
    closeTapTooltip();
    if (!wasOpen) openTapTooltip(target);
  });
}

function followNavbar() {
  const header = document.getElementById("quarto-header");
  if (!header) return;
  const navbar = header.querySelector(".navbar") || header;
  const syncNavbar = () => {
    document.documentElement.style.setProperty("--navbar-full-height", `${navbar.offsetHeight}px`);
    document.body.classList.toggle("nav-hidden", header.classList.contains("headroom--unpinned"));
  };
  syncNavbar();
  new MutationObserver(syncNavbar).observe(header, { attributes: true, attributeFilter: ["class"] });
  window.addEventListener("resize", syncNavbar);
}

function followTheme() {
  let wasDark = isDarkMode();
  new MutationObserver(() => {
    if (isDarkMode() === wasDark) return;
    wasDark = isDarkMode();
    renderAllTables();
  }).observe(document.body, { attributes: true, attributeFilter: ["class"] });
}

async function init() {
  if (!document.getElementById("scores-data")) return;
  applyUrlStateFromLocation();
  followNavbar();
  attachScoreListeners();
  attachTapTooltips();
  followTheme();
  window.addEventListener("hashchange", goToHash);
  await ensureActiveVersionLoaded().catch((error) => {
    console.error(error);
    activeVersion = resolveDefaultVersion(parsedData);
  });
  applyActiveVersion();
  renderAllTables();
  if (window.location.hash) goToHash();
  await loadYourScoresFromLocation();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
