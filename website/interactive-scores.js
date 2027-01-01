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

const DEFAULT_SCALE = 80;
let maxScale = DEFAULT_SCALE;
let colorScaleEdges = buildBinEdges(maxScale);
const LEAD_DAYS_URL_PARAMETER = "lead_days";
const ALL_LEAD_DAYS_VALUE = "all";
let showAllLeadDays = false;
const CELL_URL_PARAMETER = "cell";
let askedCell = "";
let viewerAddress = () => "";
const DISPLAY_LEAD_DAYS = [
  { preferred: "1", fallback: "2" },
  { preferred: "3" },
  { preferred: "5" },
  { preferred: "7" },
  { preferred: "10", fallback: "9" },
];

const PALETTE = {
  blue: { end: [33, 102, 172], mid: [146, 197, 222] },
  red:  { mid: [236, 150, 122], end: [146, 18, 34] },
  /*
   * The dark scale has one color for each step, from the smaller to the larger
   * error, with the hues of the light one. Away from the middle each step is
   * lighter. The card is navy, so a blue cell is a little lighter than the red
   * one of the same step, to stand out from the card as much.
   */
  dark: [
    [79, 164, 235], [57, 139, 205], [34, 112, 171], [25, 99, 153], [14, 84, 134], [5, 71, 116],
    [84, 51, 48], [106, 61, 56], [130, 72, 63], [153, 84, 71], [187, 105, 86], [219, 128, 103],
  ],
};

function isDarkMode() {
  return document.body.classList.contains("quarto-dark") && !document.querySelector("#all-scores.is-copied");
}

// The middle of the light scale is the colour of the card, a hexadecimal token of styles.css.
function cardColor() {
  const color = getComputedStyle(document.getElementById("all-scores")).getPropertyValue("--ob-surface").trim();
  return [1, 3, 5].map((start) => parseInt(color.slice(start, start + 2), 16));
}

function getPaletteColors() {
  const { blue, red } = PALETTE;
  return [blue.end, blue.mid, cardColor(), red.mid, red.end];
}

let selectedDepths = new Set();
// The models chosen in the options, without their track. Null shows all of them.
let selectedModels = null;
// The only reference to show, a key of COMPARISON_LABELS. Null shows all of them.
let selectedComparison = null;
let showPercentDiff = false;
let isPrinting = false;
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
  const [red, green, blue] = rgb.map((channel) => {
    const part = channel / 255;
    return part <= 0.04045 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4;
  });
  const luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue;
  // The dark and the light text have the same contrast (WCAG) at this luminance, in both themes.
  const isLightCell = luminance > 0.179;
  if (isDarkMode()) return isLightCell ? "#0b1424" : "#eceef1";
  return isLightCell ? "black" : "white";
}

function getBinIndex(percentDiff) {
  const binCount = colorScaleEdges.length - 1;
  for (let i = 0; i < binCount; i++) {
    if (percentDiff <= colorScaleEdges[i + 1]) return i;
  }
  return binCount - 1;
}

function getBinColor(binIndex) {
  if (isDarkMode()) return PALETTE.dark[binIndex];
  const palette = getPaletteColors();
  const binCount = colorScaleEdges.length - 1;
  const normalized = (binIndex + 0.5) / binCount;
  const segmentCount = palette.length - 1;
  const segment = Math.min(Math.floor(normalized * segmentCount), segmentCount - 1);
  const localRatio = normalized * segmentCount - segment;
  return interpolateColor(palette[segment], palette[segment + 1], localRatio);
}

// In percent of the baseline. Null when the baseline is zero.
function percentDifference(referenceValue, comparedValue) {
  if (comparedValue === referenceValue) return 0;
  return referenceValue === 0 ? null : ((comparedValue - referenceValue) / Math.abs(referenceValue)) * 100;
}

function percentText(percent) {
  if (percent === null) return "N/A";
  if (Math.abs(percent) > 999) return percent > 0 ? ">999%" : "<-999%";
  const rounded = Math.round(percent) || 0;
  return `${rounded > 0 ? "+" : ""}${rounded}%`;
}

function getCellStyle(binIndex) {
  const color = getBinColor(binIndex);
  return `background-color:rgb(${color[0]}, ${color[1]}, ${color[2]}); color: ${textColorForBackground(color)}`;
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
  const text = displayName(name);
  return (isYourScores(name) ? `<span class="your-scores-name" title="${text}">${text}</span>` : text) + nameMarksHtml(name);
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

// The name of a model without its track: a choice of models holds on both tracks.
function modelKey(name) {
  return name.replace(/_1_degree$/, "");
}

function isSelectedModel(name) {
  return selectedModels === null || isYourScores(name) || selectedModels.has(modelKey(name));
}

function visibleRowNames(trackChallengerNames, baseline) {
  return trackChallengerNames.filter(
    (name) => name === baseline || (!isReferenceBaseline(name) && isSelectedModel(name)),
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

// Two digits more than the cell, to tell apart scores that look equal.
function cellTooltip({ depth, unit, factor, digits }, name, day, value, referenceValue, baselineName) {
  const place = [displayName(name), depth && depthLabel(depth), `day ${day}`].filter(Boolean).join(", ");
  const error = `${place}\nError: ${(value * factor).toFixed(digits + 2)} ${unit}`;
  if (name === baselineName || referenceValue === null) return error;
  const difference = percentText(percentDifference(referenceValue, value));
  return `${error}\n${difference} compared with ${displayName(baselineName)}`;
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

function exportFileName(exportFormat) {
  return `oceanbench_${activeVersion}_${activeRegion}_${activeTrack}.${exportFormat}`;
}

function exportSnippets(exportFormat) {
  const url = scoresExportUrl(exportFormat);
  const fileName = exportFileName(exportFormat);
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
    : `<a class="export-action export-action--primary" href="${url}" download="${exportFileName(exportFormat)}">Download ${exportFormatLabel(exportFormat)}</a>`;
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
  const context = `${activeVersion} · ${regionLabel(activeRegion)} · ${TRACK_LABELS[activeTrack]}`;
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
const EXPECTED_FILE = "Choose the file ending in .scores.json that oceanbench evaluate writes.";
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

// The tables of the page can be those of another version, region or resolution than the file.
function describeYourScores({ document, version, region, track }) {
  const missing =
    (version !== activeVersion && `version ${activeVersion}`) ||
    (region !== activeRegion && regionLabel(activeRegion)) ||
    (track !== activeTrack && `the resolution ${TRACK_LABELS[activeTrack]}`);
  if (missing) return `${document.challenger} has no scores for ${missing}.`;
  return (
    `${document.challenger}: ${document.lead_days_count} lead days.` +
    describeVersionComparison(document.oceanbench_version, version)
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
  if (errors.length > 0) return failure(`${errors.join(", ")}. ${EXPECTED_FILE}`);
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
  activeRegion = document.region.id;
  activeTrack = trackKeyForChallenger(key);
  yourScoresEntries = [
    ...yourScoresEntries,
    { key, document, version: comparedVersion, region: activeRegion, track: activeTrack, url: sourceUrl },
  ];
  applyActiveVersion();
  renderAllTables();
  return { ok: true, text: `${document.challenger} is compared with the scores of ${comparedVersion}.` };
}

// The files on the page follow a new choice of Compare with. The visitor stays in the same region.
async function compareYourScoresAgain() {
  const [region, track] = [activeRegion, activeTrack];
  const results = [];
  for (const { document, url } of yourScoresEntries) results.push(await showYourScores(document, url));
  if (getRegionIds(parsedData).includes(region)) [activeRegion, activeTrack] = [region, track];
  renderAllTables();
  return joinResults(results);
}

function parseYourScoresText(text) {
  try {
    return { document: JSON.parse(text) };
  } catch {
    return { failureResult: failure(`This is not a scores file. ${EXPECTED_FILE}`) };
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

// One line for each file, the problems first, and once which file is expected.
function joinResults(results) {
  const [good, problems] = [true, false].map((isGood) => results.filter(({ ok }) => ok === isGood).map(({ text }) => text));
  const lines = problems.map((text) => text.replace(` ${EXPECTED_FILE}`, ""));
  if (problems.some((text) => text.includes(EXPECTED_FILE))) lines.push(EXPECTED_FILE);
  return { ok: problems.length === 0, text: [...lines, ...good].join("\n") };
}

async function loadYourScoresFiles(files) {
  const results = [];
  for (const file of files) {
    const { ok, text } = await loadYourScoresFile(file);
    results.push({ ok, text: ok || files.length === 1 ? text : `${file.name}: ${text}` });
  }
  return joinResults(results);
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
  const report = ({ ok, text }) => {
    status.textContent = text;
    status.dataset.level = ok ? "success" : "error";
  };
  const reportFiles = (result) => {
    report(result);
    if (result.ok) dialog.close();
  };
  dialog.addEventListener("close", () => { status.textContent = ""; });
  dialog.querySelector("#your-scores-compare-with").addEventListener("change", (event) => {
    compareWithVersion = event.target.value;
    compareYourScoresAgain().then(report);
  });
  dialog.querySelector("#your-scores-file").addEventListener("change", (event) => {
    const files = [...event.target.files];
    if (files.length > 0) loadYourScoresFiles(files).then(reportFiles);
  });
  dialog.querySelector("#your-scores-url-form").addEventListener("submit", (event) => {
    event.preventDefault();
    loadYourScoresUrl(dialog.querySelector("#your-scores-url").value.trim()).then(reportFiles);
  });
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });
  document.body.appendChild(dialog);
  return dialog;
}

function yourScoresDescription(displayed) {
  const isShown = yourScoresEntries.some(({ key }) => displayed.names.includes(key));
  return [...yourScoresEntries.map(describeYourScores), isShown ? YOUR_SCORES_REMINDER : ""];
}

async function loadYourScoresFromLocation() {
  for (const url of requestedYourScoresUrls.slice(0, YOUR_SCORES_MAXIMUM_COUNT)) {
    const result = await loadYourScoresUrl(url);
    if (!result.ok) linkProblems.push(`${url}: ${result.text}`);
  }
  renderMessages(resolveDisplayedScores());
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
  // The names of a model differ between the tracks. The first model of the scores is the default baseline.
  return (
    trackChallengerNames.find((name) => selectedBaseline && modelKey(name) === modelKey(selectedBaseline)) ||
    trackChallengerNames.find((name) => !isReferenceBaseline(name)) ||
    trackChallengerNames[0]
  );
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

// Written by hand: the levels at or above 600 m of the published forecasts.
function mixedLayerDepthNote({ names }) {
  const shownModels = names.map(displayName);
  return ["Njord", "GLONET", "HClimRep"].every((model) => shownModels.includes(model)) && !names.some(isYourScores)
    ? "Models with few depth levels get a larger error here: Njord has 6 levels down to 600 m, GLONET and HClimRep 9, the others 22 or more"
    : "This score depends on the depth levels of the model, so compare it only between models with the same levels";
}

// The variables in the order of the page, one line each. The variables of one group
// share one entry of the bar. A variable that is not listed here gets a topic of its
// own at the end, so that no score can disappear.
// "method" is the title on the methods page that describes the score.
const TOPICS = [
  { id: "temperature", title: "Temperature", variables: ["temperature"], icon: "M14.5 14.6V5a2.5 2.5 0 0 0-5 0v9.6a4.4 4.4 0 1 0 5 0zM12 9v9" },
  { id: "salinity", title: "Salinity", variables: ["salinity"], icon: "M12 3s6.5 6.4 6.5 11a6.5 6.5 0 0 1-13 0C5.5 9.4 12 3 12 3zM9.5 14h.01M12 17h.01M14 13h.01" },
  { id: "sea-level", title: "Sea level", variables: ["sea surface height", "sea level anomaly"], icon: "M2 18c2.5 0 2.5-2 5-2s2.5 2 5 2 2.5-2 5-2 2.5 2 5 2M12 12V3M9 6l3-3 3 3M9.5 9.5 12 12l2.5-2.5" },
  { id: "eastward-current", group: "Currents", title: "Eastward current", variables: ["zonal current"], icon: "M3 12h17M14 6l6 6-6 6M3 6.500h6M3 17.500h6" },
  { id: "northward-current", group: "Currents", title: "Northward current", variables: ["meridional current"], icon: "M12 21V4M6 10l6-6 6 6M6.5 21v-6M17.5 21v-6" },
  { id: "eastward-geostrophic-current", group: "Geostrophic currents", title: "Eastward geostrophic current", source: "Computed from the sea surface height", method: "root-mean-square-deviation-rmsd-of-geostrophic-currents-compared-to-glorys-reanalysis", variables: ["zonal geostrophic current"], icon: "M12 12a2 2 0 1 1 2 2c-3 0-5-1.5-5-4.500S11.5 5 14 5c4 0 7 3 7 7M12 12a7 7 0 0 1-9 6M14 20h7M18.5 17.5 21 20l-2.5 2.5" },
  { id: "northward-geostrophic-current", group: "Geostrophic currents", title: "Northward geostrophic current", source: "Computed from the sea surface height", method: "root-mean-square-deviation-rmsd-of-geostrophic-currents-compared-to-glorys-reanalysis", variables: ["meridional geostrophic current"], icon: "M10 13a2 2 0 1 1 2 2c-3 0-5-1.5-5-4.500S9.5 6 12 6c3 0 5 2 5 5M10 13a7 7 0 0 1-7 7M20.5 21v-8M18 15.500l2.5-2.5 2.5 2.5" },
  { id: "mixed-layer-depth", title: "Mixed layer depth", source: "Computed from temperature and salinity", method: "root-mean-square-deviation-rmsd-of-mixed-layer-depth-mld-compared-to-glorys-reanalysis", note: mixedLayerDepthNote, variables: ["mixed layer depth"], icon: "M2 6c2.5 0 2.5-2 5-2s2.5 2 5 2 2.5-2 5-2 2.5 2 5 2M12 9v8M9.5 14.5 12 17l2.5-2.5M3 21h18" },
  { id: "drift", title: "Trajectories", source: "Particles carried by the forecast currents and by the GLORYS currents move apart", method: "deviation-of-lagrangian-trajectories-compared-to-glorys-reanalysis", note: "They start together on day 1, so the scores start at day 2", variables: ["lagrangian trajectory deviation"], icon: "M3 19a2 2 0 1 0 4 0a2 2 0 1 0 -4 0M7.5 18.500C14 17.5 9 9.5 15 8M15 6.5a3 3 0 1 0 6 0a3 3 0 1 0 -6 0" },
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

const CHANGELOG_URL = "https://github.com/mercator-ocean/oceanbench/blob/main/CHANGELOG.md";

// What the forecasts are compared with, in the order of the page.
const COMPARISON_LABELS = {
  observations: "observations",
  reanalysis: "GLORYS reanalysis",
};
const COMPARISON_SHORT_LABELS = { observations: "observations", reanalysis: "GLORYS" };

function listText(names) {
  return new Intl.ListFormat("en-GB").format(names);
}

function capitalized(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function comparisonsText(comparisons) {
  return listText(comparisons.map((comparison) => COMPARISON_SHORT_LABELS[comparison]));
}

const SENSORS = {
  "argo-profiler": { label: "Argo floats", icon: "M12 1.500v6M1.5 6c1.5 0 1.5-1.2 3-1.200S6 6 7.5 6s1.5-1.2 3-1.200M13.5 6c1.5 0 1.5-1.2 3-1.200s1.5 1.2 3 1.2 1.5-1.2 3-1.2M10 7.5h4v10h-4zM12 18v4M9.5 19.5 12 22l2.5-2.5" },
  "drifter-buoy": { label: "drifters", icon: "M9 5a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M1.5 6c1.5 0 1.5-1.2 3-1.200S6 6 7.5 6M16.5 6c1.5 0 1.5-1.2 3-1.200S21 6 22.5 6M12 8v5M9.5 13h5v9h-5zM9.5 16h5M9.5 19h5" },
  satellite: { label: "satellite altimetry", icon: "m13.5 6.5-3.1-3.100a1.2 1.2 0 0 0-1.8 0L6.4 5.600a1.2 1.2 0 0 0 0 1.800l3.1 3.100M16.5 7.5 19 5M17.5 10.500l3.1 3.100a1.2 1.2 0 0 1 0 1.800l-2.3 2.200a1.2 1.2 0 0 1-1.7 0l-3.1-3.100M9 21a6 6 0 0 0-6-6M9.4 10.600a1.2 1.2 0 0 0 0 1.800l2.2 2.200a1.2 1.2 0 0 0 1.8 0l4.2-4.200a1.2 1.2 0 0 0 0-1.800l-2.2-2.200a1.2 1.2 0 0 0-1.8 0z" },
};
const LINK_ICON = "M10 14a4 4 0 0 0 6 .5l3-3a4 4 0 0 0-5.700-5.700l-1.5 1.5M14 10a4 4 0 0 0-6-.5l-3 3a4 4 0 0 0 5.700 5.700l1.5-1.5";
const MODEL_ICON = "M2.5 12a9.5 9.5 0 1 0 19 0a9.5 9.5 0 1 0 -19 0M7.7 12a4.3 9.5 0 1 0 8.6 0a4.3 9.5 0 1 0 -8.6 0M2.5 12h19M4 7h16M4 17h16";

// The number of digits that shows the differences between models in this unit.
const UNIT_DIGITS = { "°C": 2, PSU: 3, cm: 1, "cm/s": 1, m: 1, km: 1 };

// Sizes in pixels of the tables.
const SMALLEST_MODEL_COLUMN_WIDTH = 104;
const LARGEST_MODEL_COLUMN_WIDTH = 190;
const DEPTH_GAP = 12;
const TABLE_GAP = 40;
const SMALLEST_CELL_WIDTH = 39;
const LARGEST_CELL_WIDTH = 56;
const CARD_GAP = 24;
const CHARACTER_WIDTH = 9;
const SMALLEST_PHONE_CELL_WIDTH = 35;
const PHONE_CHARACTER_WIDTH = 8;
const LONGEST_NORMAL_NUMBER = 4;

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
            sensor: findSensor(sectionConfig, depth, variable),
            days: getLeadDays(score, depth, variable),
          };
        });
      });
    });
  });
}

function shownUnit(variable, unit) {
  const isInCentimetres = VARIABLES_IN_CENTIMETRES.includes(variable) && unit.startsWith("m");
  const shown = isInCentimetres ? `c${unit}` : unit;
  return { unit: shown, factor: isInCentimetres ? 100 : 1, digits: UNIT_DIGITS[shown] ?? 2 };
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
  const seriesOf = (someNames) => listSeries(someNames.map((name) => challengers[name]), data.sections);
  const comparisonsOf = (series) => [...new Set(series.map(({ comparison }) => comparison))];
  const allSeries = seriesOf(names);
  const comparisons = comparisonsOf(allSeries);
  // No choice may hide all the scores of an added file.
  const comparisonChoices = names
    .filter(isYourScores)
    .reduce((choices, name) => choices.filter((choice) => comparisonsOf(seriesOf([name])).includes(choice)), comparisons);
  // What was chosen waits for the next region when this one has nothing to choose.
  const shownComparison = comparisonChoices.length > 1 && comparisonChoices.find((choice) => choice === selectedComparison);
  return {
    challengers,
    baseline,
    defaultBaseline: resolveBaselineSelection(trackChallengerNames, null, activeTrack),
    availableTracks,
    trackChallengerNames,
    names,
    comparisons,
    comparisonChoices,
    shownComparison,
    allTopics: groupByTopic(allSeries),
    topics: groupByTopic(allSeries.filter(({ comparison }) => !shownComparison || comparison === shownComparison)),
  };
}

function seriesValue(displayed, series, name, day) {
  return getValue(displayed.challengers[name][series.metricKey], series.depth, series.variable, day);
}

// The text of a cell and its number, rounded in the same way: scores that look equal are equal.
function shownScore(displayed, series, name, day) {
  const value = seriesValue(displayed, series, name, day);
  if (value === null) return { text: "-", number: Infinity };
  const reference = seriesValue(displayed, series, displayed.baseline, day);
  const text = (value * series.factor).toFixed(series.digits);
  if (!showPercentDiff || reference === null) return { text, number: Number(text) };
  if (name === displayed.baseline) return { text, number: 0 };
  const percent = percentDifference(reference, value);
  return { text: percentText(percent), number: percent === null ? Infinity : Math.round(percent) };
}

function smallestShownNumber(displayed, series, day) {
  return Math.min(...displayed.names.map((name) => shownScore(displayed, series, name, day).number));
}

// The place of a score in the viewer. Empty when the viewer does not have this score.
function viewerPlace(displayed, series, model, leadDay, value) {
  if (series.metricKey !== "rmsd_variables_observations" || activeVersion !== defaultVersionValue) return {};
  const { standard_name: standardName } = displayed.challengers[model][series.metricKey].depths[series.depth].variables[series.variable];
  const { baseline } = displayed;
  return {
    address: viewerAddress({ region: activeRegion, model, baseline, standardName, depth: series.depth, leadDay, value }),
    isAsked: [model, series.depth.toLowerCase(), standardName, leadDay].join() === askedCell,
  };
}

function scoreCellHtml(displayed, series, name, day, className) {
  const value = seriesValue(displayed, series, name, day);
  if (value === null) return `<td class="score-value-cell no-forecast ${className}" title="No forecast for day ${day}">-</td>`;
  const reference = seriesValue(displayed, series, displayed.baseline, day);
  const { text, number } = shownScore(displayed, series, name, day);
  const isColored = name !== displayed.baseline && reference !== null && !(showPercentDiff && number === 0);
  const bin = getBinIndex(percentDifference(reference, value) ?? 0);
  const style = isColored ? ` data-bin="${bin}" style="${getCellStyle(bin)}"` : "";
  const tooltip = cellTooltip(series, name, day, value, reference, displayed.baseline);
  const textHtml = escapeAttribute(text);
  const isSmallest = number === smallestShownNumber(displayed, series, day);
  const lengthClass = text.replace(".", "").length > LONGEST_NORMAL_NUMBER ? "long-number" : "";
  const { address, isAsked } = viewerPlace(displayed, series, name, day, value);
  const scoreHtml = isSmallest ? `<b>${textHtml}</b>` : textHtml;
  return `<td class="score-value-cell ${lengthClass} ${className} ${isAsked ? "asked-cell" : ""}"${style} title="${escapeAttribute(tooltip)}">${address ? `<a class="viewer-link" tabindex="-1" href="${escapeAttribute(address)}">${scoreHtml}</a>` : scoreHtml}</td>`;
}

function splitEvenly(items, maximumSize) {
  const size = Math.ceil(items.length / Math.ceil(items.length / maximumSize));
  const parts = [];
  for (let start = 0; start < items.length; start += size) parts.push(items.slice(start, start + size));
  return parts;
}

function isPhonePage() {
  return !isPrinting && window.matchMedia("(max-width: 759px)").matches;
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

// The width of the columns, the same in all tables of the page. The widest number
// always has room, and the depths of a long table fill the card.
function tableGrid(displayed) {
  const allSeries = displayed.topics.flatMap(({ series }) => series);
  const longestName = Math.max(...displayed.names.map((name) => displayNameText(name).length));
  const largestModelWidth = Math.min(LARGEST_MODEL_COLUMN_WIDTH, cardWidth() / 3);
  const modelWidth = Math.floor(
    Math.min(largestModelWidth, Math.max(SMALLEST_MODEL_COLUMN_WIDTH, longestName * CHARACTER_WIDTH)),
  );

  const [smallestWidth, characterWidth] = isPhonePage()
    ? [SMALLEST_PHONE_CELL_WIDTH, PHONE_CHARACTER_WIDTH]
    : [SMALLEST_CELL_WIDTH, CHARACTER_WIDTH];
  const textWidths = allSeries.flatMap((series) =>
    displayed.names.flatMap((name) =>
      series.days.map((day) => {
        const { length } = shownScore(displayed, series, name, day).text.replace(".", "");
        // A longer number such as +107% is written smaller on a phone.
        return (isPhonePage() ? Math.min(length, LONGEST_NORMAL_NUMBER) : length) * characterWidth + 4;
      }),
    ),
  );
  const smallestCell = Math.max(smallestWidth, ...textWidths);

  const dayCount = Math.max(...allSeries.map(({ days }) => days.length));
  const roomWidth = cardWidth() - modelWidth;
  const depthCount = Math.max(1, Math.floor(roomWidth / (DEPTH_GAP + dayCount * smallestCell)));
  const largestCell = Math.min(LARGEST_CELL_WIDTH, Math.floor((roomWidth / depthCount - DEPTH_GAP) / dayCount));
  const cellWidth = Math.max(smallestCell, largestCell);
  return { modelWidth, cellWidth, depthWidth: DEPTH_GAP + dayCount * cellWidth };
}

// Cuts the depths of each comparison in tables that fit in the card, one below the
// other on the same columns. A comparison stands beside the previous one when this
// does not make it longer.
function placeComparisons({ modelWidth, depthWidth }, topic, roomWidth) {
  const mostDepths = (usedWidth) => Math.floor((roomWidth - usedWidth - modelWidth) / depthWidth);
  let usedWidth = 0;
  return topicComparisons(topic).map((comparison) => {
    const lineCount = (depthsInLine) => Math.ceil(comparison.seriesList.length / depthsInLine);
    const alone = Math.max(1, mostDepths(0));
    const beside = usedWidth > 0 ? mostDepths(usedWidth + TABLE_GAP) : 0;
    const isBeside = beside > 0 && lineCount(beside) <= lineCount(alone);
    const tables = splitEvenly(comparison.seriesList, isBeside ? beside : alone);
    const width = modelWidth + tables[0].length * depthWidth;
    usedWidth = isBeside ? usedWidth + TABLE_GAP + width : width;
    return { ...comparison, tables, width };
  });
}

// The space on both sides of the tables, from the card and from the box around its tables.
function cardPadding() {
  return [".score-card", ".score-card .comparisons"].reduce((sum, selector) => {
    const element = document.querySelector(selector);
    const { paddingLeft, paddingRight } = element ? getComputedStyle(element) : {};
    return sum + (parseFloat(paddingLeft) || 0) + (parseFloat(paddingRight) || 0);
  }, 0);
}

// The room for the tables in a card, without its padding.
function cardWidth() {
  return pageWidth() - cardPadding();
}

function halfCardWidth() {
  return (pageWidth() - CARD_GAP) / 2 - cardPadding();
}

// A variable with one small table does not need the whole page.
function fitsHalfCard({ grid }, topic) {
  const comparisons = topicComparisons(topic);
  return comparisons.length === 1 && grid.modelWidth + comparisons[0].seriesList.length * grid.depthWidth <= halfCardWidth();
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

function comparisonName({ comparison, seriesList }) {
  const sensors = [...new Set(seriesList.map(({ sensor }) => sensor).filter(Boolean))];
  return sensors.length > 0 ? sensors.map(({ label }) => label).join(" and ") : COMPARISON_LABELS[comparison];
}

// The title names the variable only when the card shows more than one.
function comparisonTitleHtml(topic, comparison) {
  const sensorIcons = [...new Set(comparison.seriesList.map(({ sensor }) => sensor?.icon).filter(Boolean))];
  const icons = sensorIcons.length > 0 ? sensorIcons : [MODEL_ICON];
  return `<h3>${icons.map(iconHtml).join("")}<span>Compared with <b>${comparisonName(comparison)}</b></span>
    <a class="share-link" href="#${comparison.id}" aria-label="Copy the link to this table" title="Copy the link to this table">${iconHtml(LINK_ICON)}</a></h3>
    ${topic.variables.length > 1 ? `<p class="comparison-variable">${comparison.seriesList[0].variable}</p>` : ""}`;
}

// A variable with one depth has nothing to tell apart.
function depthTitleHtml(topic, series) {
  if (new Set(topic.series.map(({ depth }) => depth)).size === 1) return "";
  const sensors = new Set(topic.series.map(({ sensor }) => sensor).filter(Boolean));
  const sensor = series.sensor && sensors.size > 1 ? ` <small>${series.sensor.label}</small>` : "";
  return `${depthLabel(series.depth)}${sensor}`;
}

// The name of a system goes to its line on the Challengers page.
function modelNameHtml(displayed, name) {
  const nameHtml = isYourScores(name)
    ? displayNameHtml(name)
    : `<a href="challengers/index.html#${escapeAttribute(name)}">${displayName(name)}</a>${nameMarksHtml(name)}`;
  return nameHtml + baselineWordHtml(displayed, name);
}

// The baseline has no color, like the middle of the scale. This word tells which one it is.
function baselineWordHtml(displayed, name) {
  return name === displayed.baseline ? " <small>baseline</small>" : "";
}

function rowClass(displayed, name) {
  return name === displayed.baseline ? "baseline" : "";
}

function tableLabel(topic, comparison) {
  return `${topic.title}, compared with ${comparisonName(comparison)}, in ${comparison.seriesList[0].unit}`;
}

// Models in rows and lead days in columns. The depths share the names of the models,
// and the first day of each depth leaves a space on its left.
function tableHtml(displayed, topic, names, comparison, seriesList) {
  const { modelWidth, cellWidth } = displayed.grid;
  const eachDay = (cellHtml) =>
    seriesList
      .map((series) => series.days.map((day, index) => cellHtml(series, day, index === 0 ? "depth-start" : "")).join(""))
      .join("");
  const depths = seriesList.map(
    (series) => `<th scope="colgroup" colspan="${series.days.length}" class="depth-start">${depthTitleHtml(topic, series)}</th>`,
  );
  const rows = names.map(
    (name) =>
      `<tr class="${rowClass(displayed, name)}"><th scope="row">${modelNameHtml(displayed, name)}</th>${eachDay((series, day, className) => scoreCellHtml(displayed, series, name, day, className))}</tr>`,
  );
  const columns = eachDay((series, day, className) => `<col style="width:${cellWidth + (className ? DEPTH_GAP : 0)}px">`);
  const width = seriesList.reduce((sum, { days }) => sum + DEPTH_GAP + days.length * cellWidth, modelWidth);
  // A pasted table loses the colgroup, so the first cell holds the width of the names too.
  const nameWidth = `style="width:${modelWidth}px"`;
  // Numbers with three decimals, or a % on a phone, would touch in narrow cells.
  const isTight = cellWidth < 48 && (showPercentDiff ? isPhonePage() : seriesList[0].digits > 2);
  return `<table class="detail-table ${isTight ? "tight-numbers" : ""}" style="width:${width}px" aria-label="${tableLabel(topic, comparison)}">
    <colgroup><col style="width:${modelWidth}px">${columns}</colgroup>
    <thead>${depthTitleHtml(topic, seriesList[0]) ? `<tr class="depths"><td ${nameWidth}>&nbsp;</td>${depths.join("")}</tr>` : ""}
    <tr class="lead-days"><th scope="col" ${nameWidth}>Days ahead</th>${eachDay((series, day, className) => `<th scope="col" class="${className}">${day}</th>`)}</tr></thead>
    <tbody>${rows.join("")}</tbody></table>`;
}

function comparisonHtml(displayed, topic, comparison) {
  const { id, seriesList, tables, width } = comparison;
  const names = displayed.names.filter((name) =>
    seriesList.some((series) => series.days.some((day) => seriesValue(displayed, series, name, day) !== null)),
  );
  const tablesHtml = tables.map((depths) => tableHtml(displayed, topic, names, comparison, depths)).join("");
  return `<div class="comparison" id="${id}" style="width:${width}px">${comparisonTitleHtml(topic, comparison)}${tablesHtml}</div>`;
}

// The numbers stand at the limits between two colors.
function legendBinsHtml() {
  const limits = colorScaleEdges.slice(1, -1).map((edge) => `${Number(Math.abs(edge).toPrecision(3))}`);
  const bins = colorScaleEdges.slice(1).map((edge, index) => {
    const isOuter = index === 0 || index === limits.length - 1;
    const limit = index < limits.length ? `<small>${limits[index]}${isOuter ? "%" : ""}</small>` : "";
    return `<i style="background:rgb(${getBinColor(index).join()})">${limit}</i>`;
  });
  const longestLimit = Math.max(...limits.map((limit) => limit.length));
  return `<span class="legend-bins" style="--limit-length:${longestLimit}">${bins.join("")}</span>`;
}

function topicDescriptionHtml(displayed, topic) {
  const { group, method, note, series, source } = topic;
  const [{ metricKey, unit }] = series;
  const isDistance = metricKey.startsWith("lagrangian");
  const baselineName = displayName(displayed.baseline);
  const methodUrl = `evaluation-methods/index.html#${method || "evaluation-methods-observations"}`;
  // The two geostrophic currents are next to each other.
  const sibling = group === "Currents" && displayed.topics.find((other) => other.group === group && other !== topic);
  const isOnDiagram = activeVersion === defaultVersionValue && activeRegion === defaultRegionValue
    && activeTrack === "high_resolution" && series.some(({ comparison }) => comparison === "observations");
  const links = [
    sibling && `<a href="#${sibling.id}">${sibling.title}</a>`,
    isOnDiagram && `the <a href="taylor-diagram/index.html#${topic.id}">Taylor diagram</a>`,
  ].filter(Boolean);
  const name = isDistance ? "Distance" : `Error (<a href="${methodUrl}">RMSD</a>)`;
  return `<p>${[
    source,
    showPercentDiff ? `${name}, difference to ${baselineName} in %. The row of ${baselineName} is in ${unit}` : `${name} in ${unit}`,
    typeof note === "function" ? note(displayed) : note,
    isDistance ? `<a href="${methodUrl}">Method</a>` : "",
    links.length ? `See also ${links.join(" and ")}` : "",
  ].filter(Boolean).map((sentence) => `${sentence}.`).join(" ")}</p>`;
}

function topicHtml(displayed, topic, roomWidth) {
  const comparisons = placeComparisons(displayed.grid, topic, roomWidth);
  return `<section id="${topic.id}" class="score-card" data-group="${escapeAttribute(topic.group || topic.title)}">
    <header>${iconHtml(topic.icon || OTHER_ICON)}<div><h2>${topic.title}</h2>${topicDescriptionHtml(displayed, topic)}</div></header>
    <div class="comparisons">${comparisons.map((comparison) => comparisonHtml(displayed, topic, comparison)).join("")}</div></section>`;
}

function renderDetails(displayed) {
  const sections = document.getElementById("score-sections");
  if (!sections.querySelector(".score-card")) {
    sections.innerHTML = '<section class="score-card"><div class="comparisons"></div></section>';
  }
  displayed.grid = tableGrid(displayed);
  sections.innerHTML = cardRows(displayed)
    .map((topics) =>
      topics.length === 1
        ? topicHtml(displayed, topics[0], cardWidth())
        : `<div class="card-row">${topics.map((topic) => topicHtml(displayed, topic, halfCardWidth())).join("")}</div>`,
    )
    .join("");
  // One stop of the keyboard for each table, the arrows move inside.
  sections.querySelectorAll("table").forEach((table) => { table.querySelector(".score-value-cell").tabIndex = 0; });
}

function renderVariables(displayed) {
  const groups = new Map();
  displayed.topics.forEach(({ id, title, group = title }) => groups.has(group) || groups.set(group, id));
  document.getElementById("variable-list").innerHTML = [...groups]
    .map(([group, id]) => `<a href="#${id}">${group}</a>`)
    .join("");
}

// The two buttons give up their words before the variables have to slide.
function fitBar() {
  const bar = document.querySelector(".score-bar");
  const list = document.getElementById("variable-list");
  bar.classList.remove("has-icons", "is-sliding");
  for (const name of ["has-icons", "is-sliding"]) {
    if (list.scrollWidth > list.clientWidth) bar.classList.add(name);
  }
}

// The link has its class here: external-links.js would add its icon after the card under the bar is placed.
function renderVersion() {
  const anchor = parsedData.changelog_anchors[activeVersion];
  const region = activeRegion === defaultRegionValue ? "Forecasts" : `${regionLabel(activeRegion)}, forecasts`;
  document.getElementById("score-version").innerHTML =
    `${region} of 2024, scored with OceanBench ${escapeAttribute(activeVersion)}. <a class="external-link" href="${CHANGELOG_URL}${anchor ? `#${anchor}` : ""}">What changed</a> <span class="bold-note">Smaller is better. <b>Bold</b>: smallest error.</span>`;
}

// The variables that have no score against the only reference that is shown.
function renderHiddenVariables({ topics, allTopics }) {
  const hiddenTopics = allTopics.filter(({ id }) => !topics.some((topic) => topic.id === id));
  const names = [...new Set(hiddenTopics.map(({ group, title }) => (group || title).toLowerCase()))];
  const comparisons = new Set(hiddenTopics.flatMap(({ series }) => series.map(({ comparison }) => comparison)));
  const verb = verbFor(names);
  document.getElementById("hidden-variables").innerHTML = names.length === 0
    ? ""
    : `${capitalized(listText(names))} ${verb} only scored against ${comparisonsText([...comparisons])}. <a href="#${hiddenTopics[0].id}">Show ${verb === "is" ? "it" : "them"}</a>`;
}

// The card of the last click or link.
let askedCardId = null;

// The current card and its place in the window, after the last scroll.
let currentPlace = null;

function lineBelowBar() {
  return document.querySelector(".score-bar").offsetHeight + 60;
}

// The last row above this line is the one that is read. The last rows of the page cannot reach the bar:
// over the last screen of the page, the line moves from the bar to the bottom of the window.
function readingLine() {
  const longestScroll = document.documentElement.scrollHeight - window.innerHeight;
  const lastScreen = Math.min(longestScroll, window.innerHeight);
  const partLeft = (longestScroll - window.scrollY) / lastScreen;
  return Math.max(lineBelowBar(), window.innerHeight * (1 - partLeft));
}

// The whole card is in the window, or it fills half of it.
function isInView(card) {
  const { top, bottom, height } = card.getBoundingClientRect();
  return Math.min(bottom, window.innerHeight) - Math.max(top, 0) >= Math.min(height, window.innerHeight / 2);
}

// The card that was asked for, while it is in view or in the row that is read. Or else the first card of this row.
function currentCard() {
  const askedCard = askedCardId && document.getElementById(askedCardId);
  if (askedCard && isInView(askedCard)) return askedCard;
  const rows = [...document.getElementById("score-sections").children];
  const passedRows = rows.filter((row) => row.getBoundingClientRect().top <= readingLine());
  const row = passedRows[passedRows.length - 1] || rows[0];
  if (!row || row.matches(".score-card")) return row;
  return row.contains(askedCard) ? askedCard : row.firstElementChild;
}

function variableLink(card) {
  return [...document.querySelectorAll("#variable-list a")].find((link) => link.textContent === card.dataset.group);
}

// When there is no room for all names, the tray slides to this place, where the name is in the middle.
function trayPlace(link) {
  const list = link.parentElement;
  const middle = link.offsetLeft - Math.max(12, (list.clientWidth - link.offsetWidth) / 2);
  return Math.min(Math.max(0, middle), list.scrollWidth - list.clientWidth);
}

let moveTray = null;

// The blue shape slides to this name from the place where it is, also when it is still on its way.
// The tray follows the same clock, so that the eye sees one movement.
function showCurrentCell(previous, current) {
  const list = current.parentElement;
  moveTray?.();
  moveTray = null;
  const start = list.scrollLeft;
  const end = trayPlace(current);
  if (!previous || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    list.scrollLeft = end;
    return;
  }
  const shape = getComputedStyle(previous, "::before");
  const left = previous.offsetLeft + parseFloat(shape.left) - current.offsetLeft;
  const right = current.offsetWidth - parseFloat(shape.width) - left;
  const path = { left: [`${left}px`, "0px"], right: [`${right}px`, "0px"] };
  const slide = current.animate(path, { duration: 200, easing: "ease-out", pseudoElement: "::before" });
  let lastPlace = start;
  const move = () => {
    // A finger on the tray wins.
    if (move !== moveTray || list.scrollLeft !== lastPlace) return;
    const { progress } = slide.effect.getComputedTiming();
    list.scrollLeft = start + (end - start) * (progress ?? 1);
    lastPlace = list.scrollLeft;
    if (progress === null) moveTray = null;
    else requestAnimationFrame(move);
  };
  moveTray = move;
  move();
}

function markCurrentVariable() {
  const card = currentCard();
  if (!card) return;
  if (card.id !== askedCardId) askedCardId = null;
  const isBarAtTop = document.querySelector(".score-bar").getBoundingClientRect().top <= 0;
  const top = card.getBoundingClientRect().top;
  // The browser rounds each scroll. The first place is kept, so that the rounding does not add up.
  const isSamePlace = currentPlace?.id === card.id && Math.abs(top - currentPlace.top) < 1;
  if (!isBarAtTop) currentPlace = null;
  else if (!isSamePlace) currentPlace = { id: card.id, top };
  const current = variableLink(card);
  if (current.hasAttribute("aria-current")) return;
  const previous = document.querySelector("#variable-list [aria-current]");
  previous?.removeAttribute("aria-current");
  current.setAttribute("aria-current", "true");
  showCurrentCell(previous, current);
}

// The outline answers the click, also when the page does not have to move.
function outlineAskedCards(card) {
  const isWholeGroup = variableLink(card).hash === `#${card.id}`;
  document.querySelectorAll(".score-card").forEach((other) => {
    other.classList.remove("is-asked");
    // Reading the width starts the animation again.
    void other.offsetWidth;
    const isAsked = other === card || (isWholeGroup && other.dataset.group === card.dataset.group);
    other.classList.toggle("is-asked", isAsked);
  });
}

// New tables can have other heights. The current card keeps its place.
function restorePlace() {
  const card = currentPlace && document.getElementById(currentPlace.id);
  if (!card) return;
  const { top, height } = card.getBoundingClientRect();
  const isStillInCard = currentPlace.top + height > lineBelowBar();
  window.scrollBy(0, top - (isStillInCard ? currentPlace.top : parseFloat(getComputedStyle(card).scrollMarginTop)));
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

// The baseline and the colors it controls, in one line for the whole page. A phone shows the short words.
function renderLegend(displayed) {
  const choices = partitionReferencesLast(displayed.trackChallengerNames).map((name) => ({ value: name, text: displayNameText(name) }));
  document.getElementById("bar-baseline").innerHTML =
    `<span>${optionSelectHtml("baseline", "<span>Colors</span> vs", choices, displayed.baseline)}</span>
    <span>smaller <span>error</span></span>${legendBinsHtml()}<span>larger <span>error</span></span>
    <span class="legend-bold"><b>Bold</b>: smallest error</span>`;
}

function listedModels(displayed) {
  return displayed.trackChallengerNames.filter((name) => !isReferenceBaseline(name) && !isYourScores(name));
}

function modelChoiceHtml(displayed) {
  const choices = listedModels(displayed).map((name) => {
    const isBaseline = name === displayed.baseline;
    const state = `${isBaseline || isSelectedModel(name) ? " checked" : ""}${isBaseline ? ' disabled title="The baseline is always shown"' : ""}`;
    return `<label><input type="checkbox" id="model-${modelKey(name)}" value="${modelKey(name)}"${state}> ${displayName(name)}</label>`;
  });
  return `<span id="model-choice-label">Models shown</span><div id="model-choice" role="group" aria-labelledby="model-choice-label">${choices.join("")}</div>`;
}

// All models checked is the same as no choice.
function checkedModels() {
  const boxes = [...document.querySelectorAll("#model-choice input")];
  return boxes.every((box) => box.checked) ? "all" : boxes.filter((box) => box.checked).map((box) => box.value).join(",");
}

function regionLabel(region) {
  return regionLabels[region] || titleCase(region);
}

// The bar has room for one word, so a longer name is shown by its short id.
function renderRegions() {
  const regions = getRegionIds(parsedData).map((region) => ({
    value: region,
    text: regionLabel(region).includes(" ") ? region.toUpperCase() : regionLabel(region),
  }));
  const select = document.getElementById("option-region");
  select.innerHTML = choicesHtml(regions, activeRegion);
  select.title = regionLabel(activeRegion);
}

function onlyText(comparison) {
  return `${capitalized(comparisonsText([comparison]))} only`;
}

function renderOptions(displayed) {
  const versionTracks = getVersionTracks(getActiveVersionData(parsedData));
  const baselineName = displayName(displayed.baseline);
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
    modelChoiceHtml(displayed),
    displayed.comparisonChoices.length < 2 ? "" : optionSelectHtml(
      "against",
      "Scores against",
      [
        { value: "", text: capitalized(comparisonsText(displayed.comparisons)) },
        ...displayed.comparisonChoices.map((comparison) => ({ value: comparison, text: onlyText(comparison) })),
      ],
      displayed.shownComparison || "",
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
      "Version",
      getVersions(parsedData).map((version) => ({ value: version, text: version })),
      activeVersion,
    ),
    `<span>Your scores</span><span class="option-buttons"><button type="button" id="add-scores" aria-haspopup="dialog"${isFull ? ` disabled title="Up to ${YOUR_SCORES_MAXIMUM_COUNT} scores files. Remove one to add another."` : ""}>Add a file</button></span>`,
  ].join("");
}

// Each option that is not at its default value, with the value that resets it.
function changedOptions(displayed) {
  const models = listedModels(displayed);
  const shownModels = models.filter((name) => displayed.names.includes(name));
  const options = [
    { key: "version", isChanged: activeVersion !== defaultVersionValue, text: `Version ${activeVersion}`, resetValue: defaultVersionValue },
    { key: "track", isChanged: activeTrack !== "high_resolution", text: TRACK_LABELS[activeTrack], resetValue: "high_resolution" },
    { key: "models", isChanged: shownModels.length < models.length, text: `${shownModels.length} of ${models.length} models`, resetValue: "all" },
    { key: "against", isChanged: displayed.shownComparison, text: displayed.shownComparison && onlyText(displayed.shownComparison), resetValue: "" },
    { key: "scale", isChanged: maxScale !== DEFAULT_SCALE, text: `Strongest color at ${maxScale}%`, resetValue: DEFAULT_SCALE },
    { key: "display", isChanged: showPercentDiff, text: "Difference in %", resetValue: "value" },
    { key: LEAD_DAYS_URL_PARAMETER, isChanged: showAllLeadDays, text: "All lead days", resetValue: "key" },
    { key: "depths", isChanged: selectedDepths.size > 0, text: escapeAttribute(`Depth ${[...selectedDepths].map(depthLabel).join(", ")}`), resetValue: "" },
  ];
  return [
    ...options.filter(({ isChanged }) => isChanged),
    ...yourScoresEntries.map(({ key, document }) => ({ key: "your-scores", text: escapeAttribute(document.challenger), resetValue: key })),
  ];
}

function renderChangedOptions(displayed) {
  document.getElementById("changed-options").innerHTML = changedOptions(displayed)
    .map(
      ({ key, text, resetValue }) =>
        `<button type="button" data-reset-option="${key}" value="${escapeAttribute(resetValue)}" aria-label="Remove ${text}">${text}&nbsp;<span aria-hidden="true">&times;</span></button>`,
    )
    .join("");
}

async function changeVersion(version) {
  const previousVersion = activeVersion;
  activeVersion = version;
  await ensureActiveVersionLoaded().catch((error) => {
    console.error(error);
    activeVersion = previousVersion;
    linkProblems = [`The scores of version ${version} could not be loaded.`];
  });
  applyActiveVersion();
}

const OPTION_CHANGES = {
  version: changeVersion,
  region: (value) => { activeRegion = value; },
  track: (value) => { activeTrack = value; selectedDepths = new Set(); },
  models: (value) => { selectedModels = value === "all" ? null : new Set(value.split(",")); },
  against: (value) => { selectedComparison = value; },
  baseline: (value) => { selectedBaseline = value; },
  scale: (value) => { setMaxScale(Number(value)); },
  display: (value) => { showPercentDiff = value === "percent"; },
  [LEAD_DAYS_URL_PARAMETER]: (value) => { showAllLeadDays = value === ALL_LEAD_DAYS_VALUE; },
  depths: () => { selectedDepths = new Set(); },
  "your-scores": (key) => { removeYourScores(yourScoresEntries.find((entry) => entry.key === key)); },
};

async function changeOption(key, value) {
  linkProblems = [];
  await OPTION_CHANGES[key](value);
  const focusedId = document.activeElement?.id;
  renderAllTables();
  // The address does not keep the name of a variable that is no longer shown.
  if (isHashHidden()) window.history.replaceState(null, "", window.location.pathname + window.location.search);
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
  renderLegend(displayed);
  renderVariables(displayed);
  renderOptions(displayed);
  renderChangedOptions(displayed);
  renderVersion();
  fitBar();
  document.getElementById("one-degree-note").hidden = activeTrack !== "one_degree";
  renderMessages(displayed);
  renderDetails(displayed);
  renderHiddenVariables(displayed);
  document.getElementById("challenger-notes").innerHTML = buildChallengerNotesHtml(displayed.names);
  restorePlace();
  markCurrentVariable();
  writeUrlState();
}

// What the link of the page asks for and cannot have, until the visitor changes an option.
let linkProblems = [];

function renderMessages(displayed) {
  document.getElementById("score-messages").textContent = [...linkProblems, ...yourScoresDescription(displayed)]
    .filter(Boolean)
    .join("\n");
}

function verbFor(names) {
  return names.length > 1 || names[0]?.endsWith("s") ? "are" : "is";
}

// The names of a model come from all loaded versions, because this one may not have it.
function findLinkProblems(parameters) {
  const displayed = resolveDisplayedScores();
  if (!displayed) return [];
  const asked = (key) => parameters.get(key) || "";
  if (asked("version") && asked("version") !== activeVersion) {
    return [`Version ${asked("version")} could not be shown. This is version ${activeVersion}.`];
  }
  const labels = Object.assign({}, ...Object.values(parsedData.versions).map((version) => version.challenger_labels));
  const shownModels = displayed.trackChallengerNames.map(modelKey);
  const missingModels = [...asked("models").split(","), asked("baseline")]
    .filter((name) => name && !shownModels.includes(modelKey(name)))
    .map((name) => labels[name] || name);
  const hash = window.location.hash.slice(1);
  const missing = [
    asked("region") !== activeRegion && asked("region"),
    asked("track") !== activeTrack && (TRACK_LABELS[asked("track")] || asked("track")),
    ...missingModels,
    !displayed.allTopics.some(({ id }) => id === hash) && TOPICS.find(({ id }) => id === hash)?.title,
  ].filter(Boolean);
  const names = [...new Set(missing)];
  const region = activeRegion === getRegionIds(parsedData)[0] ? "" : ` for ${regionLabel(activeRegion)}`;
  const track = activeTrack === "one_degree" ? " at 1 degree" : "";
  return names.length === 0 ? [] : [`${listText(names)} ${verbFor(names)} not in version ${activeVersion}${region}${track}.`];
}

function comparisonFromHash() {
  const name = window.location.hash.replace(/^#(comparison-to-)?/, "");
  return Object.hasOwn(COMPARISON_LABELS, name) ? name : null;
}

function isHashHidden() {
  const id = comparisonFromHash() || window.location.hash.slice(1);
  const { allTopics, shownComparison } = resolveDisplayedScores() || {};
  if (!shownComparison || document.getElementById(id)) return false;
  return allTopics.some((topic) =>
    topicComparisons(topic).some(
      (table) => table.comparison !== shownComparison && [topic.id, table.id, table.comparison].includes(id),
    ),
  );
}

function goToHash() {
  // A link to scores that the options hide shows them.
  if (isHashHidden()) {
    selectedComparison = null;
    renderAllTables();
  }
  const comparison = comparisonFromHash();
  const id = window.location.hash.slice(1);
  // A link to a comparison that is not shown goes to its variable.
  const target = comparison
    ? document.querySelector(`#score-sections [id$="-${comparison}"]`)
    : document.getElementById(id) || document.getElementById(id.replace(/-\w+$/, ""));
  if (!target?.closest("#all-scores")) return;
  // The title of the card stays in view when there is room for it.
  const card = target.closest(".score-card") || target;
  const cardMargin = parseFloat(getComputedStyle(card).scrollMarginTop);
  const roomHeight = window.innerHeight - cardMargin;
  const placeInCard = target.getBoundingClientRect().top - card.getBoundingClientRect().top;
  if (card.offsetHeight <= roomHeight || placeInCard <= roomHeight / 2) {
    target.style.scrollMarginTop = `${placeInCard + cardMargin}px`;
  }
  // Until the page is loaded, the browser goes to the link itself, and Safari undoes an earlier jump.
  const isLoaded = document.readyState === "complete";
  if (isLoaded) target.scrollIntoView();
  if (!card.matches(".score-card")) return;
  askedCardId = card.id;
  if (isLoaded) markCurrentVariable();
  outlineAskedCards(card);
}

function askForVariable(hash) {
  window.location.hash = hash;
  goToHash();
}

// The cell reached by an arrow of the keyboard. All rows of a table have the same length.
function neighbourCell(cell, key) {
  const cells = [...cell.closest("table").querySelectorAll(".score-value-cell")];
  const rowLength = cell.parentElement.querySelectorAll(".score-value-cell").length;
  const steps = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -rowLength, ArrowDown: rowLength };
  return cells[cells.indexOf(cell) + steps[key]];
}

function attachCellKeyboard(page) {
  page.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeTapTooltip();
    if (!event.target.classList.contains("score-value-cell")) return;
    if (event.key === "Enter") event.target.querySelector(".viewer-link")?.click();
    const cell = neighbourCell(event.target, event.key);
    if (!cell) return;
    event.preventDefault();
    event.target.tabIndex = -1;
    cell.tabIndex = 0;
    cell.focus();
  });
  page.addEventListener("focusin", (event) => {
    if (event.target.matches(".score-value-cell:focus-visible")) openTapTooltip(event.target);
    if (event.target.matches("#variable-list a:focus-visible")) event.target.parentElement.scrollLeft = trayPlace(event.target);
  });
  page.addEventListener("focusout", closeTapTooltip);
}

// A table is pasted on a white page most of the time, so the copy is made in the light colors.
function copyInLight(event) {
  const page = event.currentTarget;
  if (page.classList.contains("is-copied")) return;
  const cells = page.querySelectorAll("[data-bin]");
  const paint = () => cells.forEach((cell) => { cell.style.cssText = getCellStyle(Number(cell.dataset.bin)); });
  page.classList.add("is-copied");
  paint();
  if (document.execCommand("copy")) event.preventDefault();
  page.classList.remove("is-copied");
  paint();
}

async function copyLink(link) {
  window.history.replaceState(null, "", link.hash);
  await navigator.clipboard.writeText(link.href);
  closeTapTooltip();
  openTapTooltip(link, "Link copied");
  setTimeout(() => { if (link.hasAttribute("data-tip-open")) closeTapTooltip(); }, 2000);
}

// The options open on the side of the bar with more room and scroll inside, so the page does not move.
function placeOptions() {
  const bar = document.querySelector(".score-bar .page-width").getBoundingClientRect();
  const siteMenu = document.getElementById("quarto-header").getBoundingClientRect();
  const roomAbove = bar.top - Math.max(siteMenu.bottom, 0);
  const roomBelow = window.innerHeight - bar.bottom;
  const options = document.getElementById("score-options");
  options.classList.toggle("is-above", roomAbove > roomBelow);
  options.style.maxHeight = `${Math.max(roomAbove, roomBelow) - 16}px`;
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
    if (event.target.closest("#model-choice")) changeOption("models", checkedModels());
  });

  page.addEventListener("click", (event) => {
    const link = event.target.closest("#variable-list a, #hidden-variables a, .score-card header a[href^='#']");
    if (!link || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    askForVariable(link.hash);
  });

  page.addEventListener("click", (event) => {
    const element = event.target.closest("#download-scores, [data-reset-option], #add-scores, .share-link");
    if (!element) return;
    // Without the right to copy, the link works as a normal link.
    if (element.matches(".share-link") && navigator.clipboard) {
      event.preventDefault();
      copyLink(element).catch(() => { goToHash(); });
    }
    if (element.closest("#score-options")) closeOptions();
    if (element.id === "download-scores") openExportDialog(EXPORT_FORMATS[0]);
    if (element.dataset.resetOption) changeOption(element.dataset.resetOption, element.value);
    if (element.id === "add-scores") yourScoresDialogElement().showModal();
  });

  document.addEventListener("click", (event) => {
    if (event.target.isConnected && !event.target.closest("#options-menu, dialog")) optionsMenu.open = false;
  });
  optionsMenu.addEventListener("toggle", placeOptions);

  optionsMenu.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeOptions();
  });

  page.addEventListener("copy", copyInLight);
  attachCellKeyboard(page);

  // The paper has one width, whatever the screen.
  for (const type of ["beforeprint", "afterprint"]) {
    window.addEventListener(type, () => {
      isPrinting = type === "beforeprint";
      page.classList.toggle("is-printing", isPrinting);
      renderAllTables();
    });
  }

  let isMarkScheduled = false;
  window.addEventListener("scroll", () => {
    if (isMarkScheduled) return;
    isMarkScheduled = true;
    requestAnimationFrame(() => {
      isMarkScheduled = false;
      markCurrentVariable();
      placeOptions();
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

  const modelsParameter = parameters.get("models");
  if (modelsParameter) OPTION_CHANGES.models(modelsParameter);

  const againstParameter = parameters.get("against");
  if (Object.hasOwn(COMPARISON_LABELS, againstParameter)) selectedComparison = againstParameter;

  const baselineParameter = parameters.get("baseline");
  if (baselineParameter) selectedBaseline = baselineParameter;

  const displayParameter = parameters.get("display");
  if (displayParameter) showPercentDiff = displayParameter === "percent";

  const depthsParameter = parameters.get("depths");
  if (depthsParameter && depthsParameter !== "all") {
    selectedDepths = new Set(depthsParameter.split(",").filter((depth) => depth !== ""));
  }

  showAllLeadDays = parameters.get(LEAD_DAYS_URL_PARAMETER) === ALL_LEAD_DAYS_VALUE;
  askedCell = parameters.get(CELL_URL_PARAMETER) || "";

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
  if (selectedModels) {
    parameters.set("models", [...selectedModels].join(","));
  }
  if (selectedComparison) {
    parameters.set("against", selectedComparison);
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
  if (askedCell) {
    parameters.set(CELL_URL_PARAMETER, askedCell);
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
    tip.role = "status";
    // A press on the link must not move the focus: that closes the note before the click.
    tip.addEventListener("mousedown", (event) => event.preventDefault());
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

function openTapTooltip(element, text = element.title) {
  if (!text) return;
  const tip = ensureTipElement();
  tip.textContent = text;
  const link = element.querySelector(".viewer-link");
  if (link) tip.insertAdjacentHTML("beforeend", `<a href="${escapeAttribute(link.href)}">See it on the map</a>`);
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
      ".detail-table .score-value-cell, .challenger-note-marker, .your-scores-marker",
    );
    if (!target) {
      closeTapTooltip();
      return;
    }
    // A finger has no hover: the first tap shows the explanation, with the link in it.
    event.preventDefault();
    const wasOpen = target.hasAttribute("data-tip-open");
    closeTapTooltip();
    if (!wasOpen) openTapTooltip(target);
  });
}

function followTheme() {
  let wasDark = isDarkMode();
  new MutationObserver(() => {
    if (isDarkMode() === wasDark) return;
    wasDark = isDarkMode();
    renderAllTables();
  }).observe(document.body, { attributes: true, attributeFilter: ["class"] });
}

function addViewerLinks() {
  import("./viewer/score-links.js")
    .then((links) => links.loadScoreAddresses())
    .then((address) => {
      viewerAddress = address;
      const askedId = askedCardId;
      renderAllTables();
      const askedCard = askedId && document.getElementById(askedId);
      if (askedCard) outlineAskedCards(askedCard);
      document.querySelector(".asked-cell")?.scrollIntoView({ block: "center", inline: "nearest" });
    })
    .catch((error) => console.error(error));
}

async function init() {
  if (!document.getElementById("scores-data")) return;
  const linkParameters = new URLSearchParams(window.location.search);
  applyUrlStateFromLocation();
  attachScoreListeners();
  attachTapTooltips();
  followTheme();
  // Also for the back button between two addresses with other options, where Chrome has no hashchange.
  window.addEventListener("popstate", () => {
    goToHash();
    writeUrlState();
  });
  await ensureActiveVersionLoaded().catch((error) => {
    console.error(error);
    activeVersion = resolveDefaultVersion(parsedData);
  });
  applyActiveVersion();
  linkProblems = findLinkProblems(linkParameters);
  renderAllTables();
  document.fonts.ready.then(fitBar);
  if (window.location.hash) goToHash();
  addViewerLinks();
  await loadYourScoresFromLocation();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
