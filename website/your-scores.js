// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

(function (root) {
  const SUPPORTED_SCHEMA_VERSION = 1;
  const YOUR_SCORES_KEY_PREFIX = "your__";
  const UNSAFE_KEY_CHARACTERS = /[^a-z0-9_]+/g;
  const DATE_PATTERN = /^\d{4}-\d{2}-\d{2}$/;
  // The smoothing-controlled RMSD of each reference and its diagnostics, read from the fields of its rows:
  // [diagnostic key prefix, row field, unit].
  const CONTROLLED_SUFFIXES = { glorys_reanalysis: "glorys", glo12_analysis: "glo12", observations: "observations" };
  const DIAGNOSTIC_FIELDS = [
    ["smoothing_width", "smoothing_width_km", "km"],
    ["smoothing_slope", "smoothing_slope", "1"],
    ["activity", "activity", "1"],
  ];
  const DIAGNOSTIC_METRICS = Object.fromEntries(
    Object.values(CONTROLLED_SUFFIXES).map((suffix) => [
      `smoothing_controlled_rmsd_variables_${suffix}`,
      DIAGNOSTIC_FIELDS.map(([prefix, field, unit]) => [`${prefix}_${suffix}`, field, unit]),
    ]),
  );
  const DEPTH_METRIC_KEYS = new Set([
    "rmsd_variables_glorys",
    "rmsd_variables_glo12",
    "rmsd_variables_observations",
    ...Object.keys(DIAGNOSTIC_METRICS),
    ...Object.values(DIAGNOSTIC_METRICS).flatMap((diagnostics) => diagnostics.map(([key]) => key)),
  ]);
  const FLAT_DEPTH_KEY = "flat";

  const METRIC_KEYS = {
    "rmsd_of_variables:glorys_reanalysis": "rmsd_variables_glorys",
    "rmsd_of_mixed_layer_depth:glorys_reanalysis": "rmsd_mld_glorys",
    "rmsd_of_geostrophic_currents:glorys_reanalysis": "rmsd_geostrophic_glorys",
    "deviation_of_lagrangian_trajectories:glorys_reanalysis": "lagrangian_glorys",
    "rmsd_of_variables:glo12_analysis": "rmsd_variables_glo12",
    "rmsd_of_mixed_layer_depth:glo12_analysis": "rmsd_mld_glo12",
    "rmsd_of_geostrophic_currents:glo12_analysis": "rmsd_geostrophic_glo12",
    "deviation_of_lagrangian_trajectories:glo12_analysis": "lagrangian_glo12",
    "rmsd_of_variables:observations": "rmsd_variables_observations",
    ...Object.fromEntries(
      Object.entries(CONTROLLED_SUFFIXES).map(([reference, suffix]) => [
        `smoothing_controlled_rmsd_of_variables:${reference}`,
        `smoothing_controlled_rmsd_variables_${suffix}`,
      ]),
    ),
  };

  const isObject = (value) => typeof value === "object" && value !== null && !Array.isArray(value);
  const isNumberOrNull = (value) => value === null || (typeof value === "number" && Number.isFinite(value));
  const isIntegerAtLeast = (minimum) => (value) => Number.isInteger(value) && value >= minimum;
  const isNonEmptyString = (value) => typeof value === "string" && value.length > 0;

  const REQUIRED_ROW_CHECKS = {
    metric: (value) => Object.keys(METRIC_KEYS).some((key) => key.startsWith(`${value}:`)),
    reference: (value) => Object.keys(METRIC_KEYS).some((key) => key.endsWith(`:${value}`)),
    variable: isNonEmptyString,
    standard_name: (value) => value === null || typeof value === "string",
    depth: isNonEmptyString,
    unit: (value) => typeof value === "string",
    lead_day: isIntegerAtLeast(1),
    value: isNumberOrNull,
  };

  function rowErrors(row, index) {
    if (!isObject(row)) return [`rows[${index}] is not an object`];
    return Object.entries(REQUIRED_ROW_CHECKS)
      .filter(([field, isValid]) => !(field in row) || !isValid(row[field]))
      .map(([field]) => `rows[${index}].${field} is missing or invalid`);
  }

  function headerErrors(document) {
    const checks = {
      oceanbench_version: isNonEmptyString,
      challenger: isNonEmptyString,
      region: (value) => isObject(value) && isNonEmptyString(value.id),
      lead_days_count: isIntegerAtLeast(1),
      challenger_code: (value) => typeof value === "string",
      created_at: isNonEmptyString,
      timings: isObject,
      rows: Array.isArray,
    };
    return Object.entries(checks)
      .filter(([field, isValid]) => !(field in document) || !isValid(document[field]))
      .map(([field]) => `${field} is missing or invalid`);
  }

  /** The reasons a parsed JSON value is not a supported scores file; empty when it is one. */
  function scoresFileErrors(document) {
    if (!isObject(document)) return ["The file is not a JSON object."];
    if (document.schema_version !== SUPPORTED_SCHEMA_VERSION) {
      return [
        `schema_version is ${document.schema_version === undefined ? "missing" : JSON.stringify(document.schema_version)}, ` +
          `this page reads version ${SUPPORTED_SCHEMA_VERSION}. Evaluate again with a recent oceanbench release`,
      ];
    }
    const errors = headerErrors(document);
    return errors.length > 0 ? errors : document.rows.flatMap(rowErrors).slice(0, 5);
  }

  function capitalize(text) {
    return text.charAt(0).toUpperCase() + text.slice(1).toLowerCase();
  }

  function depthKey(metricKey, depth) {
    return DEPTH_METRIC_KEYS.has(metricKey) ? capitalize(depth) : FLAT_DEPTH_KEY;
  }

  function addRow(depthsByMetric, row) {
    const metricKey = METRIC_KEYS[`${row.metric}:${row.reference}`];
    const withValue = addValue(depthsByMetric, metricKey, row, row.unit, row.value);
    return (DIAGNOSTIC_METRICS[metricKey] || [])
      .filter(([, field]) => field in row)
      .reduce((scores, [diagnosticKey, field, unit]) => addValue(scores, diagnosticKey, row, unit, row[field]), withValue);
  }

  function addValue(depthsByMetric, metricKey, row, unit, value) {
    const depths = depthsByMetric[metricKey] || {};
    const depth = depths[depthKey(metricKey, row.depth)] || { variables: {} };
    const variable = depth.variables[row.variable] || {
      standard_name: row.standard_name || "",
      unit,
      data: {},
    };
    return {
      ...depthsByMetric,
      [metricKey]: {
        ...depths,
        [depthKey(metricKey, row.depth)]: {
          variables: {
            ...depth.variables,
            [row.variable]: { ...variable, data: { ...variable.data, [String(row.lead_day)]: value } },
          },
        },
      },
    };
  }

  /** The scores of a valid scores file, in the shape of the published scores of the page. */
  function scoresFileToModelScores(document, name) {
    const depthsByMetric = document.rows.reduce(addRow, {});
    return Object.fromEntries(
      Object.entries(depthsByMetric).map(([metricKey, depths]) => [metricKey, { name, depths }]),
    );
  }

  /** A key for a table row that is safe to put in HTML and cannot collide with a published challenger. */
  function yourScoresKey(challengerName) {
    return YOUR_SCORES_KEY_PREFIX + challengerName.toLowerCase().replace(UNSAFE_KEY_CHARACTERS, "_");
  }

  /**
   * The published version to compare a scores file with: the forced version when there is one, the version of the file
   * when its scores are published, or the published version whose scores it computes. Null when there is none.
   */
  function comparedVersion(fileVersion, publishedVersions, compatibleVersions, forcedVersion) {
    if (forcedVersion) return publishedVersions.includes(forcedVersion) ? forcedVersion : null;
    if (publishedVersions.includes(fileVersion)) return fileVersion;
    return compatibleVersions[fileVersion] || null;
  }

  const api = {
    scoresFileErrors,
    scoresFileToModelScores,
    yourScoresKey,
    comparedVersion,
    SUPPORTED_SCHEMA_VERSION,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.OceanBenchYourScores = api;
})(typeof window !== "undefined" ? window : globalThis);
