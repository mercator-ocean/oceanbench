// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

(function (root) {
  const DRAWN_OF_THE_OBSERVATIONS = 1;
  const CAPTURED_OF_THE_OBSERVATIONS = 1;
  const DEFAULT_LAYER = { variable: "sea level anomaly", depth: "surface" };
  const DEFAULT_LEAD_DAY = 5;
  const COMPARE_PARAMETER = "compare";
  const COMPARE_STORAGE_KEY = "oceanbench-taylor-diagram-compare";
  const PLOT_LEFT = 62;
  const PLOT_TOP = 16;
  const PLOT_RIGHT_MARGIN = 18;
  const PLOT_BOTTOM_MARGIN = 64;
  const LARGEST_MAP_WIDTH = 720;
  const LARGEST_SHARE_OF_SCREEN_HEIGHT = 0.7;
  const FULL_SPAN = 1.45;
  const HEIGHT_RATIO = 1;
  const MINIMUM_SPAN = 0.08;
  const WHEEL_ZOOM_RATE = 0.002;
  const PINCH_WHEEL_ZOOM_RATE = 0.01;
  const WHEEL_LINE_PIXELS = 16;
  const WHEEL_PAGE_PIXELS = 400;
  const DRAG_THRESHOLD = 4;
  const DOUBLE_TAP_MILLISECONDS = 300;
  const DOUBLE_TAP_REACH = 30;
  const MODEL_COLOURS = 8;
  const EMPTY_MESSAGE = "No Taylor diagram scores in this version.";
  const NO_REFERENCE = "–";
  const CANNOT_BE_TOLD_APART = "Cannot be told apart from";
  const NO_RANGE = "Too few start dates for a range";
  const MINIMUM_ELLIPSE_RADIUS = 0.75;
  const RATIO_AXIS_TITLE = "standard deviation ratio";
  const CORRELATION_TITLE = "correlation";
  const LARGEST_RATIO = 1.2;
  const CORRELATION_TITLE_RADIUS = 1.52;
  const CORRELATION_TITLE_ANGLE = 45;
  const SPOKE_TICK_SHARE = 1.03;
  const SPOKE_LABEL_SHARE = 1.06;
  const WHOLE_MAP_CORRELATIONS = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99];
  const WHOLE_MAP_ERRORS = [0.25, 0.5, 0.75];
  const LARGEST_ERROR = 1.6;
  const WHOLE_MAP_RATIO_TICKS = [0, 0.5, 1];
  const TICK_LABEL_WIDTH = 34;
  const TICK_LABEL_HEIGHT = 16;
  const AMPLITUDE_LABEL = { text: "less ← → more variable", centredOnThePoint: "← →" };
  const OBSERVATIONS_CROSS_ARM = 7;
  const RING_LABEL_ANGLE = 143;
  const LOWEST_ERROR_RADIUS = CAPTURED_OF_THE_OBSERVATIONS / 2;
  const POINT_RADIUS = 5.6;
  const PERSISTENCE_TRIANGLE = [[0, -6.6], [-5.7, 3.3], [5.7, 3.3]];
  const TIP_GAPS = [14, 40, 80, 130, 200];
  const TIP_COVER_COST = 1000;
  const TIP_DISTANCE_COST = 2;
  const TIP_SOFT_COST = 40;
  const TIP_LARGEST_SHARE_OF_MAP_WIDTH = 0.5;
  const POINT_LABEL_PLACES = [
    [11, 4, "start"], [-11, 4, "end"], [5, -7, "start"], [5, 16, "start"], [-5, -7, "end"], [-5, 16, "end"],
    [0, -10, "middle"], [0, 20, "middle"], [19, -18, "start"], [19, 27, "start"], [-19, -18, "end"], [-19, 27, "end"],
    [27, 4, "start"], [-27, 4, "end"],
  ];
  const LABEL_TOP_ABOVE_BASELINE = 11.7;
  const LABEL_BOTTOM_BELOW_BASELINE = 3.9;
  const BESIDE_LABEL_PLACES = 8;
  const LINE_LABEL_GAP = 5;
  const LINE_LABEL_DROP = 12;
  const GLYPH_MIDDLE_ABOVE_BASELINE = 4;
  const LABEL_SAMPLE_STEP = 5;
  const LABEL_SAMPLE_HALF = 6.5;
  const LINE_LABEL_CLEARANCE = 3;
  const LABEL_SLIDE_STEP = 6;
  const LABEL_PATH_PADDING = 6;
  const MINIMUM_END_ANGLE = 8;
  const MAXIMUM_LABEL_TILT = 65;
  const LINE_CROSSING_COST = 1000;
  const GRID_CROSSING_COST = 300;
  const LABEL_OVERLAP_COST = 1000;
  const MARK_OVERLAP_COST = 600;
  const NEARER_OTHER_POINT_COST = 1200;
  const NEARER_OTHER_POINT_MARGIN = 4;
  const LABEL_REFINEMENTS = 2;
  const COST_ROUNDING = 1e-6;
  const CROWDED_LABEL_ROUNDS = 2;
  const LABEL_CLEARANCE = 3;
  const TARGET_RADIUS = 15;
  const CLOSE_POINT_PIXELS = 12;
  const VARIABLE_LABELS = {
    "sea level anomaly": "Sea level",
    temperature: "Temperature",
    salinity: "Salinity",
    "zonal current": "Eastward current",
    "meridional current": "Northward current",
  };
  const VARIABLE_ORDER = Object.keys(VARIABLE_LABELS);

  function variableLabel(variable) {
    return VARIABLE_LABELS[variable] || variable.charAt(0).toUpperCase() + variable.slice(1);
  }

  function depthLabel(depth) {
    if (depth === "surface") return "Surface";
    const metres = /^(\d+)(?:-(\d+))?m$/.exec(depth);
    if (!metres) return depth;
    return metres[2] === undefined ? `${metres[1]} m` : `${metres[1]}–${metres[2]} m`;
  }

  function hasPoint(cell) {
    return cell.captured !== null && cell.drawn !== null;
  }

  function sameLayer(cell, layer) {
    return cell.variable === layer.variable && cell.depth === layer.depth;
  }

  function availableLayers(data) {
    const layers = [];
    Object.values(data.cells)
      .flat()
      .filter(hasPoint)
      .forEach((cell) => {
        if (!layers.some((layer) => sameLayer(cell, layer))) layers.push({ variable: cell.variable, depth: cell.depth });
      });
    const variableRank = (variable) =>
      VARIABLE_ORDER.includes(variable) ? VARIABLE_ORDER.indexOf(variable) : VARIABLE_ORDER.length;
    return layers
      .map((layer, index) => ({ layer, index }))
      .sort((first, second) => variableRank(first.layer.variable) - variableRank(second.layer.variable) || first.index - second.index)
      .map(({ layer }) => layer);
  }

  function availableLeadDays(data, layer) {
    const leadDays = new Set(
      Object.values(data.cells)
        .flat()
        .filter((cell) => sameLayer(cell, layer) && hasPoint(cell))
        .map((cell) => cell.lead_day),
    );
    return [...leadDays].sort((first, second) => first - second);
  }

  function defaultLayer(layers) {
    return layers.find((layer) => sameLayer(layer, DEFAULT_LAYER)) || layers[0] || null;
  }

  function defaultLeadDay(leadDays) {
    if (leadDays.includes(DEFAULT_LEAD_DAY)) return DEFAULT_LEAD_DAY;
    return leadDays.length ? leadDays[Math.floor((leadDays.length - 1) / 2)] : null;
  }

  function mapPoint(captured, drawn) {
    const ratio = Math.sqrt(Math.max(drawn, 0));
    return {
      captured,
      drawn,
      ratio,
      correlation: ratio > 0 ? Math.max(-1, Math.min(1, captured / ratio)) : 0,
      x: captured,
      y: Math.sqrt(Math.max(drawn - captured * captured, 0)),
      error: Math.sqrt(Math.max(CAPTURED_OF_THE_OBSERVATIONS + drawn - 2 * captured, 0)),
    };
  }

  function standardDeviationRatioRange(drawnInterval) {
    if (!hasInterval(drawnInterval) || drawnInterval[0] < 0) return null;
    return drawnInterval.map(Math.sqrt);
  }

  const hundredths = (value) => Math.round(value * 100) / 100;

  function apart(ticks, gap) {
    return ticks.reduce((kept, tick) => (kept.length && Math.abs(tick.place - kept[kept.length - 1].place) < gap ? kept : [...kept, tick]), []);
  }

  function evenlySpaced(step, from, to) {
    const count = Math.round((to - from) / step);
    return Array.from({ length: count + 1 }, (unused, index) => hundredths(from + index * step));
  }

  function correlationSpokes(span) {
    const spokes =
      span > 1
        ? WHOLE_MAP_CORRELATIONS
        : span > 0.6
          ? [...evenlySpaced(0.1, 0.1, 0.9), 0.95, 0.99]
          : span > 0.3
            ? [...evenlySpaced(0.05, 0.05, 0.95), 0.97, 0.99]
            : span > 0.12
              ? [...evenlySpaced(0.02, 0.02, 0.98), 0.99, 0.995, 0.999]
              : [...evenlySpaced(0.01, 0.01, 0.99), 0.995, 0.999];
    return [...new Set(spokes)].sort((first, second) => first - second);
  }

  function ratioStep(span) {
    return span > 1 ? 0.5 : span > 0.6 ? 0.1 : span > 0.3 ? 0.05 : span > 0.12 ? 0.02 : 0.01;
  }

  function ratioArcs(span) {
    const step = ratioStep(span);
    const largest = Math.floor((LARGEST_RATIO - 1e-9) / step) * step;
    return evenlySpaced(step, step, largest).filter((ratio) => ratio < LARGEST_RATIO && Math.abs(ratio - 1) > 1e-9);
  }

  function errorRings(span) {
    const step = span > 1 ? 0.25 : span > 0.35 ? 0.1 : 0.05;
    return evenlySpaced(step, step, Math.floor((LARGEST_ERROR - 1e-9) / step) * step);
  }

  function polarPoint(radius, correlation) {
    const angle = Math.acos(correlation);
    return { x: radius * Math.cos(angle), y: radius * Math.sin(angle) };
  }

  function challengerKind(data, challengerName) {
    return challengerName === data.reference ? "reference" : "other";
  }

  function cellOf(data, challengerName, layer, leadDay) {
    return (data.cells[challengerName] || []).find((cell) => sameLayer(cell, layer) && cell.lead_day === leadDay) || null;
  }

  function modelPoints(data, layer, leadDay) {
    return Object.keys(data.cells)
      .map((challengerName) => [challengerName, cellOf(data, challengerName, layer, leadDay)])
      .filter(([, cell]) => cell && hasPoint(cell))
      .map(([challengerName, cell]) => ({
        name: challengerName,
        label: data.labels[challengerName] || challengerName,
        kind: challengerKind(data, challengerName),
        ...mapPoint(cell.captured, cell.drawn),
        errorBars: cell.error_bars || null,
        comparedWithReference: cell.compared_with_reference || null,
      }));
  }

  function missingPointsText(data, layer, leadDay) {
    const plottedNames = modelPoints(data, layer, leadDay).map((point) => point.name);
    return Object.keys(data.cells)
      .filter((name) => !plottedNames.includes(name))
      .map((name) => {
        const lastDay = Math.max(0, ...availableLeadDays({ cells: { [name]: data.cells[name] } }, layer));
        const place = lastDay > 0 && lastDay < leadDay ? `after day ${lastDay}` : "here";
        return `${data.labels[name] || name} has no point ${place}.`;
      })
      .join(" ");
  }

  function fullView() {
    return { x0: 0, y0: 0, span: FULL_SPAN };
  }

  function clampView(view) {
    const span = Math.max(MINIMUM_SPAN, Math.min(FULL_SPAN, view.span));
    const within = (value, largest) => Math.max(0, Math.min(largest, value));
    return { x0: within(view.x0, FULL_SPAN - span), y0: within(view.y0, (FULL_SPAN - span) * HEIGHT_RATIO), span };
  }

  function zoomView(view, focus, factor) {
    const span = Math.max(MINIMUM_SPAN, Math.min(FULL_SPAN, view.span * factor));
    const shrink = span / view.span;
    return clampView({ x0: focus.x - (focus.x - view.x0) * shrink, y0: focus.y - (focus.y - view.y0) * shrink, span });
  }

  function panView(view, dx, dy) {
    return clampView({ x0: view.x0 + dx, y0: view.y0 + dy, span: view.span });
  }

  function sameView(first, second) {
    return Math.abs(first.x0 - second.x0) < 1e-12 && Math.abs(first.y0 - second.y0) < 1e-12 && Math.abs(first.span - second.span) < 1e-12;
  }

  function modelColourIndex(data) {
    return Object.fromEntries(
      Object.keys(data.cells)
        .filter((name) => name !== data.reference)
        .sort()
        .map((name, index) => [name, (index % MODEL_COLOURS) + 1]),
    );
  }

  function layerLabel(layers, layer) {
    const sameVariable = layers.filter((other) => other.variable === layer.variable);
    if (sameVariable.length === 1 && layer.depth === "surface") return variableLabel(layer.variable);
    return `${variableLabel(layer.variable)}, ${layer.depth === "surface" ? "surface" : depthLabel(layer.depth)}`;
  }

  function comparedChallenger(data, requestedName) {
    if (!requestedName) return null;
    return Object.prototype.hasOwnProperty.call(data.cells, requestedName) ? requestedName : null;
  }

  function amplitudeSegment(point, box) {
    if (point.x === 0 && point.y === 0) return null;
    let low = 0;
    let high = LARGEST_RATIO / Math.hypot(point.x, point.y);
    for (const [direction, start, end] of [[point.x, box.x0, box.x1], [point.y, box.y0, box.y1]]) {
      if (direction === 0) {
        if (start > 0 || end < 0) return null;
        continue;
      }
      const first = start / direction;
      const second = end / direction;
      low = Math.max(low, Math.min(first, second));
      high = Math.min(high, Math.max(first, second));
    }
    if (!(high > low)) return null;
    return { from: { x: low * point.x, y: low * point.y }, to: { x: high * point.x, y: high * point.y } };
  }

  function signedPercent(percent, digits) {
    const shown = Math.abs(percent).toFixed(digits);
    if (Number(shown) === 0) return shown;
    return (percent < 0 ? "−" : "+") + shown;
  }

  function errorComparedWithReference(point, reference) {
    if (!reference || reference.error === 0) return NO_REFERENCE;
    return `${signedPercent((point.error / reference.error - 1) * 100, 0)} %`;
  }

  function hasInterval(interval) {
    return Array.isArray(interval) && interval.length === 2 && interval.every((value) => typeof value === "number" && Number.isFinite(value));
  }

  function valueWithRange(value, interval) {
    if (!hasInterval(interval)) return value.toFixed(2);
    return `${value.toFixed(2)} (${interval[0].toFixed(2)} to ${interval[1].toFixed(2)})`;
  }

  function rangeComparedWithReference(point) {
    if (!hasInterval(point.comparedWithReference)) return null;
    const [low, high] = point.comparedWithReference.map((fraction) => fraction * 100);
    const digits = Math.round(low) === Math.round(high) ? 1 : 0;
    return `${signedPercent(low, digits)} to ${signedPercent(high, digits)}`;
  }

  function comparedWithReferenceText(point, reference) {
    const error = errorComparedWithReference(point, reference);
    const range = rangeComparedWithReference(point);
    return range && error !== NO_REFERENCE ? `${error} (${range})` : error;
  }

  function tooCloseToReference(point) {
    if (!hasInterval(point.comparedWithReference)) return false;
    const [low, high] = point.comparedWithReference;
    return low <= 0 && high >= 0;
  }

  function ellipseShape(covariance, ellipseScale, pixelsPerUnit) {
    if (!Array.isArray(covariance) || covariance.length !== 3 || !covariance.every(Number.isFinite)) return null;
    const [acrossAcross, acrossUp, upUp] = covariance;
    const middle = (acrossAcross + upUp) / 2;
    const spread = Math.hypot((acrossAcross - upUp) / 2, acrossUp);
    const radius = (variance) => Math.sqrt(Math.max(variance, 0) * ellipseScale) * pixelsPerUnit;
    const angleUp = (Math.atan2(2 * acrossUp, acrossAcross - upUp) / 2) * (180 / Math.PI);
    const shape = { radiusAlong: radius(middle + spread), radiusAcross: radius(middle - spread), angle: angleUp === 0 ? 0 : -angleUp };
    return shape.radiusAlong >= MINIMUM_ELLIPSE_RADIUS ? shape : null;
  }

  function overlapArea(first, second) {
    const width = Math.min(first.x + first.w, second.x + second.w) - Math.max(first.x, second.x);
    const height = Math.min(first.y + first.h, second.y + second.h) - Math.max(first.y, second.y);
    return Math.max(0, width) * Math.max(0, height);
  }

  function leastCoveredPlace(places, others, penalty) {
    const costs = places.map((place) => others.reduce((sum, other) => sum + overlapArea(other, place.box), 0) + (penalty ? penalty(place) : 0));
    const best = costs.reduce((bestIndex, cost, index) => (bestIndex < 0 || cost < costs[bestIndex] ? index : bestIndex), -1);
    return best < 0 ? null : places[best];
  }

  function boxCrossesCircle(box, centreX, centreY, radius) {
    const nearestX = Math.max(box.x, Math.min(centreX, box.x + box.w));
    const nearestY = Math.max(box.y, Math.min(centreY, box.y + box.h));
    const farthestX = Math.max(Math.abs(box.x - centreX), Math.abs(box.x + box.w - centreX));
    const farthestY = Math.max(Math.abs(box.y - centreY), Math.abs(box.y + box.h - centreY));
    return Math.hypot(nearestX - centreX, nearestY - centreY) <= radius && radius <= Math.hypot(farthestX, farthestY);
  }

  function segmentCrossesBox(start, end, box) {
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    let low = 0;
    let high = 1;
    for (const [direction, room] of [[-dx, start.x - box.x], [dx, box.x + box.w - start.x], [-dy, start.y - box.y], [dy, box.y + box.h - start.y]]) {
      if (direction === 0) {
        if (room < 0) return false;
        continue;
      }
      const share = room / direction;
      if (direction < 0) low = Math.max(low, share);
      else high = Math.min(high, share);
      if (low > high) return false;
    }
    return true;
  }

  function startTaylorDiagram() {
    const container = document.getElementById("taylor-diagram-map");
    const dataElement = document.getElementById("taylor-diagram-data");
    if (!container || !dataElement) return;
    const data = JSON.parse(dataElement.textContent);
    const layers = availableLayers(data);
    if (!layers.length) {
      container.replaceChildren(Object.assign(document.createElement("p"), { textContent: EMPTY_MESSAGE }));
      return;
    }
    drawInteractiveMap(container, data, layers);
  }

  function readRequestedChoice(parameter, storageKey) {
    try {
      const fromAddress = new URLSearchParams(window.location.search).get(parameter);
      if (fromAddress) return fromAddress;
    } catch (error) {
      // the address cannot be read: fall back to the remembered choice
    }
    try {
      return window.localStorage.getItem(storageKey);
    } catch (error) {
      return null;
    }
  }

  function rememberChoice(parameter, storageKey, value) {
    try {
      if (value) window.localStorage.setItem(storageKey, value);
      else window.localStorage.removeItem(storageKey);
    } catch (error) {
      // storage is blocked: the choice lasts until the page is left
    }
    try {
      const address = new URL(window.location.href);
      if (value) address.searchParams.set(parameter, value);
      else address.searchParams.delete(parameter);
      window.history.replaceState(null, "", address);
    } catch (error) {
      // the address cannot be changed: nothing to keep
    }
  }

  function drawInteractiveMap(container, data, layers) {
    const SVG_NAMESPACE = "http://www.w3.org/2000/svg";
    const svg = container.querySelector("#taylor-map");
    const tip = container.querySelector("#taylor-tip");
    const resetButton = container.querySelector("#taylor-reset");
    const referenceLabel = data.labels[data.reference] || data.reference;
    const colourIndex = modelColourIndex(data);

    const initialLayer = defaultLayer(layers);
    const state = {
      layer: initialLayer,
      leadDay: defaultLeadDay(availableLeadDays(data, initialLayer)),
      compared: comparedChallenger(data, readRequestedChoice(COMPARE_PARAMETER, COMPARE_STORAGE_KEY)),
    };
    let view = fullView();
    let drawFrame = 0;
    let allPoints = [];
    let plotted = [];
    let visible = [];
    let placedBoxes = [];
    let baseObstacles = [];
    let baseLines = [];
    let gridLines = [];
    let lineLabels = [];
    let hiddenLineLabels = [];
    let hoverObstacles = [];
    let hoverLines = [];
    let ownedBoxes = [];
    let modelLineBoxes = {};
    let movedLabels = {};
    let tipPoint = null;
    let pathCount = 0;
    const textWidths = {};
    let hoveredOwner = null;
    let keepLabelSides = false;
    const labelSides = {};
    let reference = null;
    let domain = null;
    let scale = 1;
    let mapWidth = LARGEST_MAP_WIDTH;
    let plotWidth = mapWidth - PLOT_LEFT - PLOT_RIGHT_MARGIN;
    let plotHeight = plotWidth * HEIGHT_RATIO;

    const element = (name, attributes, text) => {
      const node = document.createElementNS(SVG_NAMESPACE, name);
      Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const twoDecimals = (value) => value.toFixed(2);
    const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
    const pointOf = (name) => allPoints.find((point) => point.name === name) || null;
    const screenX = (x) => PLOT_LEFT + (x - domain.x0) * scale;
    const screenY = (y) => PLOT_TOP + plotHeight - (y - domain.y0) * scale;
    const inside = (x, y, margin) =>
      x > domain.x0 + margin && x < domain.x1 - margin && y > domain.y0 + margin && y < domain.y1 - margin;
    const cropped = () => view.span < FULL_SPAN - 1e-9;
    const modelClass = (name) => (colourIndex[name] ? ` taylor-model-${colourIndex[name]}` : "");
    const overlaps = (first, second) =>
      first.x < second.x + second.w && first.x + first.w > second.x && first.y < second.y + second.h && first.y + first.h > second.y;
    const outsidePlot = (box) =>
      box.x < PLOT_LEFT + 2 || box.x + box.w > PLOT_LEFT + plotWidth - 2 || box.y < PLOT_TOP + 2 || box.y + box.h > PLOT_TOP + plotHeight - 2;

    function measureText(text, className, characterWidth) {
      const key = `${className}|${text}`;
      if (textWidths[key]) return textWidths[key];
      const probe = element("text", { x: -9999, y: -9999, class: className }, text);
      svg.append(probe);
      let width = 0;
      try {
        width = probe.getComputedTextLength();
      } catch (error) {
        width = 0;
      }
      probe.remove();
      if (!(width > 0)) return text.length * characterWidth;
      textWidths[key] = width;
      return width;
    }

    function labelBox(x, y, text, anchor, className, fontSize) {
      const width = measureText(text, className, fontSize * 0.56) + 4;
      const left = (anchor === "end" ? x - width + 2 : anchor === "middle" ? x - width / 2 : x - 2);
      return { x: left, y: y - fontSize * 0.9, w: width, h: fontSize * 1.2 };
    }

    const modelLabelBox = (x, y, text, anchor) => labelBox(x, y, text, anchor, "taylor-label", 13);
    const sampleBox = (x, y) => ({ x: x - LABEL_SAMPLE_HALF, y: y - LABEL_SAMPLE_HALF, w: 2 * LABEL_SAMPLE_HALF, h: 2 * LABEL_SAMPLE_HALF });
    const shrunk = (box, margin) => ({ x: box.x + margin, y: box.y + margin, w: box.w - 2 * margin, h: box.h - 2 * margin });
    const grown = (box, margin) => shrunk(box, -margin);
    const centredOn = (box, point) => Math.abs(box.x + box.w / 2 - point.screenX) < 0.5 && Math.abs(box.y + box.h / 2 - point.screenY) < 0.5;
    const coveredCost = (box, others, cost) => others.reduce((sum, other) => sum + (overlaps(other, box) ? cost + overlapArea(other, box) : 0), 0);
    const shownLabelPlace = (point) => movedLabels[point.name] || point.labelPlace;
    const circleLine = (key, x, y, radius, strong) => ({
      key,
      strong,
      crosses: (box) => boxCrossesCircle(box, screenX(x), screenY(y), radius * scale),
    });
    const polylineLine = (key, points, strong) => ({
      key,
      strong,
      crosses: (box) => points.some((point, index) => index > 0 && segmentCrossesBox(points[index - 1], point, box)),
    });
    const samplesFit = (samples, obstacles, lines) =>
      samples.every((box) => !outsidePlot(box) && !obstacles.some((other) => overlaps(other, box)) && !lines.some((line) => line.crosses(box)));
    const slideOffsets = (count, step) => Array.from({ length: 2 * count + 1 }, (unused, index) => (index % 2 ? 1 : -1) * Math.ceil(index / 2) * step);

    function pathText(parent, path, text, className, centred) {
      pathCount += 1;
      const id = `taylor-text-path-${pathCount}`;
      const definitions = element("defs", {});
      definitions.append(element("path", { id, d: path }));
      const node = element("text", { class: className, "text-anchor": centred ? "middle" : "start" });
      node.append(element("textPath", { href: `#${id}`, startOffset: centred ? "50%" : "0" }, text));
      parent.append(definitions, node);
      return node;
    }

    function straightSamples(start, along, length) {
      const up = { x: along.y, y: -along.x };
      const steps = Math.max(1, Math.ceil(length / LABEL_SAMPLE_STEP));
      return Array.from({ length: steps + 1 }, (unused, index) => {
        const distance = (length * index) / steps;
        return sampleBox(
          start.x + distance * along.x + GLYPH_MIDDLE_ABOVE_BASELINE * up.x,
          start.y + distance * along.y + GLYPH_MIDDLE_ABOVE_BASELINE * up.y,
        );
      });
    }

    function straightText(parent, start, along, length, text, className) {
      const end = { x: start.x + along.x * (length + LABEL_PATH_PADDING), y: start.y + along.y * (length + LABEL_PATH_PADDING) };
      return pathText(parent, `M ${start.x.toFixed(1)} ${start.y.toFixed(1)} L ${end.x.toFixed(1)} ${end.y.toFixed(1)}`, text, className, false);
    }

    const insideTheFrame = (samples) =>
      samples.every(
        (box) => Math.hypot(box.x + box.w / 2 - screenX(0), box.y + box.h / 2 - screenY(0)) <= LARGEST_RATIO * scale - LABEL_SAMPLE_HALF,
      );

    function circleLabelPlace(circle, text, obstacles, lines) {
      const centreX = screenX(circle.x);
      const centreY = screenY(circle.y);
      const radius = circle.radius * scale;
      const length = measureText(text, circle.className, 6.4);
      const preferred = (circle.preferred * Math.PI) / 180;
      const tilt = (MAXIMUM_LABEL_TILT * Math.PI) / 180;
      const lowestEnd = (MINIMUM_END_ANGLE * Math.PI) / 180;
      const step = LABEL_SLIDE_STEP / radius;
      const widestOffset = tilt + Math.abs(preferred - Math.PI / 2);
      for (const offset of slideOffsets(Math.ceil(widestOffset / step), step)) {
        const middle = preferred + offset;
        if (Math.abs(middle - Math.PI / 2) > tilt) continue;
        for (const baseline of [radius - GLYPH_MIDDLE_ABOVE_BASELINE]) {
          if (baseline <= 0) continue;
          const half = length / 2 / baseline;
          const first = middle + half;
          const last = middle - half;
          if (first > Math.PI - lowestEnd || last < lowestEnd) continue;
          const steps = Math.max(1, Math.ceil(length / LABEL_SAMPLE_STEP));
          const glyphRadius = baseline + GLYPH_MIDDLE_ABOVE_BASELINE;
          const sampleAt = (angle) => sampleBox(centreX + glyphRadius * Math.cos(angle), centreY - glyphRadius * Math.sin(angle));
          if (outsidePlot(sampleAt(first)) || outsidePlot(sampleAt(last))) continue;
          const samples = Array.from({ length: steps + 1 }, (unused, index) => sampleAt(first - (2 * half * index) / steps));
          if (!insideTheFrame(samples) || !samplesFit(samples, obstacles, lines)) continue;
          const padding = LABEL_PATH_PADDING / baseline;
          const at = (angle) => `${(centreX + baseline * Math.cos(angle)).toFixed(1)} ${(centreY - baseline * Math.sin(angle)).toFixed(1)}`;
          const largeArc = first - last + 2 * padding > Math.PI ? 1 : 0;
          return { path: `M ${at(first + padding)} A ${baseline.toFixed(1)} ${baseline.toFixed(1)} 0 ${largeArc} 1 ${at(last - padding)}`, samples, text };
        }
      }
      return null;
    }

    function placeLineLabel(spec, obstacles, softLines, hardLines) {
      const others = softLines.filter((line) => line.key !== spec.key);
      const otherRings = gridLines.filter((line) => line.key !== spec.key);
      const lineSets = [[...hardLines, ...others, ...otherRings], [...hardLines, ...others], hardLines];
      const tries = spec.texts.flatMap((text) => lineSets.map((lines) => ({ text, lines })));
      for (const { text, lines } of tries) {
        const place = circleLabelPlace(spec, text, obstacles, lines);
        if (place) return place;
      }
      return null;
    }

    const lineLabelBoxes = (place) => place.samples.map((box) => grown(box, LINE_LABEL_CLEARANCE));

    function drawLineLabels(parent, specs, obstacles, lines) {
      return specs
        .map((spec) => {
          const place = placeLineLabel(spec, obstacles, lines, []);
          if (!place) return null;
          const boxes = lineLabelBoxes(place);
          obstacles.push(...boxes);
          return { spec, place, boxes, node: pathText(parent, place.path, place.text, spec.className, true) };
        })
        .filter(Boolean);
    }

    function visibleSpokeReach(correlation) {
      const direction = polarPoint(1, correlation);
      const start = Math.max(0, domain.x0 / direction.x, domain.y0 / direction.y);
      const end = Math.min(LARGEST_RATIO, domain.x1 / direction.x, domain.y1 / direction.y);
      return end > start ? { start, end } : null;
    }

    function spokeLabelStarts(correlation, along, up, length) {
      const atTheFrame = polarPoint(LARGEST_RATIO * SPOKE_LABEL_SHARE, correlation);
      const beyondTheFrame = {
        x: screenX(atTheFrame.x) - up.x * GLYPH_MIDDLE_ABOVE_BASELINE,
        y: screenY(atTheFrame.y) - up.y * GLYPH_MIDDLE_ABOVE_BASELINE,
      };
      const reach = visibleSpokeReach(correlation);
      if (!reach) return [beyondTheFrame];
      const alongTheSpoke = [];
      for (let distance = reach.end * scale - length - LABEL_PATH_PADDING; distance >= reach.start * scale + LABEL_PATH_PADDING; distance -= LABEL_SLIDE_STEP) {
        alongTheSpoke.push({
          x: screenX(0) + distance * along.x + LINE_LABEL_GAP * up.x,
          y: screenY(0) + distance * along.y + LINE_LABEL_GAP * up.y,
        });
      }
      return [beyondTheFrame, ...alongTheSpoke];
    }

    function drawCorrelationTitle(group, taken) {
      const centre = polarPoint(CORRELATION_TITLE_RADIUS, Math.cos((CORRELATION_TITLE_ANGLE * Math.PI) / 180));
      const x = screenX(centre.x);
      const y = screenY(centre.y);
      const turn = 90 - CORRELATION_TITLE_ANGLE;
      const along = { x: Math.cos((turn * Math.PI) / 180), y: Math.sin((turn * Math.PI) / 180) };
      const up = { x: along.y, y: -along.x };
      const length = measureText(CORRELATION_TITLE, "taylor-correlation-title", 6.7);
      const samples = straightSamples(
        { x: x - (along.x * length) / 2 - up.x * GLYPH_MIDDLE_ABOVE_BASELINE, y: y - (along.y * length) / 2 - up.y * GLYPH_MIDDLE_ABOVE_BASELINE },
        along,
        length,
      );
      if (!samplesFit(samples, taken, [])) return false;
      group.append(
        element(
          "text",
          { x, y, dy: "0.35em", class: "taylor-correlation-title", "text-anchor": "middle", transform: `rotate(${turn} ${x.toFixed(1)} ${y.toFixed(1)})` },
          CORRELATION_TITLE,
        ),
      );
      taken.push(...samples);
      return true;
    }

    function drawSpokeLabels(group, spokes, taken) {
      let titled = drawCorrelationTitle(group, taken);
      [...spokes]
        .sort((first, second) => second - first)
        .forEach((correlation) => {
          const angle = Math.acos(correlation);
          const along = { x: Math.cos(angle), y: -Math.sin(angle) };
          const up = { x: along.y, y: -along.x };
          const texts = titled ? [String(correlation)] : [`${CORRELATION_TITLE} ${correlation}`, String(correlation)];
          for (const text of texts) {
            const length = measureText(text, "taylor-spoke-label", 6.7);
            const placed = spokeLabelStarts(correlation, along, up, length).some((start) => {
              const samples = straightSamples(start, along, length);
              if (!samplesFit(samples, taken, [])) return false;
              straightText(group, start, along, length, text, "taylor-spoke-label");
              taken.push(...samples);
              return true;
            });
            if (placed) {
              titled = titled || text.startsWith(CORRELATION_TITLE);
              break;
            }
          }
        });
    }

    function gridRingSpec(error) {
      return {
        key: `grid-${error}`,
        x: CAPTURED_OF_THE_OBSERVATIONS,
        y: 0,
        radius: error,
        preferred: RING_LABEL_ANGLE,
        className: "taylor-note taylor-ring-label",
        texts: [`RMSD ${error}`],
      };
    }

    function markBoxes() {
      return plotted.map((point) => [point.x, point.y]).map(([x, y]) => ({ x: screenX(x) - 7, y: screenY(y) - 7, w: 14, h: 14 }));
    }

    function placeAt(point, x, y, anchor) {
      return { x, y, anchor, box: modelLabelBox(x, y, point.label, anchor) };
    }

    function labelCandidates(point) {
      return POINT_LABEL_PLACES
        .slice(0, BESIDE_LABEL_PLACES)
        .map(([dx, dy, anchor]) => placeAt(point, point.screenX + dx, point.screenY + dy, anchor));
    }

    function crowdingCost(place, otherPlaces) {
      const clear = grown(place.box, LABEL_CLEARANCE);
      return otherPlaces.reduce((sum, other) => sum + coveredCost(clear, [other.box], LABEL_OVERLAP_COST), 0);
    }

    function placeLabels(taken, textObstacles, lines) {
      const marks = visible.map((point) => ({ x: point.screenX - 8, y: point.screenY - 8, w: 16, h: 16 }));
      if (!cropped()) {
        visible.forEach((point) => {
          point.labelPlace = null;
          point.labelObstacle = null;
        });
        placedBoxes = [...taken, ...marks];
        return;
      }
      const rank = (point) => (point.name === state.compared ? 0 : point.kind === "reference" ? 1 : 2);
      const order = [...visible].sort((first, second) => rank(first) - rank(second));
      const choices = order.map((point) => {
        const kept = keptSide(point);
        const allPlaces = kept ? [kept] : labelCandidates(point);
        const inPlot = allPlaces.filter((place) => !outsidePlot(place.box));
        const others = [...taken, ...marks].filter((box) => !centredOn(box, point));
        const places = (inPlot.length ? inPlot : allPlaces.slice(0, 1)).map((place) => ({ ...place, cost: labelPlaceCost(place, lines, others, point) }));
        const cheapestFirst = places.map((place, index) => ({ place, index })).sort((first, second) => first.place.cost - second.place.cost || first.index - second.index);
        return { point, places, cheapestFirst, best: null };
      });
      const placeCost = (choice, place) =>
        place.cost + crowdingCost(place, choices.filter((other) => other !== choice && other.best).map((other) => other.best));
      const choose = (choice) => {
        choice.best = cheapestPlace(choice, placeCost);
      };
      choices.forEach(choose);
      for (let pass = 0; pass < LABEL_REFINEMENTS; pass += 1) choices.forEach(choose);
      for (let round = 0; round < CROWDED_LABEL_ROUNDS; round += 1) moveCrowdedLabelsInPairs(choices, choose, placeCost);
      const pointMarks = marks.slice(0, visible.length);
      const keptBoxes = [];
      choices.forEach(({ point, best }) => {
        const otherMarks = pointMarks.filter((box) => !centredOn(box, point));
        const covers = (box) => overlaps(box, best.box);
        if (keptBoxes.some(covers) || otherMarks.some(covers) || textObstacles.some(covers)) {
          point.labelPlace = null;
          point.labelObstacle = null;
          return;
        }
        point.labelPlace = best;
        point.labelObstacle = grown(best.box, LABEL_CLEARANCE);
        keptBoxes.push(point.labelObstacle);
        labelSides[point.name] = { dx: best.x - point.screenX, dy: best.y - point.screenY, anchor: best.anchor };
      });
      placedBoxes = [...taken, ...keptBoxes, ...marks];
    }

    function cheapestPlace(choice, placeCost) {
      const cheapest = choice.cheapestFirst.reduce((found, { place, index }) => {
        if (found && place.cost > found.cost) return found;
        const cost = placeCost(choice, place);
        return !found || cost < found.cost || (cost === found.cost && index < found.index) ? { place, index, cost } : found;
      }, null);
      return cheapest ? cheapest.place : null;
    }

    function moveCrowdedLabelsInPairs(choices, choose, placeCost) {
      const total = () => choices.reduce((sum, choice) => sum + placeCost(choice, choice.best), 0);
      choices
        .filter((crowded) => placeCost(crowded, crowded.best) >= GRID_CROSSING_COST)
        .forEach((crowded) => {
          const neighbours = choices.filter(
            (other) => other !== crowded && crowded.places.some((place) => overlaps(grown(place.box, LABEL_CLEARANCE), other.best.box)),
          );
          neighbours.forEach((neighbour) => {
            let best = { cost: total(), places: [crowded.best, neighbour.best] };
            const othersAtLeast = choices.filter((other) => other !== crowded && other !== neighbour).reduce((sum, other) => sum + other.best.cost, 0);
            const neighbourAtLeast = neighbour.cheapestFirst[0].place.cost;
            crowded.places.forEach((place) => {
              if (place.cost + neighbourAtLeast + othersAtLeast > best.cost + COST_ROUNDING) return;
              crowded.best = place;
              choose(neighbour);
              const cost = total();
              if (cost < best.cost) best = { cost, places: [place, neighbour.best] };
            });
            [crowded.best, neighbour.best] = best.places;
          });
        });
    }

    const distanceToBox = (box, x, y) => Math.hypot(x - clamp(x, box.x, box.x + box.w), y - clamp(y, box.y, box.y + box.h));

    function labelPlaceCost(place, lines, others, point) {
      const clear = grown(place.box, LABEL_CLEARANCE);
      const crossings = lines.reduce((sum, line) => sum + (line.crosses(clear) ? (line.strong ? LINE_CROSSING_COST : GRID_CROSSING_COST) : 0), 0);
      const ownDistance = distanceToBox(place.box, point.screenX, point.screenY);
      const otherDistances = visible.filter((other) => other !== point).map((other) => distanceToBox(place.box, other.screenX, other.screenY));
      const nearerOtherPoint = otherDistances.some((distance) => distance < ownDistance + NEARER_OTHER_POINT_MARGIN);
      return crossings + coveredCost(clear, others, MARK_OVERLAP_COST) + (nearerOtherPoint ? NEARER_OTHER_POINT_COST : 0);
    }

    function moveLabelsOffTheHoverPaths(group) {
      const lines = [...baseLines, ...gridLines, ...hoverLines];
      const hit = (box) => hoverLines.some((line) => line.crosses(box));
      let obstacles = [...baseObstacles];
      visible.forEach((point) => {
        if (!point.labelPlace || !hit(point.labelObstacle)) return;
        const ownBoxes = [point.labelObstacle];
        const others = obstacles.filter((box) => !ownBoxes.includes(box) && !centredOn(box, point));
        const otherPlaces = visible.filter((other) => other !== point && other.labelPlace).map(shownLabelPlace);
        const cost = (place) => labelPlaceCost(place, lines, others, point) + crowdingCost(place, otherPlaces);
        const candidates = labelCandidates(point).filter((place) => !outsidePlot(place.box));
        const best = leastCoveredPlace(candidates, [], cost);
        if (!best || cost(best) >= cost(point.labelPlace)) return;
        const obstacle = grown(best.box, LABEL_CLEARANCE);
        movedLabels[point.name] = { ...best, obstacle };
        obstacles = [...obstacles.filter((box) => !ownBoxes.includes(box)), obstacle];
        point.labelNode.setAttribute("display", "none");
        group.append(element("text", { x: best.x, y: best.y, class: "taylor-label", "text-anchor": best.anchor }, point.label));
      });
      return obstacles;
    }

    function keptSide(point) {
      const side = labelSides[point.name];
      if (!keepLabelSides || !side) return null;
      const x = point.screenX + side.dx;
      const y = point.screenY + side.dy;
      const place = placeAt(point, x, y, side.anchor);
      return outsidePlot(place.box) ? null : place;
    }

    function pointClass(point) {
      return point.name === state.compared ? "compared" : point.kind;
    }

    function ellipseOf(point, className) {
      const shape = point.errorBars && ellipseShape(point.errorBars.map_covariance, data.ellipse_scale, scale);
      if (!shape) return null;
      const x = screenX(point.x);
      const y = screenY(point.y);
      return element("ellipse", {
        cx: x,
        cy: y,
        rx: shape.radiusAlong,
        ry: shape.radiusAcross,
        transform: `rotate(${shape.angle} ${x} ${y})`,
        class: className,
      });
    }

    function drawChart() {
      if (drawFrame) cancelAnimationFrame(drawFrame);
      drawFrame = 0;
      svg.dataset.zoomed = String(cropped());
      resetButton.hidden = !cropped();
      domain = { x0: view.x0, x1: view.x0 + view.span, y0: view.y0, y1: view.y0 + view.span * HEIGHT_RATIO };
      scale = plotWidth / view.span;
      svg.replaceChildren();
      hiddenLineLabels = [];
      const { frame, rings } = drawPlotArea();
      const markObstacles = markBoxes();
      const taken = [...markObstacles];
      const span = view.span;
      const gridErrors = cropped() ? errorRings(span) : WHOLE_MAP_ERRORS;
      const selected = state.compared && pointOf(state.compared);
      const spokes = drawGrid(rings, frame, span, gridErrors);
      const observationsCross = drawObservations();
      const spokeLabels = element("g", { class: "taylor-spoke-labels" });
      svg.append(spokeLabels);
      drawSpokeLabels(spokeLabels, spokes, taken);
      drawAxes(span);
      svg.append(observationsCross);
      placePoints();
      drawEllipses(selected);
      const paths = element("g", { id: "taylor-paths", "clip-path": "url(#taylor-clip)" });
      const labels = element("g", { id: "taylor-line-labels" });
      const hover = element("g", { id: "taylor-hover" });
      const marks = element("g", { "clip-path": "url(#taylor-clip)" });
      svg.append(paths, labels, hover, marks);
      hoveredOwner = null;
      drawLines(paths, labels, selected, gridErrors, taken, markObstacles.length);
      tipPoint = null;
      drawPoints(marks);
      drawPointTargets();
    }

    function drawPlotArea() {
      const definitions = element("defs", {});
      const clip = element("clipPath", { id: "taylor-clip" });
      clip.append(element("rect", { x: PLOT_LEFT, y: PLOT_TOP, width: plotWidth, height: plotHeight }));
      const disc = element("clipPath", { id: "taylor-disc" });
      disc.append(element("circle", { cx: screenX(0), cy: screenY(0), r: LARGEST_RATIO * scale }));
      definitions.append(clip, disc);
      svg.append(definitions, element("rect", { x: PLOT_LEFT, y: PLOT_TOP, width: plotWidth, height: plotHeight, class: "taylor-plot" }));
      const frame = element("g", { "clip-path": "url(#taylor-clip)" });
      const rings = element("g", { "clip-path": "url(#taylor-disc)" });
      frame.append(rings);
      svg.append(frame);
      return { frame, rings };
    }

    function drawGrid(rings, frame, span, gridErrors) {
      const perfectX = CAPTURED_OF_THE_OBSERVATIONS;
      ratioArcs(span).forEach((ratio) =>
        rings.append(element("circle", { cx: screenX(0), cy: screenY(0), r: ratio * scale, class: "taylor-arc" })),
      );
      const spokes = correlationSpokes(span);
      spokes.forEach((correlation) => {
        const end = polarPoint(LARGEST_RATIO, correlation);
        rings.append(element("line", { x1: screenX(0), y1: screenY(0), x2: screenX(end.x), y2: screenY(end.y), class: "taylor-spoke" }));
      });
      gridErrors.forEach((error) =>
        rings.append(element("circle", { cx: screenX(perfectX), cy: screenY(0), r: error * scale, class: "taylor-ring" })),
      );
      rings.append(
        element("circle", { cx: screenX(0), cy: screenY(0), r: Math.sqrt(DRAWN_OF_THE_OBSERVATIONS) * scale, class: "taylor-observed" }),
        element("circle", { cx: screenX(LOWEST_ERROR_RADIUS), cy: screenY(0), r: LOWEST_ERROR_RADIUS * scale, class: "taylor-lowest-error" }),
      );
      frame.append(element("circle", { cx: screenX(0), cy: screenY(0), r: LARGEST_RATIO * scale, class: "taylor-frame" }));
      spokes.forEach((correlation) => {
        const start = polarPoint(LARGEST_RATIO, correlation);
        const end = polarPoint(LARGEST_RATIO * SPOKE_TICK_SHARE, correlation);
        frame.append(element("line", { x1: screenX(start.x), y1: screenY(start.y), x2: screenX(end.x), y2: screenY(end.y), class: "taylor-spoke-tick" }));
      });
      return spokes;
    }

    function drawObservations() {
      const perfectX = CAPTURED_OF_THE_OBSERVATIONS;
      const observationsCross = element("g", { class: "taylor-observations" });
      if (inside(perfectX, 0.0001, -0.02)) {
        const arm = OBSERVATIONS_CROSS_ARM;
        observationsCross.append(
          element("line", { x1: screenX(perfectX) - arm, y1: screenY(0), x2: screenX(perfectX) + arm, y2: screenY(0), class: "taylor-perfect" }),
          element("line", { x1: screenX(perfectX), y1: screenY(0) - arm, x2: screenX(perfectX), y2: screenY(0) + arm, class: "taylor-perfect" }),
        );
      }
      return observationsCross;
    }

    function drawEllipses(selected) {
      const ellipses = element("g", { class: "taylor-ellipses", "clip-path": "url(#taylor-clip)" });
      svg.append(ellipses);
      visible
        .filter((point) => point !== selected)
        .map((point) => ellipseOf(point, "taylor-ellipse taylor-ellipse-other"))
        .filter(Boolean)
        .forEach((ellipse) => ellipses.append(ellipse));
      const selectedEllipse = selected && ellipseOf(selected, `taylor-ellipse taylor-ellipse-${pointClass(selected)}${modelClass(selected.name)}`);
      if (selectedEllipse) ellipses.append(selectedEllipse);
    }

    function placePoints() {
      plotted.forEach((point) => {
        point.screenX = screenX(point.x);
        point.screenY = screenY(point.y);
      });
      visible = plotted.filter((point) => inside(point.x, point.y, 0));
    }

    function drawLines(paths, labels, selected, gridErrors, taken, markCount) {
      const perfectX = CAPTURED_OF_THE_OBSERVATIONS;
      const selectedLine = selected ? drawAmplitudeLine(paths, selected) : null;
      const strongCircles = [
        circleLine("observed", 0, 0, Math.sqrt(DRAWN_OF_THE_OBSERVATIONS), true),
        circleLine("lowest-error", LOWEST_ERROR_RADIUS, 0, LOWEST_ERROR_RADIUS, true),
      ];
      baseLines = [...strongCircles, selectedLine].filter(Boolean);
      gridLines = gridErrors.map((error) => circleLine(`grid-${error}`, perfectX, 0, error, false));
      placeLabels(taken, taken.slice(markCount), [...baseLines, ...gridLines]);
      const obstacles = [...placedBoxes];
      modelLineBoxes = {};
      const keepModelLineBoxes = (name, draw) => {
        const before = obstacles.length;
        draw();
        modelLineBoxes[name] = [...(modelLineBoxes[name] || []), ...obstacles.slice(before)];
      };
      if (selected && selectedLine) keepModelLineBoxes(selected.name, () => drawAmplitudeLabel(labels, selected, selectedLine, obstacles, baseLines));
      lineLabels = drawLineLabels(labels, gridErrors.map(gridRingSpec), obstacles, baseLines);
      baseObstacles = obstacles;
    }

    function drawPoints(marks) {
      const height = (point) => (point.name === state.compared ? 2 : point.kind === "reference" ? 1 : 0);
      const lowestFirst = [...visible].sort((first, second) => height(first) - height(second));
      lowestFirst.forEach((point) => {
        marks.append(pointMark(point, `taylor-point taylor-point-${pointClass(point)}${modelClass(point.name)}`));
      });
      visible.forEach((point) => {
        const place = point.labelPlace;
        point.labelNode = null;
        if (!place) return;
        point.labelNode = element("text", { x: place.x, y: place.y, class: "taylor-label", "text-anchor": place.anchor }, point.label);
        marks.append(point.labelNode);
      });
    }

    function pointMark(point, className) {
      if (point.kind !== "reference") return element("circle", { cx: point.screenX, cy: point.screenY, r: POINT_RADIUS, class: className });
      const corners = PERSISTENCE_TRIANGLE.map(([dx, dy]) => `${(point.screenX + dx).toFixed(1)},${(point.screenY + dy).toFixed(1)}`);
      return element("polygon", { points: corners.join(" "), class: `${className} taylor-point-persistence` });
    }

    function drawPointTargets() {
      visible.forEach((point) => {
        const target = element("circle", {
          cx: point.screenX,
          cy: point.screenY,
          r: TARGET_RADIUS,
          class: "taylor-target",
          tabindex: 0,
          role: "button",
          "aria-label": `${point.label}, correlation ${twoDecimals(point.correlation)}, standard deviation ratio ${twoDecimals(point.ratio)}`,
          "aria-pressed": String(point.name === state.compared),
        });
        target.addEventListener("focus", () => showTip(point));
        target.addEventListener("blur", hideTip);
        target.addEventListener("click", (event) => {
          compare((nearestVisiblePoint(viewBoxPosition(event), TARGET_RADIUS) || point).name);
        });
        target.addEventListener("keydown", (event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            compare(point.name);
          }
        });
        svg.append(target);
      });
    }

    function edgeRatios(span) {
      if (!cropped()) return WHOLE_MAP_RATIO_TICKS;
      return [...new Set([...ratioArcs(span), 1, LARGEST_RATIO])].sort((first, second) => first - second);
    }

    function drawAxes(span) {
      const ratios = edgeRatios(span);
      const digits = !cropped() || ratioStep(span) >= 0.1 ? 1 : 2;
      const bottom = PLOT_TOP + plotHeight;
      const crossing = (ratio, across) => (ratio >= across ? Math.sqrt(ratio * ratio - across * across) : null);
      const bottomEnd = crossing(LARGEST_RATIO, domain.y0);
      const leftEnd = crossing(LARGEST_RATIO, domain.x0);
      const bottomRight = bottomEnd === null ? null : screenX(Math.min(domain.x1, bottomEnd));
      const leftTop = leftEnd === null ? null : screenY(Math.min(domain.y1, leftEnd));
      if (bottomRight !== null && bottomRight > PLOT_LEFT) {
        svg.append(element("line", { x1: PLOT_LEFT, y1: bottom, x2: bottomRight, y2: bottom, class: "taylor-axis" }));
      }
      if (leftTop !== null && leftTop < bottom) {
        svg.append(element("line", { x1: PLOT_LEFT, y1: leftTop, x2: PLOT_LEFT, y2: bottom, class: "taylor-axis" }));
      }
      const bottomTicks = ratios
        .map((ratio) => ({ ratio, along: crossing(ratio, domain.y0) }))
        .filter(({ along }) => along !== null && along >= domain.x0 - 1e-9 && along <= domain.x1 + 1e-9)
        .map(({ ratio, along }) => ({ ratio, place: screenX(along) }));
      const leftTicks = ratios
        .map((ratio) => ({ ratio, along: crossing(ratio, domain.x0) }))
        .filter(({ along }) => along !== null && along >= domain.y0 - 1e-9 && along <= domain.y1 + 1e-9)
        .map(({ ratio, along }) => ({ ratio, place: screenY(along) }));
      bottomTicks.forEach(({ place }) => svg.append(element("line", { x1: place, y1: bottom, x2: place, y2: bottom + 5, class: "taylor-axis" })));
      leftTicks.forEach(({ place }) => svg.append(element("line", { x1: PLOT_LEFT - 5, y1: place, x2: PLOT_LEFT, y2: place, class: "taylor-axis" })));
      apart(bottomTicks, TICK_LABEL_WIDTH).forEach(({ ratio, place }) =>
        svg.append(element("text", { x: place, y: bottom + 19, class: "taylor-tick", "text-anchor": "middle" }, ratio.toFixed(digits))),
      );
      apart(leftTicks, TICK_LABEL_HEIGHT).forEach(({ ratio, place }) =>
        svg.append(element("text", { x: PLOT_LEFT - 9, y: place + 4, class: "taylor-tick", "text-anchor": "end" }, ratio.toFixed(digits))),
      );
      const titleX = bottomRight !== null && bottomRight > PLOT_LEFT + 120 ? (PLOT_LEFT + bottomRight) / 2 : PLOT_LEFT + plotWidth / 2;
      const titleY = leftTop !== null && leftTop < bottom - 120 ? (leftTop + bottom) / 2 : PLOT_TOP + plotHeight / 2;
      svg.append(
        element("text", { x: titleX, y: bottom + 46, class: "taylor-axis-title", "text-anchor": "middle" }, RATIO_AXIS_TITLE),
        element("text", { x: 15, y: titleY, class: "taylor-axis-title", "text-anchor": "middle", transform: `rotate(-90 15 ${titleY})` }, RATIO_AXIS_TITLE),
      );
    }

    function drawAmplitudeLine(group, point) {
      const segment = amplitudeSegment(point, domain);
      if (!segment) return null;
      const from = { x: screenX(segment.from.x), y: screenY(segment.from.y) };
      const to = { x: screenX(segment.to.x), y: screenY(segment.to.y) };
      group.append(element("line", { x1: from.x, y1: from.y, x2: to.x, y2: to.y, class: `taylor-amplitude taylor-amplitude-${pointClass(point)}${modelClass(point.name)}` }));
      return { ...polylineLine(`amplitude-${point.name}`, [from, to], true), from, to };
    }

    function drawAmplitudeLabel(group, point, line, obstacles, lines) {
      const length = Math.hypot(line.to.x - line.from.x, line.to.y - line.from.y);
      if (!(length > 0)) return;
      const along = { x: (line.to.x - line.from.x) / length, y: (line.to.y - line.from.y) / length };
      if (along.x < 0) return;
      const up = { x: along.y, y: -along.x };
      const pointAt = (point.screenX - line.from.x) * along.x + (point.screenY - line.from.y) * along.y;
      const className = "taylor-amplitude-label";
      const { text, centredOnThePoint } = AMPLITUDE_LABEL;
      const width = measureText(text, className, 6.1);
      if (width + 2 * LABEL_PATH_PADDING > length) return;
      const centreEnd = text.indexOf(centredOnThePoint) + centredOnThePoint.length;
      const centreAt = measureText(text.slice(0, centreEnd), className, 6.1) - measureText(centredOnThePoint, className, 6.1) / 2;
      for (const offset of slideOffsets(Math.ceil(length / LABEL_SLIDE_STEP), LABEL_SLIDE_STEP)) {
        const startAt = pointAt - centreAt + offset;
        if (startAt < LABEL_PATH_PADDING || startAt + width > length - LABEL_PATH_PADDING) continue;
        for (const shift of [LINE_LABEL_GAP, -LINE_LABEL_DROP]) {
          const start = { x: line.from.x + startAt * along.x + shift * up.x, y: line.from.y + startAt * along.y + shift * up.y };
          const samples = straightSamples(start, along, width);
          if (!samplesFit(samples, obstacles, [])) continue;
          straightText(group, start, along, width, text, className);
          obstacles.push(...samples);
          return;
        }
      }
    }

    function drawHoverPaths(owner) {
      const hover = svg.querySelector("#taylor-hover");
      hover.replaceChildren();
      hiddenLineLabels.forEach((label) => label.node.removeAttribute("display"));
      hiddenLineLabels = [];
      Object.keys(movedLabels).forEach((name) => {
        const point = visible.find((other) => other.name === name);
        if (point && point.labelNode) point.labelNode.removeAttribute("display");
      });
      movedLabels = {};
      hoverObstacles = [];
      hoverLines = [];
      ownedBoxes = [];
      tipPoint = null;
      hoveredOwner = owner ? owner.name : null;
      if (!owner) return;
      const lines = element("g", { "clip-path": "url(#taylor-clip)" });
      const labels = element("g", {});
      const ellipse = element("g", { "clip-path": "url(#taylor-clip)" });
      hover.append(ellipse, lines, labels);
      const ownerEllipse = ellipseOf(owner, `taylor-ellipse taylor-ellipse-hover${modelClass(owner.name)}`);
      if (ownerEllipse) ellipse.append(ownerEllipse);
      const amplitude = owner.name !== state.compared ? drawAmplitudeLine(lines, owner) : null;
      if (amplitude) hoverLines.push(amplitude);
      const withMovedLabels = moveLabelsOffTheHoverPaths(labels);
      hiddenLineLabels = lineLabels.filter((label) => label.place.samples.some((box) => hoverLines.some((line) => line.crosses(box))));
      const hiddenBoxes = new Set(hiddenLineLabels.flatMap((label) => label.boxes));
      const obstacles = withMovedLabels.filter((box) => !hiddenBoxes.has(box));
      const allLines = [...baseLines, ...hoverLines];
      const amplitudeStart = obstacles.length;
      const amplitudeAlreadyNamed = svg.querySelector("#taylor-line-labels .taylor-amplitude-label") !== null;
      if (amplitude && !amplitudeAlreadyNamed) drawAmplitudeLabel(labels, owner, amplitude, obstacles, allLines);
      const amplitudeBoxes = obstacles.slice(amplitudeStart);
      hiddenLineLabels.forEach((label) => {
        label.node.setAttribute("display", "none");
        const place = placeLineLabel(label.spec, obstacles, baseLines, hoverLines);
        if (place) {
          obstacles.push(...lineLabelBoxes(place));
          pathText(labels, place.path, place.text, label.spec.className, true);
        }
      });
      ownedBoxes = [...amplitudeBoxes, ...(modelLineBoxes[owner.name] || [])];
      hoverObstacles = obstacles;
    }

    function tipPlaces(point, width, height) {
      const sides = (gap) => [
        [gap, -height / 2],
        [-gap - width, -height / 2],
        [-width / 2, -gap - height],
        [-width / 2, gap],
        [gap, -gap - height],
        [-gap - width, -gap - height],
        [gap, gap],
        [-gap - width, gap],
      ];
      return TIP_GAPS.flatMap((gap) =>
        sides(gap).map(([dx, dy]) => ({ gap, box: { x: point.screenX + dx, y: point.screenY + dy, w: width, h: height } })),
      );
    }

    function placeTip(point) {
      const frame = svg.getBoundingClientRect();
      const ratio = frame.width / mapWidth;
      if (!(ratio > 0)) return;
      tip.classList.remove("taylor-tip-in-flow");
      tip.style.left = "0px";
      tip.style.top = "0px";
      const putTipBelowTheMap = () => {
        tip.classList.add("taylor-tip-in-flow");
        tip.style.left = "";
        tip.style.top = "";
      };
      if (tip.offsetWidth > TIP_LARGEST_SHARE_OF_MAP_WIDTH * frame.width) {
        putTipBelowTheMap();
        return;
      }
      const markBox = (mark, half) => ({ x: mark.screenX - half, y: mark.screenY - half, w: 2 * half, h: 2 * half });
      const covered = [
        markBox(point, 8),
        ...visible.map((other) => markBox(other, 8)),
        ...visible.map((other) => shownLabelPlace(other) && shownLabelPlace(other).box).filter(Boolean),
        ...ownedBoxes,
      ].filter(Boolean);
      const others = hoverObstacles.length ? hoverObstacles : baseObstacles;
      const cost = ({ gap, box }) => {
        const clear = grown(box, LABEL_CLEARANCE);
        return (
          TIP_COVER_COST * covered.filter((other) => overlaps(other, clear)).length +
          TIP_SOFT_COST * others.filter((other) => overlaps(other, clear)).length +
          TIP_DISTANCE_COST * (gap - TIP_GAPS[0])
        );
      };
      const mapHeight = PLOT_TOP + plotHeight + PLOT_BOTTOM_MARGIN;
      const allPlaces = tipPlaces(point, tip.offsetWidth / ratio, tip.offsetHeight / ratio);
      const inPlot = allPlaces.filter(({ box }) => !outsidePlot(box));
      const inMap = allPlaces.filter(({ box }) => box.x >= 0 && box.y >= 0 && box.x + box.w <= mapWidth && box.y + box.h <= mapHeight);
      const places = inPlot.length ? inPlot : inMap;
      const best = places.reduce((chosen, place) => (!chosen || cost(place) < cost(chosen) ? place : chosen), null);
      if (!best || (!inPlot.length && cost(best) >= TIP_COVER_COST)) {
        putTipBelowTheMap();
        return;
      }
      const box = best.box;
      const holder = (tip.offsetParent || container).getBoundingClientRect();
      const left = clamp(box.x * ratio, 4, Math.max(4, frame.width - tip.offsetWidth - 4));
      tip.style.left = `${frame.left - holder.left + left}px`;
      tip.style.top = `${frame.top - holder.top + Math.max(4, box.y * ratio)}px`;
    }

    function fitTheMap() {
      const chart = svg.parentElement;
      chart.style.maxWidth = "";
      const room = chart.getBoundingClientRect().width;
      const largestHeight = LARGEST_SHARE_OF_SCREEN_HEIGHT * window.innerHeight;
      const fittedWidth = PLOT_LEFT + PLOT_RIGHT_MARGIN + (largestHeight - PLOT_TOP - PLOT_BOTTOM_MARGIN) / HEIGHT_RATIO;
      const width = Math.floor(Math.min(room, fittedWidth));
      if (!(width > 0)) return false;
      chart.style.maxWidth = `${width}px`;
      const shownWidth = Math.round(svg.getBoundingClientRect().width) || width;
      if (shownWidth === mapWidth && svg.dataset.fitted) return false;
      svg.dataset.fitted = "true";
      mapWidth = shownWidth;
      plotWidth = mapWidth - PLOT_LEFT - PLOT_RIGHT_MARGIN;
      plotHeight = plotWidth * HEIGHT_RATIO;
      svg.setAttribute("viewBox", `0 0 ${mapWidth} ${PLOT_TOP + plotHeight + PLOT_BOTTOM_MARGIN}`);
      return true;
    }

    function render() {
      allPoints = modelPoints(data, state.layer, state.leadDay);
      reference = pointOf(data.reference);
      plotted = allPoints;
      drawChart();
      updateLegend();
      container.querySelector("#taylor-missing").textContent = missingPointsText(data, state.layer, state.leadDay);
    }

    function compare(challengerName) {
      state.compared = challengerName === state.compared ? null : challengerName;
      rememberChoice(COMPARE_PARAMETER, COMPARE_STORAGE_KEY, state.compared);
      hideTip();
      render();
      const redrawn = visible.find((point) => point.name === challengerName);
      if (redrawn) showTip(redrawn);
    }

    function showTip(point) {
      if (point.name !== hoveredOwner) drawHoverPaths(point);
      if (point === tipPoint && !tip.hidden) return;
      tipPoint = point;
      const closeBlocks = closePoints(point).map((other) => {
        const block = document.createElement("div");
        block.className = "taylor-tip-close";
        block.append(...tipLines(other));
        return block;
      });
      tip.replaceChildren(...tipLines(point), ...closeBlocks);
      tip.hidden = false;
      placeTip(point);
    }

    function tipLines(point) {
      const bars = point.errorBars || {};
      const isReference = reference && point.name === reference.name;
      const tooClose = !isReference && tooCloseToReference(point);
      const rows = [
        ["Correlation", twoDecimals(point.correlation)],
        ["Std ratio", valueWithRange(point.ratio, standardDeviationRatioRange(bars.drawn))],
        ...(isReference ? [] : [[`Centred RMSD vs ${referenceLabel}`, comparedWithReferenceText(point, reference)]]),
      ];
      const title = document.createElement("b");
      title.textContent = point.label;
      const lines = rows.map(([name, value]) => {
        const line = document.createElement("div");
        line.className = "taylor-tip-row";
        line.append(Object.assign(document.createElement("span"), { textContent: name }), Object.assign(document.createElement("span"), { textContent: value }));
        return line;
      });
      const noteTexts = [...(tooClose ? [`${CANNOT_BE_TOLD_APART} ${referenceLabel}`] : []), ...(point.errorBars ? [] : [NO_RANGE])];
      const notes = noteTexts.map((text) => Object.assign(document.createElement("div"), { className: "taylor-tip-note", textContent: text }));
      return [title, ...lines, ...notes];
    }

    function closePoints(point) {
      const ratio = svg.getBoundingClientRect().width / mapWidth;
      const distance = (other) => Math.hypot(other.screenX - point.screenX, other.screenY - point.screenY);
      return visible
        .filter((other) => other !== point && distance(other) * ratio <= CLOSE_POINT_PIXELS)
        .sort((first, second) => distance(first) - distance(second));
    }

    function nearestVisiblePoint(position, reach) {
      const distance = (point) => Math.hypot(point.screenX - position.x, point.screenY - position.y);
      return visible.filter((point) => distance(point) <= reach).reduce((nearest, point) => (!nearest || distance(point) < distance(nearest) ? point : nearest), null);
    }

    function hideTip() {
      tip.hidden = true;
      tipPoint = null;
      if (svg.querySelector("#taylor-hover")) drawHoverPaths(null);
    }

    const viewBoxPosition = (event) => {
      const box = svg.getBoundingClientRect();
      const ratio = mapWidth / box.width;
      return { x: (event.clientX - box.left) * ratio, y: (event.clientY - box.top) * ratio };
    };
    svg.addEventListener("pointermove", (event) => {
      if (gesture.moved || gesture.pointers.size > 1) return;
      const position = viewBoxPosition(event);
      let nearest = null;
      let nearestDistance = 26 * 26;
      visible.forEach((point) => {
        const distance = (point.screenX - position.x) ** 2 + (point.screenY - position.y) ** 2;
        if (distance < nearestDistance) {
          nearestDistance = distance;
          nearest = point;
        }
      });
      if (!nearest) {
        nearest =
          visible.find((point) => {
            const box = shownLabelPlace(point) && shownLabelPlace(point).box;
            return box && position.x >= box.x && position.x <= box.x + box.w && position.y >= box.y && position.y <= box.y + box.h;
          }) || null;
      }
      if (nearest) showTip(nearest);
      else hideTip();
    });
    svg.addEventListener("pointerleave", hideTip);
    document.addEventListener("pointerdown", (event) => {
      if (!svg.contains(event.target) && !tip.contains(event.target)) hideTip();
    });

    const viewScale = () => plotWidth / view.span;
    const dataAt = (position) => ({ x: view.x0 + (position.x - PLOT_LEFT) / viewScale(), y: view.y0 + (PLOT_TOP + plotHeight - position.y) / viewScale() });
    const gesture = { pointers: new Map(), start: null, moved: false, swallowClick: false, lastTap: null };

    function drawView() {
      drawFrame = 0;
      drawChart();
    }

    function moveView(next) {
      if (sameView(next, view)) return;
      view = next;
      hideTip();
      if (!drawFrame) drawFrame = requestAnimationFrame(drawView);
    }

    function resetView() {
      moveView(fullView());
    }

    svg.addEventListener(
      "wheel",
      (event) => {
        const delta = event.deltaY * (event.deltaMode === 1 ? WHEEL_LINE_PIXELS : event.deltaMode === 2 ? WHEEL_PAGE_PIXELS : 1);
        const factor = Math.exp(delta * (event.ctrlKey ? PINCH_WHEEL_ZOOM_RATE : WHEEL_ZOOM_RATE));
        if (!event.ctrlKey && factor > 1 && !cropped()) return;
        event.preventDefault();
        moveView(zoomView(view, dataAt(viewBoxPosition(event)), factor));
      },
      { passive: false },
    );

    const pinchOf = () => {
      const [first, second] = [...gesture.pointers.values()];
      return { middle: { x: (first.x + second.x) / 2, y: (first.y + second.y) / 2 }, distance: Math.hypot(first.x - second.x, first.y - second.y) };
    };
    svg.addEventListener("pointerdown", (event) => {
      if (event.pointerType === "mouse" && event.button !== 0) return;
      gesture.swallowClick = false;
      gesture.pointers.set(event.pointerId, viewBoxPosition(event));
      if (gesture.pointers.size === 1) {
        gesture.start = viewBoxPosition(event);
        gesture.moved = false;
      } else {
        gesture.moved = true;
      }
    });
    svg.addEventListener("pointermove", (event) => {
      const before = gesture.pointers.get(event.pointerId);
      if (!before) return;
      const position = viewBoxPosition(event);
      if (gesture.pointers.size > 1) {
        const pinch = pinchOf();
        gesture.pointers.set(event.pointerId, position);
        const next = pinchOf();
        if (!(pinch.distance > 0 && next.distance > 0)) return;
        const zoomed = zoomView(view, dataAt(pinch.middle), pinch.distance / next.distance);
        const zoomedScale = plotWidth / zoomed.span;
        moveView(panView(zoomed, (pinch.middle.x - next.middle.x) / zoomedScale, (next.middle.y - pinch.middle.y) / zoomedScale));
        return;
      }
      gesture.pointers.set(event.pointerId, position);
      if (!cropped()) return;
      if (!gesture.moved && Math.hypot(position.x - gesture.start.x, position.y - gesture.start.y) < DRAG_THRESHOLD) return;
      if (!gesture.moved) {
        gesture.moved = true;
        svg.classList.add("taylor-dragging");
        try {
          svg.setPointerCapture(event.pointerId);
        } catch (error) {
          // A pointer the browser no longer tracks cannot be captured. The drag still follows the map.
        }
      }
      moveView(panView(view, (before.x - position.x) / viewScale(), (position.y - before.y) / viewScale()));
    });
    const endPointer = (event) => {
      if (!gesture.pointers.delete(event.pointerId)) return;
      if (gesture.moved) gesture.swallowClick = true;
      if (gesture.pointers.size) return;
      svg.classList.remove("taylor-dragging");
      if (drawFrame) drawView();
      const tapped = event.type === "pointerup" && event.pointerType === "touch" && !gesture.moved;
      const position = viewBoxPosition(event);
      const last = gesture.lastTap;
      const doubleTap = tapped && last && event.timeStamp - last.time < DOUBLE_TAP_MILLISECONDS && Math.hypot(position.x - last.x, position.y - last.y) < DOUBLE_TAP_REACH;
      gesture.lastTap = tapped && !doubleTap ? { time: event.timeStamp, ...position } : null;
      gesture.moved = false;
      if (doubleTap) resetView();
    };
    svg.addEventListener("pointerup", endPointer);
    svg.addEventListener("pointercancel", endPointer);
    svg.addEventListener(
      "click",
      (event) => {
        if (!gesture.swallowClick) return;
        gesture.swallowClick = false;
        event.stopPropagation();
        event.preventDefault();
      },
      true,
    );
    svg.addEventListener(
      "touchmove",
      (event) => {
        if (event.touches.length > 1 || cropped()) event.preventDefault();
      },
      { passive: false },
    );
    svg.addEventListener("dblclick", (event) => {
      event.preventDefault();
      resetView();
    });
    resetButton.addEventListener("click", resetView);

    function chooseLayer(layer) {
      state.layer = layer;
      view = fullView();
      const leadDays = availableLeadDays(data, layer);
      if (!leadDays.includes(state.leadDay)) state.leadDay = defaultLeadDay(leadDays);
    }

    function writeControls() {
      const select = container.querySelector("#taylor-layer");
      select.replaceChildren(
        ...layers.map((layer, index) =>
          Object.assign(document.createElement("option"), { value: String(index), textContent: layerLabel(layers, layer), selected: sameLayer(layer, state.layer) }),
        ),
      );
      select.onchange = () => {
        chooseLayer(layers[Number(select.value)]);
        writeLeadDaySlider(container.querySelector("#taylor-lead-days"));
        hideTip();
        render();
      };
      writeLeadDaySlider(container.querySelector("#taylor-lead-days"));
    }

    function legendNames() {
      const names = Object.keys(data.cells).filter((name) => name !== data.reference);
      return [...names.sort(), ...(data.cells[data.reference] ? [data.reference] : [])];
    }

    function writeLegend() {
      const legend = container.querySelector("#taylor-legend");
      const entries = legendNames().map((name) => {
        const entry = Object.assign(document.createElement("button"), { type: "button", className: `taylor-legend-entry${modelClass(name)}` });
        entry.dataset.name = name;
        const swatch = Object.assign(document.createElement("span"), {
          className: `taylor-swatch${name === data.reference ? " taylor-swatch-reference" : ""}`,
        });
        swatch.setAttribute("aria-hidden", "true");
        entry.append(swatch, document.createTextNode(data.labels[name] || name));
        entry.addEventListener("click", () => compare(name));
        return entry;
      });
      legend.replaceChildren(...entries);
    }

    function updateLegend() {
      const legend = container.querySelector("#taylor-legend");
      const plottedNames = new Set(plotted.map((point) => point.name));
      legend.querySelectorAll(".taylor-legend-entry").forEach((entry) => {
        const name = entry.dataset.name;
        entry.setAttribute("aria-pressed", String(name === state.compared));
        entry.disabled = !plottedNames.has(name);
      });
    }

    function writeLeadDaySlider(host) {
      const leadDays = availableLeadDays(data, state.layer);
      const slider = Object.assign(document.createElement("input"), {
        type: "range",
        id: "taylor-lead-day",
        className: "taylor-lead-slider",
        min: "0",
        max: String(leadDays.length - 1),
        step: "1",
        value: String(Math.max(leadDays.indexOf(state.leadDay), 0)),
      });
      slider.setAttribute("aria-label", "Lead day");
      slider.setAttribute("list", "taylor-lead-day-stops");
      const stops = Object.assign(document.createElement("datalist"), { id: "taylor-lead-day-stops" });
      leadDays.forEach((leadDay, index) => stops.append(Object.assign(document.createElement("option"), { value: String(index), label: `Day ${leadDay}` })));
      const readout = Object.assign(document.createElement("output"), { className: "taylor-lead-readout", htmlFor: "taylor-lead-day" });
      const showLeadDay = () => {
        const text = `Day ${state.leadDay}`;
        readout.textContent = text;
        slider.setAttribute("aria-valuetext", text);
      };
      const follow = (keepSides) => {
        const leadDay = leadDays[Number(slider.value)];
        if (leadDay === undefined || (leadDay === state.leadDay && keepSides)) return;
        state.leadDay = leadDay;
        showLeadDay();
        hideTip();
        keepLabelSides = keepSides;
        render();
        keepLabelSides = false;
      };
      slider.addEventListener("input", () => follow(true));
      slider.addEventListener("change", () => follow(false));
      showLeadDay();
      host.replaceChildren(slider, stops, readout);
    }

    function reserveHeights(elements, settings, write) {
      elements.forEach((element) => {
        element.style.minHeight = "";
      });
      const kept = { layer: state.layer, leadDay: state.leadDay };
      const tallest = settings.reduce(
        (heights, setting) => {
          Object.assign(state, setting);
          write();
          return elements.map((element, index) => Math.max(heights[index], element.getBoundingClientRect().height));
        },
        elements.map(() => 0),
      );
      Object.assign(state, kept);
      write();
      elements.forEach((element, index) => {
        element.style.minHeight = `${tallest[index]}px`;
      });
    }

    function reserveFilterHeights() {
      reserveHeights(
        [...container.querySelectorAll(".taylor-filters, #taylor-legend")],
        layers.map((layer) => ({ layer, leadDay: defaultLeadDay(availableLeadDays(data, layer)) })),
        writeControls,
      );
    }

    writeControls();
    writeLegend();
    fitTheMap();
    render();
    reserveFilterHeights();
    if (fitTheMap()) drawChart();
    let reservedWidth = container.getBoundingClientRect().width;
    const reserveOnNewWidth = () => {
      const width = container.getBoundingClientRect().width;
      if (width === reservedWidth) return;
      reservedWidth = width;
      reserveFilterHeights();
      hideTip();
      fitTheMap();
      drawChart();
    };
    const fitAgain = () => {
      if (!fitTheMap()) return;
      hideTip();
      drawChart();
    };
    if (typeof ResizeObserver === "function") new ResizeObserver(reserveOnNewWidth).observe(container);
    else window.addEventListener("resize", reserveOnNewWidth);
    window.addEventListener("resize", fitAgain);
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(() => {
        Object.keys(textWidths).forEach((key) => delete textWidths[key]);
        reserveFilterHeights();
        hideTip();
        fitTheMap();
        drawChart();
      });
    }
  }

  const api = {
    DRAWN_OF_THE_OBSERVATIONS,
    availableLayers,
    availableLeadDays,
    defaultLayer,
    defaultLeadDay,
    depthLabel,
    variableLabel,
    mapPoint,
    standardDeviationRatioRange,
    correlationSpokes,
    ratioStep,
    ratioArcs,
    errorRings,
    fullView,
    clampView,
    zoomView,
    panView,
    modelColourIndex,
    missingPointsText,
    layerLabel,
    polarPoint,
    modelPoints,
    comparedChallenger,
    amplitudeSegment,
    errorComparedWithReference,
    valueWithRange,
    rangeComparedWithReference,
    comparedWithReferenceText,
    tooCloseToReference,
    ellipseShape,
    leastCoveredPlace,
    boxCrossesCircle,
    segmentCrossesBox,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else {
    root.OceanBenchTaylorDiagram = api;
    document.addEventListener("DOMContentLoaded", startTaylorDiagram);
  }
})(typeof window !== "undefined" ? window : globalThis);
