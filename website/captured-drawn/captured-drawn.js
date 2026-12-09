// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

(function (root) {
  const DRAWN_OF_THE_OBSERVATIONS = 1;
  const CAPTURED_OF_THE_OBSERVATIONS = 1;
  const DEFAULT_LAYER = { variable: "sea level anomaly", depth: "surface" };
  const DEFAULT_LEAD_DAY = 5;
  const COMPARE_PARAMETER = "compare";
  const COMPARE_STORAGE_KEY = "oceanbench-captured-drawn-compare";
  const CURVES_PARAMETER = "curves";
  const CURVES_STORAGE_KEY = "oceanbench-captured-drawn-curves";
  const CURVES_CHOICES = [
    { curves: "selected", label: "Selected" },
    { curves: "all", label: "All" },
    { curves: "none", label: "None" },
  ];
  const DEFAULT_CURVES = "selected";
  const EMPTY_MESSAGE = "No captured and drawn scores in this version.";
  const NO_REFERENCE = "–";
  const CANNOT_BE_TOLD_APART = "Cannot be told apart from";
  const MINIMUM_ELLIPSE_RADIUS = 0.75;
  const X_AXIS_TITLE = "Captured = cov(f, o) ∕ var(o)";
  const Y_AXIS_TITLE = "√(Drawn − Captured²),  Drawn = var(f) ∕ var(o)";
  const SHORT_Y_AXIS_TITLE = "√(Drawn − Captured²)";
  const NARROW_MAP_WIDTH = 560;
  const AMPLITUDE_LABELS = [
    { text: "same forecast, weaker ← → stronger: strength = std(f) ∕ std(o)", centredOnThePoint: "← →" },
    { text: "weaker ← same forecast → stronger, strength = std(f) ∕ std(o)", centredOnThePoint: "same forecast" },
    { text: "weaker ← same forecast → stronger", centredOnThePoint: "same forecast" },
    { text: "weaker ← → stronger", centredOnThePoint: "← →" },
  ];
  const TIP_GAPS = [14, 40, 80, 130, 200];
  const TIP_COVER_COST = 1000;
  const TIP_DISTANCE_COST = 2;
  const TIP_SOFT_COST = 40;
  const TIP_LARGEST_SHARE_OF_MAP_WIDTH = 0.5;
  const HOVER_RING_LABEL_ANGLE = 120;
  const CURVE_LABEL_PLACES = [
    [-8, 15, "end"], [8, 15, "start"], [8, -8, "start"], [-8, -8, "end"], [10, 4, "start"], [-10, 4, "end"],
  ];
  const POINT_LABEL_PLACES = [
    [11, 4, "start"], [-11, 4, "end"], [9, -10, "start"], [9, 19, "start"], [-9, -10, "end"], [-9, 19, "end"],
    [0, -13, "middle"], [0, 24, "middle"], [19, -18, "start"], [19, 27, "start"], [-19, -18, "end"], [-19, 27, "end"],
    [27, 4, "start"], [-27, 4, "end"],
  ];
  const LABEL_BASELINE_BELOW_MIDDLE = 4;
  const COMPARED_RING_RADIUS = 11;
  const COMPARED_LABEL_GAP = 6;
  const LINE_LABEL_GAP = 5;
  const LINE_LABEL_DROP = 12;
  const GLYPH_MIDDLE_ABOVE_BASELINE = 4;
  const LABEL_SAMPLE_STEP = 5;
  const LABEL_SAMPLE_HALF = 6.5;
  const LABEL_SLIDE_STEP = 6;
  const LABEL_PATH_PADDING = 6;
  const MINIMUM_END_ANGLE = 8;
  const MAXIMUM_LABEL_TILT = 65;
  const CURVE_END_GAP = 10;
  const LINE_CROSSING_COST = 1000;
  const GRID_CROSSING_COST = 300;
  const LABEL_OVERLAP_COST = 1000;
  const MARK_OVERLAP_COST = 600;
  const NEARER_OTHER_POINT_COST = 600;
  const LABEL_PUSHES = [0, 6, 12, 18, 24];
  const LABEL_PUSH_COST = 5;
  const LABEL_REFINEMENTS = 2;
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

  function hasUnsmoothedPoint(cell) {
    return cell.captured[0] !== null && cell.drawn[0] !== null;
  }

  function sameLayer(cell, layer) {
    return cell.variable === layer.variable && cell.depth === layer.depth;
  }

  function availableLayers(data) {
    const layers = [];
    Object.values(data.cells)
      .flat()
      .filter(hasUnsmoothedPoint)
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
        .filter((cell) => sameLayer(cell, layer) && hasUnsmoothedPoint(cell))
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
    return {
      captured,
      drawn,
      x: captured,
      y: Math.sqrt(Math.max(drawn - captured * captured, 0)),
      error: Math.sqrt(Math.max(CAPTURED_OF_THE_OBSERVATIONS + drawn - 2 * captured, 0)),
    };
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
      .filter(([, cell]) => cell && hasUnsmoothedPoint(cell))
      .map(([challengerName, cell]) => ({
        name: challengerName,
        label: data.labels[challengerName] || challengerName,
        kind: challengerKind(data, challengerName),
        ...mapPoint(cell.captured[0], cell.drawn[0]),
        errorBars: cell.error_bars || null,
        comparedWithReference: cell.compared_with_reference || null,
      }));
  }

  function blurCurve(data, layer, leadDay, challengerName) {
    const cell = cellOf(data, challengerName, layer, leadDay);
    if (!cell) return [];
    return cell.smoothing_widths_km
      .map((width, index) => [width, cell.captured[index], cell.drawn[index]])
      .filter(([, captured, drawn]) => captured !== null && drawn !== null)
      .map(([width, captured, drawn]) => ({ width, ...mapPoint(captured, drawn) }));
  }

  function bestBlur(curve) {
    const unblurred = curve.find((point) => point.width === 0);
    if (!unblurred || unblurred.error === 0) return null;
    const best = curve.reduce((lowest, point) => (point.error < lowest.error ? point : lowest), unblurred);
    return { width: best.width, change: best.error / unblurred.error - 1 };
  }

  function curvesChoice(requested) {
    return CURVES_CHOICES.some((choice) => choice.curves === requested) ? requested : DEFAULT_CURVES;
  }

  function blurCurveNames(plottedNames, comparedName, curves, referenceName) {
    const reference = plottedNames.includes(referenceName) ? [referenceName] : [];
    const selected = curves !== "none" && comparedName !== referenceName && plottedNames.includes(comparedName) ? [comparedName] : [];
    const others = curves === "all" ? plottedNames.filter((name) => name !== comparedName && name !== referenceName) : [];
    return [...selected, ...reference, ...others];
  }

  function comparedChallenger(data, requestedName) {
    if (!requestedName) return null;
    return Object.prototype.hasOwnProperty.call(data.cells, requestedName) ? requestedName : null;
  }

  function amplitudeCrossing(point) {
    if (!(point.drawn > 0)) return null;
    const amplitude = point.captured / point.drawn;
    return { amplitude, x: amplitude * point.x, y: amplitude * point.y };
  }

  function amplitudeSegment(point, box) {
    if (point.x === 0 && point.y === 0) return null;
    let low = 0;
    let high = Infinity;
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

  function errorComparedWithReference(point, reference) {
    if (!reference || reference.error === 0) return NO_REFERENCE;
    const percent = (point.error / reference.error - 1) * 100;
    const sign = Math.abs(percent) < 0.5 ? "±" : percent > 0 ? "+" : "−";
    return sign + Math.abs(percent).toFixed(0) + "%";
  }

  function hasInterval(interval) {
    return Array.isArray(interval) && interval.length === 2 && interval.every((value) => typeof value === "number" && Number.isFinite(value));
  }

  function plusOrMinus(interval) {
    if (!hasInterval(interval)) return "";
    const half = (interval[1] - interval[0]) / 2;
    return half < 0.005 ? "± <0.01" : "± " + half.toFixed(2);
  }

  function valueWithPlusOrMinus(value, interval) {
    const bar = plusOrMinus(interval);
    return bar ? `${value.toFixed(2)} ${bar}` : value.toFixed(2);
  }

  function signedPercent(fraction) {
    const tenths = Math.round(fraction * 1000);
    return (tenths < 0 ? "−" : "+") + (Math.abs(tenths) / 10).toFixed(1);
  }

  function rangeComparedWithReference(point) {
    if (!hasInterval(point.comparedWithReference)) return null;
    const [low, high] = point.comparedWithReference;
    return `${signedPercent(low)} to ${signedPercent(high)}%`;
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

  function pointLabelPlaces(gap) {
    return POINT_LABEL_PLACES.map(([dx, dy, anchor]) => [
      dx + Math.sign(dx) * gap,
      dy + Math.sign(dy - LABEL_BASELINE_BELOW_MIDDLE) * gap,
      anchor,
    ]);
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

  function startCapturedDrawnMap() {
    const container = document.getElementById("captured-drawn-map");
    const dataElement = document.getElementById("captured-drawn-data");
    if (!container || !dataElement) return;
    const data = JSON.parse(dataElement.textContent);
    const layers = availableLayers(data);
    const versionElement = document.getElementById("cd-version");
    if (versionElement) versionElement.textContent = data.version;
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
    const VIEW_WIDTH = 720;
    const PLOT_LEFT = 62;
    const PLOT_TOP = 16;
    const PLOT_WIDTH = 640;
    const PLOT_HEIGHT = 600;
    const FULL_SPAN = 1.1;
    const HEIGHT_RATIO = PLOT_HEIGHT / PLOT_WIDTH;
    const MINIMUM_SPAN = 0.08;
    const svg = container.querySelector("#cd-map");
    const tip = container.querySelector("#cd-tip");
    const referenceLabel = data.labels[data.reference] || data.reference;
    const nextFrame = typeof requestAnimationFrame === "function" ? requestAnimationFrame : (callback) => callback();

    const initialLayer = defaultLayer(layers);
    const state = {
      layer: initialLayer,
      leadDay: defaultLeadDay(availableLeadDays(data, initialLayer)),
      compared: comparedChallenger(data, readRequestedChoice(COMPARE_PARAMETER, COMPARE_STORAGE_KEY)),
      curves: curvesChoice(readRequestedChoice(CURVES_PARAMETER, CURVES_STORAGE_KEY)),
    };
    let view = { x0: 0, y0: 0, span: FULL_SPAN };
    let allPoints = [];
    let plotted = [];
    let visible = [];
    let shownCurves = [];
    let curveMarks = [];
    let hoverMarks = [];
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
    let labelTaken = [];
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
    const screenY = (y) => PLOT_TOP + PLOT_HEIGHT - (y - domain.y0) * scale;
    const inside = (x, y, margin) =>
      x > domain.x0 + margin && x < domain.x1 - margin && y > domain.y0 + margin && y < domain.y1 - margin;
    const zoomed = () => view.span < FULL_SPAN - 1e-9;
    const overlaps = (first, second) =>
      first.x < second.x + second.w && first.x + first.w > second.x && first.y < second.y + second.h && first.y + first.h > second.y;
    const outsidePlot = (box) =>
      box.x < PLOT_LEFT + 2 || box.x + box.w > PLOT_LEFT + PLOT_WIDTH - 2 || box.y < PLOT_TOP + 2 || box.y + box.h > PLOT_TOP + PLOT_HEIGHT - 2;

    function setView(x0, y0, span) {
      const clampedSpan = clamp(span, MINIMUM_SPAN, FULL_SPAN);
      view = {
        x0: clamp(x0, 0, FULL_SPAN - clampedSpan),
        y0: clamp(y0, 0, (FULL_SPAN - clampedSpan) * HEIGHT_RATIO),
        span: clampedSpan,
      };
    }

    function zoomAt(centreX, centreY, factor) {
      const span = clamp(view.span / factor, MINIMUM_SPAN, FULL_SPAN);
      const ratio = span / view.span;
      setView(centreX - (centreX - view.x0) * ratio, centreY - (centreY - view.y0) * ratio, span);
    }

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

    const modelLabelBox = (x, y, text, anchor) => labelBox(x, y, text, anchor, "cd-label", 13);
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
      const id = `cd-text-path-${pathCount}`;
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

    function circleLabelPlace(circle, text, obstacles, lines) {
      const centreX = screenX(circle.x);
      const centreY = screenY(circle.y);
      const radius = circle.radius * scale;
      const length = measureText(text, circle.className, 6.4);
      const preferred = (circle.preferred * Math.PI) / 180;
      const tilt = (MAXIMUM_LABEL_TILT * Math.PI) / 180;
      const lowestEnd = (MINIMUM_END_ANGLE * Math.PI) / 180;
      const step = LABEL_SLIDE_STEP / radius;
      for (const offset of slideOffsets(Math.ceil(Math.PI / step), step)) {
        const middle = preferred + offset;
        if (Math.abs(middle - Math.PI / 2) > tilt) continue;
        for (const baseline of [radius + LINE_LABEL_GAP, radius - LINE_LABEL_DROP]) {
          if (baseline <= 0) continue;
          const half = length / 2 / baseline;
          const first = middle + half;
          const last = middle - half;
          if (first > Math.PI - lowestEnd || last < lowestEnd) continue;
          const steps = Math.max(1, Math.ceil(length / LABEL_SAMPLE_STEP));
          const glyphRadius = baseline + GLYPH_MIDDLE_ABOVE_BASELINE;
          const samples = Array.from({ length: steps + 1 }, (unused, index) => {
            const angle = first - (2 * half * index) / steps;
            return sampleBox(centreX + glyphRadius * Math.cos(angle), centreY - glyphRadius * Math.sin(angle));
          });
          if (!samplesFit(samples, obstacles, lines)) continue;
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
      const tries = [
        ...spec.texts.flatMap((text) => [[...hardLines, ...others, ...otherRings], [...hardLines, ...others]].map((lines) => ({ text, lines }))),
        ...spec.texts.map((text) => ({ text, lines: hardLines })),
      ];
      for (const { text, lines } of tries) {
        const place = circleLabelPlace(spec, text, obstacles, lines);
        if (place) return place;
      }
      return null;
    }

    function drawLineLabels(parent, specs, obstacles, lines) {
      return specs
        .map((spec) => {
          const place = placeLineLabel(spec, obstacles, lines, []);
          if (!place) return null;
          obstacles.push(...place.samples);
          return { spec, place, node: pathText(parent, place.path, place.text, spec.className, true) };
        })
        .filter(Boolean);
    }

    function lineLabelSpecs(gridErrors) {
      const specs = [
        {
          key: "observed",
          x: 0,
          y: 0,
          radius: Math.sqrt(DRAWN_OF_THE_OBSERVATIONS),
          preferred: 62,
          className: "cd-note-strong",
          texts: zoomed() ? ["as strong as observed"] : ["variations as strong as observed", "as strong as observed"],
        },
        {
          key: "places",
          x: CAPTURED_OF_THE_OBSERVATIONS / 2,
          y: 0,
          radius: CAPTURED_OF_THE_OBSERVATIONS / 2,
          preferred: 90,
          className: "cd-note",
          texts: ["draws only what it places"],
        },
      ];
      if (reference && reference.error > 0) {
        specs.push({
          key: "reference",
          x: CAPTURED_OF_THE_OBSERVATIONS,
          y: 0,
          radius: reference.error,
          preferred: 140,
          className: "cd-note-strong",
          texts: [`RMSD of ${referenceLabel}`],
        });
      }
      gridErrors.forEach((error) =>
        specs.push({ key: `grid-${error}`, x: CAPTURED_OF_THE_OBSERVATIONS, y: 0, radius: error, preferred: 110, className: "cd-note", texts: [`RMSD ${error}`] }),
      );
      return specs;
    }

    function zoomButtonsBox() {
      const buttons = container.querySelector(".cd-zoom");
      const frame = svg.getBoundingClientRect();
      if (!buttons || !frame.width) return null;
      const box = buttons.getBoundingClientRect();
      const ratio = VIEW_WIDTH / frame.width;
      return { x: (box.left - frame.left) * ratio, y: (box.top - frame.top) * ratio, w: box.width * ratio, h: box.height * ratio };
    }

    function markBoxes() {
      const marks = [...plotted.map((point) => [point.x, point.y])];
      shownCurves.forEach(({ points }) =>
        points.forEach((point, index) => {
          marks.push([point.x, point.y]);
          const next = points[index + 1];
          if (next) [0.25, 0.5, 0.75].forEach((share) => marks.push([point.x + (next.x - point.x) * share, point.y + (next.y - point.y) * share]));
        }),
      );
      return marks.map(([x, y]) => ({ x: screenX(x) - 7, y: screenY(y) - 7, w: 14, h: 14 }));
    }

    function labelCandidates(point) {
      return pointLabelPlaces(point.name === state.compared ? COMPARED_LABEL_GAP : 0).flatMap(([dx, dy, anchor]) => {
        const length = Math.hypot(dx, dy - LABEL_BASELINE_BELOW_MIDDLE) || 1;
        return LABEL_PUSHES.map((push) => {
          const x = point.screenX + dx + (push * dx) / length;
          const y = point.screenY + dy + (push * (dy - LABEL_BASELINE_BELOW_MIDDLE)) / length;
          return { x, y, anchor, push, box: modelLabelBox(x, y, point.label, anchor) };
        });
      });
    }

    function placeLabels(taken, lines) {
      const markHalf = (point) => (point.name === state.compared ? COMPARED_RING_RADIUS + 2 : 8);
      const marks = visible.map((point) => ({
        x: point.screenX - markHalf(point),
        y: point.screenY - markHalf(point),
        w: 2 * markHalf(point),
        h: 2 * markHalf(point),
      }));
      curveMarks.forEach((mark) => marks.push({ x: mark.screenX - 5, y: mark.screenY - 5, w: 10, h: 10 }));
      const rank = (point) => (point.name === state.compared ? 0 : point.kind === "reference" ? 1 : 2);
      const order = [...visible].sort((first, second) => rank(first) - rank(second));
      const choices = order.map((point) => {
        const kept = keptSide(point);
        const allPlaces = kept ? [kept] : labelCandidates(point);
        const inPlot = allPlaces.filter((place) => !outsidePlot(place.box));
        const others = [...taken, ...marks].filter((box) => !centredOn(box, point));
        const places = (inPlot.length ? inPlot : allPlaces.slice(0, 1)).map((place) => ({ ...place, cost: labelPlaceCost(place, lines, others, point) }));
        return { point, places, best: null };
      });
      const placeCost = (choice, place) => {
        const otherLabels = choices.filter((other) => other !== choice && other.best).map((other) => other.best.box);
        return place.cost + coveredCost(grown(place.box, LABEL_CLEARANCE), otherLabels, LABEL_OVERLAP_COST);
      };
      const choose = (choice) => {
        choice.best = leastCoveredPlace(choice.places, [], (place) => placeCost(choice, place));
      };
      choices.forEach(choose);
      for (let pass = 0; pass < LABEL_REFINEMENTS; pass += 1) choices.forEach(choose);
      for (let round = 0; round < CROWDED_LABEL_ROUNDS; round += 1) moveCrowdedLabelsInPairs(choices, choose, placeCost);
      choices.forEach(({ point, best }) => {
        point.labelPlace = best;
        point.labelObstacle = grown(best.box, LABEL_CLEARANCE);
        labelSides[point.name] = { dx: best.x - point.screenX, dy: best.y - point.screenY, anchor: best.anchor };
      });
      labelTaken = taken;
      placedBoxes = [...taken, ...choices.map(({ point }) => point.labelObstacle), ...marks];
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
            crowded.places.forEach((place) => {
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
      const nearerOtherPoint = visible.some((other) => other !== point && distanceToBox(place.box, other.screenX, other.screenY) < ownDistance);
      return (
        crossings +
        coveredCost(clear, others, MARK_OVERLAP_COST) +
        (nearerOtherPoint ? NEARER_OTHER_POINT_COST : 0) +
        (place.push || 0) * LABEL_PUSH_COST
      );
    }

    function moveLabelsOffTheHoverPaths(group, hoverMarkBoxes) {
      const lines = [...baseLines, ...gridLines, ...hoverLines];
      const hit = (box) => hoverLines.some((line) => line.crosses(box)) || hoverMarkBoxes.some((mark) => overlaps(mark, box));
      let obstacles = [...baseObstacles, ...hoverMarkBoxes];
      visible.forEach((point) => {
        if (!point.labelPlace || !hit(point.labelObstacle)) return;
        const others = obstacles.filter((box) => box !== point.labelObstacle && !centredOn(box, point));
        const otherLabels = visible.filter((other) => other !== point && other.labelPlace).map((other) => shownLabelPlace(other).box);
        const cost = (place) =>
          labelPlaceCost(place, lines, others, point) + coveredCost(grown(place.box, LABEL_CLEARANCE), otherLabels, LABEL_OVERLAP_COST);
        const candidates = labelCandidates(point).filter((place) => !outsidePlot(place.box));
        const best = leastCoveredPlace(candidates, [], cost);
        if (!best || cost(best) >= cost(point.labelPlace)) return;
        const obstacle = grown(best.box, LABEL_CLEARANCE);
        movedLabels[point.name] = { ...best, obstacle };
        obstacles = [...obstacles.filter((box) => box !== point.labelObstacle), obstacle];
        point.labelNode.setAttribute("display", "none");
        group.append(element("text", { x: best.x, y: best.y, class: "cd-label", "text-anchor": best.anchor }, point.label));
      });
      return obstacles;
    }

    function keptSide(point) {
      const side = labelSides[point.name];
      if (!keepLabelSides || !side) return null;
      const x = point.screenX + side.dx;
      const y = point.screenY + side.dy;
      const place = { x, y, anchor: side.anchor, box: modelLabelBox(x, y, point.label, side.anchor) };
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
      domain = { x0: view.x0, x1: view.x0 + view.span, y0: view.y0, y1: view.y0 + view.span * HEIGHT_RATIO };
      scale = PLOT_WIDTH / view.span;
      svg.style.touchAction = zoomed() ? "none" : "pan-y";
      svg.replaceChildren();
      hiddenLineLabels = [];
      const definitions = element("defs", {});
      const clip = element("clipPath", { id: "cd-clip" });
      clip.append(element("rect", { x: PLOT_LEFT, y: PLOT_TOP, width: PLOT_WIDTH, height: PLOT_HEIGHT }));
      definitions.append(clip);
      svg.append(definitions, element("rect", { x: PLOT_LEFT, y: PLOT_TOP, width: PLOT_WIDTH, height: PLOT_HEIGHT, class: "cd-plot" }));
      const rings = element("g", { "clip-path": "url(#cd-clip)" });
      svg.append(rings);
      const taken = [...markBoxes(), zoomButtonsBox()].filter(Boolean);
      const span = view.span;
      const step = span > 0.7 ? 0.25 : span > 0.35 ? 0.1 : 0.05;
      const perfectX = CAPTURED_OF_THE_OBSERVATIONS;
      const gridErrors = [];
      for (let index = 1; index * step < 1.6; index += 1) {
        gridErrors.push(Math.round(index * step * 100) / 100);
        rings.append(element("circle", { cx: screenX(perfectX), cy: screenY(0), r: index * step * scale, class: "cd-ring" }));
      }
      if (reference) {
        rings.append(element("circle", { cx: screenX(perfectX), cy: screenY(0), r: reference.error * scale, class: "cd-ring cd-ring-reference" }));
      }
      rings.append(
        element("circle", { cx: screenX(0), cy: screenY(0), r: Math.sqrt(DRAWN_OF_THE_OBSERVATIONS) * scale, class: "cd-observed" }),
        element("circle", { cx: screenX(perfectX / 2), cy: screenY(0), r: (perfectX / 2) * scale, class: "cd-places-what-it-draws" }),
      );
      if (inside(perfectX, 0.0001, -0.02)) {
        rings.append(
          element("circle", { cx: screenX(perfectX), cy: screenY(0), r: 5.5, class: "cd-perfect" }),
          element("text", { x: screenX(perfectX) - 9, y: screenY(0) - 9, class: "cd-note-strong", "text-anchor": "end" }, "perfect forecast"),
        );
        taken.push(labelBox(screenX(perfectX) - 9, screenY(0) - 9, "perfect forecast", "end", "cd-note-strong", 12.5));
      }
      drawAxes(span);
      const ellipses = element("g", { class: "cd-ellipses", "clip-path": "url(#cd-clip)" });
      svg.append(ellipses);
      plotted
        .map((point) => ellipseOf(point, `cd-ellipse cd-ellipse-${pointClass(point)}`))
        .filter(Boolean)
        .forEach((ellipse) => ellipses.append(ellipse));
      curveMarks = [];
      const curveGroups = shownCurves.map(() => element("g", { "clip-path": "url(#cd-clip)" }));
      [...curveGroups].reverse().forEach((group) => svg.append(group));
      const curveLines = shownCurves.map((shownCurve, index) => drawCurveLine(curveGroups[index], shownCurve, curveMarks)).filter(Boolean);
      const paths = element("g", { id: "cd-paths", "clip-path": "url(#cd-clip)" });
      const labels = element("g", { id: "cd-line-labels" });
      const hover = element("g", { id: "cd-hover" });
      const marks = element("g", { "clip-path": "url(#cd-clip)" });
      svg.append(paths, labels, hover, marks);
      hoverMarks = [];
      hoveredOwner = null;
      plotted.forEach((point) => {
        point.screenX = screenX(point.x);
        point.screenY = screenY(point.y);
      });
      visible = plotted.filter((point) => inside(point.x, point.y, 0));
      const selected = state.compared && pointOf(state.compared);
      const selectedLine = selected ? drawAmplitudeLine(paths, selected) : null;
      const strongCircles = [
        circleLine("observed", 0, 0, Math.sqrt(DRAWN_OF_THE_OBSERVATIONS), true),
        circleLine("places", perfectX / 2, 0, perfectX / 2, true),
        reference && circleLine("reference", perfectX, 0, reference.error, true),
      ].filter(Boolean);
      baseLines = [...strongCircles, ...curveLines, selectedLine].filter(Boolean);
      gridLines = gridErrors.map((error) => circleLine(`grid-${error}`, perfectX, 0, error, false));
      placeLabels(taken, [...baseLines, ...gridLines]);
      const obstacles = [...placedBoxes];
      lineLabels = drawLineLabels(labels, lineLabelSpecs(gridErrors), obstacles, baseLines);
      modelLineBoxes = {};
      const keepModelLineBoxes = (name, draw) => {
        const before = obstacles.length;
        draw();
        modelLineBoxes[name] = [...(modelLineBoxes[name] || []), ...obstacles.slice(before)];
      };
      if (selected && selectedLine) keepModelLineBoxes(selected.name, () => drawAmplitudeLabel(labels, selected, selectedLine, obstacles, baseLines));
      shownCurves.forEach((shownCurve) => keepModelLineBoxes(shownCurve.name, () => labelCurve(labels, shownCurve, obstacles, baseLines)));
      baseObstacles = obstacles;
      tipPoint = null;
      visible.forEach((point) => {
        if (point.name === state.compared) {
          marks.append(element("circle", { cx: point.screenX, cy: point.screenY, r: COMPARED_RING_RADIUS, class: "cd-compared-ring" }));
        }
        marks.append(element("circle", { cx: point.screenX, cy: point.screenY, r: point.kind === "other" ? 5.5 : 6.5, class: `cd-point cd-point-${pointClass(point)}` }));
      });
      visible.forEach((point) => {
        const place = point.labelPlace;
        point.labelNode = element("text", { x: place.x, y: place.y, class: "cd-label", "text-anchor": place.anchor }, point.label);
        marks.append(point.labelNode);
      });
      visible.forEach((point) => {
        const target = element("circle", {
          cx: point.screenX,
          cy: point.screenY,
          r: TARGET_RADIUS,
          class: "cd-target",
          tabindex: 0,
          role: "button",
          "aria-label": `${point.label}, captured ${twoDecimals(point.captured)}, drawn ${twoDecimals(point.drawn)}`,
          "aria-pressed": String(point.name === state.compared),
        });
        target.addEventListener("focus", () => showTip(point));
        target.addEventListener("blur", hideTip);
        target.addEventListener("click", (event) => {
          if (!pointer.moved) compare((nearestVisiblePoint(viewBoxPosition(event), TARGET_RADIUS) || point).name);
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

    function drawAxes(span) {
      svg.append(
        element("line", { x1: PLOT_LEFT, y1: PLOT_TOP + PLOT_HEIGHT, x2: PLOT_LEFT + PLOT_WIDTH, y2: PLOT_TOP + PLOT_HEIGHT, class: "cd-axis" }),
        element("line", { x1: PLOT_LEFT, y1: PLOT_TOP, x2: PLOT_LEFT, y2: PLOT_TOP + PLOT_HEIGHT, class: "cd-axis" }),
      );
      const tickStep = span > 0.7 ? 0.2 : span > 0.35 ? 0.1 : 0.05;
      const digits = tickStep < 0.1 ? 2 : 1;
      for (let tick = Math.ceil(domain.x0 / tickStep - 1e-9) * tickStep; tick <= domain.x1 + 1e-9; tick += tickStep) {
        svg.append(
          element("line", { x1: screenX(tick), y1: PLOT_TOP + PLOT_HEIGHT, x2: screenX(tick), y2: PLOT_TOP + PLOT_HEIGHT + 5, class: "cd-axis" }),
          element("text", { x: screenX(tick), y: PLOT_TOP + PLOT_HEIGHT + 19, class: "cd-tick", "text-anchor": "middle" }, tick.toFixed(digits)),
        );
      }
      for (let tick = Math.ceil(domain.y0 / tickStep - 1e-9) * tickStep; tick <= domain.y1 + 1e-9; tick += tickStep) {
        svg.append(
          element("line", { x1: PLOT_LEFT - 5, y1: screenY(tick), x2: PLOT_LEFT, y2: screenY(tick), class: "cd-axis" }),
          element("text", { x: PLOT_LEFT - 9, y: screenY(tick) + 4, class: "cd-tick", "text-anchor": "end" }, tick.toFixed(digits)),
        );
      }
      const width = svg.getBoundingClientRect().width;
      const narrow = width > 0 && width < NARROW_MAP_WIDTH;
      svg.append(
        element("text", { x: PLOT_LEFT + PLOT_WIDTH / 2, y: PLOT_TOP + PLOT_HEIGHT + 46, class: "cd-axis-title", "text-anchor": "middle" }, X_AXIS_TITLE),
        element(
          "text",
          { x: 15, y: PLOT_TOP + PLOT_HEIGHT / 2, class: "cd-axis-title", "text-anchor": "middle", transform: `rotate(-90 15 ${PLOT_TOP + PLOT_HEIGHT / 2})` },
          narrow ? SHORT_Y_AXIS_TITLE : Y_AXIS_TITLE,
        ),
      );
    }

    function curveVariant(kind, thin) {
      return `cd-curve-${kind}${thin ? " cd-curve-thin" : ""}`;
    }

    function drawCurveLine(group, { name, label, kind, thin, points }, marksOut) {
      if (points.length < 2) return null;
      const variant = curveVariant(kind, thin);
      const screenPoints = points.map((point) => ({ x: screenX(point.x), y: screenY(point.y) }));
      group.append(
        element("polyline", {
          points: screenPoints.map((point) => `${point.x.toFixed(1)},${point.y.toFixed(1)}`).join(" "),
          class: `cd-curve ${variant}`,
        }),
      );
      points.forEach((point) => {
        if (point.width === 0 || !inside(point.x, point.y, 0)) return;
        const mark = { ...point, owner: name, label: `${label} blurred ${point.width} km`, screenX: screenX(point.x), screenY: screenY(point.y) };
        marksOut.push(mark);
        group.append(element("circle", { cx: mark.screenX, cy: mark.screenY, r: thin ? 2.4 : 3.4, class: `cd-curve-point ${variant}` }));
      });
      return polylineLine(`curve-${name}`, screenPoints, !thin);
    }

    function labelCurve(group, { name, label, thin, points }, obstacles, lines) {
      if (thin || points.length < 2) return;
      const ownKey = `curve-${name}`;
      const others = lines.filter((line) => line.key !== ownKey);
      const screenPoints = points.map((point) => ({ x: screenX(point.x), y: screenY(point.y) }));
      const last = points[points.length - 1];
      if (last.width !== 0 && inside(last.x, last.y, 0)) {
        const alongOwn = screenPoints.length > 2 ? [...others, polylineLine(ownKey, screenPoints.slice(0, -1), true)] : others;
        placeCurveEndLabel(group, screenPoints, `${label} blurred ${last.width} km`, obstacles, alongOwn);
      }
      if (!zoomed()) return;
      points.slice(0, -1).forEach((point) => {
        if (point.width === 0 || !inside(point.x, point.y, 0)) return;
        placeBesideMark(group, { x: screenX(point.x), y: screenY(point.y) }, `${point.width} km`, obstacles, [others, []]);
      });
    }

    function placeCurveEndLabel(group, screenPoints, text, obstacles, lines) {
      const end = screenPoints[screenPoints.length - 1];
      const before = screenPoints[screenPoints.length - 2];
      const norm = Math.hypot(end.x - before.x, end.y - before.y);
      const length = measureText(text, "cd-curve-label", 6.2);
      const free = obstacles.filter((box) => Math.hypot(box.x + box.w / 2 - end.x, box.y + box.h / 2 - end.y) > 0.5);
      if (norm > 0) {
        const outward = { x: (end.x - before.x) / norm, y: (end.y - before.y) / norm };
        const reading = outward.x >= 0 ? outward : { x: -outward.x, y: -outward.y };
        const up = { x: reading.y, y: -reading.x };
        const near = { x: end.x + outward.x * CURVE_END_GAP, y: end.y + outward.y * CURVE_END_GAP };
        const far = outward.x >= 0 ? near : { x: near.x + outward.x * length, y: near.y + outward.y * length };
        const start = { x: far.x - up.x * GLYPH_MIDDLE_ABOVE_BASELINE, y: far.y - up.y * GLYPH_MIDDLE_ABOVE_BASELINE };
        const samples = straightSamples(start, reading, length);
        if (Math.abs(reading.y) <= Math.sin((MAXIMUM_LABEL_TILT * Math.PI) / 180) && samplesFit(samples, free, lines)) {
          straightText(group, start, reading, length, text, "cd-curve-label");
          obstacles.push(...samples);
          return;
        }
      }
      placeBesideMark(group, end, text, free, [lines], obstacles);
    }

    function placeBesideMark(group, mark, text, obstacles, lineChoices, placedInto) {
      for (const lines of lineChoices) {
        for (const [dx, dy, anchor] of CURVE_LABEL_PLACES) {
          const box = labelBox(mark.x + dx, mark.y + dy, text, anchor, "cd-curve-label", 11.5);
          if (outsidePlot(box) || obstacles.some((other) => overlaps(other, box)) || lines.some((line) => line.crosses(shrunk(box, 1.5)))) continue;
          group.append(element("text", { x: mark.x + dx, y: mark.y + dy, class: "cd-curve-label", "text-anchor": anchor }, text));
          (placedInto || obstacles).push(box);
          return;
        }
      }
    }

    function drawAmplitudeLine(group, point) {
      const segment = amplitudeSegment(point, domain);
      if (!segment) return null;
      const from = { x: screenX(segment.from.x), y: screenY(segment.from.y) };
      const to = { x: screenX(segment.to.x), y: screenY(segment.to.y) };
      group.append(element("line", { x1: from.x, y1: from.y, x2: to.x, y2: to.y, class: `cd-amplitude cd-amplitude-${pointClass(point)}` }));
      return { ...polylineLine(`amplitude-${point.name}`, [from, to], true), from, to };
    }

    function drawAmplitudeLabel(group, point, line, obstacles, lines) {
      const length = Math.hypot(line.to.x - line.from.x, line.to.y - line.from.y);
      if (!(length > 0)) return;
      const along = { x: (line.to.x - line.from.x) / length, y: (line.to.y - line.from.y) / length };
      if (along.x < 0) return;
      const up = { x: along.y, y: -along.x };
      const pointAt = (point.screenX - line.from.x) * along.x + (point.screenY - line.from.y) * along.y;
      const curves = lines.filter((other) => other.key.startsWith("curve-"));
      const className = "cd-amplitude-label";
      for (const { text, centredOnThePoint } of AMPLITUDE_LABELS) {
        const width = measureText(text, className, 6.1);
        if (width + 2 * LABEL_PATH_PADDING > length) continue;
        const centreEnd = text.indexOf(centredOnThePoint) + centredOnThePoint.length;
        const centreAt = measureText(text.slice(0, centreEnd), className, 6.1) - measureText(centredOnThePoint, className, 6.1) / 2;
        for (const avoided of [curves, []]) {
          for (const offset of slideOffsets(Math.ceil(length / LABEL_SLIDE_STEP), LABEL_SLIDE_STEP)) {
            const startAt = pointAt - centreAt + offset;
            if (startAt < LABEL_PATH_PADDING || startAt + width > length - LABEL_PATH_PADDING) continue;
            for (const shift of [LINE_LABEL_GAP, -LINE_LABEL_DROP]) {
              const start = { x: line.from.x + startAt * along.x + shift * up.x, y: line.from.y + startAt * along.y + shift * up.y };
              const samples = straightSamples(start, along, width);
              if (!samplesFit(samples, obstacles, avoided)) continue;
              straightText(group, start, along, width, text, className);
              obstacles.push(...samples);
              return;
            }
          }
        }
      }
    }

    function drawHoverPaths(owner) {
      const hover = svg.querySelector("#cd-hover");
      hover.replaceChildren();
      hiddenLineLabels.forEach((label) => label.node.removeAttribute("display"));
      hiddenLineLabels = [];
      Object.keys(movedLabels).forEach((name) => {
        const point = visible.find((other) => other.name === name);
        if (point && point.labelNode) point.labelNode.removeAttribute("display");
      });
      movedLabels = {};
      hoverMarks = [];
      hoverObstacles = [];
      hoverLines = [];
      ownedBoxes = [];
      tipPoint = null;
      hoveredOwner = owner ? owner.name : null;
      if (!owner) return;
      const lines = element("g", { "clip-path": "url(#cd-clip)" });
      const labels = element("g", {});
      const ellipse = element("g", { "clip-path": "url(#cd-clip)" });
      const ring = element("g", { class: "cd-hover-ring-group", "clip-path": "url(#cd-clip)" });
      const ringLabel = element("g", { class: "cd-hover-ring-label" });
      hover.append(ellipse, ring, lines, labels, ringLabel);
      const ownerEllipse = ellipseOf(owner, "cd-ellipse cd-ellipse-hover");
      if (ownerEllipse) ellipse.append(ownerEllipse);
      const curve = { name: owner.name, label: owner.label, kind: pointClass(owner), thin: false, points: blurCurve(data, state.layer, state.leadDay, owner.name) };
      const shownInFull = shownCurves.some((shownCurve) => shownCurve.name === owner.name && !shownCurve.thin);
      if (!shownInFull) {
        const curveLine = drawCurveLine(lines, curve, hoverMarks);
        if (curveLine) hoverLines.push(curveLine);
      }
      const amplitude = owner.name !== state.compared ? drawAmplitudeLine(lines, owner) : null;
      if (amplitude) hoverLines.push(amplitude);
      const hoverMarkBoxes = hoverMarks.map((mark) => ({ x: mark.screenX - 5, y: mark.screenY - 5, w: 10, h: 10 }));
      const withMovedLabels = moveLabelsOffTheHoverPaths(labels, hoverMarkBoxes);
      hiddenLineLabels = lineLabels.filter((label) =>
        label.place.samples.some((box) => hoverLines.some((line) => line.crosses(box)) || hoverMarkBoxes.some((mark) => overlaps(mark, box))),
      );
      const hiddenSamples = new Set(hiddenLineLabels.flatMap((label) => label.place.samples));
      const obstacles = withMovedLabels.filter((box) => !hiddenSamples.has(box));
      hiddenLineLabels.forEach((label) => {
        label.node.setAttribute("display", "none");
        const place = placeLineLabel(label.spec, obstacles, baseLines, hoverLines) || (label.spec.key.startsWith("grid-") ? null : placeLineLabel(label.spec, obstacles, [], []));
        if (place) {
          obstacles.push(...place.samples);
          pathText(labels, place.path, place.text, label.spec.className, true);
        } else if (!label.spec.key.startsWith("grid-")) {
          label.node.removeAttribute("display");
          obstacles.push(...label.place.samples);
        }
      });
      const allLines = [...baseLines, ...hoverLines];
      const ownedStart = obstacles.length;
      if (amplitude) drawAmplitudeLabel(labels, owner, amplitude, obstacles, allLines);
      if (!shownInFull) labelCurve(labels, curve, obstacles, allLines);
      ownedBoxes = [...hoverMarkBoxes, ...obstacles.slice(ownedStart), ...(modelLineBoxes[owner.name] || [])];
      hoverObstacles = obstacles;
    }

    function drawHoverRing(point) {
      const ring = svg.querySelector("#cd-hover .cd-hover-ring-group");
      const ringLabel = svg.querySelector("#cd-hover .cd-hover-ring-label");
      if (!ring || !ringLabel) return [];
      ring.replaceChildren(element("circle", { cx: screenX(CAPTURED_OF_THE_OBSERVATIONS), cy: screenY(0), r: point.error * scale, class: "cd-hover-ring" }));
      ringLabel.replaceChildren();
      if (!(point.error > 0) || (reference && Math.abs(point.error - reference.error) * scale < 1)) return [];
      const spec = {
        key: "hover-ring",
        x: CAPTURED_OF_THE_OBSERVATIONS,
        y: 0,
        radius: point.error,
        preferred: HOVER_RING_LABEL_ANGLE,
        className: "cd-note",
        texts: [`RMSD of ${point.label}`],
      };
      const place = placeLineLabel(spec, hoverObstacles, baseLines, hoverLines) || placeLineLabel(spec, hoverObstacles, [], []);
      if (!place) return [];
      pathText(ringLabel, place.path, place.text, spec.className, true);
      return place.samples;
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

    function placeTip(point, ringLabelBoxes) {
      const frame = svg.getBoundingClientRect();
      const ratio = frame.width / VIEW_WIDTH;
      if (!(ratio > 0)) return;
      tip.classList.remove("cd-tip-in-flow");
      tip.style.left = "0px";
      tip.style.top = "0px";
      if (tip.offsetWidth > TIP_LARGEST_SHARE_OF_MAP_WIDTH * frame.width) {
        tip.classList.add("cd-tip-in-flow");
        tip.style.left = "";
        tip.style.top = "";
        return;
      }
      const markBox = (mark, half) => ({ x: mark.screenX - half, y: mark.screenY - half, w: 2 * half, h: 2 * half });
      const covered = [
        markBox(point, 8),
        ...visible.map((other) => markBox(other, other.name === state.compared ? COMPARED_RING_RADIUS + 2 : 8)),
        ...visible.map((other) => shownLabelPlace(other) && shownLabelPlace(other).box).filter(Boolean),
        ...ownedBoxes,
        ...ringLabelBoxes,
        zoomButtonsBox(),
      ].filter(Boolean);
      const ownedCurves = [...baseLines, ...hoverLines].filter((line) => line.key === `curve-${hoveredOwner}`);
      const others = hoverObstacles.length ? hoverObstacles : baseObstacles;
      const cost = ({ gap, box }) => {
        const clear = grown(box, LABEL_CLEARANCE);
        return (
          TIP_COVER_COST * (covered.filter((other) => overlaps(other, clear)).length + ownedCurves.filter((line) => line.crosses(clear)).length) +
          TIP_SOFT_COST * others.filter((other) => overlaps(other, clear)).length +
          TIP_DISTANCE_COST * (gap - TIP_GAPS[0])
        );
      };
      const places = tipPlaces(point, tip.offsetWidth / ratio, tip.offsetHeight / ratio).filter((place) => !outsidePlot(place.box));
      const best = places.reduce((chosen, place) => (!chosen || cost(place) < cost(chosen) ? place : chosen), null);
      const box = best ? best.box : tipPlaces(point, tip.offsetWidth / ratio, tip.offsetHeight / ratio)[0].box;
      tip.style.left = `${clamp(box.x * ratio, 4, Math.max(4, frame.width - tip.offsetWidth - 4))}px`;
      tip.style.top = `${Math.max(4, box.y * ratio)}px`;
    }

    function render() {
      allPoints = modelPoints(data, state.layer, state.leadDay);
      reference = pointOf(data.reference);
      plotted = allPoints;
      const plottedNames = plotted.map((point) => point.name);
      shownCurves = blurCurveNames(plottedNames, state.compared, state.curves, data.reference).map((name) => ({
        name,
        label: data.labels[name] || name,
        kind: pointClass(pointOf(name)),
        thin: name !== state.compared && name !== data.reference,
        points: blurCurve(data, state.layer, state.leadDay, name),
      }));
      drawChart();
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
      const owner = point.owner ? pointOf(point.owner) : point;
      if (!owner || owner.name !== hoveredOwner) drawHoverPaths(owner);
      if (point === tipPoint && !tip.hidden) return;
      tipPoint = point;
      const ringLabelBoxes = drawHoverRing(point);
      const closeBlocks = closePoints(point).map((other) => {
        const block = document.createElement("div");
        block.className = "cd-tip-close";
        block.append(...tipLines(other));
        return block;
      });
      tip.replaceChildren(...tipLines(point), ...closeBlocks);
      tip.hidden = false;
      placeTip(point, ringLabelBoxes);
    }

    function tipLines(point) {
      const bars = point.errorBars || {};
      const range = rangeComparedWithReference(point);
      const tooClose = tooCloseToReference(point);
      const isReference = reference && point.name === reference.name;
      const rows = [
        ["Captured", valueWithPlusOrMinus(point.captured, bars.captured)],
        ["Drawn", valueWithPlusOrMinus(point.drawn, bars.drawn)],
        ...(isReference || tooClose ? [] : [[`RMSD vs ${referenceLabel}`, errorComparedWithReference(point, reference)]]),
        ...(range && !tooClose ? [["95 % range", range]] : []),
      ];
      const title = document.createElement("b");
      title.textContent = point.label;
      const lines = rows.map(([name, value]) => {
        const line = document.createElement("div");
        line.className = "cd-tip-row";
        line.append(Object.assign(document.createElement("span"), { textContent: name }), Object.assign(document.createElement("span"), { textContent: value }));
        return line;
      });
      const notes = (tooClose ? [`${CANNOT_BE_TOLD_APART} ${referenceLabel} (95 % range ${range})`] : []).map((text) => Object.assign(document.createElement("div"), { className: "cd-tip-note", textContent: text }));
      return [title, ...lines, ...notes];
    }

    function closePoints(point) {
      if (point.owner) return [];
      const ratio = svg.getBoundingClientRect().width / VIEW_WIDTH;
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
      if (svg.querySelector("#cd-hover")) drawHoverPaths(null);
    }

    const pointer = { positions: {}, count: 0, drag: null, moved: false, pinch: 0, pending: false };
    const redrawSoon = () => {
      if (pointer.pending) return;
      pointer.pending = true;
      nextFrame(() => {
        pointer.pending = false;
        drawChart();
      });
    };
    const viewBoxPosition = (event) => {
      const box = svg.getBoundingClientRect();
      const ratio = VIEW_WIDTH / box.width;
      return { x: (event.clientX - box.left) * ratio, y: (event.clientY - box.top) * ratio };
    };
    const dataPosition = (position) => ({
      x: domain.x0 + (position.x - PLOT_LEFT) / scale,
      y: domain.y0 + (PLOT_TOP + PLOT_HEIGHT - position.y) / scale,
    });
    const pinchDistance = () => {
      const [first, second] = Object.values(pointer.positions);
      return Math.hypot(first.x - second.x, first.y - second.y) || 1;
    };
    svg.addEventListener("pointerdown", (event) => {
      const position = viewBoxPosition(event);
      pointer.positions[event.pointerId] = position;
      pointer.count = Object.keys(pointer.positions).length;
      pointer.moved = false;
      if (pointer.count === 1) pointer.drag = { x: position.x, y: position.y, distance: 0 };
      else if (pointer.count === 2) {
        pointer.drag = null;
        pointer.pinch = pinchDistance();
      }
    });
    svg.addEventListener("pointermove", (event) => {
      const position = viewBoxPosition(event);
      if (pointer.positions[event.pointerId]) {
        pointer.positions[event.pointerId] = position;
        if (pointer.count === 2) {
          const distance = pinchDistance();
          if (Math.abs(distance - pointer.pinch) > 2) {
            const [first, second] = Object.values(pointer.positions);
            const middle = dataPosition({ x: (first.x + second.x) / 2, y: (first.y + second.y) / 2 });
            zoomAt(middle.x, middle.y, distance / pointer.pinch);
            pointer.pinch = distance;
            pointer.moved = true;
            hideTip();
            redrawSoon();
          }
          return;
        }
        if (pointer.drag && zoomed()) {
          const dx = position.x - pointer.drag.x;
          const dy = position.y - pointer.drag.y;
          pointer.drag.distance += Math.abs(dx) + Math.abs(dy);
          if (pointer.drag.distance > 5) {
            if (!pointer.moved) {
              pointer.moved = true;
              try {
                svg.setPointerCapture(event.pointerId);
              } catch (error) {
                // the pointer is already gone
              }
            }
            setView(view.x0 - dx / scale, view.y0 + dy / scale, view.span);
            pointer.drag.x = position.x;
            pointer.drag.y = position.y;
            hideTip();
            redrawSoon();
            return;
          }
        }
      }
      if (pointer.moved) return;
      let nearest = null;
      let nearestDistance = 26 * 26;
      [...visible, ...curveMarks, ...hoverMarks].forEach((point) => {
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
    const pointerEnd = (event) => {
      delete pointer.positions[event.pointerId];
      pointer.count = Object.keys(pointer.positions).length;
      pointer.drag = null;
      if (pointer.count < 2) pointer.pinch = 0;
      setTimeout(() => {
        pointer.moved = false;
      }, 0);
    };
    svg.addEventListener("pointerup", pointerEnd);
    svg.addEventListener("pointercancel", pointerEnd);
    svg.addEventListener("pointerleave", (event) => {
      if (!pointer.positions[event.pointerId]) hideTip();
    });
    svg.addEventListener(
      "wheel",
      (event) => {
        if (!event.ctrlKey && !event.metaKey) return;
        event.preventDefault();
        const position = dataPosition(viewBoxPosition(event));
        zoomAt(position.x, position.y, Math.exp(-event.deltaY * 0.01));
        hideTip();
        redrawSoon();
      },
      { passive: false },
    );
    svg.addEventListener("dblclick", (event) => {
      event.preventDefault();
      const position = dataPosition(viewBoxPosition(event));
      zoomAt(position.x, position.y, 1.8);
      hideTip();
      drawChart();
    });
    container.querySelector("#cd-zoom-in").addEventListener("click", () => {
      const centreX = plotted.reduce((sum, point) => sum + point.x, 0) / Math.max(plotted.length, 1);
      const centreY = plotted.reduce((sum, point) => sum + point.y, 0) / Math.max(plotted.length, 1);
      const span = clamp(view.span / 1.7, MINIMUM_SPAN, FULL_SPAN);
      setView(centreX - span / 2, centreY - (span * HEIGHT_RATIO) / 2, span);
      hideTip();
      drawChart();
    });
    container.querySelector("#cd-zoom-out").addEventListener("click", () => {
      const centreX = view.x0 + view.span / 2;
      const centreY = view.y0 + (view.span * HEIGHT_RATIO) / 2;
      const span = clamp(view.span * 1.7, MINIMUM_SPAN, FULL_SPAN);
      setView(centreX - span / 2, centreY - (span * HEIGHT_RATIO) / 2, span);
      hideTip();
      drawChart();
    });
    container.querySelector("#cd-zoom-reset").addEventListener("click", () => {
      setView(0, 0, FULL_SPAN);
      hideTip();
      drawChart();
    });

    function chipGroup(host, items, isActive, choose) {
      host.replaceChildren(...chips(items, isActive, choose));
    }

    function chips(items, isActive, choose) {
      return items.map((item) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = `selector-chip${isActive(item) ? " active" : ""}`;
        chip.setAttribute("aria-pressed", String(isActive(item)));
        chip.textContent = item.label;
        chip.addEventListener("click", () => {
          choose(item);
          hideTip();
          writeChips();
          render();
        });
        return chip;
      });
    }

    function chooseLayer(layer) {
      state.layer = layer;
      const leadDays = availableLeadDays(data, layer);
      if (!leadDays.includes(state.leadDay)) state.leadDay = defaultLeadDay(leadDays);
    }

    function writeChips() {
      const variables = [...new Set(layers.map((layer) => layer.variable))];
      chipGroup(
        container.querySelector("#cd-variables"),
        variables.map((variable) => ({ variable, label: variableLabel(variable) })),
        (item) => item.variable === state.layer.variable,
        (item) => {
          const sameDepth = layers.find((layer) => layer.variable === item.variable && layer.depth === state.layer.depth);
          chooseLayer(sameDepth || layers.find((layer) => layer.variable === item.variable));
        },
      );
      const depths = layers.filter((layer) => layer.variable === state.layer.variable);
      const depthChips = container.querySelector("#cd-depths");
      chipGroup(
        depthChips,
        depths.map((layer) => ({ layer, label: depthLabel(layer.depth) })),
        (item) => sameLayer(item.layer, state.layer),
        (item) => chooseLayer(item.layer),
      );
      if (depths.length < 2) depthChips.querySelector("button").disabled = true;
      writeLeadDaySlider(container.querySelector("#cd-lead-days"));
      container.querySelector("#cd-curves").replaceChildren(
        ...chips(
          CURVES_CHOICES,
          (item) => item.curves === state.curves,
          (item) => {
            state.curves = item.curves;
            rememberChoice(CURVES_PARAMETER, CURVES_STORAGE_KEY, state.curves);
          },
        ),
      );
    }

    function writeLeadDaySlider(host) {
      const leadDays = availableLeadDays(data, state.layer);
      const slider = Object.assign(document.createElement("input"), {
        type: "range",
        id: "cd-lead-day",
        className: "cd-lead-slider",
        min: "0",
        max: String(leadDays.length - 1),
        step: "1",
        value: String(Math.max(leadDays.indexOf(state.leadDay), 0)),
      });
      slider.setAttribute("aria-label", "Lead day");
      slider.setAttribute("list", "cd-lead-day-stops");
      const stops = Object.assign(document.createElement("datalist"), { id: "cd-lead-day-stops" });
      leadDays.forEach((leadDay, index) => stops.append(Object.assign(document.createElement("option"), { value: String(index), label: `Day ${leadDay}` })));
      const readout = Object.assign(document.createElement("output"), { className: "cd-lead-readout", htmlFor: "cd-lead-day" });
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
        [...container.querySelectorAll(".cd-filters .selector-row")],
        layers.map((layer) => ({ layer, leadDay: defaultLeadDay(availableLeadDays(data, layer)) })),
        writeChips,
      );
    }

    writeChips();
    render();
    reserveFilterHeights();
    let reservedWidth = container.getBoundingClientRect().width;
    const reserveOnNewWidth = () => {
      const width = container.getBoundingClientRect().width;
      if (width === reservedWidth) return;
      reservedWidth = width;
      reserveFilterHeights();
      hideTip();
      drawChart();
    };
    if (typeof ResizeObserver === "function") new ResizeObserver(reserveOnNewWidth).observe(container);
    else window.addEventListener("resize", reserveOnNewWidth);
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(() => {
        Object.keys(textWidths).forEach((key) => delete textWidths[key]);
        reserveFilterHeights();
        hideTip();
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
    modelPoints,
    blurCurve,
    bestBlur,
    curvesChoice,
    blurCurveNames,
    comparedChallenger,
    amplitudeCrossing,
    amplitudeSegment,
    errorComparedWithReference,
    plusOrMinus,
    valueWithPlusOrMinus,
    rangeComparedWithReference,
    tooCloseToReference,
    ellipseShape,
    leastCoveredPlace,
    pointLabelPlaces,
    boxCrossesCircle,
    segmentCrossesBox,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else {
    root.OceanBenchCapturedDrawn = api;
    document.addEventListener("DOMContentLoaded", startCapturedDrawnMap);
  }
})(typeof window !== "undefined" ? window : globalThis);
