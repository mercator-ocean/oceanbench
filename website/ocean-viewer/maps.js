// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// One map with a swipe between two pictures.
// A picture is `{ name, coversLand, load, images, points, message }`:
// - `images(degreesPerPixel, box)` returns `[{ image, box }]`, ready to be drawn. Nothing is computed while the map moves.
// - `load(degreesPerPixel, box)` reads what these images need.
// - `points(degreesPerPixel)` is null, or `{ longitude, latitude, colorOf, width, spacing, ring, diamonds }`: `colorOf(index)`
//   is the colour of a point, `ring` the one around it, `width` and `spacing` are in pixels. One point is drawn in each square of `spacing`.
//   The first `diamonds` points have that shape, and lie above the others.
//   Where there are few points on the screen, they are drawn larger.
// - `message` stands in the middle of the picture when it has nothing to show.

import {
  Feature, Fill, GeoJSON, Layer, Map as OceanMap, MultiLineString, Stroke, Style, VectorLayer, VectorSource, View,
  defaultInteractions,
} from "./vendor/openlayers.js";
import { LARGEST_CORNERS, cellBox, cornersOf } from "./variables.js";

const WORLD = [-180, -90, 180, 90];
const LARGEST_GRID = 4e6;
const REQUEST_MILLISECONDS = 100;
const ZOOM_MILLISECONDS = 200;
const SWIPE_STEP = 0.02;
// Pixels from the line to the box of a model, and from there to the side of the map or to another box.
const [BOX_GAP, BOX_MARGIN] = [10, 8];
const DIAMOND_SIZE = 1.35;
// The width of a point when the screen holds fewer points than this.
const LARGE_POINTS = [[150, 16], [600, 12]];
const CLOSE_PIXELS = 10;
// More than the colours of a scale.
const STAMP_COLUMNS = 300;
const [LABEL_ASIDE, LABEL_BELOW, LABEL_MARGIN] = [14, 10, 8];
// Degrees per pixel at which the map is large enough to be moved on any screen.
const ROOM_RESOLUTION = 0.17;
// Under this size of a pixel, in degrees, the coast has more detail.
const DETAILED_COAST = 0.12;
const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowDown: [0, -1], ArrowUp: [0, 1] };

// Runs `action` at the next picture, once, however often it is asked.
function oncePerPicture(action) {
  let isAsked = false;
  return () => {
    if (isAsked) return;
    isAsked = true;
    requestAnimationFrame(() => { isAsked = false; action(); });
  };
}

// The first point of each square of the world. The choice is kept, and does not change when the map moves.
const selections = new WeakMap();
function onePerSquare({ longitude, latitude }, wantedDegrees) {
  const degrees = 2 ** (Math.floor(2 * Math.log2(wantedDegrees)) / 2);
  const [columns, rows] = [Math.ceil(360 / degrees) + 1, Math.ceil(180 / degrees) + 1];
  if (columns * rows > LARGEST_GRID) return null;
  if (!selections.has(longitude)) selections.set(longitude, new Map());
  const ofPoints = selections.get(longitude);
  if (!ofPoints.has(degrees)) {
    const isTaken = new Uint8Array(columns * rows);
    const chosen = [];
    for (let index = 0; index < longitude.length; index += 1) {
      const square = Math.floor((latitude[index] + 90) / degrees) * columns + Math.floor((longitude[index] + 180) / degrees);
      if (!isTaken[square]) { isTaken[square] = 1; chosen.push(index); }
    }
    ofPoints.set(degrees, chosen);
  }
  return ofPoints.get(degrees);
}

// The points on the screen and around it, and about how many are on the screen. They are kept until the map has moved by half its size.
const nearby = new WeakMap();
function pointsNear({ longitude, latitude }, indices, { west, north, width, height, degrees }) {
  const [wide, high] = [width * degrees, height * degrees];
  const [east, south] = [west + wide, north - high];
  const kept = nearby.get(longitude);
  if (kept?.indices === indices && kept.wide < 3 * wide && kept.west <= west && kept.east >= east && kept.south <= south && kept.north >= north) return kept;
  const near = { west: west - wide / 2, east: east + wide / 2, south: south - high / 2, north: north + high / 2 };
  const chosen = [];
  for (const index of indices || longitude.keys()) {
    if (longitude[index] >= near.west && longitude[index] <= near.east && latitude[index] >= near.south && latitude[index] <= near.north) chosen.push(index);
  }
  const inWorld = (box) => (Math.min(box.east, 180) - Math.max(box.west, -180)) * (Math.min(box.north, 90) - Math.max(box.south, -90));
  const onScreen = chosen.length * (inWorld({ west, east, south, north }) / inWorld(near));
  nearby.set(longitude, { ...near, wide, indices, chosen, onScreen });
  return nearby.get(longitude);
}

// Each shape is painted once for each colour, then copied to all the points of that colour. `rim` is the width of its ring.
// A thin light line around it shows the points on dark water.
const LIGHT_RING = 0xffffff;
function createStamps(radius, side, rim, ring) {
  const canvas = Object.assign(document.createElement("canvas"), { width: STAMP_COLUMNS * side, height: 2 * side });
  const context = canvas.getContext("2d");
  const columns = new Map();
  const paint = (middle, color, size) => {
    const reach = DIAMOND_SIZE * size;
    context.fillStyle = `rgb(${color & 255}, ${(color >> 8) & 255}, ${(color >> 16) & 255})`;
    context.beginPath();
    context.arc(middle, side / 2, size, 0, 2 * Math.PI);
    context.fill();
    context.beginPath();
    [[0, -reach], [reach, 0], [0, reach], [-reach, 0]].forEach(([right, down]) => context.lineTo(middle + right, 1.5 * side + down));
    context.fill();
  };
  return {
    radius, canvas,
    columnOf: (color) => {
      if (!columns.has(color)) {
        const middle = (columns.size + 0.5) * side;
        columns.set(color, columns.size * side);
        paint(middle, LIGHT_RING, radius + 1.5 * rim);
        paint(middle, ring, radius + rim);
        paint(middle, color, radius);
      }
      return columns.get(color);
    },
  };
}
let stamps = null;
function stampsOf(radius, side, ...ring) {
  if (stamps?.radius !== radius) stamps = createStamps(radius, side, ...ring);
  return stamps;
}

// All stamps are painted before the first copy: a browser copies the whole canvas of the stamps when it changes in between.
function drawPoints(context, frame, points, [first, last]) {
  const { height, west, north, degrees, ratio } = frame;
  const { longitude, latitude, colorOf } = points;
  const indices = onePerSquare(points, points.spacing * ratio * degrees);
  const { chosen, onScreen } = pointsNear(points, indices, frame);
  const pointWidth = Math.max(points.width, (LARGE_POINTS.find(([count]) => onScreen < count) || [0, 0])[1]);
  const radius = (pointWidth * ratio) / 2;
  const side = 2 * Math.ceil(DIAMOND_SIZE * (radius + 1.5 * ratio)) + 2;
  const places = [];
  const colors = stampsOf(radius, side, ratio, points.ring);
  for (const index of chosen) {
    const x = Math.round((longitude[index] - west) / degrees - side / 2);
    const y = Math.round((north - latitude[index]) / degrees - side / 2);
    const color = x > first - side && y > -side && x < last && y < height ? colorOf(index) : 0;
    if (color) places.push(colors.columnOf(color), index < points.diamonds ? side : 0, x, y);
  }
  for (let place = places.length - 4; place >= 0; place -= 4) {
    context.drawImage(colors.canvas, places[place], places[place + 1], side, side, places[place + 2], places[place + 3], side, side);
  }
}

function drawImages(context, { width, height, west, north, degrees }, images) {
  images.forEach(({ image, box }) => {
    const [left, right] = [box[0], box[2]].map((longitude) => Math.round((longitude - west) / degrees));
    const [top, bottom] = [box[3], box[1]].map((latitude) => Math.round((north - latitude) / degrees));
    if (left < width && right > 0 && bottom > 0 && top < height) context.drawImage(image, left, top, right - left, bottom - top);
  });
}

// Covers the world with a colour, except inside the rings.
function drawVeil(context, { west, north, degrees }, { color, rings }) {
  const trace = (ring) => {
    ring.forEach(([longitude, latitude]) => context.lineTo(Math.round((longitude - west) / degrees), Math.round((north - latitude) / degrees)));
    context.closePath();
  };
  context.fillStyle = color;
  context.beginPath();
  [cornersOf(WORLD), ...rings].forEach((ring) => { context.moveTo(...[(ring[0][0] - west) / degrees, (north - ring[0][1]) / degrees].map(Math.round)); trace(ring); });
  context.fill("evenodd");
}

// The layer of the pictures. `sides()` gives them with their part of the width, `[{ picture, from, to }]`.
function createPictureLayer(sides, veil) {
  // OpenLayers draws the next layers into a canvas that it gets, so it gets an element around this one.
  const container = Object.assign(document.createElement("div"), { className: "picture" });
  const canvas = container.appendChild(document.createElement("canvas"));
  let frame = null;
  const draw = () => {
    if (!frame) return;
    const { width, height, west, north, degrees, ratio } = frame;
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    const context = canvas.getContext("2d");
    context.imageSmoothingEnabled = false;
    context.clearRect(0, 0, width, height);
    const box = [west, north - height * degrees, west + width * degrees, north];
    sides().forEach(({ picture, from, to }) => {
      const [first, last] = [Math.round(from * width), Math.round(to * width)];
      context.save();
      context.beginPath();
      context.rect(first, 0, last - first, height);
      context.clip();
      if (picture.images) drawImages(context, frame, picture.images(degrees * ratio, box));
      const points = picture.points?.(degrees * ratio);
      if (points) drawPoints(context, frame, points, [first, last]);
      context.restore();
    });
    if (veil()) drawVeil(context, frame, veil());
  };
  const layer = new Layer({
    render: ({ size, viewState: { center, resolution } }) => {
      const ratio = window.devicePixelRatio;
      const [width, height] = size.map((length) => Math.round(length * ratio));
      const degrees = resolution / ratio;
      frame = { width, height, degrees, ratio, west: center[0] - (width / 2) * degrees, north: center[1] + (height / 2) * degrees };
      draw();
      return container;
    },
  });
  return { layer, draw: oncePerPicture(draw) };
}

// The edges of the cells whose neighbour is not one of them.
function outline(cells) {
  const inside = new Set(cells);
  return cells.flatMap((cell) => {
    const [west, south, east, north] = cellBox(cell);
    const nextInRow = (step) => cell - (cell % 72) + ((cell + step + 72) % 72);
    return [
      [cell - 72, [[west, south], [east, south]]], [cell + 72, [[west, north], [east, north]]],
      [nextInRow(-1), [[west, south], [west, north]]], [nextInRow(1), [[east, south], [east, north]]],
    ].filter(([neighbour]) => !inside.has(neighbour)).map(([, line]) => line);
  });
}

function lineOf(coordinates, color, width) {
  const feature = new Feature(new MultiLineString(coordinates));
  feature.setStyle(new Style({ stroke: new Stroke({ color, width }) }));
  return feature;
}

/**
 * Creates the map in `element`, which holds the `handle` of the swipe, the `names` of the areas to choose from and two `labels`,
 * one that follows the pointer and one that stays after a click. The `boxes` of the two models follow the line, below its `neighbours`
 * when there is no room between them. `handlers` has `onLabel(longitude, latitude, isPinned)`, the content of a label,
 * a text or an element, `onPin(longitude, latitude)`, the position where a clicked label stays,
 * `onArea(longitude, latitude, isChosen)` while the areas are offered, `onMove(position)` with "" for a fitted box,
 * `onWait(isWaiting)`, `onError(error)`, `keyStep(degreesPerPixel)`, the degrees of one arrow key, `margins()`, the
 * pixels to leave free around a box, `onCorners(corners, isFull)` while a shape is drawn, and `onShape(corners)` when it is closed.
 */
export function createMap({ element, handle, names, labels, boxes, neighbours }, handlers) {
  // On a phone the world is above the middle, where no box lies on it.
  const extent = element.clientHeight > 1.5 * element.clientWidth ? [-180, -240, 180, 90] : WORLD;
  const newView = () => new View({ projection: "EPSG:4326", center: [0, 0], extent, showFullExtent: true, resolution: 0.5, maxZoom: 9 });
  const view = newView();
  let pictures = [];
  let swipe = 0.5;
  let isSwipeMoved = false;
  let area = {};
  // The corners of the shape that is being drawn.
  let corners = null;
  let offered = [];
  let pointedArea = "";
  let inks = { ink: "#000000", halo: "#ffffff" };
  let fitted = null;
  let waiting = 0;
  // Positions of the label under the pointer and of the one that stays.
  const places = [null, null];
  const contents = ["", ""];
  const sizes = labels.map(() => [0, 0]);

  const isSwipe = () => pictures.length === 2;
  const sides = () => (isSwipe() ? [{ picture: pictures[0], from: 0, to: swipe }, { picture: pictures[1], from: swipe, to: 1 }]
    : pictures.map((picture) => ({ picture, from: 0, to: 1 })));
  const empties = [0, 1].map(() => element.appendChild(Object.assign(document.createElement("div"), { className: "empty" })));
  const pictureLayer = createPictureLayer(sides, () => (offered.length || corners ? null : area.veil));
  const landOf = (shapes) => new VectorSource({ features: new GeoJSON().readFeatures(shapes), wrapX: false });
  const lands = { world: null, detailed: null };
  const land = new VectorLayer({ className: "land" });
  const coast = new VectorLayer({ className: "lines", zIndex: 1.5 });
  const marks = new VectorLayer({ source: new VectorSource({ wrapX: false }), className: "lines", zIndex: 2 });
  const map = new OceanMap({
    target: element, view, layers: [pictureLayer.layer, land, coast, marks],
    controls: [],
    interactions: defaultInteractions({ keyboard: false, altShiftDragRotate: false, pinchRotate: false }),
  });

  const chooseCoast = () => {
    const source = (view.getResolution() < DETAILED_COAST && lands.detailed) || lands.world;
    if (coast.getSource() !== source) [land, coast].forEach((layer) => layer.setSource(source));
  };
  const loadLand = async () => {
    lands.world ||= landOf((await import("./vendor/land.js")).default);
    chooseCoast();
  };
  const visibleBox = () => view.calculateExtent(map.getSize());
  const writeLabels = () => labels.forEach((label, index) => {
    const isKey = label.classList.contains("marked");
    const ofPlace = () => (corners ? isKey && "Space sets a corner, Enter closes the shape" : handlers.onLabel(...places[index], index === 1)) || "";
    const content = places[index] && !offered.length ? ofPlace() : "";
    if (contents[index] === content) return;
    contents[index] = content;
    const box = label.lastElementChild;
    if (typeof content === "string") box.innerHTML = content;
    else box.replaceChildren(content);
    label.hidden = !content;
    if (index !== 1 || !content) return;
    sizes[1] = [box.offsetWidth, box.offsetHeight];
    makeRoom();
  });
  // Beside the position when there is room, else below or above it, so that a label never covers its own place.
  const labelCorner = ([x, y], [wide, tall], [width, height]) => {
    const top = Math.max(LABEL_MARGIN, Math.min(y + LABEL_BELOW, height - tall - LABEL_MARGIN));
    if (x + LABEL_ASIDE + wide + LABEL_MARGIN <= width) return [x + LABEL_ASIDE, top];
    if (x - LABEL_ASIDE - wide >= LABEL_MARGIN) return [x - LABEL_ASIDE - wide, top];
    const left = Math.max(LABEL_MARGIN, Math.min(x - wide / 2, width - wide - LABEL_MARGIN));
    if (y + LABEL_ASIDE + tall + LABEL_MARGIN <= height) return [left, y + LABEL_ASIDE];
    return y - LABEL_ASIDE - tall >= LABEL_MARGIN ? [left, y - LABEL_ASIDE - tall] : null;
  };
  // On a small screen the map moves away from under a large label that stays.
  const makeRoom = () => {
    const [size, pixel] = [map.getSize(), map.getPixelFromCoordinate(places[1])];
    if (!pixel || labelCorner(pixel, sizes[1], size)) return;
    const [longitude, latitude] = places[1];
    const resolution = Math.min(view.getResolution(), ROOM_RESOLUTION);
    const fromMiddle = Math.max(0, sizes[1][1] + LABEL_ASIDE + LABEL_MARGIN - size[1] / 2) * (latitude < 0 ? -1 : 1);
    view.animate({ center: [longitude, latitude - fromMiddle * resolution], resolution, duration: ZOOM_MILLISECONDS });
  };
  // Labels, names and handle are elements over the map, so that they move without a new picture.
  const place = () => {
    const [width, height] = map.getSize() || [0, 0];
    labels.forEach((label, index) => {
      const pixel = places[index] && !label.hidden && map.getPixelFromCoordinate(places[index]);
      if (!pixel) return;
      label.style.transform = `translate(${pixel[0]}px, ${pixel[1]}px)`;
      const [left, top] = labelCorner(pixel, sizes[index], [width, height]) || [LABEL_MARGIN, LABEL_MARGIN];
      label.lastElementChild.style.transform = `translate(${left - pixel[0]}px, ${top - pixel[1]}px)`;
    });
    [...names.children].forEach((name) => {
      const pixel = map.getPixelFromCoordinate(name.dataset.place.split(",").map(Number));
      if (pixel) name.style.transform = `translate(${pixel[0]}px, ${Math.max(4, pixel[1])}px) translate(-50%, -50%)`;
    });
  };
  const sizeObserver = new ResizeObserver(() => {
    labels.forEach(({ lastElementChild }, index) => { sizes[index] = [lastElementChild.offsetWidth, lastElementChild.offsetHeight]; });
    place();
  });
  labels.forEach(({ lastElementChild }) => sizeObserver.observe(lastElementChild));
  const refreshLabels = oncePerPicture(() => { writeLabels(); place(); });
  // The map draws once for each picture, also when it moves at the same time.
  const drawn = () => { pictureLayer.layer.changed(); refreshLabels(); };

  // Reads the files of the pictures for a place, or for the part of the world on the screen, "coarse" for a first sight of them, "ahead" for later.
  const load = async (wanted, purpose = "", { resolution, box } = { resolution: view.getResolution(), box: visibleBox() }) => {
    const [isAhead, isCoarse] = [purpose === "ahead", purpose === "coarse"];
    if (!isAhead) { waiting += 1; handlers.onWait(true); }
    try {
      // A coarse map of the forecasts comes before the coast.
      await Promise.all([wanted.some(({ coversLand }) => !isCoarse || !coversLand) && loadLand(),
        ...wanted.map((picture) => picture.load?.(resolution, box, isAhead ? () => {} : drawn, isCoarse))]);
    } finally {
      if (!isAhead) { waiting -= 1; if (!waiting) handlers.onWait(false); }
    }
  };
  let timer = 0;
  const loadSoon = () => {
    if (timer) return;
    timer = setTimeout(() => { timer = 0; load(pictures).then(drawn, handlers.onError); }, REQUEST_MILLISECONDS);
  };

  // The lines of the shape that is drawn, up to the pointer, with a small square on each corner.
  const drawnLines = () => {
    const reach = 4 * view.getResolution();
    const squares = corners.map(([x, y]) => { const ring = cornersOf([x - reach, y - reach, x + reach, y + reach]); return [...ring, ring[0]]; });
    return [[...corners, ...(places[0] ? [places[0]] : [])], ...squares].filter((line) => line.length > 1);
  };
  const drawMarks = () => {
    const ofArea = (area.outlines || []).map((ring) => [...ring, ring[0]]);
    const shapes = offered.length ? offered.map((one) => [outline(one.cells), one.name === pointedArea ? 3.5 : 1.2]) : [[corners ? drawnLines() : ofArea, 1.4]];
    marks.getSource().clear();
    marks.getSource().addFeatures(shapes.flatMap(([shape, width]) => [lineOf(shape, inks.halo, width + 1.4), lineOf(shape, inks.ink, width)]));
    names.replaceChildren(...offered.map(({ name: areaName, label, middle }) => {
      const name = Object.assign(document.createElement("b"), { textContent: label, className: areaName === pointedArea ? "pointed" : "" });
      name.dataset.place = middle;
      return name;
    }));
    refreshLabels();
  };

  // The boxes of the models are on both sides of the line. A box without room on its side is hidden, it would only stand on the other model.
  let measured = { widths: [0, 0], free: [0, 0] };
  const placeBoxes = () => {
    const width = element.clientWidth;
    const line = (isSwipe() ? swipe : 0.5) * width;
    const spans = measured.widths.map((wide, index) => (index ? [line + BOX_GAP, line + BOX_GAP + wide] : [line - BOX_GAP - wide, line - BOX_GAP]));
    const hasRoom = spans.map(([left, right]) => left >= 0 && right <= width);
    const isLow = spans.some(([left, right], index) => hasRoom[index] && (left < measured.free[0] || right > measured.free[1]));
    boxes.forEach((box, index) => {
      Object.assign(box.style, { visibility: hasRoom[index] ? "" : "hidden", transform: `translateX(${Math.round(spans[index][0])}px)` });
      box.classList.toggle("low", isLow);
    });
  };
  const measureBoxes = () => {
    const middle = element.clientWidth / 2;
    const beside = neighbours.filter(({ offsetTop, offsetWidth }) => offsetWidth && offsetTop < element.clientHeight / 2);
    const [left, right] = [beside.filter(({ offsetLeft }) => offsetLeft < middle), beside.filter(({ offsetLeft }) => offsetLeft >= middle)];
    measured = {
      widths: boxes.map(({ offsetWidth }) => offsetWidth),
      free: [Math.max(0, ...left.map(({ offsetLeft, offsetWidth }) => offsetLeft + offsetWidth)) + BOX_MARGIN,
        Math.min(...right.map(({ offsetLeft }) => offsetLeft), 2 * middle) - BOX_MARGIN],
    };
    placeBoxes();
  };
  const boxObserver = new ResizeObserver(measureBoxes);
  [element, ...boxes, ...neighbours].forEach((one) => boxObserver.observe(one));

  const setSwipe = (value) => {
    swipe = Math.max(0, Math.min(1, value));
    placeBoxes();
    handle.style.left = `${100 * swipe}%`;
    handle.setAttribute("aria-valuenow", Math.round(100 * swipe));
    sides().forEach(({ from, to }, index) => Object.assign(empties[index].style, { left: `${100 * from}%`, width: `${100 * (to - from)}%` }));
    if (isSwipe()) pictureLayer.draw();
  };
  handle.addEventListener("pointerdown", (event) => { handle.setPointerCapture(event.pointerId); handle.focus({ preventScroll: true }); event.preventDefault(); });
  handle.addEventListener("pointermove", ({ pointerId, clientX }) => {
    if (!handle.hasPointerCapture(pointerId)) return;
    const { left, width } = element.getBoundingClientRect();
    isSwipeMoved = true;
    setSwipe((clientX - left) / width);
  });
  handle.addEventListener("keydown", (event) => {
    const next = { ArrowLeft: swipe - SWIPE_STEP, ArrowDown: swipe - SWIPE_STEP, ArrowRight: swipe + SWIPE_STEP, ArrowUp: swipe + SWIPE_STEP, Home: 0, End: 1 }[event.key];
    if (next === undefined) return;
    isSwipeMoved = true;
    setSwipe(next);
    event.preventDefault();
  });

  const drawMarksSoon = oncePerPicture(drawMarks);
  const point = (position, isKey = false) => {
    places[0] = position;
    labels[0].classList.toggle("marked", isKey);
    if (corners) drawMarksSoon();
    refreshLabels();
  };
  const pin = (position) => { places[1] = handlers.onPin(...position); places[0] = null; refreshLabels(); };
  const closeLabel = () => { places[1] = null; refreshLabels(); };
  labels[1].addEventListener("click", ({ target }) => { if (target.matches(".close")) { closeLabel(); element.focus({ preventScroll: true }); } });
  const setCorners = (next) => {
    corners = next;
    places[1] = null;
    drawMarks();
    drawn();
    if (corners) handlers.onCorners(corners, corners.length === LARGEST_CORNERS);
  };
  const closeShape = () => { if (corners.length > 2) handlers.onShape(corners); };
  const isAt = (corner, coordinate) => corner && Math.hypot(corner[0] - coordinate[0], corner[1] - coordinate[1]) < CLOSE_PIXELS * view.getResolution();
  // The first corner closes the shape. The second click of a double click is no corner of its own.
  const addCorner = (coordinate) => {
    if (corners.length > 2 && isAt(corners[0], coordinate)) closeShape();
    else if (corners.length < LARGEST_CORNERS && !isAt(corners.at(-1), coordinate)) {
      setCorners([...corners, coordinate.map((value, axis) => Number(Math.max(-180 / (axis + 1), Math.min(180 / (axis + 1), value)).toFixed(2)))]);
    }
  };
  const positionText = () => [...view.getCenter(), view.getZoom()].map((value) => value.toFixed(2)).join(",");
  const aim = (ofView, box) => ofView.fit(box, { size: map.getSize(), maxZoom: 7, padding: box[2] - box[0] === 360 ? [0, 0, 0, 0] : handlers.margins() });
  const goTo = (ofView, position) => {
    const [longitude, latitude, zoom] = position.split(",").map(Number);
    ofView.setCenter([longitude, latitude]);
    ofView.setZoom(zoom);
  };
  const isPosition = (target) => typeof target === "string";
  // The box is fitted again when the size changes, until the reader moves the map.
  const zoomTo = (box) => {
    aim(view, box);
    fitted = { box, position: positionText() };
    if (!isSwipeMoved) setSwipe(0.5 + ((box[0] + box[2]) / 2 - view.getCenter()[0]) / view.getResolution() / map.getSize()[0]);
  };
  const moveTo = (target) => {
    if (!isPosition(target)) { zoomTo(target); return; }
    fitted = null;
    goTo(view, target);
  };
  const placeOf = (target) => {
    const there = newView();
    there.setViewportSize(map.getSize());
    (isPosition(target) ? goTo : aim)(there, target);
    return { resolution: there.getResolution(), box: there.calculateExtent(map.getSize()) };
  };
  const zoomBy = (step) => { view.cancelAnimations(); view.animate({ zoom: view.getZoom() + step, duration: ZOOM_MILLISECONDS }); };

  const pressKey = (event) => {
    const zoomStep = { "+": 1, "=": 1, "-": -1 }[event.key];
    if (ARROWS[event.key]) {
      const start = places[0] || places[1] || view.getCenter();
      const degrees = handlers.keyStep(view.getResolution());
      const moved = ARROWS[event.key].map((direction, axis) => start[axis] + direction * degrees);
      const position = [Math.max(-179.99, Math.min(179.99, moved[0])), Math.max(-89.99, Math.min(89.99, moved[1]))];
      point(position, true);
      const [west, south, east, north] = visibleBox();
      if (position[0] < west || position[0] > east || position[1] < south || position[1] > north) view.setCenter(position);
    } else if (corners && event.key === " ") addCorner(places[0] || view.getCenter());
    else if (corners && event.key === "Backspace") setCorners(corners.slice(0, -1));
    else if (corners && event.key === "Enter") closeShape();
    else if (event.key === "Enter" && places[0]) pin(places[0]);
    else if (zoomStep) zoomBy(zoomStep);
    else return;
    event.preventDefault();
  };

  map.on("pointermove", ({ dragging, coordinate, originalEvent }) => {
    if (dragging || originalEvent.pointerType === "touch") { if (places[0]) point(null); return; }
    if (offered.length) handlers.onArea(...coordinate, false);
    else point(coordinate);
  });
  map.on("click", ({ coordinate }) => {
    if (offered.length) handlers.onArea(...coordinate, true);
    else if (corners) addCorner(coordinate);
    else pin(coordinate);
  });
  map.on("dblclick", () => { if (corners) closeShape(); return !corners; });
  element.addEventListener("pointerleave", () => point(null));
  element.addEventListener("keydown", (event) => { if (event.target === element) pressKey(event); });
  map.on("change:size", () => { if (fitted && map.getSize()?.[0]) zoomTo(fitted.box); setSwipe(swipe); });
  map.on("moveend", () => {
    if (fitted?.position !== positionText()) fitted = null;
    handlers.onMove(fitted ? "" : positionText());
  });
  map.on("postrender", () => { place(); loadSoon(); });
  view.on("change:resolution", chooseCoast);

  return {
    load,
    /** Shows one or two pictures at once. */
    show: (next, { land: landColor, coast: coastColor, ink, halo }) => {
      pictures = next;
      empties.forEach((empty, index) => { empty.textContent = next[index]?.message || ""; });
      inks = { ink, halo };
      handle.hidden = !isSwipe();
      if (isSwipe()) handle.setAttribute("aria-label", `Swipe: ${next[0].name} on the left, ${next[1].name} on the right`);
      land.setStyle(new Style({ fill: new Fill({ color: landColor }) }));
      land.setZIndex(next[0]?.coversLand ? -1 : 1);
      coast.setStyle(new Style({ stroke: new Stroke({ color: coastColor, width: 0.7 }) }));
      pictureLayer.layer.changed();
      setSwipe(swipe);
      refreshLabels();
      loadSoon();
    },
    /**
     * The chosen area, `{ cells, outlines, veil }`: only a drawn area has `outlines` to show. `veil` is the colour over the
     * rest of the world, if any.
     */
    showArea: ({ veil, ...next }) => {
      const rings = next.outlines || next.cells.map((cell) => cornersOf(cellBox(cell)));
      area = { ...next, veil: veil && { color: veil, rings } };
      drawMarks();
      drawn();
    },
    /** Starts to draw a shape corner by corner, or stops. */
    drawShape: (isDrawing) => { setCorners(isDrawing ? [] : null); if (isDrawing) element.focus({ preventScroll: true }); },
    closeShape,
    undoCorner: () => setCorners(corners.slice(0, -1)),
    /** Outlines and names of the areas to choose from, `[{ name, label, cells, middle }]`. None ends the choice. */
    offerAreas: (next) => { offered = next; pointedArea = ""; drawMarks(); drawn(); },
    pointArea: (name) => { if (name !== pointedArea) { pointedArea = name; drawMarks(); } },
    closeLabel,
    degreesPerPixel: () => view.getResolution(),
    /** Moves to a position, "longitude,latitude,zoom", or to a box. */
    moveTo,
    /** The resolution and the box of the map at a position or a box, to load its pictures before it moves there. */
    placeOf,
    /** Reads the coast for a map that is zoomed in. */
    loadCoast: async () => {
      lands.detailed ||= landOf((await import("./vendor/land-detailed.js")).default);
      chooseCoast();
    },
  };
}
