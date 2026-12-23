// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// One map with a swipe between two pictures, or two maps beside each other that move together.
// The land is the same filled shape above all pictures, from the first one on. The world repeats across the 180 degree line.
// A picture is `{ name, load, images, empty, points, message }`, and its boxes never cross that line:
// - `empty` fills the part of the world without images, a colour or `empty(context, ratio, left, top)`, which makes a pattern.
// - `images(degreesPerPixel, box)` returns `[{ image, box, isSmooth }]`, ready to be drawn. Nothing is computed while the map moves.
// - `load(degreesPerPixel, box)` reads what these images need.
// - `points(degreesPerPixel)` is null, or `{ longitude, latitude, order, colorOf, width, spacing, ring, diamonds, isOnColors }`: `colorOf(index)`
//   is the colour of a point, `ring` the one around it, `width` and `spacing` are in pixels. Points closer than
//   `spacing` hide each other: the first one in the `order` is drawn, and lies above the others.
//   The first `diamonds` points have that shape.
//   Those which lie on a map of colours keep their ring when they are small.
//   Where there are few points on the screen, they are drawn larger.
// - `message` stands in the middle of the picture when it has nothing to show.

import { readLand } from "./land.js";
import {
  Feature, Layer, Map as OceanMap, MultiLineString, Stroke, Style, VectorLayer, VectorSource, View, defaultInteractions,
} from "./vendor/openlayers.js";
import { pointsAt } from "./scales.js";
import { LARGEST_CORNERS, WORLD, areaAt, boxAround, cornersOf, edgesOf, rowsOf } from "./variables.js";

const LARGEST_GRID = 4e6;
const REQUEST_MILLISECONDS = 100;
const ZOOM_MILLISECONDS = 200;
// How far the wheel turns for one step of the zoom, on a touch pad with two fingers apart too. The unit of a wheel is pixels or lines.
const [WHEEL_PIXELS, PINCH_PIXELS, LINE_PIXELS] = [300, 100, 40];
const SWIPE_STEP = 0.02;
// Pixels from the line to the box of a model, and from there to the side of the map or to another box.
const [BOX_GAP, BOX_MARGIN] = [10, 8];
const DIAMOND_SIZE = 1.35;
// The width of a point when the screen holds fewer points than this.
const LARGE_POINTS = [[150, 16], [600, 12]];
const CLOSE_PIXELS = 10;
// How near the pointer has to be to an observation.
const NEAR_PIXELS = 11;
// The least width and height of the place where an area can be chosen, for a finger.
const AREA_PIXELS = 44;
const [NAME_PIXELS, NAME_LINE] = [12, 16];
// More than the colours of a scale.
const STAMP_COLUMNS = 300;
const [LABEL_ASIDE, LABEL_BELOW, LABEL_MARGIN] = [14, 10, 8];
// Degrees per pixel at which the map is large enough to be moved on any screen.
const ROOM_RESOLUTION = 0.17;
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

// The parts of the world in a box that can cross the 180 degree line: `{ shift, box }`, `shift` degrees west of where they are drawn.
function worldsIn([west, south, east, north]) {
  const [first, last] = [west, east].map((longitude) => Math.floor((longitude + 180) / 360));
  return Array.from({ length: last - first + 1 }, (_, index) => 360 * (first + index))
    .map((shift) => ({ shift, box: [Math.max(-180, west - shift), south, Math.min(180, east - shift), north] }))
    .filter(({ box }) => box[2] > box[0]);
}

const inWorld = ([longitude, latitude]) => [longitude - 360 * Math.floor((longitude + 180) / 360), latitude];

const LIT_COLOR = "#ffffff59";

// The first point of each square of the world. The choice is kept, and does not change when the map moves.
const selections = new WeakMap();
function onePerSquare(points, degreesPerPixel) {
  const { longitude, latitude, spacing, order = longitude } = points;
  const degrees = 2 ** (Math.floor(2 * Math.log2(spacing * degreesPerPixel)) / 2);
  const [columns, rows] = [Math.ceil(360 / degrees) + 1, Math.ceil(180 / degrees) + 1];
  if (columns * rows > LARGEST_GRID) return points.order || null;
  if (!selections.has(order)) selections.set(order, new Map());
  const ofPoints = selections.get(order);
  if (!ofPoints.has(degrees)) {
    const isTaken = new Uint8Array(columns * rows);
    const chosen = [];
    for (const index of points.order || longitude.keys()) {
      const square = Math.floor((latitude[index] + 90) / degrees) * columns + Math.floor((longitude[index] + 180) / degrees);
      if (!isTaken[square]) { isTaken[square] = 1; chosen.push(index); }
    }
    ofPoints.set(degrees, chosen);
  }
  return ofPoints.get(degrees);
}

// The points on the screen and around it, and about how many are on the screen. They are kept until the map has moved by half its size.
const nearby = new WeakMap();
function pointsNear({ longitude, latitude }, indices, { shift, west, north, width, height, degrees }) {
  const [wide, high] = [width * degrees, height * degrees];
  const [east, south] = [west + wide, north - high];
  if (!nearby.has(longitude)) nearby.set(longitude, new Map());
  const kept = nearby.get(longitude).get(shift);
  if (kept?.indices === indices && kept.wide < 3 * wide && kept.west <= west && kept.east >= east && kept.south <= south && kept.north >= north) return kept;
  const near = { west: west - wide / 2, east: east + wide / 2, south: south - high / 2, north: north + high / 2 };
  const chosen = [];
  for (const index of indices || longitude.keys()) {
    if (longitude[index] >= near.west && longitude[index] <= near.east && latitude[index] >= near.south && latitude[index] <= near.north) chosen.push(index);
  }
  const inWorld = (box) => (Math.min(box.east, 180) - Math.max(box.west, -180)) * (Math.min(box.north, 90) - Math.max(box.south, -90));
  const onScreen = chosen.length * (inWorld({ west, east, south, north }) / inWorld(near));
  nearby.get(longitude).set(shift, { ...near, wide, indices, chosen, onScreen });
  return nearby.get(longitude).get(shift);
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
    radius, rim, canvas,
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
function stampsOf(radius, side, rim, ring) {
  if (stamps?.radius !== radius || stamps.rim !== rim) stamps = createStamps(radius, side, rim, ring);
  return stamps;
}

// All stamps are painted before the first copy: a browser copies the whole canvas of the stamps when it changes in between.
function drawPoints(context, frames, points, [first, last]) {
  const [{ height, north, degrees, ratio }] = frames;
  const { longitude, latitude, colorOf } = points;
  const { size, hasRing } = pointsAt(ratio * degrees);
  const indices = onePerSquare(points, ratio * degrees);
  const near = frames.map((frame) => pointsNear(points, indices, frame));
  const onScreen = near.reduce((sum, part) => sum + part.onScreen, 0);
  const pointWidth = points.isTrack ? points.width : Math.max(points.width, (LARGE_POINTS.find(([count]) => onScreen < count) || [0, 0])[1]);
  const radius = (Math.round(size * pointWidth) * ratio) / 2;
  const side = 2 * Math.ceil(DIAMOND_SIZE * (radius + 1.5 * ratio)) + 2;
  const places = [];
  const colors = stampsOf(radius, side, hasRing || points.isOnColors ? ratio : 0, points.ring);
  near.forEach(({ chosen }, part) => {
    for (const index of chosen) {
      const x = Math.round((longitude[index] - frames[part].west) / degrees - side / 2);
      const y = Math.round((north - latitude[index]) / degrees - side / 2);
      const color = x > first - side && y > -side && x < last && y < height ? colorOf(index) : 0;
      if (color) places.push(colors.columnOf(color), index < points.diamonds ? side : 0, x, y);
    }
  });
  for (let place = places.length - 4; place >= 0; place -= 4) {
    context.drawImage(colors.canvas, places[place], places[place + 1], side, side, places[place + 2], places[place + 3], side, side);
  }
}

function drawImages(context, { width, height, west, north, degrees, ratio }, images, empty) {
  if (images.length && empty) {
    const corner = [(-180 - west) / degrees, (north - 90) / degrees].map(Math.round);
    context.fillStyle = typeof empty === "string" ? empty : empty(context, ratio, ...corner);
    context.fillRect(...corner, Math.round(360 / degrees), Math.round(180 / degrees));
  }
  images.forEach(({ image, box, isSmooth = false }) => {
    context.imageSmoothingEnabled = isSmooth;
    const [left, right] = [box[0], box[2]].map((longitude) => Math.round((longitude - west) / degrees));
    const [top, bottom] = [box[3], box[1]].map((latitude) => Math.round((north - latitude) / degrees));
    if (left < width && right > 0 && bottom > 0 && top < height) context.drawImage(image, left, top, right - left, bottom - top);
  });
}

function drawLines(context, { west, north, degrees, ratio }, lines, color) {
  Object.assign(context, { strokeStyle: color, lineWidth: 1.2 * ratio });
  context.beginPath();
  lines.forEach((line) => line.forEach(([longitude, latitude], index) => {
    context[index ? "lineTo" : "moveTo"](Math.round((longitude - west) / degrees), Math.round((north - latitude) / degrees));
  }));
  context.stroke();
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

// The lines of the areas, and that of the area `lit` under the pointer. The others are under a veil when one has to be chosen.
function drawAreas(context, frame, areas, lit, { ink, halo, veil }) {
  const { west, north, degrees, ratio } = frame;
  const trace = (lines) => {
    context.beginPath();
    lines.forEach((line) => line.forEach(([longitude, latitude], index) => {
      context[index ? "lineTo" : "moveTo"](Math.round((longitude - west) / degrees), Math.round((north - latitude) / degrees));
    }));
  };
  const stroke = (lines, width) => {
    trace(lines);
    [[halo, width + 2], [ink, width]].forEach(([strokeStyle, wide]) => { Object.assign(context, { strokeStyle, lineWidth: wide * ratio }); context.stroke(); });
  };
  if (areas.length) drawVeil(context, frame, { color: veil, rings: lit?.rings || [] });
  stroke(areas.flatMap(({ lines }) => lines), 0.75);
  if (!lit) return;
  if (!areas.length) { trace(lit.rings); context.fillStyle = LIT_COLOR; context.fill(); }
  stroke(lit.lines, 2);
}

// The names of the areas, each on the nearest line with room to its middle.
function drawNames(context, frames, areas, { ink, halo }, font) {
  const [{ width, height, north, degrees, ratio }] = frames;
  const high = NAME_LINE * ratio;
  Object.assign(context, { font: `600 ${NAME_PIXELS * ratio}px ${font}`, textAlign: "center", textBaseline: "middle", lineJoin: "round", lineWidth: 3 * ratio, strokeStyle: halo, fillStyle: ink });
  const taken = [];
  areas.forEach(({ label, middle }) => {
    const half = context.measureText(label).width / 2 + 3 * ratio;
    const places = frames.map(({ west }) => (middle[0] - west) / degrees);
    const x = Math.max(half, Math.min(width - half, places.find((one) => one > 0 && one < width) ?? places[0]));
    const y = [0, 1, -1, 2, -2, 3, -3].map((lines) => (north - middle[1]) / degrees + lines * high)
      .find((one) => one > high && one < height - high && taken.every((other) => Math.abs(other.x - x) >= half + other.half || Math.abs(other.y - one) >= high));
    if (y === undefined) return;
    taken.push({ x, y, half });
    context.strokeText(label, x, y);
    context.fillText(label, x, y);
  });
}

// A layer with a canvas. `paint(context, frames, resolution)` draws the parts of the world on the screen, one `frame` for each.
function createCanvasLayer(paint) {
  // OpenLayers draws the next layers into a canvas that it gets, so it gets an element around this one.
  const container = Object.assign(document.createElement("div"), { className: "picture" });
  const canvas = container.appendChild(document.createElement("canvas"));
  let frame = null;
  const draw = () => {
    if (!frame) return;
    const { width, height, west, north, degrees, ratio } = frame;
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, width, height);
    const worlds = worldsIn([west, north - height * degrees, west + width * degrees, north]);
    paint(context, worlds.map(({ shift, box }) => ({ ...frame, shift, box, west: west - shift })), degrees * ratio);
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

function lineOf(coordinates, color, width) {
  const feature = new Feature(new MultiLineString(coordinates));
  feature.setStyle(new Style({ stroke: new Stroke({ color, width }) }));
  return feature;
}

// One map in `element`. Maps with the same `view` move together: the browser draws all of them in the same picture.
// `sides()` gives the pictures with their part of the width, `[{ picture, from, to }]`, `drawLand(context, frame)` draws the land, and
// `choice()` tells which areas have their lines and names, `{ areas, lit, colors }`, and whether they hide the points.
function createPane(element, view, marks, sides, drawLand, veil, choice) {
  const onEachSide = (context, { width, height }, paint) => sides().forEach(({ picture, from, to }) => {
    const limits = [from, to].map((share) => Math.round(share * width));
    context.save();
    context.beginPath();
    context.rect(limits[0], 0, limits[1] - limits[0], height);
    context.clip();
    paint(picture, limits);
    context.restore();
  });
  const { layer, draw } = createCanvasLayer((context, frames, resolution) => {
    const { areas, lit, colors } = choice();
    onEachSide(context, frames[0], (picture) => {
      if (picture.images) frames.forEach((frame) => drawImages(context, frame, picture.images(resolution, frame.box), picture.empty));
      if (picture.lines) frames.forEach((frame) => drawLines(context, frame, picture.lines, colors.ink));
    });
    if (areas.length || lit) frames.forEach((frame) => drawAreas(context, frame, areas, lit, colors));
    frames.forEach((frame) => drawLand(context, frame));
    onEachSide(context, frames[0], (picture, limits) => {
      const points = !areas.length && picture.points?.(resolution);
      if (points) drawPoints(context, frames, points, limits);
    });
    if (veil()) frames.forEach((frame) => drawVeil(context, frame, veil()));
    if (areas.length || lit) drawNames(context, frames, areas.length ? areas : [lit], colors, getComputedStyle(element).fontFamily);
  });
  const map = new OceanMap({
    target: element, view, layers: [layer, new VectorLayer({ source: marks, className: "lines" })],
    controls: [],
    interactions: defaultInteractions({ keyboard: false, altShiftDragRotate: false, pinchRotate: false, mouseWheelZoom: false }),
  });
  return { element, map, layer, draw };
}

// The pixels of the world at zoom 0 of OpenLayers.
const WORLD_PIXELS = 256;
// South of it there is no sea.
const ICE_SOUTH = -78;
const STACKING_GAIN = 1.4;
// The closest look at a picture that does not name one.
const CLOSEST_ZOOM = 9;
// Where the middle of the maps can be. They go on around the world.
const ROOM = [-Infinity, -86, Infinity, 86];

/**
 * Creates the maps in `element`, which holds the `handle` of the swipe, two `.map` elements, and two `labels`,
 * one that follows the pointer and one with the details of an observation, after a click on it. A click on an observation or on one
 * of the `areas`, `[{ name, label, boxes, cells }]`, is the only one with an effect. The `boxes` of the two models follow the line, below its `neighbours`
 * when there is no room between them. `handlers` has `onLabel(longitude, latitude, isObservation, isDetail)`, the content of a label,
 * a text or an element, `onArea(name)`, when an area is chosen,
 * `onMove(position)` with "" for a fitted box and null while an area is chosen or drawn, `onWait(isWaiting)`, `onError(error)`, `keyStep(degreesPerPixel)`, the degrees of one arrow key, `margins(size, isWorld)`,
 * the pixels to leave free around a box in a map, `onCorners(corners, isFull)` while a shape is drawn, and `onShape(corners)` when it is closed.
 */
export function createMap({ element, handle, labels, boxes, neighbours, areas }, handlers) {
  // The whole world is the smallest map.
  const smallestZoom = ([width, height]) => Math.log2(360 / WORLD_PIXELS / Math.max(360 / width, 180 / height));
  const newView = (size) => new View({ projection: "EPSG:4326", center: [0, 0], extent: ROOM, constrainOnlyCenter: true, zoom: 1, maxZoom: CLOSEST_ZOOM, minZoom: smallestZoom(size) });
  const wholeSize = () => [element.clientWidth, element.clientHeight];
  const view = newView(wholeSize());
  let pictures = [];
  let swipe = 0.5;
  let isSwipeMoved = false;
  let area = {};
  // The corners of the shape that is being drawn.
  let corners = null;
  // The colours of the lines and names, `{ ink, halo, veil }`.
  let inks = {};
  let fitted = null;
  let waiting = 0;
  // What the pointer, a key or a finger reads: `{ position, by }`, `by` "mouse", "key" or "touch". It is on an observation, on an area or on plain sea.
  let pointed = null;
  let isOnObservation = false;
  let lit = null;
  // Whether an area has to be chosen, and where the maps were before.
  let isChoosing = false;
  let before = null;
  const choices = areas.map((one) => {
    const [west, south, east, north] = boxAround(one.boxes);
    return { ...one, lines: edgesOf(one), rings: rowsOf(one.cells).map((row) => { const ring = cornersOf(row); return [...ring, ring[0]]; }), middle: inWorld([(west + east) / 2, (south + north) / 2]) };
  }).sort((one, other) => one.cells.length - other.cells.length);
  // Positions of the label of what is read and of that with the details.
  const places = [null, null];
  const contents = ["", ""];
  const sizes = labels.map(() => [0, 0]);

  let land = null;
  let landColors = {};
  // Whether the two pictures have a map each, and the box of the chosen area.
  let isPair = false;
  let framed = WORLD;
  // The map of each label.
  const owners = [0, 0];

  const isSwipe = () => pictures.length === 2 && !isPair;
  const sidesOf = (pane) => {
    if (isSwipe()) return pane ? [] : [{ picture: pictures[0], from: 0, to: swipe }, { picture: pictures[1], from: swipe, to: 1 }];
    return pictures.slice(pane, pane + 1).map((picture) => ({ picture, from: 0, to: 1 }));
  };
  const empties = [0, 1].map(() => Object.assign(document.createElement("div"), { className: "empty" }));
  const markSource = new VectorSource();
  const panes = [...element.querySelectorAll(".map")]
    .map((one, index) => createPane(one, view, markSource, () => sidesOf(index), (...frame) => land?.(...frame, landColors), () => (corners || isChoosing ? null : area.veil),
      () => ({ areas: isChoosing ? choices : [], lit, colors: inks })));
  const [{ map }] = panes;
  const shownPanes = () => panes.slice(0, isPair ? 2 : 1);
  const loadLand = async () => {
    if (land) return;
    land = readLand((await import("./vendor/land.js")).default);
    shownPanes().forEach(({ draw }) => draw());
  };
  const visibleBox = () => view.calculateExtent(map.getSize());
  const inEachWorld = (box) => worldsIn(box).map((world) => world.box);
  // The observation near a position, among those that are drawn.
  const observationAt = (position, pixels) => {
    const resolution = view.getResolution();
    const points = pictures[0]?.points?.(resolution);
    if (!points) return null;
    const [longitude, latitude] = inWorld(position);
    const distanceTo = (index) => Math.hypot(points.longitude[index] - longitude, points.latitude[index] - latitude);
    let [nearest, smallest] = [-1, pixels * resolution];
    for (const index of onePerSquare(points, resolution) || points.longitude.keys()) {
      if (distanceTo(index) < smallest) [nearest, smallest] = [index, distanceTo(index)];
    }
    return nearest < 0 ? null : [points.longitude[nearest] + position[0] - longitude, points.latitude[nearest]];
  };
  // A square of 5 degrees with a value has a detail, like an observation.
  const isOnSquare = () => !isChoosing && !corners && Boolean(pointed) && pictures.some(({ hasCell }) => hasCell && hasCell(...inWorld(pointed.position)));
  // Finds what is under the pointer: an observation wins over an area.
  const read = () => {
    const observation = pointed && !isChoosing && !corners ? observationAt(pointed.position, NEAR_PIXELS) : null;
    isOnObservation = Boolean(observation);
    places[0] = observation || pointed?.position || null;
    const isKept = isChoosing && pointed?.by !== "mouse" && pointed?.by !== "touch";
    const under = isChoosing && pointed ? areaAt(choices, inWorld(pointed.position), AREA_PIXELS * view.getResolution()) : null;
    const next = isKept ? lit : under;
    if (next !== lit) { lit = next; shownPanes().forEach(({ draw }) => draw()); }
    labels[0].classList.toggle("marked", pointed?.by === "key" && !isChoosing);
    labels[0].classList.toggle("observed", isOnObservation);
    panes.forEach((pane) => pane.element.classList.toggle("active", isOnObservation || isOnSquare() || Boolean(lit)));
  };
  // A finger gets a button for what a click does.
  const choiceText = () => (lit && { touch: `<button type="button" value="${lit.name}">Go to ${lit.label}</button>`, key: `<small>${lit.label}</small>` }[pointed.by]) || "";
  const readText = () => {
    if (corners) return pointed.by === "key" ? "Space sets a corner, Enter closes the shape" : "";
    return `${isChoosing ? "" : handlers.onLabel(...inWorld(places[0]), isOnObservation, false)}${choiceText()}`;
  };
  const writeLabels = () => labels.forEach((label, index) => {
    const content = places[index] ? (index ? handlers.onLabel(...inWorld(places[1]), true, true) : readText()) : "";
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
  // The boxes over the maps, `[left, top, right, bottom]`, measured when a label needs them after they have moved.
  let covers = null;
  const coversNow = () => {
    const { left, top } = element.getBoundingClientRect();
    return [...boxes, ...neighbours].map((box) => box.getBoundingClientRect()).map((box) => [box.left - left, box.top - top, box.right - left, box.bottom - top]);
  };
  // Beside the position when there is room, else below or above it, so that a label never covers its own place, and not over another box if it can.
  const labelCorner = ([x, y], [wide, tall], [width, height]) => {
    const inside = (value, length, whole) => Math.max(LABEL_MARGIN, Math.min(value, whole - length - LABEL_MARGIN));
    const [left, top] = [inside(x - wide / 2, wide, width), inside(y + LABEL_BELOW, tall, height)];
    covers ||= coversNow();
    const isFree = ([west, north]) => covers.every((box) => west >= box[2] || west + wide <= box[0] || north >= box[3] || north + tall <= box[1]);
    const heights = [top, ...covers.map((box) => box[1] - tall - LABEL_MARGIN).filter((height) => height < top)];
    const spots = [...heights.flatMap((height) => [[x + LABEL_ASIDE, height], [x - LABEL_ASIDE - wide, height]]), [left, y + LABEL_ASIDE], [left, y - LABEL_ASIDE - tall]]
      .filter((spot) => spot.every((value, axis) => value >= LABEL_MARGIN && value + [wide, tall][axis] + LABEL_MARGIN <= [width, height][axis]));
    return spots.find(isFree) || spots[0] || null;
  };
  // The second map is below the first one in a high window, and when that makes the chosen area much larger.
  const isStackedFor = ([west, south, east, north]) => {
    const [width, height] = wholeSize();
    const degreesIn = (across, down) => Math.max((east - west) / across, (north - south) / down);
    return width < height || degreesIn(width / 2, height) > STACKING_GAIN * degreesIn(width, height / 2);
  };
  const sizeFor = (isForPair, box) => {
    const [width, height] = wholeSize();
    if (!isForPair) return [width, height];
    return isStackedFor(box) ? [width, height / 2] : [width / 2, height];
  };
  // The box that the layout of the maps has to suit.
  const suited = () => (before ? WORLD : framed);
  const isStacked = () => element.classList.contains("stacked");
  const arrange = () => {
    element.classList.toggle("stacked", isPair && isStackedFor(suited()));
    panes[1].element.hidden = !isPair;
    view.setMinZoom(smallestZoom(sizeFor(isPair, suited())));
    panes.forEach((pane) => pane.map.updateSize());
  };
  new ResizeObserver(arrange).observe(element);
  // From the corner of all maps to that of one of them.
  const cornerOf = (pane) => [panes[pane].element.offsetLeft, panes[pane].element.offsetTop];
  const pixelOf = (index) => map.getPixelFromCoordinate(places[index])?.map((value, axis) => value + cornerOf(owners[index])[axis]);
  // On a small screen the map moves away from under a large label that stays.
  const makeRoom = () => {
    const [size, pixel] = [map.getSize(), pixelOf(1)];
    if (!pixel || labelCorner(pixel, sizes[1], wholeSize())) return;
    const [longitude, latitude] = places[1];
    const resolution = Math.min(view.getResolution(), ROOM_RESOLUTION);
    const fromMiddle = Math.max(0, sizes[1][1] + LABEL_ASIDE + 2 * LABEL_MARGIN - size[1] / 2) * (latitude < 0 ? -1 : 1);
    view.animate({ center: [longitude, latitude - fromMiddle * resolution], resolution, duration: ZOOM_MILLISECONDS });
  };
  // Labels and handle are elements over the maps, so that they move without a new picture. The twin of a mark is at the same place of the other map.
  const place = () => {
    labels.forEach((label, index) => {
      const pixel = places[index] && !label.hidden && pixelOf(index);
      if (!pixel) return;
      const [mine, other] = [owners[index], 1 - owners[index]].map(cornerOf);
      const isInside = map.getSize().every((length, axis) => pixel[axis] >= mine[axis] && pixel[axis] <= mine[axis] + length);
      label.style.visibility = isInside ? "" : "hidden";
      label.style.transform = `translate(${pixel[0]}px, ${pixel[1]}px)`;
      const twin = label.querySelector(".twin");
      twin.hidden = !isPair;
      twin.style.transform = `translate(${other[0] - mine[0]}px, ${other[1] - mine[1]}px)`;
      const [left, top] = labelCorner(pixel, sizes[index], wholeSize()) || [LABEL_MARGIN, LABEL_MARGIN];
      label.lastElementChild.style.transform = `translate(${left - pixel[0]}px, ${top - pixel[1]}px)`;
    });
  };
  const sizeObserver = new ResizeObserver(() => {
    labels.forEach(({ lastElementChild }, index) => { sizes[index] = [lastElementChild.offsetWidth, lastElementChild.offsetHeight]; });
    place();
  });
  labels.forEach(({ lastElementChild }) => sizeObserver.observe(lastElementChild));
  const refreshLabels = oncePerPicture(() => { read(); writeLabels(); place(); });
  // The maps draw once for each picture, also when they move at the same time.
  const drawn = () => { shownPanes().forEach((pane) => pane.layer.changed()); refreshLabels(); };

  // Reads the files of the pictures for a place, or for the part of the world on the screen, "coarse" for a first sight of them, "first" for that without the points, "ahead" for later, "glance" for a first sight for later.
  const load = async (wanted, purpose = "", { resolution, boxes } = { resolution: view.getResolution(), boxes: inEachWorld(visibleBox()) }) => {
    const isAhead = ["ahead", "glance"].includes(purpose);
    const isFirst = purpose === "first";
    const isCoarse = isFirst || ["coarse", "glance"].includes(purpose);
    if (!isAhead) { waiting += 1; handlers.onWait(true); }
    try {
      await Promise.all([loadLand(),
        ...wanted.flatMap((picture) => boxes.map((box) => picture.load?.(resolution, box, isAhead ? () => {} : drawn, isCoarse, isFirst)))]);
    } finally {
      if (!isAhead) { waiting -= 1; if (!waiting) handlers.onWait(false); }
    }
  };
  let timer = 0;
  const loadSoon = () => {
    if (timer) return;
    timer = setTimeout(() => { timer = 0; load(pictures).then(drawn, handlers.onError); }, REQUEST_MILLISECONDS);
  };
  // A map that is drawn again at the same place needs no other files.
  let loadedPlace = "";
  const loadMoved = () => {
    const place = [...view.getCenter(), view.getResolution(), ...map.getSize()].join();
    if (place === loadedPlace) return;
    loadedPlace = place;
    loadSoon();
  };

  // A shape stays in one world: its corners are at the place nearest to the first one, and not over the edge.
  const besideCorners = ([longitude, latitude]) => {
    const [[first] = inWorld([longitude])] = corners;
    return [longitude - 360 * Math.round((longitude - first) / 360), latitude].map((value, axis) => Math.max(-180 / (axis + 1), Math.min(180 / (axis + 1), value)));
  };
  // The lines of the shape that is drawn, up to the pointer, with a small square on each corner.
  const drawnLines = () => {
    const reach = 4 * view.getResolution();
    const squares = corners.map(([x, y]) => { const ring = cornersOf([x - reach, y - reach, x + reach, y + reach]); return [...ring, ring[0]]; });
    return [[...corners, ...(places[0] ? [besideCorners(places[0])] : [])], ...squares].filter((line) => line.length > 1);
  };
  const drawMarks = () => {
    const shape = corners ? drawnLines() : (!isChoosing && area.lines) || [];
    markSource.clear();
    markSource.addFeatures([lineOf(shape, inks.halo, 2.6), lineOf(shape, inks.ink, 1)]);
    refreshLabels();
  };

  // The boxes of the models are on both sides of the line. A box without room on its side is hidden, it would only stand on the other model.
  let measured = { widths: [0, 0], free: [0, 0] };
  const placeBoxes = () => {
    covers = null;
    const width = element.clientWidth;
    const line = (isSwipe() ? swipe : 0.5) * width;
    const spans = measured.widths.map((wide, index) => (index ? [line + BOX_GAP, line + BOX_GAP + wide] : [line - BOX_GAP - wide, line - BOX_GAP]));
    const hasRoom = spans.map(([left, right]) => left >= 0 && right <= width);
    if (isPair && isStacked()) {
      boxes.forEach((box, index) => {
        box.classList.add("low");
        const gap = box.offsetWidth < width ? BOX_GAP : 0;
        // The second box stays below the first one, which is high when the text is large.
        const top = Math.max(index && boxes[0].offsetHeight + gap, cornerOf(index)[1] + element.offsetTop + gap - box.offsetTop);
        Object.assign(box.style, { visibility: "", transform: `translate(${gap}px, ${top}px)` });
      });
      return;
    }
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
    empties.forEach(({ style }, index) => {
      const { from, to } = sidesOf(isPair ? index : 0)[isPair ? 0 : index] || { from: 0, to: 0 };
      Object.assign(style, { left: `${100 * from}%`, width: `${100 * (to - from)}%` });
    });
    if (isSwipe()) panes[0].draw();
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
  const point = (position, by = "mouse", pane = 0) => {
    pointed = position && Math.abs(position[1]) <= 90 ? { position, by } : null;
    owners[0] = pane;
    if (corners) drawMarksSoon();
    refreshLabels();
  };
  const setCard = (position, pane = 0) => {
    [places[1], owners[1]] = [position, pane];
    refreshLabels();
    handlers.onCard(position ? [...inWorld(position).map((value) => Number(value.toFixed(6))), pane].join(",") : "");
  };
  // The card can be named by an address, and stands in the world that is on the screen.
  const openCard = (card) => {
    const [longitude, latitude, pane] = card.split(",").map(Number);
    setCard(card ? [longitude + 360 * Math.round((view.getCenter()[0] - longitude) / 360), latitude] : null, pane);
  };
  const openPointed = () => {
    const isOnCard = isOnObservation || isOnSquare();
    setCard(isOnCard ? places[0] : null, owners[0]);
    if (isOnCard) pointed = null;
  };
  labels[0].addEventListener("click", ({ target }) => { if (target.value) handlers.onArea(target.value); });
  labels[1].addEventListener("click", ({ target }) => {
    if (!target.matches("button")) return;
    setCard(null);
    panes[0].element.focus({ preventScroll: true });
    if (target.value) handlers.onForecasts(target.value);
  });
  const setCorners = (next) => {
    corners = next;
    setCard(null);
    drawMarks();
    drawn();
    if (corners) handlers.onCorners(corners, corners.length === LARGEST_CORNERS);
  };
  const closeShape = () => {
    if (corners.length < 3) return;
    const shape = corners;
    setCorners(null);
    handlers.onShape(shape);
  };
  const isAt = (corner, coordinate) => corner && Math.hypot(corner[0] - coordinate[0], corner[1] - coordinate[1]) < CLOSE_PIXELS * view.getResolution();
  // The first corner closes the shape. The second click of a double click is no corner of its own.
  const addCorner = (clicked) => {
    const coordinate = besideCorners(clicked);
    if (corners.length > 2 && isAt(corners[0], coordinate)) closeShape();
    else if (corners.length < LARGEST_CORNERS && !isAt(corners.at(-1), coordinate)) {
      setCorners([...corners, coordinate.map((value) => Number(value.toFixed(2)))]);
    }
  };
  const positionText = () => [...inWorld(view.getCenter()), view.getZoom()].map((value) => value.toFixed(4)).join(",");
  const here = () => fitted?.box || positionText();
  const aim = (ofView, [west, south, east, north], size = map.getSize()) => {
    const isRound = east - west === 360;
    const padding = handlers.margins(size, isRound).map((margin, side) => (side % 2 && isRound ? 0 : margin));
    ofView.fit([west, isRound && north === 90 ? Math.max(south, ICE_SOUTH) : south, east, north], { size, maxZoom: 7, padding });
  };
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
    [before, isChoosing, corners, pointed, lit] = [null, false, null, null, null];
    arrange();
    drawMarks();
    if (!isPosition(target)) { zoomTo(target); return; }
    fitted = null;
    goTo(view, target);
  };
  const placeOf = (target, isForPair, box = framed) => {
    const size = sizeFor(isForPair, box);
    const there = newView(size);
    there.setViewportSize(size);
    if (!target) there.setProperties({ center: view.getCenter(), resolution: view.getResolution() });
    else (isPosition(target) ? goTo : aim)(there, target, size);
    return { resolution: there.getResolution(), boxes: inEachWorld(there.calculateExtent(size)) };
  };
  // Steps that come fast add up. The first picture already moves.
  let aimedZoom = 0;
  const zoomBy = (step, anchor) => {
    const next = (view.getAnimating() && aimedZoom ? aimedZoom : view.getZoom()) + step;
    aimedZoom = Math.max(view.getMinZoom(), Math.min(view.getMaxZoom(), next));
    view.cancelAnimations();
    view.animate({ zoom: aimedZoom, anchor, duration: ZOOM_MILLISECONDS, easing: (share) => 1 - (1 - share) ** 3 }, (isDone) => { if (isDone) aimedZoom = 0; });
  };
  // The wheel of OpenLayers waits before it moves the map.
  const turnWheel = (event, pane) => {
    event.preventDefault();
    const step = (-event.deltaY * (event.deltaMode ? LINE_PIXELS : 1)) / (event.ctrlKey ? PINCH_PIXELS : WHEEL_PIXELS);
    zoomBy(Math.max(-1, Math.min(1, step)), pane.map.getEventCoordinate(event));
  };

  const pressKey = (event, pane) => {
    const zoomStep = { "+": 1, "=": 1, "-": -1 }[event.key];
    if (ARROWS[event.key] && isChoosing) {
      const step = ARROWS[event.key][0] - ARROWS[event.key][1];
      lit = choices.at((choices.indexOf(lit) + step) % choices.length);
      point(lit.middle, "key", pane);
      drawn();
    } else if (ARROWS[event.key]) {
      const start = pointed?.position || places[1] || view.getCenter();
      const degrees = handlers.keyStep(view.getResolution());
      const moved = ARROWS[event.key].map((direction, axis) => start[axis] + direction * degrees);
      const position = [moved[0], Math.max(-89.99, Math.min(89.99, moved[1]))];
      point(position, "key", pane);
      const [west, south, east, north] = visibleBox();
      if (position[0] < west || position[0] > east || position[1] < south || position[1] > north) view.setCenter(position);
    } else if (corners && event.key === " ") addCorner(pointed?.position || view.getCenter());
    else if (corners && event.key === "Backspace") setCorners(corners.slice(0, -1));
    else if (corners && event.key === "Enter") closeShape();
    else if (event.key === "Enter" && pointed && !lit) openPointed();
    else if (event.key === "Enter" && lit) handlers.onArea(lit.name);
    else if (zoomStep) zoomBy(zoomStep);
    else return;
    event.preventDefault();
  };

  panes.forEach((pane, index) => {
    pane.map.on("pointermove", ({ dragging, coordinate, originalEvent }) => {
      if (dragging || originalEvent.pointerType === "touch") { if (pointed) point(null); return; }
      point(coordinate, "mouse", index);
    });
    pane.map.on("click", ({ coordinate, originalEvent }) => {
      if (corners) { addCorner(coordinate); return; }
      const by = originalEvent.pointerType === "touch" ? "touch" : "mouse";
      point(coordinate, by, index);
      read();
      openPointed();
      if (!places[1] && lit && by === "mouse") handlers.onArea(lit.name);
    });
    pane.map.on("dblclick", () => { if (corners) closeShape(); return !corners; });
    pane.element.addEventListener("pointerleave", ({ pointerType }) => { if (pointerType !== "touch") point(null); });
    pane.element.addEventListener("wheel", (event) => turnWheel(event, pane), { passive: false });
    pane.element.addEventListener("keydown", (event) => { if (event.target === pane.element) pressKey(event, index); });
  });
  map.on("change:size", () => { if (fitted && map.getSize()?.[0]) zoomTo(fitted.box); setSwipe(swipe); });
  map.on("moveend", () => {
    if (fitted?.position !== positionText()) fitted = null;
    handlers.onMove(before ? null : fitted ? "" : positionText());
  });
  map.on("postrender", () => { place(); loadMoved(); });

  return {
    load,
    /** Shows one or two pictures at once, `isForPair` when each has its own map, in a layout for the `box` of the chosen area. */
    show: (next, { land: landColor, coast, ...lines }, isForPair = false, box = WORLD) => {
      pictures = next;
      [isPair, framed] = [isForPair, box];
      arrange();
      empties.forEach((empty, index) => { empty.textContent = next[index]?.message || ""; panes[isPair ? index : 0].element.append(empty); });
      inks = lines;
      handle.hidden = !isSwipe();
      if (isSwipe()) handle.setAttribute("aria-label", `Swipe: ${next[0].name} on the left, ${next[1].name} on the right`);
      landColors = { land: landColor, coast };
      drawn();
      setSwipe(swipe);
      loadSoon();
    },
    /**
     * The chosen area, `{ cells, outlines, veil }`, with a line around it. `veil` is the colour over the rest of the world, if any.
     */
    showArea: ({ veil, ...next }) => {
      const rings = next.outlines || rowsOf(next.cells).map(cornersOf);
      area = { lines: edgesOf(next), veil: veil && { color: veil, rings } };
      drawMarks();
      drawn();
    },
    /** Shows the world with the lines and the names of the areas, and that of `name` lit, until `moveTo` or `goBack`. */
    chooseArea: (name) => {
      before = here();
      [isChoosing, pointed, lit] = [true, null, choices.find((one) => one.name === name) || null];
      setCard(null);
      arrange();
      zoomTo(WORLD);
      drawMarks();
      drawn();
      panes[0].element.focus({ preventScroll: true });
    },
    /** Goes back to where the maps were before the choice of an area. */
    goBack: () => { moveTo(before || here()); drawn(); },
    /** Goes back to where the maps were, to draw a shape there corner by corner. */
    drawShape: () => { moveTo(before); setCorners([]); panes[0].element.focus({ preventScroll: true }); },
    closeShape,
    undoCorner: () => setCorners(corners.slice(0, -1)),
    /** Opens the card of a place, "longitude,latitude,map", or closes the open one without a place. */
    openCard,
    degreesPerPixel: () => view.getResolution(),
    position: positionText,
    isAtRest: () => !view.getInteracting() && !view.getAnimating(),
    /** Moves to a position, "longitude,latitude,zoom", or to a box. */
    moveTo,
    /** The resolution and the boxes of the map, alone or in a pair, at a position, at a box or where it is, to load its pictures before they are shown. */
    placeOf,
  };
}
