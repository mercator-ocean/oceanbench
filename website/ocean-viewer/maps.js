// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// One map with a swipe between two pictures.
// A picture is `{ name, coversLand, load, images, points }`:
// - `images(degreesPerPixel, box)` returns `[{ image, box }]`, ready to be drawn. Nothing is computed while the map moves.
// - `load(degreesPerPixel, box)` reads what these images need.
// - `points(degreesPerPixel)` is null, or `{ longitude, latitude, colorOf, width, spacing, ring, diamonds }`: `colorOf(index)`
//   is the colour of a point, `width` and `spacing` are in pixels. One point is drawn in each square of `spacing`.
//   The first `diamonds` points have that shape, and lie above the others.

import {
  Feature, Fill, GeoJSON, Layer, Map as OceanMap, MultiLineString, Stroke, Style, VectorLayer, VectorSource, View,
  defaultInteractions,
} from "./vendor/openlayers.js";
import LAND from "./vendor/land.js";
import { cellBox } from "./variables.js";

const WORLD = [-180, -90, 180, 90];
const LARGEST_GRID = 4e6;
const REQUEST_MILLISECONDS = 100;
const ZOOM_MILLISECONDS = 200;
const SWIPE_STEP = 0.02;
const DIAMOND_SIZE = 1.35;
const [LABEL_ASIDE, LABEL_BELOW, LABEL_MARGIN] = [14, 10, 8];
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
  if (columns * rows > LARGEST_GRID) return longitude.keys();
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

// The half width of each row of a shape.
function disc(radius) {
  const reach = Math.floor(radius);
  return Array.from({ length: 2 * reach + 1 }, (_, row) => Math.floor(Math.sqrt(radius ** 2 - (row - reach) ** 2)));
}
function diamond(radius) {
  const reach = Math.round(DIAMOND_SIZE * radius);
  return Array.from({ length: 2 * reach + 1 }, (_, row) => reach - Math.abs(row - reach));
}

// Draws points between two columns of the pixels. The rings come first, so that they never cover a colour.
function drawPoints(pixels, frame, points, from, to) {
  const { width, height, west, north, degrees, ratio } = frame;
  const { longitude, latitude, colorOf } = points;
  const places = [];
  for (const index of points.spacing ? onePerSquare(points, points.spacing * ratio * degrees) : longitude.keys()) {
    const x = Math.round((longitude[index] - west) / degrees);
    const y = Math.round((north - latitude[index]) / degrees);
    if (x > -20 && y > -20 && x < width + 20 && y < height + 20) places.push(index, x, y);
  }
  const fill = (radius, colorAt) => {
    const [round, pointed] = [disc(radius), diamond(radius)];
    for (let place = places.length - 3; place >= 0; place -= 3) {
      const color = colorAt(places[place]);
      if (color === 0) continue;
      const halves = places[place] < points.diamonds ? pointed : round;
      const reach = (halves.length - 1) / 2;
      for (let row = 0; row < halves.length; row += 1) {
        const line = places[place + 2] + row - reach;
        if (line < 0 || line >= height) continue;
        const last = Math.min(to - 1, places[place + 1] + halves[row]);
        for (let column = Math.max(from, places[place + 1] - halves[row]); column <= last; column += 1) pixels[line * width + column] = color;
      }
    }
  };
  const radius = (points.width * ratio) / 2;
  if (points.ring) fill(radius + ratio, (index) => (colorOf(index) ? points.ring : 0));
  fill(radius, colorOf);
}

function drawImages(context, { width, height, west, north, degrees }, images) {
  images.forEach(({ image, box }) => {
    const [left, right] = [box[0], box[2]].map((longitude) => Math.round((longitude - west) / degrees));
    const [top, bottom] = [box[3], box[1]].map((latitude) => Math.round((north - latitude) / degrees));
    if (left < width && right > 0 && bottom > 0 && top < height) context.drawImage(image, left, top, right - left, bottom - top);
  });
}

// The layer of the pictures. `sides()` gives them with their part of the width, `[{ picture, from, to }]`.
function createPictureLayer(sides, mask) {
  // OpenLayers draws the next layers into a canvas that it gets, so it gets an element around this one.
  const container = Object.assign(document.createElement("div"), { className: "picture" });
  const canvas = container.appendChild(document.createElement("canvas"));
  const pointCanvas = document.createElement("canvas");
  let frame = null;
  const draw = () => {
    if (!frame) return;
    const { width, height, west, north, degrees, ratio } = frame;
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    const context = canvas.getContext("2d");
    context.imageSmoothingEnabled = false;
    context.clearRect(0, 0, width, height);
    const box = [west, north - height * degrees, west + width * degrees, north];
    let pixels = null;
    sides().forEach(({ picture, from, to }) => {
      const [first, last] = [Math.round(from * width), Math.round(to * width)];
      context.save();
      context.beginPath();
      context.rect(first, 0, last - first, height);
      context.clip();
      if (picture.images) drawImages(context, frame, picture.images(degrees * ratio, box));
      context.restore();
      const points = picture.points?.(degrees * ratio);
      if (!points) return;
      if (!pixels) {
        if (pointCanvas.width !== width || pointCanvas.height !== height) Object.assign(pointCanvas, { width, height });
        pixels = new ImageData(width, height);
      }
      drawPoints(new Uint32Array(pixels.data.buffer), frame, points, first, last);
    });
    if (pixels) {
      pointCanvas.getContext("2d").putImageData(pixels, 0, 0);
      context.drawImage(pointCanvas, 0, 0);
    }
    if (mask()) drawImages(context, frame, [{ image: mask(), box: WORLD }]);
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
 * Creates the map in `element`, which holds the `handle` of the swipe, the `names` of the areas and two `labels`, one that
 * follows the pointer and one that stays after a click. `handlers` has `onLabel(longitude, latitude, isPinned)`, the content of a label,
 * a text or an element, `onPin(longitude, latitude)`, the position where a clicked label stays,
 * `onArea(longitude, latitude, isChosen)` while the areas are offered, `onMove(position)` with "" for a fitted box,
 * `onWait(isWaiting)`, `onError(error)`, `keyStep(degreesPerPixel)`, the degrees of one arrow key, and `margins()`, the
 * pixels to leave free around a box.
 */
export function createMap({ element, handle, names, labels }, handlers) {
  const view = new View({ projection: "EPSG:4326", center: [0, 0], extent: WORLD, showFullExtent: true, resolution: 0.5, maxZoom: 9 });
  let pictures = [];
  let swipe = 0.5;
  let isSwipeMoved = false;
  let area = { cells: [], mask: null };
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
  const pictureLayer = createPictureLayer(sides, () => (offered.length ? null : area.mask));
  const landOf = (shapes) => new VectorSource({ features: new GeoJSON().readFeatures(shapes), wrapX: false });
  const lands = { world: landOf(LAND), detailed: null };
  const land = new VectorLayer({ source: lands.world, className: "land" });
  const coast = new VectorLayer({ source: lands.world, className: "coast", zIndex: 1.5 });
  const marks = new VectorLayer({ source: new VectorSource({ wrapX: false }), className: "marks", zIndex: 2 });
  const map = new OceanMap({
    target: element, view, layers: [pictureLayer.layer, land, coast, marks],
    controls: [],
    interactions: defaultInteractions({ keyboard: false, altShiftDragRotate: false, pinchRotate: false }),
  });

  const chooseCoast = () => {
    const source = (view.getResolution() < DETAILED_COAST && lands.detailed) || lands.world;
    if (coast.getSource() !== source) [land, coast].forEach((layer) => layer.setSource(source));
  };
  const visibleBox = () => view.calculateExtent(map.getSize());
  const writeLabels = () => labels.forEach((label, index) => {
    const content = places[index] && !offered.length ? handlers.onLabel(...places[index], index === 1) : "";
    if (contents[index] === content) return;
    contents[index] = content;
    const box = label.lastElementChild;
    if (typeof content === "string") box.innerHTML = content;
    else box.replaceChildren(content);
    label.hidden = !content;
  });
  // Labels, names and handle are elements over the map, so that they move without a new picture.
  const place = () => {
    const [width, height] = map.getSize() || [0, 0];
    labels.forEach((label, index) => {
      const pixel = !label.hidden && map.getPixelFromCoordinate(places[index]);
      if (!pixel) return;
      label.style.transform = `translate(${pixel[0]}px, ${pixel[1]}px)`;
      const [wide, tall] = sizes[index];
      const isRight = pixel[0] + LABEL_ASIDE + wide + LABEL_MARGIN <= width;
      const left = isRight ? pixel[0] + LABEL_ASIDE : Math.max(LABEL_MARGIN, pixel[0] - LABEL_ASIDE - wide);
      const top = Math.max(LABEL_MARGIN, Math.min(pixel[1] + LABEL_BELOW, height - tall - LABEL_MARGIN));
      label.lastElementChild.style.transform = `translate(${left - pixel[0]}px, ${top - pixel[1]}px)`;
    });
    [...names.children].forEach((name) => {
      const pixel = map.getPixelFromCoordinate(name.dataset.place.split(",").map(Number));
      if (pixel) name.style.transform = offered.length ? `translate(${pixel[0]}px, ${Math.max(4, pixel[1])}px) translate(-50%, -50%)` : `translate(${pixel[0] + 5}px, ${pixel[1] + 5}px)`;
    });
  };
  const sizeObserver = new ResizeObserver(() => {
    labels.forEach(({ lastElementChild }, index) => { sizes[index] = [lastElementChild.offsetWidth, lastElementChild.offsetHeight]; });
    place();
  });
  labels.forEach(({ lastElementChild }) => sizeObserver.observe(lastElementChild));
  const refreshLabels = oncePerPicture(() => { writeLabels(); place(); });
  const drawn = () => { pictureLayer.draw(); refreshLabels(); };

  // Reads the files of the pictures for the part of the world on the screen.
  const load = async (wanted, isAhead = false) => {
    if (!isAhead) { waiting += 1; handlers.onWait(true); }
    try {
      await Promise.all(wanted.map((picture) => picture.load?.(view.getResolution(), visibleBox(), isAhead ? () => {} : drawn)));
    } finally {
      if (!isAhead) { waiting -= 1; if (!waiting) handlers.onWait(false); }
    }
  };
  let timer = 0;
  const loadSoon = () => {
    if (timer) return;
    timer = setTimeout(() => { timer = 0; load(pictures).then(drawn, handlers.onError); }, REQUEST_MILLISECONDS);
  };

  const drawMarks = () => {
    const shapes = offered.length ? offered.map((one) => [outline(one.cells), one.name === pointedArea ? 3.5 : 1.2]) : [[outline(area.cells), 2]];
    marks.getSource().clear();
    marks.getSource().addFeatures(shapes.flatMap(([shape, width]) => [lineOf(shape, inks.halo, width + 2), lineOf(shape, inks.ink, width)]));
    const shown = offered.length ? offered.map(({ name, label, middle }) => [label, middle, name === pointedArea]) : [[area.label, area.corner, false]];
    names.replaceChildren(...shown.filter(([label]) => label).map(([label, at, isPointed]) => {
      const name = Object.assign(document.createElement("b"), { textContent: label, className: isPointed ? "pointed" : "" });
      name.dataset.place = at;
      return name;
    }));
    refreshLabels();
  };

  const setSwipe = (value) => {
    swipe = Math.max(0, Math.min(1, value));
    handle.style.left = `${100 * swipe}%`;
    handle.setAttribute("aria-valuenow", Math.round(100 * swipe));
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

  const point = (position, isKey = false) => { places[0] = position; labels[0].classList.toggle("marked", isKey); refreshLabels(); };
  const pin = (position) => { places[1] = handlers.onPin(...position); places[0] = null; refreshLabels(); };
  const closeLabel = () => { places[1] = null; refreshLabels(); };
  labels[1].addEventListener("click", ({ target }) => { if (target.matches(".close")) { closeLabel(); element.focus({ preventScroll: true }); } });
  const positionText = () => [...view.getCenter(), view.getZoom()].map((value) => value.toFixed(2)).join(",");
  // The box is fitted again when the size changes, until the reader moves the map.
  const zoomTo = (box) => {
    view.fit(box, { size: map.getSize(), maxZoom: 7, padding: box[2] - box[0] === 360 ? [0, 0, 0, 0] : handlers.margins() });
    fitted = { box, position: positionText() };
    if (!isSwipeMoved) setSwipe(0.5 + ((box[0] + box[2]) / 2 - view.getCenter()[0]) / view.getResolution() / map.getSize()[0]);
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
    } else if (event.key === "Enter" && places[0]) pin(places[0]);
    else if (zoomStep) zoomBy(zoomStep);
    else return;
    event.preventDefault();
  };

  map.on("pointermove", ({ dragging, coordinate, originalEvent }) => {
    if (dragging || originalEvent.pointerType === "touch") { if (places[0]) point(null); return; }
    if (offered.length) handlers.onArea(...coordinate, false);
    else point(coordinate);
  });
  map.on("click", ({ coordinate }) => { if (offered.length) handlers.onArea(...coordinate, true); else pin(coordinate); });
  element.addEventListener("pointerleave", () => point(null));
  element.addEventListener("keydown", (event) => { if (event.target === element) pressKey(event); });
  map.on("change:size", () => { if (fitted && map.getSize()?.[0]) zoomTo(fitted.box); });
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
      inks = { ink, halo };
      handle.hidden = !isSwipe();
      if (isSwipe()) {
        handle.setAttribute("aria-label", `Swipe: ${next[0].name} on the left, ${next[1].name} on the right`);
        handle.querySelectorAll("b").forEach((name, index) => { name.textContent = next[index].name; });
      }
      land.setStyle(new Style({ fill: new Fill({ color: landColor }) }));
      land.setZIndex(next[0]?.coversLand ? -1 : 1);
      coast.setStyle(new Style({ stroke: new Stroke({ color: coastColor, width: 0.7 }) }));
      pictureLayer.layer.changed();
      setSwipe(swipe);
      refreshLabels();
      loadSoon();
    },
    /** The chosen area, `{ cells, label, corner, mask }`: its outline, its name in the `corner`, and an image over the rest of the world. */
    showArea: (next) => { area = next; drawMarks(); drawn(); },
    /** Outlines and names of the areas to choose from, `[{ name, label, cells, middle }]`. None ends the choice. */
    offerAreas: (next) => { offered = next; pointedArea = ""; drawMarks(); drawn(); },
    pointArea: (name) => { if (name !== pointedArea) { pointedArea = name; drawMarks(); } },
    closeLabel,
    degreesPerPixel: () => view.getResolution(),
    goTo: (position) => {
      const [longitude, latitude, zoom] = position.split(",").map(Number);
      fitted = null;
      view.setCenter([longitude, latitude]);
      view.setZoom(zoom);
    },
    zoomTo,
    zoomBy,
    /** Reads the coast for a map that is zoomed in. */
    loadCoast: async () => {
      lands.detailed ||= landOf((await import("./vendor/land-detailed.js")).default);
      chooseCoast();
    },
  };
}
