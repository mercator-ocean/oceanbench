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

import { createCanvasLayer, createPainter, worldsIn } from "./canvas.js";
import { drawAreas, drawImages, drawNames, drawPoints, drawVeil, onePerSquare } from "./drawing.js";
import { readLand } from "./land.js";
import { setMoving } from "./rest.js";
import { createSwipe } from "./swipe.js";
import {
  Feature, Map as OceanMap, MultiLineString, Stroke, Style, VectorLayer, VectorSource, View, defaultInteractions,
} from "./vendor/openlayers.js";
import { CELL_DEGREES, LARGEST_CORNERS, WORLD, areaAt, boxAround, cellBox, cellNumber, cornersOf, edgesOf, rowsOf } from "./variables.js";

const REQUEST_MILLISECONDS = 100;
// The ring around the screen that is loaded for later, as a share of the screen on each side.
const RING_SHARE = 0.5;
const ZOOM_MILLISECONDS = 200;
// A map that has not moved for this time is at rest.
const MOVE_MILLISECONDS = 60;
// After this time, a third of the way to the aimed zoom is left. The map is there when it is this near.
const [FOLLOW_MILLISECONDS, NEAR_ZOOM] = [50, 0.002];
// A step of a mouse wheel is at least this large, one of a touch pad smaller.
const MOUSE_STEP = 0.15;
// How far the wheel turns for one step of the zoom, on a touch pad with two fingers apart too. The unit of a wheel is pixels or lines.
const [WHEEL_PIXELS, PINCH_PIXELS, LINE_PIXELS] = [300, 100, 40];
const CLOSE_PIXELS = 10;
// How near the pointer has to be to an observation.
const NEAR_PIXELS = 11;
// The least width and height of the place where an area can be chosen, for a finger.
const AREA_PIXELS = 44;
const [LABEL_ASIDE, LABEL_BELOW, LABEL_MARGIN, LABEL_CLEAR] = [14, 10, 8, 20];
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

const inWorld = ([longitude, latitude]) => [longitude - 360 * Math.floor((longitude + 180) / 360), latitude];

function lineOf(coordinates, color, width) {
  const feature = new Feature(new MultiLineString(coordinates));
  feature.setStyle(new Style({ stroke: new Stroke({ color, width }) }));
  return feature;
}

// One map in `element`. Maps with the same `view` move together: the browser draws all of them in the same picture.
// `sides()` gives the pictures with their part of the width, `[{ picture, from, to }]`, `drawLand(context, frame)` draws the land, and
// `choice()` tells which areas have their lines and names, `{ areas, lit, colors }`, and whether they hide the points.
function createPane(element, view, marks, { sides, drawLand, veil, choice, onPlace }) {
  function* paint(context, frames, { picture }, isSmall) {
    const [{ width, height, degrees, ratio }] = frames;
    const { areas, lit, colors } = choice();
    const { backgroundColor, fontFamily } = getComputedStyle(element);
    context.fillStyle = backgroundColor;
    context.fillRect(0, 0, width, height);
    if (picture.images) frames.forEach((frame) => drawImages(context, frame, picture.images(degrees * ratio, frame.box), picture.empty));
    yield;
    if (areas.length || lit) frames.forEach((frame) => drawAreas(context, frame, areas, lit, colors));
    for (const frame of frames) { drawLand(context, frame); yield; }
    const points = !isSmall && !areas.length && picture.points?.(degrees * ratio);
    if (points) yield* drawPoints(context, frames, points);
    if (veil()) frames.forEach((frame) => drawVeil(context, frame, veil()));
    if (!isSmall && (areas.length || lit)) drawNames(context, frames, areas.length ? areas : [lit], colors, fontFamily);
  }
  const { layer, ...canvases } = createCanvasLayer(sides, paint, onPlace);
  const map = new OceanMap({
    target: element, view, layers: [layer, new VectorLayer({ source: marks, className: "lines" })],
    controls: [],
    interactions: defaultInteractions({ keyboard: false, altShiftDragRotate: false, pinchRotate: false, mouseWheelZoom: false }),
  });
  return { element, map, ...canvases };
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
 * when there is no room between them. A label may cover the `texts`, also where they are under the maps. `handlers` has `onLabel(longitude, latitude, isObservation, isDetail)`, the content of a label,
 * a text or an element, `onArea(name)`, when an area is chosen,
 * `onMove(position)` with "" for a fitted box and null while an area is chosen or drawn, `onWait(isWaiting)`, `onError(error)`, `keyStep(degreesPerPixel)`, the degrees of one arrow key, `margins(size, isWorld)`,
 * the pixels to leave free around a box in a map, `onCorners(corners, isFull)` while a shape is drawn, and `onShape(corners)` when it is closed.
 */
export function createMap({ element, handle, labels, boxes, neighbours, texts, areas }, handlers) {
  // The whole world is the smallest map.
  const smallestZoom = ([width, height]) => Math.log2(360 / WORLD_PIXELS / Math.max(360 / width, 180 / height));
  const newView = (size) => new View({ projection: "EPSG:4326", center: [0, 0], extent: ROOM, constrainOnlyCenter: true, zoom: 1, maxZoom: CLOSEST_ZOOM, minZoom: smallestZoom(size) });
  const wholeSize = () => [element.clientWidth, element.clientHeight];
  const view = newView(wholeSize());
  let pictures = [];
  let swipe = 0.5;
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
    if (!pictures.length) return [{ picture: {}, from: 0, to: 1 }];
    if (isSwipe()) return pane ? [] : [{ picture: pictures[0], from: 0, to: swipe }, { picture: pictures[1], from: swipe, to: 1 }];
    return pictures.slice(pane, pane + 1).map((picture) => ({ picture, from: 0, to: 1 }));
  };
  const empties = [0, 1].map(() => Object.assign(document.createElement("div"), { className: "empty", innerHTML: "<span></span>" }));
  const markSource = new VectorSource();
  // While a hand or a zoom moves the maps, all other work waits.
  let isMoving = false;
  const draw = createPainter(() => shownPanes());
  const panes = [...element.querySelectorAll(".map")]
    .map((one, index) => createPane(one, view, markSource, {
      sides: () => sidesOf(index),
      drawLand: (...frame) => land?.(...frame, landColors),
      veil: () => (corners || isChoosing ? null : area.veil),
      choice: () => ({ areas: isChoosing ? choices : [], lit, colors: inks }),
      onPlace: () => { if (!isMoving) draw(false); },
    }));
  const [{ map }] = panes;
  const shownPanes = () => panes.slice(0, isPair ? 2 : 1);
  const loadLand = async () => {
    if (land) return;
    land = readLand((await import("./vendor/land.js")).default);
    draw();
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
  // A square of 5 degrees with observations has a detail, like an observation.
  const isSquareAt = (position, degrees) => pictures.some(({ hasCell }) => hasCell && hasCell(...inWorld(position), degrees));
  const isOnSquare = () => !isChoosing && !corners && Boolean(pointed) && isSquareAt(pointed.position, view.getResolution());
  // Finds what is under the pointer: an observation wins over an area.
  const read = () => {
    const observation = pointed && !isChoosing && !corners ? observationAt(pointed.position, NEAR_PIXELS) : null;
    isOnObservation = Boolean(observation);
    places[0] = observation || pointed?.position || null;
    const isKept = isChoosing && pointed?.by !== "mouse" && pointed?.by !== "touch";
    const under = isChoosing && pointed ? areaAt(choices, inWorld(pointed.position), AREA_PIXELS * view.getResolution()) : null;
    const next = isKept ? lit : under;
    if (next !== lit) { lit = next; draw(); }
    labels[0].classList.toggle("marked", pointed?.by === "key" && !isChoosing);
    labels[0].classList.toggle("observed", isOnObservation);
    panes.forEach((pane) => pane.element.classList.toggle("active", isOnObservation || isOnSquare() || Boolean(lit)));
  };
  // A finger gets a button for what a click does.
  const choiceText = () => (lit && { touch: `<button type="button" value="${lit.name}">Go to ${lit.label}</button>`, key: `<small>${lit.label}</small>` }[pointed.by]) || "";
  const readText = () => {
    if (corners) return pointed.by === "key" ? "Space sets a corner, Enter closes the shape" : "";
    return `${isChoosing ? "" : handlers.onLabel(...inWorld(places[0]), isOnObservation, false, view.getResolution())}${choiceText()}`;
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
    needsRoom = true;
  });
  // The boxes over the maps, `[left, top, right, bottom]`, measured when a label needs them after they have moved.
  let covers = null;
  const coversNow = () => {
    const { left, top } = element.getBoundingClientRect();
    return [...boxes, ...neighbours, ...texts].map((box) => box.getBoundingClientRect()).map((box) => [box.left - left, box.top - top, box.right - left, box.bottom - top]);
  };
  // Beside the box `around` a position when there is room, else below or above it, so that a label never covers its own place, and where it covers the least of the other boxes and of `twins`.
  const labelCorner = ([x, y], [wide, tall], around = [x, y, x, y], twins = []) => {
    covers ||= coversNow();
    const width = element.clientWidth;
    const height = Math.max(element.clientHeight, ...covers.slice(-texts.length).map(([, , , bottom]) => bottom));
    const inside = (value, length, whole) => Math.max(LABEL_MARGIN, Math.min(value, whole - length - LABEL_MARGIN));
    const [left, top] = [inside(x - wide / 2, wide, width), inside(y + LABEL_BELOW, tall, height)];
    const shared = (from, length, low, high) => Math.max(0, Math.min(from + length, high) - Math.max(from, low));
    const coveredAt = ([west, north]) => [...covers, ...twins].reduce((sum, box) => sum + shared(west, wide, box[0], box[2]) * shared(north, tall, box[1], box[3]), 0);
    const heights = [top, ...covers.map((box) => box[1] - tall - LABEL_MARGIN).filter((height) => height < top).sort((one, other) => other - one)];
    const spots = [...heights.flatMap((height) => [[around[2] + LABEL_ASIDE, height], [around[0] - LABEL_ASIDE - wide, height]]), [left, around[3] + LABEL_ASIDE], [left, around[1] - LABEL_ASIDE - tall]]
      .filter((spot) => spot.every((value, axis) => value >= LABEL_MARGIN && value + [wide, tall][axis] + LABEL_MARGIN <= [width, height][axis]));
    const covered = spots.map(coveredAt);
    return spots[covered.indexOf(Math.min(...covered))] || null;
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
  const limitZoom = () => view.setMinZoom(smallestZoom(sizeFor(isPair, suited())));
  const arrange = () => {
    element.classList.toggle("stacked", isPair && isStackedFor(suited()));
    panes[1].element.hidden = !isPair;
    limitZoom();
    panes.forEach((pane) => pane.map.updateSize());
    paneCorners = panes.map((pane) => [pane.element.offsetLeft, pane.element.offsetTop]);
  };
  new ResizeObserver(arrange).observe(element);
  // From the corner of all maps to that of one of them.
  let paneCorners = [[0, 0], [0, 0]];
  const cornerOf = (pane) => paneCorners[pane];
  const pixelOf = (index) => map.getPixelFromCoordinate(places[index])?.map((value, axis) => value + cornerOf(owners[index])[axis]);
  // On a phone the card is at the bottom of the window, where it hides neither the headline nor the same place of the other map.
  const bottomCorner = () => [LABEL_MARGIN, element.parentElement.clientHeight - element.offsetTop - sizes[1][1] - LABEL_MARGIN];
  // The box of the square at a place, in pixels of its map.
  const squareAt = (index) => {
    const [[longitude], [inside, latitude]] = [places[index], inWorld(places[index])];
    const [west, , , north] = cellBox(cellNumber(inside, latitude));
    const pixel = map.getPixelFromCoordinate([west + longitude - inside, north]);
    const side = CELL_DEGREES / view.getResolution();
    return pixel && [...pixel, pixel[0] + side, pixel[1] + side];
  };
  // The card of a square stands outside of it, and of the same square on the other map, when there is room.
  const cornerOfLabel = (index, pixel) => {
    if (index && handlers.isNarrow()) return bottomCorner();
    const square = index && isSquareAt(places[1]) && squareAt(1);
    const [own, twin] = square ? [owners[1], 1 - owners[1]].map((pane) => square.map((edge, side) => edge + cornerOf(pane)[side % 2])) : [];
    return (own && labelCorner(pixel, sizes[1], own, isPair ? [twin] : [])) || labelCorner(pixel, sizes[index]);
  };
  // How far the place is to go up from the middle of its map, in pixels, or null when it is on the screen and nothing hides it.
  const upForBottomCard = ([x, y], [width, height]) => {
    const tops = (isPair ? [1, 0] : [owners[1]]).map((index) => cornerOf(index)[1]);
    const free = tops.map((top) => Math.min(height, bottomCorner()[1] - top)).find((length) => length >= 2 * LABEL_CLEAR);
    const [left, top] = cornerOf(owners[1]);
    const isSeen = x >= left && x <= left + width && y - top + LABEL_CLEAR <= free;
    return !free || isSeen ? null : (height - free) / 2;
  };
  const upForLabel = (pixel, [, height]) => (labelCorner(pixel, sizes[1]) ? null
    : Math.max(0, sizes[1][1] + LABEL_ASIDE + 2 * LABEL_MARGIN - height / 2) * (places[1][1] < 0 ? -1 : 1));
  // On a small screen the map moves away from under a large label that stays.
  let needsRoom = false;
  const makeRoom = () => {
    const pixel = places[1] && pixelOf(1);
    needsRoom = Boolean(places[1]) && !pixel;
    const up = pixel && (handlers.isNarrow() ? upForBottomCard : upForLabel)(pixel, map.getSize());
    if (typeof up !== "number") return;
    const [longitude, latitude] = places[1];
    const resolution = Math.min(view.getResolution(), ROOM_RESOLUTION);
    view.animate({ center: [longitude, latitude - up * resolution], resolution, duration: ZOOM_MILLISECONDS });
  };
  // The outlines of the square under the pointer and of that with the open card, on both maps.
  const squares = ["pointed", "chosen"].map((kind) => panes.map(({ element: pane }) => pane.appendChild(Object.assign(document.createElement("i"), { className: `square ${kind}`, hidden: true }))));
  const placeSquare = (index, isShown) => {
    const box = isShown && squareAt(index);
    labels[index].classList.toggle("squared", Boolean(box));
    squares[index].forEach((square) => {
      square.hidden = !box;
      if (box) Object.assign(square.style, { width: `${box[2] - box[0]}px`, height: `${box[3] - box[1]}px`, transform: `translate(${box[0]}px, ${box[1]}px)` });
    });
  };
  // The same place in the world that is on the screen.
  const onScreen = ([longitude, latitude]) => [longitude + 360 * Math.round((view.getCenter()[0] - longitude) / 360), latitude];
  // Labels and handle are elements over the maps, so that they move without a new picture. The twin of a mark is at the same place of the other map.
  // While the map moves a card keeps its side, as finding the best one means measuring the page.
  const labelCorners = [];
  const place = () => {
    if (places[1]) places[1] = onScreen(places[1]);
    placeSquare(0, !isMoving && isOnSquare() && !isOnObservation);
    placeSquare(1, Boolean(places[1]) && isSquareAt(places[1]));
    labels.forEach((label, index) => {
      const pixel = places[index] && !label.hidden && pixelOf(index);
      if (!pixel) return;
      if (isMoving && !index) { label.style.visibility = "hidden"; return; }
      const [mine, other] = [owners[index], 1 - owners[index]].map(cornerOf);
      const isInside = map.getSize().every((length, axis) => pixel[axis] >= mine[axis] && pixel[axis] <= mine[axis] + length);
      label.style.visibility = isInside ? "" : "hidden";
      label.style.transform = `translate(${pixel[0]}px, ${pixel[1]}px)`;
      if (isMoving && !handlers.isNarrow()) return;
      const twin = label.querySelector(".twin");
      twin.hidden = !isPair;
      twin.style.transform = `translate(${other[0] - mine[0]}px, ${other[1] - mine[1]}px)`;
      if (!isMoving) labelCorners[index] = cornerOfLabel(index, pixel);
      const [left, top] = labelCorners[index] || [LABEL_MARGIN, LABEL_MARGIN];
      label.lastElementChild.style.transform = `translate(${left - pixel[0]}px, ${top - pixel[1]}px)`;
    });
  };
  const sizeObserver = new ResizeObserver(() => {
    labels.forEach(({ lastElementChild }, index) => { sizes[index] = [lastElementChild.offsetWidth, lastElementChild.offsetHeight]; });
    place();
  });
  labels.forEach(({ lastElementChild }) => sizeObserver.observe(lastElementChild));
  const refreshLabels = oncePerPicture(() => {
    if (isMoving) return;
    read();
    writeLabels();
    if (needsRoom) makeRoom();
    place();
  });
  const drawn = () => { draw(); refreshLabels(); };

  // Reads the files of the pictures for a place, or for the part of the world on the screen, "coarse" for a first sight of them, "first" for that without the points, "ahead" for later.
  // What is read for later stops then, and so does what is read for an earlier choice, or for these pictures at an earlier place. Tells whether it came to its end.
  let running = [];
  const load = async (wanted, purpose = "", place = null) => {
    const [isAhead, isFirst] = ["ahead", "first"].map((one) => one === purpose);
    const { resolution, boxes } = place || placeNow();
    const earlier = isAhead ? [] : running.filter((one) => place || one.isAhead || one.wanted === wanted);
    const mine = { wanted, isAhead, stop: new AbortController() };
    const { signal } = mine.stop;
    if (!isAhead) { waiting += 1; handlers.onWait(true); }
    const loads = wanted.flatMap((picture) => boxes.map((box) => picture.load?.(resolution, box, isAhead ? () => {} : drawn, isFirst || purpose === "coarse", isFirst || isAhead, signal)));
    earlier.forEach(({ stop }) => stop.abort());
    running = [...running.filter((one) => !earlier.includes(one)), mine];
    try {
      await Promise.all([loadLand(), ...loads]);
      return !signal.aborted;
    } finally {
      running = running.filter((one) => one !== mine);
      if (!isAhead) { waiting -= 1; if (!waiting) handlers.onWait(false); }
    }
  };
  const placeNow = () => ({ resolution: view.getResolution(), boxes: inEachWorld(visibleBox()) });
  // For later: what is on the screen first, then the ring around it, then the next closer look.
  const loadAround = async () => {
    const { resolution, boxes } = placeNow();
    const ring = boxes.map((box) => box.map((edge, side) => edge + (side < 2 ? -RING_SHARE : RING_SHARE) * (box[side % 2 + 2] - box[side % 2])));
    return await load(pictures, "ahead", { resolution, boxes }) && await load(pictures, "ahead", { resolution, boxes: ring }) && load(pictures, "ahead", { resolution: resolution / 2, boxes });
  };
  let timer = 0;
  const loadSoon = () => {
    if (timer) return;
    timer = setTimeout(() => {
      timer = 0;
      // Nothing is read for the places on the way.
      if (isMoving) loadedPlace = ""; else if (pictures.some((picture) => picture.load)) load(pictures).then(drawn, handlers.onError);
    }, REQUEST_MILLISECONDS);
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

  const swipeLine = createSwipe({ element, handle, boxes, neighbours: [...neighbours, ...texts] }, {
    isShown: isSwipe,
    tops: () => (isPair && isStacked() ? panes.map((_, index) => cornerOf(index)[1]) : null),
    onPlace: () => { covers = null; },
    onChange: (share) => {
      swipe = share;
      empties.forEach(({ style }, index) => {
        const { from, to } = sidesOf(isPair ? index : 0)[isPair ? 0 : index] || { from: 0, to: 0 };
        Object.assign(style, { left: `${100 * from}%`, width: `${100 * (to - from)}%` });
      });
      if (isSwipe()) panes[0].clip();
    },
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
  // The card can be named by an address.
  const openCard = (card) => {
    const [longitude, latitude, pane] = card.split(",").map(Number);
    setCard(card ? onScreen([longitude, latitude]) : null, pane);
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
    swipeLine.suggest(0.5 + ((box[0] + box[2]) / 2 - view.getCenter()[0]) / view.getResolution() / map.getSize()[0]);
  };
  const moveTo = (target) => {
    stopFollowing();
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
  // Large steps add up to an aim, which the map follows in each picture. Small ones move it at once, so that it stays under the fingers.
  let [aimedZoom, aimedAt, followFrame, followTime, isZooming] = [0, undefined, 0, 0, false];
  const setZoom = (zoom) => {
    isZooming = true;
    view.adjustZoom(zoom - view.getZoom(), aimedAt);
    isZooming = false;
  };
  const stopFollowing = () => { followFrame = cancelAnimationFrame(followFrame) || 0; };
  const follow = (now) => {
    followFrame = 0;
    if (view.getAnimating() || view.getInteracting()) return;
    const left = aimedZoom - view.getZoom();
    const isNear = Math.abs(left) < NEAR_ZOOM;
    setZoom(aimedZoom - (isNear ? 0 : left * Math.exp(Math.min(0, followTime - now) / FOLLOW_MILLISECONDS)));
    followTime = now;
    if (!isNear) followFrame = requestAnimationFrame(follow);
    panes.forEach((pane) => pane.map.renderSync());
  };
  const zoomBy = (step, anchor) => {
    view.cancelAnimations();
    const next = (followFrame ? aimedZoom : view.getZoom()) + step;
    [aimedZoom, aimedAt] = [Math.max(view.getMinZoom(), Math.min(view.getMaxZoom(), next)), anchor];
    if (Math.abs(step) < MOUSE_STEP) {
      stopFollowing();
      setZoom(aimedZoom);
    } else if (!followFrame) {
      followTime = performance.now();
      followFrame = requestAnimationFrame(follow);
    }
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
  map.on("change:size", () => {
    // A limit that comes after the fit would move the map, which looks like a move of the reader.
    limitZoom();
    if (fitted && map.getSize()?.[0]) zoomTo(fitted.box);
    needsRoom = Boolean(places[1]);
    swipeLine.refresh();
    refreshLabels();
  });
  const moved = () => {
    if (fitted?.position !== positionText()) fitted = null;
    handlers.onMove(before ? null : fitted ? "" : positionText());
  };
  let restTimer = 0;
  const setAtRest = (isAtRest) => { isMoving = !isAtRest; setMoving(isMoving); };
  const rest = () => {
    setAtRest(true);
    draw(false);
    loadMoved();
    refreshLabels();
    if (!view.getInteracting()) moved();
  };
  view.on(["change:center", "change:resolution"], () => {
    if (!view.getAnimating() && !view.getInteracting() && !isZooming) return;
    setAtRest(false);
    clearTimeout(restTimer);
    restTimer = setTimeout(rest, MOVE_MILLISECONDS);
  });
  map.on("moveend", () => { if (!isMoving) moved(); });
  map.on("postrender", () => { place(); if (!isMoving) loadMoved(); });

  return {
    load,
    loadAround,
    /**
     * Shows one or two pictures at once, `isForPair` when each has its own map, in a layout for the `box` of the chosen area.
     * While the hand moves from day to day, `isUnderHand`, the card keeps its text for a moment.
     */
    show: (next, { land: landColor, coast, ...lines }, isForPair = false, box = WORLD, isUnderHand = false) => {
      pictures = next;
      [isPair, framed] = [isForPair, box];
      arrange();
      empties.forEach((empty, index) => { empty.firstChild.textContent = next[index]?.message || ""; panes[isPair ? index : 0].element.append(empty); });
      inks = lines;
      handle.hidden = !isSwipe();
      if (isSwipe()) handle.setAttribute("aria-label", `Swipe: ${next[0].name} on the left, ${next[1].name} on the right`);
      landColors = { land: landColor, coast };
      if (isUnderHand) draw(); else drawn();
      swipeLine.refresh();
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
    isAtRest: () => !isMoving && !view.getInteracting() && !view.getAnimating(),
    /** Moves to a position, "longitude,latitude,zoom", or to a box. */
    moveTo,
    /** The resolution and the boxes of the map, alone or in a pair, at a position, at a box or where it is, to load its pictures before they are shown. */
    placeOf,
  };
}
