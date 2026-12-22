// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Two maps that move together. A picture is `{ caption, colorAt, points, coversLand }`: `colorAt(degreesPerPixel)`
// returns a function giving the colour of a position. `points()` is null, or holds longitudes, latitudes and
// `colorAt(degreesPerPixel)`, which returns the colour of a point number. With `areCircles` the points are large
// circles, and only one is drawn in each small square.

import {
  DragBox, Feature, Fill, GeoJSON, Layer, Map as OceanMap, MultiLineString, Stroke, Style, VectorLayer, VectorSource, View,
  defaultInteractions,
} from "./vendor/openlayers.js";
import LAND from "./vendor/land.js";
import { pixelColor } from "./scales.js";
import { cellBox } from "./variables.js";

const WORLD = [-180, -90, 180, 90];
const CROSS_PIXELS = 12;
const EDGE_PIXELS = 12;
const POINT_DEGREES = 0.6;
const POINT_PIXELS = [4, 10];
const POINT_RINGS = [pixelColor("#8a939b")];
const CIRCLE_PIXELS = 12;
const CIRCLE_RINGS = [pixelColor("#1f2529"), pixelColor("#ffffff")];
const CIRCLE_SPACING = 18;
const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowDown: [0, -1], ArrowUp: [0, 1] };

// One point for each square of the world, so that the choice does not change when the map moves.
function onePerSquare(places, { longitude, latitude }, squareDegrees) {
  const squares = places.map((place) => [
    `${Math.floor(longitude[place.index] / squareDegrees)},${Math.floor(latitude[place.index] / squareDegrees)}`, place,
  ]);
  return [...new Map(squares).values()];
}

function drawPoints(pixels, width, height, points, west, north, degrees, ratio) {
  const { longitude, latitude, colorAt, areCircles } = points;
  const [smallest, largest] = POINT_PIXELS;
  const pointPixels = areCircles ? CIRCLE_PIXELS : Math.max(smallest, Math.min(largest, POINT_DEGREES / degrees / ratio));
  const side = Math.round(ratio * pointPixels);
  const rings = areCircles ? CIRCLE_RINGS : POINT_RINGS;
  // For each pixel of a point: the number of its ring, or -1 outside.
  const shape = Array.from({ length: side * side }, (_, pixel) => {
    const distance = Math.hypot((pixel % side) - (side - 1) / 2, Math.floor(pixel / side) - (side - 1) / 2);
    return distance > side / 2 ? -1 : Math.floor((side / 2 - distance) / ratio);
  });
  const places = Array.from({ length: longitude.length }, (_, index) => ({
    index, left: Math.round((longitude[index] - west) / degrees - side / 2), top: Math.round((north - latitude[index]) / degrees - side / 2),
  })).filter(({ left, top }) => left >= 0 && top >= 0 && left + side <= width && top + side <= height);
  const colorOf = colorAt(degrees * ratio);
  (areCircles ? onePerSquare(places, points, CIRCLE_SPACING * ratio * degrees) : places).forEach(({ index, left, top }) => {
    const color = colorOf(index);
    if (color === 0) return;
    shape.forEach((ring, pixel) => {
      if (ring >= 0) pixels[(top + Math.floor(pixel / side)) * width + left + (pixel % side)] = rings[ring] ?? color;
    });
  });
}

function drawPicture(canvas, picture, { size, viewState: { center, resolution } }) {
  const ratio = picture.points ? window.devicePixelRatio : 1;
  const [width, height] = size.map((length) => Math.round(length * ratio));
  const degrees = resolution / ratio;
  const west = center[0] - (width / 2) * degrees;
  const north = center[1] + (height / 2) * degrees;
  Object.assign(canvas, { width, height });
  const context = canvas.getContext("2d");
  const image = context.createImageData(width, height);
  const pixels = new Uint32Array(image.data.buffer);
  if (picture.colorAt) {
    const colorAt = picture.colorAt(resolution);
    for (let row = 0; row < height; row += 1) {
      const latitude = north - (row + 0.5) * degrees;
      if (Math.abs(latitude) >= 90) continue;
      for (let column = 0; column < width; column += 1) {
        const longitude = west + (column + 0.5) * degrees;
        if (longitude >= -180 && longitude < 180) pixels[row * width + column] = colorAt(longitude, latitude);
      }
    }
  }
  const points = picture.points?.();
  if (points) drawPoints(pixels, width, height, points, west, north, degrees, ratio);
  context.putImageData(image, 0, 0);
}

function createPane(element, view, landSource) {
  const canvas = document.createElement("canvas");
  canvas.className = "picture";
  let picture = {};
  const pictureLayer = new Layer({ render: (frame) => { drawPicture(canvas, picture, frame); return canvas; } });
  const land = new VectorLayer({ source: landSource, className: "land", zIndex: 1 });
  const marks = new VectorLayer({ source: new VectorSource(), className: "marks", zIndex: 2 });
  const map = new OceanMap({
    target: element,
    view,
    layers: [pictureLayer, land, marks],
    interactions: defaultInteractions({ keyboard: false, altShiftDragRotate: false, pinchRotate: false }),
  });
  return {
    map,
    marks,
    show: (next, landStyle) => {
      picture = next;
      land.setStyle(landStyle);
      pictureLayer.setZIndex(picture.coversLand ? 1.5 : 0);
      pictureLayer.changed();
    },
    redraw: () => pictureLayer.changed(),
  };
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

function lines(coordinates, color, width) {
  const feature = new Feature(new MultiLineString(coordinates));
  feature.setStyle(new Style({ stroke: new Stroke({ color, width }) }));
  return feature;
}

/**
 * Creates the maps in two elements. `handlers` has `onPoint(longitude, latitude)` when the marker moves,
 * `onPick(longitude, latitude)` on a click or Enter, `onMove(position)` with "" for a fitted box, `onBox(box)`,
 * `onDraw()` and `keyStep(degreesPerPixel)`, the degrees of one arrow key.
 */
export function createMaps(elements, handlers) {
  const view = new View({ projection: "EPSG:4326", center: [0, 0], extent: WORLD, showFullExtent: true, resolution: 0.5, maxZoom: 9 });
  const landSource = new VectorSource({ features: new GeoJSON().readFeatures(LAND) });
  const panes = elements.map((element) => createPane(element, view, landSource));
  let marked = { cells: [], cell: "", ink: "#000000", halo: "#ffffff" };
  let marker = null;
  let fitted = null;

  const drawMarks = () => {
    const { cells, cell, ink, halo } = marked;
    const arm = CROSS_PIXELS * view.getResolution();
    const cross = marker ? [[[marker[0] - arm, marker[1]], [marker[0] + arm, marker[1]]], [[marker[0], marker[1] - arm], [marker[0], marker[1] + arm]]] : [];
    const shapes = [[outline(cells), 1.5], [cell === "" ? [] : outline([cell]), 3], [cross, 1.5]].filter(([shape]) => shape.length);
    panes.forEach(({ marks }) => {
      marks.getSource().clear();
      marks.getSource().addFeatures(shapes.flatMap(([shape, width]) => [lines(shape, halo, width + 2), lines(shape, ink, width)]));
    });
  };
  const setMarker = (position) => {
    marker = position;
    drawMarks();
    handlers.onPoint(...marker);
  };
  const positionText = () => [...view.getCenter(), view.getZoom()].map((value) => value.toFixed(2)).join(",");
  // The box is fitted again when the size changes, until the reader moves the map.
  const zoomTo = (box) => {
    const isWorld = box[2] - box[0] === 360;
    view.fit(box, { size: panes[0].map.getSize(), maxZoom: 7, padding: Array(4).fill(isWorld ? 0 : EDGE_PIXELS) });
    fitted = { box, position: positionText() };
  };

  const pressKey = (event, step) => {
    const zoomStep = { "+": 1, "=": 1, "-": -1 }[event.key];
    if (ARROWS[event.key]) {
      const start = marker || view.getCenter();
      const degrees = step(view.getResolution());
      const moved = ARROWS[event.key].map((direction, axis) => start[axis] + direction * degrees);
      const position = [Math.max(-179.99, Math.min(179.99, moved[0])), Math.max(-89.99, Math.min(89.99, moved[1]))];
      setMarker(position);
      const [west, south, east, north] = view.calculateExtent(panes[0].map.getSize());
      if (position[0] < west || position[0] > east || position[1] < south || position[1] > north) view.setCenter(position);
    } else if (event.key === "Enter" && marker) handlers.onPick(...marker);
    else if (zoomStep) view.setZoom(view.getZoom() + zoomStep);
    else return;
    event.preventDefault();
  };

  const boxes = panes.map(({ map }) => {
    const box = new DragBox({ className: "drawn-box" });
    box.setActive(false);
    map.addInteraction(box);
    box.on("boxend", () => {
      boxes.forEach((other) => other.setActive(false));
      handlers.onBox(box.getGeometry().getExtent());
    });
    return box;
  });
  panes.forEach(({ map }, index) => {
    map.on("pointermove", (event) => { if (!event.dragging) setMarker(event.coordinate); });
    map.on("click", (event) => { setMarker(event.coordinate); handlers.onPick(...event.coordinate); });
    elements[index].addEventListener("keydown", (event) => {
      if (event.target === elements[index]) pressKey(event, handlers.keyStep);
    });
  });
  panes[0].map.on("change:size", () => { if (fitted && panes[0].map.getSize()?.[0]) zoomTo(fitted.box); });
  panes[0].map.on("moveend", () => {
    if (fitted?.position !== positionText()) fitted = null;
    handlers.onMove(fitted ? "" : positionText());
  });
  panes[0].map.on("postrender", handlers.onDraw);

  return {
    /** Shows one picture, or two side by side. */
    show: (pictures, colors) => {
      const landStyle = new Style({ fill: new Fill({ color: colors.land }), stroke: new Stroke({ color: colors.coast, width: 0.7 }) });
      panes.forEach((pane, index) => {
        elements[index].parentElement.hidden = !pictures[index];
        elements[index].previousElementSibling.textContent = pictures[index]?.caption || "";
        pane.map.updateSize();
        if (pictures[index]) pane.show(pictures[index], landStyle);
      });
    },
    redraw: () => panes.forEach((pane) => pane.redraw()),
    mark: (next) => { marked = next; drawMarks(); },
    markPoint: setMarker,
    degreesPerPixel: () => view.getResolution(),
    drawBox: (isActive) => boxes.forEach((box) => box.setActive(isActive)),
    goTo: (position) => {
      const [longitude, latitude, zoom] = position.split(",").map(Number);
      fitted = null;
      view.setCenter([longitude, latitude]);
      view.setZoom(zoom);
    },
    zoomTo,
  };
}
