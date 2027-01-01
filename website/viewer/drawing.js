// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Draws the parts of a picture into a canvas. A `frame` is a part of the world on the screen, `{ shift, box, west, north, width, height, degrees, ratio }`:
// its corner, its size in pixels of the screen, the degrees of one of them, and how many of them are one pixel of the page.

import { pointsAt } from "./scales.js";
import { WORLD, cornersOf } from "./variables.js";

const LARGEST_GRID = 4e6;
const DIAMOND_SIZE = 1.35;
// The width of a point when the screen holds fewer points than this.
const LARGE_POINTS = [[150, 16], [600, 12]];
const [NAME_PIXELS, NAME_LINE] = [12, 16];
// More than the colours of a scale.
const STAMP_COLUMNS = 300;
// Each point has four numbers.
const POINTS_IN_PART = 4 * 200;
const LIT_COLOR = "#ffffff59";

// The first point of each square of the world. The choice is kept, and does not change when the map moves.
const selections = new WeakMap();
export function onePerSquare(points, degreesPerPixel) {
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

// The points on the screen and around it. They are kept until the map has moved by half its size.
const nearby = new WeakMap();
function pointsNear({ longitude, latitude }, indices, { shift, west, north, width, height, degrees }) {
  const [wide, high] = [width * degrees, height * degrees];
  const [east, south] = [west + wide, north - high];
  if (!nearby.has(longitude)) nearby.set(longitude, new Map());
  const kept = nearby.get(longitude).get(shift);
  if (kept?.indices === indices && kept.wide < 3 * wide && kept.west <= west && kept.east >= east && kept.south <= south && kept.north >= north) return kept.chosen;
  const near = { west: west - wide / 2, east: east + wide / 2, south: south - high / 2, north: north + high / 2 };
  const chosen = [];
  for (const index of indices || longitude.keys()) {
    if (longitude[index] >= near.west && longitude[index] <= near.east && latitude[index] >= near.south && latitude[index] <= near.north) chosen.push(index);
  }
  nearby.get(longitude).set(shift, { ...near, wide, indices, chosen });
  return chosen;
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
export function* drawPoints(context, frames, points) {
  const [{ width, height, north, degrees, ratio }] = frames;
  const { longitude, latitude, colorOf } = points;
  const { size, hasRing } = pointsAt(ratio * degrees);
  const indices = onePerSquare(points, ratio * degrees);
  const near = frames.map((frame) => pointsNear(points, indices, frame));
  const isOnScreen = (index, west) => {
    const [x, y] = [(longitude[index] - west) / degrees, (north - latitude[index]) / degrees];
    return x >= 0 && x <= width && y >= 0 && y <= height;
  };
  const onScreen = near.reduce((sum, chosen, part) => sum + chosen.filter((index) => isOnScreen(index, frames[part].west)).length, 0);
  const pointWidth = points.isTrack ? points.width : Math.max(points.width, (LARGE_POINTS.find(([count]) => onScreen < count) || [0, 0])[1]);
  const radius = (Math.round(size * pointWidth) * ratio) / 2;
  const side = 2 * Math.ceil(DIAMOND_SIZE * (radius + 1.5 * ratio)) + 2;
  const places = [];
  const colors = stampsOf(radius, side, hasRing || points.isOnColors ? ratio : 0, points.ring);
  near.forEach((chosen, part) => {
    for (const index of chosen) {
      const x = Math.round((longitude[index] - frames[part].west) / degrees - side / 2);
      const y = Math.round((north - latitude[index]) / degrees - side / 2);
      const color = x > -side && y > -side && x < width && y < height ? colorOf(index) : 0;
      if (color) places.push(colors.columnOf(color), index < points.diamonds ? side : 0, x, y);
    }
  });
  for (let place = places.length - 4; place >= 0; place -= 4) {
    if (place % POINTS_IN_PART === 0) yield;
    context.drawImage(colors.canvas, places[place], places[place + 1], side, side, places[place + 2], places[place + 3], side, side);
  }
}

// Each square is in the middle of its cell, with the `share` of its area. Their sides are whole pixels, so that full ones touch.
function drawSquares(context, { width, height, west, north, degrees }, squares) {
  const [across, down] = [(longitude) => Math.round((longitude - west) / degrees), (latitude) => Math.round((north - latitude) / degrees)];
  for (const { box, color, share } of squares) {
    const [left, top, right, bottom] = [across(box[0]), down(box[3]), across(box[2]), down(box[1])];
    if (left >= width || right <= 0 || top >= height || bottom <= 0) continue;
    const [wide, tall] = [right - left, bottom - top].map((side) => Math.max(1, Math.round(side * Math.sqrt(share))));
    context.fillStyle = color;
    context.fillRect(left + Math.floor((right - left - wide) / 2), top + Math.floor((bottom - top - tall) / 2), wide, tall);
  }
}

export function drawImages(context, { width, height, west, north, degrees }, images, empty) {
  if (images.length && empty) {
    const corner = [(-180 - west) / degrees, (north - 90) / degrees].map(Math.round);
    context.fillStyle = empty;
    context.fillRect(...corner, Math.round(360 / degrees), Math.round(180 / degrees));
  }
  images.forEach(({ image, box, isSmooth = false, squares }) => {
    if (squares) { drawSquares(context, { width, height, west, north, degrees }, squares); return; }
    context.imageSmoothingEnabled = isSmooth;
    const [left, right] = [box[0], box[2]].map((longitude) => Math.round((longitude - west) / degrees));
    const [top, bottom] = [box[3], box[1]].map((latitude) => Math.round((north - latitude) / degrees));
    if (left < width && right > 0 && bottom > 0 && top < height) context.drawImage(image, left, top, right - left, bottom - top);
  });
}

function traceLines(context, { west, north, degrees }, lines) {
  lines.forEach((line) => line.forEach(([longitude, latitude], index) => {
    context[index ? "lineTo" : "moveTo"](Math.round((longitude - west) / degrees), Math.round((north - latitude) / degrees));
  }));
}

// Covers the world with a colour, except inside the rings.
export function drawVeil(context, frame, { color, rings }) {
  context.fillStyle = color;
  context.beginPath();
  traceLines(context, frame, [cornersOf(WORLD), ...rings]);
  context.fill("evenodd");
}

// The lines of the areas, and that of the area `lit` under the pointer. The others are under a veil when one has to be chosen.
export function drawAreas(context, frame, areas, lit, { ink, halo, veil }) {
  const stroke = (lines, width) => {
    context.beginPath();
    traceLines(context, frame, lines);
    [[halo, width + 2], [ink, width]].forEach(([strokeStyle, wide]) => { Object.assign(context, { strokeStyle, lineWidth: wide * frame.ratio }); context.stroke(); });
  };
  if (areas.length) drawVeil(context, frame, { color: veil, rings: lit?.rings || [] });
  stroke(areas.flatMap(({ lines }) => lines), 0.75);
  if (!lit) return;
  if (!areas.length) {
    context.fillStyle = LIT_COLOR;
    context.beginPath();
    traceLines(context, frame, lit.rings);
    context.fill();
  }
  stroke(lit.lines, 2);
}

// The names of the areas, each on the nearest line with room to its middle.
export function drawNames(context, frames, areas, { ink, halo }, font) {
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
