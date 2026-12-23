// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The land as filled shapes with a coast line. Corners closer together than one pixel are left out, once for each scale of the map.

import { WORLD } from "./variables.js";

// Below this step, in degrees, all corners are drawn.
const SMALLEST_STEP = 0.03;
const COAST_PIXELS = 0.7;
// Degrees per pixel above which the coast has no line of its own: it would hide the small seas, and takes most of the time.
const LINE_RESOLUTION = 0.1;

// A ring of the file holds the steps between its corners, in hundredths of a degree.
function cornersIn(steps) {
  const corner = [0, 0];
  return Array.from({ length: steps.length / 2 }, (_, index) => {
    corner[0] += steps[2 * index];
    corner[1] += steps[2 * index + 1];
    return [corner[0] / 100, corner[1] / 100];
  });
}

const isOnEdge = ([longitude, latitude]) => Math.abs(longitude) === 180 || latitude === -90;

/** The corners of a ring that are at least `step` degrees apart, without those that are nearer. The edges of the world stay. */
export function thinned(corners, step) {
  let last = null;
  return corners.filter((corner) => {
    const isKept = !last || isOnEdge(corner) || Math.abs(corner[0] - last[0]) >= step || Math.abs(corner[1] - last[1]) >= step;
    if (isKept) last = corner;
    return isKept;
  });
}

// The land of a polygon, and its coast without the lines along the edges of the world.
function pathsOf(rings) {
  const [land, coast] = [new Path2D(), new Path2D()];
  rings.forEach((ring) => {
    land.moveTo(...ring[0]);
    coast.moveTo(...ring[0]);
    [...ring.slice(1), ring[0]].forEach((corner, index) => {
      land.lineTo(...corner);
      coast[isOnEdge(corner) && isOnEdge(ring[index]) ? "moveTo" : "lineTo"](...corner);
    });
  });
  return { land, coast };
}

function boxOf(corners) {
  const box = [Infinity, Infinity, -Infinity, -Infinity];
  corners.forEach(([longitude, latitude]) => {
    [box[0], box[1]] = [Math.min(box[0], longitude), Math.min(box[1], latitude)];
    [box[2], box[3]] = [Math.max(box[2], longitude), Math.max(box[3], latitude)];
  });
  return box;
}

/**
 * Reads the polygons of the file, and returns `draw(context, frame, colors)`. `frame` is the part of the world on the screen:
 * its `box`, and `west`, `north` and `degrees`, the size of a pixel of the canvas, of which `ratio` make one of the page.
 */
export function readLand(polygons) {
  const shapes = polygons.map((polygon) => polygon.map(cornersIn)).map((rings) => ({ rings, box: boxOf(rings[0]) }));
  const ofSteps = new Map();
  // Seen from far, all polygons are one path, because each one that is drawn alone takes time. Seen from near, most of them are not on the screen.
  const shapesAt = (step) => {
    if (!ofSteps.has(step)) {
      const parts = step ? [{ rings: shapes.flatMap(({ rings }) => rings.map((ring) => thinned(ring, step)).filter((ring) => ring.length > 2)), box: WORLD }] : shapes;
      ofSteps.set(step, parts.map(({ rings, box }) => ({ box, ...pathsOf(rings) })));
    }
    return ofSteps.get(step);
  };
  return (context, { west, north, degrees, ratio, box }, colors) => {
    const shown = shapesAt(degrees < SMALLEST_STEP ? 0 : 2 ** Math.floor(Math.log2(degrees)))
      .filter(({ box: [left, bottom, right, top] }) => left <= box[2] && right >= box[0] && bottom <= box[3] && top >= box[1]);
    // The edges of the world are at whole pixels, so that two worlds touch without a line between them.
    const [left, right] = [-180, 180].map((longitude) => Math.round((longitude - west) / degrees));
    context.save();
    context.transform((right - left) / 360, 0, 0, -1 / degrees, (left + right) / 2, north / degrees);
    context.fillStyle = colors.land;
    shown.forEach(({ land }) => context.fill(land, "evenodd"));
    if (degrees * ratio < LINE_RESOLUTION) {
      Object.assign(context, { strokeStyle: colors.coast, lineWidth: COAST_PIXELS * ratio * degrees });
      shown.forEach(({ coast }) => context.stroke(coast));
    }
    context.restore();
  };
}
