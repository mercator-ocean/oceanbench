// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// The canvases of the maps. A map that moves only moves what is painted. Once it rests, its new place is painted in parts on a canvas
// that nobody sees, which then takes the place of the other one. Below lies the whole world in small, so that no edge is ever empty.

import { inParts } from "./rest.js";
import { Layer } from "./vendor/openlayers.js";

// Twice around the world: its middle is at most 180 degrees from that of the map, which never shows more than one world.
const SMALL_WORLD = { width: 2160, height: 540, degrees: 1 / 3, ratio: 1, west: -360, north: 90 };
// The browser needs long to show a canvas of this size, so it waits until the picture has not changed for some time.
const SMALL_MILLISECONDS = 300;

/** The parts of the world in a box that can cross the 180 degree line: `{ shift, box }`, `shift` degrees west of where they are drawn. */
export function worldsIn([west, south, east, north]) {
  const [first, last] = [west, east].map((longitude) => Math.floor((longitude + 180) / 360));
  return Array.from({ length: last - first + 1 }, (_, index) => 360 * (first + index))
    .map((shift) => ({ shift, box: [Math.max(-180, west - shift), south, Math.min(180, east - shift), north] }))
    .filter(({ box }) => box[2] > box[0]);
}

const newCanvas = (parent) => ({ canvas: parent.appendChild(document.createElement("canvas")), painted: null });

function* paintCanvas(target, frame, paint, side) {
  const { canvas } = target;
  const { width, height, west, north, degrees } = frame;
  if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
  target.painted = frame;
  const worlds = worldsIn([west, north - height * degrees, west + width * degrees, north]);
  yield* paint(canvas.getContext("2d", { alpha: false }), worlds.map(({ shift, box }) => ({ ...frame, shift, box, west: west - shift })), side, frame === SMALL_WORLD);
}

/**
 * The layer of a map, with a canvas for each of the `sides()`, `[{ from, to }]`, their parts of the width.
 * `paint(context, frames, side, isSmall)` paints a side in parts, with one frame for each world on the screen. `onPlace` is called when the map has another place.
 */
export function createCanvasLayer(sides, paint, onPlace) {
  // OpenLayers draws the next layers into a canvas that it gets, so it gets an element around these.
  const element = Object.assign(document.createElement("div"), { className: "picture" });
  const layers = [0, 1].map(() => {
    const box = element.appendChild(Object.assign(document.createElement("div"), { hidden: true }));
    return { box, small: newCanvas(box), shown: newCanvas(box), next: newCanvas(box) };
  });
  let frame = null;
  const move = () => layers.forEach(({ small, shown, next }) => [small, shown, next].forEach(({ canvas, painted }) => {
    if (!painted) return;
    const { width, west, north, degrees, ratio } = frame;
    const around = painted === SMALL_WORLD ? 360 * Math.floor((west + (width / 2) * degrees + 180) / 360) : 0;
    const [x, y] = [painted.west + around - west, north - painted.north].map((distance) => distance / degrees / ratio);
    canvas.style.transform = `translate(${x}px, ${y}px) scale(${painted.degrees / degrees / ratio})`;
  }));
  const layer = new Layer({
    render: ({ size, viewState: { center, resolution } }) => {
      const ratio = window.devicePixelRatio;
      const [width, height] = size.map((length) => Math.round(length * ratio));
      const degrees = resolution / ratio;
      const now = { width, height, degrees, ratio, west: center[0] - (width / 2) * degrees, north: center[1] + (height / 2) * degrees };
      if (frame && Object.keys(now).every((key) => now[key] === frame[key])) return element;
      frame = now;
      move();
      onPlace();
      return element;
    },
  });
  // Moves the line between the two sides.
  const clip = () => sides().forEach(({ from, to }, index) => { layers[index].box.style.clipPath = `inset(0 ${100 * (1 - to)}% 0 ${100 * from}%)`; });
  return {
    layer, clip,
    frame: () => frame,
    * paint() { if (frame) for (const [index, side] of sides().entries()) yield* paintCanvas(layers[index].next, frame, paint, side); },
    * paintSmall() { for (const [index, side] of sides().entries()) yield* paintCanvas(layers[index].small, SMALL_WORLD, paint, side); if (frame) move(); },
    /** Shows what was painted last. */
    swap: () => {
      if (!frame) return;
      const count = sides().length;
      layers.forEach((one, index) => {
        one.box.hidden = index >= count;
        if (index < count) [one.shown, one.next] = [one.next, one.shown];
        one.shown.canvas.style.visibility = "";
        one.next.canvas.style.visibility = "hidden";
      });
      clip();
      move();
    },
  };
}

/** Paints all of `panes()` together, so that they change in the same picture. The returned function asks for it, `isNew` when more than the place has changed. */
export function createPainter(panes) {
  let [asked, answered, isSmallDue, isPainting, isSoon, smallTimer] = [0, 0, false, false, false, 0];
  const paint = async () => {
    if (isPainting) return;
    isPainting = true;
    try {
      while (answered !== asked || isSmallDue) {
        const isSmall = answered === asked;
        answered = asked;
        const shown = panes();
        const frames = shown.map((pane) => pane.frame());
        const isHere = () => shown.length === panes().length && shown.every((pane, index) => pane.frame() === frames[index]);
        const parts = (function* paintAll() { for (const pane of shown) yield* isSmall ? pane.paintSmall() : pane.paint(); return true; }());
        const isPainted = await inParts(parts, () => (isSmall ? answered === asked : isHere()));
        if (isPainted && isSmall) isSmallDue = false;
        else if (isPainted) shown.forEach((pane) => pane.swap());
      }
    } finally { isPainting = false; }
  };
  const paintSoon = () => {
    if (isSoon) return;
    isSoon = true;
    requestAnimationFrame(() => { isSoon = false; paint().catch(console.warn); });
  };
  return (isNew = true) => {
    asked += 1;
    paintSoon();
    if (!isNew) return;
    clearTimeout(smallTimer);
    smallTimer = setTimeout(() => { isSmallDue = true; paintSoon(); }, SMALL_MILLISECONDS);
  };
}
