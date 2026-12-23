// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

const SWIPE_STEP = 0.02;
// Pixels from the line to the box of a model, and from there to the side of the map or to another box.
const [BOX_GAP, BOX_MARGIN] = [10, 8];

/**
 * The line between two pictures with its `handle`, and the `boxes` of the two models on both sides of it, or in the corners of two maps.
 * `isShown()` tells whether the line is there, `tops()` gives the top of each map when they are one below the other, else null.
 * `onChange(share)` gets the place of the line, as a share of the width, and `onPlace` is called when the boxes move.
 */
export function createSwipe({ element, handle, boxes, neighbours }, { isShown, tops, onChange, onPlace }) {
  let share = 0.5;
  let isMoved = false;
  let measured = { widths: [0, 0], free: [0, 0] };

  const placeBelow = (mapTops) => boxes.forEach((box, index) => {
    box.classList.add("low");
    const gap = box.offsetWidth < element.clientWidth ? BOX_GAP : 0;
    // The second box stays below the first one, which is high when the text is large.
    const top = Math.max(index && boxes[0].offsetHeight + gap, mapTops[index] + element.offsetTop + gap - box.offsetTop);
    Object.assign(box.style, { visibility: "", transform: `translate(${gap}px, ${top}px)` });
  });
  // A box without room on its side is hidden, it would only stand on the other model.
  const placeBeside = () => {
    const width = element.clientWidth;
    const line = (isShown() ? share : 0.5) * width;
    const spans = measured.widths.map((wide, index) => (index ? [line + BOX_GAP, line + BOX_GAP + wide] : [line - BOX_GAP - wide, line - BOX_GAP]));
    const hasRoom = spans.map(([left, right]) => left >= 0 && right <= width);
    const isLow = spans.some(([left, right], index) => hasRoom[index] && (left < measured.free[0] || right > measured.free[1]));
    boxes.forEach((box, index) => {
      Object.assign(box.style, { visibility: hasRoom[index] ? "" : "hidden", transform: `translateX(${Math.round(spans[index][0])}px)` });
      box.classList.toggle("low", isLow);
    });
  };
  const place = () => {
    onPlace();
    if (tops()) placeBelow(tops());
    else placeBeside();
  };
  const measure = () => {
    const middle = element.clientWidth / 2;
    const beside = neighbours.filter(({ offsetTop, offsetWidth }) => offsetWidth && offsetTop < element.clientHeight / 2);
    const [left, right] = [beside.filter(({ offsetLeft }) => offsetLeft < middle), beside.filter(({ offsetLeft }) => offsetLeft >= middle)];
    measured = {
      widths: boxes.map(({ offsetWidth }) => offsetWidth),
      free: [Math.max(0, ...left.map(({ offsetLeft, offsetWidth }) => offsetLeft + offsetWidth)) + BOX_MARGIN,
        Math.min(...right.map(({ offsetLeft }) => offsetLeft), 2 * middle) - BOX_MARGIN],
    };
    place();
  };
  const observer = new ResizeObserver(measure);
  [element, ...boxes, ...neighbours].forEach((one) => observer.observe(one));

  const moveTo = (value) => {
    share = Math.max(0, Math.min(1, value));
    place();
    handle.style.left = `${100 * share}%`;
    handle.setAttribute("aria-valuenow", Math.round(100 * share));
    onChange(share);
  };
  const moveByReader = (value) => { isMoved = true; moveTo(value); };
  handle.addEventListener("pointerdown", (event) => { handle.setPointerCapture(event.pointerId); handle.focus({ preventScroll: true }); event.preventDefault(); });
  handle.addEventListener("pointermove", ({ pointerId, clientX }) => {
    if (!handle.hasPointerCapture(pointerId)) return;
    const { left, width } = element.getBoundingClientRect();
    moveByReader((clientX - left) / width);
  });
  handle.addEventListener("keydown", (event) => {
    const next = { ArrowLeft: share - SWIPE_STEP, ArrowDown: share - SWIPE_STEP, ArrowRight: share + SWIPE_STEP, ArrowUp: share + SWIPE_STEP, Home: 0, End: 1 }[event.key];
    if (next === undefined) return;
    moveByReader(next);
    event.preventDefault();
  });

  return {
    /** Moves the line, until the reader has moved it. */
    suggest: (value) => { if (!isMoved) moveTo(value); },
    refresh: () => moveTo(share),
  };
}
