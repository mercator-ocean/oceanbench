// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Work that takes time waits while the map moves, and goes on in small parts, so that the page can answer in between.

const PART_MILLISECONDS = 8;
const HIDDEN_MILLISECONDS = 100;

let isMoving = false;
export const setMoving = (value) => { isMoving = value; };

/** Before the next picture. A page in the background draws nothing, so it does not wait for it. */
export const nextPicture = () => new Promise((resolve) => {
  requestAnimationFrame(resolve);
  setTimeout(resolve, HIDDEN_MILLISECONDS);
});

/** Runs a generator to its end, a part of it in each picture. Returns its value, or nothing once it is not wanted any more. */
export async function inParts(parts, isWanted = () => true) {
  let end = performance.now() + PART_MILLISECONDS;
  while (isWanted()) {
    if (isMoving || performance.now() > end) {
      await nextPicture();
      end = performance.now() + PART_MILLISECONDS;
    } else {
      const { done, value } = parts.next();
      if (done) return value;
    }
  }
  return undefined;
}
