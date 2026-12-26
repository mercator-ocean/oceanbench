// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Reads and unpacks the public files, and compares the errors of two models. data.js runs this file in a worker, so that the page can answer meanwhile.

const PARQUET_FOOTER_BYTES = 60000;
// A browser that does not tell its memory counts as a phone.
const HAS_ROOM = (globalThis.navigator?.deviceMemory || 4) >= 8;

/** Keeps the values that were used last: at most `size`, which is `onPhone`, or `onLaptop` where there is more memory. */
export function createMemory(onPhone, onLaptop) {
  const values = new Map();
  const size = HAS_ROOM ? onLaptop : onPhone;
  const forget = (key) => values.delete(key);
  const keep = (key, value) => {
    forget(key);
    values.set(key, value);
    if (values.size > size) forget(values.keys().next().value);
    return value;
  };
  return { size, keep, forget, get: (key) => (values.has(key) ? keep(key, values.get(key)) : undefined) };
}

const files = createMemory(120, 480);
// The speed of the line is that of the last seconds of reading, and of enough bits to tell.
const SPEED_SECONDS = 4;
const FEWEST_BITS = 8e5;

/** Runs `read` once for each key as long as `memory` keeps the answer. A failed read is forgotten, so that it can be tried again. */
export function once(key, read, memory = files) {
  const known = memory.get(key);
  if (known) return known;
  const result = memory.keep(key, read());
  result.catch(() => memory.forget(key));
  return result;
}

export async function fetchFile(address, options) {
  const response = await fetch(address, options);
  if (!response.ok) throw Object.assign(new Error(`${address} answered ${response.status}.`), { status: response.status });
  return response;
}

async function decompressed(response, format) {
  return new Response(response.body.pipeThrough(new DecompressionStream(format))).arrayBuffer();
}

// The bytes read so far and the time with a read under way, the older ones counting less.
const line = { reads: 0, start: 0, bits: 0, seconds: 0 };
async function measured(address, format, options) {
  if (!line.reads) line.start = performance.now();
  line.reads += 1;
  try {
    const response = await fetchFile(address, options);
    const content = await decompressed(response, format);
    line.bits += 8 * Number(response.headers.get("content-length"));
    return content;
  } finally {
    line.reads -= 1;
    if (!line.reads) line.seconds += (performance.now() - line.start) / 1000;
    if (line.seconds > SPEED_SECONDS) [line.bits, line.seconds] = [line.bits / 2, line.seconds / 2];
  }
}

async function openParquet(address) {
  const { asyncBufferFromUrl, parquetMetadataAsync } = await import("./vendor/hyparquet.js");
  // A browser can keep a cut answer of a page that was left too early, and give it to the next page.
  const file = await asyncBufferFromUrl({ url: address, requestInit: { cache: "no-store" } });
  const metadata = await parquetMetadataAsync(file, { initialFetchSize: PARQUET_FOOTER_BYTES });
  const description = JSON.parse(metadata.key_value_metadata.find(({ key }) => key === "oceanbench").value);
  return { file, metadata, description };
}

export const readers = {
  /** The errors of two models compared in every cell. */
  compared: async (...given) => (await import("./statistics.js")).compareModels(...given),

  /** A table of numbers. */
  async floats(address) {
    const bytes = new Uint8Array(await measured(address, "gzip"));
    // The file holds the first byte of every number, then the second byte of every number, and so on.
    const values = new Float32Array(bytes.length / 4);
    const target = new Uint8Array(values.buffer);
    for (let place = 0; place < 4; place += 1) {
      for (let index = 0; index < values.length; index += 1) target[index * 4 + place] = bytes[place * values.length + index];
    }
    return values;
  },

  /** The columns of a block of positions. */
  async columns(block, count) {
    const bytes = new Uint8Array(await decompressed(new Response(block), "gzip"));
    const rows = bytes.length / count / 2;
    // Each column has the low bytes of its numbers, then their high bytes.
    return Array.from({ length: count }, (_, column) => Uint16Array.from({ length: rows }, (__, row) => bytes[2 * column * rows + row] + 256 * bytes[(2 * column + 1) * rows + row]));
  },

  /** What `instrumentsOf` gives for a file with `columnCount` columns. */
  async instruments(address, columnCount, ...given) {
    const { instrumentsOf } = await import("./statistics.js");
    const columns = await once(address, async () => readers.columns(await (await fetchFile(address)).arrayBuffer(), columnCount));
    return instrumentsOf(columns, ...given);
  },

  /** The values of a tile of a map, null when the model has no such tile. */
  async tile(address, signal) {
    const content = await measured(address, "deflate", { signal }).catch((error) => { if ([403, 404].includes(error.status)) return null; throw error; });
    if (!content) return null;
    const values = new Uint16Array(content);
    // The files hold the steps from one value to the next.
    for (let index = 1; index < values.length; index += 1) values[index] += values[index - 1];
    return values;
  },

  /** The measured speed of the line in bits per second, null before enough is read. */
  speed: async () => (line.bits < FEWEST_BITS || !line.seconds ? null : line.bits / line.seconds),

  /** Some columns of the match-ups of one lead day and layer, null without any. */
  async matchups(address, leadDay, layer, columns) {
    const { decompressZstandard, parquetRead } = await import("./vendor/hyparquet.js");
    const { file, metadata, description } = await once(address, () => openParquet(address));
    const number = description.parts.findIndex((part) => part.lead_day === leadDay && part.layer === layer);
    if (number < 0) return null;
    const rowStart = metadata.row_groups.slice(0, number).reduce((rows, group) => rows + Number(group.num_rows), 0);
    const { rows, checksum } = description.parts[number];
    const values = Object.fromEntries(columns.map((name) => [name, new Array(rows)]));
    await parquetRead({
      file, metadata, columns, rowStart, rowEnd: rowStart + rows,
      compressors: { ZSTD: (input, length) => decompressZstandard(input, new Uint8Array(length)) },
      onChunk: ({ columnName, columnData, rowStart: first }) => {
        columnData.forEach((value, index) => { values[columnName][first - rowStart + index] = value; });
      },
    });
    const steps = description.steps;
    const inUnits = ([name, column]) => {
      if (!steps[name]) return [name, column];
      const numbers = new Float32Array(rows).fill(NaN);
      column.forEach((value, index) => { if (value !== null) numbers[index] = value * steps[name]; });
      return [name, numbers];
    };
    return { rows, checksum, ...Object.fromEntries(Object.entries(values).map(inUnits)) };
  },
};

if (globalThis.WorkerGlobalScope) {
  const stops = new Map();
  // A number without a name stops the read with that number.
  globalThis.onmessage = async ({ data: [number, name, given] }) => {
    if (!name) { stops.get(number)?.abort(); return; }
    const stop = new AbortController();
    if (name === "tile") stops.set(number, stop);
    try {
      const value = await readers[name](...given, ...(name === "tile" ? [stop.signal] : []));
      globalThis.postMessage([number, value], ArrayBuffer.isView(value) ? [value.buffer] : []);
    } catch ({ message }) { globalThis.postMessage([number, null, message]); } finally { stops.delete(number); }
  };
}
