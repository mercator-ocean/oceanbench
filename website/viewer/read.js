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
  if (!response.ok) throw new Error(`${address} answered ${response.status}.`);
  return response;
}

async function decompressed(response, format) {
  return new Response(response.body.pipeThrough(new DecompressionStream(format))).arrayBuffer();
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
    const bytes = new Uint8Array(await decompressed(await fetchFile(address), "gzip"));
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
  async tile(address) {
    const response = await fetch(address);
    if (response.status === 403 || response.status === 404) return null;
    if (!response.ok) throw new Error(`${address} answered ${response.status}.`);
    const values = new Uint16Array(await decompressed(response, "deflate"));
    // The files hold the steps from one value to the next.
    for (let index = 1; index < values.length; index += 1) values[index] += values[index - 1];
    return values;
  },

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
  globalThis.onmessage = async ({ data: [number, name, given] }) => {
    try {
      const value = await readers[name](...given);
      globalThis.postMessage([number, value], ArrayBuffer.isView(value) ? [value.buffer] : []);
    } catch ({ message }) { globalThis.postMessage([number, null, message]); }
  };
}
