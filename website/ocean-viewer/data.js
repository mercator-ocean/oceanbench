// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Reads the public files: yearly sums (build_viewer_data.py), match-ups and maps.

const BENCHMARK = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/";
const YEARLY_ROOT = `${BENCHMARK}viewer-v2/site-observations-2024-v2.1.0/yearly/`;
const MATCHUPS_ROOT = `${BENCHMARK}viewer-v2/site-observations-2024-v2.1.0/matchups/global/`;
// The models whose new map files are complete. The others keep the present files.
const NEW_MAPS = ["glonet", "glo12", "wenhai"];
const mapsOf = (dataset) =>
  `${BENCHMARK}${NEW_MAPS.includes(dataset) ? `viewer-v2/julien-test-viewer-next/176-1/${dataset}/merged/viewer/` : "rebuild-preview/viewer/data-0.7.0/"}`;

const LAND = 65535;
const PARQUET_FOOTER_BYTES = 60000;
const kept = new Map();

// Runs `read` once for each key. A failed read is forgotten, so that it can be tried again.
function once(key, read) {
  if (!kept.has(key)) {
    const result = read();
    kept.set(key, result);
    result.catch(() => kept.delete(key));
  }
  return kept.get(key);
}

async function fetchFile(address) {
  const response = await fetch(address);
  if (!response.ok) throw new Error(`${address} answered ${response.status}.`);
  return response;
}

const fetchJson = (address) => once(address, async () => (await fetchFile(address)).json());

async function decompressed(response, format) {
  return new Response(response.body.pipeThrough(new DecompressionStream(format))).arrayBuffer();
}

export const loadCatalog = () => fetchJson(`${YEARLY_ROOT}catalog.json`);

/**
 * One table of the yearly files, for example `squared.glonet`, as [cell][start date], or as [cell][lead day]
 * when `part` is "year".
 */
function loadTable(variable, layer, part, table) {
  const address = `${YEARLY_ROOT}${variable}/${layer}/${part}/${table}.bin`;
  return once(address, async () => {
    const bytes = new Uint8Array(await decompressed(await fetchFile(address), "gzip"));
    // The file holds the first byte of every number, then the second byte of every number, and so on.
    const values = new Float32Array(bytes.length / 4);
    const target = new Uint8Array(values.buffer);
    for (let index = 0; index < bytes.length; index += 1) {
      target[(index % values.length) * 4 + Math.floor(index / values.length)] = bytes[index];
    }
    return values;
  });
}

/** Tables of some models: `{ count, squared: { model: table }, error: { model: table } }`. */
export async function loadSums(variable, layer, part, { squared = [], error = [] }) {
  const read = (table) => loadTable(variable, layer, part, table);
  const readAll = async (kind, models) => Object.fromEntries(await Promise.all(models.map(async (name) => [name, await read(`${kind}.${name}`)])));
  const [count, squaredTables, errorTables] = await Promise.all([read("count"), readAll("squared", squared), readAll("error", error)]);
  return { count, squared: squaredTables, error: errorTables };
}

/** The largest errors of the year: `{ model: [observation with its area, start and error] }`. */
export function loadLargestErrors(variable, layer, leadDay) {
  const address = `${YEARLY_ROOT}${variable}/${layer}/${leadDay}/largest.json.gz`;
  return once(address, async () => JSON.parse(new TextDecoder().decode(await decompressed(await fetchFile(address), "gzip"))));
}

/** The map files of one model and variable for a start date and lead day. Tiles are loaded when they are drawn. */
export function openField(dataset, variable, startDate, leadDay) {
  return once(`${dataset}/${variable}/${startDate}/${leadDay}`, async () => {
    const manifest = await fetchJson(`${mapsOf(dataset)}${dataset}.viewer-manifest.json`);
    const { scale_factor: scale, add_offset: offset } = manifest.variables[variable];
    const start = manifest.start_dates.indexOf(startDate);
    const lead = manifest.lead_days.indexOf(leadDay);
    if (start < 0 || lead < 0) return null;
    const cellDegrees = 360 / manifest.levels[0].longitude_size;
    const levels = await Promise.all(
      manifest.levels.map(async ({ level, latitude_size: rows, longitude_size: columns }) => {
        const folder = `${mapsOf(dataset)}${dataset}.zarr/level/${level}/${variable}/`;
        const { chunks, filters } = await fetchJson(`${folder}.zarray`);
        const [tileRows, tileColumns] = chunks.slice(2);
        const isDelta = Boolean(filters?.some((filter) => filter.id === "delta"));
        const address = (row, column) => `${folder}${start}.${lead}.${row}.${column}`;
        return { degrees: cellDegrees * 2 ** level, rows, columns, tileRows, tileColumns, isDelta, address, tiles: new Map() };
      }),
    );
    const { minimum_longitude: west, minimum_latitude: south } = manifest.bounds;
    return { west: west - cellDegrees / 2, south: south - cellDegrees / 2, levels, scale, offset, pending: 0 };
  });
}

async function readTile(level, row, column) {
  const response = await fetch(level.address(row, column));
  if (response.status === 403 || response.status === 404) return null;
  if (!response.ok) throw new Error(`${response.url} answered ${response.status}.`);
  const values = new Uint16Array(await decompressed(response, "deflate"));
  if (level.isDelta) for (let index = 1; index < values.length; index += 1) values[index] += values[index - 1];
  return values;
}

/**
 * Function giving the value of a field at a position, NaN on land and while its tile is not there.
 * Reads the coarsest level that is fine enough, and calls `onLoad` or `onError` when a new tile ends.
 */
export function fieldReader(field, degreesPerPixel, onLoad, onError) {
  const finer = field.levels.filter((level) => level.degrees <= degreesPerPixel).length;
  const wanted = field.levels[Math.max(0, finer - 1)];
  const usable = field.levels.slice(field.levels.indexOf(wanted));
  const request = (level, number, row, column) => {
    level.tiles.set(number, null);
    field.pending += 1;
    readTile(level, row, column).then(
      (values) => { field.pending -= 1; level.tiles.set(number, values); onLoad(); },
      (error) => { field.pending -= 1; level.tiles.delete(number); onError(error); },
    );
  };
  return (longitude, latitude) => {
    for (const level of usable) {
      const column = Math.floor((longitude - field.west) / level.degrees) % level.columns;
      const row = Math.floor((latitude - field.south) / level.degrees);
      if (row < 0 || row >= level.rows) return NaN;
      const [tileRow, tileColumn] = [Math.floor(row / level.tileRows), Math.floor(column / level.tileColumns)];
      const number = tileRow * level.columns + tileColumn;
      const tile = level.tiles.get(number);
      if (tile) {
        const value = tile[(row % level.tileRows) * level.tileColumns + (column % level.tileColumns)];
        return value === LAND ? NaN : value * field.scale + field.offset;
      }
      if (tile === undefined && level === wanted) request(level, number, tileRow, tileColumn);
    }
    return NaN;
  };
}

async function openParquet(address) {
  const { asyncBufferFromUrl, parquetMetadataAsync } = await import("./vendor/hyparquet.js");
  const file = await asyncBufferFromUrl({ url: address });
  const metadata = await parquetMetadataAsync(file, { initialFetchSize: PARQUET_FOOTER_BYTES });
  const description = JSON.parse(metadata.key_value_metadata.find(({ key }) => key === "oceanbench").value);
  return { file, metadata, description };
}

async function readPart(address, variable, leadDay, layer, columns) {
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
  const inUnits = ([name, column]) => [name, steps[name] ? Float32Array.from(column, (value) => (value === null ? NaN : value * steps[name])) : column];
  return { rows, checksum, ...Object.fromEntries(Object.entries(values).map(inUnits)) };
}

/** Observations of one start date, lead day and layer, with the errors of each model, or null without any. */
export async function loadMatchups(models, variable, layer, startDate, leadDay) {
  const read = (folder, columns) => {
    const address = `${MATCHUPS_ROOT}${folder}/${startDate}/${variable}.parquet`;
    return once(`${address}/${leadDay}/${layer}`, () => readPart(address, variable, leadDay, layer, columns));
  };
  const [observations, ...errors] = await Promise.all([
    read("observations", ["latitude", "longitude", "depth", "time", "observation", "platform", "instrument"]),
    ...models.map((model) => read(`errors/${model}`, ["error"])),
  ]);
  if (!observations) return null;
  if (errors.some((part) => part && part.checksum !== observations.checksum)) {
    throw new Error("The errors were not computed with these observations.");
  }
  return { ...observations, errors: Object.fromEntries(models.map((model, index) => [model, errors[index]?.error])) };
}
