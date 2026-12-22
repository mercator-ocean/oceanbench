// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Reads the public files: yearly sums (build_viewer_data.py), match-ups and maps.

import { imageOf } from "./scales.js";

const BENCHMARK = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/";
const YEARLY_ROOT = `${BENCHMARK}viewer-v2/site-observations-2024-v2.1.0/yearly/`;
const MATCHUPS_ROOT = `${BENCHMARK}viewer-v2/site-observations-2024-v2.1.0/matchups/global/`;
// The runs that made the maps. All others come from the first one.
const MAP_RUNS = { xihe: "180-1", langya: "180-1", hclimrep: "180-1", glo12_persistence: "181-1" };
const mapsOf = (dataset) => `${BENCHMARK}viewer-v2/julien-test-viewer-next/${MAP_RUNS[dataset] || "176-1"}/${dataset}/merged/viewer/`;

const LAND = 65535;
const LARGEST_SPEED = 10;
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

/** The description of the maps of one model, with the size of the tiles of each level, which is the same for all variables. */
export const loadManifest = (dataset) => once(dataset, async () => {
  const manifest = await fetchJson(`${mapsOf(dataset)}${dataset}.viewer-manifest.json`);
  const [variable] = Object.keys(manifest.variables);
  const arrays = await Promise.all(manifest.levels.map(({ level }) => fetchJson(`${mapsOf(dataset)}${dataset}.zarr/level/${level}/${variable}/.zarray`)));
  return { ...manifest, levels: manifest.levels.map((level, index) => ({ ...level, tileSize: arrays[index].chunks.slice(2) })) };
});

/** The map files of one model and variable for a start date and lead day. Tiles are loaded when they are drawn. */
export function openField(dataset, variable, startDate, leadDay) {
  return once(`${dataset}/${variable}/${startDate}/${leadDay}`, async () => {
    if (Array.isArray(variable)) return speedField(await Promise.all(variable.map((name) => openField(dataset, name, startDate, leadDay))));
    const manifest = await loadManifest(dataset);
    const { scale_factor: scale, add_offset: offset } = manifest.variables[variable];
    const start = manifest.start_dates.indexOf(startDate);
    // A model that keeps the same field on all days has it in the files only once.
    const lead = manifest.constant_lead_days?.includes(leadDay) ? 0 : manifest.lead_days.indexOf(leadDay);
    if (start < 0 || lead < 0) return null;
    const cellDegrees = 360 / manifest.levels[0].longitude_size;
    const levels = manifest.levels.map(({ level, latitude_size: rows, longitude_size: columns, tileSize: [tileRows, tileColumns] }) => {
      const address = (row, column) => `${mapsOf(dataset)}${dataset}.zarr/level/${level}/${variable}/${start}.${lead}.${row}.${column}`;
      return { degrees: cellDegrees * 2 ** level, rows, columns, tileRows, tileColumns, address, tiles: new Map() };
    });
    const { minimum_longitude: west, minimum_latitude: south } = manifest.bounds;
    return { west: west - cellDegrees / 2, south: south - cellDegrees / 2, levels, scale, offset };
  });
}

/** The speed of a current as a field, from the fields of its two components on one grid. */
export function speedField([east, north]) {
  if (!east || !north) return null;
  const scale = LARGEST_SPEED / (LAND - 1);
  const levels = east.levels.map((level, index) => ({
    ...level,
    tiles: new Map(),
    read: async (_, row, column) => {
      const parts = [level, north.levels[index]];
      const [first, second] = await Promise.all(parts.map((part) => requestTile(part, { row, column, number: row * part.columns + column })));
      if (!first || !second) return null;
      return first.map((value, cell) => (value === LAND || second[cell] === LAND ? LAND
        : Math.min(LAND - 1, Math.round(Math.hypot(value * east.scale + east.offset, second[cell] * north.scale + north.offset) / scale))));
    },
  }));
  return { ...east, levels, scale, offset: 0 };
}

async function readTile(level, row, column) {
  const response = await fetch(level.address(row, column));
  if (response.status === 403 || response.status === 404) return null;
  if (!response.ok) throw new Error(`${response.url} answered ${response.status}.`);
  const values = new Uint16Array(await decompressed(response, "deflate"));
  // The files hold the steps from one value to the next.
  for (let index = 1; index < values.length; index += 1) values[index] += values[index - 1];
  return values;
}

// The coarsest level that is fine enough.
const levelOf = (field, degreesPerPixel) => field.levels[Math.max(0, field.levels.filter((level) => level.degrees <= degreesPerPixel).length - 1)];

// Numbers of the tiles of a level that touch a box.
function tilesIn(field, level, [west, south, east, north]) {
  const [height, width] = [level.tileRows * level.degrees, level.tileColumns * level.degrees];
  const numbers = (first, last, count) => {
    const [from, to] = [Math.max(0, Math.floor(first)), Math.min(count - 1, Math.floor(last))];
    return Array.from({ length: Math.max(0, to - from + 1) }, (_, index) => from + index);
  };
  const rows = numbers((south - field.south) / height, (north - field.south) / height, Math.ceil(level.rows / level.tileRows));
  const columns = numbers((west - field.west) / width, (east - field.west) / width, Math.ceil(level.columns / level.tileColumns));
  return rows.flatMap((row) => columns.map((column) => ({ row, column, number: row * level.columns + column })));
}

// A tile is a promise while it is read, then its values, or null when the model has no such tile.
function requestTile(level, { row, column, number }) {
  if (!level.tiles.has(number)) {
    const reading = (level.read || readTile)(level, row, column);
    level.tiles.set(number, reading);
    reading.then((values) => level.tiles.set(number, values), () => level.tiles.delete(number));
  }
  return level.tiles.get(number);
}

// Value of one level at a position: NaN on land, undefined while its tile is not there.
function valueIn(field, level, longitude, latitude) {
  const column = (Math.floor((longitude - field.west) / level.degrees) + level.columns) % level.columns;
  const row = Math.floor((latitude - field.south) / level.degrees);
  if (row < 0 || row >= level.rows) return NaN;
  const tile = level.tiles.get(Math.floor(row / level.tileRows) * level.columns + Math.floor(column / level.tileColumns));
  if (tile === null) return NaN;
  if (!(tile instanceof Uint16Array)) return undefined;
  const value = tile[(row % level.tileRows) * level.tileColumns + (column % level.tileColumns)];
  return value === LAND ? NaN : value * field.scale + field.offset;
}

/** Loads the coarsest level of a field in boxes. */
export const loadCoarsest = (field, boxes) => Promise.all(boxes.flatMap((box) => tilesIn(field, field.levels.at(-1), box)).map((tile) => requestTile(field.levels.at(-1), tile)));

/** The values of a field in boxes, where `isWanted(longitude, latitude)`, from the coarsest level whatever the zoom. */
export async function valuesInside(field, boxes, isWanted) {
  const level = field.levels.at(-1);
  await loadCoarsest(field, boxes);
  const valuesOf = ([west, south, east, north]) => {
    const [rows, columns] = [north - south, east - west].map((size) => Math.max(1, Math.round((2 * size) / level.degrees)));
    return Array.from({ length: rows * columns }, (_, cell) => (
      [west + (((cell % columns) + 0.5) * (east - west)) / columns, south + ((Math.floor(cell / columns) + 0.5) * (north - south)) / rows]))
      .filter((position) => isWanted(...position)).map((position) => valueIn(field, level, ...position)).filter(Number.isFinite);
  };
  return boxes.flatMap(valuesOf);
}

/** Value of a field at a position, NaN on land and while its tile is not there. */
export function fieldValue(field, degreesPerPixel, longitude, latitude) {
  for (let index = field.levels.indexOf(levelOf(field, degreesPerPixel)); index < field.levels.length; index += 1) {
    const value = valueIn(field, field.levels[index], longitude, latitude);
    if (value !== undefined) return value;
  }
  return NaN;
}

// The average of the field over a cell of `degrees`, from nine positions. Land does not count.
function averageAround(field, level, longitude, latitude, degrees) {
  let [sum, count] = [0, 0];
  for (let part = 0; part < 9; part += 1) {
    const value = valueIn(field, level, longitude + (((part % 3) - 1) * degrees) / 3, latitude + ((Math.floor(part / 3) - 1) * degrees) / 3);
    if (!Number.isNaN(value)) { sum += value; count += 1; }
  }
  return sum / count;
}

/**
 * The first field minus the second one, as a field on the coarser of both grids, with values up to `limit`.
 * Each cell takes the average of the finer field over it. With `isCentered` the average difference over their common ocean is removed.
 * `valuesAt(degreesPerPixel, longitude, latitude)` gives the two values that were compared.
 */
export async function differenceField(first, second, limit, isCentered) {
  const [grid, other] = first.levels[0].degrees >= second.levels[0].degrees ? [first, second] : [second, first];
  const sign = grid === first ? 1 : -1;
  const [scale, offset] = [(2 * limit) / (LAND - 1), -limit];
  const differences = async (level, row, column) => {
    const fine = levelOf(other, level.degrees * 1.01);
    const [west, south] = [grid.west + column * level.tileColumns * level.degrees, grid.south + row * level.tileRows * level.degrees];
    const box = [west, south, west + level.tileColumns * level.degrees, south + level.tileRows * level.degrees];
    const values = await requestTile(level, { row, column, number: row * level.columns + column });
    await Promise.all(tilesIn(other, fine, box).map((tile) => requestTile(fine, tile)));
    const result = new Float32Array(values ? values.length : 0).fill(NaN);
    for (let cell = 0; cell < result.length; cell += 1) {
      if (values[cell] === LAND) continue;
      const longitude = west + ((cell % level.tileColumns) + 0.5) * level.degrees;
      const latitude = south + (Math.floor(cell / level.tileColumns) + 0.5) * level.degrees;
      result[cell] = sign * (values[cell] * grid.scale + grid.offset - averageAround(other, fine, longitude, latitude, level.degrees));
    }
    return result;
  };
  const average = async () => {
    const level = grid.levels[grid.levels.length - 1];
    let [sum, weights] = [0, 0];
    await Promise.all(tilesIn(grid, level, [-180, -90, 180, 90]).map(async ({ row, column }) => {
      (await differences(level, row, column)).forEach((value, cell) => {
        if (Number.isNaN(value)) return;
        const latitude = grid.south + (row * level.tileRows + Math.floor(cell / level.tileColumns) + 0.5) * level.degrees;
        const weight = Math.cos((latitude * Math.PI) / 180);
        sum += weight * value;
        weights += weight;
      });
    }));
    return weights ? sum / weights : 0;
  };
  const removed = isCentered ? await average() : 0;
  const read = (level) => async (_, row, column) => {
    const values = await differences(level, row, column);
    const steps = new Uint16Array(values.length).fill(LAND);
    for (let cell = 0; cell < values.length; cell += 1) {
      if (!Number.isNaN(values[cell])) steps[cell] = Math.max(0, Math.min(LAND - 1, Math.round((values[cell] - removed - offset) / scale)));
    }
    return steps;
  };
  const valuesAt = (degreesPerPixel, longitude, latitude) => {
    const level = levelOf(grid, degreesPerPixel);
    const [east, north] = [[longitude, grid.west], [latitude, grid.south]].map(([position, edge]) => edge + (Math.floor((position - edge) / level.degrees) + 0.5) * level.degrees);
    const values = [valueIn(grid, level, longitude, latitude), averageAround(other, levelOf(other, level.degrees * 1.01), east, north, level.degrees)];
    return grid === first ? values : values.reverse();
  };
  return { ...grid, scale, offset, removed, valuesAt, levels: grid.levels.map((level) => ({ ...level, tiles: new Map(), read: read(level) })) };
}

// Colours one tile at a time, so that the page can answer between two of them.
let coloring = Promise.resolve();
function inTurn(work) {
  coloring = coloring.then(() => new Promise((resolve) => { setTimeout(() => { work(); resolve(); }); }));
  return coloring;
}

/**
 * A field in the colours of `colorOf`. A cell without a value has the `landColor`. `load(degreesPerPixel, box, onTile, isCoarse)` reads and colours the tiles of a box, of the
 * coarsest level when `isCoarse` and the right ones are not there yet.
 * `images(degreesPerPixel, box)` gives those that are ready, `[{ image, box }]`, with coarser ones below while a tile is missing.
 */
export function drawnField(field, colorOf, landColor) {
  const colors = Uint32Array.from({ length: LAND + 1 }, (_, value) => (value === LAND ? landColor : colorOf(value * field.scale + field.offset)));
  const images = new Map(field.levels.map((level) => [level, new Map()]));
  return {
    load: async (degreesPerPixel, box, onTile, isCoarse) => {
      const missingIn = (one) => tilesIn(field, one, box).filter(({ number }) => !images.get(one).has(number));
      const wanted = levelOf(field, degreesPerPixel);
      const level = isCoarse && missingIn(wanted).length ? field.levels.at(-1) : wanted;
      await Promise.all(missingIn(level).map(async (tile) => {
        const values = await requestTile(level, tile);
        await inTurn(() => {
          if (images.get(level).has(tile.number)) return;
          // The last tiles go over the edge of the grid.
          const [rows, columns] = [level.rows - tile.row * level.tileRows, level.columns - tile.column * level.tileColumns];
          images.get(level).set(tile.number, imageOf(level.tileRows, level.tileColumns, (cell) => (
            Math.floor(cell / level.tileColumns) < rows && cell % level.tileColumns < columns ? colors[values?.length ? values[cell] : LAND] : 0)));
        });
        onTile();
      }));
    },
    images: (degreesPerPixel, box) => {
      const wanted = levelOf(field, degreesPerPixel);
      const isComplete = tilesIn(field, wanted, box).every(({ number }) => images.get(wanted).has(number));
      const levels = isComplete ? [wanted] : [...field.levels].reverse();
      return levels.flatMap((level) => tilesIn(field, level, box).filter(({ number }) => images.get(level).has(number)).map(({ row, column, number }) => {
        const [height, width] = [level.tileRows * level.degrees, level.tileColumns * level.degrees];
        const [west, south] = [field.west + column * width, field.south + row * height];
        return { image: images.get(level).get(number), box: [west, south, west + width, south + height] };
      }));
    },
  };
}

async function openParquet(address) {
  const { asyncBufferFromUrl, parquetMetadataAsync } = await import("./vendor/hyparquet.js");
  // A browser can keep a cut answer of a page that was left too early, and give it to the next page.
  const file = await asyncBufferFromUrl({ url: address, requestInit: { cache: "no-store" } });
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
  const inUnits = ([name, column]) => {
    if (!steps[name]) return [name, column];
    const numbers = new Float32Array(rows).fill(NaN);
    column.forEach((value, index) => { if (value !== null) numbers[index] = value * steps[name]; });
    return [name, numbers];
  };
  return { rows, checksum, ...Object.fromEntries(Object.entries(values).map(inUnits)) };
}

/** Observed speeds and the errors of the forecast speeds, from the two components at the same observations. */
export function speedMatchups([east, north]) {
  if (!east || !north) return null;
  if (east.rows !== north.rows || ["latitude", "longitude", "time"].some((name) => east[name].some((value, row) => value !== north[name][row]))) {
    throw new Error("The two components of the current have different observations.");
  }
  const observation = east.observation.map((value, row) => Math.hypot(value, north.observation[row]));
  const errorsOf = (model) => (!east.errors[model] || !north.errors[model] ? undefined : observation.map((observed, row) => (
    Math.hypot(east.observation[row] + east.errors[model][row], north.observation[row] + north.errors[model][row]) - observed)));
  return { ...east, observation, errors: Object.fromEntries(Object.keys(east.errors).map((model) => [model, errorsOf(model)])) };
}

/** Observations of one start date, lead day and layer, with the errors of each model, or null without any. */
export async function loadMatchups(models, variable, layer, startDate, leadDay) {
  if (Array.isArray(variable)) return speedMatchups(await Promise.all(variable.map((name) => loadMatchups(models, name, layer, startDate, leadDay))));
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
