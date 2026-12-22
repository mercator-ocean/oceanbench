// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Reads the public files: yearly sums (build_viewer_data.py), match-ups and maps.

import { imageOf } from "./scales.js";
import { sumsInside } from "./statistics.js";
import { isInArea, layersOf } from "./variables.js";

const BENCHMARK = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/";
const YEARLY_ROOT = `${BENCHMARK}viewer-v2/site-observations-2024-v2.1.0/yearly/`;
const POSITIONS_ROOT = `${BENCHMARK}viewer-v2/site-positions-2024-v2.1.0/`;
// As in position_errors.py.
const [POSITION_STEP, ERROR_STEP, POSITION_COLUMNS] = [0.0001, 0.001, 4];
// The bytes of cells that are this close in a file are read together.
const SMALL_GAP_BYTES = 30000;
// The values of a box come from at least this many cells across, and from no more than this many positions.
const [FEWEST_CELLS, MOST_SAMPLES] = [20, 120];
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

async function fetchFile(address, options) {
  const response = await fetch(address, options);
  if (!response.ok) throw new Error(`${address} answered ${response.status}.`);
  return response;
}

const fetchJson = (address) => once(address, async () => (await fetchFile(address)).json());

async function decompressed(response, format) {
  return new Response(response.body.pipeThrough(new DecompressionStream(format))).arrayBuffer();
}

export const loadCatalog = () => fetchJson(`${YEARLY_ROOT}catalog.json`);

const loadFloats = (address) => once(address, async () => {
  const bytes = new Uint8Array(await decompressed(await fetchFile(address), "gzip"));
  // The file holds the first byte of every number, then the second byte of every number, and so on.
  const values = new Float32Array(bytes.length / 4);
  const target = new Uint8Array(values.buffer);
  for (let index = 0; index < bytes.length; index += 1) {
    target[(index % values.length) * 4 + Math.floor(index / values.length)] = bytes[index];
  }
  return values;
});

/**
 * Tables of some models: `{ count, squared: { model: table }, error: { model: table } }`, as [cell][start date], or as
 * [cell][lead day] when `part` is "year".
 */
export async function loadSums(variable, layer, part, { squared = [], error = [] }) {
  const read = (table) => loadFloats(`${YEARLY_ROOT}${variable}/${layer}/${part}/${table}.bin`);
  const readAll = async (kind, models) => Object.fromEntries(await Promise.all(models.map(async (name) => [name, await read(`${kind}.${name}`)])));
  const [count, squaredTables, errorTables] = await Promise.all([read("count"), readAll("squared", squared), readAll("error", error)]);
  return { count, squared: squaredTables, error: errorTables };
}

async function columnsOf(block, count) {
  const bytes = new Uint8Array(await decompressed(new Response(block), "gzip"));
  const rows = bytes.length / count / 2;
  // Each column has the low bytes of its numbers, then their high bytes.
  return Array.from({ length: count }, (_, column) => Uint16Array.from({ length: rows }, (__, row) => bytes[2 * column * rows + row] + 256 * bytes[(2 * column + 1) * rows + row]));
}

// The columns of some cells in a file with one compressed block for each cell. `lengthOf` gives the bytes of a block.
async function loadBlocks(address, lengthOf, cells, columnCount) {
  const starts = [0];
  for (let cell = 0; cell < cells.at(-1); cell += 1) starts.push(starts[cell] + lengthOf(cell));
  const endOf = (cell) => starts[cell] + lengthOf(cell);
  const isFirst = cells.map((cell, index) => index === 0 || starts[cell] - endOf(cells[index - 1]) > SMALL_GAP_BYTES);
  const firsts = cells.filter((_, index) => isFirst[index]);
  const groups = firsts.map((first, group) => cells.filter((cell) => cell >= first && !(cell >= firsts[group + 1])));
  const blocks = await Promise.all(groups.map((group) => once(`${address}/${group}`, async () => {
    const start = starts[group[0]];
    const response = await fetchFile(address, { headers: { Range: `bytes=${start}-${endOf(group.at(-1)) - 1}` }, cache: "no-store" });
    const bytes = await response.arrayBuffer();
    return Promise.all(group.map((cell) => columnsOf(bytes.slice(starts[cell] - start, endOf(cell) - start), columnCount)));
  })));
  return blocks.flat();
}

// The errors at each position of a year in some cells, for one lead day. `allModels` are those with this lead day, in the order of the catalog.
async function loadPositions(folder, models, allModels, cells) {
  const lengths = await loadFloats(`${folder}lengths.bin`);
  const width = allModels.length + 1;
  const measured = cells.filter((cell) => lengths[cell * width] > 0);
  if (!measured.length) return [];
  const read = (table, place, columnCount) => loadBlocks(`${folder}${table}.bin`, (cell) => lengths[cell * width + place], measured, columnCount);
  const [positions, ...errors] = await Promise.all([
    read("positions", 0, POSITION_COLUMNS), ...models.map((model) => read(`error.${model}`, allModels.indexOf(model) + 1, 1)),
  ]);
  return measured.map((cell, index) => ({
    cell, columns: positions[index], errors: Object.fromEntries(models.map((model, number) => [model, errors[number][index][0]])),
  }));
}

/**
 * The counts and squared errors of some models as from `loadSums`, for an area of any shape: a cell that its edge cuts has only
 * the observations inside.
 */
export async function loadAreaSums({ catalog, variable, area, state: { layer } }, part, models) {
  const sums = await loadSums(variable.name, layer, part, { squared: models });
  if (!area.cutCells.length) return sums;
  const leadDays = part === "year" ? layersOf(catalog, variable)[layer].lead_days : [part];
  const blocks = await Promise.all(leadDays.map((lead) => {
    const modelsOf = (names) => names.filter((name) => catalog.models.find((model) => model.name === name).last_lead_day >= lead);
    return loadPositions(`${POSITIONS_ROOT}${variable.name}/${layer}/${lead}/`, modelsOf(models), modelsOf(catalog.models.map(({ name }) => name)), area.cutCells);
  }));
  const columnCount = part === "year" ? leadDays.length : catalog.start_dates.length;
  return sumsInside(sums, columnCount, area.cutCells, blocks.flatMap((ofLead, number) => ofLead.map(({ cell, columns: [start, latitude, longitude, count], errors }) => ({
    cell, latitude, longitude, count, errors, columnOf: (index) => (part === "year" ? number : start[index]),
  }))), { position: POSITION_STEP, error: ERROR_STEP }, (longitude, latitude) => isInArea(area, longitude, latitude));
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
    read: async (_, tile) => {
      const [first, second] = await Promise.all([level, north.levels[index]].map((part) => requestTile(part, tile)));
      if (!first || !second) return null;
      return first.map((value, cell) => (value === LAND || second[cell] === LAND ? LAND
        : Math.min(LAND - 1, Math.round(Math.hypot(value * east.scale + east.offset, second[cell] * north.scale + north.offset) / scale))));
    },
  }));
  return { ...east, levels, scale, offset: 0 };
}

async function readTile(level, { row, column }) {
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

// The tiles of a level that touch a box.
function tilesIn(field, level, [west, south, east, north]) {
  const [height, width] = [level.tileRows * level.degrees, level.tileColumns * level.degrees];
  const numbers = (first, last, count) => {
    const [from, to] = [Math.max(0, Math.floor(first)), Math.min(count - 1, Math.floor(last))];
    return Array.from({ length: Math.max(0, to - from + 1) }, (_, index) => from + index);
  };
  const rows = numbers((south - field.south) / height, (north - field.south) / height, Math.ceil(level.rows / level.tileRows));
  const columns = numbers((west - field.west) / width, (east - field.west) / width, Math.ceil(level.columns / level.tileColumns));
  return rows.flatMap((row) => columns.map((column) => {
    const [left, bottom] = [field.west + column * width, field.south + row * height];
    return { row, column, number: row * level.columns + column, box: [left, bottom, left + width, bottom + height] };
  }));
}

// A tile is a promise while it is read, then its values, or null when the model has no such tile.
function requestTile(level, tile) {
  const { tiles } = level;
  if (!tiles.has(tile.number)) {
    const reading = (level.read || readTile)(level, tile);
    tiles.set(tile.number, reading);
    reading.then((values) => tiles.set(tile.number, values), () => tiles.delete(tile.number));
  }
  return tiles.get(tile.number);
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

/** Values of a field that are spread evenly over boxes with the same latitudes, from a level that is coarse for them. */
export async function valuesInside(field, boxes) {
  const widest = Math.max(...boxes.map(([west, , east]) => east - west));
  const level = levelOf(field, widest / FEWEST_CELLS);
  await Promise.all(boxes.flatMap((box) => tilesIn(field, level, box)).map((tile) => requestTile(level, tile)));
  return boxes.flatMap(([west, bottom, east, top]) => {
    const [south, north] = [Math.max(-90, bottom), Math.min(90, top)];
    const [rows, columns] = [[north - south, MOST_SAMPLES], [east - west, (MOST_SAMPLES * (east - west)) / widest]]
      .map(([size, most]) => Math.ceil(Math.min(most, (2 * size) / level.degrees)));
    return Array.from({ length: rows * columns }, (_, cell) => valueIn(
      field, level, west + (((cell % columns) + 0.5) * (east - west)) / columns, south + ((Math.floor(cell / columns) + 0.5) * (north - south)) / rows,
    ));
  }).filter(Number.isFinite);
}

/** Value of a field at a position, NaN on land and while its tile is not there: nothing is read from a coarser level. */
export const fieldValue = (field, degreesPerPixel, longitude, latitude) => valueIn(field, levelOf(field, degreesPerPixel), longitude, latitude) ?? NaN;

// Colours one tile at a time, so that the page can answer between two of them.
let coloring = Promise.resolve();
function inTurn(work) {
  coloring = coloring.then(() => new Promise((resolve) => { setTimeout(() => { work(); resolve(); }); }));
  return coloring;
}

/**
 * A field in the colours of `colorOf`. A cell without a value has the `emptyColor`. `load(degreesPerPixel, box, onTile, isCoarse)` reads and colours the tiles of a box, of the
 * coarsest level when `isCoarse` and the right ones are not there yet.
 * `images(degreesPerPixel, box)` gives those that are ready, `[{ image, box }]`, with coarser ones below while a tile is missing.
 */
export function drawnField(field, colorOf, emptyColor) {
  const colors = Uint32Array.from({ length: LAND + 1 }, (_, value) => (value === LAND ? emptyColor : colorOf(value * field.scale + field.offset)));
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
      return levels.flatMap((level) => tilesIn(field, level, box).filter(({ number }) => images.get(level).has(number))
        .map(({ number, box: tileBox }) => ({ image: images.get(level).get(number), box: tileBox, isSmooth: level !== wanted })));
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
  if (east.rows !== north.rows || ["latitude", "longitude", "time"].some((name) => east[name].some((value, row) => !Object.is(value, north[name][row])))) {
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
