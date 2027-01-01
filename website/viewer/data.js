// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// Where the public files are and what is in them: yearly sums (build_viewer_data.py), match-ups and maps.

import { createMemory, fetchFile, once, readers } from "./read.js";
import { inParts } from "./rest.js";
import { imageParts } from "./scales.js";
import { instrumentsIn, sumsInside } from "./statistics.js";
import { cellBox, isInArea, layersOf } from "./variables.js";

const BENCHMARK = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/";
const RUNS = `${BENCHMARK}edito-button/julien-test-viewer-data/`;
const Y23_RUNS = `${BENCHMARK}edito-button/julien-test-y23-score/`;
const YEARLY_ROOT = `${BENCHMARK}edito-button/julien-test-viewer-v5-glonet3/311-1/viewer-data/merged/viewer/`;
// The files of y23 have the name of its run.
const Y23_FILES = "nextgen_y23_r10";
const fileNameOf = (model) => (model === "y23" ? Y23_FILES : model);
const POSITIONS_ROOT = `${YEARLY_ROOT}positions/`;
// As in position_errors.py.
const [POSITION_STEP, ERROR_STEP, INSTRUMENT_COLUMNS] = [0.0001, 0.001, 3];
// The instrument of each position, the last column, came with format 2 of the catalog.
const POSITION_COLUMNS = { 1: 4, 2: 5 };
// The bytes of cells that are this close in a file are read together.
const SMALL_GAP_BYTES = 30000;
// The values of a box come from at least this many cells across, and from no more than this many positions.
const [FEWEST_CELLS, MOST_SAMPLES] = [20, 120];
const MATCHUPS_ROOT = `${YEARLY_ROOT}matchups/`;
// The runs that made the maps of the forecasts.
const MAP_RUNS = {
  glo12: `${RUNS}222-1`, glo12_persistence: `${RUNS}230-1`, glonet: `${RUNS}211-1`, hclimrep: `${RUNS}219-1`, langya: `${RUNS}230-1`,
  njord: `${RUNS}219-1`, wenhai: `${RUNS}222-1`, xihe: `${RUNS}228-1`, y23: `${Y23_RUNS}295-1`,
  glonet3: `${BENCHMARK}edito-button/julien-test-glonet3-090/307-1`,
};
// The maps that are not forecasts come from an earlier run.
const mapsOf = (dataset) => `${MAP_RUNS[dataset] || `${BENCHMARK}viewer-v2/julien-test-viewer-next/176-1`}/${fileNameOf(dataset)}/merged/viewer/`;

const LAND = 65535;
const LARGEST_SPEED = 10;

const worker = globalThis.Worker && new Worker(new URL("./read.js", import.meta.url), { type: "module" });
const asked = [];
if (worker) {
  worker.onmessage = ({ data: [number, value, problem] }) => {
    if (problem) asked[number].reject(new Error(problem)); else asked[number].resolve(value);
    delete asked[number];
  };
}

// One of the `readers` in the worker, or here without one, until `signal` stops it.
const ask = (signal, name, ...given) => (!worker ? readers[name](...given) : new Promise((resolve, reject) => {
  const number = asked.push({ resolve, reject }) - 1;
  worker.postMessage([number, name, given]);
  signal?.addEventListener("abort", () => { worker.postMessage([number]); reject(signal.reason); });
}));
const read = (...given) => ask(null, ...given);

// Below this many bits per second only coarse maps are read ahead. The browser's own guess counts until enough is measured.
const SLOW_LINE = 6e6;
const SLOW_KINDS = ["slow-2g", "2g", "3g"];
export async function isSlowLine() {
  const { saveData, effectiveType } = globalThis.navigator?.connection || {};
  const speed = await read("speed");
  return Boolean(saveData) || (speed ? speed < SLOW_LINE : SLOW_KINDS.includes(effectiveType));
}

export const comparedModels = (...given) => read("compared", ...given);

const fetchJson = (address) => once(address, async () => (await fetchFile(address)).json());

export const loadCatalog = () => once(`${YEARLY_ROOT}catalog.json`, async () => (
  JSON.parse((await (await fetchFile(`${YEARLY_ROOT}catalog.json`)).text()).replaceAll(`"${Y23_FILES}"`, '"y23"'))));

const loadFloats = (address) => once(address, () => read("floats", address));

/**
 * Tables of some models as [cell][start date]: `{ counts: { model: table }, squared: { model: table }, error: { model: table } }`.
 * Models with the same observations share one table of counts.
 */
export async function loadSums({ catalog, variable, state: { layer, lead } }, { squared, error = [] }) {
  const { lead_days: leadDays, published } = layersOf(catalog, variable)[layer];
  const readTable = (table) => loadFloats(`${YEARLY_ROOT}${variable.name}/${layer}/${lead}/${table}.bin`);
  const readAll = async (models, nameOf) => Object.fromEntries(await Promise.all(models.map(async (model) => [model, await readTable(nameOf(model))])));
  const countOf = (model) => (published[model][leadDays.indexOf(Number(lead))].has_own_count ? `count.${fileNameOf(model)}` : "count");
  const [counts, ...tables] = await Promise.all([
    readAll(squared, countOf), readAll(squared, (model) => `squared.${fileNameOf(model)}`), readAll(error, (model) => `error.${fileNameOf(model)}`),
  ]);
  return { counts, squared: tables[0], error: tables[1] };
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
    return Promise.all(group.map((cell) => read("columns", bytes.slice(starts[cell] - start, endOf(cell) - start), columnCount)));
  })));
  return blocks.flat();
}

// The errors at each position of a year in some cells, for one lead day, of those of the `names` with this lead day.
async function loadPositions(catalog, folder, lead, names, cells) {
  const allModels = catalog.models.filter(({ last_lead_day: last }) => last >= lead).map(({ name }) => name);
  const models = names.filter((name) => allModels.includes(name));
  const lengths = await loadFloats(`${folder}lengths.bin`);
  const width = allModels.length + 1;
  const measured = cells.filter((cell) => lengths[cell * width] > 0);
  if (!measured.length) return [];
  const readBlocks = (table, place, columnCount) => loadBlocks(`${folder}${table}.bin`, (cell) => lengths[cell * width + place], measured, columnCount);
  const [positions, ...errors] = await Promise.all([
    readBlocks("positions", 0, POSITION_COLUMNS[catalog.format]), ...models.map((model) => readBlocks(`error.${fileNameOf(model)}`, allModels.indexOf(model) + 1, 1)),
  ]);
  return measured.map((cell, index) => ({
    cell, columns: positions[index], errors: Object.fromEntries(models.map((model, number) => [model, errors[number][index][0]])),
  }));
}

const folderOf = (variable, layer, lead) => `${POSITIONS_ROOT}${variable.name}/${layer}/${lead}/`;

/**
 * The measurements of a period in some cells: `{ longitude, latitude, start, count, errors: { model: values } }`, one for each place
 * and forecast, with the size of its error.
 */
export async function loadMeasurements({ catalog, variable, state: { layer, lead }, period: [first, last] }, names, cells) {
  const blocks = await loadPositions(catalog, folderOf(variable, layer, lead), lead, names, cells);
  const inPeriod = blocks.map(({ columns: [starts] }) => starts.reduce((rows, start, row) => { if (start >= first && start <= last) rows.push(row); return rows; }, []));
  const columnOf = (valueOf) => Float64Array.from(blocks.flatMap((block, number) => inPeriod[number].map((row) => valueOf(block, row))));
  return {
    longitude: columnOf(({ cell, columns }, row) => cellBox(cell)[0] + columns[2][row] * POSITION_STEP),
    latitude: columnOf(({ cell, columns }, row) => cellBox(cell)[1] + columns[1][row] * POSITION_STEP),
    start: columnOf(({ columns }, row) => columns[0][row]), count: columnOf(({ columns }, row) => columns[3][row]),
    errors: Object.fromEntries(names.map((name) => [name, columnOf(({ errors }, row) => (errors[name] ? errors[name][row] * ERROR_STEP : NaN))])),
  };
}

/**
 * The counts and squared errors of some models as from `loadSums`, for an area of any shape: a cell that its edge cuts has only
 * the observations inside.
 */
export async function loadAreaSums(context, models) {
  const { catalog, variable, area, state: { layer, lead } } = context;
  const sums = await loadSums(context, { squared: models });
  if (!area.cutCells.length) return sums;
  const blocks = await loadPositions(catalog, folderOf(variable, layer, lead), lead, models, area.cutCells);
  const positions = blocks.map(({ cell, columns: [start, latitude, longitude, count], errors }) => ({ cell, start, latitude, longitude, count, errors }));
  return sumsInside(sums, catalog.start_dates.length, area.cutCells, positions, { position: POSITION_STEP, error: ERROR_STEP },
    (longitude, latitude) => isInArea(area, longitude, latitude));
}

/**
 * How many instruments made the observations of a period: `inArea`, and `inSquares` of 5 degrees. Null when that is not known.
 */
export async function loadInstruments({ catalog, variable, area, state: { layer, lead, area: place }, period }) {
  if (catalog.format === 1) return null;
  const folder = folderOf(variable, layer, lead);
  const count = async () => {
    const [{ inSquares, numbers }, blocks] = await Promise.all([
      read("instruments", `${folder}instruments.bin`, INSTRUMENT_COLUMNS, period, area.cells.filter((cell) => !area.cutCells.includes(cell))),
      area.cutCells.length ? loadPositions(catalog, folder, lead, [], area.cutCells) : [],
    ]);
    const cut = blocks.flatMap(({ cell, columns: [start, latitudes, longitudes, , number] }) => {
      const [west, south] = cellBox(cell);
      return instrumentsIn({ start, number }, period, (row) => isInArea(area, west + longitudes[row] * POSITION_STEP, south + latitudes[row] * POSITION_STEP));
    });
    return { inSquares, inArea: new Set([...numbers, ...cut]).size };
  };
  return once(`instruments/${folder}/${period}/${place}`, () => count().catch(() => null));
}

/** The description of the maps of one model, with the size of the tiles of each level, which is the same for all variables. */
const loadManifest = (dataset, folder) => once(folder, async () => {
  const manifest = await fetchJson(`${folder}${fileNameOf(dataset)}.viewer-manifest.json`);
  const [variable] = Object.keys(manifest.variables);
  const arrays = await Promise.all(manifest.levels.map(({ level }) => fetchJson(`${folder}${fileNameOf(dataset)}.zarr/level/${level}/${variable}/.zarray`)));
  return { ...manifest, levels: manifest.levels.map((level, index) => ({ ...level, tileSize: arrays[index].chunks.slice(2) })) };
});

const fields = createMemory(40, 120);

/** The map files of one model and map (see `mapOf`) for a start date and lead day. Tiles are loaded when they are drawn. */
export async function readField(dataset, { name: variable, depth }, startDate, leadDay) {
  if (Array.isArray(variable)) return speedField(await Promise.all(variable.map((name) => readField(dataset, { name, depth }, startDate, leadDay))));
  const folder = mapsOf(dataset);
  const manifest = await loadManifest(dataset, folder);
  const { scale_factor: scale, add_offset: offset } = manifest.variables[variable];
  const start = manifest.start_dates.indexOf(startDate);
  // A model that keeps the same field on all days has it in the files only once.
  const lead = manifest.constant_lead_days?.includes(leadDay) ? 0 : manifest.lead_days.indexOf(leadDay);
  if (start < 0 || lead < 0) return null;
  const cellDegrees = 360 / manifest.levels[0].longitude_size;
  const levels = manifest.levels.map(({ level, latitude_size: rows, longitude_size: columns, tileSize: [tileRows, tileColumns] }) => {
    const address = (row, column) => `${folder}${fileNameOf(dataset)}.zarr/level/${level}/${variable}/${start}.${lead}.${row}.${column}`;
    return { degrees: cellDegrees * 2 ** level, rows, columns, tileRows, tileColumns, address, tiles: new Map() };
  });
  const { minimum_longitude: west, minimum_latitude: south } = manifest.bounds;
  return { west: west - cellDegrees / 2, south: south - cellDegrees / 2, levels, scale, offset };
}

/** The same field, with its tiles, as long as it is in memory. */
export const openField = (dataset, map, ...date) => once([dataset, map.name, ...date].join("/"), () => readField(dataset, map, ...date), fields);

/** The speed of a current as a field, from the fields of its two components on one grid. */
export function speedField([east, north]) {
  if (!east || !north) return null;
  const scale = LARGEST_SPEED / (LAND - 1);
  const levels = east.levels.map((level, index) => ({
    ...level,
    tiles: new Map(),
    read: async (_, tile, signal) => {
      const [first, second] = await Promise.all([level, north.levels[index]].map((part) => requestTile(part, tile, signal)));
      if (!first || !second) return null;
      return first.map((value, cell) => (value === LAND || second[cell] === LAND ? LAND
        : Math.min(LAND - 1, Math.round(Math.hypot(value * east.scale + east.offset, second[cell] * north.scale + north.offset) / scale))));
    },
  }));
  return { ...east, levels, scale, offset: 0 };
}

const readTile = (level, { row, column }, signal) => ask(signal, "tile", level.address(row, column));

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

// A tile is a promise while it is read, then its values, or null when the model has no such tile. The read stops when the signals of all who asked for it say so.
function requestTile(level, tile, signal) {
  const { tiles } = level;
  if (!tiles.has(tile.number)) {
    const stop = new AbortController();
    const reading = Object.assign((level.read || readTile)(level, tile, stop.signal), { stop, askers: new Set() });
    tiles.set(tile.number, reading);
    reading.then((values) => tiles.set(tile.number, values), () => { if (tiles.get(tile.number) === reading) tiles.delete(tile.number); });
  }
  const known = tiles.get(tile.number);
  if (!known?.askers) return known;
  known.askers.add(signal);
  signal?.addEventListener("abort", () => {
    known.askers.delete(signal);
    if (known.askers.size || tiles.get(tile.number) !== known) return;
    tiles.delete(tile.number);
    known.stop.abort();
  });
  return known;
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

/** Lets the page answer and draw before the work goes on. */
export const nextTurn = () => new Promise((resolve) => { setTimeout(resolve); });

// Colours one tile at a time, so that the page can answer between two of them.
let coloring = Promise.resolve();
function inTurn(work) {
  coloring = coloring.then(nextTurn).then(work);
  return coloring;
}

/**
 * A field in the colours of `colorOf`. A cell without a value has the `emptyColor`. `load(degreesPerPixel, box, onTile, isCoarse, signal)` reads and colours the tiles of a box, of the
 * coarsest level when `isCoarse` and the right ones are not there yet, until `signal` stops it.
 * `images(degreesPerPixel, box)` gives those that are ready, `[{ image, box }]`, with coarser ones below while a tile is missing.
 */
export function drawnField(field, colorOf, emptyColor) {
  const colors = new Uint32Array(LAND + 1);
  colors[LAND] = emptyColor;
  const colorIn = (value) => colors[value] || (colors[value] = colorOf(value * field.scale + field.offset));
  const images = new Map(field.levels.map((level) => [level, new Map()]));
  return {
    load: async (degreesPerPixel, box, onTile, isCoarse, signal) => {
      const missingIn = (one) => tilesIn(field, one, box).filter(({ number }) => !images.get(one).has(number));
      const wanted = levelOf(field, degreesPerPixel);
      const level = isCoarse && missingIn(wanted).length ? field.levels.at(-1) : wanted;
      await Promise.all(missingIn(level).map(async (tile) => {
        const values = await Promise.resolve(requestTile(level, tile, signal)).catch((error) => { if (!signal?.aborted) throw error; });
        await inTurn(async () => {
          if (signal?.aborted || images.get(level).has(tile.number)) return;
          // The last tiles go over the edge of the grid.
          const [rows, columns] = [level.rows - tile.row * level.tileRows, level.columns - tile.column * level.tileColumns];
          const hasValues = values?.length > 0;
          images.get(level).set(tile.number, await inParts(imageParts(level.tileRows, level.tileColumns, (cell, row, column) => (
            row < rows && column < columns ? colorIn(hasValues ? values[cell] : LAND) : 0))));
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
  const readPart = (folder, columns) => {
    const address = `${MATCHUPS_ROOT}${folder}/${startDate}/${variable}.parquet`;
    return once(`${address}/${leadDay}/${layer}`, () => read("matchups", address, leadDay, layer, columns));
  };
  const [observations, ...errors] = await Promise.all([
    readPart("observations", ["latitude", "longitude", "depth", "time", "observation", "platform", "instrument"]),
    ...models.map((model) => readPart(`errors/${fileNameOf(model)}`, ["error"])),
  ]);
  if (!observations) return null;
  if (errors.some((part) => part && part.checksum !== observations.checksum)) {
    throw new Error("The errors were not computed with these observations.");
  }
  return { ...observations, errors: Object.fromEntries(models.map((model, index) => [model, errors[index]?.error])) };
}
