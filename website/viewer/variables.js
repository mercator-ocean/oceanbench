// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// What can be shown: variables with their depth layers and fixed colour scales, the maps that are not
// forecasts, and the areas of the catalog.

const FLOAT_LAYERS = {
  "0-5m": "0 to 5 m, measured by floats",
  "5-100m": "5 to 100 m, measured by floats",
  "100-300m": "100 to 300 m, measured by floats",
  "300-600m": "300 to 600 m, measured by floats",
};
const DRIFTER_LAYERS = { "15m": "15 m, measured by drifters" };
const [DRIFTER, FLOAT] = [["circle", "Drifter"], ["diamond", "Argo float"]];

// The depth in meters of the map of a layer below the surface: a level of the models, without interpolation. Only forecasts have these maps.
const DEEP_MAPS = { "5-100m": 92, "100-300m": 222, "300-600m": 318 };

// The layers have the names of the score table. `name` is the name in the data files, `mapName` the one in the map files.
// Every model has a map for `mapLayer`, at `mapDepth`. The layers of `deepMaps` have one too.
// `unit` and `digits` are those of the score table, and `factor` brings the values of the files, in meters or m/s, to this unit.
// `gap` and `field` are the ends of the colour scales of a difference and of a forecast.
// `measuredBy` says which observations the map shows, with the marks of the legend. A variable with a pair of names is computed from both components.
// It is not in the score table, so only the forecasts show it. With `hasOwnZero` each model has its own zero.
export const VARIABLES = {
  "sea-level": {
    label: "Sea level", unit: "cm", factor: 100, digits: 1,
    name: "sea_surface_height_above_geoid", mapName: "sea_surface_height_above_geoid", mapLayer: "surface",
    layers: { surface: "Measured by satellites" }, hasOwnZero: true,
    gap: 0.2, field: [-1.5, 1.5], fieldColors: "height", measuredBy: [["track", "Satellite"]],
  },
  temperature: {
    label: "Temperature", unit: "°C", digits: 2,
    name: "sea_water_potential_temperature", mapName: "sea_water_potential_temperature", mapLayer: "surface", mapDepth: "surface", deepMaps: DEEP_MAPS,
    // The first metre is a layer of its own for temperature only.
    layers: { surface: "The first metre, measured by drifters and floats", ...FLOAT_LAYERS, "0-5m": "1 to 5 m, without the first metre, measured by floats and a few drifters" },
    gap: 2, field: [-2, 32], fieldColors: "warmth", measuredBy: [DRIFTER, FLOAT],
  },
  salinity: {
    label: "Salinity", unit: "PSU", digits: 3,
    name: "sea_water_salinity", mapName: "sea_water_salinity", mapLayer: "0-5m", mapDepth: "surface", deepMaps: DEEP_MAPS,
    layers: FLOAT_LAYERS,
    gap: 0.5, field: [31, 38], fieldColors: "salt", measuredBy: [FLOAT],
  },
  "current-speed": {
    label: "Current speed", unit: "cm/s", factor: 100, digits: 1,
    name: ["eastward_sea_water_velocity", "northward_sea_water_velocity"],
    mapName: ["eastward_sea_water_velocity_15m", "northward_sea_water_velocity_15m"], mapLayer: "15m", mapDepth: "15m",
    layers: DRIFTER_LAYERS,
    gap: 0.5, field: [0, 1.5], fieldColors: "salt", measuredBy: [DRIFTER],
  },
  "eastward-current": {
    label: "Eastward current", unit: "cm/s", factor: 100, digits: 1,
    name: "eastward_sea_water_velocity", mapName: "eastward_sea_water_velocity_15m", mapLayer: "15m", mapDepth: "15m",
    layers: DRIFTER_LAYERS,
    gap: 0.5, field: [-1, 1], fieldColors: "signed", measuredBy: [DRIFTER],
  },
  "northward-current": {
    label: "Northward current", unit: "cm/s", factor: 100, digits: 1,
    name: "northward_sea_water_velocity", mapName: "northward_sea_water_velocity_15m", mapLayer: "15m", mapDepth: "15m",
    layers: DRIFTER_LAYERS,
    gap: 0.5, field: [-1, 1], fieldColors: "signed", measuredBy: [DRIFTER],
  },
};

// These are models too. They have maps but no errors at observations here.
export const REFERENCE_MAPS = {
  glo12_analysis: "GLO12 analysis (a model)",
  glorys_twelfth_degree: "GLORYS (reanalysis, a model)",
};

export const WORLD = [-180, -90, 180, 90];

/** The name of a variable in the map files for a layer, with the depth of the map in meters below the surface. */
export function mapOf({ mapName, mapLayer, deepMaps = {} }, layer) {
  return layer === mapLayer || !deepMaps[layer] ? { name: mapName } : { name: `${mapName}_${deepMaps[layer]}m`, depth: deepMaps[layer] };
}

/** Whether the map files of a model have a variable in a layer. */
export const hasMapOf = ({ mapLayer, deepMaps = {} }, layer, model) => layer === mapLayer || Boolean(deepMaps[layer] && !REFERENCE_MAPS[model]);

/** Whether a variable is in the score table. The others have maps but no errors. */
export const isScored = ({ name }) => !Array.isArray(name);

/** The depth layers with observations of a variable, from the catalog. */
export const layersOf = (catalog, { name }) => catalog.layers[[name].flat()[0]];

/** Well-known places inside the areas. They do not count in the sum of the areas. */
const PLACES = {
  "gulf-stream": { label: "Gulf Stream", boxes: [[-80, 30, -45, 45]] },
  kuroshio: { label: "Kuroshio", boxes: [[130, 25, 165, 40]] },
  agulhas: { label: "Agulhas Current", boxes: [[10, -45, 45, -30]] },
};

/** The areas a reader can choose. Those of the catalog share the whole ocean between them. */
export const areasOf = (catalog) => ({ "whole-ocean": { label: "Whole ocean", boxes: [WORLD] }, ...catalog.areas, ...PLACES });

/** The most corners of a drawn area. */
export const LARGEST_CORNERS = 30;
const SMALLEST_PART = 0.1;
export const CELL_DEGREES = 5;
export const CELL_COLUMNS = 360 / CELL_DEGREES;
export const CELL_ROWS = 180 / CELL_DEGREES;
export const CELL_COUNT = CELL_ROWS * CELL_COLUMNS;

/** Numbers of the 5 degree cells in a box of one world, in rising order. */
export const cellsInBox = ([west, south, east, north]) => Array.from({ length: CELL_COUNT }, (_, cell) => cell).filter((cell) => {
  const [left, low, right, high] = cellBox(cell);
  return left < east && right > west && low < north && high > south;
});

/** Number of the 5 degree cell of a position, as in the yearly files. */
export function cellNumber(longitude, latitude) {
  const row = Math.min(CELL_ROWS - 1, Math.floor((latitude + 90) / CELL_DEGREES));
  const column = Math.floor(((longitude + 540) % 360) / CELL_DEGREES);
  return row * CELL_COLUMNS + column;
}

export function cellBox(cell) {
  const west = (cell % CELL_COLUMNS) * CELL_DEGREES - 180;
  const south = Math.floor(cell / CELL_COLUMNS) * CELL_DEGREES - 90;
  return [west, south, west + CELL_DEGREES, south + CELL_DEGREES];
}

/** The boxes of cells given in rising order, with neighbours in a row as one box. */
export function rowsOf(cells) {
  const starts = cells.filter((cell, index) => cell % CELL_COLUMNS === 0 || cells[index - 1] !== cell - 1);
  const ends = cells.filter((cell, index) => (cell + 1) % CELL_COLUMNS === 0 || cells[index + 1] !== cell + 1);
  return starts.map((cell, index) => [...cellBox(cell).slice(0, 2), ...cellBox(ends[index]).slice(2)]);
}

function isInside([west, south, east, north], longitude, latitude) {
  return longitude >= west && longitude < east && latitude >= south && latitude <= north;
}

/** Whether a position is in an area. A line from the position to the east crosses the sides of its shape an odd number of times. */
export function isInArea({ ring, boxes }, longitude, latitude) {
  if (!ring) return boxes.some((box) => isInside(box, longitude, latitude));
  return ring.filter(([x, y], index) => {
    const [nextX, nextY] = ring[(index + 1) % ring.length];
    return (y > latitude) !== (nextY > latitude) && longitude < x + ((latitude - y) * (nextX - x)) / (nextY - y);
  }).length % 2 === 1;
}

export const cornersOf = ([west, south, east, north]) => [[west, south], [east, south], [east, north], [west, north]];

/** The lines around an area: its shape, or the sides of its cells that no other cell shares. */
export function edgesOf({ cells, outlines }) {
  if (outlines) return outlines.map((ring) => [...ring, ring[0]]);
  const inside = new Set(cells);
  return cells.flatMap((cell) => {
    const [row, column] = [Math.floor(cell / CELL_COLUMNS), cell % CELL_COLUMNS];
    const [southWest, southEast, northEast, northWest] = cornersOf(cellBox(cell));
    const beside = (step) => row * CELL_COLUMNS + ((column + step + CELL_COLUMNS) % CELL_COLUMNS);
    return [
      [row > 0 && cell - CELL_COLUMNS, [southWest, southEast]], [row < CELL_ROWS - 1 && cell + CELL_COLUMNS, [northWest, northEast]],
      [beside(-1), [southWest, northWest]], [beside(1), [southEast, northEast]],
    ].filter(([neighbour]) => neighbour !== false && !inside.has(neighbour)).map(([, line]) => line);
  });
}

/** The smallest box around several boxes. It goes over the 180 degree line when that makes it narrower. */
export function boxAround(boxes) {
  const [plain, across] = [0, 360].map((shift) => {
    const moved = boxes.map(([west, south, east, north]) => (east <= 0 ? [west + shift, south, east + shift, north] : [west, south, east, north]));
    return [Math.min, Math.min, Math.max, Math.max].map((choose, side) => choose(...moved.map((box) => box[side])));
  });
  return across[2] - across[0] < plain[2] - plain[0] ? across : plain;
}

/** The parts of `boxes` in an area, or `boxes` when the area is only a small part of them. */
export function partInside(boxes, area) {
  const sizeOf = (parts) => parts.reduce((sum, [west, south, east, north]) => sum + (east - west) * (north - south), 0);
  const parts = boxes.flatMap((box) => area.boxes.map((other) => box.map((edge, side) => (side < 2 ? Math.max : Math.min)(edge, other[side]))))
    .filter(([west, south, east, north]) => east > west && north > south);
  return sizeOf(parts) > SMALLEST_PART * sizeOf(boxes) ? parts : boxes;
}

/**
 * The one of `areas` at a position, or null. The smallest area wins, and one that is narrower than `reach` degrees
 * can be chosen anywhere in a box of that size around its middle. `areas` go from the smallest to the largest.
 */
export function areaAt(areas, [longitude, latitude], reach) {
  const isExact = (area) => isInArea(area, longitude, latitude);
  const small = areas.map((area) => ({ area, box: boxAround(area.boxes) }))
    .filter(({ box: [west, south, east, north] }) => Math.min(east - west, north - south) < reach);
  const distances = small.map(({ box: [west, south, east, north] }) => {
    const [across, along] = [Math.abs(longitude - (west + east) / 2), Math.abs(latitude - (south + north) / 2)];
    return 2 * across <= Math.max(reach, east - west) && 2 * along <= Math.max(reach, north - south) ? Math.hypot(across, along) : Infinity;
  });
  const nearest = Math.min(...distances);
  const near = Number.isFinite(nearest) ? small[distances.indexOf(nearest)].area : null;
  return small.map(({ area }) => area).find(isExact) || near || areas.find(isExact) || null;
}

// Whether the line between two positions goes through the inside of a box.
function goesThrough([x, y], [nextX, nextY], [west, south, east, north]) {
  const [across, along] = [nextX - x, nextY - y];
  const sides = [[-across, x - west], [across, east - x], [-along, y - south], [along, north - y]];
  if (sides.some(([step, room]) => step === 0 && room <= 0)) return false;
  const enter = Math.max(0, ...sides.filter(([step]) => step < 0).map(([step, room]) => room / step));
  const leave = Math.min(1, ...sides.filter(([step]) => step > 0).map(([step, room]) => room / step));
  return enter < leave;
}

function drawnArea(numbers) {
  if (numbers.length === 4) {
    const label = "Map area";
    const [west, south, east, north] = numbers;
    const boxes = west < east ? [numbers] : [[west, south, 180, north], [-180, south, east, north]];
    return numbers.every((number) => number % CELL_DEGREES === 0) ? { label, boxes } : { label, boxes, outlines: boxes.map(cornersOf) };
  }
  const ring = Array.from({ length: numbers.length / 2 }, (_, index) => numbers.slice(2 * index, 2 * index + 2));
  const [longitudes, latitudes] = [0, 1].map((axis) => ring.map((corner) => corner[axis]));
  return { label: "Drawn area", ring, outlines: [ring], boxes: [[Math.min(...longitudes), Math.min(...latitudes), Math.max(...longitudes), Math.max(...latitudes)]] };
}

// The area that was asked last. It is asked many times in a row.
let last = {};
/**
 * Boxes, cells and label of the area of an address: a name, the corners of a drawn area as
 * "longitude,latitude,longitude,...", which are its `ring`, or a box as "west,south,east,north". An area whose edges do not
 * follow the cells has the `outlines` of its shape, and `cutCells`, the ones of its `cells` that are only partly inside.
 */
export function areaOf(text, catalog) {
  if (last.text !== text || last.catalog !== catalog) last = { text, catalog, area: madeArea(text, catalog) };
  return last.area;
}

function madeArea(text, catalog) {
  const named = areasOf(catalog);
  const isDrawn = !Object.hasOwn(named, text);
  const area = isDrawn ? drawnArea(text.split(",").map(Number)) : named[text];
  const isNear = ([west, south, east, north]) => area.boxes.some((box) => west < box[2] && east > box[0] && south < box[3] && north > box[1]);
  const near = Array.from({ length: CELL_COUNT }, (_, cell) => cell).filter((cell) => isNear(cellBox(cell)));
  const cutCells = near.filter((cell) => area.outlines?.some((ring) => (
    ring.some((corner, index) => goesThrough(corner, ring[(index + 1) % ring.length], cellBox(cell))))));
  const cells = near.filter((cell) => {
    const [west, south] = cellBox(cell);
    return cutCells.includes(cell) || isInArea(area, west + CELL_DEGREES / 2, south + CELL_DEGREES / 2);
  });
  return { ...area, isDrawn, cells, cutCells };
}
