// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

// What can be shown: variables with their depth layers and fixed colour scales, the maps that are not
// forecasts, and the areas of the catalog.

const FLOAT_LAYERS = {
  "0-5m": "0-5m (floats)",
  "5-100m": "5-100m (floats)",
  "100-300m": "100-300m (floats)",
  "300-600m": "300-600m (floats)",
};
const DRIFTER_LAYERS = { "15m": "15m (drifters)" };

// The layers have the names of the score table. `name` is the name in the data files, `mapName` the one in the map files.
// Maps exist for `mapLayer` only, `mapDepth` is the depth of the forecast maps.
// `error`, `bias`, `gap` and `field` are the ends of the colour scales, `gap` serves single errors.
// `lessMore` says what a lower and a higher value are. A variable with a pair of names is computed from both components.
// It is not in the score table, so it has no yearly numbers. With `hasOwnZero` each model has its own zero.
export const VARIABLES = {
  "sea-level": {
    label: "Sea level", unit: "m", digits: 3,
    name: "sea_surface_height_above_geoid", mapName: "sea_surface_height_above_geoid", mapLayer: "surface",
    layers: { surface: "Surface (satellites)" }, hasOwnZero: true,
    error: 0.15, bias: 0.08, gap: 0.2, field: [-1.5, 1.5], fieldColors: "height", lessMore: ["lower", "higher"],
  },
  temperature: {
    label: "Temperature", unit: "°C", digits: 2,
    name: "sea_water_potential_temperature", mapName: "sea_water_potential_temperature", mapLayer: "surface", mapDepth: "surface",
    // The first metre is a layer of its own for temperature only.
    layers: { surface: "Surface (0 to 1 m, drifters and floats)", ...FLOAT_LAYERS, "0-5m": "0-5m (only 1 to 5 m, floats)" },
    error: 1.5, bias: 1, gap: 2, field: [-2, 32], fieldColors: "warmth", lessMore: ["colder", "warmer"],
  },
  salinity: {
    label: "Salinity", unit: "psu", digits: 3,
    name: "sea_water_salinity", mapName: "sea_water_salinity", mapLayer: "0-5m", mapDepth: "surface",
    layers: FLOAT_LAYERS,
    error: 0.4, bias: 0.2, gap: 0.5, field: [31, 38], fieldColors: "salt", lessMore: ["fresher", "saltier"],
  },
  "current-speed": {
    label: "Current speed", unit: "m/s", digits: 3,
    name: ["eastward_sea_water_velocity", "northward_sea_water_velocity"],
    mapName: ["eastward_sea_water_velocity_15m", "northward_sea_water_velocity_15m"], mapLayer: "15m", mapDepth: "15m",
    layers: DRIFTER_LAYERS,
    gap: 0.5, field: [0, 1.5], fieldColors: "salt", lessMore: ["slower", "faster"],
  },
  "eastward-current": {
    label: "Eastward current", unit: "m/s", digits: 3,
    name: "eastward_sea_water_velocity", mapName: "eastward_sea_water_velocity_15m", mapLayer: "15m", mapDepth: "15m",
    layers: DRIFTER_LAYERS,
    error: 0.3, bias: 0.15, gap: 0.5, field: [-1, 1], fieldColors: "signed", lessMore: ["more to the west", "more to the east"],
  },
  "northward-current": {
    label: "Northward current", unit: "m/s", digits: 3,
    name: "northward_sea_water_velocity", mapName: "northward_sea_water_velocity_15m", mapLayer: "15m", mapDepth: "15m",
    layers: DRIFTER_LAYERS,
    error: 0.3, bias: 0.15, gap: 0.5, field: [-1, 1], fieldColors: "signed", lessMore: ["more to the south", "more to the north"],
  },
};

// These are models too. They have maps but no errors at observations here.
export const REFERENCE_MAPS = {
  glo12_analysis: "GLO12 analysis (a model)",
  glorys_twelfth_degree: "GLORYS (reanalysis, a model)",
};

/** Whether the yearly files have numbers of a variable. */
export const hasYear = ({ name }) => !Array.isArray(name);

/** The depth layers with observations of a variable, from the catalog. */
export const layersOf = (catalog, { name }) => catalog.layers[[name].flat()[0]];

/** Well-known places inside the areas. They do not count in the sum of the areas. */
const PLACES = {
  "gulf-stream": { label: "Gulf Stream", boxes: [[-80, 30, -45, 45]] },
  kuroshio: { label: "Kuroshio", boxes: [[130, 25, 165, 40]] },
  agulhas: { label: "Agulhas", boxes: [[10, -45, 45, -30]] },
};

/** The areas a reader can choose. Those of the catalog share the whole ocean between them. */
export const areasOf = (catalog) => ({ "whole-ocean": { label: "Whole ocean", boxes: [[-180, -90, 180, 90]] }, ...catalog.areas, ...PLACES });

/** The area or place at a position, "" without any. Places come first because they are smaller. */
export function areaAt(longitude, latitude, catalog) {
  const areas = { ...PLACES, ...catalog.areas };
  return Object.keys(areas).find((name) => areas[name].boxes.some((box) => isInside(box, longitude, latitude))) || "";
}

/** The most corners of a drawn area. */
export const LARGEST_CORNERS = 30;
const CELL_DEGREES = 5;
const CELL_COLUMNS = 360 / CELL_DEGREES;
const CELL_ROWS = 180 / CELL_DEGREES;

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

function drawnArea(numbers) {
  const label = "Drawn area";
  if (numbers.length === 4) {
    const [west, south, east, north] = numbers;
    const boxes = west < east ? [numbers] : [[west, south, 180, north], [-180, south, east, north]];
    return numbers.every((number) => number % CELL_DEGREES === 0) ? { label, boxes } : { label, boxes, outlines: boxes.map(cornersOf) };
  }
  const ring = Array.from({ length: numbers.length / 2 }, (_, index) => numbers.slice(2 * index, 2 * index + 2));
  const [longitudes, latitudes] = [0, 1].map((axis) => ring.map((corner) => corner[axis]));
  return { label, ring, outlines: [ring], boxes: [[Math.min(...longitudes), Math.min(...latitudes), Math.max(...longitudes), Math.max(...latitudes)]] };
}

/**
 * Boxes, cells, label, middle and upper right corner of the area of an address: a name, the corners of a drawn area as
 * "longitude,latitude,longitude,...", which are its `ring`, or a box as "west,south,east,north". An area whose edges cross
 * cells has no `cells` but the `outlines` of its shape: its numbers come from the observations inside, not from sums of cells.
 */
export function areaOf(text, catalog) {
  const named = areasOf(catalog);
  const isDrawn = !Object.hasOwn(named, text);
  const area = isDrawn ? drawnArea(text.split(",").map(Number)) : named[text];
  const cells = area.outlines ? [] : Array.from({ length: CELL_ROWS * CELL_COLUMNS }, (_, cell) => cell).filter((cell) => {
    const [west, south] = cellBox(cell);
    return isInArea(area, west + CELL_DEGREES / 2, south + CELL_DEGREES / 2);
  });
  const [widest] = [...area.boxes].sort((first, second) => (second[2] - second[0]) - (first[2] - first[0]));
  const middle = [(widest[0] + widest[2]) / 2, (widest[1] + widest[3]) / 2];
  return { ...area, isDrawn, cells, middle, corner: [widest[2], widest[3]] };
}
