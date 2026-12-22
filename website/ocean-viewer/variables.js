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
// Maps exist for `mapLayer` only.
// `error`, `bias`, `gap` and `field` are the ends of the colour scales, `gap` serves single errors.
export const VARIABLES = {
  "sea-level": {
    label: "Sea level", unit: "m", digits: 3,
    name: "sea_surface_height_above_geoid", mapName: "sea_surface_height_above_geoid", mapLayer: "surface",
    layers: { surface: "Surface (satellites)" },
    error: 0.15, bias: 0.08, gap: 0.2, field: [-1.5, 1.5], fieldColors: "height",
  },
  temperature: {
    label: "Temperature", unit: "°C", digits: 2,
    name: "sea_water_potential_temperature", mapName: "sea_water_potential_temperature", mapLayer: "surface",
    // The first metre is a layer of its own for temperature only.
    layers: { surface: "Surface (0 to 1 m, drifters and floats)", ...FLOAT_LAYERS, "0-5m": "0-5m (only 1 to 5 m, floats)" },
    error: 1.5, bias: 1, gap: 2, field: [-2, 32], fieldColors: "warmth",
  },
  salinity: {
    label: "Salinity", unit: "psu", digits: 3,
    name: "sea_water_salinity", mapName: "sea_water_salinity", mapLayer: "0-5m",
    layers: FLOAT_LAYERS,
    error: 0.4, bias: 0.2, gap: 0.5, field: [31, 38], fieldColors: "salt",
  },
  "eastward-current": {
    label: "Eastward current", unit: "m/s", digits: 3,
    name: "eastward_sea_water_velocity", mapName: "eastward_sea_water_velocity_15m", mapLayer: "15m",
    layers: DRIFTER_LAYERS,
    error: 0.3, bias: 0.15, gap: 0.5, field: [-1, 1], fieldColors: "signed",
  },
  "northward-current": {
    label: "Northward current", unit: "m/s", digits: 3,
    name: "northward_sea_water_velocity", mapName: "northward_sea_water_velocity_15m", mapLayer: "15m",
    layers: DRIFTER_LAYERS,
    error: 0.3, bias: 0.15, gap: 0.5, field: [-1, 1], fieldColors: "signed",
  },
};

// These are models too. They have maps but no errors at observations here.
export const REFERENCE_MAPS = {
  glo12_analysis: "GLO12 analysis (a model)",
  glorys_twelfth_degree: "GLORYS (reanalysis, a model)",
};

/** Well-known places inside the areas. They do not count in the sum of the areas. */
export const PLACES = {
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

/** The box on the cell edges that holds a drawn or typed box. West is larger than east across the date line. */
export function snappedBox([west, south, east, north]) {
  const inside = (value, limit) => Math.max(-limit, Math.min(limit, value));
  const lower = (value, limit) => Math.min(Math.floor(inside(value, limit) / CELL_DEGREES) * CELL_DEGREES, limit - CELL_DEGREES);
  const upper = (value, limit) => Math.max(Math.ceil(inside(value, limit) / CELL_DEGREES) * CELL_DEGREES, -limit + CELL_DEGREES);
  const bottom = lower(Math.min(south, north), 90);
  const top = Math.max(upper(Math.max(south, north), 90), bottom + CELL_DEGREES);
  if (west > east) return [west >= 180 ? -180 : lower(west, 180), bottom, east <= -180 ? 180 : upper(east, 180), top];
  const left = lower(west, 180);
  return [left, bottom, Math.max(upper(east, 180), left + CELL_DEGREES), top];
}

export function isInside([west, south, east, north], longitude, latitude) {
  return longitude >= west && longitude < east && latitude >= south && latitude <= north;
}

export function latitudeText(latitude) {
  return latitude ? `${Number(Math.abs(latitude).toFixed(1))}° ${latitude > 0 ? "N" : "S"}` : "0°";
}

export function longitudeText(longitude) {
  return longitude % 180 ? `${Number(Math.abs(longitude).toFixed(1))}° ${longitude > 0 ? "E" : "W"}` : `${Math.abs(longitude)}°`;
}

export function boxText([west, south, east, north]) {
  return `${latitudeText(south)} to ${latitudeText(north)}, ${longitudeText(west)} to ${longitudeText(east)}`;
}

/** Boxes, cells, label, middle and upper left corner of the area of an address: a name, or "west,south,east,north". */
export function areaOf(text, catalog) {
  const box = text.split(",").map(Number);
  const [west, south, east, north] = box;
  const boxes = west < east ? [box] : [[west, south, 180, north], [-180, south, east, north]];
  const area = areasOf(catalog)[text] || { label: `Box ${boxText(box)}`, boxes };
  const cells = Array.from({ length: CELL_ROWS * CELL_COLUMNS }, (_, cell) => cell).filter((cell) => {
    const [west, south] = cellBox(cell);
    return area.boxes.some((areaBox) => isInside(areaBox, west + CELL_DEGREES / 2, south + CELL_DEGREES / 2));
  });
  const [widest] = [...area.boxes].sort((first, second) => (second[2] - second[0]) - (first[2] - first[0]));
  const middle = [(widest[0] + widest[2]) / 2, (widest[1] + widest[3]) / 2];
  return { ...area, cells, middle, corner: [widest[0], widest[3]] };
}
