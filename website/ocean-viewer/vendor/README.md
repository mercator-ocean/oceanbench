<!--
SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>

SPDX-License-Identifier: EUPL-1.2
-->

# Copied libraries

| File | From |
|---|---|
| `openlayers.js`, `openlayers.css` | `ol` 10.11.0 |
| `hyparquet.js` | `hyparquet` 1.35.3, `fzstd` 0.1.1 |
| `land.js` | Natural Earth land 1:50m 5.1.2, without the corners that move the coast by less than 0.02 degree, each ring as steps of 0.01 degree |

To update a library, install it in an empty folder with `esbuild` (0.28.2 was used), write one file per library with what the page imports, and run:

```sh
npx esbuild openlayers.js --bundle --minify --format=esm --target=es2022 --outfile=<this folder>/openlayers.js
```

`openlayers.js`:

```js
export { default as Map } from "ol/Map.js";
export { default as View } from "ol/View.js";
export { default as Layer } from "ol/layer/Layer.js";
export { default as VectorLayer } from "ol/layer/Vector.js";
export { default as VectorSource } from "ol/source/Vector.js";
export { default as GeoJSON } from "ol/format/GeoJSON.js";
export { default as Feature } from "ol/Feature.js";
export { default as DragBox } from "ol/interaction/DragBox.js";
export { default as Fill } from "ol/style/Fill.js";
export { default as Stroke } from "ol/style/Stroke.js";
export { default as Style } from "ol/style/Style.js";
export { default as MultiLineString } from "ol/geom/MultiLineString.js";
export { defaults as defaultInteractions } from "ol/interaction/defaults.js";
```

`hyparquet.js`:

```js
export { asyncBufferFromUrl, parquetMetadataAsync, parquetRead } from "hyparquet";
export { decompress as decompressZstandard } from "fzstd";
```
