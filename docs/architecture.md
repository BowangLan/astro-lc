# Technical overview

Astro LC has a React/Vite frontend in `apps/web` and a FastAPI backend in `apps/api`. The backend searches MAST and downloads archive products; FITS decoding, charting, and aperture photometry run in the browser. Lightkurve is a backend dependency for archive searches, not the implementation of frontend aperture calculations. Setup and commands are in the [README](../README.md); user interactions are in the [studio guide](studio-guide.md).

## Archive search and download

| Endpoint                             | Implementation                                                                                                |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| `POST /api/search/lightcurve`        | Lightkurve `search_lightcurve`                                                                                |
| `POST /api/search/target-pixel-file` | Lightkurve `search_targetpixelfile`                                                                           |
| `POST /api/search/tesscut`           | Direct MAST CAOM positional search                                                                            |
| `POST /api/search/download`          | Re-runs the search, matches the requested product, and serves the original FITS file or generated TESS cutout |

A search request's `target` accepts a name, catalog ID, coordinate string, or `{ "ra": ..., "dec": ... }` in ICRS degrees. Product searches accept `radius` in arcseconds or as `{ "value": ..., "unit": ... }`, plus the filters exposed in the guide. The API response's `results[]` holds product metadata; `results[].row_index` is the zero-based position in that response and `results[].download_id` identifies the product for download. Missing metadata is returned as `null`.

The download request's `method`, `search`, and `download_id` identify the result. TESS cutouts additionally accept `cutout_size` as a square side or `[height, width]`. The server rechecks the result rather than treating `row_index` as a durable identifier, downloads to a temporary directory, and removes the temporary files after serving the response. `/docs` and `/openapi.json` are the authoritative API schema, including validation and error responses.

The frontend's `archiveSearchOptions(method, request)` in `archive-search/api.ts` supplies TanStack Query options for searches. Download history uses IndexedDB database `astro-lc-downloads`: its `entries` store holds metadata and its `files` store holds FITS blobs keyed by the history entry's `id`. History storage is independent of the in-memory studio workspace.

## FITS decoding and observations

`load-fits.ts` starts `fits.worker.ts` for each load and terminates it after completion, failure, or cancellation. `fits-file.ts` reads FITS framing and numeric values, decompressing gzip with the browser's `DecompressionStream`. The worker transfers typed arrays back to the UI. The FITS inspector uses a separate worker and can inspect file data independently of whether a light curve can be extracted.

`extractObservation` in `fits.ts` finds a suitable table, removes rows whose time is nonfinite, and sorts the remaining rows by time. In the returned `FitsObservation`:

- `observation.time[i]` is the decoded time for sorted observation cadence `i`; `observation.timeLabel` is its display label derived from column and FITS header information.
- `observation.series[j].name`, `.unit`, and `.flux[i]` identify a flux series and its value at cadence `i`. Light-curve files read scalar flux columns, excluding error and background columns.
- `observation.quality.name` identifies the decoded quality column and `observation.quality.flags[i]` is aligned to cadence `i`; `observation.quality` is `null` when absent.
- For pixel files, `observation.pixelFrames.values` stores the pixel cube in original FITS row order, with the first spatial axis varying fastest. `observation.pixelFrames.cadenceRows[i]` maps sorted cadence `i` to its original FITS row. `observation.pixelFrames.median[p]` is pixel `p`'s median across finite pixel values in all stored table rows; it is not filtered by quality or finite observation time. `observation.pixelFrames.min` and `.max` span finite pixel values in the cube.
- `observation.aperture.kind` and `.pixelCount` describe the initial extraction; they do not store its mask. `observation.pixelFrames` or `observation.aperture` can be `null` when unavailable.

For a pixel file, the derived `observation.series[0].name` is `Summed FLUX`. Its `observation.series[0].flux[i]` sums finite FITS `FLUX` pixel values at cadence `i`, using pixels marked by bit value 2 in the `APERTURE` extension when present, or the full stamp otherwise. If no selected pixels are finite, the value is `NaN`. The result is a simple sum: there is no background subtraction, uncertainty propagation, PLD, or other systematics correction.

## Workspace and layer state

`StudioPage` owns `workspace.datasets`, `workspace.activeId`, `workspace.cadenceIndex`, `workspace.isPlaying`, `workspace.selectedPixels`, and `workspace.aperturePreview`. Each `workspace.datasets[]` item holds its `observation`, original `file`, `apertures[]`, `nextApertureId`, and `hiddenLayers`. Switching datasets clears the shared cadence, playback, diagnostic pixel selection, and aperture preview; the dataset's aperture definitions and layer visibility remain while it is open. These values are in memory, not persisted by download history.

Each saved `Dataset.apertures[]` item has `id`, `name`, and `pixels`: the latter is a snapshot of flat spatial pixel indices. `workspace.selectedPixels` is a separate map from diagnostic pixel index to display color. `workspace.aperturePreview` is a temporary array of proposed indices, or `null` outside auto-select. Cancel clears that preview; applying creates an aperture and clears the diagnostic selection. Neither operation modifies `observation.pixelFrames.values` or the original `Dataset.file`.

`Dataset.hiddenLayers` stores hidden layer IDs. `layer-visibility.ts` constructs visible IDs using `source:<name>`, `pixel:<index>`, and `aperture:<id>`; the preview uses `preview`. `CurveLayers` renders the common toggle and optional layer-specific actions. `useActiveLayer` derives the Pixels window's label, color, and aperture from visible layers: one visible aperture uses its mask; one source or pixel uses the original image; multiple visible layers fall back to the `Summed FLUX` source, or the first source if absent, regardless of whether that source is visible. No visible layers produces no active label and shows the original image.

For an aperture image, `PixelChart` displays zero for coordinates outside `ApertureLayer.pixels` and the underlying frame value inside it. It does not change the stored cube. Hover and keyboard inspection use that same zero-outside-mask interpretation; selection is disabled in the aperture view. `workspace.cadenceIndex` is shared by the light-curve and pixel windows; `null` selects the median image. The shared cadence readout clears the selection through the same callback used by the timeline.

## Aperture computation and chart display

`selectBrightPixels` in `aperture-photometry.ts` computes the spatial median and population standard deviation of finite values in `observation.pixelFrames.median`. Its cutoff is `median + sigma * standardDeviation`; selected indices have values strictly greater than the cutoff. The auto-select UI stores its threshold and manual edits as temporary UI state. A threshold change recomputes the mask, discarding manual edits. The original median image is used regardless of the currently displayed aperture.

`sumApertureFlux` calculates a derived flux array in `observation.time` order. For cadence `i` and selected pixel `p`, it reads `observation.pixelFrames.values[observation.pixelFrames.cadenceRows[i] * (width * height) + p]`. It sums finite values, ignores duplicate indices, rejects invalid indices, and returns `NaN` when none of the selected pixels are finite. The preview and each saved aperture use this same calculation.

`FluxCharts` builds plotted points from the source arrays and derived pixel/aperture arrays. **Hide flagged cadences** filters by `observation.quality.flags[i] === 0`; nonfinite flux values are omitted. **Normalize flux** divides each visible layer by the median of its finite, quality-filtered plotted values; a nonpositive median causes that layer to be omitted with a message. These display transformations do not update the underlying arrays. The flux-distribution histogram reads an original `observation.series[]` column, not a derived aperture or pixel layer.

The existing focused tests are `apps/web/tests/aperture-photometry.test.ts` and `apps/web/tests/layer-visibility.test.ts`; run them with `bun test apps/web/tests`. They cover threshold selection, cadence-to-FITS-row sums, missing values, and active-layer resolution. They do not replace browser interaction testing.
