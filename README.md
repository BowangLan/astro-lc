# Astro LC

A Bun and Turborepo workspace for an astronomical light-curve app.

| Workspace  | Stack                                                                          |
| ---------- | ------------------------------------------------------------------------------ |
| `apps/web` | Vite, React, TanStack Router and Query, Tailwind CSS v4, shadcn/ui             |
| `apps/api` | Python 3.12, uv, FastAPI, Uvicorn, Pydantic, Scalar, Lightkurve, NumPy, pandas |

## Run locally

Install Bun, Node.js 22.13 or newer, and uv. From the repo root:

```sh
bun install --frozen-lockfile
uv sync --locked --project apps/api
bun run dev
```

- Web app at `http://localhost:5180`.
- API at `http://127.0.0.1:8000`.
- Scalar reference at `http://127.0.0.1:8000/docs`. It reads the generated OpenAPI schema from `/openapi.json`.

Vite proxies `/api/search/*`, `/hello`, `/docs`, and `/openapi.json` to FastAPI in dev and preview. Set `API_PROXY_TARGET` when running Vite to use a different backend address. If you serve the built frontend yourself, forward those same paths to FastAPI on the frontend's origin.

## Light Curve Studio

Use **Search MAST** in the studio toolbar to find light curves, target pixel files, and TESS full-frame image cutouts. Open **Filters** to narrow the search.

**Inspect FITS** opens the active file locally. **Header** shows the stored 80-character cards for the selected HDU. **Data** pages through ASCII and binary table cells, image or cube pixels, and random-group values. **Bytes** shows the selected HDU in hexadecimal using zero-based offsets in the decoded FITS stream. Tile-compressed extensions are shown as stored compressed tiles.

| Endpoint                             | Search implementation               |
| ------------------------------------ | ----------------------------------- |
| `POST /api/search/lightcurve`        | Lightkurve `search_lightcurve`      |
| `POST /api/search/target-pixel-file` | Lightkurve `search_targetpixelfile` |
| `POST /api/search/tesscut`           | Direct MAST CAOM positional search  |

The JSON request field `target` accepts a name, numeric catalog ID, coordinate string, or an object with `target.ra` and `target.dec` in ICRS degrees. Product searches also accept `radius` in arcseconds or as `{ "value": 1, "unit": "arcmin" }`. Scalar documents every filter and the result fields. Search responses return metadata in `results`. Each `results[].row_index` is its zero-based position in that response.

Frontend features can reuse `archiveSearchOptions(method, request)` from `apps/web/src/features/archive-search/api.ts` with TanStack Query.

Choose **Load into studio** on a search result or **Open FITS** to load a local file. **Save FITS** saves the original bytes. TESSCut generates a FITS pixel file for the chosen sector and dimensions, defaulting to 5 × 5 pixels. Loaded charts are kept for the current page session. **Download history** stores archive FITS files in IndexedDB for this browser. It survives a page reload and can reopen or save files without a MAST request. Clearing this site's browser data also clears its download history.

`POST /api/search/download` accepts the result's `results[].download_id` as `download_id`, the original search parameters as `search`, and the search `method`. TESSCut alone accepts `cutout_size` as a square side or `[height, width]` in pixels. The API matches the selected search result and serves the FITS file from MAST.

The browser worker decodes FITS and gzip files. It reads observation times from FITS columns such as `TIME` into `observation.time`. The charts use the selected `observation.series[].flux`, which is decoded from a FITS column such as `PDCSAP_FLUX` or `SAP_FLUX`. For pixel files, the worker derives that series by summing finite values from the FITS `FLUX` array for each cadence. It uses pixels marked with bit value 2 in the FITS `APERTURE` extension when available, and the full stamp otherwise. **Hide flagged cadences** shows rows with `observation.quality.flags[i] === 0`, decoded from the FITS quality column named in `observation.quality.name`.

For pixel files, **Auto-select** in the Pixels window previews an aperture using the median image. It selects finite pixels strictly above the image-wide median plus the chosen multiple of the population standard deviation (default 10σ). The image and sorted pixel-brightness chart show the preview; adjust the threshold or toggle pixels before choosing **Use as aperture**. The resulting light curve sums the selected finite pixel fluxes at each cadence; a cadence with no finite selected pixels is omitted from the plot. Multiple apertures are retained per open dataset for the current page session. Toggle original, pixel, and aperture layers independently above the light curve; the aperture layer menu can rename or remove it and show only that aperture. When exactly one visible layer is an aperture, the image sets pixels outside its mask to zero and disables pixel selection. With multiple visible layers, the Pixels window displays the original image and labels it with the default Summed FLUX layer, even when that layer is hidden in the flux chart. With no visible layers, the original image is displayed. **Normalize flux** applies to every visible layer.

## Commands

| Command                            | Purpose                                      |
| ---------------------------------- | -------------------------------------------- |
| `bun run dev`                      | Start both apps with reload                  |
| `bun run build`                    | Build the frontend into `apps/web/dist`      |
| `bun run check`                    | Run Oxlint, TypeScript, and Oxfmt checks     |
| `bun run format`                   | Format the workspace with Oxfmt              |
| `bun run doctor`                   | Run React Doctor on the frontend             |
| `VITE_REACT_SCAN=true bun run dev` | Enable the React Scan overlay in development |

Add frontend routes in `apps/web/src/routes`. The TanStack Router Vite plugin regenerates `apps/web/src/routeTree.gen.ts` when you start or build the app. To add shadcn components, run `bunx --bun shadcn@latest add <component> --cwd apps/web` from the repo root.
