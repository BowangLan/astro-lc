# Debugging scientific data in the real browser

Use this workflow when a chart disagrees with Lightkurve, a transit disappears,
or a result changes after filtering, normalization, folding, or resizing. It
uses the actual Studio, FITS decoder, Web Workers, and chart components. The
inspector observes their outputs; it does not calculate a separate imitation
of the processing pipeline.

## Open a reproducible case

From the repository root:

```sh
bun install --frozen-lockfile
bun run debug:studio
```

This starts Vite and opens the offline Pi Mensae Sector 1 case. If Studio is
already running, use its existing server instead of starting another:

- Tutorial result: <http://localhost:5180/?debug=pi-mensae>
- Original reported workflow: <http://localhost:5180/?debug=pi-mensae&recipe=original>
- Any local FITS file: <http://localhost:5180/?debug=1>, then **Open FITS**.

No API server, archive search, network download, or Python environment is
needed for the checked-in case. `debug=pi-mensae` loads the checked-in full
Sector 1 SPOC FITS fixture and applies the tutorial settings. `recipe=original`
selects PDC flux, enables quality filtering and the layer's 5σ clipping, keeps
the default 101-cadence flatten window, and sets only the folding period to
6.27 days. It intentionally leaves the curve unbinned and uses the candidate
epoch. Change its settings through the normal Studio UI to investigate.

The debugger is opt-in during Vite development. `?debug=1` has no effect in a
production build. The lazy debugger UI, global API, fixture, and native
reference are excluded from `bun run build`; normal development sessions do
not capture intermediate arrays.

## Human inspection

The **Data debugger** banner reports `ready` only after the current period
worker result reaches the folding worker and the current fold reaches its
chart. **Inspect stages and console API** shows each stage's row count and
source property, column statistics, and paginated data. Use the **Stage**
selector and **Previous rows / Next rows** buttons to inspect values.

The **Native reference** badge compares the actual browser's binned arrays
with the checked-in native Lightkurve result. It first verifies the original
FITS SHA256. A different file or an unbinned chart reports `unavailable`, not
a misleading pass. Comparison tolerances are explicit in the report. A wrong
epoch or period should produce `fail` after the new chart is ready.

**Export debug report** downloads `astro-debug-report.json`, including the
source identity, settings, intermediate arrays, cadence mappings, chart
filters/domains, drawing points, and reference comparison. Also use **Save
FITS** to share the original source file. A report describes the case; it does
not automatically replay arbitrary extraction configurations. For the
checked-in case, the URLs above reproduce the two supported recipes.

## LLM / DevTools interface

Debug mode exposes a read-only, JSON-compatible `window.__ASTRO_DEBUG__` API.
Use a browser attached to the actual app. Prefer summaries and bounded pages:
full reports can exceed browser-tool output limits.

```js
window.__ASTRO_DEBUG__.status();
// { state: "ready", message: "Current worker output reached the chart." }

window.__ASTRO_DEBUG__.snapshot(); // summaries, saved state, render state
window.__ASTRO_DEBUG__.rows("flattened", { offset: 0, limit: 20 });
window.__ASTRO_DEBUG__.rows("binned", { offset: 890, limit: 20 });
window.__ASTRO_DEBUG__.chart("Binned Folded Flux", { offset: 890, limit: 20 });
window.__ASTRO_DEBUG__.compareReference();

// For a file attachment or local browser automation artifact, not a tool log:
window.__ASTRO_DEBUG__.snapshot({ arrays: true });
```

Wait on `.status().state === "ready"`, not an arbitrary sleep or just the
presence of a chart. Worker and chart references are checked against the
current analysis result so an old curve cannot satisfy readiness. The API
provides copies of numeric data, not writable references to scientific
arrays. `.rows()` accepts a nonnegative integer offset and a limit of 1–2000.

For a visual claim, inspect the actual SVG and a browser screenshot as well
as the arrays. `snapshot().charts` records the inputs passed to Recharts;
it does not claim that SVG glyphs are visible or unclipped. For example,
a vertical error-bar stroke has a zero-width bounding box: test its finite,
nonzero SVG line geometry and stroke, rather than using Playwright's
`toBeVisible()` on its SVG group.

## Report paths and ownership

`schemaVersion` is currently `1`. Saved settings and derived observations
are separate:

| Report property                                                    | Actual source / meaning                                                                                                                       |
| ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `source.sha256`                                                    | SHA256 of original FITS bytes, after gzip decompression if needed                                                                             |
| `source.name`, `source.size`                                       | Name and byte size of the `StudioDataset.file` uploaded to the app                                                                            |
| `saved.analysis`                                                   | `StudioDataset.analysis`, including quality, flatten/mask/clip, period, epoch, and bin settings                                               |
| `saved.activeLayerId`, `saved.hiddenLayers`, `saved.outlierLayers` | Active source, visibility, and pre-flatten clipping state                                                                                     |
| `saved.layers`, `saved.layerOverrides`                             | Saved extraction configurations (when present)                                                                                                |
| `observation.metadata`, `observation.timeUnit`                     | Imported FITS metadata and native time reference/unit                                                                                         |
| `stages.raw`                                                       | Imported `activeLayer.data.raw` plus `observation.time` and quality flags; before cadence filtering                                           |
| `stages.layer`                                                     | `activeLayer.data.processed.curve`, after quality selection and optional layer clipping                                                       |
| `stages.display`                                                   | Actual `FluxCharts.curves[].points`, after display normalization, before chart filters/zoom                                                   |
| `stages.input`                                                     | `StudioStore.getAnalysisInput(dataset.id).curve`, with time converted to days                                                                 |
| `stages.flattened`, `.masked`, `.clipped`                          | Actual optional `PeriodAnalysisSnapshot.trace` worker intermediates                                                                           |
| `stages.folded`, `.binned`                                         | Current `FoldedFluxResponse.result` outputs                                                                                                   |
| `display.normalizeFlux`                                            | Local `FluxCharts.normalize` display toggle, **not** a saved scientific operation                                                             |
| `lightCurve.filters`, `.zoom`, `.xDomain`, `.yDomain`              | Main Light Curve view's current filter/zoom/axis state                                                                                        |
| `lightCurve.series[].pointsBeforeDrawingDecimation`                | Main chart's visible normalized/native points, included only in full reports                                                                  |
| `charts[].sourceRows`, `.filteredRows`, `.drawnRows`               | Full input, filtered input, and non-gap drawing counts for period/fold charts                                                                 |
| `charts[].filters`, `.xDomain`, `.yDomain`, `.width`, `.mode`      | Actual Recharts view and sampling parameters                                                                                                  |
| `charts[].points`                                                  | Actual drawing points; each `index` addresses the filtered arrays. Full reports include `filteredSourceRows` for mapping back to source rows. |
| `folding.binLineage.memberOffsets`, `.memberSourceIndices`         | Many-to-one membership of averaged bins, included in full reports                                                                             |
| `reference.columns.flux.maxAbsoluteError`                          | Maximum difference between actual browser `binned.flux` and native `reference.expected.flux`                                                  |

Each stage has `.sourcePath` and `.summary.<column>` with `count`, `finite`,
`nonfinite`, `min`, `median`, and `max`. Full reports additionally have
`.columns.<column>` arrays. Numeric NaN and infinities are encoded as strings
`"NaN"`, `"Infinity"`, and `"-Infinity"`; they are never silently converted to
zero or JSON null. Sets become arrays, and Maps become `[key, value]` pairs.
`sourceIndices` identify observation cadences, not raw FITS table rows.

`folding.execution` records the actual fold/bin `AstroExecutionProvenance` entries, including `.implementationId` and `.implementationVersion`. See [shared scientific runtimes](shared-scientific-runtimes.md) to run these checks with WASM binning selected.

## Automated browser evidence

Install Chromium once after installing dependencies:

```sh
apps/web/node_modules/.bin/playwright install chromium
```

Run from the repository root:

```sh
bun run test:browser
# Interactive Playwright UI for a human:
bun run --cwd apps/web test:browser:ui
# Inspect the most recent HTML report:
apps/web/node_modules/.bin/playwright show-report artifacts/browser-debug/report
```

The harness starts an isolated Vite server on port 5181 with a separate Vite
cache, without stopping a running Studio on port 5180. Vite's `--bypass-lock`
is intentional here: the two servers use different ports/caches. Set
`ASTRO_BROWSER_BASE_URL` to test an already-running **development** server:

```sh
ASTRO_BROWSER_BASE_URL=http://127.0.0.1:5180 bun run test:browser
```

Tests verify the tutorial against native arrays, rendered bin symbols and
uncertainty geometry, correction of the original workflow via the real UI,
wrong-epoch detection, bounded read-only data inspection, export, and manual
FITS loading. They use no scientific mocks.

Evidence lives under the git-ignored `artifacts/browser-debug/`:

- `report/index.html`: Playwright report with attachments.
- `results/TEST_DIRECTORY/trace.zip`: browser actions, network, and DOM snapshots.
- Each test saves and attaches `astro-debug-report.json` and a full-page `studio.png`.
- `browser-diagnostics.json` records bounded console messages, page errors, and failed requests.
- Failure screenshots and Playwright error context are retained automatically.

Open a trace with:

```sh
apps/web/node_modules/.bin/playwright show-trace artifacts/browser-debug/results/TEST_DIRECTORY/trace.zip
```

## Add another regression case

For an arbitrary source, start with `?debug=1` and import its FITS normally.
For a repeatable checked-in case:

1. Add a small, representative official FITS product under `apps/web/tests/fixtures/`.
   Preserve the original bytes (gzip is fine).
2. Generate an independent reference with native Lightkurve. Record its file
   SHA256, archive URL, package versions, complete settings/order, and tolerances.
   `scripts/lightkurve-parity/generate-pi-mensae-tutorial.py` is the existing example.
3. Add dev-only fixture URLs and a recipe alongside `StudioDebugPanel`'s fixture
   loader, or manually load the source through `?debug=1` while developing.
4. Add a Playwright scenario under `apps/web/browser-tests/` and test both a
   passing result and a deliberately incorrect setting. Keep Bun numerical
   tests under `apps/web/tests/`; do not mix Playwright test files into that tree.
5. Save browser evidence and inspect the actual rendered chart. Matching a
   standalone script or worker result alone does not establish a browser match.
