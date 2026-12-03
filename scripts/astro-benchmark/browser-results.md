# Browser WASM benchmark results

Measured 2026-12-03T01:40:19.678745+00:00–2026-12-03T01:42:40.381608+00:00, macOS ARM64,
Chromium 159.0.8154.6, Bun 1.3.11 and Lightkurve 2.6.0.
The browser providers run actual dedicated module workers in headless Chromium.
They do not execute WASM in Bun/Node or substitute a TypeScript result.

The workload is `bin-pi-mensae-5min`: all 18,264 eligible real Pi Mensae Sector 1
PDC cadences, folded and binned into 1,806 five-minute phase bins. Each provider
runs sequentially with 30 warmup calls, 15 samples and a 100 ms target per batch;
numerical thread settings are one. The browser workers are cross-origin isolated
for high-resolution timing. Native Rust uses the portable backend in this run.

| Provider                     | Median ms/call | p95 batch mean ms/call | Repeat median ms/call | Validation       |
| ---------------------------- | -------------: | ---------------------: | --------------------: | ---------------- |
| TypeScript / Bun             |       1.860622 |               2.053380 |              1.665581 | within-tolerance |
| Lightkurve / CPython         |      35.442875 |              36.705750 |             36.377222 | reference        |
| Rust native / portable       |       0.169836 |               0.207215 |              0.172679 | exact            |
| TypeScript / Chromium worker |       1.347324 |               1.411056 |              1.403099 | within-tolerance |
| Rust WASM / Chromium worker  |       0.461409 |               3.469318 |              0.465488 | within-tolerance |

Browser WASM was **2.92× faster** than browser TypeScript by the ratio of
`results[].summary.medianMs`; the repeat measured **3.01×**. The first WASM
run had a slow batch; the repeat WASM `results[].summary.p95Ms` was
0.489220 ms/call. Here p95 is the nearest-rank
percentile of sample means, not individual-call tail latency. Both successful
runs are retained, without dropping outliers. An intervening repeat attempt
failed with host `ENOSPC` before browser measurement and report completion; it is
not treated as a successful timing run. These are local exploratory measurements,
not a guarantee across devices, foreground load or browser builds.

[Primary compact receipt](results/2026-12-03T014019Z-browser-bin.json) ·
[Repeat compact receipt](results/2026-12-03T014225Z-browser-bin.json)

## What is timed

`results[].provider.timingBoundary` declares resident folded input and a synchronous
bin call. Browser WASM invokes the actual Studio `createRustWasmAstroImplementation`
handler: JS→WASM input copies, Rust binning, copied output typed arrays, and
`result.free()` are timed. Browser TypeScript invokes production `binLightCurve`.
Each invocation constructs and retains the complete result until the timing sink
advances; it does not benchmark an unmaterialized Rust handle.

JSON reading/decoding, folding, bundle construction, browser startup, worker
creation/messages, WASM fetching/compilation/initialization, output summaries and
scientific serialization are outside numerical timing. Worker-local preparation
is separately recorded in `results[].setupMs`; the harness's `results[].wallMs`
includes provider process/setup overhead. This measures numerical operation cost,
not full Studio latency, worker round trips or chart rendering.

Both browser providers fold with the production TypeScript fold and pass its
float64 phase values, matching Studio. The native provider retains compensated
fold low parts in prepared state. Their bin input contracts differ at that
precision boundary, so the matched browser TypeScript/WASM pair is the cleanest
implementation comparison. WASM uses portable Rust and cannot call Accelerate.

## Scientific validation and provenance

Every provider performs a separate fresh untimed validation call. The existing
case policy is unchanged. For both browsers, all
`results[].validationOutput.fields` except `time` match fresh Lightkurve exactly:
`flux`, `fluxError`, `counts`, `memberOffsets`, `memberSourceIndices`, `binStart`
and `binSize`. Midpoint `time` has maximum absolute difference
4.440892098500626e-16 days under the existing 1e-12-day tolerance. Native Rust
matches every field exactly for this case. These case results do not establish
operation-wide parity or parity for additional WASM operations.

The receipts retain `results[].samples`, `.summary`, `.validation`,
`.provider.workerBundleSha256`, `.provider.adapterFingerprint`,
`.provider.dependencyLockSha256`, and the browser WASM `.provider.wasmSha256` and
`.provider.bindingsSha256`, plus input hashes, runtime versions and setup timing.
`archive.fullReportSha256` identifies the full local report before compacting;
`archive.omitted` identifies the scientific arrays omitted from the checked-in
snapshot. Browser provider `.provider.gitRevision` records the pre-commit HEAD;
the artifact hashes identify the measured working-tree code.

## Reproduce and extend

```sh
bun install --frozen-lockfile
bunx playwright install chromium
bun run benchmark:astro:browser:test
bun run benchmark:astro:browser --samples 15 --warmup 30 --min-sample-ms 100
```

Missing raw observation files require the existing prepare/download workflow in
the [benchmark guide](README.md). Add `--output .cache/astro-benchmark/browser.json`
to keep a named full report. `browser-providers.json` is an optional registry;
the default native benchmark command retains its existing behavior.

The browser providers currently accept only `lightcurve.bin`, the sole exported
production WASM operation. Others return `status="unsupported"` with no timing
samples or runtime fallback. Adding an operation requires a production WASM
export/adapter, worker preparation/validation, and independent scientific checks.

Verification: `bun run check`, `bun run benchmark:astro:test` (10 Bun and 43 Python
tests), and `bun run benchmark:astro:browser:test` (real Chromium checks for
lineage, missing values, fractional boundaries, versions/hashes, worker isolation,
error responses and cleanup). The two full real-data runs above validate all five
providers against freshly executed Lightkurve.
