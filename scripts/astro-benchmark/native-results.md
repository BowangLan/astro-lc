# Native provider benchmark comparison

Measured **2026-12-01 08:35:43.248436–08:36:07.281094 UTC**, macOS ARM64, Lightkurve 2.6.0. All four providers ran sequentially
with one numerical thread, one warmup and seven measured samples, targeting at least
25 ms per sample. Dataset selections remain the pinned, small real-data cases.

The tracked [compact run snapshot](results/2026-12-01T083543Z-native-comparison.json) preserves
`startedAt`, `completedAt`, `configuration`, `environment`, `manifest.sha256`,
`datasets[].sha256`, provider versions, unrounded samples, timings, and validation
summaries. It excludes full scientific arrays and local runtime artifacts.
`environment.git` records the measured pre-commit checkout; `archive.archivedAt`
records archival time separately. `archive.toolchainsObservedAtArchival` records
compiler versions observed during archival, rather than claiming they were captured
by the original run.

Timing below comes from `results[].summary.medianMs` in
`.cache/astro-benchmark/runs/native-comparison.json`. It is the median of batch means,
not end-to-end application latency. Speedup is derived as Lightkurve's median divided
by the new provider's median for the same `results[].caseId`.

| Case                       | TypeScript ms | Lightkurve ms | Rust ms | Python + PyO3 ms | Rust speedup | Python speedup | Validation       |
| -------------------------- | ------------: | ------------: | ------: | ---------------: | -----------: | -------------: | ---------------- |
| pld-kepler-default         |       43.7620 |       17.0138 |  0.6667 |           0.9304 |        25.5× |          18.3× | exact            |
| pld-k2-order1-pca4         |      175.4325 |       27.9101 |  1.9602 |           2.5392 |        14.2× |          11.0× | exact            |
| sff-k2-windows20           |      375.0396 |       35.6399 |  3.6091 |           3.5909 |         9.9× |           9.9× | exact            |
| cbv-kepler-gaussian8       |        9.6025 |        2.7291 |  0.0178 |           0.1022 |       153.6× |          26.7× | exact            |
| flatten-tess-window101     |        6.4391 |        2.9981 |  0.1436 |           0.3066 |        20.9× |           9.8× | within-tolerance |
| flatten-tess-window301     |       20.5314 |        3.8324 |  0.1622 |           0.3199 |        23.6× |          12.0× | within-tolerance |
| bls-tess-grid1024          |      117.3055 |        9.4574 |  2.7368 |           4.5042 |         3.5× |           2.1× | exact            |
| lomb-scargle-tess-grid1024 |       30.4596 |        6.0616 |  0.5340 |           0.4223 |        11.4× |          14.4× | within-tolerance |

All 32 timing cells succeeded. For each new provider, five cases have
`results[].validation.status = "exact"` and three have `"within-tolerance"`.
PLD, SFF, and CBV compare `results[].validationOutput.fields.flux` and `.fluxError`;
BLS compares `.period`, `.power`, `.transitTime`, and `.duration` exactly.
Flatten tolerates differences in `.flux`, `.fluxError`, and `.trend` under the
existing case policies; Lomb–Scargle tolerates `.power`, while `.period` is exact.
No tolerance was widened. See the snapshot's `results[].validation.toleratedFields`
for maximum differences. Scientific outputs are measured by a fresh untimed call.

The Python version is a Python API with a Rust/PyO3 hot path produced using
[fast-anything](https://github.com/EL4CTEO/fast-anything), with Python list conversion
included in the timed call. Original Python kernels remain available via
`FAST_ANYTHING_DISABLE=1`; their performance is not shown in this table. In particular,
the original Python SFF kernel is not bitwise identical to Lightkurve. The Rust provider
uses a direct native Rust API. These native benchmarks do not establish browser/WASM
performance; the Studio continues to use its existing browser computation path.

Exact output agreement is established for this ARM64 reference and these datasets.
This does not establish operation-wide algorithm parity; see the
[broader parity assessment](algorithm-parity.md) for independent operation-level coverage and
the resolved bin-edge regression. Different
Astropy/BLAS/compiler builds require fresh validation. These seven-sample measurements
are exploratory and should not be treated as precise tail-latency estimates.

Reproduce:

```sh
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/build_native.py
bun run benchmark:astro run --registry scripts/astro-benchmark/native-providers.json --case '*pld*' --case '*sff*' --case '*cbv*' --case '*flatten*' --case '*bls*' --case '*lomb-scargle*' --samples 7 --output .cache/astro-benchmark/runs/native-comparison.json
```

Verification: `bun run benchmark:astro:test`, `bun run check`, shared numerics tests
(11 passed), standalone Rust unit tests (7 passed; 7 real-data tests explicitly ignored
by default), fresh full comparison above, and PLD/SFF Python tests (3 each).
Fast-anything replay verification passed BLS 8/8, Lomb–Scargle 210/210, flatten 42/42,
CBV 33/33, PLD 8/8, and SFF 4/4. Some recordings have no held-out calls; fresh independent
Lightkurve comparison supplies additional evidence.

## Pi Mensae binning

The [bin run snapshot](results/2026-12-01T185026Z-native-bin.json) records a separate
measurement on **2026-12-01 18:50:26–18:50:28 UTC**, macOS ARM64, with two warmups,
five samples, one numerical thread, and native Lightkurve 2.6.0 as reference.
`bin-pi-mensae-5min` bins all 18,264 eligible Sector 1 PDC cadences into 1,806
five-minute phase bins. Folding and float64 input preparation are outside timing.
This standalone case uses unflattened PDC values. The full four-provider tutorial
workflow results are recorded in the following section.

| Provider      | `results[].summary.medianMs` | `results[].validation.status` |
| ------------- | ---------------------------: | ----------------------------- |
| TypeScript    |                     0.111228 | within-tolerance              |
| Lightkurve    |                    35.198958 | reference                     |
| Rust          |                     0.027783 | within-tolerance              |
| Python + PyO3 |                     0.574574 | within-tolerance              |

For each comparison, `validationOutput.fields.flux`, `.fluxError`, `.counts`,
`.memberOffsets`, `.memberSourceIndices`, `.binStart`, and `.binSize` are exact.
Only `.time` differs, with maximum absolute difference
`1.4654943925052066e-13` days under the existing `1e-12`-day midpoint tolerance.
No field was dropped and no tolerance changed. Python's timed API includes list
extraction and Python result construction; Rust borrows resident arrays directly.
The PyO3 bin binding is hand-written over the shared Rust kernel and reports
`results[].provider.version = "0.1.0-pyo3"`. These five-sample measurements remain
exploratory and do not establish browser/WASM performance.

Reproduce:

```sh
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/build_native.py --operation bin
bun run benchmark:astro:bin:test
bun run benchmark:astro run --registry scripts/astro-benchmark/native-providers.json --case bin-pi-mensae-5min --samples 5 --warmup 2 --output .cache/astro-benchmark/pi-mensae-bin-native.json
```

Verification: five shared Rust tests, four compiled PyO3/reference tests (including
the full checked-in Pi Mensae FITS fixture), seven standalone provider tests,
eight Bun and forty Python benchmark infrastructure tests, and `bun run check`.

## Both Pi Mensae cases across all providers

The [complete Pi Mensae snapshot](results/2026-12-01T190044Z-pi-mensae-native.json)
records **2026-12-01 19:00:44.151766–19:00:51.802804 UTC**, macOS ARM64, one
numerical thread, two warmups, and seven measured samples targeting 25 ms each.
Both selected cases ran sequentially on TypeScript, native Lightkurve 2.6.0,
native Rust, and Python/PyO3. Every `results[].status` is `"ok"`; there are zero
unsupported or failed combinations. Lightkurve entries have
`results[].validation.status = "reference"`; all six comparisons are
`"within-tolerance"` under the unchanged policies.

Median milliseconds per prepared API call (`results[].summary.medianMs`):

| Case                         | TypeScript | Lightkurve |     Rust | Python + PyO3 |
| ---------------------------- | ---------: | ---------: | -------: | ------------: |
| `transit-pi-mensae-tutorial` | 148.425250 |  69.994625 | 1.724619 |      5.819308 |
| `bin-pi-mensae-5min`         |   0.107835 |  35.106584 | 0.027754 |      0.553224 |

For the workflow entry, the snapshot saves `cases[].options.windowLength = 1001`,
`cases[].options.excludeTimeRanges = [[1346,1350]]`, `cases[].options.outlierSigma = 6`,
`cases[].options.period = 6.27`, `cases[].options.epoch = 1325.504`, and
`cases[].options.binSize = 5/1440` days. All five stages and their owned outputs are
timed. FITS/JSON parsing, quality selection, and resident input preparation are
excluded. The bin-only case prepares known-period folding outside timing.
Neither case runs a period search.

Every workflow output serializes all 27 required scientific columns. The
snapshot's derived `results[].validationFieldLengths["flattened.time"]` is
18,264; `["masked.time"]`, `["clipped.time"]`, and `["folded.time"]` are 16,169;
`["binned.time"]` is 1,806. The time mask removes 2,095 cadences; six-sigma
clipping removes no additional cadences for this input. Independent synthetic
tests exercise active iterative rejection.

For every workflow comparison, these keys of `validationOutput.fields` are exact:
`flattened.time`, `masked.time`, `clipped.time`, `folded.time`,
`folded.originalTime`, `flattened.sourceIndices`, `masked.sourceIndices`,
`clipped.sourceIndices`, `folded.sourceIndices`, `period`, `epoch`,
`binned.counts`, `binned.memberOffsets`, `binned.memberSourceIndices`,
`binned.binStart`, and `binned.binSize`. Stage flux/error differences remain within
`PI_MENSAE_VALIDATION`; no field is omitted or optional. The largest stage flux
differences are about `4.270e-8` against the existing `5e-8` bound; maximum
unbinned error differences are about `3.802e-12` against `5e-12`. Standalone
binning retains exact flux, errors, counts, edges, and membership. Only bin
midpoint times use their existing `1e-12`-day tolerance (maximum difference
`1.4654943925052066e-13` days).

Rust reuses its existing native flatten implementation, then shared native
selection/clipping/folding/binning. Python reuses the existing compiled flatten
function and the bin extension's compiled transit helpers; its
`results[].provider.version` is `"0.1.0-pyo3"`. PyO3 timings include list
extraction, intermediate Python/PyO3 transfers, and construction of every Python
stage result. Both compute from exact represented float32 source values in
float64, following the frontend contract; Lightkurve preserves the source
`byteOrder = ">"` and float32 storage semantics. No silent Python fallback,
cached stage results, or Lightkurve call is used by either native port.

The compact snapshot preserves versions, dataset/manifest/harness hashes,
settings, unrounded samples, timings, and validation summaries. Compiler/source
observations at archival are labeled separately from the measured checkout.
Full scientific arrays remain in ignored
`.cache/astro-benchmark/pi-mensae-native.json`. These are native Bun/CPython/Rust
API measurements; they do not predict browser/WASM or worker transport latency.
Seven samples remain exploratory, especially for sample-tail estimates.

Reproduce:

```sh
uv run --locked --extra benchmark --project apps/api python scripts/astro-benchmark/build_native.py --operation transit
bun run benchmark:astro:pi-mensae:test
bun run benchmark:astro run --registry scripts/astro-benchmark/native-providers.json --case '*pi-mensae*' --samples 7 --warmup 2 --output .cache/astro-benchmark/pi-mensae-native.json
```

Verification: eight shared Rust tests, eight standalone provider tests, four bin
and four transit PyO3 tests, eight Bun and forty-three Python benchmark tests,
and `bun run check`. Seven unrelated historical Rust real-data tests remain
explicitly ignored by default; the Pi Mensae checks above are not skipped.
