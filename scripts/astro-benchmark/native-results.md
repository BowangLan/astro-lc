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

Exact parity is established for this ARM64 reference and these datasets. Different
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
