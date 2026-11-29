# Economic LQ controls

`apps/web/src/lib/correctors/pldcorrector/pld-pca-lq.ts` ports LAPACK's unblocked DGELQ2 and DORGL2. It generates row reflectors with the native nonunit-increment norm, applies right reflectors in forward factorization order, then constructs economic `Q` in reverse order. The API returns `packed`, `tau`, and `orthogonal`; unsupported shapes, exponents, or intermediate reflector values return `null` for the caller's fallback.

[The source-bound receipt](lightkurve-pca-lq-closure.json) compares `results[].comparisons.packed`, `.tau`, and `.orthogonal` independently with cached native arrays. `metadata.inputs[]` binds each input file by SHA256, and `applicationSourceHashes` binds the complete processing source map. The receipt covers all eight cached actual LQ inputs and independent normal, positive, cancellation, binary-scaled, zero, repeated-spectrum, and globally scaled inputs within the portable intermediate-exponent domain.

Regenerate native targets using `apps/api/.venv/bin/python scripts/lightkurve-parity/pca-general-svd-independent.py`, then run `bun scripts/lightkurve-parity/pca-lq-closure.ts`. No astronomy data search or download occurs. Durable tests are in `apps/web/tests/pca-lq-closure.test.ts`.

Rebuild the fourteen durable fixture cases from saved native arrays without changing the committed fixture:

```sh
python3 scripts/lightkurve-parity/pca-lq-fixtures.py \
  --output .cache/lightkurve-parity/pca-lq-regenerated.json \
  --check-against apps/web/tests/fixtures/pca-lq-reference.json
```

This standard-library command requires `.cache/lightkurve-parity/pca-general-svd/manifest.json`, its eight actual LQ payloads, and `independent.json`. It copies six selected independent cases and all eight actual reductions, then checks every array length and numeric value exactly. `pca-general-svd-reference.py` creates the actual payloads from existing representative PCA traces; `pca-general-svd-independent.py` creates the independent targets. This fixture exporter does not bootstrap missing traces, evaluate new numerical results, or download data.
