All 470 PLD workflow light curves now match the unchanged native Lightkurve arrays exactly. In `docs/lightkurve-pld-closure.json`, every `results[].controls.actualFinal.exact` and `results[].controls.nativeReplay.exact` is `true`, and every `results[].firstDivergentStage` is `"none"`. The same report verifies 916 PCA stage arrays and 2,334 coefficient arrays exactly. The internal receipt checks 10,257 kernel operations across 471 fully traced stages; another 445 stages compare their complete outputs without claiming internal traces.

The PLD closure reports compare exact numeric arrays and bind every result to the current algorithm sources and cached oracle. Diagnostic substitutions run only in ignored cache files and native test processes. They never replace the application output or change the reference array.

`docs/lightkurve-pld-closure.json.results[].controls.actualFinal` compares the actual TypeScript light curve with the native Lightkurve reference for the same case. Each row records `config`, `sourceSha256`, `rawInputSha256`, `referenceKey`, `referenceSha256`, and `actualArtifactSha256`. The shared `matrixSha256` and `applicationSourceHashes` prevent a report from being applied to a different workflow matrix or implementation. The runner and control versions appear under `metadata`.

`results[].sourceSha256` is the saved workflow source identity, `plan.sources[].sha256`. `results[].rawInputSha256` independently hashes the actual selected FITS file at `plan.sources[].path`; that selected file is already derived from the cached download. It is distinct from the original-download identity in `plan.sources[].rawSha256`. No generator downloads the original product again.

For every iteration, `results[].regressionSystems[].precision` compares the complete independently rounded normal matrix, `target` compares its right-hand-side vector, `maskExact` compares the actual fitted cadence population, and `coefficients` compares the fitted weights. The native control uses the actual TypeScript PCA outputs while preserving the original native array strides. This distinguishes a different PCA basis from a regression arithmetic bug.

`results[].controls.nativeReplay` must reproduce the unchanged native reference exactly. `nativeWithJsPcaAndCoefficientsVsActualJs` then fits the same TypeScript basis with the same TypeScript coefficients in native Lightkurve; exact final flux proves that native matrix multiplication, median subtraction, trend restoration, and final array construction agree. `nativeWithJsPcaCoefficientsAndModelsVsActualJs` is an additional final workflow control. These controls identify causes; an exact diagnostic replay does not mark `actualFinal` as a passing parity test.

The internal report `docs/lightkurve-pld-first-kernel-closure.json` executes the actual production PCA code against each case’s native first-PCA input, center, and seed. `results[].operations[]` compares hashes of every LU input and permuted-L output, every QR input and economic-Q output, and every SVD input and left-singular-vector output in row-major binary64 order. `resultExact` and `actualOutputSha256` describe that first matrix output; the separate complete-SVD receipt checks U, singular values, and Vt together. `uniformExact` verifies the actual generated starting matrix. `firstDivergentKernel` names the first operation with differing values; `upstreamKernelComparisonsExact` and `firstKernelInputExact` require every earlier operation and the first differing kernel’s input to match. `firstKernelOutput.exact` records the same-input output comparison. The native trace’s content hash appears in `nativeArtifactSha256`.

Every first-stage kernel is traced. Later stages use a detailed native capture when available; otherwise their complete current production output is compared directly with the independently saved native stage output. `results[].stages[].kernelTraceAvailable` distinguishes the two checks. Output-only entries bind `actualArtifactPath`, `actualArtifactSha256`, `nativeOutputArtifactPath`, `nativeOutputArtifactSha256`, and both full numeric output hashes. Their `uniformExact` is `null`; they make no claim about unrecorded random draws or internal kernels. The runner source, input, configuration, fixture, and full application source map must match. `allPcaStagesExact` requires every stage output to match. The K2 extra detailed capture remains in `additionalNativeArtifacts[]`.

The production fixes include source-dtype variance and reciprocal rounding, independent normal-matrix entries with native FMA order, dense C/F matrix–vector reductions selected by actual native layout, sorted-column CSR FMA accumulation, genuine matrix–matrix FMA products, and right-looking permuted LU with reciprocal pivot scaling. The PCA matrix product wrapper carries native C/F layout explicitly because the logical JavaScript matrix does not preserve NumPy strides. The randomized branch guarantees tall LU inputs; the library documents that limited lower-factor contract.

The portable economic SVD now composes QR/LQ, bidiagonal reduction, the small divide-and-conquer leaf, reflector accumulation, and Fortran-output matrix multiplication. [Its complete-SVD receipt](lightkurve-pca-general-svd-closure.md) documents the native layout/alignment cause and supported domain. The generic LU solve also runs in TypeScript. No production step substitutes captured native arrays.

Earlier sign-alignment and alternate-driver experiments demonstrated implementation sensitivity without recovering native bits. Those superseded reports are indexed in the local [investigation archive](lightkurve-investigation-archive.json). They did not authorize a tolerance or a replacement oracle. Higher-order seeded PLD can amplify an initial basis/sign choice, which is why final light curves are compared exactly after fixing the arithmetic; diagnostic sensitivity is never treated as a passing result.

Reproduction uses the existing cached data only:

```sh
# Capture immutable native first-stage checkpoints once for this generator/runtime.
apps/api/.venv/bin/python scripts/lightkurve-parity/pca-closure-first-reference.py
# Record actual application PCA bases, normal systems, coefficients, and light curves.
bun scripts/lightkurve-parity/pca-closure-run.ts .cache/lightkurve-parity/pca-closure/input-manifest.json
# Check first-stage kernels and every later-stage complete output.
bun scripts/lightkurve-parity/pca-closure-first.ts
# Run all-case native causal controls and reject stale source snapshots.
apps/api/.venv/bin/python scripts/lightkurve-parity/pca-closure-native.py --output docs/lightkurve-pld-closure.json
```

The input manifest is a copy of `.cache/lightkurve-parity/pld-prestage-audit/manifest.json`; its entries refer to the already prepared native fixtures. `scripts/lightkurve-parity/pca-closure-internal.py` preserves full representative internal matrices for independent kernel experiments. The first-stage generator keeps only full initial inputs and hash checkpoints for all cases. Astronomy searches and downloads are unnecessary for every command above.
