# Exact packed DDOT64 arithmetic

The production `packedDot64(left, right)` in `apps/web/src/lib/numerics/blas/blas-packed-dot.ts` matches all 1,536 native controls for its canonical packed operation. These controls cover 544 distinct value pairs; repeated offset controls are counted separately. The source-bound receipt is [`lightkurve-packed-dot-closure.json`](lightkurve-packed-dot-closure.json): `counts.productionCanonical64Exact` equals `counts.productionCanonical64Cases`, and `failures` is empty.

The public contract is exactly 64 binary64 values per operand, interpreted as independently packed native buffers whose right operand begins on a 16-byte boundary. JavaScript buffer addresses do not select the arithmetic. The result depends only on `left[]` and `right[]`.

The earlier zero-seeded, eight-lane FMA guess missed native results because native accumulation seeds both ends of the vector before processing the interior. Read-only inspection of the native contiguous `cblas_ddot` path identified the schedule, which was reconstructed using scalar JavaScript operations and the shared `fusedMultiplyAdd` helper:

1. Separately rounded products at indices 0/1 seed one accumulator pair; products at indices 62/63 seed another pair.
2. Four accumulator pairs process eight interior products per iteration, beginning at index 2. Every interior update uses FMA.
3. The two initially empty pairs merge into the seeded pairs. Indices 58–61 then update those pairs using FMA.
4. The final result is `(tailLow + prefixLow) + (tailHigh + prefixHigh)`.

No native instruction bytes, captured outputs, target values, or fitted adjustments are embedded in the production implementation. Its header links the pinned NumPy BLAS dispatch source. The receipt's `nativeInspection` records the platform, native image, instruction-range hash, and read-only inspection method. Capstone was installed only under `/tmp/astro-lc-ddot-capstone`; project dependencies and lockfiles were unchanged.

The broader diagnostic adds 1,024 independent 64/128-value native dots and 4,096 same-value offset controls. All 5,120 match. In the offset corpus, `bases[]` stores 64 value pairs and `results[]` stores their native results for every combination of eight left and eight right offsets. The recorded `results[].rightAlignment16` selects a one-product prefix at offset 8 and a two-product prefix at offset 0. Native results change between these classes for 27 of the 64 pairs. There is no additional measured variation within either class across the exercised 64-byte alignment positions. This diagnostic explains the alignment effect; the production helper implements only the canonical 64-value, right-aligned operation.

The six durable unit tests use 32 native fixtures from the normal, positive, cancellation, and scaled groups. They require exact equality, reject an incomplete block, and demonstrate that ordinary zero-seeded eight-lane FMA reduction fails this corpus. Full validation uses exact numerical equality without a tolerance; its signed-zero policy is stated in the receipt's `comparison` field.

Reproduce from the saved native data:

```sh
apps/api/.venv/bin/python scripts/lightkurve-parity/regression-closure-dot.py
apps/api/.venv/bin/python scripts/lightkurve-parity/centroid-closure-packed-dot-reference.py
apps/api/.venv/bin/python scripts/lightkurve-parity/packed-dot64-fixtures.py
bun scripts/lightkurve-parity/packed-dot64-validate.ts
bun test apps/web/tests/packed-dot64.test.ts
```

To regenerate the small independent native alignment reference, run `apps/api/.venv/bin/python scripts/lightkurve-parity/centroid-closure-packed-dot-reference.py`. It reuses its cached artifact when its generator and native environment metadata match. None of these commands searches for or downloads astronomy data.
