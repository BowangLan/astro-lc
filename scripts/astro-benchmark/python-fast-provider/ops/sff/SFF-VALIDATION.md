# SFF implementation and validation (2026-12-01)

SFF is ready for the parent's sequential performance measurement. No final
performance run was performed here. The benchmark invocation below uses one
sample and at most one invocation per batch for functional verification only.
Fast-anything verify also performs its own automatic per-call microbenchmark;
that is verification evidence, not a Lightkurve performance conclusion.

## Sources and execution

The standalone implementation is `rust-provider/src/ops/sff.rs`. The preserved
PyO3 crate is `python-fast-provider/ops/sff/native/`; it compiles that same SFF
source directly, with the existing protocol types and `astro-numerics-rs`.
The PyO3 boundary adapts Python lists and options in memory. It does not call
Python scientific code, invoke Lightkurve, or start subprocesses in the kernel.
Its dataset adapter sets `BenchmarkDataset.unit` to `electron / s` to match
Lightkurve's normalized physical-flux benchmark path.

The actual fast-anything port source is also installed under local
`.fast/ports/sff_core.sff_correct_core/`. Its manifest and source use deeper
relative paths than the preserved native crate. Both use Rust edition 2021.
Fast-anything's existing scan/recording state was preserved. Verification built
the real port, replayed 2 recorded plus 2 derived calls, and passed 4/4. Enable
then installed the Python dispatch. Saved local
`state.ports["sff_core.sff_correct_core"].verify.built` is true,
`.verify.passed` is 4, `.verify.failed` is 0, and `.enabled` is true.
Fast-anything has no held-out SFF calls (`.verify.held_out` is 0); fresh
Lightkurve tests supply independent evidence.

The disabled Python reference remains available with `FAST_ANYTHING_DISABLE=1`.
Its unaccelerated `flux` is numerically close, but is not bitwise equal to
Lightkurve (maximum absolute discrepancy observed on the default cached case:
0.00012970788520760834 e-/s). The accelerated implementation passed the exact
benchmark policy. Missing acceleration now raises ImportError rather than
silently publishing Python timings as accelerated.

SFF-only changes also add bounds before oversized spline allocations, upstream
attribution/licenses, and functional tests. The old Rust test's timing/profile
loops were removed; its cache-dependent parity check is explicitly ignored
unless selected. No registry, case policy, shared numerics, or other operation
was edited by this work.

## Reproduce from repository root

```sh
# Existing local fast-anything state/recordings are needed for these two commands.
CARGO_NET_OFFLINE=true fast-anything -C scripts/astro-benchmark/python-fast-provider/ops/sff verify sff_core.sff_correct_core
fast-anything -C scripts/astro-benchmark/python-fast-provider/ops/sff enable sff_core.sff_correct_core

# Preserved sources rebuild without any fast-anything recording/state.
cargo build --release --locked --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml
CARGO_NET_OFFLINE=true apps/api/.venv/bin/python scripts/astro-benchmark/build_native.py --python-only --operation sff

cargo test --release --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml sff -- --include-ignored
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 apps/api/.venv/bin/python -m unittest discover -s scripts/astro-benchmark/python-fast-provider/ops/sff -p test_sff.py -v
```

Builds passed. Rust tests passed 3/3 (including cached parity). Python tests
passed 3/3: enabled-extension dispatch, invalid input/allocation guards, and
independent bitwise Lightkurve parity. The parity test checks all 512 values in
both `validationOutput.fields.flux` and `.fluxError`, for both values of
`options.restore_trend` and both float32 input and float64 promotion of represented
float32 input values. Numerical thread controls matter for the reference BLAS.

Temporary registry creation (does not modify `providers.json`):

```sh
python3 - <<'PY'
import json
from pathlib import Path
registry = json.load(open('scripts/astro-benchmark/providers.json'))
registry['providers'] = [p for p in registry['providers'] if p['id'] == 'lightkurve'] + [
    {'id': 'rust', 'command': [str(Path('scripts/astro-benchmark/rust-provider/target/release/astro-benchmark-rust').resolve())]},
    {'id': 'python-fast', 'command': [str(Path('apps/api/.venv/bin/python').absolute()), 'scripts/astro-benchmark/python-fast-provider/provider.py']},
]
Path('.cache/astro-benchmark/sff-registry.json').write_text(json.dumps(registry, indent=2) + '\n')
PY
apps/api/.venv/bin/python scripts/astro-benchmark/benchmark.py run --registry .cache/astro-benchmark/sff-registry.json --case sff-k2-windows20 --samples 1 --warmup 0 --min-sample-ms 1 --max-batch-iterations 1 --output .cache/astro-benchmark/runs/sff-functional-validation.json
```

The report's `results[].status` is `ok` for all three providers.
`results[].validation.status` is `reference` for Lightkurve 2.6.0 and `exact`
for both Rust and Python/PyO3. `validationCounts.exact` is 1; the default
zero-tolerance SFF policy was used unchanged. Report path:
`.cache/astro-benchmark/runs/sff-functional-validation.json`.

For the Rust cached parity test, `SFF_PARITY_REPORT` (absolute or relative to the repository root) can point to this fresh
report instead of its historical default `policy-verified.json`.
The parent can reuse `.cache/astro-benchmark/sff-registry.json` for sequential
measurement with normal or longer sampling settings after other heavy work ends.
