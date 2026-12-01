# PLD implementation validation

Validated 2026-12-01 on macOS ARM64 with Lightkurve 2.6.0.

The PyO3 port compiles the standalone Rust `src/ops/pld.rs` implementation directly
using Rust module paths. It performs the numerical work in Rust, with no Python
callbacks, subprocess invocation, JSON conversion, or output caching. Python list
conversion and native input construction remain inside the timed API call.
The `.fast/ports/pld_core.pld_extract_core/Cargo.toml` manifest therefore depends
on the sibling standalone provider sources and `astro-numerics-rs` crate.

Commands from repository root:

```sh
CARGO_NET_OFFLINE=true cargo test --release --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml ops::pld -- --include-ignored
CARGO_NET_OFFLINE=true cargo build --release --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml
CARGO_NET_OFFLINE=true fast-anything -C scripts/astro-benchmark/python-fast-provider/ops/pld verify pld_core.pld_extract_core
fast-anything -C scripts/astro-benchmark/python-fast-provider/ops/pld enable pld_core.pld_extract_core
apps/api/.venv/bin/python -m unittest discover -s scripts/astro-benchmark/python-fast-provider/ops/pld -p test_pld.py -v
```

Rust: 3 tests passed, including the explicit cache-dependent real-data parity test.
That test reads `.cache/astro-benchmark/runs/policy-verified.json` and the prepared
Kepler/K2 datasets; it is ignored unless requested explicitly. It has no timing loop.
Python: 3 tests passed (native dispatch, repeated deterministic outputs, malformed
input errors). fast-anything verify: all 8 calls passed (2 recorded + 6 derived) on the final verification.
Its replay uses fast-anything's numerical policy; the separate benchmark below
establishes the benchmark's stricter zero-tolerance parity against Lightkurve.

Temporary registry creation (does not change `providers.json`):

```sh
python3 - <<'PY'
import json
from pathlib import Path
registry = json.loads(Path('scripts/astro-benchmark/providers.json').read_text())
registry['providers'] = [p for p in registry['providers'] if p['id'] == 'lightkurve'] + [
    {'id': 'rust', 'command': ['scripts/astro-benchmark/rust-provider/target/release/astro-benchmark-rust']},
    {'id': 'python-fast', 'command': ['apps/api/.venv/bin/python', 'scripts/astro-benchmark/python-fast-provider/provider.py']},
]
Path('.cache/astro-benchmark/pld-functional-registry.json').write_text(json.dumps(registry, indent=2) + '\n')
PY
python3 scripts/astro-benchmark/benchmark.py run --registry .cache/astro-benchmark/pld-functional-registry.json --case '*pld*' --samples 1 --warmup 0 --min-sample-ms 0.001 --max-batch-iterations 1 --output .cache/astro-benchmark/runs/pld-functional.json
```

Result: both `pld-kepler-default` (473 cadences) and `pld-k2-order1-pca4`
(512 cadences) report `validation[].status = "exact"`; both compared providers
have `results[].validation.status = "exact"` for `validationOutput.fields.flux`
and `validationOutput.fields.fluxError`. No validation policies were changed.
The registry and raw report remain under `.cache`. This was a functional smoke
run with one invocation per sample; its timings are not final performance evidence.
The parent can use the same registry for repeated sequential performance runs.

The existing scan/port recordings were preserved. No new delegated agents,
provider registration edits, shared numerical edits, or commits were made.
