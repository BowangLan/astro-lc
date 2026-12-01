# BLS, Lomb–Scargle, flatten, and CBV ports

Each operation has two benchmark implementations: the standalone Rust provider's
`rust-provider/src/ops/<operation>.rs` and Python with a fast-anything-generated
PyO3 hot path in `ops/<operation>/native/src/lib.rs`. The Python reference and
benchmark adapter remain in `ops/<operation>/<operation>_core.py`.

The `native/` crates, `Cargo.lock`, Cargo configuration, Python sources, workloads,
and upstream licenses are source files outside ignored `.fast/`. Keep them in
version control. `.fast/state.json`, recordings, verification results, compiler
outputs, and installed extensions are local generated artifacts. A fresh checkout
does not need existing fast-anything state to build these four ports.

## Build

From the repository root:

```sh
cargo build --release --locked --manifest-path scripts/astro-benchmark/rust-provider/Cargo.toml
apps/api/.venv/bin/python scripts/astro-benchmark/build_native.py --python-only --operation bls --operation lomb_scargle --operation flatten --operation cbv
```

Requirements: Rust supporting edition 2024, Cargo, a platform linker, and CPython
3.10+. PyO3 0.30.1 and transitive dependencies are locked per crate. Cargo needs
registry access on the first build; cached dependencies support offline builds
with `CARGO_NET_OFFLINE=true`. CBV also needs the sibling `astro-numerics-rs`
source crate. The Python builder uses its running interpreter for `PYO3_PYTHON`.
The benchmark's Lightkurve reference requires the locked `apps/api` environment
and `benchmark` extra; the accelerated provider itself uses stdlib plus its
compiled extensions.

The builder runs Cargo inside each `native/` directory to load its Cargo config,
uses `.fast/target-preserved/`, installs the extension under `.fast/lib/`, and
checks that Python can import it. The configuration uses `target-cpu=native` and
macOS dynamic symbol lookup where applicable. Rebuild on each machine; do not
distribute these native binaries. BLS follows the reference ARM64 FMA convention;
exact agreement with a differently compiled Astropy build must be checked.

With acceleration selected, a missing/unloadable extension raises `ImportError`;
it cannot silently produce Python timings labeled as accelerated. Set
`FAST_ANYTHING_DISABLE=1` explicitly for the Python reference. The builder does
not create or assert fast-anything verification/enable state.

## Functional verification

Each `ops/<operation>/workload.py` exercises the operation with the prepared
benchmark data. Run it once normally and once with `FAST_ANYTHING_DISABLE=1`.
The Rust unit tests cover FFT behavior and Savitzky–Golay sliding projection.
Rust tests requiring `.cache` datasets or historical `policy-verified.json`
are explicitly ignored by default and can be selected with `--include-ignored`;
they no longer run their own timing loops for these four operations. Use a fresh
benchmark comparison for authoritative current parity.

The local fast-anything verification workflow remains:

```sh
fast-anything -C scripts/astro-benchmark/python-fast-provider/ops/bls verify --json
```

Repeat for the other operation directories when local recordings/state exist.
After editing preserved Rust source, copy `native/src/lib.rs` to that operation's
existing `.fast/ports/<function-id>/src/lib.rs` before replaying those recordings.
The CBV manifests intentionally use different relative paths to the sibling
numerics crate. Build from preserved source again afterward to validate the
version that will be reproducible in a checkout.

## Validation on 2026-12-01

Saved local `ports[<function-id>].enabled` was `true` for all four operations.
Fresh `fast-anything verify` returned `built=true`, `failed=0`, and `passed/total`
of BLS 8/8, Lomb–Scargle 210/210, flatten 42/42, and CBV 33/33. BLS's recordings
have `held_out=0`; its independent Lightkurve comparison supplies additional
evidence beyond that replay. These state records are local evidence only.

Fresh three-provider report:
`.cache/astro-benchmark/runs/owned-ports-validation.json`, using temporary registry
`.cache/astro-benchmark/owned-ports-registry.json`. For both `rust` and
`python-fast`, `results[].validation.status` was `exact` for
`bls-tess-grid1024` and `cbv-kepler-gaussian8`, and `within-tolerance` for
`flatten-tess-window101`, `flatten-tess-window301`, and
`lomb-scargle-tess-grid1024`. `validationOutput.fields.period` remained exact;
Lomb–Scargle `validationOutput.fields.power` and flatten
`validationOutput.fields.flux`, `.fluxError`, and `.trend` used only the existing
case policies. Strict-exact execution still exposes their floating-point
differences. No fields, tolerances, policies, or shared numerics were changed.

This used one sample and one invocation per case for functional validation.
Those timings are not final measurements; the parent run owns sequential timing.
