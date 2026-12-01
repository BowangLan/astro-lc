# Python bindings

Thin PyO3 bindings over `astro-lightcurve` binning, folding, selection, and transit
helpers. Build through `scripts/astro-benchmark/build_native.py --operation bin`,
which runs Cargo here to load this crate's host-only `.cargo/config.toml` and
installs the extension into the benchmark adapter's ignored `.fast/lib/` directory.
The historical module name remains `fa_bin_core_bin_lightcurve_core` for callers.
`implementation_version()` reports kernel and binding versions. This is a native
CPython extension, not the browser's Python/Pyodide runtime.

See [runtime architecture](../../docs/shared-scientific-runtimes.md).
