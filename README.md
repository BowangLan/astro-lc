# Astro LC

An interactive workspace for exploring astronomical light curves and target-pixel observations from Kepler, K2, and TESS. Search MAST or open a local FITS file, inspect pixels, compare extracted flux layers, and search for periodic signals.

Scientific computation runs locally in browser Web Workers through `AstroEngine`. A small FastAPI service handles archive searches, product downloads, and TESScut requests.

## What You Can Do

- **Find observations:** search MAST for light curves, target-pixel files, and TESS cutouts, or open local FITS and gzip-compressed FITS files.
- **Explore a dataset:** compare flux layers, zoom and scrub through cadences, play pixel frames, and inspect flux distributions.
- **Extract light curves:** define reusable pixel apertures and create SAP, PLD, or SFF layers.
- **Analyze variability:** filter flagged cadences, remove outliers, flatten analysis inputs, run BLS or Lomb–Scargle period searches, and inspect folded flux.
- **Inspect the original file:** browse FITS headers, table and image data, and raw bytes. Save the original FITS file or reopen archive downloads from browser storage.

Astro LC is under active development. Derived curves, apertures, and analysis settings are session state; they do not survive a reload. **Save FITS** exports the original file. Scientific compatibility is evaluated per operation and dataset; the [core Lightkurve operations index](docs/lightkurve-operations-index.md) tracks implementation and parity status. The parity and benchmark guides document numerical boundaries and reproduction steps.

## Run Locally

Install [Bun](https://bun.sh/) (the workspace pins `bun@1.3.11`), Node.js 22.13 or newer, Python 3.12 or newer, and [uv](https://docs.astral.sh/uv/). Install [rustup](https://rustup.rs/) for the pinned Rust toolchain and WASM bindings.

```sh
git clone https://github.com/BowangLan/astro-lc.git
cd astro-lc
bun install --frozen-lockfile
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
uv sync --locked --project apps/api
bun run dev
```

The WASM build looks for Cargo tools on `PATH`, then in `$CARGO_HOME/bin`
(defaulting to `~/.cargo/bin`). If `wasm-bindgen` is missing, run the pinned
`cargo install` command above; `bun install` only installs JavaScript dependencies.

| Service                            | Address                              |
| ---------------------------------- | ------------------------------------ |
| Studio                             | <http://localhost:5180>              |
| API                                | <http://127.0.0.1:8000>              |
| Interactive API reference (Scalar) | <http://127.0.0.1:8000/docs>         |
| OpenAPI schema                     | <http://127.0.0.1:8000/openapi.json> |

Archive search and downloads need network access. Local FITS inspection and scientific processing run in the browser.

Vite proxies `/api/search/*`, `/hello`, `/docs`, and `/openapi.json` to FastAPI during development and preview. Set `API_PROXY_TARGET` when running Vite to use another backend address. When serving the production build, forward these paths to FastAPI on the frontend's origin.

```sh
bun run build
bun run --cwd apps/web preview
```

The build is written to `apps/web/dist`; preview runs at <http://localhost:4173>. Run the API separately when using preview:

```sh
bun run --cwd apps/api start
```

## Deploy on Vercel

Import the repository as one project with its Root Directory set to the repository
root. The root `vercel.json` defines two independently built services:

- `services.web` builds the Vite app, including the shared Rust/WASM package. Its
  build script installs the pinned Rust toolchain and wasm-bindgen CLI when needed.
  The service-local rewrite serves `index.html` for SPA deep links.
- `services.api` loads `astro_api.main:app` from `apps/api`. The top-level rewrites
  send `/api/*`, `/docs`, `/openapi.json`, and `/hello` to FastAPI without removing
  path prefixes. Everything else goes to `web`.

There are no internal runtime service calls or bindings: the static web app makes
same-origin browser requests to `/api/search/*`, and FastAPI contacts external MAST
services. Do not put binding URLs in Vite environment variables; bindings are only
available to server functions at runtime. `API_PROXY_TARGET` is only for standalone
Vite development/preview, not production routing.

`scripts/astro-benchmark/rust-provider` is an offline stdin/stdout benchmark CLI,
not an HTTP service, and is intentionally excluded from deployment. Scientific
computation continues to run in browser workers.

After the local prerequisites above are installed, use `vercel dev` from the
repository root to run both services with Vercel routing (or `vercel dev -L` for
local-only mode). The `web` workspace's development command starts Vite directly;
run `bun run build:wasm` first on a fresh checkout. Check `/`, an SPA fallback path,
`/hello`, `/docs`, `/openapi.json`, and an archive search/download through this
single origin before deploying (the current Studio route is `/`). All services
deploy together through the project's Git integration or the Vercel CLI.

Vercel Services is in Beta; see the [Services documentation](https://vercel.com/docs/services).

## Project Layout

| Path                            | Purpose                                                                    |
| ------------------------------- | -------------------------------------------------------------------------- |
| `apps/web/`                     | Vite + React Studio, TanStack Router/Query, Tailwind CSS v4, and shadcn/ui |
| `apps/web/src/lib/`             | Reusable TypeScript scientific algorithms and numerical helpers            |
| `apps/web/src/features/studio/` | Studio UI, state, computation workflows, and browser workers               |
| `apps/api/`                     | Python + FastAPI archive proxy using Astroquery and Lightkurve             |
| `crates/`                       | Shared Rust kernels and WASM/PyO3 bindings                                 |
| `packages/astro-wasm/`          | Generated JavaScript/WASM package build                                    |
| `scripts/astro-benchmark/`      | Provider-neutral scientific-output and performance benchmarks              |
| `scripts/lightkurve-parity/`    | Pinned real-data Lightkurve parity harness                                 |
| `docs/`                         | User guides, architecture, and scientific validation evidence              |

The API performs no scientific light-curve computation. Python scientific packages also support the offline reference and benchmark tools. Native and browser binning share one Rust kernel. TypeScript remains the browser default; see [shared scientific runtimes](docs/shared-scientific-runtimes.md) for WASM builds, selection, verification, and the remaining operation migration.

## Browser data debugging

Use `bun run debug:studio` to open the offline Pi Mensae case in the actual Studio, with a dev-only stage inspector and report export. If Vite is already running, open <http://localhost:5180/?debug=pi-mensae>. Use `?debug=1` to inspect any local FITS file. Run `bun run test:browser` for Chromium checks with screenshots, native-reference comparisons, JSON reports, and traces. See [browser debugging](docs/browser-debugging.md) for setup and the read-only LLM/DevTools API.

## Development and Verification

Run commands from the repository root:

| Command                                       | Purpose                                                                          |
| --------------------------------------------- | -------------------------------------------------------------------------------- |
| `bun run dev`                                 | Start both apps with reload                                                      |
| `bun run build`                               | Build the production frontend                                                    |
| `bun run check`                               | Run Oxlint, TypeScript, and formatting checks                                    |
| `bun test apps/web/tests`                     | Run FITS, numerical, engine, worker, and Studio tests                            |
| `bun run format`                              | Format the workspace with Oxfmt                                                  |
| `bun run doctor`                              | Run React Doctor on the frontend                                                 |
| `bun run benchmark:astro:test`                | Check benchmark infrastructure and provider protocol                             |
| `bun run parity:rust:all --native-accelerate` | Run all independent Rust parity suites with the explicit macOS reference backend |
| `bun run parity:lightkurve:test`              | Check parity infrastructure and fresh Pi Mensae worker/native parity             |
| `bun run parity:lightkurve`                   | Run the Lightkurve parity harness                                                |

Backend and parity-triage tests:

```sh
PYTHONPATH=apps/api uv run --locked --project apps/api python -m unittest discover -s apps/api/tests
python3 -m unittest discover -s scripts/lightkurve-parity -p test_triage.py
```

To prepare benchmark inputs and run the benchmark suite:

```sh
# First preparation: download missing official FITS/calibration inputs.
bun run benchmark:astro:prepare --download
bun run benchmark:astro run

# Later preparation can reuse the cache offline.
bun run benchmark:astro:prepare
```

Downloaded benchmark data and generated results live in the ignored `.cache/` directory. A fresh clone does not include these inputs. See the harness guides below for parity data preparation and optional native provider toolchains.

## Documentation

- [Studio guide](docs/studio-guide.md): observations, charts, apertures, period searches, and FITS inspection.
- [Technical overview](docs/architecture.md): archive API, FITS decoding, state ownership, and calculations.
- [Browser computation](docs/browser-computation.md): typed operations, adapters, workers, and adding an operation or runtime.
- [Layer operations](docs/layer-operations.md): supported operations, parameters, and behavior.
- [Core algorithm benchmarks](scripts/astro-benchmark/README.md): datasets, timing boundaries, output validation, and provider setup.
- [Lightkurve workflow parity](docs/lightkurve-parity.md): reference workflows and reproduction commands.
- [Parity harness](scripts/lightkurve-parity/README.md): real-data preparation and checks.
- [Parity closure](docs/lightkurve-parity-closure.md) and [evidence maintenance](docs/lightkurve-evidence.md): numerical results, historical fixes, and remaining boundaries.
- [Repository conventions](AGENTS.md): feature structure, library boundaries, naming, and verification workflows.

## Contributing

Read the relevant workflow in [AGENTS.md](AGENTS.md) before making changes. Keep reusable algorithms in `apps/web/src/lib/<category>/<module>/`, independent of React and feature state. Keep Studio integration under `apps/web/src/features/studio/`. Include relevant verification results when proposing changes.

Code adapted from upstream projects retains commit-pinned source references and license files beside its implementation. Preserve those attributions and notices; the frontend build also emits third-party numerical license notices.
