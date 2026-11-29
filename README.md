# Astro LC

A Bun and Turborepo workspace for an astronomical light-curve app.

| Workspace  | Stack                                                                          |
| ---------- | ------------------------------------------------------------------------------ |
| `apps/web` | Vite, React, TanStack Router and Query, Tailwind CSS v4, shadcn/ui             |
| `apps/api` | Python 3.12, uv, FastAPI, Uvicorn, Pydantic, Scalar, Lightkurve, NumPy, pandas |

## Run locally

Install Bun, Node.js 22.13 or newer, and uv. From the repo root:

```sh
bun install --frozen-lockfile
uv sync --locked --project apps/api
bun run dev
```

- Web app at `http://localhost:5180`.
- API at `http://127.0.0.1:8000`.
- Scalar reference at `http://127.0.0.1:8000/docs`. It reads the generated OpenAPI schema from `/openapi.json`.

Vite proxies `/api/search/*`, `/hello`, `/docs`, and `/openapi.json` to FastAPI in dev and preview. Set `API_PROXY_TARGET` when running Vite to use a different backend address. If you serve the built frontend yourself, forward those same paths to FastAPI on the frontend's origin.

## Documentation

- [Studio guide](docs/studio-guide.md): open observations, inspect charts and FITS files, and create apertures.
- [Technical overview](docs/architecture.md): archive API, FITS decoding, state ownership, and calculations.

## Commands

| Command                            | Purpose                                      |
| ---------------------------------- | -------------------------------------------- |
| `bun run dev`                      | Start both apps with reload                  |
| `bun run build`                    | Build the frontend into `apps/web/dist`      |
| `bun run check`                    | Run Oxlint, TypeScript, and Oxfmt checks     |
| `bun run format`                   | Format the workspace with Oxfmt              |
| `bun run doctor`                   | Run React Doctor on the frontend             |
| `bun test apps/web/tests`          | Run frontend FITS and studio tests           |
| `VITE_REACT_SCAN=true bun run dev` | Enable the React Scan overlay in development |

Add frontend routes in `apps/web/src/routes`. The TanStack Router Vite plugin regenerates `apps/web/src/routeTree.gen.ts` when you start or build the app. To add shadcn components, run `bunx --bun shadcn@latest add <component> --cwd apps/web` from the repo root.

## Frontend copy

Use title case for page and section titles, buttons, tabs, and other short interface labels. Capitalize major words, preserve established abbreviations and product names, and keep explanatory sentences in sentence case. Apply the same wording to accessible names for controls.
