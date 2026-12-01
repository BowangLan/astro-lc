import type * as WasmBindings from "@astro-lc/astro-wasm";
import type { AstroImplementation } from "../../engine/astro-engine-types";

type Bindings = typeof WasmBindings;

async function loadBrowserBindings(): Promise<Bindings> {
  const [bindings, { default: url }] = await Promise.all([
    import("@astro-lc/astro-wasm"),
    import("@astro-lc/astro-wasm/astro_wasm_bg.wasm?url"),
  ]);
  await bindings.default({ module_or_path: url });
  return bindings;
}

/** One adapter per engine. Bindings and resident allocations remain worker-local. */
export function createRustWasmAstroImplementation(
  load: () => Promise<Bindings> = loadBrowserBindings,
): AstroImplementation {
  let runtime: Bindings | undefined;
  const version = "astro-lightcurve/0.1.0;astro-wasm/0.1.0";
  return {
    id: "rust-wasm",
    version,
    async initialize() {
      const loaded = await load();
      if (loaded.implementation_version() !== version)
        throw new Error("Rust WASM kernel/binding version mismatch; rebuild the WASM package.");
      runtime = loaded;
    },
    dispose() {
      // Every result handle is freed in its handler. Dropping this reference releases
      // the adapter; terminating its worker releases the module and linear memory.
      runtime = undefined;
    },
    operations: {
      "lightcurve.bin": ({ input, binSize }) => {
        if (!runtime) throw new Error("Rust WASM runtime has not been initialized.");
        let result: WasmBindings.WasmBinnedLightCurve;
        try {
          result = runtime.bin_light_curve(
            input.time,
            input.flux,
            input.fluxError,
            input.sourceIndices,
            binSize,
          );
        } catch (cause) {
          throw new Error(String(cause));
        }
        try {
          return {
            time: result.time,
            flux: result.flux,
            fluxError: result.fluxError,
            counts: result.counts,
            memberOffsets: result.memberOffsets,
            memberSourceIndices: result.memberSourceIndices,
            binStart: result.binStart,
            binSize: result.binSize,
          };
        } finally {
          result.free();
        }
      },
    },
  };
}
