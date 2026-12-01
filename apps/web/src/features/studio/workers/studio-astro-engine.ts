import { createTypeScriptAstroEngine } from "../../../lib/astro/engine/typescript-astro-engine";
import { createRustWasmAstroImplementation } from "../../../lib/astro/implementations/rust-wasm/rust-wasm-implementation";

/** Each worker owns its engine. Explicit selection applies only to verified operations. */
export function createStudioAstroEngine() {
  const selected = import.meta.env.VITE_ASTRO_BIN_IMPLEMENTATION;
  if (selected && selected !== "typescript" && selected !== "rust-wasm")
    throw new Error(`Unknown binning implementation: ${selected}.`);
  return createTypeScriptAstroEngine(
    [createRustWasmAstroImplementation()],
    selected === "rust-wasm" ? { "lightcurve.bin": "rust-wasm" } : {},
  );
}
