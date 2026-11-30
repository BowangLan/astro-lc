import { createTypeScriptAstroEngine } from "../../../lib/astro/engine/typescript-astro-engine";

/**
 * Browser computation composition root. Each worker owns its engine and runtimes.
 * Register WASM implementations and select them per operation here; scientific
 * method settings and UI state do not need to know which language executes them.
 */
export function createStudioAstroEngine() {
  return createTypeScriptAstroEngine();
}
