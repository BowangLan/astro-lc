import type {
  DebugStageName,
  compareDebugReference,
  debugRows,
  debugChartRows,
  debugSnapshot,
  debugStatus,
} from "./studio-debug-data";

/** Read-only, bounded inspection API for DevTools, Playwright, and LLM browser tools. */
export interface StudioDebugApi {
  readonly schemaVersion: 1;
  status(): ReturnType<typeof debugStatus>;
  snapshot(options?: { arrays?: boolean }): ReturnType<typeof debugSnapshot>;
  rows(
    stage: DebugStageName,
    options?: { offset?: number; limit?: number },
  ): ReturnType<typeof debugRows>;
  chart(
    title: string,
    options?: { offset?: number; limit?: number },
  ): ReturnType<typeof debugChartRows>;
  compareReference(): ReturnType<typeof compareDebugReference>;
}
declare global {
  interface Window {
    __ASTRO_DEBUG__?: StudioDebugApi;
  }
}
