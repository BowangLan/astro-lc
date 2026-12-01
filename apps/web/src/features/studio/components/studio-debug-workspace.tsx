import { useState } from "react";
import type { ReactNode } from "react";
import { StudioProvider } from "../state/studio-provider";
import { StudioDebugContext } from "../state/studio-debug-context";
import { StudioDebugStore } from "../state/studio-debug-store";
import { PeriodAnalysisStore } from "../state/period-analysis-store";
import { StudioDebugPanel } from "./studio-debug-panel";

/** Imported lazily behind import.meta.env.DEV: fixture bytes never enter a production build. */
export default function StudioDebugWorkspace({ children }: { children: ReactNode }) {
  const [debug] = useState(() => new StudioDebugStore());
  const [options] = useState(() => ({
    createAnalysisStore: () => new PeriodAnalysisStore(undefined, true),
  }));
  return (
    <StudioDebugContext.Provider value={debug}>
      <StudioProvider storeOptions={options}>
        <StudioDebugPanel />
        {children}
      </StudioProvider>
    </StudioDebugContext.Provider>
  );
}
