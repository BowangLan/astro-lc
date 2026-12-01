import { createContext } from "react";
import type { StudioDebugStore } from "./studio-debug-store";

// The store itself is constructed only by the lazy, dev-only debug workspace.
export const StudioDebugContext = createContext<StudioDebugStore | null>(null);
