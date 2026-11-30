import { createContext, useContext } from "react";
import type { StudioStore } from "./studio-store";

export const StudioStoreContext = createContext<StudioStore | null>(null);

export function useStudioStoreInstance(): StudioStore {
  const store = useContext(StudioStoreContext);
  if (!store) {
    throw new Error("useStudioStore hooks must be used within a StudioProvider.");
  }
  return store;
}
