import { createContext, useContext } from "react";
import type { LoadArchiveProduct } from "./api";

export interface ArchiveSearchContextValue {
  onLoad: LoadArchiveProduct;
  onLoaded: () => void;
}

export const ArchiveSearchContext = createContext<ArchiveSearchContextValue | null>(null);

export function useArchiveSearchContext(): ArchiveSearchContextValue {
  const value = useContext(ArchiveSearchContext);
  if (!value) {
    throw new Error("useArchiveSearchContext must be used within ArchiveSearch.");
  }
  return value;
}
