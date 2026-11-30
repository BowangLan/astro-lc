import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import { StudioStore } from "./studio-store";
import type { StudioStoreOptions } from "./studio-store";
import { StudioStoreContext } from "./studio-store-context";

export function StudioProvider({
  children,
  storeOptions,
}: {
  children: ReactNode;
  storeOptions?: StudioStoreOptions;
}) {
  const [store] = useState(() => new StudioStore(storeOptions));

  useEffect(() => () => store.dispose(), [store]);

  return <StudioStoreContext.Provider value={store}>{children}</StudioStoreContext.Provider>;
}
