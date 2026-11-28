import { create } from "zustand";
import { persist } from "zustand/middleware";

interface ShellState {
  sidebarOpen: boolean;
  setSidebarOpen: (open: boolean) => void;
}

export const useShellStore = create<ShellState>()(
  persist(
    (set) => ({
      sidebarOpen: true,
      setSidebarOpen: (sidebarOpen) => set({ sidebarOpen }),
    }),
    {
      name: "astro-lc-shell",
      partialize: ({ sidebarOpen }) => ({ sidebarOpen }),
    },
  ),
);
