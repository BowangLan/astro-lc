import { createFileRoute } from "@tanstack/react-router";
import { SearchPage } from "@/features/archive-search/search-page";

export const Route = createFileRoute("/")({
  component: SearchPage,
});
