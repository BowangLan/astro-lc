import { useCallback } from "react";

export function useCadenceReadout(
  times: Float64Array | undefined,
  index: number | null,
  onSelect: (index: number | null) => void,
) {
  const clear = useCallback(() => onSelect(null), [onSelect]);
  return { time: index === null ? undefined : times?.[index], clear };
}
