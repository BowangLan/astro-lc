/** Visibility is independent of focus; fallback must always be a visible layer. */
export function resolveActiveLayerId(
  visible: readonly string[],
  activeId?: string | null,
): string | null {
  return activeId && visible.includes(activeId) ? activeId : (visible[0] ?? null);
}
