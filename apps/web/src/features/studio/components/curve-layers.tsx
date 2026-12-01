import { Ellipsis } from "lucide-react";
import { Popover } from "radix-ui";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";

export interface CurveLayerControl {
  id: string;
  label: string;
  color: string;
  visible: boolean;
  active?: boolean;
  title?: string;
  actions?: ReactNode;
}

/** One consistent visibility control, with optional actions supplied by each layer type. */
export function CurveLayers({
  layers,
  onToggle,
  trailingAction,
}: {
  layers: readonly CurveLayerControl[];
  onToggle: (id: string) => void;
  trailingAction?: ReactNode;
}) {
  return (
    <div
      role="group"
      aria-label="Visible light curve layers"
      className="flex min-w-0 max-w-full items-center gap-1.5 overflow-x-auto"
    >
      {layers.map((layer) => (
        <div
          key={layer.id}
          data-active={layer.active || undefined}
          className="flex max-w-full shrink-0 items-center rounded-lg border bg-background data-[active=true]:border-primary"
        >
          <Button
            type="button"
            variant="ghost"
            size="xs"
            aria-pressed={layer.visible}
            className="min-w-0 rounded-r-none aria-pressed:bg-muted [&[aria-pressed=false]]:opacity-50"
            title={layer.title ?? layer.label}
            onClick={() => onToggle(layer.id)}
          >
            <span
              aria-hidden="true"
              className="size-2 shrink-0 rounded-full"
              style={{ backgroundColor: layer.color }}
            />
            <span className="max-w-40 truncate">{layer.label}</span>
            {layer.active ? (
              <span className="text-[0.625rem] text-muted-foreground">Active</span>
            ) : null}
          </Button>
          {layer.actions ? (
            <Popover.Root>
              <Popover.Trigger asChild>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon-xs"
                  className="rounded-l-none"
                  aria-label={`Actions for ${layer.label}`}
                >
                  <Ellipsis aria-hidden="true" />
                </Button>
              </Popover.Trigger>
              <Popover.Portal>
                <Popover.Content
                  sideOffset={4}
                  align="start"
                  className="z-50 w-56 rounded-lg border bg-popover p-2 text-popover-foreground shadow-md"
                >
                  {layer.actions}
                </Popover.Content>
              </Popover.Portal>
            </Popover.Root>
          ) : null}
        </div>
      ))}
      {trailingAction ? <div className="shrink-0">{trailingAction}</div> : null}
    </div>
  );
}
