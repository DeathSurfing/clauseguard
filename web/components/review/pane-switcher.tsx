"use client";

import { cn } from "@/lib/utils";

export interface PaneItem<T extends string> {
  value: T;
  label: string;
  count?: number;
}

interface PaneSwitcherProps<T extends string> {
  label: string;
  items: readonly PaneItem<T>[];
  value: T;
  onChange: (value: T) => void;
  /** Prefix for the `aria-controls` target ids, `${idPrefix}-${value}`. */
  idPrefix: string;
  className?: string;
}

/**
 * Small-screen pane picker. Toggle buttons, not ARIA tabs: all three panes are
 * real landmarks on wide screens, so a tablist would misdescribe the layout.
 */
export function PaneSwitcher<T extends string>({
  label,
  items,
  value,
  onChange,
  idPrefix,
  className,
}: PaneSwitcherProps<T>) {
  return (
    <div
      role="group"
      aria-label={label}
      className={cn(
        "flex items-center gap-1 rounded-lg border border-line bg-panel p-1",
        className,
      )}
    >
      {items.map((item) => {
        const selected = item.value === value;
        return (
          <button
            key={item.value}
            type="button"
            aria-pressed={selected}
            aria-controls={`${idPrefix}-${item.value}`}
            onClick={() => onChange(item.value)}
            className={cn(
              "inline-flex min-h-9 flex-1 items-center justify-center gap-1.5 rounded-sm px-3 py-1.5 text-xs font-medium transition-colors",
              selected
                ? "bg-accent-soft text-accent-ink"
                : "text-muted hover:bg-panel-muted hover:text-ink",
            )}
          >
            {item.label}
            {typeof item.count === "number" ? (
              <span
                aria-hidden
                className={cn(
                  "rounded-full px-1.5 text-[10px] tabular-nums",
                  selected ? "bg-panel text-accent-ink" : "bg-sunken",
                )}
              >
                {item.count}
              </span>
            ) : null}
            {typeof item.count === "number" ? (
              <span className="sr-only">, {item.count} items</span>
            ) : null}
          </button>
        );
      })}
    </div>
  );
}
