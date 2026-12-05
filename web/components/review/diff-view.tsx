"use client";

import { diffWordsWithSpace } from "diff";
import { useMemo } from "react";

import { cn } from "@/lib/utils";

/**
 * Word-level diff between the original clause and a proposed replacement.
 * A redline is a whole-clause replacement, so most words legitimately show as
 * removed and re-added; the diff makes that explicit.
 */
export function DiffView({
  original,
  replacement,
  className,
}: {
  original: string;
  replacement: string;
  className?: string;
}) {
  const parts = useMemo(
    () => diffWordsWithSpace(original, replacement),
    [original, replacement],
  );

  return (
    <div
      className={cn(
        "rounded-md border border-line bg-panel-muted px-3 py-2.5",
        className,
      )}
    >
      <p className="font-serif text-[13px] leading-relaxed">
        {parts.map((part, index) => {
          if (part.added) {
            return (
              <ins
                key={index}
                className="rounded-sm bg-risk-low-soft px-0.5 text-risk-low no-underline"
              >
                {part.value}
              </ins>
            );
          }
          if (part.removed) {
            return (
              <del
                key={index}
                className="rounded-sm bg-risk-critical-soft px-0.5 text-risk-critical"
              >
                {part.value}
              </del>
            );
          }
          return <span key={index}>{part.value}</span>;
        })}
      </p>
      <p className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-muted">
        <span className="inline-flex items-center gap-1">
          <span className="inline-block size-2 rounded-sm bg-risk-low-soft ring-1 ring-risk-low/25" />
          Added in replacement
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="inline-block size-2 rounded-sm bg-risk-critical-soft ring-1 ring-risk-critical/25" />
          Removed from original
        </span>
      </p>
    </div>
  );
}
