"use client";

import { CircleCheck, Keyboard, TriangleAlert } from "lucide-react";

import {
  appliedRedline,
  hasUnresolvedConflict,
  REVIEW_FILTERS,
  type ReviewFilter,
} from "@/lib/review";
import type { ClauseGroup } from "@/lib/types";
import { cn } from "@/lib/utils";

interface ClauseOutlineProps {
  groups: ClauseGroup[];
  activeClauseId: string | null;
  filter: ReviewFilter;
  onFilterChange: (filter: ReviewFilter) => void;
  onSelect: (clauseId: string) => void;
}

function clauseStatus(group: ClauseGroup) {
  const conflict = hasUnresolvedConflict(group);
  const accepted = appliedRedline(group);
  const open = group.findings.filter(
    (finding) => finding.status === "open",
  ).length;
  const escalated = group.findings.some(
    (finding) => finding.decision === "escalate",
  );
  return { conflict, accepted, open, escalated, count: group.findings.length };
}

export function ClauseOutline({
  groups,
  activeClauseId,
  filter,
  onFilterChange,
  onSelect,
}: ClauseOutlineProps) {
  return (
    <div className="flex flex-col rounded-lg border border-line bg-panel xl:sticky xl:top-[4.75rem] xl:max-h-[calc(100dvh-6rem)]">
      <div className="border-b border-line px-3 py-2.5">
        <h2 className="text-[11px] font-semibold uppercase tracking-wide text-muted">
          Outline
        </h2>
      </div>

      <div className="border-b border-line p-2">
        <p
          id="clause-filter-label"
          className="px-1 pb-1.5 text-[11px] font-medium text-muted"
        >
          Filters
        </p>
        <div
          role="group"
          aria-labelledby="clause-filter-label"
          className="flex flex-wrap gap-1"
        >
          {REVIEW_FILTERS.map((item) => {
            const active = item.value === filter;
            return (
              <button
                key={item.value}
                type="button"
                aria-pressed={active}
                onClick={() => onFilterChange(item.value)}
                className={cn(
                  "inline-flex min-h-6 items-center rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors",
                  active
                    ? "border-accent/25 bg-accent-soft text-accent-ink"
                    : "border-line bg-panel text-muted hover:border-line-strong hover:text-ink",
                )}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      <nav
        aria-label="Clauses"
        tabIndex={0}
        className="min-h-0 flex-1 overflow-y-auto p-1.5 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent"
      >
        {groups.length === 0 ? (
          <p className="px-2 py-6 text-center text-xs text-muted">
            No clauses match this filter.
          </p>
        ) : (
          <ul className="space-y-0.5">
            {groups.map((group) => {
              const active = group.clause.id === activeClauseId;
              const status = clauseStatus(group);
              return (
                <li key={group.clause.id}>
                  <button
                    type="button"
                    onClick={() => onSelect(group.clause.id)}
                    aria-current={active ? "true" : undefined}
                    className={cn(
                      "flex w-full items-start gap-2 rounded-sm px-2 py-1.5 text-left text-xs transition-colors",
                      active
                        ? "bg-accent-soft text-accent-ink"
                        : "text-ink-soft hover:bg-panel-muted",
                    )}
                  >
                    <span className="w-4 shrink-0 pt-0.5 text-right font-mono text-[10px] tabular-nums text-muted">
                      {group.clause.ordinal}
                    </span>
                    <span className="min-w-0 flex-1">
                      <span
                        className={cn(
                          "block line-clamp-2",
                          active && "font-medium",
                        )}
                      >
                        {group.clause.title ??
                          `Clause ${group.clause.ordinal}`}
                      </span>
                      <span className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px] leading-3">
                        {status.conflict ? (
                          <span className="inline-flex items-center gap-0.5 font-medium text-risk-high">
                            <TriangleAlert aria-hidden className="size-2.5" />
                            Conflict
                          </span>
                        ) : status.accepted ? (
                          <span className="inline-flex items-center gap-0.5 font-medium text-risk-low">
                            <CircleCheck aria-hidden className="size-2.5" />
                            Redline ready
                          </span>
                        ) : status.open > 0 ? (
                          <span className="text-muted">
                            {status.open} open
                          </span>
                        ) : status.count > 0 ? (
                          <span className="text-muted">Reviewed</span>
                        ) : null}
                        {status.escalated ? (
                          <span className="text-risk-medium">Escalated</span>
                        ) : null}
                      </span>
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </nav>

      <div className="flex items-start gap-1.5 border-t border-line px-3 py-2 text-[10px] leading-relaxed text-muted">
        <Keyboard aria-hidden className="mt-0.5 size-3 shrink-0" />
        <p>
          <span className="font-mono">j</span>{" "}
          <span className="font-mono">k</span> navigate ·{" "}
          <span className="font-mono">a</span> accept ·{" "}
          <span className="font-mono">r</span> reject ·{" "}
          <span className="font-mono">e</span> edit ·{" "}
          <span className="font-mono">x</span> escalate
        </p>
      </div>
    </div>
  );
}
