"use client";

import { ChevronDown, CircleCheck, Keyboard, TriangleAlert } from "lucide-react";

import {
  appliedRedline,
  hasUncertainType,
  hasUnresolvedConflict,
  isNotCovered,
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
  return {
    conflict,
    accepted,
    open,
    escalated,
    uncertain: hasUncertainType(group),
    notCovered: isNotCovered(group),
    count: group.findings.length,
  };
}

function Kbd({ children }: { children: string }) {
  return (
    <kbd className="inline-grid min-w-4 place-items-center rounded border border-line bg-panel px-1 font-mono text-[10px] leading-4 text-ink-soft">
      {children}
    </kbd>
  );
}

export function ClauseOutline({
  groups,
  activeClauseId,
  filter,
  onFilterChange,
  onSelect,
}: ClauseOutlineProps) {
  return (
    <div className="flex flex-col rounded-lg border border-line bg-panel xl:sticky xl:top-20 xl:max-h-[calc(100dvh-6.5rem)]">
      <div className="border-b border-line px-3 py-2.5">
        <h2 className="text-[11px] font-semibold uppercase tracking-wide text-muted">
          Clauses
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
                  "inline-flex min-h-7 items-center rounded-full border px-2.5 py-1 text-xs font-medium transition-colors",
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
                      "flex w-full items-start gap-2 rounded-md px-2 py-2 text-left text-[13px] leading-5 transition-colors",
                      active
                        ? "bg-accent-soft text-accent-ink"
                        : "text-ink-soft hover:bg-panel-muted",
                    )}
                  >
                    <span className="w-4 shrink-0 pt-0.5 text-right font-mono text-[11px] tabular-nums text-muted">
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
                      <span className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] leading-4">
                        {status.conflict ? (
                          <span className="inline-flex items-center gap-1 font-medium text-risk-high">
                            <TriangleAlert aria-hidden className="size-3" />
                            Conflict
                          </span>
                        ) : status.accepted ? (
                          <span className="inline-flex items-center gap-1 font-medium text-risk-low">
                            <CircleCheck aria-hidden className="size-3" />
                            Redline ready
                          </span>
                        ) : status.open > 0 ? (
                          <span className="text-muted">
                            {status.open} open
                          </span>
                        ) : status.notCovered ? (
                          <span className="text-muted">Not covered</span>
                        ) : status.count > 0 && !status.uncertain ? (
                          <span className="text-muted">Reviewed</span>
                        ) : null}
                        {status.uncertain ? (
                          <span className="font-medium text-risk-medium">
                            Type uncertain
                          </span>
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

      <details className="group border-t border-line">
        <summary className="flex min-h-9 cursor-pointer list-none items-center gap-1.5 px-3 py-2 text-[11px] font-medium text-muted hover:text-ink [&::-webkit-details-marker]:hidden">
          <Keyboard aria-hidden className="size-3.5" />
          Keyboard shortcuts
          <ChevronDown
            aria-hidden
            className="ml-auto size-3.5 transition-transform group-open:rotate-180"
          />
        </summary>
        <dl className="grid grid-cols-[auto_1fr] items-center gap-x-2.5 gap-y-1.5 px-3 pb-3 text-xs leading-4 text-muted">
          <dt className="flex gap-1">
            <Kbd>j</Kbd>
            <Kbd>k</Kbd>
          </dt>
          <dd>Next or previous clause</dd>
          <dt>
            <Kbd>n</Kbd>
          </dt>
          <dd>Next open clause</dd>
          <dt>
            <Kbd>a</Kbd>
          </dt>
          <dd>Accept the primary finding</dd>
          <dt>
            <Kbd>r</Kbd>
          </dt>
          <dd>Reject the primary finding</dd>
          <dt>
            <Kbd>e</Kbd>
          </dt>
          <dd>Edit a replacement</dd>
          <dt>
            <Kbd>x</Kbd>
          </dt>
          <dd>Acknowledge an escalation</dd>
        </dl>
      </details>
    </div>
  );
}
