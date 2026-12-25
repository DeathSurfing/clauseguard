"use client";

import { ArrowRight, CircleCheck, Info, TriangleAlert } from "lucide-react";

import {
  appliedRedline,
  effectiveReplacement,
  hasUncertainType,
  hasUnresolvedConflict,
} from "@/lib/review";
import type { ClauseGroup } from "@/lib/types";

import { ClauseTypeBadges, ClauseTypeNotice } from "../status-badges";
import { Badge } from "../ui/badge";
import { Button } from "../ui/button";
import { Card, CardBody, CardHeader } from "../ui/card";

interface ClauseCardProps {
  group: ClauseGroup;
  onOpenFindings: () => void;
}

export function ClauseCard({ group, onOpenFindings }: ClauseCardProps) {
  const conflict = hasUnresolvedConflict(group);
  const applied = appliedRedline(group);
  const replacement = applied ? effectiveReplacement(applied) : null;
  const open = group.findings.filter(
    (finding) => finding.status === "open",
  ).length;
  const page = group.clause.pdf?.rects[0]?.page;

  return (
    <Card>
      <CardHeader>
        <div className="min-w-0">
          <p className="text-[11px] font-medium uppercase tracking-wide text-muted">
            Clause {group.clause.ordinal}
          </p>
          <h2 className="mt-0.5 text-xl font-semibold tracking-[-0.01em]">
            {group.clause.title ?? `Clause ${group.clause.ordinal}`}
          </h2>
          {group.clauseType ? (
            <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
              <ClauseTypeBadges typing={group.clauseType} />
            </div>
          ) : null}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {conflict ? (
            <Badge tone="warning">
              <TriangleAlert aria-hidden className="size-3.5" />
              Conflict
            </Badge>
          ) : applied ? (
            <Badge tone="success">
              <CircleCheck aria-hidden className="size-3.5" />
              Redline ready
            </Badge>
          ) : null}
          {open > 0 ? (
            <Badge tone="neutral">{open} open</Badge>
          ) : !conflict &&
            !applied &&
            !hasUncertainType(group) &&
            group.findings.length > 0 ? (
            <Badge tone="neutral">Reviewed</Badge>
          ) : null}
          {page !== undefined ? (
            <Badge tone="neutral">Page {page + 1}</Badge>
          ) : null}
        </div>
      </CardHeader>

      <CardBody className="flex flex-col gap-4">
        <p className="max-w-[68ch] font-serif text-[15px] leading-7 text-ink">
          {group.clause.text}
        </p>

        {group.clauseType ? (
          <ClauseTypeNotice typing={group.clauseType} />
        ) : group.findings.length === 0 ? (
          <p className="flex items-center gap-1.5 rounded-md border border-line bg-panel-muted px-3 py-2 text-xs text-muted">
            <Info aria-hidden className="size-3.5" />
            No playbook findings for this clause.
          </p>
        ) : null}

        {conflict ? (
          <p className="flex items-start gap-2 rounded-md border border-risk-high/30 bg-risk-high-soft px-3 py-2 text-xs leading-relaxed text-risk-high">
            <TriangleAlert
              aria-hidden
              className="mt-0.5 size-3.5 shrink-0"
            />
            Two rules propose different replacements for this clause. Choose
            one in Findings; the export stays blocked until you do.
          </p>
        ) : null}

        {replacement ? (
          <section
            aria-labelledby={`accepted-replacement-${group.clause.id}`}
            className="rounded-md border border-risk-low/25 bg-risk-low-soft/40 p-3"
          >
            <h3
              id={`accepted-replacement-${group.clause.id}`}
              className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wide text-risk-low"
            >
              <CircleCheck aria-hidden className="size-3.5" />
              Accepted replacement
              {applied?.status === "edited" ? " (edited)" : ""}
            </h3>
            <p className="mt-1.5 max-w-[68ch] font-serif text-sm leading-relaxed text-ink">
              {replacement}
            </p>
          </section>
        ) : null}

        {!applied && group.findings.length > 0 ? (
          <p className="text-xs leading-relaxed text-muted">
            A redline replaces the whole clause with the playbook fallback. It
            is not a span-level edit.
          </p>
        ) : null}
      </CardBody>

      {group.findings.length > 0 ? (
        <div className="border-t border-line px-4 py-2.5 xl:hidden">
          <Button
            size="sm"
            variant="secondary"
            className="w-full"
            onClick={onOpenFindings}
          >
            Open findings ({group.findings.length})
            <ArrowRight aria-hidden className="size-3.5" />
          </Button>
        </div>
      ) : null}
    </Card>
  );
}
