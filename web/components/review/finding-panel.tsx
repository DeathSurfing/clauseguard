"use client";

import { ArrowRight, CircleCheck } from "lucide-react";
import { useEffect, useId, useState } from "react";

import {
  hasUncertainType,
  hasUnresolvedConflict,
  redlineCandidates,
} from "@/lib/review";
import type {
  ClauseGroup,
  Finding,
  FindingStatus,
  Rule,
} from "@/lib/types";
import { plural } from "@/lib/utils";

import { ClauseTypeBadges, ClauseTypeNotice } from "../status-badges";
import { Button } from "../ui/button";
import { Card } from "../ui/card";
import { FindingCard } from "./finding-card";

interface FindingPanelProps {
  group: ClauseGroup | null;
  rules: Rule[];
  pending: boolean;
  editingId: string | null;
  onStatus: (finding: Finding, status: FindingStatus) => void;
  onEdit: (findingId: string | null) => void;
  onSaveEdit: (finding: Finding, text: string) => void;
  onResolve: (clauseId: string, findingId: string) => void;
  onAcceptAll: (group: ClauseGroup) => void;
  onNext: () => void;
  hasNext: boolean;
}

export function FindingPanel({
  group,
  rules,
  pending,
  editingId,
  onStatus,
  onEdit,
  onSaveEdit,
  onResolve,
  onAcceptAll,
  onNext,
  hasNext,
}: FindingPanelProps) {
  const [choice, setChoice] = useState<string | null>(null);
  const acceptAllReasonId = useId();
  const clauseId = group?.clause.id ?? null;

  useEffect(() => {
    setChoice(null);
  }, [clauseId]);

  if (!group) {
    return (
      <Card className="p-6">
        <p className="text-sm text-muted">
          Select a clause to see its findings.
        </p>
      </Card>
    );
  }

  const conflict = hasUnresolvedConflict(group);
  const candidates = redlineCandidates(group);
  const chosen = candidates.find((candidate) => candidate.id === choice);
  const openCount = group.findings.filter(
    (finding) => finding.status === "open",
  ).length;

  return (
    <Card
      aria-busy={pending || undefined}
      className="flex flex-col xl:sticky xl:top-20 xl:max-h-[calc(100dvh-6.5rem)] xl:overflow-hidden"
    >
      <div className="border-b border-line px-3 py-2.5">
        <div className="flex items-start justify-between gap-2">
          <div>
            <h2 className="text-[11px] font-semibold uppercase tracking-wide text-muted">
              Findings
            </h2>
            <p className="mt-0.5 text-xs text-muted">
              Clause {group.clause.ordinal} ·{" "}
              {group.findings.length === 0
                ? "no findings"
                : plural(group.findings.length, "finding")}
            </p>
            {group.clauseType ? (
              <div className="mt-1.5 flex flex-wrap items-center gap-1">
                <ClauseTypeBadges typing={group.clauseType} />
              </div>
            ) : null}
          </div>
          {group.findings.length > 0 && openCount > 0 ? (
            <Button
              size="sm"
              variant="secondary"
              onClick={() => onAcceptAll(group)}
              disabled={conflict || pending}
              aria-describedby={conflict ? acceptAllReasonId : undefined}
            >
              Accept all
            </Button>
          ) : null}
        </div>
        {conflict ? (
          <p
            id={acceptAllReasonId}
            className="mt-2 text-xs leading-relaxed text-risk-high"
          >
            Accept all is disabled for this clause: choose one of the{" "}
            {candidates.length} redline candidates below.
          </p>
        ) : null}
      </div>

      <div className="min-h-0 flex-1 space-y-2.5 overflow-y-auto p-3">
        {group.clauseType ? (
          <ClauseTypeNotice typing={group.clauseType} />
        ) : null}
        {group.findings.length === 0 ? (
          group.clauseType ? null : (
            <div className="rounded-md border border-line bg-panel-muted px-3 py-4 text-xs leading-relaxed text-muted">
              No playbook finding applies to this clause. It stays exactly as
              written in the export.
            </div>
          )
        ) : (
          group.findings.map((finding) => (
            <FindingCard
              key={finding.id}
              finding={finding}
              rule={rules.find((rule) => rule.id === finding.ruleId)}
              originalText={group.clause.text}
              conflict={conflict}
              chosen={choice === finding.id}
              pending={pending}
              editing={editingId === finding.id}
              onChoose={() => setChoice(finding.id)}
              onStatus={(status) => onStatus(finding, status)}
              onEdit={() => onEdit(finding.id)}
              onSaveEdit={(text) => onSaveEdit(finding, text)}
              onCancelEdit={() => onEdit(null)}
            />
          ))
        )}
      </div>

      {conflict ? (
        <div className="border-t border-line bg-panel p-3">
          <p
            id="conflict-selection-help"
            aria-live="polite"
            className="text-xs leading-relaxed text-muted"
          >
            {chosen ? (
              <>
                Selected:{" "}
                <span className="font-medium text-ink">{chosen.ruleTitle}</span>
                . The other candidate is rejected when you apply it.
              </>
            ) : (
              "Select one replacement above. This clause keeps no replacement until you apply a choice."
            )}
          </p>
          <Button
            size="sm"
            variant="primary"
            className="mt-2 w-full"
            disabled={!choice || pending}
            aria-describedby="conflict-selection-help"
            onClick={() => {
              if (choice) onResolve(group.clause.id, choice);
            }}
          >
            {pending ? "Applying…" : "Apply selected replacement"}
          </Button>
        </div>
      ) : null}

      {!conflict && group.findings.length > 0 && openCount === 0 ? (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line bg-panel px-3 py-2.5">
          {hasUncertainType(group) ? (
            <p className="text-xs font-medium text-risk-medium">
              Findings decided. A lawyer must still read this clause.
            </p>
          ) : (
            <p className="flex items-center gap-1.5 text-xs font-medium text-risk-low">
              <CircleCheck aria-hidden className="size-4" />
              All findings decided
            </p>
          )}
          {hasNext ? (
            <Button size="sm" variant="secondary" onClick={onNext}>
              Next open
              <ArrowRight aria-hidden className="size-3.5" />
            </Button>
          ) : null}
        </div>
      ) : null}
    </Card>
  );
}
