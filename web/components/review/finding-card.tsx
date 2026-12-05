"use client";

import { Check, Pencil, TriangleAlert, X } from "lucide-react";
import { useEffect, useId, useRef } from "react";

import { effectiveReplacement, isAppliedStatus } from "@/lib/review";
import type { Finding, FindingStatus, Rule } from "@/lib/types";
import { cn, percent } from "@/lib/utils";

import { DecisionBadge, RiskBadge } from "../status-badges";
import { Badge } from "../ui/badge";
import { Button } from "../ui/button";
import { DiffView } from "./diff-view";
import { ReplacementEditor } from "./replacement-editor";

const STATUS_LABEL: Record<FindingStatus, string> = {
  open: "Open",
  accepted: "Accepted",
  rejected: "Rejected",
  edited: "Edited · accepted",
  acknowledged: "Acknowledged",
};

interface FindingCardProps {
  finding: Finding;
  rule: Rule | undefined;
  originalText: string;
  conflict: boolean;
  chosen: boolean;
  pending: boolean;
  editing: boolean;
  onChoose: () => void;
  onStatus: (status: FindingStatus) => void;
  onEdit: () => void;
  onSaveEdit: (text: string) => void;
  onCancelEdit: () => void;
}

export function FindingCard({
  finding,
  rule,
  originalText,
  conflict,
  chosen,
  pending,
  editing,
  onChoose,
  onStatus,
  onEdit,
  onSaveEdit,
  onCancelEdit,
}: FindingCardProps) {
  const replacement = effectiveReplacement(finding);
  const actionable = finding.status === "open";
  const isRedline = finding.decision === "redline";
  const isEscalate = finding.decision === "escalate";
  const applied = isAppliedStatus(finding.status);
  const titleId = useId();
  const articleRef = useRef<HTMLElement>(null);
  const wasEditing = useRef(false);

  // The editor unmounts on save or cancel; return focus to the card instead
  // of letting it fall back to the document body.
  useEffect(() => {
    if (wasEditing.current && !editing)
      articleRef.current?.focus({ preventScroll: true });
    wasEditing.current = editing;
  }, [editing]);

  // Accept, reject, acknowledge, and reopen replace the control that was
  // activated. Keep focus on the finding so keyboard users do not lose place.
  const act = (status: FindingStatus) => {
    onStatus(status);
    requestAnimationFrame(() =>
      articleRef.current?.focus({ preventScroll: true }),
    );
  };

  return (
    <article
      ref={articleRef}
      tabIndex={-1}
      aria-labelledby={titleId}
      aria-busy={pending || undefined}
      className={cn(
        "overflow-hidden rounded-md border bg-panel outline-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent",
        conflict && isRedline ? "border-risk-high/35" : "border-line",
        applied && "border-risk-low/35",
      )}
    >
      <div className="flex flex-col gap-2.5 px-3 py-2.5">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0">
            <h3 id={titleId} className="text-sm font-semibold leading-5">
              {finding.ruleTitle}
            </h3>
            <p className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-muted">
              <span className="font-mono">{finding.ruleId}</span>
              <span>· {finding.issue}</span>
              <span>
                · {percent(finding.confidence)} confidence
                <span className="sr-only">, a model score, not accuracy</span>
              </span>
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1">
            <DecisionBadge decision={finding.decision} />
            <RiskBadge risk={finding.risk} />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <Badge
            tone={
              applied ? "success" : finding.status === "rejected" ? "outline" : "neutral"
            }
          >
            {STATUS_LABEL[finding.status]}
          </Badge>
          {finding.requiresReview ? (
            <Badge tone="warning">
              <TriangleAlert aria-hidden className="size-3.5" />
              Lawyer review
            </Badge>
          ) : null}
        </div>

        {conflict && isRedline ? (
          <label
            className={cn(
              "flex cursor-pointer items-start gap-2 rounded-md border px-2.5 py-2 text-xs transition-colors",
              chosen
                ? "border-accent/40 bg-accent-soft/60"
                : "border-line bg-panel-muted hover:border-line-strong",
            )}
          >
            <input
              type="radio"
              name={`conflict-${finding.clauseId}`}
              checked={chosen}
              onChange={onChoose}
              className="mt-0.5 size-6 shrink-0 accent-accent"
            />
            <span>
              <span className="block font-medium">Choose this replacement</span>
              <span className="mt-0.5 block text-xs text-muted">
                Selecting it rejects the other redline candidate on this
                clause.
              </span>
            </span>
          </label>
        ) : null}

        {rule ? (
          <section>
            <h4 className="text-[10px] font-medium uppercase tracking-wide text-muted">
              Requirement
            </h4>
            <p className="mt-0.5 text-[13px] leading-relaxed text-ink-soft">
              {rule.requirement.en}
            </p>
          </section>
        ) : null}

        {isRedline && replacement ? (
          <section>
            <h4 className="text-[10px] font-medium uppercase tracking-wide text-muted">
              Proposed replacement
            </h4>
            <p className="mt-0.5 rounded-md border border-line bg-panel-muted px-2.5 py-2 font-serif text-sm leading-relaxed text-ink">
              {replacement}
            </p>
            <details className="mt-2">
              <summary className="-my-1 inline-flex min-h-6 cursor-pointer items-center py-1 text-xs font-medium text-accent-ink">
                Word-level diff
              </summary>
              <DiffView
                className="mt-1.5"
                original={originalText}
                replacement={replacement}
              />
            </details>
            <p className="mt-1.5 text-xs text-muted">
              Whole-clause replacement from the playbook fallback.
            </p>
          </section>
        ) : null}

        {isRedline && !replacement ? (
          <p className="rounded-md border border-risk-medium/30 bg-risk-medium-soft px-2.5 py-2 text-xs leading-relaxed text-risk-medium">
            No fallback text was snapshotted for this finding. Reject it, or
            escalate the clause for lawyer review.
          </p>
        ) : null}

        {editing ? (
          <ReplacementEditor
            finding={finding}
            pending={pending}
            onSave={onSaveEdit}
            onCancel={onCancelEdit}
          />
        ) : null}

        <details>
          <summary className="-my-1 inline-flex min-h-6 cursor-pointer items-center py-1 text-[11px] font-medium text-accent-ink">
            Citations ({finding.citations.length})
          </summary>
          <ul className="mt-1.5 space-y-1">
            {finding.citations.map((citation) => (
              <li
                key={`${citation.instrument}-${citation.provision}`}
                className="text-xs leading-relaxed"
              >
                <span className="font-medium text-ink">
                  {citation.instrument}
                </span>
                <span className="text-ink-soft">, {citation.provision}</span>
                <span className="block text-muted">{citation.note}</span>
              </li>
            ))}
          </ul>
        </details>
      </div>

      <div className="flex flex-wrap items-center justify-end gap-1.5 border-t border-line bg-panel-muted px-3 py-2">
        {actionable ? (
          <>
            {isRedline && !conflict ? (
              <Button
                size="sm"
                variant="primary"
                disabled={pending || !replacement}
                onClick={() => act("accepted")}
              >
                <Check aria-hidden className="size-3.5" />
                Accept replacement
              </Button>
            ) : null}
            {finding.decision === "accept" ? (
              <Button
                size="sm"
                variant="primary"
                disabled={pending}
                onClick={() => act("accepted")}
              >
                <Check aria-hidden className="size-3.5" />
                Confirm accept
              </Button>
            ) : null}
            {isEscalate ? (
              <Button
                size="sm"
                variant="primary"
                disabled={pending}
                onClick={() => act("acknowledged")}
              >
                <Check aria-hidden className="size-3.5" />
                Acknowledge escalation
              </Button>
            ) : null}
            {isRedline ? (
              <Button
                size="sm"
                variant="secondary"
                disabled={pending}
                onClick={onEdit}
              >
                <Pencil aria-hidden className="size-3.5" />
                Edit
              </Button>
            ) : null}
            <Button
              size="sm"
              variant="ghost"
              disabled={pending}
              onClick={() => act("rejected")}
            >
              <X aria-hidden className="size-3.5" />
              Reject
            </Button>
          </>
        ) : (
          <Button
            size="sm"
            variant="ghost"
            disabled={pending}
            onClick={() => act("open")}
          >
            Reopen
          </Button>
        )}
      </div>
    </article>
  );
}
