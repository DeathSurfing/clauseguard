import {
  CircleCheck,
  CircleDashed,
  Loader2,
  OctagonX,
  Pencil,
  ShieldAlert,
  ShieldCheck,
  TriangleAlert,
  CircleX,
  Tag,
  type LucideIcon,
} from "lucide-react";

import { cn, percent } from "@/lib/utils";
import type {
  ClauseTyping,
  Decision,
  DocumentStatus,
  Risk,
} from "@/lib/types";

import { Badge, type BadgeProps } from "./ui/badge";

const RISK_META: Record<
  Risk,
  { label: string; icon: LucideIcon; className: string }
> = {
  low: {
    label: "Low risk",
    icon: ShieldCheck,
    className: "border-risk-low/30 bg-risk-low-soft text-risk-low",
  },
  medium: {
    label: "Medium risk",
    icon: ShieldAlert,
    className: "border-risk-medium/30 bg-risk-medium-soft text-risk-medium",
  },
  high: {
    label: "High risk",
    icon: TriangleAlert,
    className: "border-risk-high/30 bg-risk-high-soft text-risk-high",
  },
  critical: {
    label: "Critical risk",
    icon: OctagonX,
    className:
      "border-risk-critical/30 bg-risk-critical-soft text-risk-critical",
  },
};

export function RiskBadge({
  risk,
  className,
}: {
  risk: Risk;
  className?: string;
}) {
  const meta = RISK_META[risk];
  const Icon = meta.icon;
  return (
    <Badge tone="outline" className={cn(meta.className, className)}>
      <Icon aria-hidden className="size-3.5" />
      {meta.label}
    </Badge>
  );
}

const DECISION_META: Record<
  Decision,
  { label: string; icon: LucideIcon; tone: NonNullable<BadgeProps["tone"]> }
> = {
  accept: { label: "Accept", icon: CircleCheck, tone: "success" },
  redline: { label: "Redline", icon: Pencil, tone: "accent" },
  escalate: { label: "Escalate", icon: TriangleAlert, tone: "warning" },
};

export function DecisionBadge({ decision }: { decision: Decision }) {
  const meta = DECISION_META[decision];
  const Icon = meta.icon;
  return (
    <Badge tone={meta.tone}>
      <Icon aria-hidden className="size-3.5" />
      {meta.label}
    </Badge>
  );
}

/** What the clause is about, and whether any rule was run on it. */
export function ClauseTypeBadges({ typing }: { typing: ClauseTyping }) {
  if (typing.status === "not_covered") {
    return (
      <Badge tone="outline">
        <CircleDashed aria-hidden className="size-3.5" />
        Not covered by the playbook · {percent(typing.confidence)}
        <ModelScoreNote />
      </Badge>
    );
  }
  return (
    <>
      {typing.status === "uncertain" ? (
        <Badge tone="warning">
          <TriangleAlert aria-hidden className="size-3.5" />
          Clause type uncertain
        </Badge>
      ) : null}
      {typing.status === "uncertain" && typing.matched.length === 0 && typing.id ? (
        <Badge tone="neutral">
          <Tag aria-hidden className="size-3.5" />
          Best guess: {typing.title} · {percent(typing.confidence)}
          <ModelScoreNote />
        </Badge>
      ) : null}
      {typing.matched.map((match) => (
        <Badge key={match.id} tone="neutral">
          <Tag aria-hidden className="size-3.5" />
          {match.title} · {percent(match.probability)}
          <ModelScoreNote />
        </Badge>
      ))}
    </>
  );
}

function ModelScoreNote() {
  return <span className="sr-only"> confidence, a model score, not accuracy</span>;
}

/** Explains why a clause needs attention beyond its findings, if it does. */
export function ClauseTypeNotice({
  typing,
  className,
}: {
  typing: ClauseTyping;
  className?: string;
}) {
  if (typing.status === "covered") return null;
  if (typing.status === "not_covered") {
    return (
      <p
        className={cn(
          "flex items-start gap-2 rounded-md border border-line bg-panel-muted px-3 py-2 text-xs leading-relaxed text-ink-soft",
          className,
        )}
      >
        <CircleDashed aria-hidden className="mt-0.5 size-3.5 shrink-0" />
        <span>
          <strong className="font-medium">Not covered by the playbook.</strong>{" "}
          No rule was run on this clause, so it has been neither checked nor
          accepted. It stays exactly as written in the export.
        </span>
      </p>
    );
  }
  return (
    <p
      className={cn(
        "flex items-start gap-2 rounded-md border border-risk-medium/30 bg-risk-medium-soft px-3 py-2 text-xs leading-relaxed text-risk-medium",
        className,
      )}
    >
      <TriangleAlert aria-hidden className="mt-0.5 size-3.5 shrink-0" />
      <span>
        <strong className="font-medium">
          Clause type uncertain – lawyer review needed.
        </strong>{" "}
        {typing.matched.length > 0
          ? "Only the rules for the likely types were run, so another rule may apply."
          : "No rule was run on this clause."}
      </span>
    </p>
  );
}

const STATUS_META: Record<
  DocumentStatus,
  { label: string; icon: LucideIcon; tone: NonNullable<BadgeProps["tone"]> }
> = {
  uploading: { label: "Uploading", icon: Loader2, tone: "neutral" },
  extracting: { label: "Extracting", icon: Loader2, tone: "accent" },
  auditing: { label: "Auditing", icon: Loader2, tone: "accent" },
  ready: { label: "Ready", icon: CircleCheck, tone: "success" },
  failed: { label: "Failed", icon: CircleX, tone: "danger" },
};

export function DocumentStatusBadge({ status }: { status: DocumentStatus }) {
  const meta = STATUS_META[status];
  const Icon = meta.icon;
  const busy = status === "uploading" || status === "extracting" || status === "auditing";
  return (
    <Badge tone={meta.tone}>
      <Icon aria-hidden className={cn("size-3.5", busy && "animate-spin")} />
      {meta.label}
    </Badge>
  );
}
