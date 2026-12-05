import {
  CircleCheck,
  Loader2,
  OctagonX,
  Pencil,
  ShieldAlert,
  ShieldCheck,
  TriangleAlert,
  CircleX,
  type LucideIcon,
} from "lucide-react";

import { cn } from "@/lib/utils";
import type { Decision, DocumentStatus, Risk } from "@/lib/types";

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
