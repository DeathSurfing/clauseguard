import type {
  ClauseGroup,
  Finding,
  FindingPatch,
  FindingStatus,
  ReviewPayload,
} from "./types";

export function isAppliedStatus(status: FindingStatus): boolean {
  return status === "accepted" || status === "edited";
}

/** The text a redline finding would apply; `edited` wins over the playbook fallback. */
export function effectiveReplacement(finding: Finding): string | null {
  if (finding.decision !== "redline") return null;
  return finding.editedReplacement ?? finding.replacement;
}

/**
 * Redline findings still in play for a clause. A rejected candidate no longer
 * competes, so a clause with two redline candidates becomes a normal clause once
 * the user rejects one of them.
 */
export function redlineCandidates(group: ClauseGroup): Finding[] {
  return group.findings.filter(
    (finding) => finding.decision === "redline" && finding.status !== "rejected",
  );
}

export function appliedRedline(group: ClauseGroup): Finding | null {
  return (
    group.findings.find(
      (finding) =>
        finding.decision === "redline" && isAppliedStatus(finding.status),
    ) ?? null
  );
}

/**
 * A clause has an unresolved conflict while two or more redline candidates
 * remain and no candidate has been accepted. The server enforces the same rule:
 * at most one accepted redline per clause.
 */
export function hasUnresolvedConflict(group: ClauseGroup): boolean {
  return redlineCandidates(group).length > 1;
}

/** First finding the keyboard/primary action should target. */
export function primaryOpenFinding(group: ClauseGroup): Finding | null {
  return group.findings.find((finding) => finding.status === "open") ?? null;
}

export function primaryEscalation(group: ClauseGroup): Finding | null {
  return (
    group.findings.find(
      (finding) =>
        finding.decision === "escalate" && finding.status === "open",
    ) ?? null
  );
}

/**
 * Pure state transition shared by the optimistic update and the mock backend.
 * Accepting (or editing) a redline rejects every other redline candidate on the
 * same clause, so the UI cannot produce two accepted replacements.
 */
export function withUpdatedFinding(
  payload: ReviewPayload,
  findingId: string,
  patch: FindingPatch,
): ReviewPayload {
  const target = payload.groups
    .flatMap((group) => group.findings)
    .find((finding) => finding.id === findingId);
  if (!target) return payload;

  const acceptingRedline =
    target.decision === "redline" && isAppliedStatus(patch.status);
  const decidedAt = patch.status === "open" ? null : new Date().toISOString();

  return {
    ...payload,
    groups: payload.groups.map((group) => ({
      ...group,
      findings: group.findings.map((finding) => {
        if (finding.id === findingId) {
          return {
            ...finding,
            status: patch.status,
            editedReplacement:
              patch.status === "edited"
                ? (patch.editedReplacement ?? finding.replacement)
                : patch.status === "open"
                  ? null
                  : finding.editedReplacement,
            decidedAt,
          };
        }
        if (
          acceptingRedline &&
          finding.decision === "redline" &&
          finding.clauseId === target.clauseId &&
          finding.status !== "rejected"
        ) {
          return { ...finding, status: "rejected", decidedAt };
        }
        return finding;
      }),
    })),
  };
}

export function withResolvedConflict(
  payload: ReviewPayload,
  clauseId: string,
  findingId: string,
): ReviewPayload {
  const group = payload.groups.find((item) => item.clause.id === clauseId);
  const target = group?.findings.find((finding) => finding.id === findingId);
  if (!target || target.decision !== "redline") return payload;
  return withUpdatedFinding(payload, findingId, { status: "accepted" });
}

export interface ReviewSummary {
  clauseCount: number;
  findingCount: number;
  openCount: number;
  acceptedCount: number;
  editedCount: number;
  rejectedCount: number;
  acknowledgedCount: number;
  escalateCount: number;
  acceptedRedlines: number;
  conflictCount: number;
  lowConfidenceCount: number;
}

export function summarizeReview(payload: ReviewPayload): ReviewSummary {
  const findings = payload.groups.flatMap((group) => group.findings);
  const counts = (status: FindingStatus) =>
    findings.filter((finding) => finding.status === status).length;

  return {
    clauseCount: payload.groups.length,
    findingCount: findings.length,
    openCount: counts("open"),
    acceptedCount: counts("accepted"),
    editedCount: counts("edited"),
    rejectedCount: counts("rejected"),
    acknowledgedCount: counts("acknowledged"),
    escalateCount: findings.filter(
      (finding) =>
        finding.decision === "escalate" && finding.status !== "rejected",
    ).length,
    acceptedRedlines: findings.filter(
      (finding) =>
        finding.decision === "redline" && isAppliedStatus(finding.status),
    ).length,
    conflictCount: payload.groups.filter(hasUnresolvedConflict).length,
    lowConfidenceCount: findings.filter(
      (finding) =>
        finding.confidence < 0.6 && finding.status !== "rejected",
    ).length,
  };
}

export type ReviewFilter =
  | "all"
  | "open"
  | "redlines"
  | "escalated"
  | "conflicts"
  | "low-confidence";

export const REVIEW_FILTERS: { value: ReviewFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "open", label: "Open" },
  { value: "redlines", label: "Redlines" },
  { value: "escalated", label: "Escalated" },
  { value: "conflicts", label: "Conflicts" },
  { value: "low-confidence", label: "Low confidence" },
];

export function matchesFilter(
  group: ClauseGroup,
  filter: ReviewFilter,
): boolean {
  switch (filter) {
    case "all":
      return true;
    case "open":
      return group.findings.some((finding) => finding.status === "open");
    case "redlines":
      return group.findings.some((finding) => finding.decision === "redline");
    case "escalated":
      return group.findings.some(
        (finding) =>
          finding.decision === "escalate" || finding.requiresReview,
      );
    case "conflicts":
      return hasUnresolvedConflict(group);
    case "low-confidence":
      return group.findings.some(
        (finding) =>
          finding.confidence < 0.6 && finding.status !== "rejected",
      );
  }
}
