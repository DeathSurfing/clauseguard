import type {
  ApiAnalyzeResponse,
  ApiClause,
  ApiDocumentSummary,
  ApiFinding,
  ApiFindingsResponse,
  ApiJob,
  ApiPlaybook,
} from "./api-types";
import type {
  AuditJob,
  Clause,
  ClauseGroup,
  Document,
  DocumentKind,
  DocumentStatus,
  Finding,
  Language,
  Playbook,
  ReviewPayload,
} from "./types";

export function mapDocument(
  raw: ApiDocumentSummary,
  playbookVersion: string,
): Document {
  return {
    id: raw.id,
    filename: raw.filename,
    kind: "docx",
    sizeBytes: raw.size_bytes,
    sha256: raw.sha256,
    language: raw.language,
    status: documentStatus(raw),
    clauseCount: raw.clauses,
    playbookVersion,
    createdAt: raw.created_at,
    latestJobId: raw.latest_job_id,
    errorCode: raw.latest_job_status === "failed" ? "audit_failed" : null,
    errorMessage: null,
  };
}

function documentStatus(raw: ApiDocumentSummary): DocumentStatus {
  switch (raw.latest_job_status) {
    case "queued":
    case "running":
      return "auditing";
    case "failed":
      return "failed";
    default:
      return "ready";
  }
}

export function mapJob(raw: ApiJob): AuditJob {
  return {
    id: raw.job_id,
    documentId: raw.document_id,
    kind: "audit",
    status: raw.status,
    // The job endpoint does not retain the requested rule ids yet.
    rules: [],
    totalSteps: raw.total,
    doneSteps: raw.done,
    errorCode: raw.error ? "audit_failed" : null,
    errorMessage: raw.error,
    startedAt: null,
    finishedAt: null,
  };
}

export function mapClause(
  raw: ApiClause,
  documentId: string,
  language: Language,
): Clause {
  const firstLine = raw.text.includes("\n")
    ? (raw.text.split("\n")[0] ?? null)
    : null;
  return {
    id: raw.id,
    documentId,
    ordinal: raw.ordinal,
    title: firstLine,
    anchorStart:
      raw.body_anchors[0] ?? raw.heading_anchors[0] ?? "",
    anchorEnd:
      raw.body_anchors[raw.body_anchors.length - 1] ??
      raw.heading_anchors[raw.heading_anchors.length - 1] ??
      "",
    bodyAnchors: raw.body_anchors,
    headingAnchors: raw.heading_anchors,
    text: raw.text,
    language,
    charCount: raw.text.length,
    pdf: raw.pdf ?? null,
  };
}

export function mapFinding(raw: ApiFinding, jobId: string): Finding {
  return {
    id: raw.id,
    jobId,
    clauseId: raw.clause_id,
    ruleId: raw.rule_id,
    ruleTitle: raw.title,
    issue: raw.issue,
    decision: raw.decision,
    risk: raw.risk,
    riskScore: raw.risk_score,
    review: raw.review,
    requiresReview: raw.requires_review,
    confidence: raw.confidence,
    actionProbability: raw.action_probability,
    replacement: raw.replacement,
    citations: raw.citations,
    status: raw.status === "pending" ? "open" : raw.status,
    editedReplacement: raw.edited_replacement,
    decidedAt: null,
  };
}

export function mapPlaybook(raw: ApiPlaybook): Playbook {
  return {
    version: String(raw.version),
    jurisdiction: raw.jurisdiction,
    primaryLanguage: raw.primary_language,
    supportedLanguages: raw.supported_languages,
    disclaimer: raw.disclaimer,
    rules: raw.rules.map((rule) => ({
      id: rule.id,
      title: rule.title,
      issue: rule.issue,
      basis: rule.basis,
      severity: rule.severity,
      risk: rule.risk,
      requirement: rule.requirement,
      fallback: rule.fallback,
      citations: rule.citations,
    })),
  };
}

interface AnalysisMapping {
  groups: ClauseGroup[];
  clauseCount: number;
  sha256: string;
  kind: DocumentKind;
  language: Language;
  model: string;
}

/**
 * Map a completed `/v1/analyze` response into browser-owned groups. The caller
 * supplies the client ids because the API is stateless.
 */
export function mapAnalyze(
  raw: ApiAnalyzeResponse,
  documentId: string,
  jobId: string,
): AnalysisMapping {
  return {
    groups: raw.clauses.map((entry) => ({
      clause: mapClause(entry.clause, documentId, raw.document.language),
      findings: entry.findings.map((finding) => mapFinding(finding, jobId)),
    })),
    clauseCount: raw.document.clauses,
    sha256: raw.document.sha256,
    kind: raw.document.kind,
    language: raw.document.language,
    model: raw.document.model,
  };
}

export function mapReview(
  raw: ApiFindingsResponse,
  document: Document,
  job: AuditJob | null,
  playbook: Playbook,
): ReviewPayload {
  const groups = raw.clauses.map((entry) => ({
    clause: mapClause(entry.clause, document.id, document.language),
    findings: entry.findings.map((finding) =>
      mapFinding(finding, job?.id ?? ""),
    ),
  }));
  const ruleIds = new Set(
    groups.flatMap((group) => group.findings.map((finding) => finding.ruleId)),
  );

  return {
    document,
    job,
    playbook: {
      version: playbook.version,
      jurisdiction: playbook.jurisdiction,
      disclaimer: playbook.disclaimer,
    },
    rules: playbook.rules.filter((rule) => ruleIds.has(rule.id)),
    groups,
  };
}
