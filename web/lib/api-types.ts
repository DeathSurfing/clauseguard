import type {
  Citation,
  Decision,
  DocumentKind,
  Language,
  Risk,
} from "./types";

/** Raw DTOs from the Rust API. Keep this file snake_case and transport-only. */

export type ApiJobStatus = "queued" | "running" | "succeeded" | "failed";

export type ApiFindingStatus =
  | "pending"
  | "accepted"
  | "rejected"
  | "edited"
  | "acknowledged";

export interface ApiDocumentSummary {
  id: string;
  filename: string;
  sha256: string;
  language: Language;
  status: "extracted";
  blocks: number;
  clauses: number;
  size_bytes: number;
  latest_job_id: string | null;
  latest_job_status: ApiJobStatus | null;
  created_at: string;
}

export interface ApiDocumentList {
  documents: ApiDocumentSummary[];
}

export interface ApiJob {
  job_id: string;
  document_id: string;
  status: ApiJobStatus;
  total: number;
  done: number;
  error: string | null;
  created_at: string;
}

export interface ApiStartAudit {
  job_id: string;
  status: ApiJobStatus;
  total: number;
}

export interface ApiPdfRect {
  page: number;
  left: number;
  bottom: number;
  right: number;
  top: number;
}

export interface ApiPdfAnchor {
  rects: ApiPdfRect[];
}

export interface ApiClause {
  id: string;
  ordinal: number;
  heading_anchors: string[];
  body_anchors: string[];
  text: string;
  /** Present on PDF clauses only. */
  pdf?: ApiPdfAnchor | null;
}

export interface ApiFinding {
  id: string;
  clause_id: string;
  rule_id: string;
  title: string;
  issue: string;
  severity: Risk;
  decision: Decision;
  risk: Risk;
  risk_score: number;
  review: boolean;
  requires_review: boolean;
  confidence: number;
  action_probability: number;
  replacement: string | null;
  edited_replacement: string | null;
  status: ApiFindingStatus;
  citations: Citation[];
}

export interface ApiClauseFindings {
  clause: ApiClause;
  findings: ApiFinding[];
}

export interface ApiAnalyzeDocument {
  sha256: string;
  kind: DocumentKind;
  language: Language;
  blocks: number;
  clauses: number;
  model: string;
  playbook_version: number;
}

/** Response of `POST /v1/analyze`; the analysis is complete when it returns. */
export interface ApiAnalyzeResponse {
  document: ApiAnalyzeDocument;
  clauses: ApiClauseFindings[];
}

export interface ApiFindingsResponse {
  document_id: string;
  clauses: ApiClauseFindings[];
}

export interface ApiRule {
  id: string;
  title: string;
  issue: string;
  basis: string;
  severity: Risk;
  risk: Record<Decision, Risk>;
  requirement: { en: string; hi: string };
  fallback: Partial<Record<Language, string>>;
  citations: Citation[];
}

export interface ApiPlaybook {
  version: number;
  jurisdiction: string;
  primary_language: Language;
  supported_languages: Language[];
  language_labels: Record<string, string>;
  disclaimer: string;
  rules: ApiRule[];
}

export interface ApiResolveOutcome {
  clause_id: string;
  accepted: string;
  rejected: string[];
}
