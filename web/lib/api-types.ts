import type {
  Citation,
  ClauseTypeStatus,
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

export interface ApiJob {
  job_id: string;
  document_id: string;
  status: ApiJobStatus;
  total: number;
  done: number;
  error: string | null;
  created_at: string;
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

export interface ApiClauseTyping {
  status: ClauseTypeStatus;
  id: string;
  title: string;
  confidence: number;
  matched: { id: string; title: string; probability: number }[];
  requires_review: boolean;
}

export interface ApiClauseFindings {
  clause: ApiClause;
  /** Null when the caller named the rules, so no type was asked for. */
  clause_type: ApiClauseTyping | null;
  /** True when the type is uncertain or any finding needs a lawyer. */
  requires_review: boolean;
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

/** One stage of model input for the browser to run. */
export interface ApiLocalBatch {
  count: number;
  sequence_length: number;
  marker_count: number;
  /** Little-endian i64 bytes, base64. */
  input_ids: string;
  attention_mask: string;
  marker_pos: string;
  /** One byte per marker, 0 or 1. */
  marker_mask: string;
  qtype: string;
  marker_counts: number[];
}

/** Response of `POST /v1/analyze/local/prepare` and `/v1/analyze/local/route`. */
export interface ApiLocalStage {
  batch_id: string;
  /** `clause_type` logits go to `/route`; `rules` logits go to `/complete`. */
  stage: "clause_type" | "rules";
  document: ApiAnalyzeDocument;
  /** Null when no rule applies; complete the stage with empty logits. */
  batch: ApiLocalBatch | null;
}

/** Response of `POST /v1/analyze/jobs`: 202 with a job to poll. */
export interface ApiAnalyzeJobStart {
  job_id: string;
}

export type ApiAnalyzeJobStatus =
  | "running"
  | "succeeded"
  | "failed"
  | "cancelled";

/**
 * One checkpoint before a model call. Clause and rule are 1-based. `total` is an
 * estimate until the `rules` phase, when the rules that apply are known.
 */
export interface ApiAnalyzeJobProgress {
  phase: "classify" | "rules";
  clause: number;
  clauses: number;
  rule: number;
  rules: number;
  done: number;
  total: number;
}

/** Response of `GET /v1/analyze/jobs/{job_id}`. */
export interface ApiAnalyzeJobView {
  job_id: string;
  status: ApiAnalyzeJobStatus;
  progress: ApiAnalyzeJobProgress;
  /** The completed `/v1/analyze` response; present only when `succeeded`. */
  result: ApiAnalyzeResponse | null;
  error: string | null;
}

export interface ApiFindingsResponse {
  document_id: string;
  clauses: ApiClauseFindings[];
}

export interface ApiRule {
  id: string;
  title: string;
  issue: string;
  clause_type: string;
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
  clause_types: { options: { id: string; title: string }[] };
  rules: ApiRule[];
}

