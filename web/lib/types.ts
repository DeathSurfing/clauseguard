/**
 * Domain types for the ClauseGuard review app.
 *
 * Mirrors `docs/product-spec.md` §7 (data model) and §8 (API). Every timestamp is an
 * ISO-8601 string because it crosses the JSON boundary. Fields marked "display" are
 * conveniences the API returns for rendering, not database columns.
 */

export type IsoDate = string;

export type Language = "hi" | "en" | "hi-en";

export const LANGUAGE_LABELS: Record<Language, string> = {
  hi: "Hindi",
  en: "English",
  "hi-en": "Hinglish",
};

export type DocumentKind = "docx" | "pdf";

/** One clause rectangle on a PDF page. Coordinates are PDF points, page is 0-based. */
export interface PdfRect {
  page: number;
  left: number;
  bottom: number;
  right: number;
  top: number;
}

/** The page rectangles that locate a PDF clause in the original file. */
export interface PdfAnchor {
  rects: PdfRect[];
}

export type DocumentStatus =
  | "uploading"
  | "extracting"
  | "auditing"
  | "ready"
  | "failed";

export interface Document {
  id: string;
  filename: string;
  kind: DocumentKind;
  sizeBytes: number;
  sha256: string;
  language: Language;
  status: DocumentStatus;
  clauseCount: number;
  playbookVersion: string;
  createdAt: IsoDate;
  latestJobId: string | null;
  errorCode: string | null;
  errorMessage: string | null;
}

export type BlockKind = "paragraph" | "heading" | "table_cell" | "page";

export interface BlockBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DocumentBlock {
  id: string;
  documentId: string;
  ordinal: number;
  anchor: string;
  kind: BlockKind;
  text: string;
  page: number | null;
  bbox: BlockBox | null;
  parentBlockId: string | null;
}

export interface Clause {
  id: string;
  documentId: string;
  ordinal: number;
  /** Display-only short title from the clause heading, e.g. "Limitation of liability". */
  title: string | null;
  anchorStart: string;
  anchorEnd: string;
  /** Paragraph anchors that hold the clause body. A redline replaces these only. */
  bodyAnchors: string[];
  headingAnchors: string[];
  text: string;
  language: Language;
  charCount: number;
  /** Page rectangles for a PDF clause; null for DOCX. */
  pdf: PdfAnchor | null;
}

export type Decision = "accept" | "redline" | "escalate";

export const DECISION_LABELS: Record<Decision, string> = {
  accept: "Accept",
  redline: "Redline",
  escalate: "Escalate",
};

export type Risk = "low" | "medium" | "high" | "critical";

export const RISK_LABELS: Record<Risk, string> = {
  low: "Low risk",
  medium: "Medium risk",
  high: "High risk",
  critical: "Critical risk",
};

export type FindingStatus =
  | "open"
  | "accepted"
  | "rejected"
  | "edited"
  | "acknowledged";

export interface Citation {
  instrument: string;
  provision: string;
  note: string;
}

export interface Finding {
  id: string;
  jobId: string;
  clauseId: string;
  ruleId: string;
  /** Display-only snapshot of the rule title at audit time. */
  ruleTitle: string;
  /** Display-only snapshot of the issue category at audit time. */
  issue: string;
  decision: Decision;
  risk: Risk;
  riskScore: number;
  review: boolean;
  requiresReview: boolean;
  confidence: number;
  actionProbability: number;
  /** Snapshotted playbook fallback; null for `accept` and `escalate` findings. */
  replacement: string | null;
  citations: Citation[];
  status: FindingStatus;
  editedReplacement: string | null;
  decidedAt: IsoDate | null;
}

export interface FindingPatch {
  status: FindingStatus;
  editedReplacement?: string | null;
}

export type JobKind = "extract" | "audit";

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export interface AuditJob {
  id: string;
  documentId: string;
  kind: JobKind;
  status: JobStatus;
  rules: string[];
  totalSteps: number;
  doneSteps: number;
  errorCode: string | null;
  errorMessage: string | null;
  startedAt: IsoDate | null;
  finishedAt: IsoDate | null;
}

export interface Requirement {
  en: string;
  hi: string;
}

export interface Rule {
  id: string;
  title: string;
  issue: string;
  basis: string;
  severity: Risk;
  /** Risk the rule assigns to each model decision. */
  risk: Record<Decision, Risk>;
  requirement: Requirement;
  /**
   * Playbook fallback per language. Partial because a playbook version need not
   * ship every supported language's wording to the browser.
   */
  fallback: Partial<Record<Language, string>>;
  citations: Citation[];
}

export interface Playbook {
  version: string;
  jurisdiction: string;
  primaryLanguage: Language;
  supportedLanguages: Language[];
  disclaimer: string;
  rules: Rule[];
}

/** The playbook facts the review screen needs without loading every rule. */
export type PlaybookRef = Pick<
  Playbook,
  "version" | "jurisdiction" | "disclaimer"
>;

export interface ClauseGroup {
  clause: Clause;
  findings: Finding[];
}

/** Response shape of `GET /v1/documents/{id}/findings`. */
export interface ReviewPayload {
  document: Document;
  job: AuditJob | null;
  /** The inference backend that produced these findings. */
  model: string;
  playbook: PlaybookRef;
  /** The rules referenced by this document's findings. */
  rules: Rule[];
  groups: ClauseGroup[];
}

export interface StartAuditResponse {
  jobId: string;
}
