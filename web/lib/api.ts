import { ApiError } from "./errors";
import {
  mockGetFindings,
  mockGetJob,
  mockGetPlaybook,
  mockListDocuments,
  mockPatchFinding,
  mockResolveConflict,
  mockStartAudit,
  mockUploadDocument,
} from "./mock";
import type {
  AuditJob,
  Document,
  Finding,
  FindingPatch,
  Language,
  Playbook,
  ReviewPayload,
  StartAuditResponse,
} from "./types";

/**
 * Data adapter. Mock fixtures power the app until `NEXT_PUBLIC_USE_MOCK=false`,
 * at which point every call goes through the same-origin `/backend` rewrite to
 * the Rust API (spec §8, §12.1).
 */
export const USE_MOCK = process.env.NEXT_PUBLIC_USE_MOCK !== "false";

const API_BASE = "/backend/v1";

interface ErrorEnvelope {
  error?: string;
  message?: string;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    const envelope = (await response
      .json()
      .catch(() => null)) as ErrorEnvelope | null;
    throw new ApiError(
      envelope?.error ?? "request_failed",
      envelope?.message ??
        `The request failed with status ${response.status}.`,
    );
  }
  return (await response.json()) as T;
}

function jsonInit(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export function listDocuments(): Promise<Document[]> {
  return USE_MOCK ? mockListDocuments() : request<Document[]>("/documents");
}

export function uploadDocument(file: File): Promise<Document> {
  if (USE_MOCK) return mockUploadDocument(file);
  const body = new FormData();
  body.append("file", file);
  return request<Document>("/documents", { method: "POST", body });
}

export function startAudit(
  documentId: string,
  options: { rules?: string[]; language?: Language } = {},
): Promise<StartAuditResponse> {
  if (USE_MOCK) return mockStartAudit(documentId);
  return request<StartAuditResponse>(
    `/documents/${encodeURIComponent(documentId)}/audit`,
    jsonInit("POST", options),
  );
}

export function getJob(jobId: string): Promise<AuditJob> {
  return USE_MOCK
    ? mockGetJob(jobId)
    : request<AuditJob>(`/jobs/${encodeURIComponent(jobId)}`);
}

export function getFindings(documentId: string): Promise<ReviewPayload> {
  return USE_MOCK
    ? mockGetFindings(documentId)
    : request<ReviewPayload>(
        `/documents/${encodeURIComponent(documentId)}/findings`,
      );
}

export function patchFinding(
  findingId: string,
  patch: FindingPatch,
): Promise<Finding> {
  return USE_MOCK
    ? mockPatchFinding(findingId, patch)
    : request<Finding>(
        `/findings/${encodeURIComponent(findingId)}`,
        jsonInit("PATCH", patch),
      );
}

export function resolveConflict(
  clauseId: string,
  findingId: string,
): Promise<ReviewPayload> {
  return USE_MOCK
    ? mockResolveConflict(clauseId, findingId)
    : request<ReviewPayload>(
        `/clauses/${encodeURIComponent(clauseId)}/resolve`,
        jsonInit("POST", { finding_id: findingId }),
      );
}

/** The playbook that audits run against. Served by the existing `GET /v1/rules`. */
export function getPlaybook(): Promise<Playbook> {
  return USE_MOCK
    ? mockGetPlaybook()
    : request<Playbook>("/rules");
}

export function documentExportUrl(documentId: string): string {
  return `${API_BASE}/documents/${encodeURIComponent(documentId)}/export.docx`;
}
