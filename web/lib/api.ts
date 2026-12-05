import { mapAnalyze, mapPlaybook } from "./api-map";
import type { ApiAnalyzeResponse, ApiPlaybook } from "./api-types";
import { ApiError } from "./errors";
import { request } from "./http";
import {
  cachePlaybook,
  cachedPlaybook,
  deleteLocalDocument,
  exportLocalDocument,
  getLocalDocument,
  listLocalDocuments,
  localReview,
  resolveLocalConflict,
  saveLocalDocument,
  toLocalDocument,
  updateLocalFinding,
  type LocalDocumentRecord,
} from "./local-store";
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
  Playbook,
  ReviewPayload,
  StartAuditResponse,
} from "./types";

/**
 * Data adapter. Mock fixtures power the app until `NEXT_PUBLIC_USE_MOCK=false`.
 * In live mode the browser owns the documents and decisions: the API only
 * analyzes an upload and renders an export, and keeps no state between calls.
 */
export const USE_MOCK = process.env.NEXT_PUBLIC_USE_MOCK !== "false";

export async function listDocuments(): Promise<Document[]> {
  if (USE_MOCK) return mockListDocuments();
  return listLocalDocuments();
}

/**
 * Analyze a DOCX or PDF and keep the result in this browser: the original
 * bytes, the playbook snapshot, the clauses and findings, and a succeeded job.
 */
export async function uploadDocument(file: File): Promise<Document> {
  if (USE_MOCK) return mockUploadDocument(file);

  const body = new FormData();
  body.append("file", file);
  const raw = await request<ApiAnalyzeResponse>("/analyze", {
    method: "POST",
    body,
  });
  const playbook = await getPlaybook();

  // The job id equals the document id so `getJob` is a direct lookup.
  const id = crypto.randomUUID();
  const now = new Date().toISOString();
  const mapped = mapAnalyze(raw, id, id);
  const steps = mapped.clauseCount * playbook.rules.length;
  const record: LocalDocumentRecord = {
    id,
    filename: file.name,
    kind: mapped.kind,
    sizeBytes: file.size,
    sha256: mapped.sha256,
    language: mapped.language,
    createdAt: now,
    updatedAt: now,
    bytes: await file.arrayBuffer(),
    model: mapped.model,
    playbook,
    groups: mapped.groups,
    job: {
      id,
      documentId: id,
      kind: "audit",
      status: "succeeded",
      rules: playbook.rules.map((rule) => rule.id),
      totalSteps: steps,
      doneSteps: steps,
      errorCode: null,
      errorMessage: null,
      startedAt: now,
      finishedAt: now,
    },
  };

  await saveLocalDocument(record);
  return toLocalDocument(record);
}

/** Mock mode only: the live adapter analyzes during upload. */
export async function startAudit(
  documentId: string,
): Promise<StartAuditResponse> {
  if (!USE_MOCK) {
    throw new ApiError(
      "unsupported",
      "The live analysis runs during upload, so there is no separate audit step.",
    );
  }
  return mockStartAudit(documentId);
}

export async function getJob(jobId: string): Promise<AuditJob> {
  if (USE_MOCK) return mockGetJob(jobId);
  const record = await getLocalDocument(jobId);
  if (!record) throw new ApiError("not_found", `No job ${jobId}.`);
  return record.job;
}

export function getFindings(documentId: string): Promise<ReviewPayload> {
  return USE_MOCK ? mockGetFindings(documentId) : localReview(documentId);
}

export async function patchFinding(
  documentId: string,
  findingId: string,
  patch: FindingPatch,
): Promise<Finding> {
  if (USE_MOCK) return mockPatchFinding(findingId, patch);
  return updateLocalFinding(documentId, findingId, patch);
}

export async function resolveConflict(
  documentId: string,
  clauseId: string,
  findingId: string,
): Promise<ReviewPayload> {
  if (USE_MOCK) return mockResolveConflict(clauseId, findingId);
  return resolveLocalConflict(documentId, clauseId, findingId);
}

/** The playbook that audits run against. Served by `GET /v1/rules`. */
export async function getPlaybook(): Promise<Playbook> {
  if (USE_MOCK) return mockGetPlaybook();
  try {
    const playbook = mapPlaybook(await request<ApiPlaybook>("/rules"));
    try {
      await cachePlaybook(playbook);
    } catch {
      // The cache is a convenience; the document record keeps its own snapshot.
    }
    return playbook;
  } catch (error) {
    const cached = await cachedPlaybook().catch(() => null);
    if (cached) return cached;
    throw error;
  }
}

/** Export the stored bytes and accepted redlines to the matching endpoint. */
export async function exportDocument(documentId: string): Promise<Blob> {
  if (USE_MOCK) {
    throw new ApiError("unsupported", "Mock mode has no binary export.");
  }
  return exportLocalDocument(documentId);
}

/** Remove one document and its decisions from this browser. */
export async function deleteDocument(documentId: string): Promise<void> {
  if (USE_MOCK) {
    throw new ApiError("unsupported", "Mock mode does not implement delete.");
  }
  return deleteLocalDocument(documentId);
}
