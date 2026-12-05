import { ApiError } from "./errors";
import {
  mapDocument,
  mapFinding,
  mapJob,
  mapPlaybook,
  mapReview,
} from "./api-map";
import type {
  ApiDocumentList,
  ApiDocumentSummary,
  ApiFinding,
  ApiFindingsResponse,
  ApiJob,
  ApiPlaybook,
  ApiStartAudit,
} from "./api-types";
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
  PlaybookRef,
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

export async function listDocuments(): Promise<Document[]> {
  if (USE_MOCK) return mockListDocuments();
  const raw = await request<ApiDocumentList>("/documents");
  return raw.documents.map((document) => mapDocument(document, ""));
}

export async function uploadDocument(file: File): Promise<Document> {
  if (USE_MOCK) return mockUploadDocument(file);
  const body = new FormData();
  body.append("file", file);
  const raw = await request<ApiDocumentSummary>("/documents", {
    method: "POST",
    body,
  });
  return mapDocument(raw, "");
}

export async function startAudit(
  documentId: string,
  options: { rules?: string[]; language?: Language } = {},
): Promise<StartAuditResponse> {
  if (USE_MOCK) return mockStartAudit(documentId);
  const raw = await request<ApiStartAudit>(
    `/documents/${encodeURIComponent(documentId)}/audit`,
    jsonInit("POST", options),
  );
  return { jobId: raw.job_id };
}

export async function getJob(jobId: string): Promise<AuditJob> {
  if (USE_MOCK) return mockGetJob(jobId);
  return mapJob(await request<ApiJob>(`/jobs/${encodeURIComponent(jobId)}`));
}

export function getFindings(documentId: string): Promise<ReviewPayload> {
  return USE_MOCK
    ? mockGetFindings(documentId)
    : loadLiveReview(documentId);
}

export async function patchFinding(
  findingId: string,
  patch: FindingPatch,
): Promise<Finding> {
  if (USE_MOCK) return mockPatchFinding(findingId, patch);
  const raw = await request<ApiFinding>(
    `/findings/${encodeURIComponent(findingId)}`,
    jsonInit("PATCH", {
      status: patch.status === "open" ? "pending" : patch.status,
      edited_replacement: patch.editedReplacement ?? null,
    }),
  );
  return mapFinding(raw, "");
}

export async function resolveConflict(
  documentId: string,
  clauseId: string,
  findingId: string,
): Promise<ReviewPayload> {
  if (USE_MOCK) return mockResolveConflict(clauseId, findingId);
  await request<unknown>(
    `/documents/${encodeURIComponent(documentId)}/clauses/${encodeURIComponent(clauseId)}/resolve`,
    jsonInit("POST", { finding_id: findingId }),
  );
  return getFindings(documentId);
}

/** The playbook that audits run against. Served by `GET /v1/rules`. */
export async function getPlaybook(): Promise<Playbook> {
  if (USE_MOCK) return mockGetPlaybook();
  return mapPlaybook(await request<ApiPlaybook>("/rules"));
}

export function documentExportUrl(documentId: string): string {
  return `${API_BASE}/documents/${encodeURIComponent(documentId)}/export.docx`;
}

async function loadLiveReview(documentId: string): Promise<ReviewPayload> {
  const [summary, playbook] = await Promise.all([
    request<ApiDocumentSummary>(
      `/documents/${encodeURIComponent(documentId)}`,
    ),
    getPlaybook(),
  ]);
  const document = mapDocument(summary, playbook.version);
  const playbookRef: PlaybookRef = {
    version: playbook.version,
    jurisdiction: playbook.jurisdiction,
    disclaimer: playbook.disclaimer,
  };
  const job = summary.latest_job_id
    ? mapJob(
        await request<ApiJob>(
          `/jobs/${encodeURIComponent(summary.latest_job_id)}`,
        ),
      )
    : null;

  if (job && (job.status === "queued" || job.status === "running")) {
    return {
      document: { ...document, status: "auditing" },
      job,
      playbook: playbookRef,
      rules: [],
      groups: [],
    };
  }

  if (job?.status === "failed") {
    return {
      document: {
        ...document,
        status: "failed",
        errorCode: job.errorCode,
        errorMessage: job.errorMessage,
      },
      job,
      playbook: playbookRef,
      rules: [],
      groups: [],
    };
  }

  const findings = await request<ApiFindingsResponse>(
    `/documents/${encodeURIComponent(documentId)}/findings`,
  );
  return mapReview(
    findings,
    { ...document, status: "ready" },
    job,
    playbook,
  );
}
