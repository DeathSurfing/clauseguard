import { mapAnalyze, mapPlaybook } from "./api-map";
import type {
  ApiAnalyzeJobProgress,
  ApiAnalyzeJobStart,
  ApiAnalyzeJobView,
  ApiPlaybook,
} from "./api-types";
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
  mockUploadDocument,
} from "./mock";
import type {
  AuditJob,
  Document,
  Finding,
  FindingPatch,
  Playbook,
  ReviewPayload,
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

/** How often the browser checks a running analysis. */
const POLL_INTERVAL_MS = 800;

/** Progress reported while a live analysis runs. */
export type AnalysisProgress = ApiAnalyzeJobProgress;

export interface UploadOptions {
  /** Called after every poll with the latest clause and rule checkpoint. */
  onProgress?: (progress: AnalysisProgress) => void;
  /** Abort the start or a poll. The job is deleted before the abort surfaces. */
  signal?: AbortSignal;
}

/** A caller abort or a server-side cancellation. The UI shows no error for it. */
export function isUploadCancelled(error: unknown): boolean {
  return error instanceof ApiError && error.code === "cancelled";
}

function cancelledError(): ApiError {
  return new ApiError("cancelled", "The analysis was cancelled.");
}

function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

/**
 * Fire-and-forget cleanup. A job the browser cannot delete expires on the
 * server after 30 minutes, so this never replaces the original error.
 */
function discardJob(jobId: string): void {
  void request<void>(`/analyze/jobs/${jobId}`, {
    method: "DELETE",
    keepalive: true,
  }).catch(() => {});
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(cancelledError());
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(cancelledError());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function pollAnalysis(
  jobId: string,
  options: UploadOptions,
): Promise<ApiAnalyzeJobView> {
  for (;;) {
    const view = await request<ApiAnalyzeJobView>(`/analyze/jobs/${jobId}`, {
      cache: "no-store",
      signal: options.signal,
    });
    options.onProgress?.(view.progress);
    if (view.status === "succeeded") return view;
    if (view.status === "failed") {
      throw new ApiError(
        "analysis_failed",
        view.error ?? "The analysis failed. Try another file.",
      );
    }
    if (view.status === "cancelled") throw cancelledError();
    await sleep(POLL_INTERVAL_MS, options.signal);
  }
}

/**
 * Analyze a DOCX or PDF and keep the result in this browser: the original
 * bytes, the playbook snapshot, the clauses and findings, and a succeeded job.
 *
 * Live mode starts an analysis job and polls it with short requests, so a
 * proxy request timeout cannot abort the model call. Cancelling deletes the
 * job before the abort reaches the caller.
 */
export async function uploadDocument(
  file: File,
  options: UploadOptions = {},
): Promise<Document> {
  if (USE_MOCK) return mockUploadDocument(file);

  let jobId: string | null = null;
  try {
    // Load the rules first so a failing playbook costs no model time.
    const playbook = await loadPlaybook(options.signal);
    if (options.signal?.aborted) throw cancelledError();

    const body = new FormData();
    body.append("file", file);
    const started = await request<ApiAnalyzeJobStart>("/analyze/jobs", {
      method: "POST",
      body,
      signal: options.signal,
    });
    jobId = started.job_id;

    const view = await pollAnalysis(jobId, options);
    if (!view.result) {
      throw new ApiError(
        "analysis_failed",
        "The analysis finished without a result. Try another file.",
      );
    }

    // The stored job id equals the document id so `getJob` is a direct lookup.
    const id = crypto.randomUUID();
    const now = new Date().toISOString();
    const mapped = mapAnalyze(view.result, id, id);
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
  } catch (error) {
    if (jobId) discardJob(jobId);
    if (
      options.signal?.aborted ||
      isAbortError(error) ||
      isUploadCancelled(error)
    ) {
      throw cancelledError();
    }
    throw error;
  }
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
export function getPlaybook(): Promise<Playbook> {
  return loadPlaybook();
}

async function loadPlaybook(signal?: AbortSignal): Promise<Playbook> {
  if (USE_MOCK) return mockGetPlaybook();
  try {
    const playbook = mapPlaybook(
      await request<ApiPlaybook>("/rules", { signal }),
    );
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
