import { mapAnalyze, mapPlaybook } from "./api-map";
import type {
  ApiAnalyzeJobProgress,
  ApiAnalyzeJobStart,
  ApiAnalyzeJobView,
  ApiAnalyzeResponse,
  ApiPlaybook,
} from "./api-types";
import { ApiError } from "./errors";
import { request } from "./http";
import {
  completeLocal,
  LOCAL_INFERENCE_ENABLED,
  prepareLocal,
  runLocalBatch,
  supportsLocalInference,
} from "./local-inference";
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
export type AnalysisPhase = "download" | "inference";

export type AnalysisProgress = ApiAnalyzeJobProgress & {
  phase?: AnalysisPhase;
  downloadPercent?: number;
};

export interface UploadOptions {
  /** Called after every poll with the latest clause and rule checkpoint. */
  onProgress?: (progress: AnalysisProgress) => void;
  /** Called when the on-device path was attempted and the server fallback is used. */
  onFallback?: (reason: string) => void;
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

function localFailureReason(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.code === "webgpu_unavailable") {
      return "WebGPU is not available in this browser";
    }
    if (error.code === "local_batch_too_large") {
      return "this document is too large for on-device analysis";
    }
    if (error.code === "model_not_ready") {
      return "on-device analysis is not configured on the server";
    }
    return error.message;
  }
  return error instanceof Error
    ? error.message
    : "the on-device model could not start";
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

/** Store the analyzed document in this browser. */
async function persistAnalysis(
  file: File,
  raw: ApiAnalyzeResponse,
  playbook: Playbook,
): Promise<Document> {
  // The stored job id equals the document id so `getJob` is a direct lookup.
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

/**
 * Analyze a DOCX or PDF and keep the result in this browser.
 *
 * When WebGPU is available, the int4 model runs on the visitor's GPU. The
 * server only tokenizes the document and decodes the logits. If anything in
 * that path fails, the upload falls back to the server job API.
 */
export async function uploadDocument(
  file: File,
  options: UploadOptions = {},
): Promise<Document> {
  if (USE_MOCK) return mockUploadDocument(file);

  // Load the rules first so a failing playbook costs no model time.
  const playbook = await loadPlaybook(options.signal);
  if (options.signal?.aborted) throw cancelledError();

  let preparedRows: number | null = null;
  if (LOCAL_INFERENCE_ENABLED && supportsLocalInference()) {
    try {
      const prepared = await prepareLocal(file, options.signal);
      preparedRows = prepared.batch.count;
      const clauses = prepared.document.clauses;
      options.onProgress?.({
        phase: "download",
        downloadPercent: 0,
        clause: 0,
        clauses,
        rule: 0,
        rules: 1,
        done: 0,
        total: 100,
      });
      const output = await runLocalBatch(prepared.batch, {
        signal: options.signal,
        onProgress: (progress) => {
          if (progress.type === "download") {
            const percent =
              progress.total > 0
                ? Math.min(
                    100,
                    Math.round((progress.loaded / progress.total) * 100),
                  )
                : 0;
            options.onProgress?.({
              phase: "download",
              downloadPercent: percent,
              clause: 0,
              clauses,
              rule: 0,
              rules: 1,
              done: percent,
              total: 100,
            });
          } else if (progress.type === "progress") {
            const rowsPerClause =
              clauses > 0 ? prepared.batch.count / clauses : 0;
            const clause =
              rowsPerClause > 0
                ? Math.min(
                    clauses,
                    Math.max(1, Math.ceil(progress.done / rowsPerClause)),
                  )
                : 1;
            options.onProgress?.({
              phase: "inference",
              clause,
              clauses,
              rule: 1,
              rules: 1,
              done: progress.done,
              total: progress.total,
            });
          } else {
            options.onProgress?.({
              phase: "inference",
              clause: 1,
              clauses,
              rule: 1,
              rules: 1,
              done: 0,
              total: 100,
            });
          }
        },
      });
      const raw = await completeLocal(
        prepared.batch_id,
        output.logits,
        output.act_logits,
        options.signal,
      );
      return await persistAnalysis(file, raw, playbook);
    } catch (error) {
      if (
        options.signal?.aborted ||
        isAbortError(error) ||
        isUploadCancelled(error)
      ) {
        throw cancelledError();
      }
      if (preparedRows !== null && preparedRows > 512) {
        throw new ApiError(
          "local_failed_large",
          "On-device analysis failed in this browser. This contract is too large for the server fallback. Open it in Chrome or Edge.",
        );
      }
      options.onFallback?.(localFailureReason(error));
      // Small documents can still use the server path below.
    }
  }

  let jobId: string | null = null;
  try {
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

    return await persistAnalysis(file, view.result, playbook);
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
