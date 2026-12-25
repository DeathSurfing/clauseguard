import type {
  ApiAnalyzeResponse,
  ApiLocalBatch,
  ApiLocalStage,
} from "./api-types";
import { ApiError } from "./errors";
import { request } from "./http";

/**
 * The on-device path is opt-in at build time. The production image sets
 * `NEXT_PUBLIC_LOCAL_INFERENCE=true`; tests leave it off.
 */
export const LOCAL_INFERENCE_ENABLED =
  process.env.NEXT_PUBLIC_LOCAL_INFERENCE === "true";

export const LOCAL_MODEL_URL =
  process.env.NEXT_PUBLIC_LOCAL_MODEL_URL ?? "/models/fp16/model.onnx";

/** Bump this when the worker changes so a cached worker cannot run old logic. */
const WORKER_URL = "/local-inference-worker.js?v=4";

export function supportsLocalInference(): boolean {
  return typeof navigator !== "undefined" && "gpu" in navigator;
}

export type LocalWorkerProgress =
  | { type: "download"; loaded: number; total: number }
  | { type: "initializing" }
  | { type: "ready" }
  | { type: "progress"; done: number; total: number };

type LocalWorkerMessage =
  | LocalWorkerProgress
  | { type: "cached" }
  | { type: "result"; logits: Float32Array; act_logits: Float32Array }
  | { type: "error"; message: string };

interface LocalOutput {
  logits: Float32Array;
  act_logits: Float32Array;
}

/** Progress of the whole on-device analysis, in model rows. */
export type LocalProgress =
  | { phase: "download"; percent: number; clauses: number }
  | { phase: "loading"; clauses: number }
  | {
      phase: "classify" | "rules";
      clauses: number;
      done: number;
      total: number;
    };

export interface LocalAnalyzeOptions {
  signal?: AbortSignal;
  onProgress?: (progress: LocalProgress) => void;
  /** Called once the server accepted the document for on-device analysis. */
  onPrepared?: (clauses: number) => void;
}

/** One rule asks three questions, and each question is one model row. */
const ROWS_PER_RULE = 3;

/** Ask the server to tokenize the document and build the clause-type batch. */
function prepareLocal(
  file: File,
  signal?: AbortSignal,
): Promise<ApiLocalStage> {
  const body = new FormData();
  body.append("file", file);
  return request<ApiLocalStage>("/analyze/local/prepare", {
    method: "POST",
    body,
    signal,
  });
}

/** Send one stage's logits back. The server decodes them and answers. */
function sendLogits<T>(
  path: string,
  batchId: string,
  output: LocalOutput | null,
  signal?: AbortSignal,
): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      batch_id: batchId,
      logits: Array.from(output?.logits ?? []),
      act_logits: Array.from(output?.act_logits ?? []),
    }),
    signal,
  });
}

/**
 * One worker for one analysis. It loads the model on the first batch and keeps
 * the session, so the second stage starts without reloading 650 MB.
 */
class LocalModel {
  private readonly worker: Worker;
  private pending: {
    resolve: (output: LocalOutput) => void;
    reject: (error: ApiError) => void;
    onProgress: (progress: LocalWorkerProgress) => void;
  } | null = null;
  private failure: ApiError | null = null;

  constructor(private readonly signal?: AbortSignal) {
    this.worker = new Worker(WORKER_URL);
    this.worker.onmessage = (event: MessageEvent<LocalWorkerMessage>) =>
      this.receive(event.data);
    this.worker.onerror = () =>
      this.fail(
        new ApiError(
          "local_inference_failed",
          "The on-device model could not start. The server path will be used.",
        ),
      );
    signal?.addEventListener("abort", this.abort, { once: true });
  }

  run(
    batch: ApiLocalBatch,
    onProgress: (progress: LocalWorkerProgress) => void,
  ): Promise<LocalOutput> {
    return new Promise((resolve, reject) => {
      if (this.signal?.aborted) this.abort();
      // The worker may have failed, or been stopped, between two batches.
      if (this.failure) {
        reject(this.failure);
        return;
      }
      this.pending = { resolve, reject, onProgress };
      this.worker.postMessage({ type: "run", modelUrl: LOCAL_MODEL_URL, batch });
    });
  }

  /** Stop the worker and free the GPU memory. Safe to call twice. */
  close(): void {
    this.signal?.removeEventListener("abort", this.abort);
    this.worker.terminate();
  }

  private readonly abort = () => {
    this.fail(new ApiError("cancelled", "The analysis was cancelled."));
  };

  private fail(error: ApiError): void {
    this.failure = error;
    this.close();
    this.pending?.reject(error);
    this.pending = null;
  }

  private receive(message: LocalWorkerMessage): void {
    switch (message.type) {
      case "result":
        this.pending?.resolve(message);
        this.pending = null;
        return;
      case "error":
        this.fail(new ApiError("local_inference_failed", message.message));
        return;
      case "cached":
        return;
      default:
        this.pending?.onProgress(message);
    }
  }
}

/**
 * Analyze a document on this device. The model runs here twice: first to find
 * each clause's type, then for the rules the server picks from those types.
 */
export async function analyzeLocal(
  file: File,
  { signal, onProgress, onPrepared }: LocalAnalyzeOptions = {},
): Promise<ApiAnalyzeResponse> {
  const prepared = await prepareLocal(file, signal);
  const { clauses } = prepared.document;
  onPrepared?.(clauses);

  const model = new LocalModel(signal);
  try {
    const run = async (
      stage: ApiLocalStage,
      finished: number,
      total: number,
    ): Promise<LocalOutput | null> => {
      if (!stage.batch) return null;
      const phase = stage.stage === "clause_type" ? "classify" : "rules";
      return model.run(stage.batch, (progress) => {
        if (progress.type === "download") {
          const percent =
            progress.total > 0
              ? Math.min(
                  100,
                  Math.round((progress.loaded / progress.total) * 100),
                )
              : 0;
          onProgress?.({ phase: "download", percent, clauses });
        } else if (progress.type === "progress") {
          onProgress?.({
            phase,
            clauses,
            done: finished + progress.done,
            total,
          });
        } else {
          onProgress?.({ phase: "loading", clauses });
        }
      });
    };

    onProgress?.({ phase: "loading", clauses });
    let stage = prepared;
    let finished = 0;
    if (stage.stage === "clause_type") {
      const rows = stage.batch?.count ?? 0;
      // Until the types are known, expect about one rule per clause.
      const types = await run(stage, 0, rows + clauses * ROWS_PER_RULE);
      stage = await sendLogits<ApiLocalStage>(
        "/analyze/local/route",
        stage.batch_id,
        types,
        signal,
      );
      finished = rows;
    }
    const total = finished + (stage.batch?.count ?? 0);
    onProgress?.({ phase: "rules", clauses, done: finished, total });
    const answers = await run(stage, finished, total);
    return await sendLogits<ApiAnalyzeResponse>(
      "/analyze/local/complete",
      stage.batch_id,
      answers,
      signal,
    );
  } finally {
    model.close();
  }
}
